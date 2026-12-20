"""Local, read-only historical replay and scenario API."""
from functools import lru_cache
from pathlib import Path
from datetime import date
from backend.main import FEATURES
import math
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from hospintel.batch import read_csv_body, score_csv
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field, ConfigDict
from src.forecasting.hdhi_admissions_inference import HDHIAdmissionsInference, build_features
from src.forecasting.hdhi_occupancy_inference import HDHIOccupancyInference
from src.models.hdhi_los_inference import HDHILOSInference
from src.optimization.hdhi_bed_optimization import HospitalScenario, optimize_beds
from src.optimization.hdhi_financial_scenario import estimate_financial_impact
from src.explainability.hdhi_local import forest_paths, cat_terms, xgb_terms

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/processed/hdhi'
REPORTS = ROOT/'reports/hdhi'
MODELS = ROOT/'models'
api = '/api/v1'
app = FastAPI(title='HospIntel • historical research', version='1.0', docs_url=None, redoc_url=None)


@app.middleware('http')
async def local_only(request, call_next):
    if request.headers.get('sec-fetch-site') == 'cross-site':
        return JSONResponse({'detail':'Use the local dashboard'}, 403)
    result = await call_next(request)
    result.headers['Cache-Control'] = 'no-store'
    result.headers['X-Content-Type-Options'] = 'nosniff'
    result.headers['Content-Security-Policy'] = "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
    return result


@app.exception_handler(RequestValidationError)
async def validation(request, exc):
    return JSONResponse({'detail': 'Invalid input at ' + '.'.join(map(str, exc.errors()[0]['loc']))}, 422)


@app.exception_handler(ValueError)
async def invalid(request, exc):
    return JSONResponse({'detail': str(exc)[:180]}, 422)


@app.exception_handler(FileNotFoundError)
async def missing(request, exc):
    return JSONResponse({'detail':'Missing local file ' + Path(exc.filename or '').name}, 503)


class Inputs(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False, strict=True)


class Scenario(Inputs):
    staffed_beds: int = Field(120, ge=0, le=100000)
    physical_beds: int = Field(150, ge=0, le=100000)
    surge_limit: int = Field(20, ge=0, le=100000)
    staffing_limit: int = Field(15, ge=0, le=100000)
    activation_cost: float = Field(1500, ge=.01, le=1e9)
    shortage_penalty: float = Field(5000, ge=.01, le=1e9)
    budget: float = Field(25000, ge=0, le=1e12)


class Plan(Inputs):
    requirement: float = Field(ge=0, le=1e6)
    scenario: Scenario = Field(default_factory=Scenario)


class Finance(Inputs):
    staffed_beds: int = Field(150, gt=0, le=100000)
    current_occupancy_pct: float = 70.
    target_occupancy_pct: float = 75.
    revenue_per_bed_day: float = Field(5000, le=1e9)
    contribution_margin_pct: float = 30.
    other_savings: float = Field(50000, le=1e12)
    software_cost: float = Field(25000, le=1e12)
    days: int = Field(30, gt=0, le=3650)
    implementation_cost: float = Field(0, le=1e12)


class Stay(Inputs):
    age: float
    gender: str
    residence: str
    admission_type: str
    admission_date: str


@lru_cache
def engine(name):
    cls = dict(los=HDHILOSInference, occupancy=HDHIOccupancyInference,
               admissions=HDHIAdmissionsInference)[name]
    return cls(MODELS/'hdhi'/name/f'hdhi_{name}_final.joblib')


@lru_cache
def daily():
    d = pd.read_csv(DATA/'hdhi_daily_forecasting_strict.csv', parse_dates=['date'])
    return d.sort_values('date').set_index('date', verify_integrity=True)


@lru_cache
def flow():
    cols = ['admission_date','discharge_date']
    return pd.read_csv(DATA/'hdhi_patient_flow.csv', usecols=cols, parse_dates=cols)


@lru_cache
def uci():
    pipe = joblib.load(MODELS/'xgboost_final.joblib')
    threshold = float(joblib.load(MODELS/'xgboost_final_threshold.joblib'))
    if not 0 <= threshold <= 1 or list(pipe.classes_) != [0, 1]:
        raise ValueError('Unexpected UCI classes or threshold')
    return pipe, threshold


def fields(pipe):
    pre = pipe.named_steps['preprocessor']
    names = list(pre.feature_names_in_)
    spec = {}
    for _, transformer, cols in pre.transformers_:
        if isinstance(transformer, str) and transformer == 'drop':
            continue
        columns = [names[i] if isinstance(i, (int,np.integer)) else str(i) for i in cols]
        steps = getattr(transformer,'steps', [('only',transformer)])
        encoder = next((s for _,s in steps if hasattr(s,'categories_')), None)
        for i, col in enumerate(columns):
            if col in ('patient_nbr','encounter_id','readmitted','target'):
                raise ValueError('Unexpected identifier or outcome in UCI model')
            if encoder is None:
                spec[col] = None
            else:
                spec[col] = [v.item() if isinstance(v,np.generic) else v
                             for v in encoder.categories_[i] if pd.notna(v)]
    if not spec:
        raise ValueError('No UCI features found')
    if set(spec) != set(FEATURES):
        raise ValueError('UCI feature mismatch with original API')
    return {key:spec[key] for key in FEATURES}


@app.get(api+'/health')
def health():
    checks = {}
    for key, fn in [('daily',daily), ('flow',flow), ('los',lambda: engine('los')),
                    ('admissions',lambda: engine('admissions')),
                    ('occupancy',lambda: engine('occupancy')), ('uci',lambda: fields(uci()[0]))]:
        try:
            fn()
            checks[key] = 'loaded'
        except Exception as e:
            checks[key] = type(e).__name__
    return dict(components=checks, research_only=True)


@app.get(api+'/dates')
def dates():
    begin = max(pd.Timestamp(engine(k).config['validation_cutoff']) for k in ('admissions','occupancy'))
    d = daily()
    return [str(t.date()) for t in d.index if begin <= t <= d.index.max()-pd.Timedelta(days=7)]


@app.get(api+'/forecast')
def forecast(origin: date):
    if str(origin) not in dates():
        raise ValueError('Select an available test origin')
    t = pd.Timestamp(origin)
    d = daily()
    history = d.loc[:t].tail(29)
    f = flow()
    active = f.admission_date.le(t) & f.discharge_date.gt(t)
    ages = (t-f.loc[active,'admission_date']).dt.days.to_numpy()
    admission = engine('admissions')
    occupancy = engine('occupancy')
    results = []
    for h in (1,3,7):
        a = admission.predict(history.reset_index(),t,h)
        o = occupancy.predict(origin_date=t,horizon_days=h,
                              occupancy_history=history.estimated_eod_occupancy.tail(28),
                              active_stay_ages=ages)
        if a['model']=='rf_1':
            X = build_features(history.reset_index(),t,h)[admission.config['features'][str(h)]]
            a['explanation'] = forest_paths(admission.artifact['models'][h], X)
        results.append(dict(horizon=h, admissions=a, occupancy=o))
    # Outcomes are read only after forecasts have been generated.
    for row in results:
        target = d.loc[t+pd.Timedelta(days=row['horizon'])]
        row.update(actual_beds=int(target.estimated_eod_occupancy),
                   actual_admissions=int(target.cohort_admissions))
    chart = [dict(date=str(i.date()), beds=int(r.estimated_eod_occupancy),
                  admissions=int(r.cohort_admissions)) for i,r in history.tail(28).iterrows()]
    return dict(origin=str(origin),history=chart, forecasts=results)


@app.post(api+'/optimization/beds')
def plan(data: Plan):
    s = HospitalScenario(**data.scenario.model_dump())
    try:
        result = optimize_beds(data.requirement,s)
    except RuntimeError:
        raise HTTPException(503,'Solver unavailable')
    limits = dict(physical=s.physical_beds-s.staffed_beds, surge=s.surge_limit,
                  staffing=s.staffing_limit, budget=math.floor(s.budget/s.activation_cost))
    return dict(**result, limits=limits, max_activation=s.max_activation,
                initial_gap=max(0,result['requirement']-s.staffed_beds))


@app.post(api+'/finance/scenario')
def finance(data: Finance):
    return estimate_financial_impact(**data.model_dump())


@app.get(api+'/los')
def contract():
    return engine('los').input_contract


@app.post(api+'/los')
def los(data: Stay):
    model = engine('los')
    args = data.model_dump()
    out = model.predict_patient_los(**args)
    out['explanation'] = cat_terms(model,args)
    return out


@app.get(api+'/bed-days')
def bed_days(count: int):
    if not 0 <= count <= 100000:
        raise ValueError('Invalid cohort size')
    return engine('los').estimate_cohort_bed_days(count)


@app.get(api+'/readmission')
def schema():
    return fields(uci()[0])


@app.post(api+'/readmission')
def risk(data: dict):
    pipe, threshold = uci()
    spec = fields(pipe)
    if set(data) != set(spec):
        raise ValueError('Supply exactly the UCI model fields')
    for k,v in data.items():
        if (isinstance(v,bool) or not isinstance(v,(str,int,float)) or
            (spec[k] is not None and v not in spec[k]) or
            (spec[k] is None and (isinstance(v,str) or not 0 <= v <= 1e7))):
            raise ValueError('Invalid field '+k)
    X = pd.DataFrame([data], columns=FEATURES).replace("?",np.nan)
    p = float(pipe.predict_proba(X)[0,1])
    if not 0 <= p <= 1:
        raise ValueError('Invalid model output')
    result = dict(probability=p,threshold=threshold,above_threshold=p>=threshold,
                  population='UCI Diabetes • 30-day readmission')
    try:
        terms = xgb_terms(pipe,X)
        if not np.isclose(1/(1+np.exp(-terms['reconstructed'])),p,atol=1e-5):
            raise ValueError('Inconsistent margin')
        result['explanation'] = terms
    except Exception as exc:
        result['explanation_error'] = type(exc).__name__
    return result


def batch_scores(text):
    pipe, threshold = uci()
    return score_csv(text, pipe, threshold, fields(pipe))


@app.post(api+'/readmission/batch', openapi_extra={
    "requestBody": {"required": True, "content": {"text/csv": {"schema": {"type": "string"}}}}
})
async def batch_readmission(request: Request):
    text = await read_csv_body(request)
    return await run_in_threadpool(batch_scores, text)


REPORT = dict(admissions='admissions_final_test_metrics', occupancy='occupancy_final_test_metrics',
              stay='los_final_candidate_test_summary', resources='resource_scenario_summary',
              finance='financial_scenarios')


@app.get(api+'/reports/{name}')
def report(name:str):
    if name not in REPORT:
        raise HTTPException(404,'Unknown report')
    import json
    return json.loads(pd.read_csv(REPORTS/f'hdhi_{REPORT[name]}.csv').to_json(orient='records'))


@app.get(api+'/export/{name}')
def export(name:str):
    from fastapi.responses import FileResponse
    if name not in REPORT:
        raise HTTPException(404,'Unknown report')
    path = REPORTS/f'hdhi_{REPORT[name]}.csv'
    if not path.is_file():
        raise HTTPException(404,'Report unavailable')
    return FileResponse(path,filename=path.name)


app.mount('/',StaticFiles(directory=Path(__file__).parent/'web',html=True))
