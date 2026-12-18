"""Reproduce the frozen Day 9 notebook experiment; run as CLI."""
from pathlib import Path
import json, warnings, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
def display(x):
    print(x.to_string(index=False) if hasattr(x, "to_string") else x)
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--processed-dir',type=Path)
parser.add_argument('--report-dir',type=Path)
parser.add_argument('--model-dir',type=Path)
args=parser.parse_args()
ROOT=Path(__file__).resolve().parents[2]
DATA = args.processed_dir or ROOT/'data/processed/hdhi'
REPORT = args.report_dir or ROOT/'reports/hdhi'
MODEL = args.model_dir or ROOT/'models/hdhi/admissions'
H = [1,3,7]
TRAIN_END = pd.Timestamp('2018-08-23')
VAL_END = pd.Timestamp('2018-12-11')
daily = pd.read_csv(DATA/'hdhi_daily_forecasting_strict.csv', parse_dates=['date']).set_index('date').sort_index()
y = daily.cohort_admissions.astype(float).asfreq('D')
train = y.loc[:TRAIN_END]
assert len(train)==510 and y.notna().all()
registry = pd.read_csv(REPORT/'hdhi_model_feature_registry.csv')
frames = {h:pd.read_csv(DATA/f'hdhi_forecast_admissions_{h}d.csv',parse_dates=['origin_date','target_date']).sort_values('origin_date') for h in H}
features = {h:registry.loc[(registry.model_dataset==f'admissions_{h}d') & (registry.role=='predictor'),'feature'].tolist() for h in H}
for h,d in frames.items():
    assert len(features[h])==47
    assert d[features[h]].notna().all().all()
    assert (d.target_date-d.origin_date).dt.days.eq(h).all()
    assert d.loc[d.partition=='train','target_date'].le(TRAIN_END).all()
    assert d.loc[d.partition=='validation','origin_date'].ge(TRAIN_END).all()
    assert d.loc[d.partition=='test','origin_date'].ge(VAL_END).all()
base = joblib.load(MODEL/'hdhi_admissions_baseline_models.joblib')
assert not base['configuration']['test_evaluated']
print('Inputs verified')

diagnostics=[]
for label,series in [('level',train),('difference_1',train.diff().dropna()),('difference_7',train.diff(7).dropna())]:
    a=adfuller(series,autolag='AIC')
    with warnings.catch_warnings(record=True) as w:
        k=kpss(series,regression='c',nlags='auto')
    diagnostics.append(dict(series=label,adf_stat=a[0],adf_p=a[1],kpss_stat=k[0],kpss_p=k[1],kpss_warning='; '.join(str(x.message) for x in w)))
diagnostics=pd.DataFrame(diagnostics)
display(diagnostics)
stl=STL(train,period=7,robust=True).fit()
stl.plot(); plt.close("all")
correlations=pd.DataFrame({'lag':range(29),'acf':acf(train,nlags=28),'pacf':pacf(train,nlags=28,method='ywm')})
correlations.set_index('lag').plot(kind='bar',figsize=(13,4)); plt.close("all")
residual=train-train.groupby(train.index.dayofweek).transform('mean')
ljung=acorr_ljungbox(residual,lags=[7,14,28],return_df=True).reset_index(names='lag')
display(ljung)

def metrics(a,p):
    a=np.asarray(a,float); p=np.maximum(0,np.asarray(p,float)); e=p-a
    assert np.isfinite(p).all() and len(a)==len(p)
    return dict(samples=len(a),mae=float(np.abs(e).mean()),rmse=float(np.sqrt(np.mean(e**2))),mean_bias=float(e.mean()),wape_pct=float(100*np.abs(e).sum()/a.sum()),aggregate_error_pct=float(100*e.sum()/a.sum()))
def rows(h,partition):
    return frames[h].loc[frames[h].partition==partition].copy()
def record(h,name,d,p):
    return pd.DataFrame(dict(horizon_days=h,model=name,origin_date=d.origin_date.to_numpy(),target_date=d.target_date.to_numpy(),actual=d.target_value.to_numpy(),prediction=np.maximum(0,np.asarray(p,float))))
def sarima_path(fitted,start,end):
    state=fitted
    out={}
    for origin in pd.date_range(start,end):
        if origin>TRAIN_END:
            state=state.extend(y.loc[origin:origin])
        out[origin]=np.asarray(state.forecast(steps=7),float)
    return out
orders=[((1,0,0),(1,0,0,7)),((1,0,1),(1,0,0,7)),((1,0,0),(0,1,1,7)),((0,1,1),(0,1,1,7))]
validation=[]; fitted_models={}; sarima_status=[]
for i,(order,seasonal) in enumerate(orders):
    name=f'sarima_{i+1}'
    try:
        fit=SARIMAX(train,order=order,seasonal_order=seasonal,trend='c' if order[1]+seasonal[1]==0 else 'n').fit(disp=False,maxiter=100)
        converged=bool(fit.mle_retvals.get('converged',False))
        if not converged: raise RuntimeError('Nonconvergent fit')
        path=sarima_path(fit,TRAIN_END,VAL_END-pd.Timedelta(days=1))
        pending=[]
        for h in H:
            d=rows(h,'validation'); p=[path[t][h-1] for t in d.origin_date]
            assert np.isfinite(p).all()
            pending.append(record(h,name,d,p))
        validation.extend(pending)
        for h in H: fitted_models[(h,name)]=fit
        sarima_status.append(dict(model=name,order=str(order),seasonal_order=str(seasonal),status='passed',aic=fit.aic))
    except Exception as e:
        sarima_status.append(dict(model=name,order=str(order),seasonal_order=str(seasonal),status=str(e),aic=np.nan))
    print(sarima_status[-1],flush=True)
sarima_status=pd.DataFrame(sarima_status)

baseline_predictions=pd.read_csv(DATA/'hdhi_admissions_baseline_predictions.csv',parse_dates=['origin_date','target_date'])
for (h,name),d in baseline_predictions.loc[baseline_predictions.partition=='validation'].groupby(['horizon_days','model']):
    validation.append(d.rename(columns={'actual_admissions':'actual','predicted_admissions':'prediction'})[['horizon_days','model','origin_date','target_date','actual','prediction']])
for h in H:
    t=rows(h,'train'); v=rows(h,'validation'); f=features[h]
    for i,(depth,leaf) in enumerate([(3,10),(5,10),(7,20)]):
        candidates={
            f'rf_{i+1}':RandomForestRegressor(n_estimators=200,max_depth=depth,min_samples_leaf=leaf,n_jobs=4,random_state=42),
            f'xgb_{i+1}':XGBRegressor(n_estimators=200,max_depth=i+2,learning_rate=.04,subsample=.8,colsample_bytree=.8,reg_lambda=5,min_child_weight=5,n_jobs=4,random_state=42,objective='reg:squarederror'),
            f'cat_{i+1}':CatBoostRegressor(iterations=250,depth=i+3,learning_rate=.04,l2_leaf_reg=5,thread_count=4,random_seed=42,verbose=False,allow_writing_files=False)}
        for name,model in candidates.items():
            model.fit(t[f],t.target_value)
            p=model.predict(v[f]); validation.append(record(h,name,v,p)); fitted_models[(h,name)]=model
            print(h,name,metrics(v.target_value,p)['mae'],flush=True)
val_predictions=pd.concat(validation,ignore_index=True)
assert not val_predictions.duplicated(['horizon_days','model','origin_date']).any()
val_metrics=pd.DataFrame([dict(horizon_days=h,model=name,**metrics(d.actual,d.prediction)) for (h,name),d in val_predictions.groupby(['horizon_days','model'])]).sort_values(['horizon_days','mae','rmse','model'])
winners=val_metrics.groupby('horizon_days').head(1).copy()
display(val_metrics); display(winners)
print('Validation phase complete. Stop here for review before test evaluation.')

selected={1:'rf_1',3:'weekday_mean',7:'weekday_mean'}
assert winners.set_index('horizon_days').model.to_dict()==selected
# Check every candidate uses exactly the same validation dates and targets.
for (h,name),d in val_predictions.groupby(['horizon_days','model']):
    expected=rows(h,'validation').set_index('origin_date').sort_index()
    actual=d.set_index('origin_date').sort_index()
    assert actual.index.equals(expected.index)
    assert np.array_equal(actual.actual,expected.target_value)
    assert np.array_equal(actual.target_date,expected.target_date)
calibration={}
for h,name in selected.items():
    d=val_predictions.query('horizon_days == @h and model == @name')
    errors=np.sort(np.abs(d.actual-d.prediction))
    rank=min(len(errors),int(np.ceil((len(errors)+1)*.9)))
    calibration[h]=float(errors[rank-1])
print('Frozen selection:',selected,'Residual radii:',calibration)


test_records=[]
for h,name in selected.items():
    d=rows(h,'test')
    assert len(d)=={1:110,3:108,7:104}[h]
    weekday=d.target_date.dt.dayofweek.map(base['parameters']['weekday_means']).to_numpy(float)
    p=fitted_models[(h,name)].predict(d[features[h]]) if name=='rf_1' else weekday
    test_records.append(record(h,name,d,p))
    if name!='weekday_mean': test_records.append(record(h,'weekday_mean',d,weekday))
test_predictions=pd.concat(test_records,ignore_index=True)
test_metrics=pd.DataFrame([dict(horizon_days=h,model=name,**metrics(d.actual,d.prediction)) for (h,name),d in test_predictions.groupby(['horizon_days','model'])])
interval_records=[]
for h,name in selected.items():
    d=test_predictions.query('horizon_days == @h and model == @name').copy()
    r=calibration[h]; d['lower']=np.maximum(0,d.prediction-r); d['upper']=d.prediction+r
    d['covered']=d.actual.between(d.lower,d.upper)
    interval_records.append(d)
interval_predictions=pd.concat(interval_records,ignore_index=True)
interval_summary=interval_predictions.groupby('horizon_days').agg(samples=('covered','size'),coverage=('covered','mean')).reset_index()
assert len(interval_predictions)==322
assert np.isfinite(test_predictions.prediction).all()
display(test_metrics); display(interval_summary)


config=dict(artifact_version='1.0.0',task='hospital_admissions_forecasting',deployment_status='research_prototype',selected_models={str(h):m for h,m in selected.items()},training_cutoff=str(TRAIN_END.date()),validation_cutoff=str(VAL_END.date()),test_evaluated=True,nominal_interval_coverage=.9,guaranteed_coverage=False,forecast_origin='end_of_day',target='recorded_daily_cohort_admissions',cumulative=False,features={str(h):f for h,f in features.items()},interval_radii={str(h):r for h,r in calibration.items()})
artifact=dict(configuration=config,models={h:fitted_models[(h,m)] for h,m in selected.items() if m!='weekday_mean'},weekday_means=base['parameters']['weekday_means'])
path=MODEL/'hdhi_admissions_final.joblib'
joblib.dump(artifact,path,compress=3)
loaded=joblib.load(path)
for h,name in selected.items():
    d=rows(h,'test'); expected=test_predictions.query('horizon_days == @h and model == @name').prediction.to_numpy()
    p=loaded['models'][h].predict(d[features[h]]) if h in loaded['models'] else d.target_date.dt.dayofweek.map(loaded['weekday_means']).to_numpy(float)
    np.testing.assert_allclose(np.maximum(0,p),expected,rtol=1e-12,atol=1e-12)
exports={'diagnostics':diagnostics,'correlations':correlations,'ljung_box':ljung,'sarima_status':sarima_status,'validation_metrics':val_metrics,'selected_models':winners,'test_metrics':test_metrics,'interval_summary':interval_summary}
for name,df in exports.items():
    file=REPORT/f'hdhi_admissions_final_{name}.csv'; df.to_csv(file,index=False)
    assert pd.read_csv(file).shape==df.shape
for name,df in [('validation_predictions',val_predictions),('test_predictions',test_predictions),('interval_predictions',interval_predictions)]:
    df.to_csv(DATA/f'hdhi_admissions_final_{name}.csv',index=False)
(REPORT/'hdhi_admissions_final_configuration.json').write_text(json.dumps(config,indent=2,allow_nan=False))
print('Final artifact:',path,'Selected test forecasts:',len(interval_predictions),'Artifact reproduction passed')
