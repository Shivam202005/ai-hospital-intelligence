"""Historical replay and research-prototype admissions forecasts."""
from pathlib import Path
from numbers import Integral
import joblib
import numpy as np
import pandas as pd

SERIES = ('cohort_admissions','emergency_admissions','opd_admissions')
HORIZONS = (1,3,7)
DEFAULT = Path(__file__).resolve().parents[2]/'models/hdhi/admissions/hdhi_admissions_final.joblib'

def build_features(history, origin_date, horizon_days):
    if isinstance(horizon_days,bool) or not isinstance(horizon_days,Integral) or horizon_days not in HORIZONS:
        raise ValueError('Horizon must be 1, 3 or 7 days')
    origin = pd.Timestamp(origin_date)
    if pd.isna(origin) or origin.tz is not None or origin != origin.normalize():
        raise ValueError('Origin must be a calendar date')
    d = pd.DataFrame(history).copy()
    d['date'] = pd.to_datetime(d['date'],errors='raise')
    if d.date.isna().any() or d.date.dt.tz is not None or not d.date.eq(d.date.dt.normalize()).all():
        raise ValueError('History requires calendar dates')
    if d.date.duplicated().any() or d.date.gt(origin).any():
        raise ValueError('Duplicate or future dates in history')
    d = d.set_index('date').sort_index()
    expected = pd.date_range(end=origin,periods=29)
    if not expected.isin(d.index).all():
        raise ValueError('29 consecutive days ending at origin required')
    d = d.loc[expected,list(SERIES)].apply(pd.to_numeric,errors='raise').astype(float)
    a = d.to_numpy()
    if not np.isfinite(a).all() or (a<0).any() or (a!=np.floor(a)).any():
        raise ValueError('Counts must be finite nonnegative integers')
    if (d.emergency_admissions+d.opd_admissions>d.cohort_admissions).any():
        raise ValueError('Admission categories exceed total')
    f={}
    for col in SERIES:
        s=d[col]
        for lag in (0,1,2,3,7,14,28): f[f'{col}_lag_{lag}']=s.iloc[-1-lag]
        for w in (7,14,28):
            f[f'{col}_rolling_mean_{w}']=s.iloc[-w:].mean()
            f[f'{col}_rolling_std_{w}']=s.iloc[-w:].std(ddof=1)
    t=origin+pd.Timedelta(days=int(horizon_days))
    f.update(target_weekday=t.dayofweek,target_month=t.month,target_day_of_month=t.day,target_is_weekend=int(t.dayofweek>=5),target_weekday_sin=np.sin(2*np.pi*t.dayofweek/7),target_weekday_cos=np.cos(2*np.pi*t.dayofweek/7),target_month_sin=np.sin(2*np.pi*(t.month-1)/12),target_month_cos=np.cos(2*np.pi*(t.month-1)/12))
    return pd.DataFrame([f])

class HDHIAdmissionsInference:
    def __init__(self, artifact_path=DEFAULT):
        self.artifact=joblib.load(artifact_path)
        self.config=self.artifact['configuration']
        if self.config['task']!='hospital_admissions_forecasting': raise ValueError('Incorrect artifact')
    def predict(self, history, origin_date, horizon_days):
        f=build_features(history,origin_date,horizon_days)
        h=int(horizon_days); key=str(h); origin=pd.Timestamp(origin_date)
        if origin < pd.Timestamp(self.config['validation_cutoff']): raise ValueError('Origin predates final model selection cutoff')
        target=origin+pd.Timedelta(days=h)
        name=self.config['selected_models'][key]
        if name=='weekday_mean': p=float(self.artifact['weekday_means'][target.dayofweek])
        else: p=float(self.artifact['models'][h].predict(f[self.config['features'][key]])[0])
        if not np.isfinite(p): raise ValueError('Nonfinite forecast')
        p=max(0.,p); r=float(self.config['interval_radii'][key])
        return dict(origin_date=str(origin.date()),target_date=str(target.date()),horizon_days=h,model=name,predicted_admissions=p,cumulative=False,prediction_interval=dict(lower=max(0.,p-r),upper=p+r,nominal_coverage=.9,guaranteed_coverage=False),deployment_status='research_prototype',warnings=['Historical HDHI model; external hospital performance unvalidated.','Historical test interval coverage was below nominal 90%; underprediction observed.'])
