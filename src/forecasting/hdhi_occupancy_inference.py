"""Research-only EOD cohort occupancy inference."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

class HDHIOccupancyInference:
    def __init__(self, artifact_path=None):
        path = artifact_path or Path(__file__).resolve().parents[2]/'models/hdhi/occupancy/hdhi_occupancy_final.joblib'
        a = joblib.load(path)
        self.config = a['configuration']
        self.s = np.asarray(a['survival'], dtype=float)
        self.weekday = {int(k):float(v) for k,v in a['weekday_means'].items()}
        if self.s.ndim != 1 or not len(self.s) or not np.isfinite(self.s).all() or np.any(np.diff(self.s)>1e-12) or np.any((self.s<0)|(self.s>1)):
            raise ValueError('Invalid survival distribution')

    def predict(self, *, origin_date, horizon_days, occupancy_history, active_stay_ages=None, model='selected'):
        if isinstance(horizon_days,bool) or not isinstance(horizon_days,(int,np.integer)) or horizon_days not in (1,3,7):
            raise ValueError('Horizon must be 1, 3 or 7')
        h=int(horizon_days)
        origin=pd.Timestamp(origin_date)
        if pd.isna(origin) or origin.tz is not None or origin != origin.normalize():
            raise ValueError('Use a date without time or timezone')
        if model not in ('selected','persistence'):
            raise ValueError('Unknown model')
        name=self.config['selected_models'].get(str(h),self.config['selected_models'].get(h)) if model=='selected' else model
        if not isinstance(occupancy_history,pd.Series):
            raise ValueError('occupancy_history must be a date-indexed pandas Series')
        hist=occupancy_history.copy(); hist.index=pd.to_datetime(hist.index)
        hist=hist.sort_index()
        if hist.empty or not hist.index.is_unique or hist.index[-1]!=origin or not hist.index.equals(pd.date_range(hist.index[0],origin)):
            raise ValueError('History must be consecutive daily observations ending at origin')
        values=hist.to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values<0) or np.any(values!=np.floor(values)):
            raise ValueError('Occupancy must be nonnegative integer counts')
        components=None
        if name=='persistence': p=float(values[-1])
        elif name=='moving_average_28':
            if len(values)<28: raise ValueError('28 days of history required')
            p=float(values[-28:].mean())
        elif name=='patient_flow_km_weekday':
            if active_stay_ages is None: raise ValueError('Active stay ages required')
            ages=np.asarray(active_stay_ages,dtype=float)
            if ages.ndim!=1 or not np.isfinite(ages).all() or np.any(ages<0) or np.any(ages!=np.floor(ages)) or len(ages)!=values[-1]:
                raise ValueError('Active ages must be nonnegative integers matching origin occupancy')
            ages=np.minimum(ages,len(self.s)-1).astype(int)
            def surv(x): return self.s[np.minimum(x,len(self.s)-1)]
            den=surv(ages)
            existing=float(np.divide(surv(ages+h),den,out=np.ones(len(ages)),where=den>0).clip(0,1).sum())
            new=float(sum(self.weekday[(origin+pd.Timedelta(days=j)).dayofweek]*surv(h-j) for j in range(1,h+1)))
            p=existing+new; components={'existing_remaining':existing,'new_remaining':new}
        else: raise ValueError('Unsupported artifact model')
        rad=self.config['interval_radii'].get(str(h),self.config['interval_radii'].get(h))
        interval=None if model=='persistence' else {'lower':max(0,p-rad),'upper':p+rad,'nominal_coverage':.9,'guaranteed_coverage':False}
        return dict(origin_date=str(origin.date()),target_date=str((origin+pd.Timedelta(days=h)).date()),horizon_days=h,model=name,predicted_occupancy=p,prediction_interval=interval,components=components,capacity_known=False,deployment_status='research_prototype',warnings=self.config['warnings']+['Persistence outperformed selected models on historical held-out test; selected intervals undercovered.'])
