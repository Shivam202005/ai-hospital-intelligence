"""Independent target-day replay; no sequential staffing or realized savings."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from dataclasses import replace
from hdhi_bed_optimization import HospitalScenario, optimize_beds

def run(root):
    root=Path(root); data=root/'data/processed/hdhi'; reports=root/'reports/hdhi'; reports.mkdir(parents=True,exist_ok=True)
    p=pd.read_csv(data/'hdhi_occupancy_final_test_predictions.csv'); p=p[p.variant=='strict'].copy()
    keys=['horizon_days','origin_date','target_date']
    a=p[p.model!='persistence']; b=p[p.model=='persistence'][keys+['actual','prediction']].rename(columns={'actual':'reference_actual','prediction':'persistence'})
    p=a.merge(b,on=keys,validate='one_to_one'); assert len(p)==322 and np.allclose(p.actual,p.reference_actual)
    daily=pd.read_csv(data/'hdhi_daily_forecasting_strict.csv').set_index('date').estimated_eod_occupancy
    assert np.allclose(p.origin_date.map(daily),p.persistence)
    assert np.allclose(p.target_date.map(daily),p.actual)
    assert ((pd.to_datetime(p.target_date)-pd.to_datetime(p.origin_date)).dt.days==p.horizon_days).all()
    base=HospitalScenario(); scenarios={'default':base,'low_capacity':replace(base,staffed_beds=100),'high_capacity':replace(base,staffed_beds=140),'tight_budget':replace(base,budget=7500),'low_penalty':replace(base,shortage_penalty=1000),'staffing_pressure':replace(base,staffing_limit=5)}
    rows=[]
    for name,s in scenarios.items():
        for r in p.itertuples(index=False):
            for strategy,forecast in [('fixed',s.staffed_beds),('reactive',r.persistence),('predictive',r.prediction),('uncertainty',r.upper),('persistence_milp',r.persistence)]:
                if strategy=='reactive': x=min(s.max_activation,max(0,int(np.ceil(forecast))-s.staffed_beds))
                else: x=optimize_beds(forecast,s)['activated_beds']
                short=max(0,r.actual-s.staffed_beds-x); initial=max(0,r.actual-s.staffed_beds); cost=x*s.activation_cost
                rows.append(dict(scenario=name,horizon_days=r.horizon_days,origin_date=r.origin_date,target_date=r.target_date,strategy=strategy,forecast_requirement=forecast,actual_occupancy=r.actual,activated_beds=x,capacity=s.staffed_beds+x,shortfall=short,avoided_shortfall=initial-short,unused_surge=max(0,x-initial),activation_cost=cost,shortage_penalty=short*s.shortage_penalty,scenario_objective=cost+short*s.shortage_penalty,net_penalty_avoidance=(initial-short)*s.shortage_penalty-cost))
    out=pd.DataFrame(rows); assert len(out)==9660
    summary=out.groupby(['scenario','horizon_days','strategy'],as_index=False).agg(samples=('shortfall','size'),mean_shortfall=('shortfall','mean'),shortfall_days=('shortfall',lambda x:int((x>0).sum())),mean_activation=('activated_beds','mean'),total_activation_cost=('activation_cost','sum'),total_scenario_objective=('scenario_objective','sum'),total_net_penalty_avoidance=('net_penalty_avoidance','sum'),total_avoided_shortfall=('avoided_shortfall','sum'),total_unused_surge=('unused_surge','sum'))
    out.to_csv(data/'hdhi_resource_replay.csv',index=False); summary.to_csv(reports/'hdhi_resource_scenario_summary.csv',index=False)
    print(summary[summary.scenario=='default'].to_string(index=False)); print('RESOURCE REPLAY COMPLETE:',len(out),'rows')
    return out,summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--root',default=str(Path(__file__).resolve().parents[2])); run(parser.parse_args().root)
