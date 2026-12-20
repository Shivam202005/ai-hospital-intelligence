"""Run from the project root with python -m hospintel.verify."""
import sys
from fastapi.testclient import TestClient
from .api import app, REPORT
from math import isclose

def verify():
    client = TestClient(app)
    failures = []
    def get(path, payload=None):
        url = '/api/v1/'+path
        res = client.get(url) if payload is None else client.post(url,json=payload)
        if res.status_code != 200:
            raise RuntimeError(f'{path} HTTP {res.status_code} {res.text[:200]}')
        return res.json()

    def check(name, fn):
        try:
            fn()
            print('PASS |',name)
        except Exception as exc:
            failures.append(name)
            print('FAIL |', name, type(exc).__name__, str(exc)[:250])

    def check_replay():
        origins = get('dates')
        assert origins
        for origin in (origins[0],origins[len(origins)//2],origins[-1]):
            rows = get('forecast?origin='+origin)['forecasts']
            assert [r['horizon'] for r in rows] == [1,3,7]
            for row in rows:
                occ = row['occupancy']
                adm = row['admissions']
                assert occ['target_date']==adm['target_date']
                p = occ['predicted_occupancy']
                assert occ['prediction_interval']['lower'] <= p <= occ['prediction_interval']['upper']
                if occ['components']:
                    assert isclose(sum(occ['components'].values()),p)
                if row['horizon']==1:
                    assert isclose(adm['explanation']['reconstructed'],adm['predicted_admissions'])
                result = get('optimization/beds',dict(requirement=p))
                assert result['remaining_shortage'] + result['activated_beds']==result['initial_gap']

    def check_los():
        spec = get('los')
        vals = {k:spec[k]['allowed_values'][0] for k in ('gender','residence','admission_type')}
        vals.update(age=(spec['age']['minimum']+spec['age']['maximum'])/2,admission_date='2019-02-01')
        p = get('los',vals)
        assert isclose(max(1,p['explanation']['reconstructed']),p['predicted_los_days'],abs_tol=1e-5)
        assert get('bed-days?count=20')['estimated_total_bed_days']>=20

    def check_uci():
        spec = get('readmission')
        vals = {k:(v[0] if v else 1) for k,v in spec.items()}
        p = get('readmission',vals)
        assert 0<=p['probability']<=1
        if 'explanation' not in p:
            raise RuntimeError('Scoring succeeded but explanation failed: '+p['explanation_error'])

    def check_reports():
        for name in REPORT:
            assert get('reports/'+name), name
            assert client.get('/api/v1/export/'+name).status_code==200

    def check_plan():
        r=get('optimization/beds',dict(requirement=164,scenario=dict(staffed_beds=150,physical_beds=175,staffing_limit=10)))
        assert (r['activated_beds'],r['remaining_shortage'],r['objective'])==(10,4,35000)
        assert get('finance/scenario',{})['additional_occupied_bed_days']==225

    print(get('health'))
    check('Forecast → plan, three origins and three horizons',check_replay)
    check('Stay and cohort estimates with CatBoost contributions',check_los)
    check('UCI scoring and XGBoost contributions',check_uci)
    check('Five evaluation reports and exports',check_reports)
    check('Bed allocation and financial simulation',check_plan)
    client.close()
    if failures:
        print('Incomplete checks:',len(failures))
        return 1
    print('ALL LOCAL INTEGRATION CHECKS PASSED')
    return 0

if __name__ == '__main__':
    sys.exit(verify())
