import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestRegressor
from hospintel import api as mod
from src.explainability.hdhi_local import forest_paths


def fixture():
    dates = pd.date_range('2018-11-12',periods=50)
    d = pd.DataFrame(dict(date=dates,estimated_eod_occupancy=95,
                          cohort_admissions=20,emergency_admissions=9,opd_admissions=11))
    f = pd.DataFrame(dict(admission_date=[dates[10]]*95,discharge_date=[dates[-1]]*95))
    a = mod.HDHIAdmissionsInference.__new__(mod.HDHIAdmissionsInference)
    o = mod.HDHIOccupancyInference.__new__(mod.HDHIOccupancyInference)
    X = mod.build_features(d.iloc[:30],dates[29],1)
    train = pd.concat([X+i for i in range(10)])
    rf = RandomForestRegressor(n_estimators=5,random_state=2).fit(train,np.arange(10)+15)
    cfg = dict(validation_cutoff='2018-12-11',interval_radii={'1':10,'3':15,'7':20},warnings=[])
    a.config = dict(cfg,selected_models={'1':'rf_1','3':'weekday_mean','7':'weekday_mean'},
                    features={'1':list(X.columns)})
    o.weekday = dict.fromkeys(range(7),19)
    a.artifact = dict(weekday_means=o.weekday, models={1:rf})
    o.config = dict(cfg,selected_models={'1':'patient_flow_km_weekday','3':'patient_flow_km_weekday','7':'moving_average_28'})
    o.s = .95**np.arange(100)
    return d.set_index('date'), f, dict(admissions=a,occupancy=o)


class TestDashboard(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(mod.app)
        self.addCleanup(self.client.close)

    def test_reference(self):
        r = self.client.post('/api/v1/optimization/beds',json=dict(requirement=164,
            scenario=dict(staffed_beds=150,physical_beds=160,staffing_limit=10))).json()
        self.assertEqual((r['activated_beds'],r['remaining_shortage'],r['objective']),(10,4,35000))

    def test_budget(self):
        r = self.client.post('/api/v1/optimization/beds',json=dict(requirement=164,scenario=dict(budget=0))).json()
        self.assertEqual(r['activated_beds'],0)

    def test_invalid(self):
        for body in [dict(requirement=True),dict(requirement=-1),dict(requirement=2,
                     scenario=dict(physical_beds=50)),dict(requirement=40,extra=3)]:
            self.assertEqual(self.client.post('/api/v1/optimization/beds',json=body).status_code,422)
        self.assertEqual(self.client.get('/api/v1/reports/secret').status_code,404)
        self.assertEqual(self.client.post('/api/v1/los',json={}).status_code,422)

    def test_finance(self):
        r = self.client.post('/api/v1/finance/scenario',json=dict(software_cost=0)).json()
        self.assertIsNone(r['scenario_roi_pct'])
        self.assertEqual(r['additional_occupied_bed_days'],225)
        self.assertEqual(self.client.post('/api/v1/finance/scenario',json=dict(target_occupancy_pct=10)).status_code,422)

    def test_paths(self):
        d,_,engines=fixture()
        model=engines['admissions'].artifact['models'][1]
        X=mod.build_features(d.reset_index().iloc[:30],d.index[29],1)
        terms=forest_paths(model,X)
        self.assertAlmostEqual(terms['base']+sum(x['change'] for x in terms['terms']),model.predict(X)[0])

    def test_replay(self):
        d,f,engines=fixture()
        with patch.object(mod,'daily',return_value=d),patch.object(mod,'flow',return_value=f),patch.object(mod,'engine',side_effect=engines.get):
            url='/api/v1/forecast?origin=2018-12-11'
            a=self.client.get(url).json()['forecasts']
            d.loc[d.index>'2018-12-11','estimated_eod_occupancy']=500
            b=self.client.get(url).json()['forecasts']
            self.assertEqual(len(a),3)
            for x,y in zip(a,b):
                self.assertEqual(x['occupancy'],y['occupancy'])
                self.assertNotEqual(x['actual_beds'],y['actual_beds'])
            self.assertEqual(self.client.get(url[:-2]+'10').status_code,422)

    def test_local(self):
        self.assertEqual(self.client.get('/').status_code,200)
        self.assertEqual(self.client.get('/api/v1/health',headers={'sec-fetch-site':'cross-site'}).status_code,403)

    def test_uci_contract(self):
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import OneHotEncoder
        from backend.main import FEATURES
        numeric = ['time_in_hospital','num_lab_procedures','num_procedures',
                   'num_medications','number_outpatient','number_emergency',
                   'number_inpatient','number_diagnoses']
        other = [k for k in FEATURES if k not in numeric]
        data = {name: 2 if name in numeric else 'No' for name in FEATURES}
        pipeline = ColumnTransformer([('num','passthrough',numeric),
                                      ('cat',OneHotEncoder(),other)]).fit(pd.DataFrame([data]))
        def prob(frame):
            self.assertEqual(list(frame.columns), FEATURES)
            pipeline.transform(frame)
            return np.array([[.75,.25]])
        dummy = SimpleNamespace(named_steps={'preprocessor':pipeline},predict_proba=prob)
        with patch.object(mod,'uci',return_value=(dummy,.25)):
            self.assertEqual(len(self.client.get('/api/v1/readmission').json()),43)
            r=self.client.post('/api/v1/readmission',json=data).json()
            self.assertTrue(r['above_threshold'])
            self.assertEqual(self.client.post('/api/v1/readmission',json=dict(data,patient_nbr=1)).status_code,422)

    def test_stay_contract(self):
        model = mod.HDHILOSInference.__new__(mod.HDHILOSInference)
        model.age_min,model.age_max=1,100
        model.input_contract={k:{'allowed_values':[v]} for k,v in
                              [('gender','F'),('residence','U'),('admission_type','E')]}
        model.features=['age','gender','residence','admission_type','admission_weekday',
                        'admission_month','admission_is_weekend']
        data=dict(age=60,gender='F',residence='U',admission_type='E',admission_date='2019-03-24')
        self.assertEqual(model.prepare_los_input(**data).admission_is_weekend.iloc[0],1)
        with self.assertRaises(ValueError):
            model.prepare_los_input(**dict(data,age=200))

    def test_reports(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp,patch.object(mod,'REPORTS',Path(tmp)):
            for key,suffix in mod.REPORT.items():
                (Path(tmp)/f'hdhi_{suffix}.csv').write_text('model,score\nsample,0.4\n')
                self.assertEqual(self.client.get('/api/v1/reports/'+key).json()[0]['score'],.4)
                self.assertEqual(self.client.get('/api/v1/export/'+key).status_code,200)
