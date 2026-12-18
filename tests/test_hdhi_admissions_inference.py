import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.forecasting.hdhi_admissions_inference import HDHIAdmissionsInference, build_features
ROOT=Path(__file__).resolve().parents[1]
class TestAdmissions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=HDHIAdmissionsInference()
        cls.data=ROOT/'data/processed/hdhi'
        cls.daily=pd.read_csv(cls.data/'hdhi_daily_forecasting_strict.csv',parse_dates=['date'])
    def test_replay(self):
        expected=pd.read_csv(self.data/'hdhi_admissions_final_test_predictions.csv')
        for h in (1,3,7):
            name=self.engine.config['selected_models'][str(h)]
            rows=expected[(expected.horizon_days==h)&(expected.model==name)]
            features=pd.read_csv(self.data/f'hdhi_forecast_admissions_{h}d.csv').set_index('origin_date')
            self.assertEqual(len(rows),{1:110,3:108,7:104}[h])
            for r in rows.itertuples():
                hist=self.daily[self.daily.date<=pd.Timestamp(r.origin_date)].tail(29)
                f=build_features(hist,r.origin_date,h)
                np.testing.assert_allclose(f.iloc[0].to_numpy(float),features.loc[r.origin_date,f.columns].to_numpy(float),rtol=1e-9,atol=1e-9)
                out=self.engine.predict(hist,r.origin_date,h)
                self.assertAlmostEqual(out['predicted_admissions'],r.prediction,places=9)
                self.assertEqual(out['target_date'],r.target_date)
    def test_invalid(self):
        d=self.daily.tail(29).copy(); origin=d.date.iloc[-1]
        for hist,h in [(d.iloc[1:],1),(d,2),(d,True),(pd.concat([d,d.tail(1)]),1)]:
            with self.assertRaises(ValueError): build_features(hist,origin,h)
        with self.assertRaises(ValueError): build_features(d,origin-pd.Timedelta(days=1),1)
        d.loc[d.index[-1],'cohort_admissions']=-1
        with self.assertRaises(ValueError): build_features(d,origin,1)
if __name__=='__main__': unittest.main()
