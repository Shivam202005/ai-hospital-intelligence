import unittest
import pandas as pd
import numpy as np
from src.forecasting.hdhi_occupancy_inference import HDHIOccupancyInference

class TestOccupancy(unittest.TestCase):
    def test_replay(self):
        engine=HDHIOccupancyInference()
        base='data/processed/hdhi/'
        daily=pd.read_csv(base+'hdhi_daily_forecasting_strict.csv',parse_dates=['date']).set_index('date')
        flow=pd.read_csv(base+'hdhi_patient_flow.csv',parse_dates=['admission_date','discharge_date'])
        pred=pd.read_csv(base+'hdhi_occupancy_final_test_predictions.csv',parse_dates=['origin_date'])
        for r in pred.query("variant == 'strict'").itertuples():
            o=r.origin_date
            ages=(o-flow.loc[(flow.admission_date<=o)&(flow.discharge_date>o),'admission_date']).dt.days.to_numpy()
            got=engine.predict(origin_date=o,horizon_days=r.horizon_days,occupancy_history=daily.loc[:o,'estimated_eod_occupancy'].tail(28),active_stay_ages=ages,model='persistence' if r.model=='persistence' else 'selected')
            self.assertAlmostEqual(got['predicted_occupancy'],r.prediction,places=8)
            if r.model!='persistence':
                self.assertAlmostEqual(got['prediction_interval']['lower'],r.lower,places=8)
                self.assertAlmostEqual(got['prediction_interval']['upper'],r.upper,places=8)
            else: self.assertIsNone(got['prediction_interval'])
    def test_invalid(self):
        engine=HDHIOccupancyInference(); hist=pd.Series([2]*28,index=pd.date_range('2019-01-01',periods=28))
        args=dict(origin_date='2019-01-28',horizon_days=1,occupancy_history=hist,active_stay_ages=[0,1])
        for change in ({'horizon_days':2},{'active_stay_ages':[1]},{'active_stay_ages':[-1,1]},{'origin_date':'2019-01-27'},{'occupancy_history':hist.drop(hist.index[3])}):
            with self.assertRaises(ValueError): engine.predict(**(args|change))
if __name__=='__main__': unittest.main()
