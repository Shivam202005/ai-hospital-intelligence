import unittest
from dataclasses import replace
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/optimization'))
from hdhi_bed_optimization import HospitalScenario,optimize_beds
class TestBeds(unittest.TestCase):
    def test_reference(self):
        s=HospitalScenario(150,160,10,10,1500,5000,20000)
        r=optimize_beds(164,s); self.assertEqual((r['activated_beds'],r['remaining_shortage'],r['objective']),(10,4,35000))
    def test_exhaustive(self):
        for s in [HospitalScenario(),replace(HospitalScenario(),budget=0),replace(HospitalScenario(),shortage_penalty=1000),replace(HospitalScenario(),staffing_limit=0)]:
            for d in [0,119,120,121,135,164,200]:
                r=optimize_beds(d,s)
                expected=min(x*s.activation_cost+max(0,d-s.staffed_beds-x)*s.shortage_penalty for x in range(s.max_activation+1))
                self.assertAlmostEqual(r['objective'],expected)
    def test_invalid(self):
        for d in [-1,float('nan'),float('inf'),True]:
            with self.assertRaises(ValueError): optimize_beds(d)
        with self.assertRaises(ValueError): HospitalScenario(150,120)
