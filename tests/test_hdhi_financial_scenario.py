import unittest
from src.optimization.hdhi_financial_scenario import estimate_financial_impact

class TestFinance(unittest.TestCase):
    def test_reference(self):
        r=estimate_financial_impact()
        self.assertEqual(r['additional_occupied_bed_days'],225)
        self.assertEqual(r['incremental_gross_revenue'],1125000)
        self.assertEqual(r['net_modeled_benefit'],362500)
    def test_zero_cost(self):
        self.assertIsNone(estimate_financial_impact(software_cost=0)['scenario_roi_pct'])
    def test_no_improvement(self):
        self.assertEqual(estimate_financial_impact(target_occupancy_pct=70,other_savings=0)['net_modeled_benefit'],-25000)
    def test_invalid(self):
        for kw in [dict(days=0),dict(staffed_beds=True),dict(target_occupancy_pct=69),dict(contribution_margin_pct=101),dict(software_cost=float('nan')),dict(other_savings=-1)]:
            with self.assertRaises(ValueError): estimate_financial_impact(**kw)
