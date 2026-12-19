"""Illustrative financial scenarios, independent of historical penalty avoidance."""
import math
from numbers import Real


def estimate_financial_impact(staffed_beds=150, current_occupancy_pct=70,
                              target_occupancy_pct=75, revenue_per_bed_day=5000,
                              contribution_margin_pct=30, other_savings=50000,
                              software_cost=25000, days=30, implementation_cost=0):
    inputs = dict(locals())
    for key, value in inputs.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(key)
    for key in ('staffed_beds', 'days'):
        if not isinstance(inputs[key], int) or inputs[key] <= 0:
            raise ValueError(key)
    if not 0 <= current_occupancy_pct <= target_occupancy_pct <= 100:
        raise ValueError('occupancy percentages')
    if contribution_margin_pct > 100:
        raise ValueError('contribution margin')
    extra = staffed_beds * days * (target_occupancy_pct-current_occupancy_pct)/100
    revenue = extra * revenue_per_bed_day
    contribution = revenue * contribution_margin_pct/100
    cost = software_cost + implementation_cost
    net = contribution + other_savings - cost
    return dict(inputs=inputs, additional_occupied_bed_days=extra,
                incremental_gross_revenue=revenue, incremental_contribution=contribution,
                total_program_cost=cost, net_modeled_benefit=net,
                scenario_roi_pct=100*net/cost if cost else None,
                currency='INR', is_simulation=True,
                warnings=['Assumes sufficient demand and achievable occupancy improvement.',
                          'Other savings must not duplicate contribution margin or historical penalty avoidance.',
                          'Not validated hospital revenue, savings or ROI.'])
