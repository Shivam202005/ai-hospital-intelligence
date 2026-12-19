# Resource and finance integration contract

Research prototype; all capacity and financial inputs are hypothetical unless supplied by the hospital. Proposed routes, not implemented endpoints.

## POST /api/v1/optimization/beds
Call `src.optimization.hdhi_bed_optimization.optimize_beds(requirement, HospitalScenario(**scenario))`. Input requirement is a nonnegative target-day occupancy forecast, rounded upward internally. Scenario keys: staffed_beds, physical_beds, surge_limit, staffing_limit, activation_cost, shortage_penalty, budget. Costs are INR per target day. Return requirement, activated_beds, remaining_shortage (forecast-based), activation_cost, objective, scenario and deployment_status. Map invalid input to HTTP 422 and solver failure to 503. Display forecast source and horizon separately. No guaranteed safety or automatic activation. Shortage penalty is a modeled cost, not actual loss.

## POST /api/v1/finance/scenario
Call `src.optimization.hdhi_financial_scenario.estimate_financial_impact(**payload)`. Defaults: staffed_beds=150, current_occupancy_pct=70, target_occupancy_pct=75, revenue_per_bed_day=5000, contribution_margin_pct=30, other_savings=50000, software_cost=25000, days=30, implementation_cost=0. Savings and program costs refer to the entire specified period. ROI is net benefit divided by program cost, null when zero. Display warnings and simulation flag. Do not add historical penalty avoidance to this calculation. No real financial outcomes verified.

Historical replay: compare horizons separately; overlapping target dates must not be summed. Reconstructed occupancy is not unconstrained demand. Upper interval is not a guaranteed service level. No patient-level assignment or continuous staffing schedule. Human review required.
