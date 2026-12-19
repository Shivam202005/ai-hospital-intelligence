"""Single-day staffed-bed scenario optimization; not clinical deployment."""
import math
from dataclasses import dataclass, asdict
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint

@dataclass(frozen=True)
class HospitalScenario:
    staffed_beds: int = 120
    physical_beds: int = 150
    surge_limit: int = 20
    staffing_limit: int = 15
    activation_cost: float = 1500
    shortage_penalty: float = 5000
    budget: float = 25000

    def __post_init__(self):
        for k in ('staffed_beds','physical_beds','surge_limit','staffing_limit'):
            v=getattr(self,k)
            if isinstance(v,bool) or not isinstance(v,int) or v<0: raise ValueError(k)
        if self.physical_beds<self.staffed_beds: raise ValueError('physical capacity')
        for k in ('activation_cost','shortage_penalty','budget'):
            v=getattr(self,k)
            if isinstance(v,bool) or not math.isfinite(v) or v<0: raise ValueError(k)
        if self.activation_cost<=0 or self.shortage_penalty<=0: raise ValueError('costs must be positive')

    @property
    def max_activation(self):
        return min(self.physical_beds-self.staffed_beds,self.surge_limit,self.staffing_limit,math.floor(self.budget/self.activation_cost))

def optimize_beds(requirement, scenario=HospitalScenario()):
    if isinstance(requirement,bool) or not math.isfinite(requirement) or requirement<0: raise ValueError('requirement')
    demand=math.ceil(requirement)
    gap=max(0,demand-scenario.staffed_beds)
    r=milp(c=[scenario.activation_cost,scenario.shortage_penalty],integrality=[1,1],bounds=Bounds([0,0],[min(gap,scenario.max_activation),gap]),constraints=LinearConstraint([[1,1]],[gap],[np.inf]))
    if not r.success: raise RuntimeError(r.message)
    x=int(round(r.x[0])); u=max(0,gap-x)
    assert 0<=x<=scenario.max_activation
    return dict(requirement=demand,activated_beds=x,remaining_shortage=u,activation_cost=x*scenario.activation_cost,objective=x*scenario.activation_cost+u*scenario.shortage_penalty,scenario=asdict(scenario),deployment_status='research_prototype')
