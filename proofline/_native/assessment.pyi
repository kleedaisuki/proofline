from typing import overload

class BudgetFacts:
    def __init__(self) -> None: ...
    caller_mb: float | None
    blueprint_mb: float | None
    upstream_mb: float | None
    training_mb: float | None
    invalid_upstream: bool
    upstream_budget_present: bool
    forward_only: bool
    step_present: bool
    step_complete: bool
    flagged_exceeded: bool
    planned_mb: float | None
    baseline_mb: float | None

class BudgetAssessment:
    any_budget: bool
    upstream_budget_present: bool
    upstream_mb: float | None
    upstream_budget_contradiction: bool
    candidate_budget_ok: bool
    baseline_budget_ok: bool
    budget_status: str

class SpeedupClaims:
    @overload
    def __init__(self) -> None: ...
    @overload
    def __init__(
        self,
        raw: list[float],
        displayed: list[float],
        legacy: list[float],
        withheld: bool,
        invalid: bool,
    ) -> None: ...
    raw: list[float]
    displayed: list[float]
    legacy: list[float]
    withheld: bool
    invalid: bool

class SpeedupAssessment:
    ok: bool
    withheld: bool

class BlueprintClaims:
    def __init__(self) -> None: ...
    whole_plan_feasible: bool
    has_work: bool
    include_backward: bool
    certified_feasible: bool
    bounds_consistent: bool
    fwd_bounds_consistent: bool
    unfused_time_declared: bool
    unfused_hbm_declared: bool
    unfused_us: float | None
    fused_us: float | None
    unfused_mb: float | None
    fused_mb: float | None
    step_unfused_us: float | None
    step_fused_us: float | None
    hbm_reduction_x: float | None
    budget: BudgetFacts
    forward: SpeedupClaims
    step: SpeedupClaims

class BlueprintAssessment:
    whole_plan_feasible: bool
    certified: bool
    fwd_speedup_x: float | None
    fwd_certified: bool
    step_speedup_x: float | None
    step_certified: bool
    hbm_reduction_x: float | None
    hbm_reduction_verified: bool
    budget: BudgetAssessment
    fwd_bounds_consistent: bool
    forward: SpeedupAssessment
    step: SpeedupAssessment

def bounds_consistent(value_us: float, floor_us: float, has_work: bool, /) -> bool: ...
def budget_tolerance_mb(mb: float, /) -> float: ...
def positive_ratio(
    numerator: float | None, denominator: float | None, /
) -> float | None: ...
def matches_serialized_ratio(
    declared: float, recomputed: float, is_raw: bool, digits: int = ...
) -> bool: ...
def assess_budget(facts: BudgetFacts, /) -> BudgetAssessment: ...
def assess_speedup(
    claims: SpeedupClaims, recomputed: float | None, /
) -> SpeedupAssessment: ...
def certify_blueprint(claims: BlueprintClaims, /) -> BlueprintAssessment: ...
