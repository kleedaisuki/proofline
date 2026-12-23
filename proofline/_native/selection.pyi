from enum import Enum

from . import assessment, persistence

class GraphWork(Enum):
    INVALID = ...
    EMPTY = ...
    NONZERO = ...

class PlanKind(Enum):
    BASELINE = ...
    LAYOUT = ...
    COMPILED = ...
    BLUEPRINT = ...
    PERSISTENT = ...

class ExecutionCost:
    latency_us: float
    hbm_mb: float
    def __init__(self, latency_us: float, hbm_mb: float) -> None: ...

class ExecutionScope:
    backward: bool
    evaluation: bool
    inference: bool
    kernel_depth: bool
    work: GraphWork
    floor_us: float
    forward_floor_us: float
    activation_budget_mb: float | None
    def __init__(
        self,
        *,
        backward: bool,
        evaluation: bool,
        kernel_depth: bool,
        work: GraphWork,
        floor_us: float,
        forward_floor_us: float,
        resolution_us: float,
        activation_budget_mb: float | None,
    ) -> None: ...

class TrainingProxy:
    def __init__(
        self,
        stages: ExecutionCost,
        node_count: int,
        graph_dispatch_s: float,
        eager_dispatch_s: float | None,
    ) -> None: ...

class PlanEstimates:
    def __init__(
        self,
        eager: ExecutionCost,
        canonical: ExecutionCost,
        proxy: TrainingProxy | None = None,
    ) -> None: ...

class ManifestReplay:
    def __init__(
        self,
        *,
        matches_dag: bool,
        portable: bool,
        portable_backward: bool,
        portable_has_work: bool,
    ) -> None: ...

class BlueprintOffer:
    def __init__(
        self,
        *,
        claims: assessment.BlueprintClaims,
        generated: bool,
        manifest_complete: bool,
        upstream_bounds_ok: bool,
        step_unfused_mb: float | None,
        step_fused_mb: float | None,
        replay: ManifestReplay | None,
    ) -> None: ...
    def has_training_costs(self) -> bool: ...

class SelectionRequest:
    scope: ExecutionScope
    def __init__(
        self,
        scope: ExecutionScope,
        estimates: PlanEstimates,
        blueprint: BlueprintOffer,
        persistent: persistence.PersistentFacts,
    ) -> None: ...

class PlanDecision:
    kind: PlanKind
    cost: ExecutionCost
    proxy: bool
    structural: bool
    feasible: bool
    budget_status: str
    issue: str | None
    alert: bool
    budget_verified: bool
    certified: bool
    speedup: float | None
    unconstrained_speedup: float | None

class BlueprintDecision:
    budget: assessment.BudgetAssessment
    present: bool
    forward_bounds_ok: bool
    speedup_conflict: bool
    speedup_withheld: bool
    budget_satisfied: bool | None
    planned_mb: float | None
    forward_speedup: float | None
    step_speedup: float | None

class Headroom:
    status: str
    captured_percent: float | None

class PlanSelection:
    candidates: list[PlanDecision]
    unconstrained: list[PlanKind]
    frontier: list[PlanKind]
    issue: str | None
    budget_evaluated: bool
    budget_requested: bool
    headroom: Headroom
    unconstrained_headroom: Headroom
    blueprint: BlueprintDecision
    persistent: persistence.PersistentDecision

def select_execution_plan(request: SelectionRequest) -> PlanSelection: ...
