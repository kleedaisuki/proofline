from collections.abc import Sequence
from enum import Enum

class Evidence:
    ptx_errors: int
    verifier_failed: bool
    benchmark_failed: bool
    diagnosed_error: bool
    nondeterministic: bool
    local_memory: bool
    vector_share_pct: float | None
    bank_conflicts: bool
    sectors: float | None
    long_scoreboard_pct: float | None
    mio_throttle_pct: float | None
    wave_efficiency: float | None
    measured_us: float | None
    def compiled(self, rows: Sequence[tuple[bool, int]], /) -> None: ...

class Action(Enum):
    PTX = ...
    PARSE = ...
    NUMERICS = ...
    LOCATE = ...
    LAUNCH = ...
    COMPILED_SPILL = ...
    OCCUPANCY = ...
    LOCAL_SPILL = ...
    VECTORIZE = ...
    SWIZZLE = ...
    COALESCE = ...
    PIPELINE = ...
    FAST_MATH = ...
    SPLIT = ...

class Schedule:
    rows: int | None
    registers: int | None
    stages: int | None
    split_k: int | None
    def __init__(
        self,
        rows: int | None,
        registers: int | None,
        stages: int | None,
        split_k: int | None,
        /,
    ) -> None: ...

class Step:
    action: Action
    priority: int
    source: int
    saved_us: float
    before: Schedule
    after: Schedule

class Goal(Enum):
    FIX_CORRECTNESS_FIRST = ...
    STOP_NEAR_MODEL_FLOOR = ...
    APPLY_TOP_MUTATIONS = ...
    COLLECT_HARDWARE_EVIDENCE = ...

class Plan:
    goal: Goal
    efficiency: float | None
    headroom: float | None
    steps: list[Step]
    blocked_by_ptx: bool
    deterministic_reduction: bool
    persistent: bool

class LaunchReview:
    def __init__(
        self,
        current_us: float,
        current_tax_pct: float,
        recommended_us: float,
        switch_regime: bool,
        persistent: bool,
        /,
    ) -> None: ...

class Policy:
    def __init__(
        self,
        target_efficiency: float,
        upgrade_ratio: float,
        launch_tax_pct: float,
        register_limit: int,
        register_cliffs: Sequence[int],
        /,
    ) -> None: ...

def refine(
    evidence: Evidence, launch: LaunchReview, policy: Policy, seed: Schedule, /
) -> Plan: ...
