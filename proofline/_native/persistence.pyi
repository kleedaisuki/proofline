from typing import ClassVar

from .assessment import SpeedupClaims

class PersistentClaim:
    ABSENT: ClassVar[PersistentClaim]
    YES: ClassVar[PersistentClaim]
    NO: ClassVar[PersistentClaim]
    INVALID: ClassVar[PersistentClaim]

class PersistentFacts:
    def __init__(self) -> None: ...
    applicable: bool
    multiple_stages: bool
    work: PersistentClaim
    raw_feasible: PersistentClaim
    certified_feasible: PersistentClaim
    certified_bounds: PersistentClaim
    certified_sequential: PersistentClaim
    latency_us: float | None
    hbm_mb: float | None
    sequential_us: float | None
    floor_us: float | None
    invalid_floor: bool
    null_display_floor: bool
    certified_ratio_declared: bool
    speedups: SpeedupClaims

class PersistentDecision:
    @property
    def applicable(self) -> bool: ...
    @property
    def include(self) -> bool: ...
    @property
    def structural(self) -> bool: ...
    @property
    def certified(self) -> bool: ...
    @property
    def bounds(self) -> bool: ...
    @property
    def sequential_bounds(self) -> bool: ...
    @property
    def upstream_veto(self) -> bool: ...
    @property
    def has_work(self) -> bool: ...
    @property
    def floor_us(self) -> float | None: ...
    @property
    def latency_us(self) -> float | None: ...
    @property
    def hbm_mb(self) -> float | None: ...
    @property
    def sequential_us(self) -> float | None: ...
    @property
    def speedup(self) -> float | None: ...

def certify_persistent(facts: PersistentFacts) -> PersistentDecision: ...

class PersistentScope:
    def __init__(
        self,
        floor_us: float,
        has_work: bool,
        valid_work: bool,
        inference: bool,
        budget_active: bool,
        kernel_depth: bool,
    ) -> None: ...

def assess_persistent(
    facts: PersistentFacts, scope: PersistentScope
) -> PersistentDecision: ...
