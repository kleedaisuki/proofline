class Duration:
    def __init__(self, us: float | None, raw: bool) -> None: ...
    us: float | None
    raw: bool

class PhaseTotals:
    def __init__(
        self,
        fused: Duration,
        unfused_us: float | None,
        fused_mb: float | None,
        unfused_mb: float | None,
    ) -> None: ...
    fused: Duration
    unfused_us: float | None
    fused_mb: float | None
    unfused_mb: float | None

class BackwardSchedule:
    def __init__(
        self,
        overlapped: Duration,
        serial: Duration,
        dx: Duration,
        dw: Duration,
        kernels: int,
        displayed_kernels: int,
        longest_us: float | None,
        longest_raw_us: float | None,
        sum_us: float | None,
        explicit_zero: bool,
    ) -> None: ...
    overlapped: Duration
    serial: Duration
    dx: Duration
    dw: Duration
    kernels: int
    displayed_kernels: int
    longest_us: float | None
    longest_raw_us: float | None
    sum_us: float | None
    explicit_zero: bool

class StepBounds:
    def __init__(
        self,
        has_work: bool,
        forward: PhaseTotals,
        step: PhaseTotals,
        backward: BackwardSchedule,
        declared_unfused_time: bool,
        declared_unfused_traffic: bool,
    ) -> None: ...
    has_work: bool
    forward: PhaseTotals
    step: PhaseTotals
    backward: BackwardSchedule
    declared_unfused_time: bool
    declared_unfused_traffic: bool

class StepViolation:
    code: str
    actual: float | None
    required: float | None

def verify_step_bounds(facts: StepBounds, /) -> list[StepViolation]: ...
