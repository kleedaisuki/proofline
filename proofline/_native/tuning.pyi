from collections.abc import Sequence
from enum import Enum

class Candidate:
    def __init__(
        self,
        id: str,
        revision: str,
        estimated_us: float,
        components: Sequence[float] | None,
        /,
    ) -> None: ...

class TrialKey:
    session_id: str
    candidate_id: str
    revision: str
    def __init__(
        self, session_id: str, candidate_id: str, revision: str, /
    ) -> None: ...

class Trial:
    key: TrialKey
    predicted_us: float

class Batch:
    trials: list[Trial]
    pending: int
    neighbor_slots: int

class Observation:
    parity_passed: bool
    ptx_blocked: bool
    evidence_id: str
    def __init__(
        self,
        key: TrialKey,
        measured_us: float,
        parity_passed: bool,
        ptx_blocked: bool,
        evidence_id: str,
        /,
    ) -> None: ...

class Stop(Enum):
    CONTINUE = ...
    STOP_BUDGET_REACHED = ...
    STOP_NEAR_MODEL_FLOOR = ...
    STOP_DIMINISHING_RETURNS = ...

class Receipt:
    round: int
    promoted: bool
    replayed: bool
    stop: Stop

class Progress:
    round: int
    stagnant: int
    winner: str | None
    best_us: float | None
    efficiency: float
    stop: Stop

class Calibration:
    ratios: list[float]
    scale: float
    factors: list[float]
    scalar_error_pct: float | None
    physical_error_pct: float | None
    use_physical: bool
    def forecast(self) -> Forecast: ...

class ProposalWindow:
    def __init__(
        self,
        session_id: str,
        round: int,
        limit: int,
        running: bool,
        has_winner: bool,
        forecast: Forecast,
        /,
    ) -> None: ...
    def rank(
        self, pending: Sequence[Candidate], size: int, preview: bool, /
    ) -> Batch: ...

class Forecast:
    def __init__(self, scale: float, factors: Sequence[float] | None, /) -> None: ...
    def predict(self, candidate: Candidate, /) -> float: ...

class TuningSession:
    progress: Progress
    def __init__(
        self,
        session_id: str,
        floor_us: float,
        efficiency: float,
        budget: int,
        patience: int,
        options: tuple[float, float, float, float, int],
        candidates: Sequence[Candidate],
        observations: Sequence[Observation],
        /,
    ) -> None: ...
    def add(self, candidate: Candidate, /) -> None: ...
    def observe(self, rows: Sequence[Observation], /) -> list[Receipt]: ...
    def calibration(self) -> Calibration: ...
    def next_batch(self, size: int, preview: bool = ...) -> Batch: ...

class Family(Enum):
    PRODUCTS = ...
    ATTENTION = ...
    OTHER = ...

class Parameter(Enum):
    ROWS = ...
    COLUMNS = ...
    WARPS = ...
    STAGES = ...
    PERSISTENT = ...
    SPLITS = ...
    FAST_MATH = ...
    REGISTERS = ...

def neighbors(
    family: Family,
    seed: tuple[int, int, int, int, int, int, bool, bool],
    ladders: tuple[
        Sequence[int], Sequence[int], Sequence[int], Sequence[int], Sequence[int]
    ],
    /,
) -> list[tuple[Parameter, int, bool]]: ...
def lower_registers(registers: int, cliffs: Sequence[int], /) -> int: ...
