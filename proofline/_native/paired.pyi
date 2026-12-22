from collections.abc import Sequence

minimum_blocks: int
minimum_pairs: int

def probability(positive: int, negative: int, /) -> float: ...
def sign_test(
    baseline: Sequence[float], candidate: Sequence[float], /
) -> tuple[int, int, int, float]: ...
def parity(
    same: bool, warm: bool, timed: bool, effects: bool, reference: str, drift: bool, /
) -> tuple[bool, str]: ...
def exclusion(
    escaped: bool,
    device_audit: bool,
    stream: bool,
    delayed: bool,
    timed: bool,
    history_audit: bool,
    rng: bool,
    /,
) -> str: ...
def evidence_tier(
    parity: str, isolated: bool, unbound: bool, baseline_only: bool, /
) -> str: ...

class Confidence:
    def __init__(
        self,
        speedup: Sequence[float],
        mean_delta: Sequence[float],
        sign_p: float,
        positive: int,
        negative: int,
        conflicting: bool = ...,
    ) -> None: ...
    @property
    def significant(self) -> bool: ...
    @property
    def conflict(self) -> bool: ...
    @property
    def distinguishable(self) -> bool: ...

class Regression:
    def __init__(self, point: float, interval: Sequence[float] | None) -> None: ...

def assess_pair(
    count: int,
    parity: str,
    isolated: bool,
    bound: bool,
    regression: Regression | None,
    confidence: Confidence | None,
    max_regression: float | None,
) -> dict[str, bool | str]: ...
