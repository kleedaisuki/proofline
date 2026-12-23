from collections.abc import Mapping, Sequence

class RateRule:
    def __init__(
        self, source: str, scale: float, requires: str, multiplier: str, floor_at_base: bool, /
    ) -> None: ...

class RatePlan:
    def __init__(self, policies: Mapping[str, Sequence[RateRule]], /) -> None: ...
    def evaluate(self, channels: Mapping[str, float], base: float, /) -> dict[str, float]: ...

def score(
    work: float,
    traffic: float,
    steps: float,
    throughput: float,
    bandwidth: float,
    step_seconds: float,
    /,
) -> float: ...
def bound_by(
    work: float,
    traffic: float,
    steps: float,
    throughput: float,
    bandwidth: float,
    step_seconds: float,
    /,
) -> str: ...
def rank(
    rows: Sequence[tuple[float, float, float, float]], bandwidth: float, step_seconds: float, /
) -> list[tuple[int, float, str, float]]: ...
def fit_dispatch(
    counts: Sequence[float], residuals: Sequence[float], prior: float, /
) -> tuple[float, float]: ...
def fit_nonnegative(
    design: Sequence[Sequence[float]], residuals: Sequence[float], /
) -> list[float]: ...
