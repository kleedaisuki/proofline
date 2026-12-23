from collections.abc import Sequence
from typing import Final

from .expression import Expression

class Estimate:
    seconds: Final[float]
    floor: Final[float]
    work: Final[float]
    traffic: Final[float]
    compute: Final[float]
    memory: Final[float]
    serial: Final[float]
    guarded: Final[int]
    quantized: Final[int]

def allocate(
    layers: Sequence[Sequence[tuple[float, float]]],
    budgets: Sequence[float],
    buckets: int,
) -> list[list[int] | None]: ...
def sweep(
    nodes: Sequence[tuple[float, float, float, float, float, float, bool, bool]],
    formats: Sequence[tuple[float, float, float, float, float, float, float, bool]],
    activation_io: float,
    parameters: float,
    bandwidth: float,
    step: float,
) -> list[Estimate]: ...

class Prediction:
    work: Final[float]
    traffic: Final[float]
    compute: Final[float]
    memory: Final[float]
    sfu: Final[float]
    serial: Final[float]
    overhead: Final[float]
    total: Final[float]

class CostModel:
    def __init__(
        self,
        work: Expression,
        traffic: Expression,
        special: Expression,
        steps: Expression,
        throughput: Expression,
    ) -> None: ...
    def predict(
        self,
        rows: Sequence[tuple[Sequence[float], float, float]],
        bandwidth: float,
        step: float,
    ) -> list[Prediction]: ...
