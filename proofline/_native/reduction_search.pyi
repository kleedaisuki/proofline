from collections.abc import Sequence

from proofline.scheduling.nongemm_policy import Reduction, RowOperation

from .nongemm import Machine, WaveShape
from .occupancy import Limits

class Schedule:
    strategy: int
    threads: int
    split: int
    chunk: int | None
    vector: int
    shared_bytes: float
    registers: int
    reread: bool
    cache_hit: bool
    ctas: int
    occupancy: float
    cliff: int
    seconds: float
    binding: int
    def limiter(self, limits: Limits, /) -> str: ...

class Plan:
    ranked: Sequence[Schedule]
    winners: Sequence[Schedule | None]
    vector: int
    attempted: int
    feasible: int
    rejections: dict[str, int]
    traffic: float
    avoided_bytes: float
    alu: float
    first_scalar: float
    second_scalar: float
    floor_seconds: float
    capacity: tuple[int, int]

class Request:
    def __init__(
        self,
        machine: Machine,
        limits: Limits,
        operation: RowOperation,
        policy: Reduction,
        element_bytes: float,
        l2_bytes: float,
        register_limit: int,
        top_k: int,
        /,
    ) -> None: ...
    def search(self, rows: int, width: int, /) -> Plan: ...
    def projected(
        self,
        rows: int,
        width: int,
        elements: int,
        vector: int,
        shards: Sequence[tuple[int, int | None, int, WaveShape, float]],
        /,
    ) -> Plan: ...
