from collections.abc import Sequence

from .nongemm import Machine
from .occupancy import Limits

class Search:
    def __init__(
        self,
        machine: Machine,
        limits: Limits,
        block_m: Sequence[int],
        block_n: Sequence[int],
        block_k: Sequence[int],
        warps: Sequence[int],
        stages: Sequence[int],
        reserve: int,
        cap: int,
        activation_bytes: float,
        weight_bytes: float,
        /,
    ) -> None: ...

class Choice:
    block_m: int
    block_n: int
    block_k: int
    strategy: int
    warps: int
    stages: int
    registers: int
    resident: int
    smem_bytes: float
    occupancy_pct: float
    seconds: float
    waste: float
    efficiency: float
    binding: int

class Plan:
    useful_flops: float
    weight_bytes: float
    compulsory_bytes: float
    floor_seconds: float
    feasible: int
    register_rejections: int
    shared_rejections: int
    residency_rejections: int
    attempted: int
    choices: list[Choice]
    best_by_strategy: list[Choice | None]

def search(
    q: Search, hidden: int, ffn: int, gated: bool, counts: Sequence[int], top_k: int, /
) -> Plan: ...
