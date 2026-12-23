from typing import Any, TypeAlias

from proofline._native.schedule import Failure
from proofline.hardware.arch_specs import ArchCapability
from proofline.scheduling.gemm_domain import Machine
from proofline.scheduling.layout_policy import LayoutPolicy
from proofline.scheduling.policies import GemmPolicy

Ranking: TypeAlias = tuple[
    list[dict[str, Any]],
    list[Failure],
    dict[str, int],
    int,
    int,
    int,
    tuple[int, float, float, float, float, float, float],
]

class GemmDomain:
    witness: int | None
    attempted: int
    histogram: dict[str, int]
    def __len__(self) -> int: ...
    def points(self) -> list[tuple[float, float, int, float]]: ...
    def candidate(self, index: int, /) -> tuple[dict[str, Any], float]: ...

class GemmPlanner:
    def __init__(
        self,
        machine: Machine,
        capability: ArchCapability,
        atom: tuple[int, int, int],
        element: float,
        mma_rate: float,
        cache_rate: float,
        cache_bytes: float,
        tmem_bytes: float,
        policy: GemmPolicy,
        shared: LayoutPolicy,
        /,
    ) -> None: ...
    def search(
        self,
        m: int,
        n: int,
        k: int,
        batch: int,
        max_registers: int,
        top_k: int,
        split: bool,
        stream: bool,
        specialize: bool,
        exhaustive: bool,
        /,
    ) -> tuple[
        Ranking, int, int, tuple[int, int] | None, dict[int, dict[str, Any]]
    ]: ...
    def feasibility(
        self,
        m: int,
        n: int,
        k: int,
        batch: int,
        registers: int,
        minimum_occupancy: float,
        floor_us: float,
        target_us: float | None,
        /,
    ) -> GemmDomain: ...
