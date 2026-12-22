from collections.abc import Sequence
from typing import Any

from proofline.compiler.fusion.policy import SpatialSearch
from proofline.compiler.fusion.spatial import SpatialFacts
from proofline.scheduling.gemm_domain import Machine
from proofline.scheduling.policies import SpatialPolicy

from .schedule import Extent, Point, Rejected

def extent(
    nodes: Sequence[SpatialFacts], plane: tuple[int, int], backward: bool, /
) -> tuple[int, int, int, float, list[list[int]], list[list[int]]]: ...

class SpatialModel:
    def __init__(
        self,
        nodes: Sequence[SpatialFacts],
        machine: Machine,
        policy: SpatialPolicy,
        fusion: SpatialSearch,
        element_bytes: float,
        limit: int,
        threads: int,
        /,
    ) -> None: ...
    def forward(
        self, ids: Sequence[int], /
    ) -> tuple[dict[str, Any], list[Extent], tuple[list[Point], list[Rejected]]]: ...
    def backward(
        self, ids: Sequence[int], spatial: bool, radius: int, registers: int, /
    ) -> dict[str, Any]: ...
