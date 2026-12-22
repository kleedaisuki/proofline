from typing import Any, Sequence

from proofline.scheduling.gemm_domain import Axes, Gemm, Machine
from proofline.scheduling.policies import GemmPolicy, SpatialPolicy

Failure = tuple[str, dict[str, int], int, float, str]
Extent = tuple[int, int, int, int, int, float, float]
Point = tuple[int, int, int, float, int, int, int, float, float, float, float]
Rejected = tuple[int, int, int, float]

def search(
    problem: Gemm, machine: Machine, axes: Axes, policy: GemmPolicy, top_k: int, /
) -> tuple[
    list[dict[str, Any]],
    list[Failure],
    dict[str, int],
    int,
    int,
    int,
    tuple[int, float, float, float, float, float, float],
]: ...
def spatial(
    dimensions: tuple[int, int, int, int, int],
    element_bytes: float,
    max_registers: int,
    machine: Machine,
    policy: SpatialPolicy,
    extents: Sequence[Extent],
    /,
) -> tuple[list[Point], list[Rejected]]: ...
def grouped_reuse(
    tiles_m: int,
    tiles_n: int,
    row_bytes: float,
    col_bytes: float,
    sms: int,
    cache_bytes: float,
    policy: GemmPolicy,
    /,
) -> tuple[int, float]: ...
def partitions(tiles: int, iterations: int, workers: int, /) -> tuple[int, float, int]: ...
