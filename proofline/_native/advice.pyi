from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Final

from proofline.compiler.plans.policy import Pipeline
from proofline.graph.ir import ComputeDAG

from . import analysis, gemm_search, graph, profile

class Change:
    EPILOGUE: ClassVar[Change]
    SIBLINGS: ClassVar[Change]
    ATTENTION: ClassVar[Change]
    ALGEBRAIC: ClassVar[Change]
    RETILE: ClassVar[Change]
    LAYOUT: ClassVar[Change]
    REUSE: ClassVar[Change]
    PANEL: ClassVar[Change]
    SCATTER: ClassVar[Change]
    GRADIENT: ClassVar[Change]

class Recommendation:
    change: Final[Change]
    index: Final[int]
    saved_us: Final[float]
    share_percent: Final[float]

class Siblings:
    nodes: Final[list[int]]
    saved_bytes: Final[float]
    wave_seconds: Final[float]

class Starved:
    node: Final[int]
    shape: Final[list[int]]
    ctas: Final[int]
    occupancy: Final[float]
    recovered_us: Final[float]
    best: Final[tuple[str, tuple[int, int, int], int, int, float, float] | None]

class Advice:
    algebraic_ops: Final[int]
    algebraic_gflops: Final[float]
    ranked: Final[list[Recommendation]]
    current_us: Final[float]
    headroom_us: Final[float]
    speedup: Final[float]
    denominator_us: Final[float]
    spill_bytes: Final[float]
    siblings: Final[list[Siblings]]
    starved: Final[list[Starved]]
    small_panels: Final[int]
    scatters: Final[int]
    max_fan_in: Final[float]

class Policy:
    def __init__(self, pipeline: Pipeline, max_registers: int) -> None: ...

class Study:
    has_gemm: Final[bool]
    def __init__(
        self,
        dag: ComputeDAG,
        checked: analysis.TraceCheck,
        canonical: graph.Estimate,
        stats: Mapping[str, Any],
        layout: Mapping[str, Any],
    ) -> None: ...
    def recommend(
        self,
        profile: profile.ResourceProfile,
        format: str,
        policy: Policy,
        *,
        planner: gemm_search.GemmPlanner | None,
        eager: bool,
        backward: Sequence[float],
        joint: float,
    ) -> Advice: ...
