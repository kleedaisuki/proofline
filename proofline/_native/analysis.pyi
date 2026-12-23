from collections.abc import Sequence
from typing import ClassVar, Final

from . import graph, stages
from .profile import ResourceProfile

class Analysis:
    estimate: Final[graph.Estimate]
    binding: Final[str]
    backward_to_forward_work: Final[float]
    maximum_throughput: Final[float]
    stage_throughput: Final[float]

class TraceCheck:
    estimate: Final[stages.Estimate]
    trace_error: Final[str | None]
    stage_count: Final[int]
    fusion_gain: Final[float]
    complete: Final[bool]

class RankingMetric:
    FORWARD: ClassVar[RankingMetric]
    TRAIN: ClassVar[RankingMetric]
    EAGER: ClassVar[RankingMetric]
    ABSOLUTE: ClassVar[RankingMetric]

class RankedCheck:
    index: Final[int]
    result: Final[TraceCheck]
    seconds: Final[float]
    relative_to_best: Final[float | None]

def dag_target(profile: ResourceProfile, format: str) -> graph.Machine: ...
def stage_target(profile: ResourceProfile, format: str) -> stages.Machine: ...
def analyze(
    plan: graph.Plan, machine: graph.Machine, phase: graph.Phase, sram_ratio: float
) -> Analysis: ...
def sweep(
    plan: graph.Plan,
    machines: Sequence[graph.Machine],
    phase: graph.Phase,
    sram_ratio: float,
) -> list[Analysis]: ...
def check(
    trace: stages.Trace,
    machine: stages.Machine,
    policy: stages.Policy,
    trace_error: str | None = ...,
) -> TraceCheck: ...
def check_targets(
    trace: stages.Trace,
    machines: Sequence[stages.Machine],
    policy: stages.Policy,
    trace_error: str | None = ...,
) -> list[TraceCheck]: ...
def check_models(
    captures: Sequence[tuple[stages.Trace, stages.Machine, str | None]],
    policy: stages.Policy,
    metric: RankingMetric = ...,
) -> list[RankedCheck]: ...
