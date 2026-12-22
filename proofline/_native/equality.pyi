from collections.abc import Mapping, Sequence
from typing import Any

from proofline._native.dispatch import LaunchPolicy, LaunchTarget
from proofline.discovery.policies import NodeCost, StabilityModel
from proofline.discovery.tensor_expression import EClassMeta, ENode

class ErrorBudget:
    def __init__(
        self,
        eps: float,
        accum_eps: float,
        max_finite: float,
        tolerance: float,
        matrix_size: float,
        condition: float,
        ratio: float,
        dtype: str,
        /,
    ) -> None: ...
    storage_epsilon: float
    tolerance: float
    format: str

class Stability:
    algorithm: str
    amplification: float
    relative_error: float
    overflow: bool
    stable: bool

def assess(
    model: StabilityModel, algorithm: str, budget: ErrorBudget, leaf_size: float, /
) -> Stability: ...

class Assessment:
    work: float
    traffic: float
    kernels: float
    wall_us: float
    stability: Stability

class Rejected:
    op: str
    unstable: bool
    assessment: Assessment

class Discovery:
    candidate: Assessment
    baseline: Assessment
    rejected: list[Rejected]
    classes: int
    nodes: int
    applications: int
    root: int
    terms: list[tuple[str, tuple[int, ...], str, tuple[int, ...], bool]]

class SearchPolicy:
    def __init__(
        self,
        rules: Mapping[str, Any],
        costs: Mapping[str, NodeCost],
        amplification: Mapping[str, StabilityModel],
        /,
    ) -> None: ...
    def discover(
        self,
        terms: Sequence[ENode],
        metadata: Sequence[EClassMeta],
        root: int,
        budget: ErrorBudget,
        precompute: bool,
        max_nodes: int,
        throughput: float,
        bandwidth: float,
        element_bytes: float,
        target: LaunchTarget,
        launch: LaunchPolicy,
        /,
    ) -> Discovery: ...
