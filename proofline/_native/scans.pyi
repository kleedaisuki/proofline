from collections.abc import Mapping, Sequence
from typing import Any

from proofline._native.dispatch import LaunchPolicy, LaunchTarget
from proofline._native.monoids import Boundary, Branch, Cut, Reduction
from proofline.discovery.policies import ScanCost

class Chunk:
    size: int
    blocks: int
    work: float
    traffic: float
    scratch: float
    wall_us: float
    feasible: bool

class Alternative:
    scheme: int
    depth: int
    wall_us: float
    feasible: bool

class Selection:
    chunks: list[Chunk]
    preferred_chunk: int
    alternatives: list[Alternative]
    winner: int

class Search:
    def __init__(
        self,
        rules: Mapping[str, Any],
        sequential: ScanCost,
        blelloch: ScanCost,
        chunked: ScanCost,
        /,
    ) -> None: ...
    def plan(
        self,
        batch: int,
        length: int,
        hidden: int,
        state: int,
        item: float,
        throughput: float,
        bandwidth: float,
        shared: float,
        target: LaunchTarget,
        policy: LaunchPolicy,
        /,
    ) -> Selection: ...

class CheckpointPlan:
    cuts: list[Cut]
    winner: int
    traffic_ratio: float
    time_ratio: float

def choose_checkpoint(
    reduction: Reduction,
    branches: Sequence[Branch],
    boundaries: Sequence[Boundary],
    throughput: float,
    bandwidth: float,
    reference: int,
    /,
) -> CheckpointPlan: ...
