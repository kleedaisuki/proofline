from collections.abc import Sequence
from typing import ClassVar

from proofline.graph.ir import OpNode

class Phase:
    FORWARD: ClassVar[Phase]
    TRAIN_STORE: ClassVar[Phase]
    TRAIN_REMAT: ClassVar[Phase]
    PERSISTENT_FORWARD: ClassVar[Phase]
    PERSISTENT_TRAIN: ClassVar[Phase]

class Machine:
    def __init__(
        self, throughput: float, bandwidth: float, step_seconds: float, dispatch_seconds: float
    ) -> None: ...

class Estimate:
    forward_work: float
    backward_work: float
    forward_steps: float
    backward_steps: float
    forward_floor: float
    forward_stages: float
    forward_eager: float
    work: float
    steps: float
    compulsory: float
    minimum_io: float
    stage_traffic: float
    floor: float
    stages: float
    compute_seconds: float
    memory_seconds: float
    tiled_seconds: float
    serial_seconds: float
    preferred_recomputations: int

class Plan:
    def __init__(
        self,
        nodes: Sequence[OpNode],
        inputs: float,
        parameters: float,
        outputs: float,
        weight_scale: float = ...,
        activation_scale: float = ...,
        parameter_reads: Sequence[float] = ...,
    ) -> None: ...
    def evaluate(self, machine: Machine, phase: Phase) -> Estimate: ...
    def sweep(self, machines: Sequence[Machine], phase: Phase) -> list[Estimate]: ...

def gemm_io(
    m: float, n: float, k: float, batch: float, b_elem: float, compulsory_q: float, sm_sram_bytes: float
) -> float: ...
def sdpa_io(
    b_heads: float,
    n_q: float,
    n_kv: float,
    d: float,
    b_elem: float,
    compulsory_q: float,
    sm_sram_bytes: float,
    is_causal: bool = ...,
) -> float: ...
