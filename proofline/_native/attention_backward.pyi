from collections.abc import Sequence
from typing import Final

from proofline.compiler.fusion.attention_contract import FlashInputs

from .attention_forward import Allocation, Target

class Reduction:
    adds: Final[float]
    traffic: Final[float]
    duration_us: Final[float]

class Gradients:
    query: Final[bool]
    key: Final[bool]
    value: Final[bool]
    mask: Final[bool]

class BackwardPlan:
    allocation: Final[Allocation]
    pairs: Final[int]
    row_domain: Final[str]
    active: Final[Gradients]
    partial: Final[Gradients]
    empty: Final[bool]
    empty_write_bytes: Final[float]
    empty_us: Final[float]
    wave_efficiency: Final[float]
    reduction_occupancy: Final[float]
    packed_score_width: Final[float]
    lse_bytes: Final[float]
    query_bytes: Final[float]
    reread_bytes: Final[float]
    query_part: Final[float]
    key_part: Final[float]
    value_part: Final[float]
    mask_part: Final[float]
    tensor: Final[float]
    alu: Final[float]
    sfu: Final[float]
    traffic: Final[float]
    baseline_traffic: Final[float]
    duration_us: Final[float]
    baseline_us: Final[float]
    key_group: Final[int]
    value_group: Final[int]
    blocks: Final[int]
    mask_writers: Final[int]
    ctas: Final[int]
    row_ctas: Final[int]
    broadcast_axes: Final[list[int]]
    preprocess: Final[Reduction]
    query_merge: Final[Reduction]
    kv_merge: Final[Reduction]
    mask_merge: Final[Reduction]

def plan(
    target: Target,
    inputs: FlashInputs,
    *,
    mask_shape: Sequence[int],
    grad: tuple[bool, bool, bool, bool],
    baseline_bytes: float,
    baseline_kernels: int,
    max_registers: int,
    backward_ratio: float,
) -> BackwardPlan: ...
