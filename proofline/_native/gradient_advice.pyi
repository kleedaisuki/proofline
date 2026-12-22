from collections.abc import Sequence
from typing import Any

class Step:
    activation_mb: float
    fused_us: float
    def __init__(
        self, infeasible: bool, activation_mb: float, fused_us: float
    ) -> None: ...

class Advice:
    infeasible: bool
    joint_headroom_us: float
    saved_mb: float
    dx_gflop: float
    dw_gflop: float
    dw_share: float
    recompute_us: float
    step_delta_us: float
    hbm_us: float
    compact_mb: float
    avoided_mb: float
    checkpoint_saving_us: float | None
    overlap_saving_us: float | None
    attention_saving_us: float | None
    spatial_saving_us: float | None
    compact_count: int
    infeasible_kernels: list[int]
    spatial_kernels: list[int]

def advise(
    *,
    store: Step,
    recompute: Step,
    unfused_us: float,
    backward_serial_us: float,
    backward_overlap_us: float,
    recompute_gflop: float,
    fp32_flops_per_second: float,
    bandwidth_bytes_per_second: float,
    weight_kernels: int,
    collapsed_attention: int,
    nodes: Sequence[Any],
    kernels: Sequence[dict[str, Any]],
    activations: Sequence[dict[str, Any]],
) -> Advice: ...
