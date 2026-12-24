"""Mutable frontend graph records; compiling snapshots their numeric fields."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from proofline._compat import publish_records


@dataclass
class OpNode:
    id: int
    name: str
    kind: str
    W_fwd: float
    W_bwd_dx: float
    W_bwd_dw: float
    Q_fwd: float
    Q_bwd_store: float
    Q_bwd_remat: float
    Q_hk_fwd: float = 0.0
    Q_hk_bwd: float = 0.0
    act_save_bytes: float = 0.0
    remat_flops: float = 0.0
    tau_fwd: float = 1.0
    tau_bwd: float = 1.0
    parents: tuple[int, ...] = ()
    requires_grad_in: bool = True
    requires_grad_param: bool = True
    attrs: dict[str, Any] = field(default_factory=dict)
    compute_dtype: str = ""


@dataclass
class ComputeDAG:
    name: str
    nodes: list[OpNode]
    dtype: str = "fp32"
    param_bytes: float = 0.0
    input_bytes: float = 0.0
    output_bytes: float = 0.0
    notes: dict[str, Any] = field(default_factory=dict)
    diff_input_bytes: float = 0.0
    trainable_param_bytes: float = 0.0
    diff_output_bytes: float = 0.0


publish_records("proofline.autodiff_bounds", OpNode, ComputeDAG)
