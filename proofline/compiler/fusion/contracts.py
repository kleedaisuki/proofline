"""Fusion planning: contracts."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from proofline._compat import publish_records
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU, dtype_bytes


def _fmt_shape(shape: Sequence[int] | None) -> str:
    if not shape:
        return "[]"
    return "[" + ",".join(str(int(s)) for s in shape) + "]"


def _fmt_shape_mermaid(shape: Sequence[int] | None) -> str:
    if not shape:
        return "scalar"
    return "x".join(str(int(s)) for s in shape)


def _fmt_mb(nbytes: float) -> str:
    if not math.isfinite(nbytes) or nbytes < 0.0:
        nbytes = 0.0
    if nbytes >= 1e6:
        return f"{nbytes / 1e6:.2f} MB"
    if nbytes >= 1e3:
        return f"{nbytes / 1e3:.1f} KB"
    return f"{nbytes:.0f} B"


def _sanitize_mermaid_label(text: str) -> str:
    """Encode any label safely for Mermaid `["..."]` nodes and `|"..."|` edges while preserving Unicode."""
    s = str(text)
    s = s.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    for arrow in ("-.->", "-->", "==>", "->"):
        s = s.replace(arrow, " to ")
    s = s.replace('"', "'").replace("`", "'")
    s = s.replace("|", "/").replace(";", ",").replace("#", "_")
    for ch in ("[", "]", "(", ")", "{", "}", "<", ">"):
        s = s.replace(ch, " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s or "op"


def _max_warps_per_sm(device: GPU) -> int:
    return get_arch_capability(device).max_warps_per_sm


def _ensure_all_finite(obj: Any) -> Any:
    """Recursively verify/normalize all floats in the blueprint dict are strictly finite."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite numeric value in blueprint output: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {k: _ensure_all_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_ensure_all_finite(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_ensure_all_finite(v) for v in obj)
    return obj


def _validate_device_and_params(
    device: GPU,
    dtype: str,
    max_regs_per_thread: Any,
    max_halo_overhead_pct: Any,
    max_halo_radius: Any,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Validate blueprint configuration & hardware metrics; raise ValueError on invalid inputs."""
    if (
        isinstance(max_regs_per_thread, bool)
        or not isinstance(max_regs_per_thread, int)
        or max_regs_per_thread <= 0
    ):
        raise ValueError(f"max_regs_per_thread must be a positive integer, got {max_regs_per_thread!r}")
    if (
        isinstance(max_halo_overhead_pct, bool)
        or not isinstance(max_halo_overhead_pct, (int, float))
        or not math.isfinite(float(max_halo_overhead_pct))
        or float(max_halo_overhead_pct) < 0.0
    ):
        raise ValueError(f"max_halo_overhead_pct must be a finite number >= 0, got {max_halo_overhead_pct!r}")
    if max_halo_radius is not None:
        if isinstance(max_halo_radius, bool) or not isinstance(max_halo_radius, int) or max_halo_radius < 0:
            raise ValueError(f"max_halo_radius must be an integer >= 0, got {max_halo_radius!r}")

    b_elem = float(dtype_bytes(dtype))
    f_tc = float(device.peak_flops(dtype))
    f_alu = float(device.peak_flops("fp32"))
    f_sfu = float(device.sfu_flops())
    bw = float(device.BW)
    tau_g = float(device.tau_graph)
    tau_e = float(device.eager_tau)
    l2_b = float(device.l2_bytes)
    smem_kb = float(device.smem_per_sm_kb)
    regfile_kb = float(device.regfile_per_sm_kb)
    sm_count = int(device.sm_count)

    for label, val in (
        ("dtype_bytes", b_elem),
        ("peak_flops(dtype)", f_tc),
        ("peak_flops(fp32)", f_alu),
        ("sfu_flops", f_sfu),
        ("BW", bw),
        ("smem_per_sm_kb", smem_kb),
        ("regfile_per_sm_kb", regfile_kb),
    ):
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(
                f"Invalid device metric {label}={val!r} on device {device.name!r} (must be finite and > 0)"
            )
    for label, val in (("tau_graph", tau_g), ("eager_tau", tau_e), ("l2_bytes", l2_b)):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(
                f"Invalid device metric {label}={val!r} on device {device.name!r} (must be finite and >= 0)"
            )
    if sm_count <= 0:
        raise ValueError(f"Invalid device sm_count={sm_count!r} on device {device.name!r} (must be > 0)")

    return b_elem, f_tc, f_alu, f_sfu, bw, tau_g, tau_e, l2_b, smem_kb


@dataclass
class KernelContract:
    """PipeLink-inspired per-kernel SM resource, tile, and dataflow contract."""

    kernel_id: str
    title: str
    backend: str  # "cublas" | "triton_sram_2d_tile" | "flash_attention" | "triton_global_fft" | "triton_global_barrier" | "triton_fused"
    op_ids: list[int]
    op_names: list[str]
    inputs: list[str]
    outputs: list[str]
    on_the_fly_recompute: list[str] = field(default_factory=list)
    tile_config: dict[str, Any] = field(default_factory=dict)
    est_smem_kb: float = 0.0
    smem_limit_kb: float = 128.0
    est_regs_per_thread: int = 32
    est_occupancy_pct: float = 50.0
    register_spill_risk: str = "low"  # "low" | "medium" | "high"
    infeasible: bool = False
    hbm_bytes_unfused: float = 0.0
    hbm_bytes_fused: float = 0.0
    W_GFLOP: float = 0.0
    T_unfused_us: float = 0.0
    T_fused_us: float = 0.0
    notes: list[str] = field(default_factory=list)
    fp_error_bound: dict[str, Any] = field(default_factory=dict)


publish_records("proofline.fusion_blueprint", KernelContract)
