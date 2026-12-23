"""Sample data-dependent model shapes under scoped trace assumptions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from proofline.config import settings
from proofline.hardware.devices import GPU
from proofline.serving.generation import default_device, serving_policy

if TYPE_CHECKING:
    from torch import nn

    from proofline.graph.custom_ops import CustomModuleSpec, CustomOpSpec


def trace_dynamic_module_bounds(
    model: nn.Module,
    input_spec: Any,
    gpu: GPU | None = None,
    *,
    dtype: Any = None,
    selectivity_ratios: Sequence[float] | None = None,
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec]
    | Sequence[CustomModuleSpec]
    | None = None,
) -> dict[str, Any]:
    """Trace a real PyTorch `nn.Module` containing `.item()`, `torch.nonzero`, `torch.where(cond)`,
    or boolean mask indexing `x[mask]` across parametric selectivity ratios on zero GPUs.
    """
    device: GPU = gpu or default_device()
    dtype = settings("analysis")["dtype"] if dtype is None else dtype
    from proofline.graph.custom_ops import dynamic_trace_context
    from proofline.graph.meter import analyze

    profiles: list[dict[str, Any]] = []
    if selectivity_ratios is None:
        selectivity_ratios = serving_policy().trace_selectivity
    for ratio in selectivity_ratios:
        with dynamic_trace_context(nonzero_ratio=float(ratio)) as policy:
            res: dict[str, Any] = analyze(
                model,
                input_spec,
                device,
                quiet=True,
                dtype=dtype,
                custom_ops=custom_ops,
                custom_modules=custom_modules,
            )
        profiles.append(
            {
                "nonzero_ratio": policy.nonzero_ratio,
                "scalar_default": policy.scalar_default,
                "ok": res["ok"],
                "error": res.get("error"),
                "T_stage_fwd_us": res["T_stage_fwd_us"],
                "T_abs_floor_fwd_us": res["T_abs_floor_fwd_us"],
                "W_GFLOP": res["W_GFLOP"],
                "Q_fused_MB": res["Q_fused_MB"],
                "n_stages": res["n_stages"],
                "dynamic_ops_used": res["dynamic_ops_used"],
            }
        )
    valid: list[dict[str, Any]] = [p for p in profiles if p["ok"]]
    return {
        "model": model.__class__.__name__,
        "device": device.name,
        "ok": len(valid) == len(profiles) and len(profiles) > 0,
        "T_min_us": min((p["T_stage_fwd_us"] for p in valid), default=0.0),
        "T_max_us": max((p["T_stage_fwd_us"] for p in valid), default=0.0),
        "dynamic_ops_detected": profiles[0]["dynamic_ops_used"] if profiles else {},
        "profiles": profiles,
    }
