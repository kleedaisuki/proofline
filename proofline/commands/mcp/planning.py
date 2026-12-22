"""Common graph-plan contract for blueprint and optimization tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from proofline.commands.mcp.arguments import (
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.schema import _RECOMPUTE_ENUM, _b, _i, _n, _s

if TYPE_CHECKING:
    from proofline.hardware.devices import GPU


def properties(policy: dict[str, Any]) -> dict[str, Any]:
    return {
        "target": _s("'file.py:Class(k=v)' or 'module:factory'"),
        "input_spec": _s("Input shape/spec e.g. '1,256,512' or '2,64,128,128'"),
        "gpu": _s(default=policy["gpu"]),
        "dtype": _s(default=policy["dtype"]),
        "eval_mode": _b("Defaults to false when include_backward=true, else true"),
        "include_backward": _b(default=False),
        "recompute_policy": _s(
            "Allowed only when include_backward=true (defaults to 'auto')", enum=_RECOMPUTE_ENUM
        ),
        "memory_budget_mb": _n(gt=0.0),
        "max_regs_per_thread": _i(1, 255, default=policy["max_regs"]),
    }


@dataclass(frozen=True, slots=True)
class GraphPlan:
    model: Any
    inputs: Any
    gpu: GPU
    dtype: str
    eval_mode: bool
    include_backward: bool
    recompute_policy: str
    memory_budget_mb: float | None
    max_regs_per_thread: int


def graph_plan(args: dict[str, Any], policy: dict[str, Any], command: str) -> GraphPlan:
    """Validate all policy dependencies before importing the user model."""
    from proofline.cli import _instantiate_model, parse_input_spec
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.graph.meter import _parse_dtype

    target: str = _req_nonempty_str(args, "target")
    input_spec: str = _req_nonempty_str(args, "input_spec")
    gpu_spec: str = _req_nonempty_str(args, "gpu", policy["gpu"])
    dtype: str = _req_nonempty_str(args, "dtype", policy["dtype"])
    _parse_dtype(dtype)
    include_backward: bool = _req_strict_bool(args, "include_backward", False)
    eval_mode: bool = _req_strict_bool(args, "eval_mode", not include_backward)
    if not include_backward and ("recompute_policy" in args or "memory_budget_mb" in args):
        raise ValueError("recompute_policy and memory_budget_mb require include_backward=true")
    recompute: Any = args.get("recompute_policy", "auto")
    if not isinstance(recompute, str) or recompute not in _RECOMPUTE_ENUM:
        raise ValueError(f"recompute_policy must be one of {_RECOMPUTE_ENUM}, got {recompute!r}")
    memory_budget_mb: float | None = (
        _req_strict_float(args, "memory_budget_mb", 0.0, min_val=0.0, exclusive_min=True)
        if "memory_budget_mb" in args
        else None
    )
    max_regs: int = _req_strict_int(args, "max_regs_per_thread", policy["max_regs"], min_val=1, max_val=255)
    gpu: GPU = _parse_single_gpu_spec(gpu_spec, command=command)
    inputs: Any = parse_input_spec(input_spec, default_dtype=dtype)
    model: Any
    _, model = _instantiate_model(target, meta_init=True)
    return GraphPlan(
        model=model,
        inputs=inputs,
        gpu=gpu,
        dtype=dtype,
        eval_mode=eval_mode,
        include_backward=include_backward,
        recompute_policy=recompute,
        memory_budget_mb=memory_budget_mb,
        max_regs_per_thread=max_regs,
    )
