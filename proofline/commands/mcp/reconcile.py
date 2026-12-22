"""MCP schema and request adapter for proofline_reconcile."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.schema import _s
from proofline.config import effective_settings


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("analysis")
    return {
        "description": (
            "Reconcile Proofline's static/estimated optimization predictions against real Nsight Compute (`ncu --csv`), "
            "SASS disassembly (`cuobjdump --dump-sass`), TorchInductor/Triton cache artifacts, or `ptxas --verbose` logs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": _s("Optional PyTorch module spec to generate predictions for reconciliation"),
                "input_spec": _s("Required when target is provided"),
                "gpu": _s(default=policy["gpu"]),
                "dtype": _s(default=policy["dtype"]),
                "ncu_csv": _s("Path or raw text of Nsight Compute CSV"),
                "sass_dump": _s("Path or raw text of cuobjdump/nvdisasm SASS"),
                "inductor_cache": _s("Directory path for TorchInductor debug or .triton/cache"),
                "ptxas_log": _s("Path or raw text of ptxas --verbose output"),
                "target_kernel_name": _s("Optional kernel name to bind identity in NCU/SASS dumps"),
            },
            "anyOf": [{"required": [k]} for k in ("ncu_csv", "sass_dump", "inductor_cache", "ptxas_log")],
            "dependentRequired": {"target": ["input_spec"], "input_spec": ["target"]},
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.cli import _instantiate_model, parse_input_spec
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.compiler.optimizer import optimize_module
    from proofline.evidence.hw_evidence import reconcile_hardware_evidence

    policy: dict[str, Any] = effective_settings("analysis")

    allowed_r = description()["inputSchema"]["properties"]
    str_args: dict[str, str | None] = {}
    for k in allowed_r:
        if k in args:
            val = args[k]
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{k} must be a non-empty string when provided")
            str_args[k] = val
        else:
            str_args[k] = None
    if not any(str_args[k] is not None for k in ("ncu_csv", "sass_dump", "inductor_cache", "ptxas_log")):
        raise ValueError(
            "proofline_reconcile requires at least one of ncu_csv, sass_dump, inductor_cache, ptxas_log"
        )
    target: str | None = str_args["target"]
    input_spec: str | None = str_args["input_spec"]
    if (target is None) != (input_spec is None):
        raise ValueError("target and input_spec must be provided together in proofline_reconcile")
    gpu_spec = str_args["gpu"] or policy["gpu"]
    dtype = str_args["dtype"] or policy["dtype"]
    gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_reconcile")
    plan_opt: dict[str, Any] | None = None
    if target is not None and input_spec is not None:
        inp = parse_input_spec(input_spec, default_dtype=dtype)
        _lbl, mod = _instantiate_model(target, meta_init=True)
        plan_opt = optimize_module(mod, inp, gpu=gpu, dtype=dtype, depth="kernel")
    return reconcile_hardware_evidence(
        plan_opt,
        ncu_csv=str_args["ncu_csv"],
        sass_dump=str_args["sass_dump"],
        inductor_cache=str_args["inductor_cache"],
        ptxas_log=str_args["ptxas_log"],
        device=gpu,
        target_kernel_name=str_args["target_kernel_name"],
    )
