"""MCP schema and request adapter for proofline_pareto."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from proofline.commands.mcp.arguments import (
    _materialize_fx_inputs,
    _opt_pos_float_list,
    _opt_strict_bool,
    _req_nonempty_str,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.schema import _INT64_MAX, _act_branch, _b, _i, _n, _ns, _s
from proofline.config import catalog, effective_settings


def description() -> dict[str, Any]:
    from proofline.discovery.precision_policy import Search, search_policy

    policy: dict[str, Any] = effective_settings("pareto")
    search: Search = search_policy()
    properties: dict[str, Any] = {
        "action": _s(enum=list(_ACTIONS)),
        "op_family": _s("Operator family", enum=list(catalog("precision_costs"))),
        "gpu": _ns(
            "Single GPU preset (e.g. 'h100', 'b200', 'rtx5090_measured') or profile .json",
            default=policy["gpu"],
        ),
        "input_bound": _n(
            gt=0.0,
            default=policy["input_bound"],
            desc="Peak input magnitude bound for overflow/rounding analysis",
        ),
        "outlier_ratio": _n(
            1.0, default=policy["outlier_ratio"], desc="Peak-to-RMS activation outlier ratio"
        ),
        "condition_number": _n(1.0, default=policy["condition_number"], desc="Operator condition number"),
        "error_budgets": {
            "type": "array",
            "minItems": 1,
            "items": _n(gt=0.0),
            "description": "Optional list of relative error budgets",
        },
        "max_rel_error": _n(gt=0.0, desc="Optional maximum relative error budget"),
        "min_sqnr_db": _n(-20.0, 240.0, desc="Optional minimum SQNR in dB"),
        "error_mode": _s(enum=["typical_rms", "worst_case", "empirical_rms"], default=policy["error_mode"]),
        "verify_cpu": _b("Run CPU reference fake-quantization simulation", default=search.verify_cpu),
        "sparsity_calibrated": _b(
            "Assume 2:4 sparse weights are calibrated", default=search.sparsity_calibrated
        ),
        "include_sparse": _b(default=search.include_sparse),
        "include_low_rank": _b(default=search.include_low_rank),
        "include_winograd": _b(default=search.include_winograd),
        "use_cuda_graph": _b("Model CUDA Graph launch costs", default=search.use_cuda_graph),
        "seed": _i(0, _INT64_MAX, default=policy["seed"]),
        "m": _i(1),
        "n": _i(1),
        "k": _i(1),
        "batch": _i(1),
        "num_q_heads": _i(1),
        "num_kv_heads": _i(1),
        "q_len": _i(1),
        "kv_len": _i(1),
        "head_dim": _i(1),
        "causal": _b(),
        "num_rows": _i(1),
        "hidden_dim": _i(1),
        "c_in": _i(1),
        "c_out": _i(1),
        "h": _i(1),
        "w": _i(1),
        "kernel_size": _i(1),
        "num_experts": _i(1),
        "total_tokens": _i(1),
        "top_k_experts": _i(1),
        "ffn_dim": _i(1),
        "target": _ns("PyTorch module factory spec ('file.py:Class(k=v)' or 'module:fn')"),
        "input_shape": _ns("Input tensor shape(s), e.g. '4,128' or '2,16,128;2,16,128'"),
        "verify_end_to_end_cpu": _b(
            "Verify composed mixed-precision module end-to-end on CPU", default=search.verify_end_to_end_cpu
        ),
        "auto_tighten": _b(
            "Automatically tighten layers if nonlinear coupling exceeds budget", default=search.auto_tighten
        ),
        "include_cast_boundary_cost": _b(
            "Include inter-layer cast boundary traffic cost in MCKP",
            default=search.include_cast_boundary_cost,
        ),
    }

    return {
        "description": (
            "Zero-GPU Error-Bounded Precision & Approximation Pareto optimizer: compute single-operator "
            "accuracy-vs-speedup Pareto frontiers with overflow/conditioning cliff gating across 9 op families "
            "('operator'), or solve whole-model per-layer mixed-precision MCKP with CPU end-to-end verification ('module')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": ["action"],
            "allOf": [
                _act_branch(
                    "operator",
                    properties,
                    [
                        "op_family",
                        "gpu",
                        "input_bound",
                        "outlier_ratio",
                        "condition_number",
                        "error_budgets",
                        "max_rel_error",
                        "min_sqnr_db",
                        "error_mode",
                        "verify_cpu",
                        "sparsity_calibrated",
                        "include_sparse",
                        "include_low_rank",
                        "include_winograd",
                        "use_cuda_graph",
                        "seed",
                        "m",
                        "n",
                        "k",
                        "batch",
                        "num_q_heads",
                        "num_kv_heads",
                        "q_len",
                        "kv_len",
                        "head_dim",
                        "causal",
                        "num_rows",
                        "hidden_dim",
                        "c_in",
                        "c_out",
                        "h",
                        "w",
                        "kernel_size",
                        "num_experts",
                        "total_tokens",
                        "top_k_experts",
                        "ffn_dim",
                    ],
                    req=["op_family"],
                ),
                _act_branch(
                    "module",
                    properties,
                    [
                        "target",
                        "input_shape",
                        "gpu",
                        "error_budgets",
                        "max_rel_error",
                        "min_sqnr_db",
                        "verify_end_to_end_cpu",
                        "auto_tighten",
                        "include_cast_boundary_cost",
                        "seed",
                    ],
                    req=["target", "input_shape"],
                ),
            ],
            "additionalProperties": False,
        },
    }


def _operator(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.discovery.accuracy_pareto import analyze_operator_pareto

    policy: dict[str, Any] = effective_settings("pareto")
    _int_shape_keys = (
        "m",
        "n",
        "k",
        "batch",
        "num_q_heads",
        "num_kv_heads",
        "q_len",
        "kv_len",
        "head_dim",
        "num_rows",
        "hidden_dim",
        "c_in",
        "c_out",
        "h",
        "w",
        "kernel_size",
        "num_experts",
        "total_tokens",
        "top_k_experts",
        "ffn_dim",
    )
    gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", policy["gpu"]), command="proofline_pareto")
    err_mode = _req_nonempty_str(args, "error_mode", policy["error_mode"])
    if err_mode not in ("typical_rms", "worst_case", "empirical_rms"):
        raise ValueError(
            f"'error_mode' must be 'typical_rms', 'worst_case', or 'empirical_rms', got {err_mode!r}"
        )
    shape_kw: dict[str, Any] = {}
    for sk in _int_shape_keys:
        if sk in args:
            shape_kw[sk] = _req_strict_int(args, sk, 1, min_val=1)
    for option in ("causal", "use_cuda_graph"):
        if option in args:
            shape_kw[option] = _opt_strict_bool(args, option)
    return analyze_operator_pareto(
        _req_nonempty_str(args, "op_family"),
        gpu_o,
        input_bound=_req_strict_float(
            args, "input_bound", policy["input_bound"], min_val=0.0, exclusive_min=True
        ),
        outlier_ratio=_req_strict_float(args, "outlier_ratio", policy["outlier_ratio"], min_val=1.0),
        condition_number=_req_strict_float(args, "condition_number", policy["condition_number"], min_val=1.0),
        error_budgets=_opt_pos_float_list(args, "error_budgets"),
        max_rel_error=_req_strict_float(args, "max_rel_error", 1e-2, min_val=0.0, exclusive_min=True)
        if "max_rel_error" in args
        else None,
        min_sqnr_db=_req_strict_float(args, "min_sqnr_db", 40.0, min_val=-20.0, max_val=240.0)
        if "min_sqnr_db" in args
        else None,
        error_mode=err_mode,
        verify_cpu=_opt_strict_bool(args, "verify_cpu"),
        sparsity_calibrated=_opt_strict_bool(args, "sparsity_calibrated"),
        include_sparse=_opt_strict_bool(args, "include_sparse"),
        include_low_rank=_opt_strict_bool(args, "include_low_rank"),
        include_winograd=_opt_strict_bool(args, "include_winograd"),
        seed=_req_strict_int(args, "seed", policy["seed"], min_val=0, max_val=_INT64_MAX),
        **shape_kw,
    )


def _module(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.cli import _instantiate_model
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.discovery.accuracy_pareto import solve_mixed_precision_pareto

    policy: dict[str, Any] = effective_settings("pareto")

    gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", policy["gpu"]), command="proofline_pareto")
    _lbl, mod = _instantiate_model(_req_nonempty_str(args, "target"), meta_init=False)
    ex_in = _materialize_fx_inputs(_req_nonempty_str(args, "input_shape"))
    return solve_mixed_precision_pareto(
        mod,
        ex_in,
        gpu_o,
        error_budgets=_opt_pos_float_list(args, "error_budgets"),
        max_rel_error=_req_strict_float(args, "max_rel_error", 1e-2, min_val=0.0, exclusive_min=True)
        if "max_rel_error" in args
        else None,
        min_sqnr_db=_req_strict_float(args, "min_sqnr_db", 40.0, min_val=-20.0, max_val=240.0)
        if "min_sqnr_db" in args
        else None,
        verify_end_to_end_cpu=_opt_strict_bool(args, "verify_end_to_end_cpu"),
        auto_tighten=_opt_strict_bool(args, "auto_tighten"),
        include_cast_boundary_cost=_opt_strict_bool(args, "include_cast_boundary_cost"),
        seed=_req_strict_int(args, "seed", policy["seed"], min_val=0, max_val=_INT64_MAX),
    )


_ACTIONS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "operator": _operator,
    "module": _module,
}


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    return _ACTIONS[_req_nonempty_str(args, "action")](args)
