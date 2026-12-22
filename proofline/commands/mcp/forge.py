"""MCP schema and request adapter for proofline_forge."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from proofline.commands.mcp.arguments import (
    _materialize_fx_inputs,
    _opt_nonempty_str,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.schema import (
    _FORGE_FAM_ENUM,
    _LAUNCH_MODE_ENUM,
    _OBJ,
    _RED_OP_ENUM,
    _act_branch,
    _b,
    _i,
    _n,
    _ns,
    _s,
)
from proofline.config import effective_settings


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("forge")
    properties: dict[str, Any] = {
        "action": _s(enum=list(_ACTIONS)),
        "gpu": _ns(default=policy["gpu"]),
        "kernel_est_us": _n(0.0),
        "kernel_floor_us": _n(gt=0.0),
        "measured_us": _n(gt=0.0),
        "num_kernels_in_chain": _i(1, default=policy["kernels"]),
        "static_shapes": _b(default=True),
        "has_host_sync": _b(default=False),
        "homogeneous_batch_launches": _b(default=False),
        "can_fuse_megakernel": _b(default=False),
        "smem_union_kb": _n(0.0),
        "regs_union": _i(1, 512),
        "family": _s(enum=_FORGE_FAM_ENUM),
        "dtype": _ns(default=policy["dtype"]),
        "backend": _s(enum=["triton", "cuda"], default=policy["backend"]),
        "include_launch_wrapper": _b(default=True),
        "max_regs_per_thread": _i(1, 255, default=policy["max_regs"]),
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
        "op_kind": _s(enum=_RED_OP_ENUM),
        "num_rows": _i(1),
        "hidden_dim": _i(1),
        "recurrent_steps": _i(2, 256),
        "num_experts": _i(1),
        "total_tokens": _i(1),
        "top_k_experts": _i(1),
        "ffn_dim": _i(1),
        "skew_factor": _n(1.0),
        "current_launch_mode": _s(enum=_LAUNCH_MODE_ENUM),
        "target_efficiency": _n(0.1, 1.0),
        "ptx_source": _ns(),
        "ptxas_log": _ns(),
        "ncu_csv": _ns(),
        "sass_dump": _ns(),
        "error_report": _OBJ,
        "bench_report": _OBJ,
        "schedule_hint": _OBJ,
        "target": _ns("PyTorch module factory spec ('file.py:Class(k=v)' or 'module:fn')"),
        "input_shape": _ns("Input tensor shape(s), e.g. '4,128' or '2,16,128;2,16,128'"),
        "max_rel_error": _n(
            gt=0.0, desc="Optional relative error budget for automatic mixed-precision planning"
        ),
        "fuse_fp8_epilogue": _b("Fuse blockwise FP8 quantization epilogue into GEMM kernels", default=False),
        "verify_cpu": _b("Verify lowered fused execution sequence against FP32 module on CPU", default=True),
        "out_path": _ns("Optional output file path to write combined runnable Triton Python module"),
    }

    return {
        "description": (
            "Launch-aware executable kernel synthesizer & closed-loop refinement engine: "
            "compare 6 dispatch regimes including CUDA Graph/PDL/grouped/megakernel ('launch'), "
            "synthesize AST-verified Triton/CUDA scaffolds with solved tiles + launch wrappers ('scaffold'), "
            "lower PyTorch FX modules into fused runnable Triton kernels with CPU parity ('fx_codegen'), "
            "or run a closed-loop mutation step from PTX/ptxas/SASS/NCU/parity/bench evidence ('iterate')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": ["action"],
            "allOf": [
                _act_branch(
                    "launch",
                    properties,
                    [
                        "kernel_est_us",
                        "gpu",
                        "num_kernels_in_chain",
                        "static_shapes",
                        "has_host_sync",
                        "homogeneous_batch_launches",
                        "can_fuse_megakernel",
                        "smem_union_kb",
                        "regs_union",
                    ],
                    req=["kernel_est_us"],
                ),
                _act_branch(
                    "scaffold",
                    properties,
                    [
                        "family",
                        "gpu",
                        "dtype",
                        "backend",
                        "include_launch_wrapper",
                        "static_shapes",
                        "max_regs_per_thread",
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
                        "op_kind",
                        "num_rows",
                        "hidden_dim",
                        "recurrent_steps",
                        "num_experts",
                        "total_tokens",
                        "top_k_experts",
                        "ffn_dim",
                        "skew_factor",
                    ],
                    req=["family"],
                ),
                _act_branch(
                    "iterate",
                    properties,
                    [
                        "kernel_floor_us",
                        "gpu",
                        "measured_us",
                        "current_launch_mode",
                        "num_kernels_in_chain",
                        "static_shapes",
                        "homogeneous_batch_launches",
                        "can_fuse_megakernel",
                        "target_efficiency",
                        "ptx_source",
                        "ptxas_log",
                        "ncu_csv",
                        "sass_dump",
                        "error_report",
                        "bench_report",
                        "schedule_hint",
                    ],
                    req=["kernel_floor_us"],
                ),
                _act_branch(
                    "fx_codegen",
                    properties,
                    [
                        "target",
                        "input_shape",
                        "gpu",
                        "dtype",
                        "max_rel_error",
                        "fuse_fp8_epilogue",
                        "verify_cpu",
                        "out_path",
                    ],
                    req=["target", "input_shape"],
                ),
            ],
            "additionalProperties": False,
        },
    }


def _launch(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.compiler.kernel_forge import plan_launch_strategy

    policy: dict[str, Any] = effective_settings("forge")
    if "kernel_est_us" not in args:
        raise ValueError("proofline_forge(launch) requires 'kernel_est_us'")
    gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", policy["gpu"]), command="proofline_forge")
    return plan_launch_strategy(
        _req_strict_float(args, "kernel_est_us", 0.0, min_val=0.0),
        gpu_o,
        num_kernels_in_chain=_req_strict_int(args, "num_kernels_in_chain", policy["kernels"], min_val=1),
        static_shapes=_req_strict_bool(args, "static_shapes", True),
        has_host_sync=_req_strict_bool(args, "has_host_sync", False),
        homogeneous_batch_launches=_req_strict_bool(args, "homogeneous_batch_launches", False),
        can_fuse_megakernel=_req_strict_bool(args, "can_fuse_megakernel", False),
        smem_union_kb=_req_strict_float(args, "smem_union_kb", 0.0, min_val=0.0)
        if "smem_union_kb" in args
        else None,
        regs_union=_req_strict_int(args, "regs_union", 1, min_val=1, max_val=512)
        if "regs_union" in args
        else None,
    )


def _scaffold(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.compiler.kernel_forge import synthesize_kernel_scaffold

    policy: dict[str, Any] = effective_settings("forge")
    fam = _req_nonempty_str(args, "family")
    gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", policy["gpu"]), command="proofline_forge")
    return synthesize_kernel_scaffold(
        fam,
        gpu_o,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        backend=_req_nonempty_str(args, "backend", policy["backend"]),
        include_launch_wrapper=_req_strict_bool(args, "include_launch_wrapper", True),
        static_shapes=_req_strict_bool(args, "static_shapes", True),
        max_regs_per_thread=_req_strict_int(
            args, "max_regs_per_thread", policy["max_regs"], min_val=1, max_val=255
        ),
        m=_req_strict_int(args, "m", policy["m"], min_val=1),
        n=_req_strict_int(args, "n", policy["n"], min_val=1),
        k=_req_strict_int(args, "k", policy["k"], min_val=1),
        batch=_req_strict_int(args, "batch", policy["batch"], min_val=1),
        num_q_heads=_req_strict_int(args, "num_q_heads", policy["heads"], min_val=1),
        num_kv_heads=_req_strict_int(args, "num_kv_heads", policy["kv_heads"], min_val=1),
        q_len=_req_strict_int(args, "q_len", policy["q_len"], min_val=1),
        kv_len=_req_strict_int(args, "kv_len", policy["kv_len"], min_val=1),
        head_dim=_req_strict_int(args, "head_dim", policy["head_dim"], min_val=1),
        causal=_req_strict_bool(args, "causal", True),
        op_kind=_req_nonempty_str(args, "op_kind", policy["op_kind"]),
        num_rows=_req_strict_int(args, "num_rows", policy["rows"], min_val=1),
        hidden_dim=_req_strict_int(args, "hidden_dim", policy["hidden"], min_val=1),
        recurrent_steps=_req_strict_int(args, "recurrent_steps", policy["steps"], min_val=2, max_val=256),
        num_experts=_req_strict_int(args, "num_experts", policy["experts"], min_val=1),
        total_tokens=_req_strict_int(args, "total_tokens", policy["tokens"], min_val=1),
        top_k_experts=_req_strict_int(args, "top_k_experts", policy["top_k_experts"], min_val=1),
        ffn_dim=_req_strict_int(args, "ffn_dim", policy["ffn"], min_val=1),
        skew_factor=_req_strict_float(args, "skew_factor", policy["skew"], min_val=1.0),
    )


def _iterate(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.compiler.kernel_forge import forge_iterate

    policy: dict[str, Any] = effective_settings("forge")
    if "kernel_floor_us" not in args:
        raise ValueError("proofline_forge(iterate) requires 'kernel_floor_us'")
    gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", policy["gpu"]), command="proofline_forge")
    for dict_k in ("error_report", "bench_report", "schedule_hint"):
        if dict_k in args and not isinstance(args[dict_k], dict):
            raise ValueError(f"{dict_k} must be an object if provided")
    for str_k in ("ptx_source", "ptxas_log", "ncu_csv", "sass_dump"):
        if str_k in args and (not isinstance(args[str_k], str) or not args[str_k].strip()):
            raise ValueError(f"{str_k} must be a non-empty string if provided")
    return forge_iterate(
        _req_strict_float(args, "kernel_floor_us", 1.0, min_val=0.0, exclusive_min=True),
        gpu_o,
        measured_us=_req_strict_float(args, "measured_us", 1.0, min_val=0.0, exclusive_min=True)
        if "measured_us" in args
        else None,
        current_launch_mode=_req_nonempty_str(args, "current_launch_mode", policy["launch_mode"]),
        num_kernels_in_chain=_req_strict_int(args, "num_kernels_in_chain", policy["kernels"], min_val=1),
        static_shapes=_req_strict_bool(args, "static_shapes", True),
        homogeneous_batch_launches=_req_strict_bool(args, "homogeneous_batch_launches", False),
        can_fuse_megakernel=_req_strict_bool(args, "can_fuse_megakernel", False),
        target_efficiency=_req_strict_float(
            args, "target_efficiency", policy["target_eff"], min_val=0.1, max_val=1.0
        ),
        ptx_source=args.get("ptx_source"),
        ptxas_log=args.get("ptxas_log"),
        ncu_csv=args.get("ncu_csv"),
        sass_dump=args.get("sass_dump"),
        error_report=args.get("error_report"),
        bench_report=args.get("bench_report"),
        schedule_hint=args.get("schedule_hint"),
    )


def _fx_codegen(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.cli import _instantiate_model
    from proofline.commands.application import _parse_single_gpu_spec

    policy: dict[str, Any] = effective_settings("forge")
    from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton

    gpu_o = _parse_single_gpu_spec(
        _req_nonempty_str(args, "gpu", policy["fx_gpu"]), command="proofline_forge"
    )
    out_path = _opt_nonempty_str(args, "out_path")
    out_abs: str | None = None
    if out_path is not None:
        out_abs = os.path.abspath(out_path)
        if os.path.isdir(out_abs):
            raise ValueError(f"'out_path' points to an existing directory: {out_path!r}")
    _lbl, mod = _instantiate_model(_req_nonempty_str(args, "target"), meta_init=False)
    ex_in = _materialize_fx_inputs(_req_nonempty_str(args, "input_shape"))
    rep_fx = lower_fx_module_to_triton(
        mod,
        ex_in,
        gpu_o,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        max_rel_error=_req_strict_float(args, "max_rel_error", 1e-2, min_val=0.0, exclusive_min=True)
        if "max_rel_error" in args
        else None,
        fuse_fp8_epilogue=_req_strict_bool(args, "fuse_fp8_epilogue", False),
        verify_cpu=_req_strict_bool(args, "verify_cpu", True),
    )
    if out_abs is not None:
        parent = os.path.dirname(out_abs)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_abs, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(str(rep_fx.get("combined_code", rep_fx.get("code", ""))))
        rep_fx = {**rep_fx, "out_path": out_abs}
    return rep_fx


_ACTIONS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "launch": _launch,
    "scaffold": _scaffold,
    "iterate": _iterate,
    "fx_codegen": _fx_codegen,
}


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    return _ACTIONS[_req_nonempty_str(args, "action")](args)
