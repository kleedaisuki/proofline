"""
fx_triton_codegen -- General PyTorch FX Fused-Subgraph to Runnable Triton Code Generator (Zero-GPU).

Traces an arbitrary FX-traceable `torch.nn.Module` on CPU (without mutating model weights),
partitions its graph into acyclic fused executable kernel groups across 4 concrete lowering
families, applies optional per-layer mixed-precision schedules from `accuracy_pareto`,
emits AST-verified `@triton.jit` kernels + launchers + CUDA Graph runner + full stitched
`run_fused_module(...)`, estimates unfused vs fused HBM traffic and launch reductions, and
verifies end-to-end FP32 semantic parity on CPU.

Zero-NumPy and lazy-`torch` safe: importing this module does not import `torch` or `numpy`.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from proofline._utils import resolve_gpu as _resolve_gpu_shared
from proofline._utils import sanitize_json as _sanitize_json
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline.compiler.lowering.gemm import _emit_gemm_epilogue_kernel
from proofline.compiler.lowering.module import (
    _emit_combined_module,
    _emit_fx_expr_for_node,
)
from proofline.compiler.lowering.parity import _verify_cpu_semantic_parity
from proofline.compiler.lowering.partition import _node_fx_inputs, _partition_fx_graph
from proofline.compiler.lowering.patterns import _extract_sample_args, _node_tensor_meta
from proofline.compiler.lowering.pointwise import _emit_pointwise_dag_kernel
from proofline.compiler.lowering.precision import (
    _extract_layer_precision_map,
    _resolve_group_precision,
)
from proofline.compiler.lowering.reduction import _emit_rowwise_reduction_kernel
from proofline.compiler.lowering.traffic import _estimate_group_hbm_and_launches
from proofline.compiler.lowering.types import (
    LOWERING_PATTERNS,
    _check_ast_valid,
    _resolve_dtype,
    _safe_ident,
)
from proofline.config import effective_settings
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU


def _describe_group_ops(group: Mapping[str, Any], prec: Mapping[str, Any]) -> list[str]:
    pat = group["pattern"]
    if pat == "fused_gemm_epilogue":
        g = group["gemm"]
        ops = [f"{g['kind']}:{g['module_name']}" if g["module_name"] else str(g["kind"])]
        if g["bias_kind"] is not None:
            ops.append("bias_add")
        ops.extend(str(st["desc"]["op"]) for st in group["epilogue"])
        if prec.get("fuse_fp8_epilogue"):
            ops.append("fp8_quant_1x128")
        return ops
    if pat == "fused_rowwise_reduction":
        r = group["reduction"]
        ops: list[str] = []
        if group["residual_node"] is not None:
            ops.append("residual_add")
        base = f"{r['red_kind']}:{r['module_name']}" if r["module_name"] else f"{r['red_kind']}{'_decomposed' if r['decomposed'] else ''}"
        ops.append(base)
        ops.extend(str(st["desc"]["op"]) for st in group["epilogue"])
        return ops
    if pat == "fused_pointwise_dag":
        return [str(group["pw_descs"][n]["op"]) for n in group["nodes"]]
    node = group["node"]
    tgt = getattr(node.target, "__name__", str(node.target))
    return [f"{node.op}:{tgt}"]


def lower_fx_module_to_triton(
    model: Any,
    sample_input: Any,
    gpu: GPU | str | None = None,
    *,
    dtype: str | None = None,
    mixed_precision_plan: Mapping[str, Any] | None = None,
    max_rel_error: float | None = None,
    fuse_fp8_epilogue: bool = False,
    verify_cpu: bool = True,
) -> dict[str, Any]:
    """Trace an FX-compatible PyTorch `nn.Module`, partition into fused Triton kernels, and verify on CPU.

    Parameters
    ----------
    model : torch.nn.Module
        FX-traceable PyTorch module (weights are never mutated).
    sample_input : torch.Tensor | Sequence[torch.Tensor]
        Sample CPU input tensor(s) (or positive integer shape tuple) for ShapeProp & CPU parity check.
    gpu : GPU | str
        Target single-GPU preset name or `GPU` specification (default: `defaults.forge.fx_gpu`).
    dtype : str
        Default activation/compute precision (`"bf16"`, `"fp16"`, `"fp32"`, `"fp8_block"`, etc.).
    mixed_precision_plan : Mapping[str, Any] | None
        Optional output of `solve_mixed_precision_pareto(...)`, a single solution dict, or a
        direct `{layer_name: precision_override}` mapping applied per lowered kernel.
    max_rel_error : float | None
        Optional relative error budget; when provided and `mixed_precision_plan` is None,
        automatically invokes `solve_mixed_precision_pareto` when Linear/Conv layers exist.
    fuse_fp8_epilogue : bool
        If True, emits a fused blockwise 1x128 FP8 E4M3 scale+clamp+cast epilogue on GEMM kernels.
    verify_cpu : bool
        If True, executes the exact lowered fused-group execution sequence in FP32 on CPU against
        `model(sample_input)` and reports `cpu_semantic_parity`.
    """
    options: dict[str, Any] = effective_settings("forge")
    gpu = options["fx_gpu"] if gpu is None else gpu
    dtype = options["dtype"] if dtype is None else dtype
    import torch
    import torch.fx as fx
    import torch.nn as nn
    from torch.fx.passes.shape_prop import ShapeProp

    # Strict validation (reject bool-as-int, NaN/Inf, <=0, multi-GPU)
    dev = _resolve_gpu_shared(gpu, single_only=True, caller="fx_triton_codegen")
    cap = get_arch_capability(dev)
    base_dtype = _resolve_dtype(dtype)
    _strict_bool(fuse_fp8_epilogue, "fuse_fp8_epilogue")
    _strict_bool(verify_cpu, "verify_cpu")
    eps_budget: float | None = None
    if max_rel_error is not None:
        eps_budget = _strict_float(max_rel_error, "max_rel_error", min_val=0.0, exclusive_min=True)
    if not isinstance(model, nn.Module):
        raise ValueError(f"model must be a torch.nn.Module, got {type(model).__name__}")
    raw_args = _extract_sample_args(sample_input)
    cpu_args = tuple(t.detach().cpu() for t in raw_args)

    # Optionally solve mixed precision automatically when `max_rel_error` is given
    active_mp_plan = mixed_precision_plan
    if active_mp_plan is None and eps_budget is not None:
        try:
            from proofline.discovery.accuracy_pareto import solve_mixed_precision_pareto

            mp_in: Any = cpu_args[0] if len(cpu_args) == 1 else cpu_args
            active_mp_plan = solve_mixed_precision_pareto(
                model,
                mp_in,
                gpu=dev,
                error_budgets=[eps_budget],
                max_rel_error=eps_budget,
                verify_end_to_end_cpu=True,
            )
        except ValueError:
            # Module has no Linear/Conv2d (e.g., pure RMSNorm or pointwise SwiGLU) -> keep default precision + SFU flag
            active_mp_plan = None

    layer_prec_map, mp_summary = _extract_layer_precision_map(active_mp_plan, eps_budget)

    # Trace a deep copy on CPU without mutating original model weights or buffers
    try:
        model_copy = copy.deepcopy(model).cpu()
    except Exception:
        model_copy = model
    try:
        gm = fx.symbolic_trace(model_copy)
    except Exception as exc:
        raise ValueError(f"torch.fx.symbolic_trace failed on {type(model).__name__}: {exc}") from exc

    with torch.no_grad():
        ShapeProp(gm).propagate(*cpu_args)

    groups = _partition_fx_graph(gm)

    # Emit kernels, validate ASTs, and account HBM/launches
    kernel_entries: list[dict[str, Any]] = []
    emitted_records: list[dict[str, Any]] = []
    total_unfused_b = 0.0
    total_fused_b = 0.0
    total_unfused_k = 0
    total_fused_k = 0
    pattern_counts: dict[str, int] = {p: 0 for p in LOWERING_PATTERNS}
    any_mp_applied = False
    any_fp8_fused = False

    for idx, g in enumerate(groups):
        pat = g["pattern"]
        pattern_counts[pat] = pattern_counts.get(pat, 0) + 1
        kid = f"k{idx}_{pat}"
        fx_node_names = [n.name for n in g["nodes"]]
        prec = _resolve_group_precision(
            g.get("module_names") or (),
            fx_node_names,
            base_dtype,
            layer_prec_map,
            fuse_fp8_epilogue=fuse_fp8_epilogue,
            is_gemm=(pat == "fused_gemm_epilogue"),
            is_reduction=(pat == "fused_rowwise_reduction"),
            max_rel_error=eps_budget,
        )
        if prec["source"] == "mixed_precision_plan":
            any_mp_applied = True
        if prec["fuse_fp8_epilogue"]:
            any_fp8_fused = True

        if pat == "fused_gemm_epilogue":
            em = _emit_gemm_epilogue_kernel(g, kid, dev, prec)
            code_str = em["standalone_code"]
        elif pat == "fused_rowwise_reduction":
            em = _emit_rowwise_reduction_kernel(g, kid, dev, prec)
            code_str = em["standalone_code"]
        elif pat == "fused_pointwise_dag":
            em = _emit_pointwise_dag_kernel(g, kid, dev, prec)
            code_str = em["standalone_code"]
        else:
            node = g["node"]
            vmap = {inp: _safe_ident(inp.name, prefix="v_") for inp in _node_fx_inputs(node)}
            fallback_expr = _emit_fx_expr_for_node(node, vmap)
            in_params = ", ".join(["model", *vmap.values()])
            code_str = (
                f'"""Unfused fallback step ({kid} | {node.op}:{node.target})."""\n'
                "import torch\nimport torch.nn.functional as F\n\n"
                "def _get_attr(mod, target):\n"
                "    obj = mod\n"
                "    for atom in target.split('.'):\n"
                "        obj = getattr(obj, atom)\n"
                "    return obj\n\n"
                f"def run_{kid}({in_params}):\n"
                f"    return {fallback_expr}\n"
            )
            em = {"standalone_code": code_str, "kernel_and_launcher_code": "", "launcher_name": f"run_{kid}"}

        ast_ok, ast_err = _check_ast_valid(code_str)
        u_b, f_b, u_k, f_k = _estimate_group_hbm_and_launches(g, prec)
        saved_b = max(0.0, u_b - f_b)
        total_unfused_b += u_b
        total_fused_b += f_b
        total_unfused_k += u_k
        total_fused_k += f_k

        out_sh, _ = _node_tensor_meta(g["out_node"])
        emitted_records.append(em)
        kernel_entries.append(
            {
                "kernel_id": kid,
                "pattern": pat,
                "fused_ops": _describe_group_ops(g, prec),
                "fx_nodes": fx_node_names,
                "module_names": list(g.get("module_names") or ()),
                "output_shape": list(out_sh) if out_sh is not None else [],
                "triton_code": code_str,
                "ast_valid": ast_ok,
                "ast_error": ast_err,
                "precision_config": prec,
                "hbm_unfused_bytes": int(round(u_b)),
                "hbm_fused_bytes": int(round(f_b)),
                "hbm_saved_bytes": int(round(saved_b)),
                "unfused_kernel_count": int(u_k),
                "fused_kernel_count": int(f_k),
            }
        )

    unfused_hbm_mb = total_unfused_b / 1e6
    fused_hbm_mb = total_fused_b / 1e6
    hbm_saved_mb = max(0.0, unfused_hbm_mb - fused_hbm_mb)
    hbm_red_x = (total_unfused_b / total_fused_b) if total_fused_b > 0.0 else 1.0
    launch_red_x = (float(total_unfused_k) / float(total_fused_k)) if total_fused_k > 0 else 1.0

    summary: dict[str, Any] = {
        "n_fx_nodes": len([n for n in gm.graph.nodes if n.op not in ("placeholder", "get_attr", "output")]),
        "n_groups": len(groups),
        "n_triton_kernels": sum(1 for k in kernel_entries if k["pattern"] != "unfused_fallback"),
        "n_fallback_ops": pattern_counts.get("unfused_fallback", 0),
        "pattern_counts": pattern_counts,
        "unfused_kernels": int(total_unfused_k),
        "fused_kernels": int(total_fused_k),
        "launch_reduction_x": round(launch_red_x, 4),
        "unfused_hbm_mb": round(unfused_hbm_mb, 6),
        "fused_hbm_mb": round(fused_hbm_mb, 6),
        "hbm_saved_mb": round(hbm_saved_mb, 6),
        "hbm_reduction_x": round(hbm_red_x, 4),
        "all_kernels_ast_valid": all(k["ast_valid"] for k in kernel_entries),
        "combined_ast_valid": True,
        "mixed_precision_applied": any_mp_applied,
        "fp8_epilogue_fused": any_fp8_fused,
    }

    combined_code = _emit_combined_module(gm, groups, emitted_records, dev, base_dtype, summary)
    comb_ok, comb_err = _check_ast_valid(combined_code)
    summary["combined_ast_valid"] = comb_ok
    if comb_err is not None:
        summary["combined_ast_error"] = comb_err

    if verify_cpu:
        parity = _verify_cpu_semantic_parity(model_copy, gm, cpu_args, groups)
        parity_verified = isinstance(parity, Mapping) and parity.get("verified") is True
        provenance = (
            "FX_TRITON_CODEGEN+CPU_FP32_VERIFIED"
            if parity_verified
            else "FX_TRITON_CODEGEN+CPU_PARITY_FAILED"
        )
    else:
        parity = {
            "verified": None,
            "max_abs_diff": None,
            "rms_rel_err": None,
            "n_groups_verified": 0,
            "skipped": True,
        }
        provenance = "FX_TRITON_CODEGEN"

    result: dict[str, Any] = {
        "kind": "fx_triton_codegen",
        "device": dev.name,
        "arch": cap.arch,
        "dtype": base_dtype,
        "unfused_kernels": summary["unfused_kernels"],
        "fused_kernels": summary["fused_kernels"],
        "launch_reduction_x": summary["launch_reduction_x"],
        "unfused_hbm_mb": summary["unfused_hbm_mb"],
        "fused_hbm_mb": summary["fused_hbm_mb"],
        "hbm_reduction_x": summary["hbm_reduction_x"],
        "combined_ast_valid": comb_ok,
        "kernels": kernel_entries,
        "combined_code": combined_code,
        "summary": summary,
        "cpu_semantic_parity": parity,
        "mixed_precision_summary": mp_summary,
        "provenance": provenance,
    }
    return _sanitize_json(result)


def format_fx_codegen_report(report: Mapping[str, Any]) -> str:
    """Render a concise human-readable summary of `lower_fx_module_to_triton(...)` output."""
    s = report.get("summary") or {}
    p = report.get("cpu_semantic_parity") or {}
    lines: list[str] = [
        f"Proofline FX->Triton Codegen | gpu={report.get('device')} ({report.get('arch')}) | dtype={report.get('dtype')}",
        (
            f"  Kernels: {s.get('unfused_kernels', 0)} -> {s.get('fused_kernels', 0)} "
            f"({float(s.get('launch_reduction_x', 1.0)):.2f}x launch reduction) | "
            f"HBM: {float(s.get('unfused_hbm_mb', 0.0)):.4f} -> {float(s.get('fused_hbm_mb', 0.0)):.4f} MB "
            f"({float(s.get('hbm_reduction_x', 1.0)):.2f}x reduction, saved {float(s.get('hbm_saved_mb', 0.0)):.4f} MB)"
        ),
        (
            f"  AST Valid: kernels={'PASS' if s.get('all_kernels_ast_valid') else 'FAIL'} | "
            f"combined={'PASS' if s.get('combined_ast_valid') else 'FAIL'} | "
            f"mixed_precision={'yes' if s.get('mixed_precision_applied') else 'no'} | "
            f"fp8_epilogue={'yes' if s.get('fp8_epilogue_fused') else 'no'}"
        ),
    ]
    if p.get("skipped"):
        lines.append("  CPU Semantic Parity: SKIPPED")
    else:
        status = "VERIFIED" if p.get("verified") else "FAILED"
        lines.append(
            f"  CPU Semantic Parity: {status} "
            f"(max_abs_diff={p.get('max_abs_diff')}, rms_rel_err={p.get('rms_rel_err')}, "
            f"groups={p.get('n_groups_verified', 0)})"
        )
    kernels = report.get("kernels") or []
    if kernels:
        lines.append("  Lowered Kernels:")
        for k in kernels:
            pc = k.get("precision_config") or {}
            ops_txt = " -> ".join(k.get("fused_ops") or [])
            saved_kb = float(k.get("hbm_saved_bytes", 0)) / 1e3
            prec_txt = (
                f"{pc.get('dtype', '?')}"
                f"{'/fp16acc' if not pc.get('fp32_accum', True) else ''}"
                f"{'/fastSFU' if pc.get('fast_math_sfu') else ''}"
                f"{'/FP8ep' if pc.get('fuse_fp8_epilogue') else ''}"
            )
            lines.append(
                f"    - {k.get('kernel_id')} [{k.get('pattern')}] | {ops_txt} | "
                f"prec={prec_txt} | saved={saved_kb:.2f} KB | ast={'ok' if k.get('ast_valid') else 'ERR'}"
            )
    return "\n".join(lines)
