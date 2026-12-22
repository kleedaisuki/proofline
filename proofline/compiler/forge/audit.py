"""Audit for kernel_forge."""

from __future__ import annotations

import ast
from typing import Any


def _is_tl_dtype_node(node: ast.AST | None, dtype_name: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == dtype_name
        and isinstance(node.value, ast.Name)
        and node.value.id == "tl"
    )


def _has_fp32_accumulation(code: str, tree: ast.AST | None) -> bool:
    """Distinguish explicit FP32 accumulation (`tl.float32`) from FP16 accumulation (`tl.float16`)."""
    if tree is None:
        has_fp32 = any(tok in code for tok in ("dtype=tl.float32", "out_dtype=tl.float32", ".to(tl.float32)", "tl.float32"))
        has_fp16_accum = any(tok in code for tok in ("out_dtype=tl.float16", "dtype=tl.float16"))
        return has_fp32 and not has_fp16_accum

    has_fp32 = False
    has_fp16_accum = False
    for node in ast.walk(tree):
        if _is_tl_dtype_node(node, "float32"):
            has_fp32 = True
        elif isinstance(node, ast.Call):
            fn = node.func
            is_tl_dot = isinstance(fn, ast.Attribute) and fn.attr == "dot" and isinstance(fn.value, ast.Name) and fn.value.id == "tl"
            for kw in node.keywords:
                if kw.arg in ("dtype", "out_dtype") and _is_tl_dtype_node(kw.value, "float32"):
                    has_fp32 = True
                if is_tl_dot and kw.arg == "out_dtype" and _is_tl_dtype_node(kw.value, "float16"):
                    has_fp16_accum = True
        elif isinstance(node, ast.Assign):
            is_acc_target = any(isinstance(t, ast.Name) and t.id == "acc" for t in node.targets)
            if is_acc_target and isinstance(node.value, ast.Call):
                for kw in node.value.keywords:
                    if kw.arg == "dtype" and _is_tl_dtype_node(kw.value, "float16"):
                        has_fp16_accum = True
    return has_fp32 and not has_fp16_accum


def _audit_generated_triton_source(code: str, *, smem_kb: float | None, smem_cap_kb: float) -> dict[str, Any]:
    """Parse generated Python/Triton scaffold with `ast.parse` and run lightweight structural checks."""
    syntax_ok = True
    syntax_err = None
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        syntax_ok = False
        syntax_err = str(exc)
        tree = None

    checks = {
        "ast_syntax_valid": syntax_ok,
        "syntax_error": syntax_err,
        "has_masked_memory_ops": ("mask=" in code),
        "has_fp32_accumulation": _has_fp32_accumulation(code, tree),
        "has_vector_alignment_hints": ("tl.multiple_of" in code or "tl.max_contiguous" in code or "float4" in code),
        "has_launch_optimization_wrapper": ("CUDAGraph" in code or "GraphRunner" in code or "cudaLaunchKernelEx" in code),
        "smem_within_cta_cap": (smem_kb is None) or (smem_kb <= smem_cap_kb),
    }
    if tree is not None:
        fn_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        checks["defined_functions"] = fn_names[:12]
    return checks
