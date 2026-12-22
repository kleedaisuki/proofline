"""Types for fx_triton_codegen."""

from __future__ import annotations

import ast
import keyword
import re
from collections.abc import Sequence
from typing import Any

from proofline.hardware.devices import _dtype_key

LOWERING_PATTERNS: tuple[str, ...] = (
    "fused_gemm_epilogue",
    "fused_rowwise_reduction",
    "fused_pointwise_dag",
    "unfused_fallback",
)


_VIEW_METHOD_NAMES: frozenset[str] = frozenset(
    {
        "view",
        "reshape",
        "transpose",
        "permute",
        "unsqueeze",
        "squeeze",
        "flatten",
        "chunk",
        "split",
        "expand",
        "narrow",
        "select",
        "slice",
        "t",
        "detach",
    }
)


_VALID_DTYPE_KEYS: frozenset[str] = frozenset(
    {
        "fp64",
        "fp32",
        "tf32",
        "bf16",
        "fp16",
        "fp16_accum",
        "fp8",
        "fp8_block",
        "mxfp8",
        "mxfp6",
        "nvfp4",
        "mxfp4",
        "int8",
        "int4",
        "w8a16",
        "w4a16",
        "w4a8",
    }
)


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _prod(dims: Sequence[int]) -> int:
    out = 1
    for d in dims:
        out *= int(d)
    return out


def _safe_ident(name: str, prefix: str = "v_") -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z_]", "_", str(name))
    if not cleaned:
        cleaned = "x"
    cand = f"{prefix}{cleaned}" if prefix else cleaned
    if cand[0].isdigit() or keyword.iskeyword(cand):
        cand = f"_{cand}"
    return cand


def _resolve_dtype(dtype: Any) -> str:
    if isinstance(dtype, bool) or not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"dtype must be a non-empty string, got {dtype!r}")
    key = _dtype_key(dtype)
    if key not in _VALID_DTYPE_KEYS:
        raise ValueError(f"unsupported dtype {dtype!r} (normalized={key!r})")
    return key


def _check_ast_valid(code: str) -> tuple[bool, str | None]:
    try:
        ast.parse(code)
        return True, None
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"
