"""MCP schema and request adapter for proofline_verify_ptx."""

from __future__ import annotations

import os
from typing import Any

from proofline.commands.mcp.arguments import (
    _opt_nonempty_str,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.schema import _b, _i, _n, _s
from proofline.config import effective_settings


def _parse_verify_ptx_args(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.evidence.ptx_verify import _normalize_fp_dtype, is_ptx_file_path

    policy: dict[str, Any] = effective_settings("verify_ptx")

    has_ptx, has_target = "ptx_source" in args, "target" in args
    if has_ptx == has_target:
        raise ValueError(
            "pass either 'ptx_source' or 'target', not both"
            if has_ptx
            else "one of 'ptx_source' or 'target' is required"
        )
    ptx_text: str | None = None
    target_str: str | None = None
    if has_ptx:
        raw_ptx = args["ptx_source"]
        if not isinstance(raw_ptx, str) or not raw_ptx.strip():
            raise ValueError("'ptx_source' must be a non-empty string")
        s_ptx = raw_ptx.strip()
        if is_ptx_file_path(s_ptx):
            if "\x00" in s_ptx:
                raise ValueError(f"invalid PTX file path: {s_ptx!r}")
            if not os.path.isfile(s_ptx):
                raise ValueError(f"PTX file not found: {s_ptx!r}")
            try:
                with open(s_ptx, "r", encoding="utf-8") as fh:
                    ptx_text = fh.read()
            except (OSError, UnicodeError) as exc:
                raise ValueError(f"cannot read PTX file {s_ptx!r}: {exc}") from exc
        else:
            ptx_text = raw_ptx
    else:
        target_str = _req_nonempty_str(args, "target")
    arch = _opt_nonempty_str(args, "arch")
    max_dim = _req_strict_int(args, "max_dim", policy["max_dim"], min_val=1)
    if "dtype" in args and ptx_text is not None:
        raise ValueError(
            "'dtype' is only supported for Triton targets; PTX instructions encode operand types directly"
        )
    dtype = _req_nonempty_str(args, "dtype", policy["dtype"])
    _normalize_fp_dtype(dtype, "dtype")
    rtol = _req_strict_float(args, "rtol", 0.0, min_val=0.0) if "rtol" in args else None
    atol = _req_strict_float(args, "atol", 0.0, min_val=0.0) if "atol" in args else None
    tol_mode: str | None = None
    if "tol_mode" in args:
        raw_tm = args["tol_mode"]
        if not isinstance(raw_tm, str) or raw_tm not in ("allclose", "scaled", "equal"):
            raise ValueError(f"'tol_mode' must be one of 'allclose', 'scaled', 'equal', got {raw_tm!r}")
        tol_mode = raw_tm
    spec_tol: dict[str, Any] | None = (
        {k: v for k, v in (("mode", tol_mode), ("rtol", rtol), ("atol", atol)) if v is not None}
        if (rtol is not None or atol is not None or tol_mode is not None)
        else None
    )
    input_bound_f = _req_strict_float(
        args, "input_bound", policy["input_bound"], min_val=0.0, exclusive_min=True
    )
    use_z3 = _req_strict_bool(args, "use_z3", True)
    return {
        "ptx_source": ptx_text,
        "target": target_str,
        "arch": arch,
        "max_dim": max_dim,
        "dtype": dtype,
        "spec_tol": spec_tol,
        "input_bound": input_bound_f,
        "use_z3": use_z3,
    }


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("verify_ptx")
    return {
        "description": (
            "Static and symbolic PTX / Triton kernel soundness audit: checks happens-before barriers, "
            "SMEM/TMA/wgmma races, warp divergence deadlocks, Z3 int32/loop/TMA counterexamples, "
            "and inductive FP round-off bounds."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ptx_source": _s("Raw PTX source text or path to a .ptx file"),
                "target": _s("'file.py:kernel_fn' or 'module:kernel_fn' for a @triton.jit kernel"),
                "arch": _s("Target GPU arch (e.g. 'sm_90a', 'sm_100a', 'sm_120') or preset name"),
                "max_dim": _i(1, default=policy["max_dim"]),
                "dtype": _s(default=policy["dtype"]),
                "rtol": _n(0.0),
                "atol": _n(0.0),
                "tol_mode": _s(enum=["allclose", "scaled", "equal"], default="allclose"),
                "input_bound": _n(gt=0.0, default=policy["input_bound"]),
                "use_z3": _b(default=True),
            },
            "oneOf": [{"required": ["ptx_source"]}, {"required": ["target"]}],
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:

    from proofline.cli import load_target
    from proofline.commands.verbs.verify_ptx import resolve_ptx_arch, resolve_triton_gpu
    from proofline.evidence.ptx_verify import verify_ptx_kernel, verify_triton_kernel

    parsed = _parse_verify_ptx_args(args)
    arch_val = parsed["arch"]
    if parsed["ptx_source"] is not None:
        arch_val = resolve_ptx_arch(arch_val, command="proofline_verify_ptx")
        return verify_ptx_kernel(
            parsed["ptx_source"],
            arch=arch_val,
            spec_tol=parsed["spec_tol"],
            max_dim=parsed["max_dim"],
            use_z3=parsed["use_z3"],
            input_bound=parsed["input_bound"],
        )
    arch_val = resolve_triton_gpu(arch_val, command="proofline_verify_ptx")
    fn = load_target(parsed["target"])
    try:
        return verify_triton_kernel(
            fn,
            dtype=parsed["dtype"],
            gpu=arch_val,
            max_dim=parsed["max_dim"],
            use_z3=parsed["use_z3"],
            spec_tol=parsed["spec_tol"],
            input_bound=parsed["input_bound"],
        )
    except KeyError as exc:
        raise ValueError(exc.args[0] if exc.args else str(exc)) from exc
