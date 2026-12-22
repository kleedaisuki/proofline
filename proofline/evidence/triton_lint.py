"""Preflight advice for Triton programs."""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from proofline._native import hardware
from proofline.config import Catalog, effective_settings, settings
from proofline.evidence._shapes import _prod
from proofline.evidence.triton_launch import launch_parameters
from proofline.hardware.devices import GPU, dtype_bytes, parse_device_spec

if TYPE_CHECKING:
    from proofline.engine.expression import Expression

_COLUMNS: tuple[str, ...] = (
    "M",
    "N",
    "K",
    "stages",
    "element_bytes",
    "loops",
    "loads",
    "stores",
    "dots",
    "special",
    "reductions",
)


@dataclass(frozen=True)
class _KernelModel:
    loop_multiplier: int
    sfu: tuple[str, ...]
    reductions: tuple[str, ...]
    low_wave_fill: float
    warn_wave_fill: float
    target_wave_fill: float
    block_m: int
    block_n: int
    block_k: int
    stages: int
    smem_bytes: Expression
    work: Expression
    traffic: Expression


def _model(name: str, row: Mapping[str, Any]) -> _KernelModel:
    from proofline.engine import compile_expression

    for field in ("loop_multiplier", "block_m", "block_n", "block_k", "stages"):
        if type(row[field]) is not int or row[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    for field in ("sfu", "reductions"):
        if not isinstance(row[field], tuple) or any(not isinstance(s, str) for s in row[field]):
            raise ValueError(f"{field} must contain operator names")
    params: dict[str, Any] = dict(row)
    for field in ("smem_bytes", "work", "traffic"):
        params[field] = compile_expression(row[field], _COLUMNS)
    model: _KernelModel = _KernelModel(**params)
    if not 0 <= model.low_wave_fill <= model.warn_wave_fill <= model.target_wave_fill <= 1:
        raise ValueError("expected 0 ≤ low_wave_fill ≤ warn_wave_fill ≤ target_wave_fill ≤ 1")
    return model


_MODELS: Catalog[_KernelModel] = Catalog("triton_lint", _model)


def default_block_m() -> int:
    """Dimension assumed by the linter and unmasked-store analysis when unspecified."""
    return _MODELS["default"].block_m


def validate_catalogs() -> None:
    launch_parameters(None, None)
    limit: int = settings("verify_ptx")["max_dim"]
    if type(limit) is not int or limit <= 0:
        raise ValueError("defaults.verify_ptx.max_dim must be a positive integer")
    magnitude: float = settings("verify_ptx")["input_bound"]
    if type(magnitude) not in (int, float) or magnitude <= 0:
        raise ValueError("defaults.verify_ptx.input_bound must be a positive number")


def lint_triton_kernel(
    kernel_obj: Any,
    *,
    grid: int | tuple[int, ...] | None = None,
    block_sizes: dict[str, int] | None = None,
    tensor_bytes_read: float | None = None,
    tensor_bytes_written: float | None = None,
    dtype: str | None = None,
    gpu: GPU | str | None = None,
    verify_symbolic: bool = True,
    max_dim: int | None = None,
) -> dict[str, Any]:
    """Static pre-GPU Roofline, SM-wave, SMEM-tile, coalescing, and optional Z3 symbolic safety audit for a `@triton.jit` kernel."""
    from proofline.evidence.ptx.triton_lowering import _extract_triton_ast_unwrapped

    grid, block_sizes = launch_parameters(grid, block_sizes)
    if max_dim is None:
        max_dim = settings("verify_ptx")["max_dim"]
    if not isinstance(verify_symbolic, bool):
        raise ValueError(f"verify_symbolic must be a bool, got {verify_symbolic!r}")
    if isinstance(max_dim, bool) or not isinstance(max_dim, int) or max_dim <= 0:
        raise ValueError(f"max_dim must be a positive integer, got {max_dim!r}")

    defaults: Mapping[str, Any] = effective_settings("lint_triton")
    if dtype is None:
        dtype = defaults["dtype"]
    device: GPU = parse_device_spec(gpu if gpu is not None else defaults["gpu"])[0]

    # Always resolve source strictly from the unwrapped kernel `jf`, never an outer wrapper's `_src`! (#72 #6)
    jf, meta_defaults, fn_def, parsed_fn_name = _extract_triton_ast_unwrapped(kernel_obj)

    meta = dict(meta_defaults)
    if block_sizes:
        meta.update({str(k): int(v) for k, v in block_sizes.items()})

    # Count static AST ops inside kernel body
    n_loads = 0
    n_unmasked_loads = 0
    n_stores = 0
    n_dots = 0
    n_atomics = 0
    has_loop: bool = False
    warnings: list[dict[str, str]] = []

    calls: list[str] = []
    if fn_def is not None:
        for node in ast.walk(fn_def):
            if isinstance(node, ast.For):
                has_loop = True
            if isinstance(node, ast.Call):
                fn = node.func
                cname = (
                    fn.attr
                    if isinstance(fn, ast.Attribute)
                    else (fn.id if isinstance(fn, ast.Name) else "")
                )
                if cname == "load":
                    n_loads += 1
                    has_mask = len(node.args) >= 2 or any(kw.arg == "mask" for kw in node.keywords)
                    if not has_mask:
                        n_unmasked_loads += 1
                elif cname == "store":
                    n_stores += 1
                elif cname == "dot":
                    n_dots += 1
                elif cname.startswith("atomic_"):
                    n_atomics += 1
                else:
                    calls.append(cname)

    model: _KernelModel = _MODELS["dot" if n_dots else "default"]
    n_sfu: int = sum(name in model.sfu for name in calls)
    n_reduce: int = sum(name in model.reductions for name in calls)
    loop_mult: int = model.loop_multiplier if has_loop else 1

    # Grid & SM wave quantization
    if isinstance(grid, int):
        n_programs = max(1, int(grid))
    else:
        n_programs = max(1, _prod(grid))
    n_sm = max(1, int(device.sm_count))
    waves = int(math.ceil(float(n_programs) / float(n_sm)))
    wave_eff = float(n_programs) / float(waves * n_sm)

    # Tile geometry & SMEM pressure estimate
    bm: int = int(
        meta.get("BLOCK_M", meta.get("BLOCK_SIZE_M", meta.get("BLOCK_SIZE", model.block_m)))
    )
    bn: int = int(meta.get("BLOCK_N", meta.get("BLOCK_SIZE_N", model.block_n)))
    bk: int = int(meta.get("BLOCK_K", meta.get("BLOCK_SIZE_K", model.block_k)))
    num_stages: int = int(meta.get("num_stages", model.stages))
    b_dt: float = float(dtype_bytes(dtype))
    args: tuple[float, ...] = (
        bm,
        bn,
        bk,
        max(1, num_stages),
        b_dt,
        loop_mult,
        n_loads,
        n_stores,
        n_dots,
        n_sfu,
        n_reduce,
    )
    est_smem_kb: float = model.smem_bytes.evaluate(args) / 1024.0
    flops_per_prog: float = model.work.evaluate(args)
    bytes_per_prog: float = model.traffic.evaluate(args)
    if min(est_smem_kb, flops_per_prog, bytes_per_prog) < 0:
        raise ValueError(f"negative Triton cost for tile {(bm, bn, bk)}")

    total_flops = flops_per_prog * float(n_programs)
    total_bytes = (
        float(tensor_bytes_read or 0.0) + float(tensor_bytes_written or 0.0)
        if (tensor_bytes_read is not None or tensor_bytes_written is not None)
        else bytes_per_prog * float(n_programs)
    )
    ai = total_flops / max(total_bytes, 1.0)
    f_eff = float(device.peak_flops(dtype)) if n_dots > 0 else float(device.peak_flops("fp32"))
    ridge_ai = f_eff / max(float(device.BW), 1.0)

    # Collapse the compute and special-function demands to their slower
    # duration before applying the common bandwidth/launch envelope.
    compute: float = total_flops / f_eff
    special: float = (n_sfu * bm * max(1, bn) * loop_mult * n_programs) / device.sfu_flops()
    wave_seconds: float = max(compute, special) / wave_eff
    _, seconds, wall, _ = hardware.rank(
        [(wave_seconds, total_bytes, 1, 1.0)], device.BW, device.tau_graph
    )[0]
    t_floor_us: float = seconds * 1e6
    binding: str = {"compute":"compute_wave","serial":"launch","memory":"memory"}[wall]

    # Actionable pre-GPU lint checks
    if wave_eff < model.warn_wave_fill:
        warnings.append(
            {
                "code": "TRITON-WAVE",
                "severity": "high" if wave_eff < model.low_wave_fill else "medium",
                "message": f"Grid launches {n_programs} programs on {n_sm} SMs ({waves} wave(s), fill={wave_eff * 100:.1f}%); tune BLOCK sizes or add split-K to lift wave fill above {model.target_wave_fill:.0%}.",
            }
        )
    if est_smem_kb > float(device.smem_per_sm_kb):
        warnings.append(
            {
                "code": "TRITON-SMEM",
                "severity": "high",
                "message": f"Estimated shared memory ({est_smem_kb:.1f} KB across num_stages={num_stages}) exceeds {device.name} per-SM limit ({device.smem_per_sm_kb:.0f} KB); lower BLOCK_K or num_stages.",
            }
        )
    for k, v in meta.items():
        if k.startswith("BLOCK") and isinstance(v, int) and v > 1 and (v & (v - 1)) != 0:
            warnings.append(
                {
                    "code": "TRITON-POW2",
                    "severity": "medium",
                    "message": f"{k}={v} is not a power of 2; Triton vector loads/MMA instructions require power-of-2 tile dims.",
                }
            )
    if n_atomics > 0:
        warnings.append(
            {
                "code": "TRITON-ATOMIC",
                "severity": "medium",
                "message": f"Kernel uses {n_atomics} global atomic op(s); serialize reduction in SRAM or use a two-stage split-K epilogue to avoid L2 atomic contention.",
            }
        )
    if n_unmasked_loads > 0:
        warnings.append(
            {
                "code": "TRITON-MASK",
                "severity": "low",
                "message": f"Found {n_unmasked_loads} `tl.load` call(s) without an explicit `mask=`; verify input dims are guaranteed multiples of BLOCK size.",
            }
        )

    kernel_name = (
        parsed_fn_name
        or getattr(jf, "__name__", None)
        or getattr(kernel_obj, "__name__", "triton_kernel")
    )
    symbolic_findings: list[dict[str, Any]] = []
    if not verify_symbolic:
        symbolic_status = "disabled"
    elif fn_def is None:
        symbolic_status = "unavailable"
        warnings.append(
            {
                "code": "TRITON-SYMBOLIC-UNAVAILABLE",
                "severity": "medium",
                "message": (
                    f"Requested symbolic safety audit could not run for '{kernel_name}': "
                    "Python AST source is unavailable."
                ),
            }
        )
    else:
        from proofline.evidence.ptx.triton_symbolic import _audit_triton_ast_symbolic

        symbolic_status = "checked"
        int_meta = {
            str(k): int(v)
            for k, v in meta.items()
            if isinstance(v, int) and not isinstance(v, bool)
        }
        symbolic_findings, _sym_solver, _sym_stats = _audit_triton_ast_symbolic(
            fn_def,
            kernel_name,
            meta=int_meta,
            max_dim=max_dim,
            use_z3=True,
            grid=grid,
        )
        seen_warn = {(w["code"], w["message"]) for w in warnings}
        for sf in symbolic_findings:
            if sf.get("severity") == "high":
                w_key = (str(sf["code"]), str(sf["message"]))
                if w_key not in seen_warn:
                    seen_warn.add(w_key)
                    warnings.append(
                        {
                            "code": str(sf["code"]),
                            "severity": str(sf["severity"]),
                            "message": str(sf["message"]),
                        }
                    )

    return {
        "kernel": kernel_name,
        "device": device.name,
        "dtype": dtype,
        "n_programs": n_programs,
        "sm_count": n_sm,
        "waves": waves,
        "wave_efficiency": round(wave_eff, 4),
        "ast_counts": {
            "loads": n_loads,
            "stores": n_stores,
            "dots": n_dots,
            "atomics": n_atomics,
            "sfu": n_sfu,
            "reduces": n_reduce,
        },
        "est_smem_kb": round(est_smem_kb, 2),
        "smem_limit_kb": float(device.smem_per_sm_kb),
        "arithmetic_intensity": round(ai, 2),
        "device_ridge_ai": round(ridge_ai, 2),
        "binding": binding,
        "T_floor_us": round(t_floor_us, 3),
        "warnings": warnings,
        "symbolic_status": symbolic_status,
        "symbolic_findings": symbolic_findings,
    }
