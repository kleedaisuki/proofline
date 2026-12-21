"""
op_autoopt -- Assisted Autonomous Operator Optimization Engine (`proofline autoopt`, `proofline_autoopt` MCP).

Closes the complete loop from theoretical algorithmic discovery to verified,
hardware-calibrated operator speedups:

  1. `auto_optimize_operator`: Runs algorithmic discovery (`alg_discover`: E-Graph,
     Einsum+HBL I/O lower bound, Semiring/SSD, or standard kernel family), generates
     a ranked multi-candidate portfolio (baseline, CUDA Graph, HBL/occupancy Triton,
     register-capped variant, launch-coalesced / persistent variant), applies 4
     zero-GPU hard gates (AST/lint, SMEM/reg occupancy, numerical stability, Pareto
     pruning), and emits an executable L2-flushed paired benchmark + parity harness.
  2. `mutate_kernel_from_evidence`: Translates real PTX, `ptxas`, SASS, NCU,
     `locate-error`, and `bench` evidence via `forge_iterate` into concrete mutated
     Triton schedule configs (`BLOCK_M/N/K`, `num_stages`, `num_warps`, `max_regs`,
     `split_k`, `swizzle_xor`, `launch_mode`, `allow_tf32`) and freshly synthesized
     AST-verified kernel code.
  3. `OperatorOptSession`: JSON-persisted stateful multi-round optimization harness
     for coding agents & CLI loops — maintains an online hardware residual calibrator
     (with LOO MAPE tracking), enforces strict parity-before-speedup promotion gates,
     deduplicates mutated configs, and evaluates a 4-state stopping oracle
     (`STOP_NEAR_MODEL_FLOOR`, `STOP_DIMINISHING_RETURNS`, `STOP_BUDGET_REACHED`, `CONTINUE`).
  4. `emit_operator_bench_harness`: Generates a self-contained runnable Python script
     performing warmup, L2 flush, interleaved paired timing, 95% CI, and FP32 parity
     checking whose JSON output feeds directly back into `OperatorOptSession.record_trial`.

Zero NumPy core dependency (pure Python stdlib + Proofline zero-GPU solvers).
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import json
import math
import numbers
import os
import re
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from .accuracy_pareto import analyze_operator_pareto
from .alg_discover import (
    analyze_semiring_and_recurrence,
    check_algebraic_stability,
    discover_egraph_from_expr,
    discover_egraph_rewrites,
    synthesize_einsum_kernel,
)
from .arch_specs import compute_sm_occupancy, get_arch_capability
from .devices import GPU, dtype_bytes, parse_device_spec
from .kernel_forge import forge_iterate, plan_launch_strategy, synthesize_kernel_scaffold

__all__ = (
    "AUTOOPT_MODES",
    "MultiFactorCalibrator",
    "OperatorOptSession",
    "auto_optimize_operator",
    "compile_and_extract_ptx_evidence",
    "emit_operator_bench_harness",
    "format_autoopt_report",
    "mutate_kernel_from_evidence",
)

AUTOOPT_MODES: tuple[str, ...] = ("family", "einsum", "egraph", "semiring")
_REG_CLIFFS: tuple[int, ...] = (255, 168, 128, 96, 80, 64, 48, 32)
_TILE_LADDER: tuple[int, ...] = (32, 64, 128, 256)
_SPLIT_K_LADDER: tuple[int, ...] = (1, 2, 4, 8)
_WARP_LADDER: tuple[int, ...] = (2, 4, 8, 16)
_SCAFFOLD_KWARGS: frozenset[str] = frozenset(
    {
        "static_shapes", "m", "n", "k", "batch", "epilogue_ops",
        "num_q_heads", "num_kv_heads", "q_len", "kv_len", "head_dim", "causal",
        "op_kind", "num_rows", "hidden_dim", "recurrent_steps",
        "num_experts", "total_tokens", "top_k_experts", "ffn_dim", "skew_factor",
        "hbl_tile_hint",
    }
)
_PARETO_SHAPE_KWARGS: frozenset[str] = frozenset(
    {
        "m", "n", "k", "batch",
        "num_q_heads", "num_kv_heads", "q_len", "kv_len", "head_dim", "causal",
        "num_rows", "hidden_dim",
        "num_experts", "total_tokens", "top_k_experts", "ffn_dim",
        "c_in", "c_out", "h", "w", "kernel_size", "use_cuda_graph",
    }
)
_STABILITY_SUPPORTED_DTYPES: frozenset[str] = frozenset(
    {"fp32", "fp64", "bf16", "fp16", "fp8", "fp8_e4m3", "fp8_e5m2", "tf32"}
)


from ._utils import (
    resolve_gpu as _resolve_gpu_shared,
    strict_bool as _strict_bool,
    strict_float as _strict_float,
    strict_int as _strict_int,
)


def _resolve_gpu(gpu: str | GPU) -> GPU:
    return _resolve_gpu_shared(gpu, single_only=True, caller="autoopt")


def _resolve_gpu_from_state(state: Mapping[str, Any]) -> GPU:
    gd = state.get("gpu_dict")
    if isinstance(gd, Mapping):
        valid_fields = {f.name for f in dataclasses.fields(GPU)}
        filtered = {k: v for k, v in gd.items() if k in valid_fields}
        return GPU(**filtered)
    return _resolve_gpu(str(state.get("gpu_spec", "h100")))


_CONFIG_SIG_KEYS: tuple[str, ...] = (
    "strategy", "backend", "launch_mode", "max_regs_per_thread",
    "BLOCK_M", "BLOCK_N", "BLOCK_K", "Br", "Bc", "num_warps", "num_stages",
    "group_m", "split_k", "split_kv", "persistent", "warp_specialized",
    "swizzle_xor", "allow_tf32", "fp32_accum", "vectorize_128b",
    "coalesced_transpose", "fast_math_sfu", "quant_mode", "dtype",
    "recipe_id", "sparse_24", "block_size", "approx_alg", "hadamard_rotation",
    "regime", "expression", "optimal_chunk_size",
)


def _config_signature(cfg: Mapping[str, Any]) -> str:
    packed = {k: cfg[k] for k in _CONFIG_SIG_KEYS if k in cfg and cfg[k] is not None}
    return json.dumps(packed, sort_keys=True, separators=(",", ":"))


def _physical_config_signature(cfg: Mapping[str, Any]) -> str:
    packed = {k: cfg[k] for k in _CONFIG_SIG_KEYS if k != "strategy" and k in cfg and cfg[k] is not None}
    return json.dumps(packed, sort_keys=True, separators=(",", ":"))


def _step_down_reg_cliff(cur_regs: int) -> int:
    for r in _REG_CLIFFS:
        if r < cur_regs:
            return r
    return 32


def _step_up_reg_cliff(cur_regs: int) -> int:
    for r in reversed(_REG_CLIFFS):
        if r > cur_regs:
            return r
    return 255


def _safe_stability_dtype(dtype: Any) -> str:
    s = str(dtype or "bf16").strip().lower()
    if s in _STABILITY_SUPPORTED_DTYPES:
        return s
    if s in ("fp16_accum", "fp16_acc", "fp16_fp16acc", "half_accum", "float16", "half"):
        return "fp16"
    if s in ("float32", "float"):
        return "fp32"
    if s in ("float64", "double"):
        return "fp64"
    if s in ("bfloat16",):
        return "bf16"
    if s in ("w8a16", "w4a16"):
        return "bf16"
    if s in ("fp8_block", "mxfp8", "mxfp6", "int8", "w4a8", "nvfp4", "mxfp4", "fp4", "int4"):
        return "fp8_e4m3"
    return "bf16"


def _map_family_to_pareto(fam: str, spec: Mapping[str, Any]) -> str:
    f = fam.strip().lower()
    if f == "gemm":
        return "gemm"
    if f == "fused_mlp":
        return "mlp"
    if f == "attention":
        return "attention"
    if f == "moe":
        return "moe"
    if f == "reduction":
        ok = str(spec.get("op_kind", "")).strip().lower()
        if ok == "softmax":
            return "softmax"
        if ok == "layernorm":
            return "layernorm"
        if ok in ("rmsnorm", "rmsnorm_residual_rope"):
            return "rmsnorm"
        return "reduction"
    return "reduction"


def _insert_python_constants(code: str, lines_to_add: Sequence[str]) -> str:
    if not lines_to_add:
        return code
    src_lines = code.splitlines()
    insert_idx = 0
    for idx, ln in enumerate(src_lines):
        if ln.startswith("import ") or ln.startswith("from "):
            insert_idx = idx + 1
    out = src_lines[:insert_idx] + list(lines_to_add) + src_lines[insert_idx:]
    res = "\n".join(out)
    if code.endswith("\n"):
        res += "\n"
    return res


def _insert_cuda_directives(code: str, lines_to_add: Sequence[str]) -> str:
    if not lines_to_add:
        return code
    src_lines = code.splitlines()
    insert_idx = 0
    for idx, ln in enumerate(src_lines):
        if ln.strip().startswith("#include "):
            insert_idx = idx + 1
    if insert_idx == 0:
        for idx, ln in enumerate(src_lines):
            if ln.strip().startswith("//"):
                insert_idx = idx + 1
            else:
                break
    out = src_lines[:insert_idx] + list(lines_to_add) + src_lines[insert_idx:]
    res = "\n".join(out)
    if code.endswith("\n"):
        res += "\n"
    return res


def _apply_override_code_reflectors(
    code: str,
    *,
    backend: str,
    family: str,
    config_overrides: Mapping[str, Any] | None,
) -> str:
    """Ensure every explicit mutated knob demonstrably reflects in emitted Triton/CUDA source without breaking syntax."""
    if not config_overrides:
        return code
    ov = dict(config_overrides)
    if backend == "triton":
        const_lines: list[str] = []
        # Reflect knobs that non-GEMM scaffolds or GEMM without SFU epilogues do not already materialize
        if "fast_math_sfu" in ov and ov["fast_math_sfu"] is not None:
            fm = bool(ov["fast_math_sfu"])
            # Check whether kernel_forge already emitted an explicit fast_math_sfu distinction
            if "fast_math_sfu" not in code and "FAST_SFU" not in code and "PROOFLINE_FAST_MATH_SFU" not in code:
                const_lines.append(f"PROOFLINE_FAST_MATH_SFU = {fm!r}  # {'ex2.approx/rsqrt.approx SFU fast-math' if fm else 'strict IEEE SFU'}")
        if "coalesced_transpose" in ov and ov["coalesced_transpose"] is not None:
            ct = bool(ov["coalesced_transpose"])
            if "coalesced_transpose" not in code and "PROOFLINE_COALESCED_TRANSPOSE" not in code:
                const_lines.append(f"PROOFLINE_COALESCED_TRANSPOSE = {ct!r}")
        if "max_regs_per_thread" in ov and ov["max_regs_per_thread"] is not None:
            mr = int(ov["max_regs_per_thread"])
            if "PROOFLINE_MAX_REGS_PER_THREAD" not in code:
                const_lines.append(f"PROOFLINE_MAX_REGS_PER_THREAD = {mr}")
        if family not in ("gemm", "fused_mlp"):
            for key, cname in (
                ("fp32_accum", "PROOFLINE_FP32_ACCUM"),
                ("allow_tf32", "PROOFLINE_ALLOW_TF32"),
                ("swizzle_xor", "PROOFLINE_SWIZZLE_XOR"),
                ("vectorize_128b", "PROOFLINE_VECTORIZE_128B"),
                ("persistent", "PROOFLINE_PERSISTENT"),
                ("split_k", "PROOFLINE_SPLIT_K"),
                ("quant_mode", "PROOFLINE_QUANT_MODE"),
                ("dtype", "PROOFLINE_TARGET_DTYPE"),
            ):
                if key in ov and ov[key] is not None and cname not in code:
                    const_lines.append(f"{cname} = {ov[key]!r}")
        else:
            if ov.get("dtype") is not None and str(ov["dtype"]).strip().lower() not in code.lower():
                const_lines.append(f"PROOFLINE_TARGET_DTYPE = {str(ov['dtype'])!r}")
        updated = _insert_python_constants(code, const_lines)
        ast.parse(updated)
        return updated

    if backend == "cuda":
        directives: list[str] = []
        for key, macro in (
            ("split_k", "PROOFLINE_SPLIT_K"),
            ("allow_tf32", "PROOFLINE_ALLOW_TF32"),
            ("fast_math_sfu", "PROOFLINE_FAST_MATH_SFU"),
            ("swizzle_xor", "PROOFLINE_SWIZZLE_XOR"),
            ("vectorize_128b", "PROOFLINE_VECTORIZE_128B"),
            ("persistent", "PROOFLINE_PERSISTENT"),
            ("coalesced_transpose", "PROOFLINE_COALESCED_TRANSPOSE"),
            ("quant_mode", "PROOFLINE_QUANT_MODE"),
        ):
            if key in ov and ov[key] is not None and macro not in code:
                val = ov[key]
                if isinstance(val, bool):
                    directives.append(f"#define {macro} {1 if val else 0}")
                elif isinstance(val, int):
                    directives.append(f"#define {macro} {val}")
                else:
                    safe_s = str(val).replace('"', "")
                    directives.append(f'#define {macro} "{safe_s}"')
        return _insert_cuda_directives(code, directives)

    return code


def _synthesize_scaffold_with_overrides(
    family: str,
    dev: GPU,
    *,
    dtype: str,
    backend: str = "triton",
    include_launch_wrapper: bool = True,
    max_regs_per_thread: int = 255,
    config_overrides: Mapping[str, Any] | None = None,
    fallback_dtype: str | None = None,
    **shape_kw: Any,
) -> dict[str, Any]:
    """Call `synthesize_kernel_scaffold` with `config_overrides`, safe dtype fallback, and knob reflection."""
    try:
        sc = synthesize_kernel_scaffold(
            family,
            dev,
            dtype=dtype,
            backend=backend,
            include_launch_wrapper=include_launch_wrapper,
            max_regs_per_thread=max_regs_per_thread,
            config_overrides=config_overrides,
            **shape_kw,
        )
    except ValueError:
        fb = fallback_dtype if (fallback_dtype and fallback_dtype != dtype) else "bf16"
        if fb == dtype:
            raise
        sc = synthesize_kernel_scaffold(
            family,
            dev,
            dtype=fb,
            backend=backend,
            include_launch_wrapper=include_launch_wrapper,
            max_regs_per_thread=max_regs_per_thread,
            config_overrides=config_overrides,
            **shape_kw,
        )
    sc = dict(sc)
    sc["code"] = _apply_override_code_reflectors(
        str(sc["code"]),
        backend=backend,
        family=family,
        config_overrides=config_overrides,
    )
    if backend == "triton":
        try:
            ast.parse(sc["code"])
            sa = dict(sc.get("static_audit") or {})
            sa["ast_syntax_valid"] = True
            sc["static_audit"] = sa
        except SyntaxError:
            sa = dict(sc.get("static_audit") or {})
            sa["ast_syntax_valid"] = False
            sc["static_audit"] = sa
    return sc


# ---------------------------------------------------------------------------
# 0. Pure-Python 4-Factor Physical Latency Calibrator & Feature Decomposition
# ---------------------------------------------------------------------------


def _extract_physical_features(
    obj: Mapping[str, Any] | Sequence[float],
) -> tuple[float, float, float, float] | None:
    """Extract `(t_compute_us, t_memory_us, t_l2_us, t_launch_us)` from a candidate/trial mapping or 4-sequence."""
    if isinstance(obj, Mapping):
        src: Mapping[str, Any] = obj
        pf = obj.get("physical_features")
        if isinstance(pf, Mapping):
            src = pf
        elif isinstance(obj.get("features"), Mapping):
            src = obj["features"]
        vals: list[float] = []
        for aliases in (
            ("t_compute_us", "t_compute", "t_comp"),
            ("t_memory_us", "t_memory", "t_mem"),
            ("t_l2_us", "t_l2"),
            ("t_launch_us", "t_launch"),
        ):
            found: float | None = None
            for k in aliases:
                if k in src and src[k] is not None:
                    v = src[k]
                    if isinstance(v, bool) or not isinstance(v, numbers.Real):
                        return None
                    fv = float(v)
                    if not math.isfinite(fv) or fv < 0.0:
                        return None
                    found = fv
                    break
            if found is None:
                return None
            vals.append(found)
        return (vals[0], vals[1], vals[2], vals[3])
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)) and len(obj) == 4:
        out: list[float] = []
        for v in obj:
            if isinstance(v, bool) or not isinstance(v, numbers.Real):
                return None
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0:
                return None
            out.append(fv)
        return (out[0], out[1], out[2], out[3])
    return None


def _attach_physical_features(
    cand: dict[str, Any],
    t_compute_us: float,
    t_memory_us: float,
    t_l2_us: float,
    t_launch_us: float,
) -> None:
    tc = round(max(0.0, float(t_compute_us)), 4)
    tm = round(max(0.0, float(t_memory_us)), 4)
    tl2 = round(max(0.0, float(t_l2_us)), 4)
    tl = round(max(0.0, float(t_launch_us)), 4)
    cand["t_compute_us"] = tc
    cand["t_memory_us"] = tm
    cand["t_l2_us"] = tl2
    cand["t_launch_us"] = tl
    cand["physical_features"] = {
        "t_compute_us": tc,
        "t_memory_us": tm,
        "t_l2_us": tl2,
        "t_launch_us": tl,
    }


def _normalize_core_features(
    t_comp_raw: float,
    t_mem_raw: float,
    t_l2_raw: float,
    t_launch_us: float,
    predicted_wall_us: float,
) -> tuple[float, float, float, float]:
    """Scale `(t_comp, t_mem, t_l2)` uniformly so `max(t_comp, t_mem + t_l2) + t_launch == predicted_wall_us`."""
    wall = max(0.0, float(predicted_wall_us))
    tl = max(0.0, min(float(t_launch_us), wall))
    core_target = max(0.0, wall - tl)
    tc_r = max(0.0, float(t_comp_raw))
    tm_r = max(0.0, float(t_mem_raw))
    tl2_r = max(0.0, float(t_l2_raw))
    core_raw = max(tc_r, tm_r + tl2_r)
    if core_raw <= 1e-12:
        return (0.0, core_target, 0.0, tl)
    scale = core_target / core_raw
    return (tc_r * scale, tm_r * scale, tl2_r * scale, tl)


def _decompose_family_features(
    fam: str,
    spec: Mapping[str, Any],
    dev: GPU,
    dtype: str,
    bs: Mapping[str, Any],
    lp: Mapping[str, Any],
    launch_mode: str,
    predicted_wall_us: float,
    cfg: Mapping[str, Any],
) -> tuple[float, float, float, float]:
    reg_entries = {str(r["regime"]): r for r in lp.get("regimes", [])}
    reg_info = reg_entries.get(str(launch_mode))
    if reg_info is not None:
        t_launch = float(reg_info.get("launch_overhead_us", 0.0))
    else:
        t_launch = (float(dev.eager_tau) if "eager" in str(launch_mode) else float(dev.tau_graph)) * 1e6

    eff_dt = str(cfg.get("dtype") or dtype)
    bpe = float(dtype_bytes(eff_dt))
    bw = max(float(dev.BW), 1.0)
    l2_bw = float(dev.l2_bw_gbs if dev.l2_bw_gbs is not None else (bw / 1e9) * 2.5) * 1e9
    f_peak = max(float(dev.peak_flops(eff_dt, sparse_24=bool(cfg.get("sparse_24", False)))), 1.0)

    if fam in ("gemm", "fused_mlp"):
        m = int(spec.get("m", 256))
        n = int(spec.get("n", 4096))
        k = int(spec.get("k", 4096))
        batch = int(spec.get("batch", 1))
        mult = 2.0 if fam == "fused_mlp" else 1.0
        flops = mult * 2.0 * float(batch * m * n * k)
        t_comp_raw = (flops / f_peak) * 1e6
        dram_mib = bs.get("est_dram_traffic_mib")
        cold_bytes = mult * float(batch) * float(m * k + k * n + m * n) * bpe
        if isinstance(dram_mib, numbers.Real) and not isinstance(dram_mib, bool) and float(dram_mib) > 0.0:
            dram_bytes = float(dram_mib) * (1024.0 ** 2)
        else:
            dram_bytes = cold_bytes
        bm = max(16, int(cfg.get("BLOCK_M") or bs.get("BLOCK_M", 128)))
        bn = max(16, int(cfg.get("BLOCK_N") or bs.get("BLOCK_N", 128)))
        tiles_m = max(1, math.ceil(m / bm))
        tiles_n = max(1, math.ceil(n / bn))
        naive_ab = mult * float(batch) * float(tiles_n * m * k + tiles_m * k * n) * bpe
        l2_reuse = float(bs.get("est_l2_reuse_ratio", 0.0) or 0.0)
        l2_bytes = max(0.0, naive_ab * l2_reuse) if l2_reuse > 0.0 else max(0.0, naive_ab - dram_bytes)
        t_mem_raw = (dram_bytes / bw) * 1e6
        t_l2_raw = (l2_bytes / max(l2_bw, 1.0)) * 1e6
        return _normalize_core_features(t_comp_raw, t_mem_raw, t_l2_raw, t_launch, predicted_wall_us)

    if fam == "attention":
        t_mma = float(bs.get("t_mma_us", 0.0) or 0.0)
        t_sfu = float(bs.get("t_sfu_exp2_us", 0.0) or 0.0)
        t_hbm = float(bs.get("t_hbm_us", 0.0) or 0.0)
        if t_mma <= 0.0 and t_hbm <= 0.0:
            batch = int(spec.get("batch", 1))
            hq = int(spec.get("num_q_heads", 32))
            hkv = int(spec.get("num_kv_heads", 8) or 8)
            q_len = int(spec.get("q_len", 1))
            kv_len = int(spec.get("kv_len", 4096))
            hd = int(spec.get("head_dim", 128))
            t_mma = (4.0 * float(batch * hq * q_len * kv_len * hd) / f_peak) * 1e6
            t_hbm = (float(batch * (hq * q_len * 2 + hkv * kv_len * 2) * hd) * bpe / bw) * 1e6
        kv_bytes = float(int(spec.get("kv_len", 4096)) * int(spec.get("head_dim", 128)) * 2) * bpe
        l2_frac = 0.12 if (dev.sram_bytes > 0.0 and kv_bytes <= dev.sram_bytes) else 0.04
        return _normalize_core_features(t_mma + t_sfu, t_hbm, t_hbm * l2_frac, t_launch, predicted_wall_us)

    if fam == "moe":
        tokens = int(spec.get("total_tokens", 128))
        top_k = int(spec.get("top_k_experts", 8))
        num_e = int(spec.get("num_experts", 64))
        hd = int(spec.get("hidden_dim", 4096))
        ffn = int(spec.get("ffn_dim", 14336))
        active_e = min(num_e, max(1, int(round(num_e * (1.0 - (1.0 - top_k / float(num_e)) ** tokens)))))
        flops = 6.0 * float(tokens * top_k * hd * ffn)
        hbm_b = (3.0 * float(active_e * hd * ffn) + float(tokens * top_k) * float(2 * hd + 2 * ffn)) * bpe
        t_comp_raw = (flops / f_peak) * 1e6
        t_mem_raw = (hbm_b / bw) * 1e6
        l2_frac = 0.15 if bool(bs.get("weights_fit_l2")) else 0.04
        return _normalize_core_features(t_comp_raw, t_mem_raw, t_mem_raw * l2_frac, t_launch, predicted_wall_us)

    # reduction / recurrent_megakernel
    rows = int(spec.get("num_rows", 128))
    hd = int(spec.get("hidden_dim", 4096))
    steps = int(spec.get("recurrent_steps", 8)) if fam == "recurrent_megakernel" else 1
    elems = float(rows * hd * steps)
    f_fp32 = max(float(dev.peak_flops("fp32")), 1.0)
    f_sfu = max(float(dev.sfu_flops()), 1.0)
    t_comp_raw = (elems * 5.0 / f_fp32 + elems * 1.0 / f_sfu) * 1e6
    t_mem_raw = (elems * 2.0 * bpe / bw) * 1e6
    l2_frac = 0.12 if (bool(bs.get("second_pass_l2_resident_est")) or fam == "recurrent_megakernel") else 0.04
    return _normalize_core_features(t_comp_raw, t_mem_raw, t_mem_raw * l2_frac, t_launch, predicted_wall_us)


def _decompose_generic_features(
    predicted_wall_us: float,
    dev: GPU,
    launch_mode: str,
    *,
    compute_ratio: float = 0.65,
    l2_ratio: float = 0.10,
) -> tuple[float, float, float, float]:
    wall = max(0.0, float(predicted_wall_us))
    lm = str(launch_mode).lower()
    raw_launch = (float(dev.eager_tau) if "eager" in lm else float(dev.tau_graph)) * 1e6
    t_launch = min(raw_launch, wall * 0.85)
    core = max(0.0, wall - t_launch)
    t_mem = core / (1.0 + max(0.0, l2_ratio))
    t_l2 = core - t_mem
    t_comp = core * max(0.0, min(1.0, compute_ratio))
    return _normalize_core_features(t_comp, t_mem, t_l2, t_launch, wall)


def _estimate_neighbor_metrics(
    fam: str,
    spec: Mapping[str, Any],
    dev: GPU,
    cap: Any,
    dtype: str,
    bs: Mapping[str, Any],
    lp: Mapping[str, Any],
    nb_cfg: Mapping[str, Any],
    fallback_wall_us: float,
) -> tuple[float, float, int, tuple[float, float, float, float]]:
    """Compute physics-grounded `(pred_wall_us, smem_kb, est_regs, (tc, tm, tl2, tl))` for a neighbor config."""
    eff_dt = str(nb_cfg.get("dtype") or dtype)
    bpe = float(dtype_bytes(eff_dt))
    launch_mode = str(nb_cfg.get("launch_mode") or lp.get("recommended_regime", "cuda_graph_capture"))
    reg_entries = {str(r["regime"]): r for r in lp.get("regimes", [])}
    t_launch = float(
        reg_entries[launch_mode]["launch_overhead_us"]
        if launch_mode in reg_entries
        else ((dev.eager_tau if "eager" in launch_mode else dev.tau_graph) * 1e6)
    )
    if bool(nb_cfg.get("persistent", False)):
        t_launch *= 0.85

    if fam in ("gemm", "fused_mlp"):
        m = int(spec.get("m", 256))
        n = int(spec.get("n", 4096))
        k = int(spec.get("k", 4096))
        batch = int(spec.get("batch", 1))
        mult = 2.0 if fam == "fused_mlp" else 1.0
        bm = max(16, int(nb_cfg.get("BLOCK_M") or bs.get("BLOCK_M", 128)))
        bn = max(16, int(nb_cfg.get("BLOCK_N") or bs.get("BLOCK_N", 128)))
        bk = max(16, int(nb_cfg.get("BLOCK_K") or bs.get("BLOCK_K", 32)))
        ns = max(1, int(nb_cfg.get("num_stages") or bs.get("num_stages", 2)))
        nw = max(1, int(nb_cfg.get("num_warps") or bs.get("num_warps", 4)))
        sk = max(1, int(nb_cfg.get("split_k") or bs.get("split_k", 1)))
        pers = bool(nb_cfg.get("persistent", False))
        fp32_acc = bool(nb_cfg.get("fp32_accum", True))

        smem_kb = round(((bm * bk + bn * bk) * bpe * ns) / 1024.0, 2)
        acc_elems = float(bm * bn) / float(max(1, nw * int(cap.warp_size)))
        raw_regs = max(32, int(math.ceil(acc_elems * (1.0 if fp32_acc else 0.5) + 28.0)))
        max_r = int(nb_cfg.get("max_regs_per_thread") or cap.max_regs_per_thread_hw)
        est_regs = min(int(cap.max_regs_per_thread_hw), max(32, min(max_r, raw_regs)))

        res_ctas = 1
        if cap.occupancy_model_supported:
            threads_cta = min(int(cap.max_threads_per_cta), nw * int(cap.warp_size))
            occ = compute_sm_occupancy(est_regs, threads_cta, smem_kb * 1024.0, dev)
            res_ctas = int(occ.get("resident_ctas_per_sm") or 0)

        tiles_m = max(1, math.ceil(m / bm))
        tiles_n = max(1, math.ceil(n / bn))
        total_ctas = batch * tiles_m * tiles_n * sk
        wave_cap = max(1, int(dev.sm_count) * max(1, res_ctas))
        waves = max(1, math.ceil(total_ctas / wave_cap))
        wave_eff = total_ctas / float(waves * wave_cap)
        if pers:
            wave_eff = min(1.0, wave_eff + 0.12 * (1.0 - wave_eff))

        f_peak = max(float(dev.peak_flops(eff_dt, sparse_24=bool(nb_cfg.get("sparse_24", False)))), 1.0)
        bw = max(float(dev.BW), 1.0)
        l2_bw = float(dev.l2_bw_gbs if dev.l2_bw_gbs is not None else (bw / 1e9) * 2.5) * 1e9
        flops = mult * 2.0 * float(batch * m * n * k)
        reg_spill_pen = 1.0 + (0.18 if raw_regs > max_r + 16 else 0.0)
        t_comp = ((flops / f_peak) * 1e6 / max(0.35, wave_eff)) * reg_spill_pen

        cold_ab = mult * float(batch) * float(m * k + k * n) * bpe
        naive_ab = mult * float(batch) * float(tiles_n * m * k + tiles_m * k * n) * bpe
        l2_hit = min(0.85, (float(dev.sram_bytes) / max(cold_ab, 1.0)) * (1.08 if pers else 1.0))
        dram_ab = max(cold_ab, naive_ab * (1.0 - l2_hit))
        dram_bytes = dram_ab + mult * float(batch * m * n) * bpe
        l2_bytes = max(0.0, naive_ab - dram_ab)
        stage_pen = 1.0 + (0.12 if ns == 1 else (0.04 if ns == 2 else 0.0))
        t_reduce = ((float(batch * m * n) * 4.0 * float(sk + 1) / bw) * 1e6 + float(dev.tau_graph) * 1e6) if sk > 1 else 0.0
        t_mem = (dram_bytes / bw) * 1e6 * stage_pen * reg_spill_pen + t_reduce
        t_l2 = (l2_bytes / max(l2_bw, 1.0)) * 1e6
        pred_wall = round(max(t_comp, t_mem + t_l2) + t_launch, 4)
        return pred_wall, smem_kb, est_regs, (t_comp, t_mem, t_l2, t_launch)

    # Non-GEMM families: adjust from scaffold baseline
    smem_kb = round(float(bs.get("staged_smem_kb", bs.get("smem_kb", 16.0))), 2)
    max_r = int(nb_cfg.get("max_regs_per_thread") or bs.get("est_regs_per_thread", 64))
    est_regs = min(int(cap.max_regs_per_thread_hw), max(32, max_r))
    feats = _decompose_family_features(fam, spec, dev, eff_dt, bs, lp, launch_mode, fallback_wall_us, nb_cfg)
    tc, tm, tl2, tl = feats
    if bool(nb_cfg.get("persistent", False)):
        tl *= 0.85
    if bool(nb_cfg.get("fast_math_sfu", False)):
        tc *= 0.92
    pred_wall = round(max(tc, tm + tl2) + tl, 4)
    return pred_wall, smem_kb, est_regs, (tc, tm, tl2, tl)


class MultiFactorCalibrator:
    """Pure-Python 4-factor physical latency calibrator (zero NumPy).

    Fits bounded non-negative multipliers `(a_compute, a_memory, a_l2, a_launch)` via
    regularized coordinate descent minimizing relative squared error with shrinkage toward `(1, 1, 1, 1)`:

        hat_T = max(a_compute * t_compute, a_memory * t_memory + a_l2 * t_l2) + a_launch * t_launch
    """

    FACTOR_NAMES: tuple[str, ...] = ("a_compute", "a_memory", "a_l2", "a_launch")

    def __init__(
        self,
        *,
        reg_lambda: float = 0.02,
        bounds: tuple[float, float] = (0.0, 10.0),
        max_iters: int = 50,
        tol: float = 1e-7,
        factors: Mapping[str, float] | Sequence[float] | None = None,
    ) -> None:
        self.reg_lambda = _strict_float(reg_lambda, "reg_lambda", min_val=0.0)
        if not isinstance(bounds, Sequence) or len(bounds) != 2:
            raise ValueError("bounds must be a 2-tuple (low, high)")
        lo = _strict_float(bounds[0], "bounds[0]", min_val=0.0)
        hi = _strict_float(bounds[1], "bounds[1]", min_val=lo)
        self.bounds: tuple[float, float] = (lo, hi)
        self.max_iters = _strict_int(max_iters, "max_iters", min_val=1, max_val=2000)
        self.tol = _strict_float(tol, "tol", min_val=0.0)
        anchor = max(lo, min(hi, 1.0))
        self._a: list[float] = [anchor, anchor, anchor, anchor]
        if factors is not None:
            self._set_factors(factors)

    def _set_factors(self, factors: Mapping[str, float] | Sequence[float]) -> None:
        lo, hi = self.bounds
        if isinstance(factors, Mapping):
            vals = [float(factors.get(name, 1.0)) for name in self.FACTOR_NAMES]
        elif isinstance(factors, Sequence) and not isinstance(factors, (str, bytes)) and len(factors) == 4:
            vals = [float(v) for v in factors]
        else:
            raise ValueError("factors must be a 4-element sequence or mapping with keys a_compute/a_memory/a_l2/a_launch")
        for idx, v in enumerate(vals):
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"factor {self.FACTOR_NAMES[idx]} must be finite >= 0, got {v!r}")
            self._a[idx] = max(lo, min(hi, v))

    @property
    def factors(self) -> dict[str, float]:
        return {name: round(self._a[i], 4) for i, name in enumerate(self.FACTOR_NAMES)}

    @property
    def factors_tuple(self) -> tuple[float, float, float, float]:
        return (self._a[0], self._a[1], self._a[2], self._a[3])

    @staticmethod
    def _eval_vec(a: Sequence[float], tc: float, tm: float, tl2: float, tl: float) -> float:
        return max(a[0] * tc, a[1] * tm + a[2] * tl2) + a[3] * tl

    def predict(self, features: Mapping[str, Any] | Sequence[float]) -> float:
        parsed = _extract_physical_features(features)
        if parsed is None:
            raise ValueError("features must provide non-negative finite (t_compute_us, t_memory_us, t_l2_us, t_launch_us)")
        tc, tm, tl2, tl = parsed
        return float(self._eval_vec(self._a, tc, tm, tl2, tl))

    @staticmethod
    def _parse_samples(
        samples: Sequence[Mapping[str, Any] | tuple[Any, float]],
    ) -> list[tuple[float, float, float, float, float]]:
        parsed: list[tuple[float, float, float, float, float]] = []
        for s in samples:
            if isinstance(s, Mapping):
                feats = _extract_physical_features(s)
                y_raw = s.get("measured_us", s.get("y"))
            elif isinstance(s, Sequence) and not isinstance(s, (str, bytes)) and len(s) == 2:
                feats = _extract_physical_features(s[0])
                y_raw = s[1]
            else:
                raise ValueError(f"Unsupported calibration sample format: {s!r}")
            if feats is None:
                raise ValueError(f"Calibration sample missing valid 4-factor physical features: {s!r}")
            y = _strict_float(y_raw, "measured_us", min_val=0.0, exclusive_min=True)
            parsed.append((feats[0], feats[1], feats[2], feats[3], y))
        return parsed

    def _objective(self, a: Sequence[float], data: Sequence[tuple[float, float, float, float, float]]) -> float:
        loss = 0.0
        for tc, tm, tl2, tl, y in data:
            pred = self._eval_vec(a, tc, tm, tl2, tl)
            r = (pred - y) / y
            loss += r * r
        reg = self.reg_lambda * sum((v - 1.0) * (v - 1.0) for v in a)
        return loss + reg

    @staticmethod
    def _minimize_1d_piecewise(
        terms: Sequence[tuple[float, float, float, float, float]],
        lo: float,
        hi: float,
        reg_lambda: float,
    ) -> float:
        """Exact global minimizer on `[lo, hi]` for `sum_i ((max(u_i, v_i + w_i*a) + c_i - y_i)/y_i)^2 + reg*(a-1)^2`."""
        # Start with prior: reg * (a - 1)^2 = reg*a^2 - 2*reg*a + reg
        quad_a = reg_lambda
        quad_b = reg_lambda
        quad_c = reg_lambda
        events: list[tuple[float, float, float, float, float]] = []

        for u_i, v_i, w_i, c_i, y_i in terms:
            inv_y = 1.0 / y_i
            if w_i <= 1e-15:
                r0 = (max(u_i, v_i) + c_i - y_i) * inv_y
                quad_c += r0 * r0
                continue
            p_i = (w_i * inv_y) ** 2
            d_i = (y_i - v_i - c_i) * inv_y
            q_i = (w_i * inv_y) * d_i
            s_i = d_i * d_i
            if math.isinf(u_i) and u_i < 0.0:
                quad_a += p_i
                quad_b += q_i
                quad_c += s_i
                continue
            kink = (u_i - v_i) / w_i
            r_const = (u_i + c_i - y_i) * inv_y
            c_const = r_const * r_const
            if kink <= lo:
                quad_a += p_i
                quad_b += q_i
                quad_c += s_i
            elif kink >= hi:
                quad_c += c_const
            else:
                quad_c += c_const
                events.append((kink, p_i, q_i, s_i, c_const))

        events.sort(key=lambda e: e[0])
        anchor = max(lo, min(hi, 1.0))
        best_a = anchor
        best_val = math.inf

        def _check(pt: float, qa: float, qb: float, qc: float) -> None:
            nonlocal best_a, best_val
            val = (qa * pt - 2.0 * qb) * pt + qc
            if val < best_val - 1e-12 or (abs(val - best_val) <= 1e-12 and abs(pt - 1.0) < abs(best_a - 1.0)):
                best_val = val
                best_a = pt

        idx = 0
        n_ev = len(events)
        seg_l = lo
        while True:
            seg_r = events[idx][0] if idx < n_ev else hi
            if seg_r >= seg_l:
                _check(seg_l, quad_a, quad_b, quad_c)
                _check(seg_r, quad_a, quad_b, quad_c)
                if seg_l <= anchor <= seg_r:
                    _check(anchor, quad_a, quad_b, quad_c)
                if quad_a > 1e-18:
                    cand = max(seg_l, min(seg_r, quad_b / quad_a))
                    _check(cand, quad_a, quad_b, quad_c)
            if idx >= n_ev:
                break
            k_cur = events[idx][0]
            while idx < n_ev and events[idx][0] <= k_cur + 1e-12:
                _, p_i, q_i, s_i, c_const = events[idx]
                quad_c -= c_const
                quad_a += p_i
                quad_b += q_i
                quad_c += s_i
                idx += 1
            seg_l = k_cur

        return max(lo, min(hi, best_a))

    def _run_cd_from(
        self,
        init_a: list[float],
        data: Sequence[tuple[float, float, float, float, float]],
    ) -> tuple[list[float], float, int, bool]:
        lo, hi = self.bounds
        a = [max(lo, min(hi, float(v))) for v in init_a]
        cur_obj = self._objective(a, data)
        converged = False
        iters_done = 0

        for it in range(1, self.max_iters + 1):
            iters_done = it
            max_delta = 0.0
            # Sweep coordinates: launch (linear), compute, memory, l2
            for coord in (3, 0, 1, 2):
                old_val = a[coord]
                terms: list[tuple[float, float, float, float, float]] = []
                if coord == 0:
                    # max(a_m*tm + a_l*tl2, 0 + tc*a_c) + a_k*tl
                    for tc, tm, tl2, tl, y in data:
                        terms.append((a[1] * tm + a[2] * tl2, 0.0, tc, a[3] * tl, y))
                elif coord == 1:
                    # max(a_c*tc, a_l*tl2 + tm*a_m) + a_k*tl
                    for tc, tm, tl2, tl, y in data:
                        terms.append((a[0] * tc, a[2] * tl2, tm, a[3] * tl, y))
                elif coord == 2:
                    # max(a_c*tc, a_m*tm + tl2*a_l) + a_k*tl
                    for tc, tm, tl2, tl, y in data:
                        terms.append((a[0] * tc, a[1] * tm, tl2, a[3] * tl, y))
                else:
                    # max(-inf, core + tl*a_k) + 0
                    for tc, tm, tl2, tl, y in data:
                        core = max(a[0] * tc, a[1] * tm + a[2] * tl2)
                        terms.append((-math.inf, core, tl, 0.0, y))
                new_val = self._minimize_1d_piecewise(terms, lo, hi, self.reg_lambda)
                a[coord] = new_val
                new_obj = self._objective(a, data)
                if new_obj > cur_obj + 1e-12:
                    a[coord] = old_val
                else:
                    cur_obj = new_obj
                    max_delta = max(max_delta, abs(new_val - old_val))
            if max_delta <= self.tol:
                converged = True
                break
        return a, cur_obj, iters_done, converged

    def fit(self, samples: Sequence[Mapping[str, Any] | tuple[Any, float]]) -> dict[str, Any]:
        data = self._parse_samples(samples)
        lo, hi = self.bounds
        anchor = max(lo, min(hi, 1.0))
        if not data:
            self._a = [anchor, anchor, anchor, anchor]
            return {
                "factors": self.factors,
                "n_samples": 0,
                "train_mape_pct": None,
                "objective": 0.0,
                "converged": True,
                "iters": 0,
            }

        starts: list[list[float]] = [[anchor, anchor, anchor, anchor]]
        ratios = [
            y / max(self._eval_vec((1.0, 1.0, 1.0, 1.0), tc, tm, tl2, tl), 1e-9)
            for tc, tm, tl2, tl, y in data
        ]
        med_s = max(lo, min(hi, float(statistics.median(ratios))))
        if abs(med_s - 1.0) > 1e-3:
            starts.append([med_s, med_s, med_s, med_s])

        best_a: list[float] = [1.0, 1.0, 1.0, 1.0]
        best_obj = math.inf
        best_iters = 0
        best_conv = False
        for st in starts:
            cand_a, cand_obj, it_c, conv_c = self._run_cd_from(st, data)
            if cand_obj < best_obj - 1e-12:
                best_a = cand_a
                best_obj = cand_obj
                best_iters = it_c
                best_conv = conv_c

        self._a = best_a
        errs = [
            abs(self._eval_vec(self._a, tc, tm, tl2, tl) - y) / max(y, 1e-9) * 100.0
            for tc, tm, tl2, tl, y in data
        ]
        return {
            "factors": self.factors,
            "n_samples": len(data),
            "train_mape_pct": round(float(statistics.mean(errs)), 2),
            "objective": round(float(best_obj), 6),
            "converged": bool(best_conv),
            "iters": int(best_iters),
        }

    def loo_mape(self, samples: Sequence[Mapping[str, Any] | tuple[Any, float]]) -> float | None:
        data = self._parse_samples(samples)
        n = len(data)
        if n < 2:
            return None
        errs: list[float] = []
        for i in range(n):
            train_sub = [
                ((tc, tm, tl2, tl), y)
                for j, (tc, tm, tl2, tl, y) in enumerate(data)
                if j != i
            ]
            sub = MultiFactorCalibrator(
                reg_lambda=self.reg_lambda,
                bounds=self.bounds,
                max_iters=self.max_iters,
                tol=self.tol,
            )
            sub.fit(train_sub)
            tc_i, tm_i, tl2_i, tl_i, y_i = data[i]
            pred_i = sub.predict((tc_i, tm_i, tl2_i, tl_i))
            errs.append(abs(pred_i - y_i) / max(y_i, 1e-9) * 100.0)
        return round(float(statistics.mean(errs)), 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reg_lambda": self.reg_lambda,
            "bounds": [self.bounds[0], self.bounds[1]],
            "max_iters": self.max_iters,
            "tol": self.tol,
            "factors": self.factors,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MultiFactorCalibrator":
        b_raw = data.get("bounds", (0.0, 10.0))
        return cls(
            reg_lambda=float(data.get("reg_lambda", 0.02)),
            bounds=(float(b_raw[0]), float(b_raw[1])),
            max_iters=int(data.get("max_iters", 50)),
            tol=float(data.get("tol", 1e-7)),
            factors=data.get("factors"),
        )


# ---------------------------------------------------------------------------
# 0b. Offline Compiler Feedback Helper (`ptxas --verbose`)
# ---------------------------------------------------------------------------


def compile_and_extract_ptx_evidence(
    ptx_source: str,
    gpu: str | GPU = "h100",
    *,
    timeout_s: float = 30.0,
    threads_per_cta: int | None = None,
    dynamic_smem_bytes: int | None = None,
) -> dict[str, Any]:
    """Compile PTX source offline with `ptxas --verbose --gpu-name=<arch>` and parse via `ptx_perf.parse_ptxas_log`.

    Returns `{"available": False, "reason": "ptxas_not_found"}` cleanly when `ptxas` is not on PATH.
    """
    if not isinstance(ptx_source, str) or not ptx_source.strip():
        raise ValueError("ptx_source must be a non-empty PTX source string")
    to_s = _strict_float(timeout_s, "timeout_s", min_val=0.5, max_val=600.0)
    dev = _resolve_gpu(gpu)

    ptxas_bin = shutil.which("ptxas")
    if not ptxas_bin:
        return {"available": False, "reason": "ptxas_not_found"}

    cap = get_arch_capability(dev)
    arch_raw = str(cap.arch).strip().lower()
    m_arch = re.fullmatch(r"sm_?(\d+[a-z]?)", arch_raw)
    if not m_arch:
        return {
            "available": False,
            "reason": f"unsupported_non_nvidia_arch:{cap.arch}",
            "device": dev.name,
            "arch": cap.arch,
        }
    ptxas_arch = f"sm_{m_arch.group(1)}"
    if not ptxas_arch.endswith("a") and re.search(rf"\.target\s+{re.escape(ptxas_arch)}a\b", ptx_source):
        ptxas_arch = f"{ptxas_arch}a"

    from .ptx_perf import parse_ptxas_log

    with tempfile.TemporaryDirectory(prefix="proofline_ptxas_") as tmpdir:
        ptx_path = Path(tmpdir) / "kernel.ptx"
        cubin_path = Path(tmpdir) / "kernel.cubin"
        ptx_path.write_text(ptx_source, encoding="utf-8")
        cmd = [ptxas_bin, "--verbose", f"--gpu-name={ptxas_arch}", "-o", str(cubin_path), str(ptx_path)]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=to_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "available": True,
                "compiled": False,
                "reason": "ptxas_timeout",
                "device": dev.name,
                "arch": ptxas_arch,
                "ptxas_path": ptxas_bin,
            }
        except OSError as exc:
            return {
                "available": True,
                "compiled": False,
                "reason": f"ptxas_exec_error:{exc}",
                "device": dev.name,
                "arch": ptxas_arch,
                "ptxas_path": ptxas_bin,
            }

    combined_log = "\n".join(part for part in (proc.stderr.strip(), proc.stdout.strip()) if part)
    if proc.returncode != 0:
        return {
            "available": True,
            "compiled": False,
            "reason": "ptxas_compile_failed",
            "device": dev.name,
            "arch": ptxas_arch,
            "ptxas_path": ptxas_bin,
            "returncode": int(proc.returncode),
            "ptxas_log": combined_log,
            "parsed": None,
            "kernels": [],
            "any_spill": None,
            "registers": None,
            "smem_bytes": None,
            "stack_bytes": None,
            "spill_store_bytes": None,
            "spill_load_bytes": None,
        }

    parsed = parse_ptxas_log(
        combined_log,
        threads_per_cta=threads_per_cta,
        dynamic_smem_bytes=dynamic_smem_bytes,
        device=dev,
    )
    kernels = list(parsed.get("kernels") or [])
    k0 = kernels[0] if kernels else {}
    return {
        "available": True,
        "compiled": True,
        "reason": None,
        "device": dev.name,
        "arch": ptxas_arch,
        "ptxas_path": ptxas_bin,
        "returncode": 0,
        "ptxas_log": combined_log,
        "parsed": parsed,
        "status": parsed.get("status"),
        "evidence": parsed.get("evidence"),
        "n_kernels": int(parsed.get("n_kernels", len(kernels))),
        "any_spill": parsed.get("any_spill"),
        "kernels": kernels,
        "registers": k0.get("registers"),
        "smem_bytes": k0.get("smem_bytes"),
        "stack_bytes": k0.get("stack_bytes"),
        "spill_store_bytes": k0.get("spill_store_bytes"),
        "spill_load_bytes": k0.get("spill_load_bytes"),
    }


# ---------------------------------------------------------------------------
# 1. Executable Benchmark & FP32 Parity Harness Generator
# ---------------------------------------------------------------------------

def emit_operator_bench_harness(
    spec: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    dtype: str = "bf16",
    warmup: int = 15,
    iters: int = 50,
    l2_flush_mb: int = 64,
    rtol: float = 1e-2,
    atol: float = 1e-2,
) -> str:
    """Emit a self-contained runnable Python benchmark + FP32 parity harness script.

    Runs warmup, L2 flush, interleaved paired timing (CUDA events when available,
    perf_counter on CPU), 95% bootstrap CI, and strict FP32 parity verification,
    printing a JSON trial log compatible with `OperatorOptSession.record_trial`.
    """
    wu = _strict_int(warmup, "warmup", min_val=1, max_val=500)
    it = _strict_int(iters, "iters", min_val=3, max_val=5000)
    l2_mb = _strict_int(l2_flush_mb, "l2_flush_mb", min_val=0, max_val=512)
    _strict_float(rtol, "rtol", min_val=0.0)
    _strict_float(atol, "atol", min_val=0.0)
    cand_ids = [str(c.get("candidate_id", f"cand_{i}")) for i, c in enumerate(candidates)]

    code = (
        '"""Proofline AutoOpt Paired Benchmark & FP32 Parity Harness (L2-flushed, interleaved, 95% CI).\n'
        'Feed each JSON trial entry directly into `proofline autoopt record --state <session.json>`.\n'
        '"""\n'
        "import json\n"
        "import math\n"
        "import random\n"
        "import statistics\n"
        "import time\n"
        "import torch\n\n"
        f"OPERATOR_SPEC = {dict(spec)!r}\n"
        f"CANDIDATE_IDS = {cand_ids!r}\n"
        f"TARGET_DTYPE = {str(dtype)!r}\n\n"
        "def _bootstrap_ci95(samples, seed=0, n_boot=400):\n"
        "    if len(samples) < 2:\n"
        "        m = float(samples[0]) if samples else 0.0\n"
        "        return [m, m]\n"
        "    rng = random.Random(seed)\n"
        "    n = len(samples)\n"
        "    meds = sorted(statistics.median(samples[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))\n"
        "    return [round(meds[int(0.025 * n_boot)], 4), round(meds[int(0.975 * n_boot)], 4)]\n\n"
        "def benchmark_candidate(ref_fn, cand_fn, inputs, *, warmup="
        f"{wu}, iters={it}, l2_flush_mb={l2_mb}, rtol={rtol}, atol={atol}):\n"
        "    \"\"\"Run FP32 parity check + L2-flushed interleaved timing for one candidate.\"\"\"\n"
        "    use_cuda = torch.cuda.is_available() and any(torch.is_tensor(x) and x.is_cuda for x in inputs)\n"
        "    cuda_dev = next((x.device for x in inputs if torch.is_tensor(x) and x.is_cuda), None)\n"
        "    with torch.no_grad():\n"
        "        y_ref = ref_fn(*inputs)\n"
        "        y_cand = cand_fn(*inputs)\n"
        "    if torch.is_tensor(y_ref) and torch.is_tensor(y_cand) and tuple(y_ref.shape) == tuple(y_cand.shape):\n"
        "        diff = (y_ref.float() - y_cand.float()).abs()\n"
        "        max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0\n"
        "        max_rel = float((diff / y_ref.float().abs().clamp(min=1e-8)).max().item()) if diff.numel() > 0 else 0.0\n"
        "        parity_ok = bool(torch.isfinite(y_cand).all().item() and torch.allclose(y_ref.float(), y_cand.float(), rtol=rtol, atol=atol))\n"
        "    else:\n"
        "        max_abs, max_rel, parity_ok = float('inf'), float('inf'), False\n"
        "    flush_buf = torch.empty(int(l2_flush_mb * 1024 * 1024 // 4), dtype=torch.int32, device=cuda_dev) if (use_cuda and cuda_dev is not None and l2_flush_mb > 0) else None\n"
        "    for _ in range(warmup):\n"
        "        ref_fn(*inputs)\n"
        "        cand_fn(*inputs)\n"
        "    if use_cuda:\n"
        "        torch.cuda.synchronize()\n"
        "    ref_us, cand_us = [], []\n"
        "    for i in range(iters):\n"
        "        order = ('ref', 'cand') if (i % 2 == 0) else ('cand', 'ref')\n"
        "        for tag in order:\n"
        "            if flush_buf is not None:\n"
        "                flush_buf.zero_()\n"
        "            if use_cuda:\n"
        "                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)\n"
        "                ev0.record()\n"
        "                (ref_fn if tag == 'ref' else cand_fn)(*inputs)\n"
        "                ev1.record()\n"
        "                torch.cuda.synchronize()\n"
        "                dt_us = float(ev0.elapsed_time(ev1)) * 1000.0\n"
        "            else:\n"
        "                t0 = time.perf_counter()\n"
        "                (ref_fn if tag == 'ref' else cand_fn)(*inputs)\n"
        "                dt_us = (time.perf_counter() - t0) * 1e6\n"
        "            (ref_us if tag == 'ref' else cand_us).append(dt_us)\n"
        "    med_ref = float(statistics.median(ref_us))\n"
        "    med_cand = float(statistics.median(cand_us))\n"
        "    return {\n"
        "        'ref_median_us': round(med_ref, 4),\n"
        "        'measured_us': round(med_cand, 4),\n"
        "        'measured_ci95_us': _bootstrap_ci95(cand_us),\n"
        "        'speedup_vs_ref_x': round(med_ref / max(med_cand, 1e-9), 4),\n"
        "        'parity_passed': parity_ok,\n"
        "        'max_abs_diff': None if not math.isfinite(max_abs) else float(f'{max_abs:.4e}'),\n"
        "        'max_rel_diff': None if not math.isfinite(max_rel) else float(f'{max_rel:.4e}'),\n"
        "    }\n\n"
        "if __name__ == '__main__':\n"
        "    print(json.dumps({'spec': OPERATOR_SPEC, 'candidates': CANDIDATE_IDS, 'status': 'harness_ready'}, indent=2))\n"
    )
    ast.parse(code)
    return code


# ---------------------------------------------------------------------------
# 2. One-Shot Discover + Portfolio + 4-Gate Pre-GPU Pruner
# ---------------------------------------------------------------------------

def auto_optimize_operator(
    spec: Mapping[str, Any],
    gpu: str | GPU = "h100",
    *,
    dtype: str = "bf16",
    target_efficiency: float = 0.85,
    max_candidates: int = 5,
    verify_numeric: bool = True,
    max_rel_error: float | None = None,
    min_sqnr_db: float | None = None,
    input_bound: float = 6.0,
    outlier_ratio: float = 3.5,
) -> dict[str, Any]:
    """Build a complete zero-GPU operator optimization plan, pruned candidate portfolio, and harness.

    `spec` requires `'mode'` in `('family', 'einsum', 'egraph', 'semiring')`:
      - `family`: `{'mode': 'family', 'family': 'gemm'|'attention'|'reduction'|'moe'|'fused_mlp'|'recurrent_megakernel', ...shape kwargs}`
      - `einsum`: `{'mode': 'einsum', 'equation': 'ijk,jr,kr->ir', 'dim_sizes': {...}, 'atomic_dims': [...]}`
      - `egraph`: `{'mode': 'egraph', 'preset': 'mla_decode', ...}` OR `{'mode': 'egraph', 'expr': '...', 'tensors': {...}}`
      - `semiring`: `{'mode': 'semiring', 'kind': 'mamba2', 'seq_len': 4096, 'hidden_dim': 2048, 'state_dim': 64}`
    """
    if not isinstance(spec, Mapping):
        raise ValueError("spec must be a mapping with 'mode'")
    mode = str(spec.get("mode", "")).strip().lower()
    if mode not in AUTOOPT_MODES:
        raise ValueError(f"spec['mode'] must be one of {AUTOOPT_MODES}, got {mode!r}")

    dev = _resolve_gpu(gpu)
    cap = get_arch_capability(dev)
    tgt_eff = _strict_float(target_efficiency, "target_efficiency", min_val=0.1, max_val=1.0)
    max_cands = _strict_int(max_candidates, "max_candidates", min_val=1, max_val=16)
    _strict_bool(verify_numeric, "verify_numeric")
    in_bnd = _strict_float(input_bound, "input_bound", min_val=1e-9, exclusive_min=True)
    out_r = _strict_float(outlier_ratio, "outlier_ratio", min_val=1.0)
    if max_rel_error is not None:
        max_rel_error = _strict_float(max_rel_error, "max_rel_error", min_val=0.0, exclusive_min=True)
    if min_sqnr_db is not None:
        min_sqnr_db = _strict_float(min_sqnr_db, "min_sqnr_db", min_val=-20.0, max_val=240.0)

    spec_clean = dict(spec)
    stab_dtype = _safe_stability_dtype(dtype)
    discovery: dict[str, Any] = {}
    hbl_hint: dict[str, Any] | None = None
    candidates_raw: list[dict[str, Any]] = []
    model_floor_us = 1.0
    baseline_wall_us = 10.0
    accuracy_pareto_summary: dict[str, Any] | None = None
    harness_rtol = 1e-2
    harness_atol = 1e-2

    if mode == "family":
        fam = str(spec_clean.get("family", "gemm")).strip().lower()
        shape_kw = {k: v for k, v in spec_clean.items() if k in _SCAFFOLD_KWARGS}
        # Primary optimal scaffold
        sc_opt = synthesize_kernel_scaffold(fam, dev, dtype=dtype, backend="triton", include_launch_wrapper=True, **shape_kw)
        lp = sc_opt["launch_plan"]
        reg_map = {r["regime"]: float(r["total_wall_us"]) for r in lp["regimes"]}
        baseline_wall_us = reg_map["eager_triton_python"]
        best_launch = str(lp["recommended_regime"])
        model_floor_us = float(lp["recommended_wall_us"])
        bs = sc_opt["schedule_summary"]
        smem_kb = float(bs.get("staged_smem_kb", bs.get("smem_kb", 16.0)))
        regs_t = int(bs.get("est_regs_per_thread", 64))

        # Candidate 0: Eager baseline reference
        base_cfg = {"strategy": "baseline_eager", "backend": "pytorch_eager", "launch_mode": "eager_triton_python", "fp32_accum": True}
        c_eager = {
            "candidate_id": f"{fam}_eager_baseline",
            "strategy": "baseline_eager",
            "backend": "pytorch_eager",
            "launch_mode": "eager_triton_python",
            "predicted_wall_us": round(baseline_wall_us, 4),
            "smem_kb": 0.0,
            "regs_per_thread": 32,
            "stability": check_algebraic_stability("direct", stab_dtype),
            "ast_valid": True,
            "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
            "config": base_cfg,
            "code": None,
        }
        _attach_physical_features(
            c_eager,
            *_decompose_family_features(fam, spec_clean, dev, dtype, bs, lp, "eager_triton_python", baseline_wall_us, base_cfg),
        )
        candidates_raw.append(c_eager)

        # Candidate 1: Default solver-optimal Triton + recommended launch wrapper
        opt_cfg = {
            "strategy": "solver_optimal_triton",
            "backend": "triton",
            "launch_mode": best_launch,
            "max_regs_per_thread": min(cap.max_regs_per_thread_hw, max(32, regs_t)),
            "BLOCK_M": bs.get("BLOCK_M"),
            "BLOCK_N": bs.get("BLOCK_N"),
            "BLOCK_K": bs.get("BLOCK_K"),
            "num_warps": bs.get("num_warps", 4),
            "num_stages": bs.get("num_stages", 2),
            "split_k": bs.get("split_k", 1),
            "swizzle_xor": True,
            "fp32_accum": True,
        }
        c_opt = {
            "candidate_id": f"{fam}_triton_{best_launch}",
            "strategy": "solver_optimal_triton",
            "backend": "triton",
            "launch_mode": best_launch,
            "predicted_wall_us": round(model_floor_us, 4),
            "smem_kb": round(smem_kb, 2),
            "regs_per_thread": regs_t,
            "stability": check_algebraic_stability("direct", stab_dtype),
            "ast_valid": bool(sc_opt["static_audit"]["ast_syntax_valid"]),
            "static_audit": sc_opt["static_audit"],
            "config": opt_cfg,
            "code": sc_opt["code"],
        }
        _attach_physical_features(
            c_opt,
            *_decompose_family_features(fam, spec_clean, dev, dtype, bs, lp, best_launch, model_floor_us, opt_cfg),
        )
        candidates_raw.append(c_opt)

        # Candidate 2: Register-capped higher-occupancy Triton variant (prevents register-cliff spill!)
        cap_regs = _step_down_reg_cliff(min(128, max(64, regs_t)))
        sc_rc = synthesize_kernel_scaffold(
            fam, dev, dtype=dtype, backend="triton", include_launch_wrapper=True, max_regs_per_thread=cap_regs, **shape_kw
        )
        bs_rc = sc_rc["schedule_summary"]
        rc_launch = str(sc_rc["launch_plan"]["recommended_regime"])
        rc_wall = float(sc_rc["launch_plan"]["recommended_wall_us"])
        rc_cfg = {
            "strategy": "register_capped_high_occupancy",
            "backend": "triton",
            "launch_mode": rc_launch,
            "max_regs_per_thread": cap_regs,
            "BLOCK_M": bs_rc.get("BLOCK_M"),
            "BLOCK_N": bs_rc.get("BLOCK_N"),
            "BLOCK_K": bs_rc.get("BLOCK_K"),
            "num_warps": bs_rc.get("num_warps", 4),
            "num_stages": bs_rc.get("num_stages", 2),
            "split_k": bs_rc.get("split_k", 1),
            "swizzle_xor": True,
            "fp32_accum": True,
        }
        c_rc = {
            "candidate_id": f"{fam}_triton_regcap{cap_regs}",
            "strategy": "register_capped_high_occupancy",
            "backend": "triton",
            "launch_mode": rc_launch,
            "predicted_wall_us": round(rc_wall, 4),
            "smem_kb": round(float(bs_rc.get("staged_smem_kb", bs_rc.get("smem_kb", 12.0))), 2),
            "regs_per_thread": min(cap_regs, int(bs_rc.get("est_regs_per_thread", cap_regs))),
            "stability": check_algebraic_stability("direct", stab_dtype),
            "ast_valid": bool(sc_rc["static_audit"]["ast_syntax_valid"]),
            "static_audit": sc_rc["static_audit"],
            "config": rc_cfg,
            "code": sc_rc["code"],
        }
        _attach_physical_features(
            c_rc,
            *_decompose_family_features(fam, spec_clean, dev, dtype, bs_rc, sc_rc["launch_plan"], rc_launch, rc_wall, rc_cfg),
        )
        candidates_raw.append(c_rc)

        # Candidate 3: CUDA / CuTe PDL-chained C++ scaffold (respecting regime feasibility!)
        sc_cu = synthesize_kernel_scaffold(fam, dev, dtype=dtype, backend="cuda", include_launch_wrapper=True, **shape_kw)
        reg_feas = {r["regime"]: bool(r.get("feasible", True)) for r in lp["regimes"]}
        use_pdl = reg_feas.get("pdl_cuda_graph_chain", False) and reg_map.get("pdl_cuda_graph_chain", 1e18) <= reg_map["cuda_graph_capture"]
        cu_launch = "pdl_cuda_graph_chain" if use_pdl else "cuda_graph_capture"
        cu_wall = min(float(reg_map.get(cu_launch, model_floor_us)), model_floor_us * 1.05)
        cu_cfg = {
            "strategy": "cuda_cute_pdl" if use_pdl else "cuda_cute_graph",
            "backend": "cuda",
            "launch_mode": cu_launch,
            "max_regs_per_thread": regs_t,
            "swizzle_xor": True,
            "fp32_accum": True,
        }
        c_cu = {
            "candidate_id": f"{fam}_cuda_cute_{'pdl' if use_pdl else 'graph'}",
            "strategy": "cuda_cute_pdl" if use_pdl else "cuda_cute_graph",
            "backend": "cuda",
            "launch_mode": cu_launch,
            "predicted_wall_us": round(cu_wall, 4),
            "smem_kb": round(smem_kb, 2),
            "regs_per_thread": regs_t,
            "stability": check_algebraic_stability("direct", stab_dtype),
            "ast_valid": True,
            "static_audit": sc_cu["static_audit"],
            "config": cu_cfg,
            "code": sc_cu["code"],
        }
        _attach_physical_features(
            c_cu,
            *_decompose_family_features(fam, spec_clean, dev, dtype, bs, lp, cu_launch, cu_wall, cu_cfg),
        )
        candidates_raw.append(c_cu)

        # Phase A Error-Speedup Pareto integration when max_rel_error or min_sqnr_db is specified
        if max_rel_error is not None or min_sqnr_db is not None:
            pareto_fam = _map_family_to_pareto(fam, spec_clean)
            pareto_kw = {k: v for k, v in spec_clean.items() if k in _PARETO_SHAPE_KWARGS}
            pareto_rep = analyze_operator_pareto(
                pareto_fam,
                dev,
                input_bound=in_bnd,
                outlier_ratio=out_r,
                max_rel_error=max_rel_error,
                min_sqnr_db=min_sqnr_db,
                **pareto_kw,
            )
            req = pareto_rep.get("requested_budget")
            eff_budget = float(req["max_rel_error"]) if (isinstance(req, Mapping) and req.get("max_rel_error") is not None) else (
                float(max_rel_error) if max_rel_error is not None else (10.0 ** (-float(min_sqnr_db or 40.0) / 20.0))
            )
            # Determine matching harness rtol/atol from winning error-feasible recipe
            if isinstance(req, Mapping) and req.get("feasible") and isinstance(req.get("autoopt_override"), Mapping):
                ov_req = req["autoopt_override"]
                if ov_req.get("tol_rtol") is not None:
                    harness_rtol = float(f"{float(ov_req['tol_rtol']):.6g}")
                else:
                    harness_rtol = float(f"{max(1e-5, eff_budget):.6g}")
                if ov_req.get("tol_atol") is not None:
                    harness_atol = float(f"{float(ov_req['tol_atol']):.6g}")
                else:
                    harness_atol = float(f"{max(1e-5, eff_budget * in_bnd):.6g}")
            else:
                harness_rtol = float(f"{max(1e-7, eff_budget):.6g}")
                harness_atol = float(f"{max(1e-7, eff_budget * in_bnd):.6g}")

            # Collect winning error-feasible recipe(s): primary winner + up to 1 distinct Pareto runner-up
            by_id = {str(p["recipe_id"]): p for p in pareto_rep.get("all_recipes", [])}
            picked_recipes: list[dict[str, Any]] = []
            if isinstance(req, Mapping) and req.get("feasible") and req.get("recommended_recipe_id"):
                win_rec = by_id.get(str(req["recommended_recipe_id"]))
                if win_rec is not None:
                    picked_recipes.append(win_rec)
            feasible_frontier = [
                p for p in pareto_rep.get("pareto_frontier", [])
                if (not p.get("overflow_risk"))
                and p.get("active_error") is not None
                and float(p["active_error"]) <= eff_budget * (1.0 + 1e-12)
                and all(p["recipe_id"] != x["recipe_id"] for x in picked_recipes)
            ]
            feasible_frontier.sort(key=lambda p: (float(p["t_total_us"]), float(p["active_error"])))
            for extra_rec in feasible_frontier[:1]:
                if len(picked_recipes) < 2:
                    picked_recipes.append(extra_rec)

            injected_ids: list[str] = []
            for rec in picked_recipes:
                rec_id = str(rec["recipe_id"])
                ov_rec = dict(rec.get("autoopt_override") or {})
                rec_dtype = str(rec.get("compute_dtype") or ov_rec.get("dtype") or dtype)
                rec_fp32_acc = bool(ov_rec.get("fp32_accum", rec.get("accum_dtype", "fp32") == "fp32"))
                rec_allow_tf32 = bool(ov_rec.get("allow_tf32", rec_dtype == "tf32"))
                rec_fast_sfu = bool(ov_rec.get("fast_math_sfu", rec.get("fast_math_sfu", False)))
                rec_ov: dict[str, Any] = {
                    "strategy": f"pareto_{rec_id}",
                    "backend": "triton",
                    "launch_mode": best_launch,
                    "dtype": rec_dtype,
                    "quant_mode": rec_id,
                    "recipe_id": rec_id,
                    "fp32_accum": rec_fp32_acc,
                    "allow_tf32": rec_allow_tf32,
                    "fast_math_sfu": rec_fast_sfu,
                    "sparse_24": bool(rec.get("sparse_24", False)),
                    "block_size": int(rec.get("block_size", 0)),
                    "approx_alg": str(rec.get("approx_alg", "direct")),
                    "hadamard_rotation": bool(rec.get("hadamard_rotation", False)),
                    "swizzle_xor": True,
                }
                sc_p = _synthesize_scaffold_with_overrides(
                    fam,
                    dev,
                    dtype=rec_dtype,
                    backend="triton",
                    include_launch_wrapper=True,
                    config_overrides=rec_ov,
                    fallback_dtype=dtype,
                    **shape_kw,
                )
                bs_p = sc_p["schedule_summary"]
                lp_p = sc_p["launch_plan"]
                p_launch = str(lp_p["recommended_regime"])
                rec_ov["launch_mode"] = p_launch
                rec_ov["max_regs_per_thread"] = min(cap.max_regs_per_thread_hw, max(32, int(bs_p.get("est_regs_per_thread", regs_t))))
                for tk in ("BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps", "num_stages", "split_k"):
                    if bs_p.get(tk) is not None and tk not in rec_ov:
                        rec_ov[tk] = bs_p[tk]
                p_wall = float(rec["t_total_us"])
                model_floor_us = min(model_floor_us, p_wall)
                p_smem = round(float(bs_p.get("staged_smem_kb", bs_p.get("smem_kb", smem_kb))), 2)
                p_regs = int(bs_p.get("est_regs_per_thread", regs_t))
                p_tc = float(rec.get("t_compute_us", 0.0)) + float(rec.get("t_sfu_us", 0.0))
                p_tm = float(rec.get("t_memory_us", 0.0))
                p_tl = float(rec.get("t_serial_us", 0.0))
                p_tl2 = p_tm * 0.08
                p_tc, p_tm, p_tl2, p_tl = _normalize_core_features(p_tc, p_tm, p_tl2, p_tl, p_wall)
                cand_id = f"{fam}_pareto_{rec_id}"
                injected_ids.append(cand_id)
                c_p = {
                    "candidate_id": cand_id,
                    "strategy": f"pareto_{rec_id}",
                    "backend": "triton",
                    "launch_mode": p_launch,
                    "predicted_wall_us": round(p_wall, 4),
                    "smem_kb": p_smem,
                    "regs_per_thread": p_regs,
                    "stability": {
                        **check_algebraic_stability("direct", _safe_stability_dtype(rec_dtype)),
                        "stable": not bool(rec.get("overflow_risk", False)),
                        "pareto_active_error": rec.get("active_error"),
                        "pareto_sqnr_db": rec.get("active_sqnr_db"),
                    },
                    "ast_valid": bool(sc_p["static_audit"]["ast_syntax_valid"]),
                    "static_audit": sc_p["static_audit"],
                    "config": rec_ov,
                    "code": sc_p["code"],
                    "pareto_recipe_id": rec_id,
                    "pareto_active_error": rec.get("active_error"),
                    "pareto_sqnr_db": rec.get("active_sqnr_db"),
                    "pareto_rtol": float(f"{float(ov_rec['tol_rtol']):.6g}") if ov_rec.get("tol_rtol") is not None else harness_rtol,
                    "pareto_atol": float(f"{float(ov_rec['tol_atol']):.6g}") if ov_rec.get("tol_atol") is not None else harness_atol,
                }
                _attach_physical_features(c_p, p_tc, p_tm, p_tl2, p_tl)
                candidates_raw.append(c_p)

            accuracy_pareto_summary = {
                "op_family": pareto_rep["op_family"],
                "max_rel_error": max_rel_error,
                "min_sqnr_db": min_sqnr_db,
                "effective_max_rel_error": eff_budget,
                "effective_min_sqnr_db": req["min_sqnr_db"] if isinstance(req, Mapping) else None,
                "input_bound": pareto_rep["input_bound"],
                "outlier_ratio": pareto_rep["outlier_ratio"],
                "provenance": pareto_rep["provenance"],
                "fp32_baseline_us": pareto_rep["fp32_baseline_us"],
                "bf16_baseline_us": pareto_rep["bf16_baseline_us"],
                "n_recipes_evaluated": pareto_rep["n_recipes_evaluated"],
                "n_pareto_points": pareto_rep["n_pareto_points"],
                "n_cliff_rejected": pareto_rep["n_cliff_rejected"],
                "requested_budget": req,
                "recommended_recipe_id": req.get("recommended_recipe_id") if isinstance(req, Mapping) else None,
                "recommended_label": req.get("label") if isinstance(req, Mapping) else None,
                "recommended_speedup_vs_fp32_x": req.get("speedup_vs_fp32_x") if isinstance(req, Mapping) else None,
                "recommended_speedup_vs_bf16_x": req.get("speedup_vs_bf16_x") if isinstance(req, Mapping) else None,
                "pareto_frontier": [
                    {
                        "recipe_id": p["recipe_id"],
                        "label": p["label"],
                        "t_total_us": p["t_total_us"],
                        "active_error": p["active_error"],
                        "active_sqnr_db": p["active_sqnr_db"],
                        "speedup_vs_fp32_x": p["speedup_vs_fp32_x"],
                        "speedup_vs_bf16_x": p["speedup_vs_bf16_x"],
                        "binding": p["binding"],
                    }
                    for p in pareto_rep.get("pareto_frontier", [])
                ],
                "cliff_rejected_ids": [p["recipe_id"] for p in pareto_rep.get("cliff_rejected", [])],
                "injected_candidate_ids": injected_ids,
                "harness_rtol": harness_rtol,
                "harness_atol": harness_atol,
            }

        discovery = {"stage": "family_schedule_and_launch", "launch_plan": lp, "best_schedule": bs}

    elif mode == "einsum":
        eq = str(spec_clean.get("equation", "")).strip()
        dim_sizes = spec_clean.get("dim_sizes")
        if not eq or not isinstance(dim_sizes, Mapping):
            raise ValueError("einsum mode requires 'equation' and 'dim_sizes'")
        atoms = spec_clean.get("atomic_dims", ())
        syn = synthesize_einsum_kernel(eq, dim_sizes, dev, dtype=dtype, atomic_dims=atoms, verify_z3=bool(spec_clean.get("verify_z3", False)))
        discovery = syn
        hbl = syn["hbl_multilevel_bound"]
        hbl_hint = syn["forge_tile_hint"]
        lr_us = float(syn["left_to_right_baseline"]["total_wall_us"])
        hw_us = float(syn["hardware_optimal_tree"]["total_wall_us"])
        fused_us = float(hbl["fused_roofline_floor_us"])
        baseline_wall_us = lr_us
        model_floor_us = min(hw_us, fused_us)
        tiles = syn["hbl_triton_tiles"]

        candidates_raw.append(
            {
                "candidate_id": "einsum_left_to_right_baseline",
                "strategy": "naive_left_to_right",
                "backend": "pytorch_eager",
                "launch_mode": "eager_triton_python",
                "predicted_wall_us": round(lr_us, 4),
                "smem_kb": 0.0,
                "regs_per_thread": 32,
                "stability": check_algebraic_stability("direct", stab_dtype),
                "ast_valid": True,
                "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                "config": {"strategy": "naive_left_to_right", "backend": "pytorch_eager", "launch_mode": "eager_triton_python"},
                "code": None,
            }
        )
        candidates_raw.append(
            {
                "candidate_id": "einsum_optimal_tree_torch",
                "strategy": "hw_optimal_contraction_tree",
                "backend": "pytorch_cuda_graph",
                "launch_mode": "cuda_graph_capture",
                "predicted_wall_us": round(hw_us, 4),
                "smem_kb": 16.0,
                "regs_per_thread": 64,
                "stability": check_algebraic_stability("matmul_reassoc", stab_dtype),
                "ast_valid": bool(syn["ast_syntax_valid"]),
                "static_audit": {"ast_syntax_valid": bool(syn["ast_syntax_valid"]), "smem_within_cta_cap": True},
                "config": {"strategy": "hw_optimal_contraction_tree", "backend": "pytorch_cuda_graph", "launch_mode": "cuda_graph_capture", **tiles},
                "code": syn["code"],
            }
        )
        candidates_raw.append(
            {
                "candidate_id": "einsum_fused_hbl_triton",
                "strategy": "fused_hbl_tiled_triton",
                "backend": "triton",
                "launch_mode": "cuda_graph_capture",
                "predicted_wall_us": round(fused_us, 4),
                "smem_kb": round(float(tiles["BLOCK_M"] * tiles["BLOCK_K"] + tiles["BLOCK_K"] * tiles["BLOCK_N"]) * dtype_bytes(dtype) / 1024.0, 2),
                "regs_per_thread": 96,
                "stability": check_algebraic_stability("matmul_reassoc", stab_dtype),
                "ast_valid": bool(syn["ast_syntax_valid"]),
                "static_audit": {"ast_syntax_valid": bool(syn["ast_syntax_valid"]), "smem_within_cta_cap": True},
                "config": {"strategy": "fused_hbl_tiled_triton", "backend": "triton", "launch_mode": "cuda_graph_capture", "num_warps": 4, "num_stages": 3, "swizzle_xor": True, "fp32_accum": True, **tiles},
                "code": syn["code"],
            }
        )

    elif mode == "egraph":
        if "expr" in spec_clean and "tensors" in spec_clean:
            eg_rep = discover_egraph_from_expr(
                str(spec_clean["expr"]),
                spec_clean["tensors"],
                dev,
                dtype=dtype,
                eval_mode=bool(spec_clean.get("eval_mode", True)),
                verify_numeric=verify_numeric,
            )
        else:
            preset = str(spec_clean.get("preset", "mla_decode"))
            eg_kw = {k: v for k, v in spec_clean.items() if k in ("eval_mode", "batch_tokens", "seq_len", "hidden_dim", "latent_dim", "rank", "kernel_size", "mean_to_std_ratio")}
            eg_rep = discover_egraph_rewrites(preset, dev, dtype=dtype, verify_numeric=verify_numeric, **eg_kw)
        discovery = eg_rep
        baseline_wall_us = float(eg_rep["baseline"]["wall_us"])
        model_floor_us = float(eg_rep["discovered"]["wall_us"])
        candidates_raw.append(
            {
                "candidate_id": "egraph_baseline",
                "strategy": "baseline_expression",
                "backend": "pytorch_eager",
                "launch_mode": "eager_triton_python",
                "predicted_wall_us": round(baseline_wall_us, 4),
                "smem_kb": 0.0,
                "regs_per_thread": 32,
                "stability": check_algebraic_stability("direct", stab_dtype),
                "ast_valid": True,
                "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                "config": {"strategy": "baseline_expression", "launch_mode": "eager_triton_python"},
                "code": None,
            }
        )
        candidates_raw.append(
            {
                "candidate_id": "egraph_discovered_optimal",
                "strategy": "egraph_algebraic_optimal",
                "backend": "triton",
                "launch_mode": "cuda_graph_capture",
                "predicted_wall_us": round(model_floor_us, 4),
                "smem_kb": 32.0,
                "regs_per_thread": 64,
                "stability": eg_rep["discovered"]["stability"],
                "ast_valid": True,
                "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                "config": {"strategy": "egraph_algebraic_optimal", "expression": eg_rep["discovered"]["expression"], "launch_mode": "cuda_graph_capture", "fp32_accum": True},
                "code": None,
            }
        )
        # Also include rejected unstable candidates in raw list so the 4-gate pruner visibly logs them!
        for idx_r, rc in enumerate(eg_rep.get("rejected_candidates", [])[:3]):
            candidates_raw.append(
                {
                    "candidate_id": f"egraph_alt_{idx_r}_{rc['op']}",
                    "strategy": str(rc["algorithm"]),
                    "backend": "triton",
                    "launch_mode": "cuda_graph_capture",
                    "predicted_wall_us": float(rc["wall_us_if_used"]),
                    "smem_kb": 32.0,
                    "regs_per_thread": 64,
                    "stability": rc["stability"],
                    "ast_valid": True,
                    "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                    "config": {"strategy": str(rc["algorithm"]), "launch_mode": "cuda_graph_capture"},
                    "code": None,
                }
            )

    else:  # semiring
        s_kind = str(spec_clean.get("kind", "mamba2"))
        s_kw = {k: v for k, v in spec_clean.items() if k in ("batch", "seq_len", "hidden_dim", "state_dim", "op_kind")}
        sem_rep = analyze_semiring_and_recurrence(s_kind, dev, dtype=dtype, emit_scaffold=True, **s_kw)
        discovery = sem_rep
        if sem_rep["kind"] == "semiring_online_monoid":
            baseline_wall_us = float(sem_rep["naive_wall_us"])
            model_floor_us = float(sem_rep["online_wall_us"])
            candidates_raw.append(
                {
                    "candidate_id": f"monoid_{sem_rep['op_kind']}_naive",
                    "strategy": "multi_pass_naive",
                    "backend": "pytorch_eager",
                    "launch_mode": "eager_triton_python",
                    "predicted_wall_us": round(baseline_wall_us, 4),
                    "smem_kb": 0.0,
                    "regs_per_thread": 32,
                    "stability": check_algebraic_stability("direct", stab_dtype),
                    "ast_valid": True,
                    "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                    "config": {"strategy": "multi_pass_naive", "launch_mode": "eager_triton_python"},
                    "code": None,
                }
            )
            candidates_raw.append(
                {
                    "candidate_id": f"monoid_{sem_rep['op_kind']}_online_single_pass",
                    "strategy": "online_associative_monoid",
                    "backend": "triton",
                    "launch_mode": "cuda_graph_capture",
                    "predicted_wall_us": round(model_floor_us, 4),
                    "smem_kb": 16.0,
                    "regs_per_thread": 48,
                    "stability": sem_rep["stability"],
                    "ast_valid": True,
                    "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                    "config": {"strategy": "online_associative_monoid", "launch_mode": "cuda_graph_capture", "fp32_accum": True},
                    "code": None,
                }
            )
        elif not sem_rep["associative"]:
            lp_nl = sem_rep["launch_plan"]
            reg_nl = {r["regime"]: float(r["total_wall_us"]) for r in lp_nl["regimes"]}
            baseline_wall_us = reg_nl["eager_triton_python"]
            model_floor_us = float(lp_nl["recommended_wall_us"])
            sc_nl = synthesize_kernel_scaffold(
                "recurrent_megakernel",
                dev,
                dtype=dtype,
                recurrent_steps=min(256, max(2, int(spec_clean.get("seq_len", 8)))),
                hidden_dim=int(spec_clean.get("hidden_dim", 512)),
            )
            candidates_raw.append(
                {
                    "candidate_id": "nonlinear_seq_eager",
                    "strategy": "sequential_eager",
                    "backend": "pytorch_eager",
                    "launch_mode": "eager_triton_python",
                    "predicted_wall_us": round(baseline_wall_us, 4),
                    "smem_kb": 0.0,
                    "regs_per_thread": 32,
                    "stability": check_algebraic_stability("direct", stab_dtype),
                    "ast_valid": True,
                    "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                    "config": {"strategy": "sequential_eager", "launch_mode": "eager_triton_python"},
                    "code": None,
                }
            )
            candidates_raw.append(
                {
                    "candidate_id": "nonlinear_persistent_megakernel",
                    "strategy": "persistent_megakernel",
                    "backend": "triton",
                    "launch_mode": str(lp_nl["recommended_regime"]),
                    "predicted_wall_us": round(model_floor_us, 4),
                    "smem_kb": 32.0,
                    "regs_per_thread": 64,
                    "stability": check_algebraic_stability("direct", stab_dtype),
                    "ast_valid": bool(sc_nl["static_audit"]["ast_syntax_valid"]),
                    "static_audit": sc_nl["static_audit"],
                    "config": {"strategy": "persistent_megakernel", "launch_mode": str(lp_nl["recommended_regime"]), "fp32_accum": True},
                    "code": sc_nl["code"],
                }
            )
        else:
            alg_map = {a["algorithm"]: a for a in sem_rep["algorithms"]}
            baseline_wall_us = float(alg_map["sequential_eager"]["wall_us"])
            rec_alg = str(sem_rep["recommended_algorithm"])
            model_floor_us = float(alg_map[rec_alg]["wall_us"])
            for alg_info in sem_rep["algorithms"]:
                aid = str(alg_info["algorithm"])
                is_ssd = aid.startswith("chunkwise_ssd")
                is_bl = aid.startswith("blelloch")
                sem_backend = "triton" if (is_ssd or is_bl) else "pytorch_eager"
                sem_launch = "cuda_graph_capture" if is_ssd else ("persistent_megakernel" if "megakernel" in aid else "eager_triton_python")
                candidates_raw.append(
                    {
                        "candidate_id": f"semiring_{aid}",
                        "strategy": aid,
                        "backend": sem_backend,
                        "launch_mode": sem_launch,
                        "predicted_wall_us": float(alg_info["wall_us"]),
                        "smem_kb": 48.0 if is_ssd else 16.0,
                        "regs_per_thread": 64 if is_ssd else 48,
                        "stability": sem_rep["stability"],
                        "ast_valid": True,
                        "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                        "config": {"strategy": aid, "backend": sem_backend, "launch_mode": sem_launch, "optimal_chunk_size": sem_rep["optimal_chunk_size"] if is_ssd else None, "fp32_accum": True},
                        "code": sem_rep["code"] if (is_ssd or is_bl) else None,
                    }
                )

    # 4-Gate Zero-GPU Feasibility & Pareto Pruner
    surviving: list[dict[str, Any]] = []
    pruned: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()

    for c in candidates_raw:
        # Ensure every candidate carries decomposed physical features (t_compute_us, t_memory_us, t_l2_us, t_launch_us)
        if _extract_physical_features(c) is None:
            _attach_physical_features(
                c,
                *_decompose_generic_features(
                    float(c["predicted_wall_us"]),
                    dev,
                    str(c.get("launch_mode", "cuda_graph_capture")),
                ),
            )
        reasons: list[str] = []
        if not bool(c.get("ast_valid", True)):
            reasons.append("AST_SYNTAX_INVALID")
        smem_c = float(c.get("smem_kb", 0.0))
        if smem_c > float(cap.max_smem_per_cta_kb):
            reasons.append(f"SMEM_OVERFLOW({smem_c:.1f}KB>{cap.max_smem_per_cta_kb:.1f}KB)")
        regs_c = int(c.get("regs_per_thread", 32))
        if regs_c > int(cap.max_regs_per_thread_hw):
            reasons.append(f"REG_CAP_EXCEEDED({regs_c}>{cap.max_regs_per_thread_hw})")
        stab = c.get("stability") or {}
        if stab.get("stable") is False:
            reasons.append(f"NUMERICAL_UNSTABLE({stab.get('mechanism', 'stability')})")

        # Occupancy diagnostic (non-fatal unless 0 resident CTAs)
        occ_pct: float | None = None
        if cap.occupancy_model_supported and c.get("backend") in ("triton", "cuda"):
            nw = max(1, int((c.get("config") or {}).get("num_warps", 4)))
            threads_cta = min(int(cap.max_threads_per_cta), nw * int(cap.warp_size))
            occ = compute_sm_occupancy(max(1, regs_c), threads_cta, max(0.0, smem_c) * 1024.0, dev)
            raw_occ = occ.get("occupancy_pct")
            occ_pct = round(float(raw_occ), 2) if raw_occ is not None else None
            res_ctas = occ.get("resident_ctas_per_sm")
            if res_ctas is not None and int(res_ctas) < 1:
                reasons.append("ZERO_RESIDENT_CTAS")
        c["predicted_occupancy_pct"] = occ_pct
        c["config_signature"] = _config_signature(c.get("config") or {})

        if reasons:
            pruned.append({**c, "prune_reasons": reasons})
        elif c["config_signature"] in seen_sigs:
            pruned.append({**c, "prune_reasons": ["DUPLICATE_CONFIG"]})
        else:
            seen_sigs.add(c["config_signature"])
            surviving.append(c)

    # Sort surviving by predicted wall time (fastest first), keep top `max_candidates`
    # Protect error-feasible Pareto-injected candidates from eviction when max_candidates is tight.
    surviving.sort(key=lambda x: (float(x["predicted_wall_us"]), float(x.get("smem_kb", 0.0))))
    if len(surviving) > max_cands:
        pareto_keep = [c for c in surviving if c.get("pareto_recipe_id") is not None][:max_cands]
        pareto_ids_set = {c["candidate_id"] for c in pareto_keep}
        other_slots = max(0, max_cands - len(pareto_keep))
        others = [c for c in surviving if c["candidate_id"] not in pareto_ids_set]
        kept = pareto_keep + others[:other_slots]
        kept_ids = {c["candidate_id"] for c in kept}
        for extra in surviving:
            if extra["candidate_id"] not in kept_ids:
                pruned.append({**extra, "prune_reasons": ["DOMINATED_OUTSIDE_TOP_K"]})
        kept.sort(key=lambda x: (float(x["predicted_wall_us"]), float(x.get("smem_kb", 0.0))))
        surviving = kept

    harness = emit_operator_bench_harness(
        spec_clean,
        surviving,
        dtype=dtype,
        rtol=harness_rtol,
        atol=harness_atol,
    )
    best_pred_us = float(surviving[0]["predicted_wall_us"]) if surviving else model_floor_us

    return {
        "kind": "operator_autoopt_plan",
        "mode": mode,
        "device": dev.name,
        "arch": cap.arch,
        "dtype": dtype,
        "target_efficiency": tgt_eff,
        "spec": spec_clean,
        "model_floor_us": round(model_floor_us, 4),
        "baseline_wall_us": round(baseline_wall_us, 4),
        "predicted_best_wall_us": round(best_pred_us, 4),
        "predicted_max_speedup_x": round(baseline_wall_us / max(best_pred_us, 1e-9), 4),
        "hbl_tile_hint": hbl_hint,
        "accuracy_pareto_summary": accuracy_pareto_summary,
        "discovery_summary": {
            "kind": discovery.get("kind", mode),
            "speedup_x": discovery.get("speedup_x", discovery.get("speedup_vs_lr_x", discovery.get("speedup_vs_sequential_eager_x"))),
            "flop_reduction_x": discovery.get("flop_reduction_x", discovery.get("flop_reduction_vs_lr_x")),
        },
        "surviving_candidates": surviving,
        "pruned_candidates": pruned,
        "n_surviving": len(surviving),
        "n_pruned": len(pruned),
        "bench_harness_code": harness,
    }


# ---------------------------------------------------------------------------
# 3. Evidence-Driven Concrete Kernel Config & Code Mutator
# ---------------------------------------------------------------------------

def mutate_kernel_from_evidence(
    spec: Mapping[str, Any],
    current_config: Mapping[str, Any],
    gpu: str | GPU = "h100",
    *,
    dtype: str = "bf16",
    floor_us: float = 5.0,
    measured_us: float | None = None,
    ptx_source: str | None = None,
    ptxas_log: str | None = None,
    sass_dump: str | None = None,
    ncu_csv: str | None = None,
    error_report: Mapping[str, Any] | None = None,
    bench_report: Mapping[str, Any] | None = None,
    schedule_hint: Mapping[str, Any] | None = None,
    target_efficiency: float = 0.85,
) -> dict[str, Any]:
    """Map hardware/correctness evidence via `forge_iterate` into concrete mutated configs & runnable code."""
    dev = _resolve_gpu(gpu)
    cap = get_arch_capability(dev)
    cur_cfg = dict(current_config)
    cur_launch = str(cur_cfg.get("launch_mode", "eager_triton_python"))
    mode = str(spec.get("mode", "family")).strip().lower()
    fam = str(spec.get("family", "gemm")).strip().lower()

    it = forge_iterate(
        max(float(floor_us), 1e-4),
        dev,
        measured_us=measured_us,
        current_launch_mode=cur_launch,
        num_kernels_in_chain=int(spec.get("recurrent_steps", spec.get("num_kernels_in_chain", 1))),
        static_shapes=bool(spec.get("static_shapes", True)),
        homogeneous_batch_launches=(fam == "moe"),
        can_fuse_megakernel=(fam in ("reduction", "recurrent_megakernel")),
        target_efficiency=target_efficiency,
        ptx_source=ptx_source,
        ptxas_log=ptxas_log,
        ncu_csv=ncu_csv,
        sass_dump=sass_dump,
        error_report=error_report,
        bench_report=bench_report,
        schedule_hint=schedule_hint,
    )

    mutated_cfg = copy.deepcopy(cur_cfg)
    applied_changes: list[str] = []

    for m in it["mutations"]:
        mid = str(m["mutation_id"])
        if mid.startswith("FIX_NUMERICS_") or mid == "RUN_LOCATE_ERROR":
            mutated_cfg["fp32_accum"] = True
            mutated_cfg["allow_tf32"] = False
            if "RACE" in mid or "NONDETERMINISM" in mid:
                mutated_cfg["split_k"] = 1
                applied_changes.append("disabled split_k atomics for determinism + enforced FP32 accum")
            else:
                applied_changes.append("enforced fp32_accum=True & allow_tf32=False (IEEE dot)")
        elif mid.startswith("UPGRADE_LAUNCH_"):
            rec_mode = str(it["launch_plan"]["recommended_regime"])
            mutated_cfg["launch_mode"] = rec_mode
            if rec_mode in ("persistent_megakernel", "grouped_single_launch"):
                mutated_cfg["persistent"] = True
            applied_changes.append(f"upgraded launch_mode {cur_launch} -> {rec_mode}")
        elif mid in ("ELIMINATE_PTXAS_REG_SPILL", "ELIMINATE_SASS_LDL_STL"):
            old_r = int(mutated_cfg.get("max_regs_per_thread", 128))
            new_r = _step_down_reg_cliff(old_r)
            mutated_cfg["max_regs_per_thread"] = new_r
            old_st = int(mutated_cfg.get("num_stages", 3))
            mutated_cfg["num_stages"] = max(1, old_st - 1)
            if isinstance(mutated_cfg.get("BLOCK_M"), int) and mutated_cfg["BLOCK_M"] > 32:
                mutated_cfg["BLOCK_M"] = max(32, mutated_cfg["BLOCK_M"] // 2)
            applied_changes.append(f"capped max_regs {old_r}->{new_r} and num_stages {old_st}->{mutated_cfg['num_stages']} to eliminate register spill")
        elif mid == "APPLY_SMEM_XOR_SWIZZLE":
            mutated_cfg["swizzle_xor"] = True
            applied_changes.append("enabled CuTe XOR SMEM swizzle / +8 bank padding")
        elif mid == "HIDE_HBM_LATENCY_PIPELINE":
            old_st = int(mutated_cfg.get("num_stages", 2))
            mutated_cfg["num_stages"] = min(5, old_st + 1)
            applied_changes.append(f"increased async pipeline depth num_stages {old_st}->{mutated_cfg['num_stages']}")
        elif mid == "FIX_SM_WAVE_TAIL":
            old_sk = int(mutated_cfg.get("split_k", 1))
            mutated_cfg["split_k"] = min(8, max(2, old_sk * 2))
            applied_changes.append(f"increased split_k {old_sk}->{mutated_cfg['split_k']} to fill SM waves")
        elif mid == "VECTORIZE_128B_LOADS":
            mutated_cfg["vectorize_128b"] = True
            applied_changes.append("enforced 16B-aligned contiguous inner-dim loads (LDG.E.128)")
        elif mid == "CROSS_REG_OCCUPANCY_CLIFF":
            old_r = int(mutated_cfg.get("max_regs_per_thread", 128))
            new_r = _step_down_reg_cliff(old_r)
            mutated_cfg["max_regs_per_thread"] = new_r
            applied_changes.append(f"crossed register occupancy cliff max_regs {old_r}->{new_r}")
        elif mid == "FIX_WARP_COALESCING":
            mutated_cfg["coalesced_transpose"] = True
            applied_changes.append("enabled 32B warp-coalesced inner-dim access / transposed staging")
        elif mid == "REDUCE_MIO_SFU_PRESSURE":
            mutated_cfg["fast_math_sfu"] = True
            applied_changes.append("replaced slow libm exp/rsqrt with fast-math SFU / exp2 approximations")

    # Re-synthesize executable scaffold when mode=='family' and changes were made
    mutated_code: str | None = None
    mutated_pred_us = float(it["launch_plan"]["recommended_wall_us"])
    mutated_smem_kb: float | None = None
    mutated_regs: int | None = None
    mutated_feats: tuple[float, float, float, float] | None = None
    if mode == "family" and applied_changes:
        shape_kw = {k: v for k, v in spec.items() if k in _SCAFFOLD_KWARGS}
        max_r = min(cap.max_regs_per_thread_hw, max(16, int(mutated_cfg.get("max_regs_per_thread", 128))))
        eff_dt = str(mutated_cfg.get("dtype") or dtype)
        eff_backend = str(mutated_cfg.get("backend", "triton")) if mutated_cfg.get("backend") in ("triton", "cuda") else "triton"
        sc_m = _synthesize_scaffold_with_overrides(
            fam,
            dev,
            dtype=eff_dt,
            backend=eff_backend,
            include_launch_wrapper=True,
            max_regs_per_thread=max_r,
            config_overrides=mutated_cfg,
            fallback_dtype=dtype,
            **shape_kw,
        )
        mutated_code = sc_m["code"]
        bs_m = sc_m["schedule_summary"]
        lp_m = sc_m["launch_plan"]
        mutated_pred_us = float(lp_m["recommended_wall_us"])
        mutated_smem_kb = round(float(bs_m.get("staged_smem_kb", bs_m.get("smem_kb", 16.0))), 2)
        mutated_regs = min(max_r, int(bs_m.get("est_regs_per_thread", max_r)))
        m_launch = str(mutated_cfg.get("launch_mode") or lp_m["recommended_regime"])
        mutated_feats = _decompose_family_features(fam, spec, dev, eff_dt, bs_m, lp_m, m_launch, mutated_pred_us, mutated_cfg)

    res: dict[str, Any] = {
        "kind": "operator_evidence_mutation",
        "verdict": it["verdict"],
        "should_stop": bool(it["should_stop"]),
        "forge_iteration": it,
        "previous_config": cur_cfg,
        "mutated_config": mutated_cfg,
        "config_signature": _config_signature(mutated_cfg),
        "applied_changes": applied_changes,
        "predicted_wall_us": round(mutated_pred_us, 4),
        "code": mutated_code,
    }
    if mutated_smem_kb is not None:
        res["smem_kb"] = mutated_smem_kb
    if mutated_regs is not None:
        res["regs_per_thread"] = mutated_regs
    if mutated_feats is not None:
        _attach_physical_features(res, *mutated_feats)
    else:
        _attach_physical_features(
            res,
            *_decompose_generic_features(
                mutated_pred_us,
                dev,
                str(mutated_cfg.get("launch_mode", cur_launch)),
            ),
        )
    return res


# ---------------------------------------------------------------------------
# 4. Stateful Multi-Round Operator Optimization Session (Agent / CLI Persisted)
# ---------------------------------------------------------------------------

class OperatorOptSession:
    """JSON-persisted autonomous operator optimization session with online residual calibration & stopping oracle."""

    def __init__(self, state_path: str | Path, state: dict[str, Any]) -> None:
        self.state_path = Path(state_path)
        self.state = state

    @classmethod
    def create(
        cls,
        state_path: str | Path,
        spec: Mapping[str, Any],
        gpu: str | GPU = "h100",
        *,
        dtype: str = "bf16",
        target_efficiency: float = 0.85,
        max_rounds: int = 8,
        patience: int = 3,
        max_rel_error: float | None = None,
        min_sqnr_db: float | None = None,
        input_bound: float = 6.0,
        outlier_ratio: float = 3.5,
    ) -> "OperatorOptSession":
        plan = auto_optimize_operator(
            spec,
            gpu,
            dtype=dtype,
            target_efficiency=target_efficiency,
            max_rel_error=max_rel_error,
            min_sqnr_db=min_sqnr_db,
            input_bound=input_bound,
            outlier_ratio=outlier_ratio,
        )
        dev = _resolve_gpu(gpu)
        state = {
            "version": "2.2.0",
            "gpu": dev.name,
            "gpu_spec": str(gpu) if isinstance(gpu, str) else dev.name,
            "gpu_dict": dataclasses.asdict(dev),
            "dtype": dtype,
            "spec": plan["spec"],
            "model_floor_us": plan["model_floor_us"],
            "baseline_wall_us": plan["baseline_wall_us"],
            "target_efficiency": float(target_efficiency),
            "max_rounds": _strict_int(max_rounds, "max_rounds", min_val=1, max_val=200),
            "patience": _strict_int(patience, "patience", min_val=1, max_val=50),
            "round": 0,
            "rounds_without_improvement": 0,
            "calibration": {
                "model_type": "uncalibrated",
                "ratios": [],
                "scale_factor": 1.0,
                "factors": {"a_compute": 1.0, "a_memory": 1.0, "a_l2": 1.0, "a_launch": 1.0},
                "loo_mape_pct": None,
                "loo_mape_4factor_pct": None,
                "loo_mape_scalar_pct": None,
            },
            "accuracy_pareto_summary": plan["accuracy_pareto_summary"],
            "candidates": {c["candidate_id"]: {**c, "status": "pending"} for c in plan["surviving_candidates"]},
            "seen_signatures": [c["config_signature"] for c in plan["surviving_candidates"]],
            "pruned_initial": plan["pruned_candidates"],
            "trials": [],
            "best_candidate_id": None,
            "best_measured_us": None,
            "best_efficiency": 0.0,
            "stop_status": "CONTINUE",
            "bench_harness_code": plan["bench_harness_code"],
        }
        sess = cls(state_path, state)
        sess.save()
        return sess

    @classmethod
    def load(cls, state_path: str | Path) -> "OperatorOptSession":
        p = Path(state_path)
        if not p.is_file():
            raise ValueError(f"AutoOpt session file not found: {str(p)!r}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("candidates"), dict)
            or not isinstance(data.get("spec"), dict)
            or not isinstance(data.get("trials"), list)
        ):
            raise ValueError(f"Invalid AutoOpt session JSON: {str(p)!r}")
        return cls(p, data)

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _recompute_calibration(self) -> None:
        valid_trials = [
            t for t in self.state["trials"]
            if t.get("parity_passed") and float(t.get("predicted_wall_us", 0.0)) > 0.0
        ]
        if not valid_trials:
            self.state["calibration"] = {
                "model_type": "uncalibrated",
                "ratios": [],
                "scale_factor": 1.0,
                "factors": {"a_compute": 1.0, "a_memory": 1.0, "a_l2": 1.0, "a_launch": 1.0},
                "loo_mape_pct": None,
                "loo_mape_4factor_pct": None,
                "loo_mape_scalar_pct": None,
            }
            return

        ratios = [
            float(t["measured_us"]) / max(float(t["predicted_wall_us"]), 1e-6)
            for t in valid_trials
        ]
        scale = float(statistics.median(ratios))
        scalar_loo_errs: list[float] = []
        if len(ratios) >= 2:
            for i in range(len(ratios)):
                others = [ratios[j] for j in range(len(ratios)) if j != i]
                pred_r = float(statistics.median(others))
                scalar_loo_errs.append(abs(pred_r - ratios[i]) / max(ratios[i], 1e-9) * 100.0)
        loo_scalar: float | None = round(float(statistics.mean(scalar_loo_errs)), 2) if scalar_loo_errs else None

        # Collect 4-factor physical calibration samples from trials (falling back to candidate record if needed)
        mf_samples: list[tuple[tuple[float, float, float, float], float]] = []
        cands_map = self.state.get("candidates") or {}
        for t in valid_trials:
            feats = _extract_physical_features(t)
            if feats is None:
                cid = t.get("candidate_id")
                if cid in cands_map:
                    feats = _extract_physical_features(cands_map[cid])
            if feats is not None:
                mf_samples.append((feats, float(t["measured_us"])))

        cal_4f = MultiFactorCalibrator()
        loo_4f: float | None = None
        if len(mf_samples) == len(valid_trials) and mf_samples:
            cal_4f.fit(mf_samples)
            if len(mf_samples) >= 2:
                loo_4f = cal_4f.loo_mape(mf_samples)

        if loo_4f is not None and (loo_scalar is None or loo_4f < loo_scalar):
            model_type = "multi_factor_4"
            chosen_loo = loo_4f
        else:
            model_type = "scalar_median"
            chosen_loo = loo_scalar

        self.state["calibration"] = {
            "model_type": model_type,
            "ratios": [round(r, 4) for r in ratios],
            "scale_factor": round(scale, 4),
            "factors": cal_4f.factors,
            "loo_mape_pct": chosen_loo,
            "loo_mape_4factor_pct": loo_4f,
            "loo_mape_scalar_pct": loo_scalar,
        }

    def _predict_calibrated_us(self, cand: Mapping[str, Any]) -> float:
        cal = self.state.get("calibration") or {}
        if cal.get("model_type") == "multi_factor_4" and isinstance(cal.get("factors"), Mapping):
            feats = _extract_physical_features(cand)
            if feats is not None:
                pred = MultiFactorCalibrator(factors=cal["factors"]).predict(feats)
                if math.isfinite(pred) and pred > 0.0:
                    return round(pred, 4)
        scale = float(cal.get("scale_factor", 1.0))
        return round(float(cand["predicted_wall_us"]) * scale, 4)

    def _generate_surrogate_neighbors(self, max_to_add: int) -> list[dict[str, Any]]:
        """Generate valid novel discrete neighbor configs around the current winner, synthesize AST-valid code, and score."""
        if max_to_add <= 0:
            return []
        spec = self.state.get("spec") or {}
        if str(spec.get("mode", "")).strip().lower() != "family":
            return []
        best_id = self.state.get("best_candidate_id")
        cands = self.state.get("candidates") or {}
        if not best_id or best_id not in cands:
            return []

        dev = _resolve_gpu_from_state(self.state)
        cap = get_arch_capability(dev)
        fam = str(spec.get("family", "gemm")).strip().lower()
        dtype = str(self.state.get("dtype", "bf16"))
        shape_kw = {k: v for k, v in spec.items() if k in _SCAFFOLD_KWARGS}

        winner = cands[best_id]
        win_cfg = dict(winner.get("config") or {})
        seed_cfg = dict(win_cfg)
        # If winner is pytorch_eager, seed hardware knobs from best Triton candidate if available
        if str(seed_cfg.get("backend", "")) not in ("triton", "cuda"):
            triton_cands = [c for c in cands.values() if c.get("backend") == "triton"]
            if triton_cands:
                triton_cands.sort(key=lambda c: float(c.get("measured_us") or c.get("predicted_wall_us") or 1e18))
                seed_cfg = dict(triton_cands[0].get("config") or {})
            else:
                seed_cfg = {
                    "strategy": "solver_optimal_triton",
                    "backend": "triton",
                    "launch_mode": "cuda_graph_capture",
                    "max_regs_per_thread": 128,
                    "BLOCK_M": 128,
                    "BLOCK_N": 128,
                    "BLOCK_K": 64,
                    "num_warps": 4,
                    "num_stages": 3,
                    "split_k": 1,
                    "swizzle_xor": True,
                    "fp32_accum": True,
                }

        eff_backend = str(seed_cfg.get("backend", "triton")) if seed_cfg.get("backend") in ("triton", "cuda") else "triton"
        seed_cfg["backend"] = eff_backend
        eff_dt = str(seed_cfg.get("dtype") or dtype)

        raw_proposals: list[tuple[str, dict[str, Any]]] = []

        def _add_prop(tag: str, mut: Mapping[str, Any]) -> None:
            cfg_n = copy.deepcopy(seed_cfg)
            cfg_n.update(mut)
            raw_proposals.append((tag, cfg_n))

        if fam in ("gemm", "fused_mlp", "moe"):
            cur_bm = int(seed_cfg.get("BLOCK_M") or 128)
            cur_bn = int(seed_cfg.get("BLOCK_N") or 128)
            cur_st = int(seed_cfg.get("num_stages") or 2)
            cur_sk = int(seed_cfg.get("split_k") or 1)
            cur_rg = int(seed_cfg.get("max_regs_per_thread") or winner.get("regs_per_thread") or 128)
            # BLOCK_M step
            bm_idx = min(range(len(_TILE_LADDER)), key=lambda i: abs(_TILE_LADDER[i] - cur_bm))
            if bm_idx > 0:
                _add_prop(f"bm{_TILE_LADDER[bm_idx - 1]}", {"BLOCK_M": _TILE_LADDER[bm_idx - 1]})
            if bm_idx + 1 < len(_TILE_LADDER):
                _add_prop(f"bm{_TILE_LADDER[bm_idx + 1]}", {"BLOCK_M": _TILE_LADDER[bm_idx + 1]})
            # BLOCK_N step
            bn_idx = min(range(len(_TILE_LADDER)), key=lambda i: abs(_TILE_LADDER[i] - cur_bn))
            if bn_idx > 0:
                _add_prop(f"bn{_TILE_LADDER[bn_idx - 1]}", {"BLOCK_N": _TILE_LADDER[bn_idx - 1]})
            if bn_idx + 1 < len(_TILE_LADDER):
                _add_prop(f"bn{_TILE_LADDER[bn_idx + 1]}", {"BLOCK_N": _TILE_LADDER[bn_idx + 1]})
            # num_stages +/- 1
            if cur_st < 5:
                _add_prop(f"st{cur_st + 1}", {"num_stages": cur_st + 1})
            if cur_st > 1:
                _add_prop(f"st{cur_st - 1}", {"num_stages": cur_st - 1})
            # persistent=True
            if not bool(seed_cfg.get("persistent", False)):
                _add_prop("persistent", {"persistent": True, "split_k": 1})
            # split_k step
            sk_idx = min(range(len(_SPLIT_K_LADDER)), key=lambda i: abs(_SPLIT_K_LADDER[i] - cur_sk))
            if sk_idx + 1 < len(_SPLIT_K_LADDER):
                _add_prop(f"sk{_SPLIT_K_LADDER[sk_idx + 1]}", {"split_k": _SPLIT_K_LADDER[sk_idx + 1], "persistent": False})
            if sk_idx > 0:
                _add_prop(f"sk{_SPLIT_K_LADDER[sk_idx - 1]}", {"split_k": _SPLIT_K_LADDER[sk_idx - 1]})
            # reg cliff step
            next_r_down = _step_down_reg_cliff(cur_rg)
            if next_r_down != cur_rg:
                _add_prop(f"reg{next_r_down}", {"max_regs_per_thread": next_r_down})
            elif cur_rg <= 48:
                next_r_up = _step_up_reg_cliff(cur_rg)
                if next_r_up != cur_rg:
                    _add_prop(f"reg{next_r_up}", {"max_regs_per_thread": next_r_up})
        elif fam == "attention":
            cur_br = int(seed_cfg.get("Br") or 64)
            cur_bc = int(seed_cfg.get("Bc") or 64)
            cur_st = int(seed_cfg.get("num_stages") or 2)
            cur_skv = int(seed_cfg.get("split_kv") or 1)
            cur_rg = int(seed_cfg.get("max_regs_per_thread") or winner.get("regs_per_thread") or 64)
            attn_tiles = (32, 64, 128)
            br_idx = min(range(len(attn_tiles)), key=lambda i: abs(attn_tiles[i] - cur_br))
            if br_idx > 0:
                _add_prop(f"br{attn_tiles[br_idx - 1]}", {"Br": attn_tiles[br_idx - 1]})
            if br_idx + 1 < len(attn_tiles):
                _add_prop(f"br{attn_tiles[br_idx + 1]}", {"Br": attn_tiles[br_idx + 1]})
            bc_idx = min(range(len(attn_tiles)), key=lambda i: abs(attn_tiles[i] - cur_bc))
            if bc_idx > 0:
                _add_prop(f"bc{attn_tiles[bc_idx - 1]}", {"Bc": attn_tiles[bc_idx - 1]})
            if bc_idx + 1 < len(attn_tiles):
                _add_prop(f"bc{attn_tiles[bc_idx + 1]}", {"Bc": attn_tiles[bc_idx + 1]})
            if cur_st < 5:
                _add_prop(f"st{cur_st + 1}", {"num_stages": cur_st + 1})
            if cur_st > 1:
                _add_prop(f"st{cur_st - 1}", {"num_stages": cur_st - 1})
            if not bool(seed_cfg.get("persistent", False)):
                _add_prop("persistent", {"persistent": True})
            sk_idx = min(range(len(_SPLIT_K_LADDER)), key=lambda i: abs(_SPLIT_K_LADDER[i] - cur_skv))
            if sk_idx + 1 < len(_SPLIT_K_LADDER):
                _add_prop(f"skv{_SPLIT_K_LADDER[sk_idx + 1]}", {"split_kv": _SPLIT_K_LADDER[sk_idx + 1]})
            next_r = _step_down_reg_cliff(cur_rg)
            if next_r != cur_rg:
                _add_prop(f"reg{next_r}", {"max_regs_per_thread": next_r})
        else:
            cur_nw = int(seed_cfg.get("num_warps") or 4)
            cur_rg = int(seed_cfg.get("max_regs_per_thread") or winner.get("regs_per_thread") or 64)
            nw_idx = min(range(len(_WARP_LADDER)), key=lambda i: abs(_WARP_LADDER[i] - cur_nw))
            if nw_idx > 0:
                _add_prop(f"nw{_WARP_LADDER[nw_idx - 1]}", {"num_warps": _WARP_LADDER[nw_idx - 1]})
            if nw_idx + 1 < len(_WARP_LADDER):
                _add_prop(f"nw{_WARP_LADDER[nw_idx + 1]}", {"num_warps": _WARP_LADDER[nw_idx + 1]})
            if not bool(seed_cfg.get("persistent", False)):
                _add_prop("persistent", {"persistent": True})
            if not bool(seed_cfg.get("fast_math_sfu", False)):
                _add_prop("fast_sfu", {"fast_math_sfu": True})
            next_r = _step_down_reg_cliff(cur_rg)
            if next_r != cur_rg:
                _add_prop(f"reg{next_r}", {"max_regs_per_thread": next_r})

        seen_sigs = set(self.state.get("seen_signatures") or [])
        seen_phys = {_physical_config_signature(c.get("config") or {}) for c in cands.values()}
        valid_neighbors: list[dict[str, Any]] = []
        rnd = int(self.state.get("round", 0))

        for tag, nb_cfg in raw_proposals:
            sig = _config_signature(nb_cfg)
            psig = _physical_config_signature(nb_cfg)
            if sig in seen_sigs or psig in seen_phys:
                continue
            max_r = min(int(cap.max_regs_per_thread_hw), max(16, int(nb_cfg.get("max_regs_per_thread") or 128)))
            try:
                sc_nb = _synthesize_scaffold_with_overrides(
                    fam,
                    dev,
                    dtype=eff_dt,
                    backend=eff_backend,
                    include_launch_wrapper=True,
                    max_regs_per_thread=max_r,
                    config_overrides=nb_cfg,
                    fallback_dtype=dtype,
                    **shape_kw,
                )
            except ValueError:
                continue
            code_nb = sc_nb["code"]
            if eff_backend == "triton":
                try:
                    ast.parse(code_nb)
                except SyntaxError:
                    continue
            bs_nb = sc_nb["schedule_summary"]
            lp_nb = sc_nb["launch_plan"]
            pred_wall, smem_nb, regs_nb, feats_nb = _estimate_neighbor_metrics(
                fam, spec, dev, cap, eff_dt, bs_nb, lp_nb, nb_cfg, float(lp_nb["recommended_wall_us"])
            )
            if smem_nb > float(cap.max_smem_per_cta_kb) or regs_nb > int(cap.max_regs_per_thread_hw):
                continue
            occ_pct: float | None = None
            if cap.occupancy_model_supported:
                nw_nb = max(1, int(nb_cfg.get("num_warps") or 4))
                threads_cta = min(int(cap.max_threads_per_cta), nw_nb * int(cap.warp_size))
                occ = compute_sm_occupancy(max(1, regs_nb), threads_cta, max(0.0, smem_nb) * 1024.0, dev)
                res_ctas = occ.get("resident_ctas_per_sm")
                if res_ctas is not None and int(res_ctas) < 1:
                    continue
                raw_occ = occ.get("occupancy_pct")
                occ_pct = round(float(raw_occ), 2) if raw_occ is not None else None

            cid = f"nbr_r{rnd}_{tag}"
            suffix = 1
            while cid in cands or any(n["candidate_id"] == cid for n in valid_neighbors):
                suffix += 1
                cid = f"nbr_r{rnd}_{tag}_{suffix}"

            nb_entry: dict[str, Any] = {
                "candidate_id": cid,
                "parent_id": best_id,
                "strategy": f"surrogate_neighbor_{tag}",
                "backend": eff_backend,
                "launch_mode": str(nb_cfg.get("launch_mode") or lp_nb["recommended_regime"]),
                "predicted_wall_us": round(pred_wall, 4),
                "smem_kb": smem_nb,
                "regs_per_thread": regs_nb,
                "predicted_occupancy_pct": occ_pct,
                "stability": check_algebraic_stability("direct", _safe_stability_dtype(eff_dt)),
                "ast_valid": True,
                "static_audit": sc_nb["static_audit"],
                "config": nb_cfg,
                "config_signature": sig,
                "code": code_nb,
                "status": "pending",
                "explored_from": best_id,
                "neighbor_move": tag,
            }
            _attach_physical_features(nb_entry, *feats_nb)
            nb_entry["calibrated_pred_us"] = self._predict_calibrated_us(nb_entry)
            valid_neighbors.append(nb_entry)
            seen_sigs.add(sig)
            seen_phys.add(psig)

        valid_neighbors.sort(key=lambda c: (float(c["calibrated_pred_us"]), float(c.get("smem_kb", 0.0))))
        chosen = valid_neighbors[:max_to_add]
        for nb in chosen:
            self.state["candidates"][nb["candidate_id"]] = nb
            if nb["config_signature"] not in self.state["seen_signatures"]:
                self.state["seen_signatures"].append(nb["config_signature"])
        if chosen:
            self.save()
        return chosen

    def _update_stop_status(self) -> str:
        floor = float(self.state["model_floor_us"])
        best_us = self.state.get("best_measured_us")
        eff = (floor / float(best_us)) if (best_us is not None and float(best_us) > 0) else 0.0
        self.state["best_efficiency"] = round(min(1.0, eff), 4)
        if best_us is not None and eff >= float(self.state["target_efficiency"]):
            st = "STOP_NEAR_MODEL_FLOOR"
        elif int(self.state["round"]) >= int(self.state["max_rounds"]):
            st = "STOP_BUDGET_REACHED"
        elif int(self.state["rounds_without_improvement"]) >= int(self.state["patience"]):
            st = "STOP_DIMINISHING_RETURNS"
        else:
            st = "CONTINUE"
        self.state["stop_status"] = st
        return st

    def propose_next_batch(self, batch_size: int = 3, explore_neighbors: bool = True) -> dict[str, Any]:
        bsz = _strict_int(batch_size, "batch_size", min_val=1, max_val=16)
        _strict_bool(explore_neighbors, "explore_neighbors")
        pending = [c for c in self.state["candidates"].values() if c.get("status") == "pending"]
        explored_ids: list[str] = []
        if (
            explore_neighbors
            and str(self.state.get("stop_status")) == "CONTINUE"
            and self.state.get("best_candidate_id") is not None
            and len(pending) < bsz
        ):
            added = self._generate_surrogate_neighbors(bsz - len(pending))
            explored_ids = [c["candidate_id"] for c in added]
            pending = [c for c in self.state["candidates"].values() if c.get("status") == "pending"]

        for c in pending:
            c["calibrated_pred_us"] = self._predict_calibrated_us(c)
        pending.sort(key=lambda c: float(c["calibrated_pred_us"]))
        picked = pending[:bsz]
        return {
            "kind": "operator_autoopt_proposal",
            "round": int(self.state["round"]),
            "stop_status": str(self.state["stop_status"]),
            "calibration": self.state["calibration"],
            "proposed_candidates": picked,
            "explored_neighbor_ids": explored_ids,
            "n_pending_total": len(pending),
            "bench_harness_code": self.state["bench_harness_code"],
        }

    def record_trial(
        self,
        candidate_id: str,
        measured_us: float,
        *,
        parity_passed: bool = True,
        max_abs_diff: float | None = None,
        ptx_source: str | None = None,
        ptxas_log: str | None = None,
        sass_dump: str | None = None,
        ncu_csv: str | None = None,
        error_report: Mapping[str, Any] | None = None,
        bench_report: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        cid = str(candidate_id).strip()
        if cid not in self.state["candidates"]:
            raise ValueError(f"Unknown candidate_id {cid!r}; known: {sorted(self.state['candidates'])}")
        m_us = _strict_float(measured_us, "measured_us", min_val=0.0, exclusive_min=True)
        _strict_bool(parity_passed, "parity_passed")
        if max_abs_diff is not None:
            _strict_float(max_abs_diff, "max_abs_diff", min_val=0.0)

        cand = self.state["candidates"][cid]
        if cand.get("status") != "pending":
            raise ValueError(f"Candidate {cid!r} already recorded with status={cand.get('status')!r}; propose or mutate a new candidate")
        cand["status"] = "measured"
        cand["measured_us"] = m_us
        cand["parity_passed"] = parity_passed

        # Run evidence-driven mutation analysis
        mut = mutate_kernel_from_evidence(
            self.state["spec"],
            cand.get("config") or {},
            _resolve_gpu_from_state(self.state),
            dtype=str(self.state["dtype"]),
            floor_us=float(self.state["model_floor_us"]),
            measured_us=m_us,
            ptx_source=ptx_source,
            ptxas_log=ptxas_log,
            sass_dump=sass_dump,
            ncu_csv=ncu_csv,
            error_report=error_report,
            bench_report=bench_report if bench_report is not None else ({"verdict": "PARITY_FAILED"} if not parity_passed else None),
            target_efficiency=float(self.state["target_efficiency"]),
        )
        ptx_blocked = mut["verdict"] == "FIX_CORRECTNESS_FIRST" and any("PTX" in b for b in mut["forge_iteration"]["blockers"])

        self.state["round"] = int(self.state["round"]) + 1
        promoted = False
        prev_best = self.state.get("best_measured_us")
        if parity_passed and (not ptx_blocked) and (prev_best is None or m_us < float(prev_best) * 0.995):
            self.state["best_candidate_id"] = cid
            self.state["best_measured_us"] = m_us
            self.state["rounds_without_improvement"] = 0
            promoted = True
        else:
            self.state["rounds_without_improvement"] = int(self.state["rounds_without_improvement"]) + 1

        cand_feats = _extract_physical_features(cand)
        trial_entry: dict[str, Any] = {
            "round": int(self.state["round"]),
            "candidate_id": cid,
            "predicted_wall_us": float(cand["predicted_wall_us"]),
            "measured_us": m_us,
            "parity_passed": parity_passed,
            "ptx_blocked": ptx_blocked,
            "max_abs_diff": max_abs_diff,
            "promoted": promoted,
            "mutation_verdict": mut["verdict"],
            "applied_changes": mut["applied_changes"],
        }
        if cand_feats is not None:
            _attach_physical_features(trial_entry, *cand_feats)
        self.state["trials"].append(trial_entry)
        self._recompute_calibration()

        # Spawn concrete next-round mutated candidate if novel and not stopping
        spawned_id: str | None = None
        stop_st = self._update_stop_status()
        if stop_st == "CONTINUE" and mut["applied_changes"]:
            sig = str(mut["config_signature"])
            if sig not in self.state["seen_signatures"]:
                self.state["seen_signatures"].append(sig)
                spawned_id = f"mut_r{self.state['round']}_{cid}"
                spawned_cand: dict[str, Any] = {
                    "candidate_id": spawned_id,
                    "parent_id": cid,
                    "strategy": f"mutated_from_{cid}",
                    "backend": str(mut["mutated_config"].get("backend", cand.get("backend", "triton"))),
                    "launch_mode": str(mut["mutated_config"].get("launch_mode", cand.get("launch_mode", "cuda_graph_capture"))),
                    "predicted_wall_us": float(mut["predicted_wall_us"]),
                    "smem_kb": float(mut.get("smem_kb", cand.get("smem_kb", 16.0))),
                    "regs_per_thread": int(mut.get("regs_per_thread", mut["mutated_config"].get("max_regs_per_thread", cand.get("regs_per_thread", 64)))),
                    "stability": check_algebraic_stability("direct", _safe_stability_dtype(mut["mutated_config"].get("dtype") or self.state["dtype"])),
                    "ast_valid": True,
                    "config": mut["mutated_config"],
                    "config_signature": sig,
                    "mutation_rationale": mut["applied_changes"],
                    "code": mut["code"] if mut["code"] is not None else cand.get("code"),
                    "status": "pending",
                }
                m_feats = _extract_physical_features(mut)
                if m_feats is not None:
                    _attach_physical_features(spawned_cand, *m_feats)
                elif cand_feats is not None:
                    _attach_physical_features(spawned_cand, *cand_feats)
                self.state["candidates"][spawned_id] = spawned_cand

        self.save()
        return {
            "kind": "operator_autoopt_trial_result",
            "trial": trial_entry,
            "promoted": promoted,
            "best_candidate_id": self.state["best_candidate_id"],
            "best_measured_us": self.state["best_measured_us"],
            "best_efficiency": self.state["best_efficiency"],
            "calibration": self.state["calibration"],
            "spawned_candidate_id": spawned_id,
            "mutation_changes": mut["applied_changes"],
            "stop_status": stop_st,
        }

    def status(self) -> dict[str, Any]:
        best_id = self.state.get("best_candidate_id")
        best_cand = self.state["candidates"].get(best_id) if best_id else None
        base_us = float(self.state["baseline_wall_us"])
        best_us = self.state.get("best_measured_us")
        return {
            "kind": "operator_autoopt_status",
            "state_path": str(self.state_path),
            "gpu": self.state["gpu"],
            "dtype": self.state["dtype"],
            "round": int(self.state["round"]),
            "max_rounds": int(self.state["max_rounds"]),
            "stop_status": str(self.state["stop_status"]),
            "model_floor_us": float(self.state["model_floor_us"]),
            "baseline_wall_us": base_us,
            "best_candidate_id": best_id,
            "best_measured_us": best_us,
            "best_speedup_vs_baseline_x": round(base_us / float(best_us), 4) if (best_us and float(best_us) > 0) else None,
            "best_efficiency": float(self.state["best_efficiency"]),
            "calibration": self.state["calibration"],
            "n_candidates_total": len(self.state["candidates"]),
            "n_candidates_pending": sum(1 for c in self.state["candidates"].values() if c.get("status") == "pending"),
            "n_trials": len(self.state["trials"]),
            "accuracy_pareto_summary": self.state.get("accuracy_pareto_summary"),
            "winning_config": best_cand.get("config") if best_cand else None,
            "winning_code_available": bool(best_cand and best_cand.get("code")),
        }

    def export_winner(self, out_path: str | Path) -> dict[str, Any]:
        best_id = self.state.get("best_candidate_id")
        if not best_id:
            raise ValueError("No parity-verified winning candidate has been promoted yet")
        best_cand = self.state["candidates"][best_id]
        code = best_cand.get("code")
        if not code:
            raise ValueError(f"Winning candidate {best_id!r} has no generated kernel source code")
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(code), encoding="utf-8")
        return {"exported": True, "candidate_id": best_id, "path": str(p), "measured_us": best_cand.get("measured_us")}


def format_autoopt_report(report: Mapping[str, Any]) -> str:
    """Format any `op_autoopt` report (`plan`, `proposal`, `trial`, `status`, `mutation`) concisely."""
    kind = str(report.get("kind", "autoopt"))
    lines: list[str] = []
    if kind == "operator_autoopt_plan":
        lines.append(
            f"Proofline AutoOpt [Plan] | mode={report['mode']} | gpu={report['device']} ({report['arch']}) | dtype={report['dtype']}"
        )
        lines.append(
            f"  Floor / Base: model_floor={report['model_floor_us']:.3f} us | baseline={report['baseline_wall_us']:.3f} us | pred_best={report['predicted_best_wall_us']:.3f} us ({report['predicted_max_speedup_x']:.2f}x)"
        )
        ps = report.get("accuracy_pareto_summary")
        if isinstance(ps, Mapping):
            lines.append(
                f"  Pareto      : recipe={ps.get('recommended_recipe_id')} | eps={ps.get('effective_max_rel_error')} | rtol={ps.get('harness_rtol')} | atol={ps.get('harness_atol')}"
            )
        lines.append(f"  Candidates  : {report['n_surviving']} surviving, {report['n_pruned']} pruned on CPU")
        for c in report["surviving_candidates"]:
            lines.append(
                f"    + {c['candidate_id']:<34} wall={c['predicted_wall_us']:>8.3f} us | smem={c['smem_kb']:>5.1f} KB | regs={c['regs_per_thread']:<3} | launch={c['launch_mode']}"
            )
        for p in report["pruned_candidates"][:4]:
            lines.append(f"    - {p['candidate_id']:<34} PRUNED: {', '.join(p.get('prune_reasons', []))}")
        return "\n".join(lines)
    if kind == "operator_autoopt_status":
        lines.append(
            f"Proofline AutoOpt [Status] | gpu={report['gpu']} | round={report['round']}/{report['max_rounds']} | stop={report['stop_status']}"
        )
        lines.append(
            f"  Best        : id={report['best_candidate_id']} | measured={report['best_measured_us']} us | eff={report['best_efficiency']*100:.1f}% of floor ({report['model_floor_us']} us)"
        )
        cal = report.get("calibration") or {}
        lines.append(
            f"  Calibration : model={cal.get('model_type', 'scalar_median')} | scale={cal.get('scale_factor')}x | LOO_MAPE={cal.get('loo_mape_pct')}% | pending={report['n_candidates_pending']}"
        )
        return "\n".join(lines)
    if kind == "operator_autoopt_trial_result":
        t = report["trial"]
        lines.append(
            f"Proofline AutoOpt [Trial R{t['round']}] | id={t['candidate_id']} | measured={t['measured_us']} us | parity={t['parity_passed']} | promoted={report['promoted']}"
        )
        lines.append(
            f"  Next        : stop={report['stop_status']} | spawned={report['spawned_candidate_id']} | best={report['best_candidate_id']} ({report['best_measured_us']} us, eff={report['best_efficiency']*100:.1f}%)"
        )
        if report.get("mutation_changes"):
            lines.append("  Mutations   : " + "; ".join(report["mutation_changes"]))
        return "\n".join(lines)
    return json.dumps(report, indent=2, ensure_ascii=False)
