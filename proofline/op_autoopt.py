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
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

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

AUTOOPT_MODES: tuple[str, ...] = ("family", "einsum", "egraph", "semiring")
_REG_CLIFFS: tuple[int, ...] = (255, 168, 128, 96, 80, 64, 48, 32)
_SCAFFOLD_KWARGS: frozenset[str] = frozenset(
    {
        "static_shapes", "m", "n", "k", "batch", "epilogue_ops",
        "num_q_heads", "num_kv_heads", "q_len", "kv_len", "head_dim", "causal",
        "op_kind", "num_rows", "hidden_dim", "recurrent_steps",
        "num_experts", "total_tokens", "top_k_experts", "ffn_dim", "skew_factor",
        "hbl_tile_hint",
    }
)


def _strict_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}: {val!r}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {iv}")
    return iv


def _strict_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    exclusive_min: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise ValueError(f"{name} must be a finite number, got {type(val).__name__}: {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None and ((fv <= min_val) if exclusive_min else (fv < min_val)):
        op = ">" if exclusive_min else ">="
        raise ValueError(f"{name} must be {op} {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {fv}")
    return fv


def _strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {type(val).__name__}: {val!r}")
    return val


def _resolve_gpu(gpu: str | GPU) -> GPU:
    if isinstance(gpu, GPU):
        return gpu
    if not isinstance(gpu, str) or not gpu.strip():
        raise ValueError(f"gpu must be a non-empty preset string or GPU, got {gpu!r}")
    dev, n_gpu = parse_device_spec(gpu.strip())
    if n_gpu != 1:
        raise ValueError(f"autoopt expects a single-GPU preset, got {gpu!r} (n_gpu={n_gpu})")
    return dev


def _resolve_gpu_from_state(state: Mapping[str, Any]) -> GPU:
    gd = state.get("gpu_dict")
    if isinstance(gd, Mapping):
        valid_fields = {f.name for f in dataclasses.fields(GPU)}
        filtered = {k: v for k, v in gd.items() if k in valid_fields}
        return GPU(**filtered)
    return _resolve_gpu(str(state.get("gpu_spec", "h100")))


def _config_signature(cfg: Mapping[str, Any]) -> str:
    keys = (
        "strategy", "backend", "launch_mode", "max_regs_per_thread",
        "BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps", "num_stages",
        "split_k", "swizzle_xor", "allow_tf32", "fp32_accum",
        "vectorize_128b", "coalesced_transpose", "fast_math_sfu",
        "expression", "optimal_chunk_size",
    )
    packed = {k: cfg[k] for k in keys if k in cfg and cfg[k] is not None}
    return json.dumps(packed, sort_keys=True, separators=(",", ":"))


def _step_down_reg_cliff(cur_regs: int) -> int:
    for r in _REG_CLIFFS:
        if r < cur_regs:
            return r
    return 32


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

    spec_clean = dict(spec)
    discovery: dict[str, Any] = {}
    hbl_hint: dict[str, Any] | None = None
    candidates_raw: list[dict[str, Any]] = []
    model_floor_us = 1.0
    baseline_wall_us = 10.0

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
        candidates_raw.append(
            {
                "candidate_id": f"{fam}_eager_baseline",
                "strategy": "baseline_eager",
                "backend": "pytorch_eager",
                "launch_mode": "eager_triton_python",
                "predicted_wall_us": round(baseline_wall_us, 4),
                "smem_kb": 0.0,
                "regs_per_thread": 32,
                "stability": check_algebraic_stability("direct", dtype),
                "ast_valid": True,
                "static_audit": {"ast_syntax_valid": True, "smem_within_cta_cap": True},
                "config": {"strategy": "baseline_eager", "backend": "pytorch_eager", "launch_mode": "eager_triton_python", "fp32_accum": True},
                "code": None,
            }
        )
        # Candidate 1: Default solver-optimal Triton + recommended launch wrapper
        candidates_raw.append(
            {
                "candidate_id": f"{fam}_triton_{best_launch}",
                "strategy": "solver_optimal_triton",
                "backend": "triton",
                "launch_mode": best_launch,
                "predicted_wall_us": round(model_floor_us, 4),
                "smem_kb": round(smem_kb, 2),
                "regs_per_thread": regs_t,
                "stability": check_algebraic_stability("direct", dtype),
                "ast_valid": bool(sc_opt["static_audit"]["ast_syntax_valid"]),
                "static_audit": sc_opt["static_audit"],
                "config": {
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
                },
                "code": sc_opt["code"],
            }
        )
        # Candidate 2: Register-capped higher-occupancy Triton variant (prevents register-cliff spill!)
        cap_regs = _step_down_reg_cliff(min(128, max(64, regs_t)))
        sc_rc = synthesize_kernel_scaffold(
            fam, dev, dtype=dtype, backend="triton", include_launch_wrapper=True, max_regs_per_thread=cap_regs, **shape_kw
        )
        bs_rc = sc_rc["schedule_summary"]
        candidates_raw.append(
            {
                "candidate_id": f"{fam}_triton_regcap{cap_regs}",
                "strategy": "register_capped_high_occupancy",
                "backend": "triton",
                "launch_mode": str(sc_rc["launch_plan"]["recommended_regime"]),
                "predicted_wall_us": round(float(sc_rc["launch_plan"]["recommended_wall_us"]), 4),
                "smem_kb": round(float(bs_rc.get("staged_smem_kb", bs_rc.get("smem_kb", 12.0))), 2),
                "regs_per_thread": min(cap_regs, int(bs_rc.get("est_regs_per_thread", cap_regs))),
                "stability": check_algebraic_stability("direct", dtype),
                "ast_valid": bool(sc_rc["static_audit"]["ast_syntax_valid"]),
                "static_audit": sc_rc["static_audit"],
                "config": {
                    "strategy": "register_capped_high_occupancy",
                    "backend": "triton",
                    "launch_mode": str(sc_rc["launch_plan"]["recommended_regime"]),
                    "max_regs_per_thread": cap_regs,
                    "BLOCK_M": bs_rc.get("BLOCK_M"),
                    "BLOCK_N": bs_rc.get("BLOCK_N"),
                    "BLOCK_K": bs_rc.get("BLOCK_K"),
                    "num_warps": bs_rc.get("num_warps", 4),
                    "num_stages": bs_rc.get("num_stages", 2),
                    "split_k": bs_rc.get("split_k", 1),
                    "swizzle_xor": True,
                    "fp32_accum": True,
                },
                "code": sc_rc["code"],
            }
        )
        # Candidate 3: CUDA / CuTe PDL-chained C++ scaffold (respecting regime feasibility!)
        sc_cu = synthesize_kernel_scaffold(fam, dev, dtype=dtype, backend="cuda", include_launch_wrapper=True, **shape_kw)
        reg_feas = {r["regime"]: bool(r.get("feasible", True)) for r in lp["regimes"]}
        use_pdl = reg_feas.get("pdl_cuda_graph_chain", False) and reg_map.get("pdl_cuda_graph_chain", 1e18) <= reg_map["cuda_graph_capture"]
        cu_launch = "pdl_cuda_graph_chain" if use_pdl else "cuda_graph_capture"
        cu_wall = float(reg_map.get(cu_launch, model_floor_us))
        candidates_raw.append(
            {
                "candidate_id": f"{fam}_cuda_cute_{'pdl' if use_pdl else 'graph'}",
                "strategy": "cuda_cute_pdl" if use_pdl else "cuda_cute_graph",
                "backend": "cuda",
                "launch_mode": cu_launch,
                "predicted_wall_us": round(min(cu_wall, model_floor_us * 1.05), 4),
                "smem_kb": round(smem_kb, 2),
                "regs_per_thread": regs_t,
                "stability": check_algebraic_stability("direct", dtype),
                "ast_valid": True,
                "static_audit": sc_cu["static_audit"],
                "config": {
                    "strategy": "cuda_cute_pdl" if use_pdl else "cuda_cute_graph",
                    "backend": "cuda",
                    "launch_mode": cu_launch,
                    "max_regs_per_thread": regs_t,
                    "swizzle_xor": True,
                    "fp32_accum": True,
                },
                "code": sc_cu["code"],
            }
        )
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
                "stability": check_algebraic_stability("direct", dtype),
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
                "stability": check_algebraic_stability("matmul_reassoc", dtype),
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
                "stability": check_algebraic_stability("matmul_reassoc", dtype),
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
                "stability": check_algebraic_stability("direct", dtype),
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
                    "stability": check_algebraic_stability("direct", dtype),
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
                    "stability": check_algebraic_stability("direct", dtype),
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
                    "stability": check_algebraic_stability("direct", dtype),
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
    surviving.sort(key=lambda x: (float(x["predicted_wall_us"]), float(x.get("smem_kb", 0.0))))
    if len(surviving) > max_cands:
        for extra in surviving[max_cands:]:
            pruned.append({**extra, "prune_reasons": ["DOMINATED_OUTSIDE_TOP_K"]})
        surviving = surviving[:max_cands]

    harness = emit_operator_bench_harness(spec_clean, surviving, dtype=dtype)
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
    if mode == "family" and applied_changes:
        shape_kw = {k: v for k, v in spec.items() if k in _SCAFFOLD_KWARGS}
        max_r = min(cap.max_regs_per_thread_hw, max(16, int(mutated_cfg.get("max_regs_per_thread", 128))))
        sc_m = synthesize_kernel_scaffold(
            fam,
            dev,
            dtype=dtype,
            backend=str(mutated_cfg.get("backend", "triton")) if mutated_cfg.get("backend") in ("triton", "cuda") else "triton",
            include_launch_wrapper=True,
            max_regs_per_thread=max_r,
            **shape_kw,
        )
        mutated_code = sc_m["code"]
        mutated_pred_us = float(sc_m["launch_plan"]["recommended_wall_us"])

    return {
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
    ) -> "OperatorOptSession":
        plan = auto_optimize_operator(spec, gpu, dtype=dtype, target_efficiency=target_efficiency)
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
            "calibration": {"ratios": [], "scale_factor": 1.0, "loo_mape_pct": None},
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
        ratios = [
            float(t["measured_us"]) / max(float(t["predicted_wall_us"]), 1e-6)
            for t in self.state["trials"]
            if t.get("parity_passed") and float(t.get("predicted_wall_us", 0.0)) > 0
        ]
        if not ratios:
            self.state["calibration"] = {"ratios": [], "scale_factor": 1.0, "loo_mape_pct": None}
            return
        scale = float(statistics.median(ratios))
        loo_errs: list[float] = []
        if len(ratios) >= 2:
            for i in range(len(ratios)):
                others = [ratios[j] for j in range(len(ratios)) if j != i]
                pred_r = float(statistics.median(others))
                loo_errs.append(abs(pred_r - ratios[i]) / max(ratios[i], 1e-9) * 100.0)
        self.state["calibration"] = {
            "ratios": [round(r, 4) for r in ratios],
            "scale_factor": round(scale, 4),
            "loo_mape_pct": round(float(statistics.mean(loo_errs)), 2) if loo_errs else None,
        }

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

    def propose_next_batch(self, batch_size: int = 3) -> dict[str, Any]:
        bsz = _strict_int(batch_size, "batch_size", min_val=1, max_val=16)
        scale = float(self.state["calibration"].get("scale_factor", 1.0))
        pending = [c for c in self.state["candidates"].values() if c.get("status") == "pending"]
        for c in pending:
            c["calibrated_pred_us"] = round(float(c["predicted_wall_us"]) * scale, 4)
        pending.sort(key=lambda c: float(c["calibrated_pred_us"]))
        picked = pending[:bsz]
        return {
            "kind": "operator_autoopt_proposal",
            "round": int(self.state["round"]),
            "stop_status": str(self.state["stop_status"]),
            "calibration": self.state["calibration"],
            "proposed_candidates": picked,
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

        trial_entry = {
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
                self.state["candidates"][spawned_id] = {
                    "candidate_id": spawned_id,
                    "parent_id": cid,
                    "strategy": f"mutated_from_{cid}",
                    "backend": str(mut["mutated_config"].get("backend", cand.get("backend", "triton"))),
                    "launch_mode": str(mut["mutated_config"].get("launch_mode", cand.get("launch_mode", "cuda_graph_capture"))),
                    "predicted_wall_us": float(mut["predicted_wall_us"]),
                    "smem_kb": float(cand.get("smem_kb", 16.0)),
                    "regs_per_thread": int(mut["mutated_config"].get("max_regs_per_thread", cand.get("regs_per_thread", 64))),
                    "stability": check_algebraic_stability("direct", str(self.state["dtype"])),
                    "ast_valid": True,
                    "config": mut["mutated_config"],
                    "config_signature": sig,
                    "mutation_rationale": mut["applied_changes"],
                    "code": mut["code"] if mut["code"] is not None else cand.get("code"),
                    "status": "pending",
                }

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
            f"  Calibration : scale={cal.get('scale_factor')}x | LOO_MAPE={cal.get('loo_mape_pct')}% | pending={report['n_candidates_pending']}"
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
