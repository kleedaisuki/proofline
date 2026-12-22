"""Portfolio for op_autoopt."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

from proofline._native import portfolio
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.compiler.forge.policy import TUNING
from proofline.compiler.kernel_forge import synthesize_kernel_scaffold
from proofline.compiler.tuning.features import (
    _attach_physical_features,
    _decompose_family_features,
    _decompose_generic_features,
    _extract_physical_features,
    _normalize_core_features,
)
from proofline.compiler.tuning.harness import emit_operator_bench_harness
from proofline.compiler.tuning.overrides import _synthesize_scaffold_with_overrides
from proofline.compiler.tuning.search import (
    _PARETO_SHAPE_KWARGS,
    _SCAFFOLD_KWARGS,
    AUTOOPT_MODES,
    _config_signature,
    _map_family_to_pareto,
    _resolve_gpu,
    _resolve_spec,
    _safe_stability_dtype,
    _step_down_reg_cliff,
)
from proofline.config import effective_settings
from proofline.discovery.accuracy_pareto import analyze_operator_pareto
from proofline.discovery.alg_discover import (
    analyze_semiring_and_recurrence,
    check_algebraic_stability,
    discover_egraph_from_expr,
    discover_egraph_rewrites,
    synthesize_einsum_kernel,
)
from proofline.hardware.arch_specs import (
    ArchCapability,
    _occupancy_limits,
    get_arch_capability,
)
from proofline.hardware.devices import GPU, dtype_bytes


class _Offer(NamedTuple):
    signature: str
    time_us: float
    shared_bytes: float
    registers: int
    warps: int | None
    syntax_valid: bool
    stable: bool
    accuracy_recipe: bool


def _describe_rejection(
    cause: portfolio.Rejection, row: dict[str, Any], cap: ArchCapability
) -> str:
    if cause == portfolio.Rejection.SHARED_MEMORY:
        return f"SMEM_OVERFLOW({row['smem_kb']:.1f}KB>{cap.max_smem_per_cta_kb:.1f}KB)"
    if cause == portfolio.Rejection.REGISTERS:
        return f"REG_CAP_EXCEEDED({row['regs_per_thread']}>{cap.max_regs_per_thread_hw})"
    if cause == portfolio.Rejection.STABILITY:
        return f"NUMERICAL_UNSTABLE({row['stability'].get('mechanism', 'stability')})"
    return {
        portfolio.Rejection.SYNTAX: "AST_SYNTAX_INVALID",
        portfolio.Rejection.RESIDENCY: "ZERO_RESIDENT_CTAS",
        portfolio.Rejection.DUPLICATE: "DUPLICATE_CONFIG",
        portfolio.Rejection.OUTSIDE_BUDGET: "DOMINATED_OUTSIDE_TOP_K",
    }[cause]


def _select_portfolio(
    candidates: list[dict[str, Any]],
    dev: GPU,
    max_candidates: int,
    *,
    neighbors: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Project code-bearing rows once and restore decisions by source index."""
    # Neighbor synthesis has already checked syntax and novelty. It explores
    # physical schedules, not alternative algebraic or precision recipes.
    score: str = "calibrated_pred_us" if neighbors else "predicted_wall_us"
    offers: list[_Offer] = [
        _Offer(
            row["config_signature"],
            float(row[score]),
            float(row["smem_kb"]) * 1024.0,
            int(row["regs_per_thread"]),
            int(row["config"].get("num_warps") or 4) if row["backend"] in ("triton", "cuda") else None,
            neighbors or bool(row.get("ast_valid", True)),
            neighbors or (row.get("stability") or {}).get("stable") is not False,
            not neighbors and row.get("pareto_recipe_id") is not None,
        )
        for row in candidates
    ]
    kept, rejected, occupancy = portfolio.select(_occupancy_limits(dev), offers, max_candidates)
    for row, percent in zip(candidates, occupancy, strict=True):
        # compute_sm_occupancy publishes one decimal before either caller
        # formats percentages. Preserve that boundary in saved sessions.
        row["predicted_occupancy_pct"] = round(percent, 1) if percent is not None else None
    selected: list[dict[str, Any]] = [candidates[index] for index in kept]
    if neighbors:
        return selected, []
    cap: ArchCapability = get_arch_capability(dev)
    pruned: list[dict[str, Any]] = [
        {
            **candidates[index],
            "prune_reasons": [
                _describe_rejection(cause, candidates[index], cap) for cause in causes
            ],
        }
        for index, causes in rejected
    ]
    return selected, pruned


def _select_neighbors(
    candidates: list[dict[str, Any]], dev: GPU, max_candidates: int
) -> list[dict[str, Any]]:
    """Apply the same hardware limits to synthesized neighbors after calibration."""
    chosen, _ = _select_portfolio(candidates, dev, max_candidates, neighbors=True)
    return chosen


def auto_optimize_operator(
    spec: Mapping[str, Any],
    gpu: str | GPU | None = None,
    *,
    dtype: str | None = None,
    target_efficiency: float | None = None,
    max_candidates: int | None = None,
    verify_numeric: bool = True,
    max_rel_error: float | None = None,
    min_sqnr_db: float | None = None,
    input_bound: float | None = None,
    outlier_ratio: float | None = None,
) -> dict[str, Any]:
    """Build a complete zero-GPU operator optimization plan, pruned candidate portfolio, and harness.

    `spec` selects `'mode'` (default: `defaults.autoopt.mode`) in `('family', 'einsum', 'egraph', 'semiring')`:
      - `family`: `{'mode': 'family', 'family': 'gemm'|'attention'|'reduction'|'moe'|'fused_mlp'|'recurrent_megakernel', ...shape kwargs}`
      - `einsum`: `{'mode': 'einsum', 'equation': 'ijk,jr,kr->ir', 'dim_sizes': {...}, 'atomic_dims': [...]}`
      - `egraph`: `{'mode': 'egraph', 'preset': 'mla_decode', ...}` OR `{'mode': 'egraph', 'expr': '...', 'tensors': {...}}`
      - `semiring`: `{'mode': 'semiring', 'kind': 'mamba2', 'seq_len': 4096, 'hidden_dim': 2048, 'state_dim': 64}`
    """
    options: dict[str, Any] = effective_settings("autoopt")
    gpu = options["gpu"] if gpu is None else gpu
    dtype = options["dtype"] if dtype is None else dtype
    target_efficiency = options["target_eff"] if target_efficiency is None else target_efficiency
    max_candidates = options["max_candidates"] if max_candidates is None else max_candidates
    input_bound = options["input_bound"] if input_bound is None else input_bound
    outlier_ratio = options["outlier_ratio"] if outlier_ratio is None else outlier_ratio
    if not isinstance(spec, Mapping):
        raise ValueError("spec must be a mapping with 'mode'")
    spec_clean: dict[str, Any] = _resolve_spec(spec)
    mode = str(spec_clean["mode"]).strip().lower()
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

    stab_dtype = _safe_stability_dtype(dtype)
    discovery: dict[str, Any] = {}
    hbl_hint: dict[str, Any] | None = None
    candidates_raw: list[dict[str, Any]] = []
    model_floor_us = 1.0
    baseline_wall_us = 10.0
    accuracy_pareto_summary: dict[str, Any] | None = None
    harness_rtol: float = options["rtol"]
    harness_atol: float = options["atol"]

    if mode == "family":
        fam = str(spec_clean["family"]).strip().lower()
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
        cu_wall = min(float(reg_map.get(cu_launch, model_floor_us)), model_floor_us * TUNING["default"].cuda_wall_ceiling)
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
            frontier: list[dict[str, Any]] = pareto_rep.get("pareto_frontier", [])
            alternate: int | None = portfolio.alternate(
                [
                    (
                        str(row["recipe_id"]),
                        float(row["t_total_us"]),
                        row.get("active_error"),
                        bool(row.get("overflow_risk")),
                    )
                    for row in frontier
                ],
                str(picked_recipes[0]["recipe_id"]) if picked_recipes else None,
                eff_budget,
            )
            if alternate is not None:
                picked_recipes.append(frontier[alternate])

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
                p_tl2 = p_tm * TUNING["default"].pareto_cache_fraction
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
            preset = str(spec_clean.get("preset", options["preset"]))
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
        s_kind = str(spec_clean["kind"])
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
        c["config_signature"] = _config_signature(c.get("config") or {})

    surviving, pruned = _select_portfolio(candidates_raw, dev, max_cands)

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
