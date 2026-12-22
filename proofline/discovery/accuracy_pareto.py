"""
accuracy_pareto -- Error-Bounded Precision & Approximation Pareto Optimizer (Zero-GPU).

Bridges Proofline's 5-wall Roofline latency model (`devices.py`), sound inductive
floating-point round-off & overflow engine (`_fp_bounds.py`), algebraic stability
verifier (`alg_discover.py`), and CPU reference fake-quantization simulation to answer:

  1. Single-operator Pareto (`analyze_operator_pareto`):
     Given an operator (GEMM, Attention, Conv2d, Reduction/RMSNorm/Softmax, MLP, MoE),
     target GPU, input dynamic range / outlier ratio, and optional error budget `eps`,
     enumerate precision + micro-scaling + fast-math + sparsity + algorithmic approximation
     recipes, flag overflow/conditioning cliffs, and return the non-dominated
     (latency_us, error) Pareto frontier + optimal recipe per error regime.

  2. Whole-model per-layer mixed-precision knapsack (`solve_mixed_precision_pareto`):
     Given a PyTorch `nn.Module` + calibration `sample_input` + target GPU + error
     budget(s), measure per-layer output sensitivity `s_i` and per-layer recipe error
     `e_i(p)` on CPU against FP32 reference, solve the Multiple-Choice Knapsack Problem
     (MCKP) with inter-layer cast boundary cost, and verify end-to-end mixed-precision
     error on CPU with automatic tightening if nonlinear layer coupling exceeds `eps`.

Epistemic provenance is strictly separated on every result:
  - `DERIVED`: sound inductive worst-case overflow/domain bounds from `_fp_bounds.py`
    and analytic conditioning bounds from `alg_discover.py`
  - `DERIVED_STATISTICAL`: zero-data analytical RMS / SQNR quantization noise estimates
  - `MEASURED_CPU_REF`: empirical CPU fake-quant / simulated-accum errors against FP32
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

from proofline._native import precision as _native
from proofline._native.pareto import frontier as _frontier
from proofline._utils import sanitize_json as _sanitize_json
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.config import effective_settings, settings
from proofline.discovery.accuracy_model import (
    _evaluate_latencies,
    _evaluate_recipe_error_analytical,
    _sqnr_db_from_rel_err,
)
from proofline.discovery.layer_probe import CalibratedLayer, Option, calibrate_layers
from proofline.discovery.precision_cpu import (
    _compute_empirical_metrics_torch,
    _extract_primary_tensor,
    _materialize_sample_input_cpu,
    _run_module_with_layer_recipes_cpu,
    _simulate_operator_cpu,
)
from proofline.discovery.precision_policy import (
    COSTS,
    AccuracyRecipe,
    Cost,
    Search,
    search_policy,
)
from proofline.discovery.precision_policy import recipes as _recipes
from proofline.hardware.devices import GPU, parse_device_spec


def __getattr__(name: str) -> Any:
    if name == "PARETO_OP_FAMILIES":
        return tuple(COSTS)
    if name == "DEFAULT_ERROR_BUDGETS":
        return search_policy().operator_budgets
    raise AttributeError(name)


def _resolve_gpu(gpu: str | GPU | None) -> GPU:
    if gpu is None:
        gpu = effective_settings("pareto")["gpu"]
    if isinstance(gpu, bool) or not isinstance(gpu, (str, GPU)):
        raise ValueError(f"gpu must be a GPU instance or preset/profile string, got {type(gpu).__name__}: {gpu!r}")
    if isinstance(gpu, str):
        raw = gpu.strip()
        m = re.match(r"^(\d+)\s*[xX*]\s*(.+)$", raw)
        if m and int(m.group(1)) != 1:
            raise ValueError(f"accuracy_pareto targets a single GPU, got multi-GPU/zero-GPU spec {gpu!r}")
    dev, count = parse_device_spec(gpu)
    if count != 1:
        raise ValueError(f"accuracy_pareto targets a single GPU, got multi-GPU spec {gpu!r}")
    return dev


def _validate_budgets(
    error_budgets: Sequence[float] | None,
    max_rel_error: float | None,
    min_sqnr_db: float | None,
    *,
    default_budgets: Sequence[float],
) -> tuple[list[float], float | None]:
    if error_budgets is not None:
        if isinstance(error_budgets, (str, bytes)):
            raise ValueError(f"error_budgets must be a sequence of positive floats, got {type(error_budgets).__name__}")
        budgets = [_strict_float(b, "error_budget", min_val=0.0, exclusive_min=True) for b in error_budgets]
    else:
        budgets = list(default_budgets)
    query_budget: float | None = None
    if max_rel_error is not None:
        query_budget = _strict_float(max_rel_error, "max_rel_error", min_val=0.0, exclusive_min=True)
    if min_sqnr_db is not None:
        sq_eps = _rel_err_from_sqnr_db(_strict_float(min_sqnr_db, "min_sqnr_db", min_val=-20.0, max_val=240.0))
        query_budget = sq_eps if query_budget is None else min(query_budget, sq_eps)
    if query_budget is not None and all(abs(b - query_budget) > 1e-15 for b in budgets):
        budgets.append(query_budget)
    budgets.sort()
    return budgets, query_budget


def _normalize_operator_spec(
    cost: Cost,
    shape_kwargs: Mapping[str, Any],
) -> tuple[dict[str, Any], int, int | None, int | None]:
    """Validate operator shape kwargs upfront and return (normalized_spec, reduction_len, head_dim, kernel_size)."""
    fam: str = cost.family
    defaults: Mapping[str, int | bool] = cost.shape
    aliases: dict[str, tuple[str, ...]] = {}
    if fam == "moe":
        aliases = {"hidden_dim": ("k",), "ffn_dim": ("n",), "total_tokens": ("m",)}
    elif fam in ("reduction", "layernorm", "rmsnorm", "softmax"):
        aliases = {"num_rows": ("rows", "m"), "hidden_dim": ("hidden", "k")}

    norm: dict[str, Any] = dict(shape_kwargs)
    norm["use_cuda_graph"] = _strict_bool(
        norm.get("use_cuda_graph", search_policy().use_cuda_graph), "use_cuda_graph"
    )
    for key, default in defaults.items():
        value: Any = next(
            (norm[k] for k in (key, *aliases.get(key, ())) if k in norm), default
        )
        norm[key] = (
            _strict_bool(value, key)
            if key == "causal"
            else _strict_int(value, key, min_val=1)
        )

    if fam == "attention":
        if "num_kv_heads" not in shape_kwargs:
            norm["num_kv_heads"] = min(norm["num_kv_heads"], norm["num_q_heads"])
        return norm, norm["kv_len"], norm["head_dim"], None
    if fam == "moe":
        top_k: int = norm["top_k_experts"]
        num_e: int = norm["num_experts"]
        if top_k > num_e:
            raise ValueError(f"top_k_experts ({top_k}) must be <= num_experts ({num_e})")
    if fam == "conv2d":
        c_in: int = norm["c_in"]
        c_out: int = norm["c_out"]
        groups: int = norm["groups"]
        kh: int = norm["kernel_size"]
        if c_in % groups or c_out % groups:
            raise ValueError(f"c_in ({c_in}) and c_out ({c_out}) must be divisible by groups ({groups})")
        return norm, (c_in // groups) * kh * kh, None, kh
    return norm, norm["k" if fam in ("gemm", "mlp") else "hidden_dim"], None, None


def _rel_err_from_sqnr_db(sqnr_db: float) -> float:
    return 10.0 ** (-float(sqnr_db) / 20.0)


def _select_recipes_for_family(
    op_family: str,
    *,
    include_sparse: bool,
    include_low_rank: bool,
    include_winograd: bool,
    kernel_size: int | None = None,
) -> list[AccuracyRecipe]:
    fam = op_family.strip().lower()
    if fam == "attention":
        return list(_recipes("attention"))
    if fam in ("reduction", "rmsnorm", "layernorm", "softmax"):
        return list(_recipes("reduction"))
    recipes = list(_recipes("gemm"))
    if not include_sparse:
        recipes = [r for r in recipes if not r.sparse_24]
    if not include_low_rank:
        recipes = [r for r in recipes if r.approx_alg != "low_rank_svd"]
    if fam == "conv2d" and include_winograd and kernel_size == 3:
        recipes = [r for r in recipes if r.approx_alg != "low_rank_svd"] + list(_recipes("conv"))
    return recipes


def _extract_pareto_frontier(points: Sequence[dict[str, Any]], err_key: str) -> list[dict[str, Any]]:
    """Return 2D non-dominated frontier minimizing `(error, t_total_us)` sorted by ascending error."""
    # Report the first candidate for an identical objective pair. Display
    # latencies are quantized to 1e-4 us, so ties are exact in this domain.
    unique: dict[tuple[float, float], dict[str, Any]] = {}
    for point in points:
        if not point["overflow_risk"] and point.get(err_key) is not None:
            unique.setdefault((point[err_key], point["t_total_us"]), point)
    rows: list[tuple[float, float]] = list(unique)
    return [unique[row] for row in sorted(rows[i] for i in _frontier(rows))]


def analyze_operator_pareto(
    op_family: str,
    gpu: str | GPU | None = None,
    *,
    input_bound: float | None = None,
    outlier_ratio: float | None = None,
    condition_number: float | None = None,
    error_budgets: Sequence[float] | None = None,
    max_rel_error: float | None = None,
    min_sqnr_db: float | None = None,
    error_mode: str | None = None,
    verify_cpu: bool | None = None,
    sparsity_calibrated: bool | None = None,
    include_sparse: bool | None = None,
    include_low_rank: bool | None = None,
    include_winograd: bool | None = None,
    seed: int | None = None,
    **shape_kwargs: Any,
) -> dict[str, Any]:
    """Compute the full Error-Speedup Pareto frontier for a single operator on a target GPU.

    Returns safe recipes, cliff-rejected recipes, the non-dominated Pareto frontier,
    and optimal recipe recommendations per error budget (ready to feed into `op_autoopt`).
    """
    if not isinstance(op_family, str):
        raise ValueError(f"op_family must be a string in {tuple(COSTS)}, got {type(op_family).__name__}: {op_family!r}")
    variant: str = op_family.strip().lower()
    if variant not in COSTS:
        raise ValueError(f"op_family must be one of {tuple(COSTS)}, got {op_family!r}")
    cost: Cost = COSTS[variant]
    fam: str = cost.family
    dev = _resolve_gpu(gpu)
    search: Search = search_policy()
    defaults: Mapping[str, Any] = settings("pareto")
    if input_bound is None:
        input_bound = defaults["input_bound"]
    if outlier_ratio is None:
        outlier_ratio = defaults["outlier_ratio"]
    if condition_number is None:
        condition_number = defaults["condition_number"]
    if error_mode is None:
        error_mode = defaults["error_mode"]
    if seed is None:
        seed = defaults["seed"]
    in_bnd = _strict_float(input_bound, "input_bound", min_val=0.0, exclusive_min=True)
    out_r = _strict_float(outlier_ratio, "outlier_ratio", min_val=1.0)
    cond = _strict_float(condition_number, "condition_number", min_val=1.0)
    verify_cpu = (
        search.verify_cpu
        if verify_cpu is None
        else _strict_bool(verify_cpu, "verify_cpu")
    )
    sparsity_calibrated = (
        search.sparsity_calibrated
        if sparsity_calibrated is None
        else _strict_bool(sparsity_calibrated, "sparsity_calibrated")
    )
    include_sparse = (
        search.include_sparse
        if include_sparse is None
        else _strict_bool(include_sparse, "include_sparse")
    )
    include_low_rank = (
        search.include_low_rank
        if include_low_rank is None
        else _strict_bool(include_low_rank, "include_low_rank")
    )
    include_winograd = (
        search.include_winograd
        if include_winograd is None
        else _strict_bool(include_winograd, "include_winograd")
    )
    seed_i = _strict_int(seed, "seed", min_val=0, max_val=(2**63 - 1))
    if not isinstance(error_mode, str):
        raise ValueError(f"error_mode must be a string, got {type(error_mode).__name__}: {error_mode!r}")
    mode = error_mode.strip().lower()
    if mode not in ("typical_rms", "worst_case", "empirical_rms"):
        raise ValueError(f"error_mode must be 'typical_rms', 'worst_case', or 'empirical_rms', got {error_mode!r}")
    if mode == "empirical_rms":
        verify_cpu = True

    budgets, query_budget = _validate_budgets(
        error_budgets,
        max_rel_error,
        min_sqnr_db,
        default_budgets=search.operator_budgets,
    )
    spec, red_len, head_dim, kernel_sz = _normalize_operator_spec(cost, shape_kwargs)

    recipes = _select_recipes_for_family(
        fam,
        include_sparse=include_sparse,
        include_low_rank=include_low_rank,
        include_winograd=include_winograd and (int(spec.get("groups", 1)) == 1),
        kernel_size=kernel_sz,
    )

    evaluated: list[dict[str, Any]] = []
    latencies: list[dict[str, Any]] = _evaluate_latencies(recipes, cost, dev, spec)
    for rec, lat in zip(recipes, latencies, strict=True):
        err = _evaluate_recipe_error_analytical(
            rec,
            cost,
            reduction_len=red_len,
            input_bound=in_bnd,
            outlier_ratio=out_r,
            condition_number=cond,
            sparsity_calibrated=sparsity_calibrated,
            head_dim=head_dim,
        )
        emp = (
            _simulate_operator_cpu(rec, fam, spec, input_bound=in_bnd, outlier_ratio=out_r, seed=seed_i)
            if verify_cpu
            else None
        )
        ovf = bool(err["overflow_risk"]) or bool(emp and emp.get("overflow_detected"))
        reasons = list(err["cliff_reasons"])
        if emp and emp.get("overflow_detected") and not err["overflow_risk"]:
            reasons.append("CPU_EMPIRICAL_NAN_OR_INF")

        active_err: float | None
        if ovf:
            active_err = None
        elif mode == "worst_case":
            active_err = err["worst_case_rel_err"]
        elif mode == "empirical_rms" and emp is not None:
            active_err = emp["rms_rel_err"]
        else:
            active_err = err["typical_rms_rel_err"]

        evaluated.append(
            {
                "recipe_id": rec.recipe_id,
                "label": rec.label,
                "category": rec.category,
                "weight_dtype": rec.weight_dtype,
                "act_dtype": rec.act_dtype,
                "accum_dtype": rec.accum_dtype,
                "compute_dtype": rec.compute_dtype,
                "block_size": rec.block_size,
                "sparse_24": rec.sparse_24,
                "fast_math_sfu": rec.fast_math_sfu,
                "approx_alg": rec.approx_alg,
                "hadamard_rotation": rec.hadamard_rotation,
                "hw_native": lat["hw_native"],
                "t_total_us": lat["t_total_us"],
                "t_compute_us": lat["t_compute_us"],
                "t_memory_us": lat["t_memory_us"],
                "t_sfu_us": lat["t_sfu_us"],
                "t_serial_us": lat["t_serial_us"],
                "binding": lat["binding"],
                "w_gflop": lat["w_gflop"],
                "q_mb": lat["q_mb"],
                "overflow_risk": ovf,
                "cliff_reasons": reasons,
                "typical_rms_rel_err": err["typical_rms_rel_err"],
                "worst_case_rel_err": err["worst_case_rel_err"],
                "est_sqnr_db": err["est_sqnr_db"],
                "empirical_cpu": emp,
                "active_error": active_err,
                "active_sqnr_db": _sqnr_db_from_rel_err(active_err),
                "notes": rec.notes,
                "autoopt_override": rec.to_autoopt_override(
                    tol_rtol=max(search.tolerance_floor, float(active_err) * search.tolerance_factor) if active_err is not None else None,
                    tol_atol=max(search.tolerance_floor, float(active_err) * in_bnd * search.tolerance_factor) if active_err is not None else None,
                ),
            }
        )

    fp32_pt = next((p for p in evaluated if p["recipe_id"].startswith("fp32")), evaluated[0])
    bf16_pt = next((p for p in evaluated if p["recipe_id"].startswith("bf16")), fp32_pt)
    fp32_us = max(float(fp32_pt["t_total_us"]), 1e-12)
    bf16_us = max(float(bf16_pt["t_total_us"]), 1e-12)
    for p in evaluated:
        t_u = max(float(p["t_total_us"]), 1e-12)
        p["speedup_vs_fp32_x"] = round(fp32_us / t_u, 4)
        p["speedup_vs_bf16_x"] = round(bf16_us / t_u, 4)

    frontier = _extract_pareto_frontier(evaluated, "active_error")
    frontier_ids = {p["recipe_id"] for p in frontier}
    for p in evaluated:
        p["on_pareto_frontier"] = p["recipe_id"] in frontier_ids

    cliff_rejected = [p for p in evaluated if p["overflow_risk"]]

    def _pick_for_budget(eps: float) -> dict[str, Any]:
        feasible = [
            p for p in evaluated
            if (not p["overflow_risk"]) and p["active_error"] is not None and float(p["active_error"]) <= eps
        ]
        if not feasible:
            return {
                "max_rel_error": eps,
                "min_sqnr_db": _sqnr_db_from_rel_err(eps),
                "feasible": False,
                "recommended_recipe_id": None,
                "label": None,
                "t_total_us": None,
                "speedup_vs_fp32_x": None,
                "speedup_vs_bf16_x": None,
                "active_error": None,
                "binding": None,
                "autoopt_override": None,
            }
        best = min(feasible, key=lambda p: (float(p["t_total_us"]), float(p["active_error"])))
        return {
            "max_rel_error": eps,
            "min_sqnr_db": _sqnr_db_from_rel_err(eps),
            "feasible": True,
            "recommended_recipe_id": best["recipe_id"],
            "label": best["label"],
            "t_total_us": best["t_total_us"],
            "speedup_vs_fp32_x": best["speedup_vs_fp32_x"],
            "speedup_vs_bf16_x": best["speedup_vs_bf16_x"],
            "active_error": best["active_error"],
            "worst_case_rel_err": best["worst_case_rel_err"],
            "est_sqnr_db": best["est_sqnr_db"],
            "binding": best["binding"],
            "hw_native": best["hw_native"],
            "autoopt_override": best["autoopt_override"],
        }

    regime_table = [_pick_for_budget(b) for b in budgets]
    requested = _pick_for_budget(query_budget) if query_budget is not None else None

    return _sanitize_json({
        "kind": "operator_accuracy_pareto",
        "op_family": variant,
        "device": dev.name,
        "arch": dev.arch,
        "error_mode": mode,
        "provenance": "MEASURED_CPU_REF+DERIVED_CLIFF" if verify_cpu else "DERIVED_STATISTICAL+DERIVED_CLIFF",
        "input_bound": in_bnd,
        "outlier_ratio": out_r,
        "reduction_len": red_len,
        "spec": spec,
        "fp32_baseline_us": round(fp32_us, 4),
        "bf16_baseline_us": round(bf16_us, 4),
        "n_recipes_evaluated": len(evaluated),
        "n_pareto_points": len(frontier),
        "n_cliff_rejected": len(cliff_rejected),
        "pareto_frontier": frontier,
        "cliff_rejected": cliff_rejected,
        "regime_recommendations": regime_table,
        "requested_budget": requested,
        "all_recipes": evaluated,
    })


# ---------------------------------------------------------------------------
# 6. Whole-Model Per-Layer Mixed-Precision Knapsack Solver (CPU Ref Verified)
# ---------------------------------------------------------------------------


def _allocate(
    layer_options: Sequence[Sequence[Option]],
    budgets: Sequence[float],
    buckets: int,
) -> list[list[int] | None]:
    """Cross the native boundary once for all requested accuracy budgets."""
    return _native.allocate(
        [[(o["weighted_err"], o["t_total_us"]) for o in layer] for layer in layer_options],
        budgets,
        buckets,
    )


def solve_mixed_precision_pareto(
    model: Any,
    sample_input: Any,
    gpu: str | GPU | None = None,
    *,
    error_budgets: Sequence[float] | None = None,
    max_rel_error: float | None = None,
    min_sqnr_db: float | None = None,
    verify_end_to_end_cpu: bool | None = None,
    auto_tighten: bool | None = None,
    include_cast_boundary_cost: bool | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Solve per-layer mixed-precision MCKP against uniform precision on a PyTorch `nn.Module` (0 GPU).

    1. Runs one CPU FP32 reference forward pass capturing per-layer activations, dynamic range,
       outlier ratio, shapes, call counts (for weight-tied / multi-call layers), and baseline latency.
    2. Measures empirical per-layer sensitivity `s_i = ||dY_out|| / ||dY_i||` and actual
       per-layer recipe error `e_i(p)` on CPU against FP32 reference.
    3. Solves Multiple-Choice Knapsack (`min sum_i T_i(p_i) s.t. sum_i s_i * e_i(p_i) <= eps`)
       excluding any layer-recipe with overflow risk.
    4. Optionally verifies the composed mixed-precision model end-to-end on CPU and tightens
       any super-additive layer coupling until `measured_rms_rel_err <= eps`.
    """
    dev = _resolve_gpu(gpu)
    search: Search = search_policy()
    verify_end_to_end_cpu = (
        search.verify_end_to_end_cpu
        if verify_end_to_end_cpu is None
        else _strict_bool(verify_end_to_end_cpu, "verify_end_to_end_cpu")
    )
    auto_tighten = (
        search.auto_tighten
        if auto_tighten is None
        else _strict_bool(auto_tighten, "auto_tighten")
    )
    include_cast_boundary_cost = (
        search.include_cast_boundary_cost
        if include_cast_boundary_cost is None
        else _strict_bool(include_cast_boundary_cost, "include_cast_boundary_cost")
    )
    if seed is None:
        seed = settings("pareto")["seed"]
    seed_i = _strict_int(seed, "seed", min_val=0, max_val=(2**63 - 1))

    layer_recipes: tuple[AccuracyRecipe, ...] = _recipes("layer")
    budgets, req_budget = _validate_budgets(
        error_budgets,
        max_rel_error,
        min_sqnr_db,
        default_budgets=search.layer_budgets,
    )
    sample_input = _materialize_sample_input_cpu(sample_input, seed_i)

    modes: list[tuple[Any, bool]] = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        y_ref: Any
        captured: list[CalibratedLayer]
        y_ref, captured = calibrate_layers(model, sample_input, layer_recipes, dev, seed_i)
        recipe_by_id: dict[str, AccuracyRecipe] = {recipe.recipe_id: recipe for recipe in layer_recipes}
        layer_options: list[list[Option]] = [layer.options for layer in captured]
        layer_summaries: list[dict[str, Any]] = [layer.summary for layer in captured]

        def _cast_boundary_us(chosen_opts: Sequence[Option]) -> float:
            if not include_cast_boundary_cost or len(chosen_opts) < 2:
                return 0.0
            extra_us = 0.0
            for i in range(len(chosen_opts) - 1):
                if chosen_opts[i]["recipe_id"] != chosen_opts[i + 1]["recipe_id"]:
                    # Fused epilogue cast/quant cost modeled as a fraction of activation byte traffic at HBM BW (or minimal register tax)
                    act_b = float(captured[i].out_elems) * max(float(chosen_opts[i]["act_bytes"]), float(chosen_opts[i + 1]["act_bytes"]))
                    extra_us += (search.cast_traffic_ratio * act_b / max(dev.BW, 1.0)) * 1e6
            return extra_us

        fp32_total_us = sum(ls["fp32_us"] for ls in layer_summaries)

        # Step 4: Evaluate Uniform-Precision Baselines (same recipe on every layer)
        uniform_results: list[dict[str, Any]] = []
        for rec in layer_recipes:
            rid = rec.recipe_id
            per_l = [next((o for o in opts if o["recipe_id"] == rid), None) for opts in layer_options]
            if any(o is None for o in per_l):
                continue
            t_u = sum(float(o["t_total_us"]) for o in per_l if o is not None)
            est_e = sum(float(o["weighted_err"]) for o in per_l if o is not None)
            emp_e2e: dict[str, Any] | None = None
            if verify_end_to_end_cpu:
                rmap = {captured[i].name: rec for i in range(len(captured))}
                y_u = _extract_primary_tensor(_run_module_with_layer_recipes_cpu(model, sample_input, rmap))
                emp_e2e = _compute_empirical_metrics_torch(y_ref, y_u)
                u_rms = emp_e2e.get("rms_rel_err")
                if emp_e2e.get("overflow_detected") or u_rms is None or not math.isfinite(float(u_rms)):
                    continue
            eff_e = float(emp_e2e["rms_rel_err"]) if emp_e2e is not None else est_e
            uniform_results.append(
                {
                    "recipe_id": rid,
                    "label": rec.label,
                    "t_total_us": round(t_u, 4),
                    "speedup_vs_fp32_x": round(fp32_total_us / max(t_u, 1e-12), 4),
                    "predicted_err": float(f"{est_e:.6g}"),
                    "measured_e2e_rms_rel_err": emp_e2e["rms_rel_err"] if emp_e2e else None,
                    "measured_e2e_sqnr_db": emp_e2e["sqnr_db"] if emp_e2e else None,
                    "effective_err": float(f"{eff_e:.6g}"),
                }
            )

        # Step 5: Solve Mixed-Precision MCKP for each budget + CPU E2E verification & auto-tightening
        mixed_solutions: list[dict[str, Any]] = []
        assignments: list[list[int] | None] = _allocate(layer_options, budgets, search.buckets)
        for eps, choice_idx in zip(budgets, assignments, strict=True):
            # Best feasible uniform recipe at this budget
            feas_u = [u for u in uniform_results if float(u["effective_err"]) <= eps]
            best_u = min(feas_u, key=lambda u: float(u["t_total_us"])) if feas_u else None

            if choice_idx is None:
                if best_u is not None:
                    u_rid = best_u["recipe_id"]
                    choice_idx = [
                        next(k for k, o in enumerate(layer_options[i]) if o["recipe_id"] == u_rid)
                        for i in range(len(captured))
                    ]
                else:
                    mixed_solutions.append(
                        {
                            "max_rel_error": eps,
                            "min_sqnr_db": _sqnr_db_from_rel_err(eps),
                            "feasible": False,
                            "t_total_us": None,
                            "speedup_vs_fp32_x": None,
                            "best_uniform_recipe_id": None,
                            "best_uniform_us": None,
                            "mixed_vs_uniform_speedup_x": None,
                            "layer_assignments": [],
                        }
                    )
                    continue

            tighten_steps = 0
            e2e_metrics: dict[str, Any] | None = None
            if verify_end_to_end_cpu:
                while True:
                    rmap = {captured[i].name: recipe_by_id[layer_options[i][choice_idx[i]]["recipe_id"]] for i in range(len(captured))}
                    y_m = _extract_primary_tensor(_run_module_with_layer_recipes_cpu(model, sample_input, rmap))
                    e2e_metrics = _compute_empirical_metrics_torch(y_ref, y_m)
                    m_err = e2e_metrics.get("rms_rel_err")
                    if (
                        (not auto_tighten)
                        or (
                            (not e2e_metrics.get("overflow_detected"))
                            and m_err is not None
                            and math.isfinite(float(m_err))
                            and float(m_err) <= eps
                        )
                    ):
                        break
                    # Upgrade the layer with highest error reduction per microsecond of latency cost
                    best_upgrade: tuple[float, int, int] | None = None
                    for i in range(len(captured)):
                        ci = choice_idx[i]
                        if ci <= 0:
                            continue
                        cur_o = layer_options[i][ci]
                        for ni in range(ci - 1, -1, -1):
                            new_o = layer_options[i][ni]
                            err_drop = cur_o["weighted_err"] - new_o["weighted_err"]
                            lat_inc = max(1e-6, new_o["t_total_us"] - cur_o["t_total_us"])
                            if err_drop > 1e-12:
                                score = err_drop / lat_inc
                                if best_upgrade is None or score > best_upgrade[0]:
                                    best_upgrade = (score, i, ni)
                                break
                    if best_upgrade is None:
                        break
                    _, up_l, up_idx = best_upgrade
                    choice_idx[up_l] = up_idx
                    tighten_steps += 1

            chosen_opts = [layer_options[i][choice_idx[i]] for i in range(len(captured))]
            cast_us = _cast_boundary_us(chosen_opts)
            t_mix = sum(float(o["t_total_us"]) for o in chosen_opts) + cast_us
            pred_err = sum(float(o["weighted_err"]) for o in chosen_opts)

            # Ensure mixed solution never loses to a valid uniform baseline (monotone optimality guarantee!)
            mix_failed_e2e = verify_end_to_end_cpu and (
                e2e_metrics is None
                or bool(e2e_metrics.get("overflow_detected"))
                or e2e_metrics.get("rms_rel_err") is None
                or not math.isfinite(float(e2e_metrics["rms_rel_err"]))
                or float(e2e_metrics["rms_rel_err"]) > eps
            )
            if best_u is not None and (t_mix > float(best_u["t_total_us"]) + 1e-9 or (auto_tighten and mix_failed_e2e)):
                u_rid = best_u["recipe_id"]
                u_idx = [next(k for k, o in enumerate(layer_options[i]) if o["recipe_id"] == u_rid) for i in range(len(captured))]
                chosen_opts = [layer_options[i][u_idx[i]] for i in range(len(captured))]
                cast_us = 0.0
                t_mix = float(best_u["t_total_us"])
                pred_err = float(best_u["predicted_err"])
                if verify_end_to_end_cpu:
                    rmap = {captured[i].name: recipe_by_id[u_rid] for i in range(len(captured))}
                    y_m = _extract_primary_tensor(_run_module_with_layer_recipes_cpu(model, sample_input, rmap))
                    e2e_metrics = _compute_empirical_metrics_torch(y_ref, y_m)

            verified_pass = True if not verify_end_to_end_cpu else (
                e2e_metrics is not None
                and (not e2e_metrics.get("overflow_detected"))
                and e2e_metrics.get("rms_rel_err") is not None
                and math.isfinite(float(e2e_metrics["rms_rel_err"]))
                and float(e2e_metrics["rms_rel_err"]) <= eps
            )
            mixed_solutions.append(
                {
                    "max_rel_error": eps,
                    "min_sqnr_db": _sqnr_db_from_rel_err(eps),
                    "feasible": bool(verified_pass),
                    "t_total_us": round(t_mix, 4),
                    "cast_boundary_us": round(cast_us, 4),
                    "speedup_vs_fp32_x": round(fp32_total_us / max(t_mix, 1e-12), 4),
                    "predicted_linear_err": float(f"{pred_err:.6g}"),
                    "measured_e2e_cpu": e2e_metrics,
                    "tighten_steps": tighten_steps,
                    "best_uniform_recipe_id": best_u["recipe_id"] if best_u else None,
                    "best_uniform_us": best_u["t_total_us"] if best_u else None,
                    "mixed_vs_uniform_speedup_x": round(float(best_u["t_total_us"]) / max(t_mix, 1e-12), 4) if best_u else None,
                    "layer_assignments": [
                        {
                            "layer": captured[i].name,
                            "recipe_id": chosen_opts[i]["recipe_id"],
                            "label": chosen_opts[i]["label"],
                            "call_count": captured[i].call_count,
                            "t_us": round(float(chosen_opts[i]["t_total_us"]), 4),
                            "layer_rms_rel_err": float(f"{chosen_opts[i]['layer_rms_rel_err']:.6g}"),
                            "sensitivity": captured[i].sensitivity,
                            "autoopt_override": recipe_by_id[chosen_opts[i]["recipe_id"]].to_autoopt_override(),
                        }
                        for i in range(len(captured))
                    ],
                }
            )
    finally:
        # A parent can be training while individual frozen children are in eval.
        for module, training in modes:
            module.training = training

    req_sol = next((s for s in mixed_solutions if req_budget is not None and abs(s["max_rel_error"] - req_budget) <= 1e-15), None)
    return _sanitize_json({
        "kind": "mixed_precision_pareto",
        "device": dev.name,
        "arch": dev.arch,
        "provenance": "MEASURED_CPU_REF+ROOFLINE_MCKP",
        "n_layers": len(captured),
        "fp32_total_us": round(fp32_total_us, 4),
        "layers": layer_summaries,
        "uniform_baselines": uniform_results,
        "mixed_precision_solutions": mixed_solutions,
        "requested_budget": req_sol,
    })


def format_pareto_report(report: Mapping[str, Any]) -> str:
    """Concise human-readable table for operator or whole-model Error-Speedup Pareto results."""
    kind = str(report.get("kind", ""))
    lines: list[str] = []
    if kind == "operator_accuracy_pareto":
        lines.append(
            f"Proofline Accuracy-Speedup Pareto | op={report['op_family']} | gpu={report['device']} ({report['arch']}) | mode={report['error_mode']}"
        )
        lines.append(
            f"  Baselines: FP32={report['fp32_baseline_us']:.3f} us | BF16={report['bf16_baseline_us']:.3f} us | "
            f"Pareto={report['n_pareto_points']}/{report['n_recipes_evaluated']} | Cliffs={report['n_cliff_rejected']}"
        )
        lines.append("  Error Budget -> Optimal Recipe:")
        for r in report.get("regime_recommendations", []):
            if r["feasible"]:
                lines.append(
                    f"    eps <= {r['max_rel_error']:<7.1e} (SQNR>={r['min_sqnr_db']:>5.1f}dB) -> "
                    f"{r['label']:<26} {r['t_total_us']:>8.3f} us | {r['speedup_vs_fp32_x']:>5.2f}x vs FP32 | "
                    f"{r['speedup_vs_bf16_x']:>5.2f}x vs BF16 | err={r['active_error']:.2e} [{r['binding']}]"
                )
            else:
                lines.append(f"    eps <= {r['max_rel_error']:<7.1e} -> INFEASIBLE")
        if report.get("cliff_rejected"):
            lines.append("  Overflow / Conditioning Cliffs Blocked:")
            for c in report["cliff_rejected"][:5]:
                lines.append(f"    ! {c['label']:<26} -> {', '.join(c['cliff_reasons'])}")
        return "\n".join(lines)

    if kind == "mixed_precision_pareto":
        lines.append(
            f"Proofline Mixed-Precision Pareto | gpu={report['device']} ({report['arch']}) | layers={report['n_layers']} | FP32={report['fp32_total_us']:.3f} us"
        )
        for s in report.get("mixed_precision_solutions", []):
            if s["feasible"]:
                e2e = s.get("measured_e2e_cpu") or {}
                m_err = e2e.get("rms_rel_err")
                err_txt = f"{m_err:.2e}" if m_err is not None else f"~{s['predicted_linear_err']:.2e}"
                uni_txt = f"{s['mixed_vs_uniform_speedup_x']:.2f}x vs uniform({s['best_uniform_recipe_id']})" if s.get("mixed_vs_uniform_speedup_x") else "no uniform"
                lines.append(
                    f"  eps <= {s['max_rel_error']:<7.1e} -> {s['t_total_us']:>8.3f} us ({s['speedup_vs_fp32_x']:.2f}x vs FP32 | {uni_txt}) | e2e_err={err_txt}"
                )
            else:
                lines.append(f"  eps <= {s['max_rel_error']:<7.1e} -> INFEASIBLE")
        return "\n".join(lines)
    return str(report)
