"""Numerical agreement of exact and display values, memory budgets and training scopes."""

from __future__ import annotations

import math
from typing import Any

from proofline._native import assessment, op_coverage
from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg


def _require_finite_nonneg(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Invalid non-numeric cost '{name}': {val!r}")  # noqa: TRY004 - legacy API
    try:
        f = float(val)
    except OverflowError as exc:
        raise ValueError(f"Overflow converting cost '{name}': {val!r}") from exc
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"Invalid non-finite or negative cost '{name}': {val!r}")
    return f


def _round_preserve_pos(val: float, nd: int = 3) -> float:
    """Round finite float for display without collapsing strictly positive values (< 0.5*10^-nd) to 0.0."""
    r = round(val, nd)
    if val > 0.0 and r == 0.0:
        return val
    return r


def _is_bounds_consistent(val_us: Any, floor_us: Any, *, has_work: bool = False) -> bool:
    """Check physical lower-bound consistency using relative tolerance, finiteness, and zero-latency prohibition."""
    value: float | None = _opt_finite_nonneg(val_us)
    floor: float | None = _opt_finite_nonneg(floor_us)
    return value is not None and floor is not None and assessment.bounds_consistent(value, floor, has_work)


def _matches_serialized_ratio(
    declared: float,
    recomputed: float,
    *,
    is_raw: bool,
    digits: int = 3,
) -> bool:
    return assessment.matches_serialized_ratio(declared, recomputed, is_raw, digits)


def _strict_opt_bool(d: dict[str, Any], key: str) -> tuple[bool, bool | None]:
    """Validate optional boolean flag strictly: absent/None -> (True, None); bool -> (True, val); non-bool -> (False, None)."""
    if key not in d or d[key] is None:
        return True, None
    v = d[key]
    if isinstance(v, bool):
        return True, v
    return False, None


def _raw_disp_pair_consistent(d: dict[str, Any], rk: str, dk: str) -> bool:
    if rk in d and d[rk] is not None and dk in d and d[dk] is not None:
        rv = _opt_finite_nonneg(d[rk])
        dv = _opt_finite_nonneg(d[dk])
        if rv is None or dv is None:
            return False
        if not op_coverage.display_agrees(rv, dv):
            return False
    return True


def _extract_primary_baseline_act_mb(ts_raw: dict[str, Any]) -> float | None:
    """Extract baseline activation memory without letting ANY present primary key (even None) fall back to store_all."""
    for key in ("saved_activations_unfused_mb", "saved_activations_store_all_mb"):
        raw: str = key + "_raw"
        if raw in ts_raw or key in ts_raw:
            if not _raw_disp_pair_consistent(ts_raw, raw, key):
                return None
            return _opt_finite_nonneg(_raw_first(ts_raw, raw, key))
    return None


def read_speedup_claims(
    sources: tuple[dict[str, Any], ...],
    certified_key: str,
    legacy_key: str,
) -> assessment.SpeedupClaims:
    """Decode each precision independently; certified nulls explicitly withhold a claim."""
    raw: list[float] = []
    displayed: list[float] = []
    legacy: list[float] = []
    withheld: bool = False
    invalid: bool = False
    for source in sources:
        for key, values in ((certified_key + "_raw", raw), (certified_key, displayed), (legacy_key, legacy)):
            if key not in source:
                continue
            if source[key] is None:
                withheld |= key != legacy_key
                continue
            value: float | None = _opt_finite_nonneg(source[key])
            if value is None:
                invalid = True
            else:
                values.append(value)
    return assessment.SpeedupClaims(raw, displayed, legacy, withheld, invalid)


def speedup_claims(
    bp_raw: dict[str, Any],
    ts_raw: dict[str, Any] | None,
) -> tuple[assessment.SpeedupClaims, assessment.SpeedupClaims]:
    step: dict[str, Any] = ts_raw if isinstance(ts_raw, dict) else {}
    return (
        read_speedup_claims((bp_raw,), "certified_fwd_speedup_x", "est_speedup_x"),
        read_speedup_claims((bp_raw, step), "certified_step_speedup_x", "est_step_speedup_x"),
    )


def _budget_tol_mb(bud_mb: float) -> float:
    return assessment.budget_tolerance_mb(bud_mb)


def _raw_first(d: dict[str, Any], raw_key: str, disp_key: str) -> Any:
    """Presence-based authoritative raw-key lookup: an explicit raw key (even None) NEVER falls back to display."""
    if raw_key in d:
        return d[raw_key]
    return d.get(disp_key)


_REQUIRED_STEP_FIELDS: tuple[str, ...] = (
    "saved_activations_planned_mb",
    "t_step_unfused_us",
    "t_step_fused_us",
    "total_hbm_unfused_mb",
    "total_hbm_fused_mb",
)
_BACKWARD_TIMINGS: tuple[str, ...] = (
    "t_bwd_fused_overlapped_us",
    "t_bwd_fused_serial_us",
    "t_bwd_dx_critical_us",
    "t_bwd_dw_parallel_us",
)
_OPTIONAL_STEP_FIELDS: tuple[str, ...] = (
    "saved_activations_unfused_mb",
    "saved_activations_store_all_mb",
    *_BACKWARD_TIMINGS,
)


def _is_valid_training_step_summary(ts_raw: Any) -> bool:
    """Decode required fields, preserving explicit raw nulls and optional pairs."""
    if not isinstance(ts_raw, dict) or not isinstance(ts_raw.get("memory_budget_exceeded"), bool):
        return False
    for key in _REQUIRED_STEP_FIELDS:
        raw: str = key + "_raw"
        if _opt_finite_nonneg(_raw_first(ts_raw, raw, key)) is None or not _raw_disp_pair_consistent(ts_raw, raw, key):
            return False
    return all(_raw_disp_pair_consistent(ts_raw, key + "_raw", key) for key in _OPTIONAL_STEP_FIELDS)


def _has_entries(value: object) -> bool:
    return isinstance(value, list) and len(value) > 0


def _infer_blueprint_has_work_standalone(bp_raw: dict[str, Any]) -> bool:
    """Infer whether a standalone Blueprint (no external DAG) must prove non-empty op coverage."""
    n_ops_u = bp_raw.get("n_ops_unfused")
    explicit_zero_ops = isinstance(n_ops_u, int) and not isinstance(n_ops_u, bool) and n_ops_u == 0
    if (
        (isinstance(n_ops_u, int) and not isinstance(n_ops_u, bool) and n_ops_u > 0)
        or _has_entries(bp_raw.get("kernels"))
        or _has_entries(bp_raw.get("backward_kernels"))
        or _has_entries(bp_raw.get("eval_cached_subgraphs"))
    ):
        return True
    for ck in (
        "T_unfused_est_us_raw",
        "T_unfused_est_us",
        "T_fused_est_us_raw",
        "T_fused_est_us",
        "HBM_unfused_MB_raw",
        "HBM_unfused_MB",
        "HBM_fused_MB_raw",
        "HBM_fused_MB",
    ):
        cv = _opt_finite_nonneg(bp_raw.get(ck))
        if cv is not None and cv > 0.0:
            return True
    tsum_i = bp_raw.get("training_step_summary")
    if isinstance(tsum_i, dict):
        for tk in (
            "t_step_unfused_us_raw",
            "t_step_unfused_us",
            "t_step_fused_us_raw",
            "t_step_fused_us",
            "t_bwd_fused_overlapped_us_raw",
            "t_bwd_fused_overlapped_us",
            "t_bwd_fused_serial_us_raw",
            "t_bwd_fused_serial_us",
            "t_bwd_dx_critical_us_raw",
            "t_bwd_dx_critical_us",
            "t_bwd_dw_parallel_us_raw",
            "t_bwd_dw_parallel_us",
            "total_hbm_unfused_mb_raw",
            "total_hbm_unfused_mb",
            "total_hbm_fused_mb_raw",
            "total_hbm_fused_mb",
        ):
            tv = _opt_finite_nonneg(tsum_i.get(tk))
            if tv is not None and tv > 0.0:
                return True
    # Without an external DAG, missing `n_ops_unfused` NEVER defaults to empty/zero-work (requires explicit `n_ops_unfused=0` with zero cost/cache)!
    return not explicit_zero_ops


_FWD_BP_PHASES = frozenset({"fwd", "forward", "eval", "inference", "forward_eval", "forward_train"})
_TRAIN_BP_PHASES = frozenset({"fwd_bwd", "train", "training", "train_store", "train_fwd_bwd", "eval_mode_fwd_bwd"})
_EVAL_IMPLIED_BP_PHASES = frozenset({"eval", "inference", "forward_eval", "eval_mode_fwd_bwd"})
_TRAIN_IMPLIED_BP_PHASES = frozenset({"forward_train", "train_fwd_bwd"})


def _infer_blueprint_scope(bp_raw: dict[str, Any]) -> tuple[bool, bool]:
    """Single canonical phase -> (include_backward, eval_mode) resolver shared by optimizer & HTML reports."""
    tsum = bp_raw.get("training_step_summary")
    phase_low = str(bp_raw.get("phase") or "").strip().lower()
    inferred_bwd = bool(
        isinstance(tsum, dict) or _has_entries(bp_raw.get("backward_kernels")) or phase_low in _TRAIN_BP_PHASES
    )
    if isinstance(bp_raw.get("eval_mode"), bool):
        inferred_eval = bool(bp_raw["eval_mode"])
    elif phase_low in _EVAL_IMPLIED_BP_PHASES:
        inferred_eval = True
    elif phase_low in _TRAIN_IMPLIED_BP_PHASES:
        inferred_eval = False
    else:
        inferred_eval = not inferred_bwd
    return inferred_bwd, inferred_eval


def budget_facts(
    bp_raw: Any,
    ts_raw: Any,
    caller_budget_mb: float | None = None,
    include_backward: bool | None = None,
) -> assessment.BudgetFacts:
    """Read the three legacy budget locations once; keep malformed claims explicit."""
    bp: dict[str, Any] = bp_raw if isinstance(bp_raw, dict) else {}
    ts: dict[str, Any] = ts_raw if isinstance(ts_raw, dict) else {}
    facts: assessment.BudgetFacts = assessment.BudgetFacts()
    facts.caller_mb = caller_budget_mb
    facts.forward_only = include_backward is False
    facts.step_present = ts_raw is not None
    facts.step_complete = _is_valid_training_step_summary(ts)
    facts.flagged_exceeded = ts.get("memory_budget_exceeded") is True
    facts.planned_mb = _opt_finite_nonneg(
        _raw_first(ts, "saved_activations_planned_mb_raw", "saved_activations_planned_mb")
    )
    facts.baseline_mb = _extract_primary_baseline_act_mb(ts)
    facts.blueprint_mb = _opt_finite_nonneg(bp.get("memory_budget_mb"))
    facts.upstream_mb = _opt_finite_nonneg(bp.get("upstream_memory_budget_mb"))
    facts.training_mb = _opt_finite_nonneg(ts.get("memory_budget_mb"))
    facts.upstream_budget_present = (
        bp.get("memory_budget_mb") is not None or bp.get("upstream_memory_budget_mb") is not None
    )
    facts.invalid_upstream = (
        bp.get("upstream_budget_inconsistent") is True
        or (bp.get("memory_budget_mb") is not None and facts.blueprint_mb is None)
        or (bp.get("upstream_memory_budget_mb") is not None and facts.upstream_mb is None)
        or (ts.get("memory_budget_mb") is not None and facts.training_mb is None)
    )
    return facts


def _validate_kernel_lat_entry(kd: dict[str, Any], idx_l: int, prefix: str, errors: list[str]) -> float | None:
    """Read an individual historical record with the same decoder as a complete ledger."""
    value, diagnostics = op_coverage.kernel_latency(kd, idx_l, prefix)
    errors.extend(diagnostics)
    return value
