"""Numerical agreement of exact and display values, memory budgets and training scopes."""

from __future__ import annotations

import math
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from typing import Any


def _require_finite_nonneg(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Invalid non-numeric cost '{name}': {val!r}")
    try:
        f = float(val)
    except OverflowError as exc:
        raise ValueError(f"Overflow converting cost '{name}': {val!r}") from exc
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"Invalid non-finite or negative cost '{name}': {val!r}")
    return f


from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg


def _round_preserve_pos(val: float, nd: int = 3) -> float:
    """Round finite float for display without collapsing strictly positive values (< 0.5*10^-nd) to 0.0."""
    r = round(val, nd)
    if val > 0.0 and r == 0.0:
        return val
    return r


def _is_bounds_consistent(val_us: Any, floor_us: Any, *, has_work: bool = False) -> bool:
    """Check physical lower-bound consistency using relative tolerance, finiteness, and zero-latency prohibition."""
    v = _opt_finite_nonneg(val_us)
    f = _opt_finite_nonneg(floor_us)
    if v is None or f is None:
        return False
    if (f > 0.0 or has_work) and v <= 0.0:
        return False
    tol = min(1e-3, 1e-3 * f)
    return (v + tol) >= f


_EXACT_RATIO_DEC_CTX = Context(prec=1200, rounding=ROUND_HALF_EVEN, Emin=-999999999, Emax=999999999)


def _matches_serialized_ratio(
    declared: float,
    recomputed: float,
    *,
    is_raw: bool,
    digits: int = 3,
) -> bool:
    """Verify declared speedup/reduction ratio matches exact recomputed ratio to specified display precision."""
    if not (math.isfinite(declared) and math.isfinite(recomputed) and declared > 0.0 and recomputed > 0.0):
        return False
    if is_raw:
        # Cap tolerance cleanly below 1% for subnormals (so 5x vs 1x subnormal cannot pass 4*ulp)
        tol_raw = min(0.01 * recomputed, max(1e-6 * recomputed, 4.0 * math.ulp(float(recomputed))))
        return abs(declared - recomputed) <= tol_raw
    with localcontext(_EXACT_RATIO_DEC_CTX):
        d_decl = Decimal.from_float(float(declared))
        d_recomp = Decimal.from_float(float(recomputed))
        ulp_dec = Decimal.from_float(max(math.ulp(float(recomputed)), math.ulp(float(declared))))
        if round(recomputed, digits) > 0.0:
            # Verify declared matches true rounded representation (ROUND_HALF_EVEN or ROUND_HALF_UP within 2*ulp; rejects near-zero 1e-20)
            q_step = Decimal((0, (1,), -digits))
            r_even = float(d_recomp.quantize(q_step, rounding=ROUND_HALF_EVEN))
            from decimal import ROUND_HALF_UP

            r_up = float(d_recomp.quantize(q_step, rounding=ROUND_HALF_UP))
            r_py = round(float(recomputed), digits)
            for cand_disp in (r_even, r_up, r_py):
                d_c = Decimal.from_float(float(cand_disp))
                c_ulp = Decimal.from_float(math.ulp(float(cand_disp)))
                if abs(d_decl - d_c) <= Decimal(2) * max(c_ulp, ulp_dec):
                    return True
            return False
        expected_disp = _round_preserve_pos(recomputed, digits)
        d_exp = Decimal.from_float(float(expected_disp))
        exp_ulp = Decimal.from_float(math.ulp(float(expected_disp)))
        sig_half_step = Decimal("0.5") * (Decimal(10) ** (d_recomp.adjusted() - digits + 1))
        if abs(d_decl - d_recomp) > Decimal("0.01") * d_recomp:
            return False
        return abs(d_decl - d_exp) <= Decimal(2) * exp_ulp or abs(d_decl - d_recomp) <= (
            sig_half_step + Decimal(2) * ulp_dec
        )


def _strict_opt_bool(d: dict[str, Any], key: str) -> tuple[bool, bool | None]:
    """Validate optional boolean flag strictly: absent/None -> (True, None); bool -> (True, val); non-bool -> (False, None)."""
    if key not in d or d[key] is None:
        return True, None
    v = d[key]
    if isinstance(v, bool):
        return True, v
    return False, None


def _megakernel_raw_feas_ok(mk_raw: dict[str, Any], *, has_full_cert: bool) -> bool:
    """Single shared raw feasibility predicate across optimizer P4 and standalone Megakernel verifier."""
    if has_full_cert:
        return ("megakernel_feasible" not in mk_raw) or (mk_raw.get("megakernel_feasible") is True)
    return mk_raw.get("megakernel_feasible") is True


def _raw_disp_pair_consistent(d: dict[str, Any], rk: str, dk: str) -> bool:
    if rk in d and d[rk] is not None and dk in d and d[dk] is not None:
        rv = _opt_finite_nonneg(d[rk])
        dv = _opt_finite_nonneg(d[dk])
        if rv is None or dv is None:
            return False
        if (rv == 0.0) != (dv == 0.0) or abs(rv - dv) > max(0.015, 1e-3 * max(rv, dv)):
            return False
    return True


def _extract_primary_baseline_act_mb(ts_raw: dict[str, Any]) -> float | None:
    """Extract baseline activation memory without letting ANY present primary key (even None) fall back to store_all."""
    has_raw_key = "saved_activations_unfused_mb_raw" in ts_raw
    has_disp_key = "saved_activations_unfused_mb" in ts_raw
    if has_raw_key or has_disp_key:
        if has_raw_key:
            rv = _opt_finite_nonneg(ts_raw["saved_activations_unfused_mb_raw"])
            if rv is None:
                return None
            if has_disp_key and not _raw_disp_pair_consistent(
                ts_raw, "saved_activations_unfused_mb_raw", "saved_activations_unfused_mb"
            ):
                return None
            return rv
        return _opt_finite_nonneg(ts_raw["saved_activations_unfused_mb"])
    has_sa_raw_key = "saved_activations_store_all_mb_raw" in ts_raw
    has_sa_disp_key = "saved_activations_store_all_mb" in ts_raw
    if has_sa_raw_key or has_sa_disp_key:
        if has_sa_raw_key:
            rv = _opt_finite_nonneg(ts_raw["saved_activations_store_all_mb_raw"])
            if rv is None:
                return None
            if has_sa_disp_key and not _raw_disp_pair_consistent(
                ts_raw, "saved_activations_store_all_mb_raw", "saved_activations_store_all_mb"
            ):
                return None
            return rv
        return _opt_finite_nonneg(ts_raw["saved_activations_store_all_mb"])
    return None


def _audit_upstream_bp_speedup_decls(
    bp_raw_d: dict[str, Any],
    ts_raw_d: dict[str, Any] | None,
    recomp_fwd_bp: float | None,
    recomp_step_bp: float | None,
) -> tuple[bool, bool, bool, bool]:
    """Audit ALL upstream forward & step speedup declarations independently (certified_* AND legacy est_*).

    Returns `(fwd_ok, fwd_withheld, step_ok, step_withheld)`.
    """
    up_fwd_sp_ok = True
    up_fwd_sp_withheld = False
    for fk_nm, is_raw_fk in (("certified_fwd_speedup_x_raw", True), ("certified_fwd_speedup_x", False)):
        if fk_nm in bp_raw_d:
            fv_up = bp_raw_d.get(fk_nm)
            if fv_up is None:
                up_fwd_sp_withheld = True
            else:
                fv_num = _opt_finite_nonneg(fv_up)
                if (
                    fv_num is None
                    or recomp_fwd_bp is None
                    or not _matches_serialized_ratio(fv_num, recomp_fwd_bp, is_raw=is_raw_fk, digits=3)
                ):
                    up_fwd_sp_ok = False
    # Independently audit legacy `est_speedup_x` even when `certified_*` keys exist (NEVER `elif`!)
    if "est_speedup_x" in bp_raw_d and bp_raw_d.get("est_speedup_x") is not None:
        leg_fv = _opt_finite_nonneg(bp_raw_d.get("est_speedup_x"))
        if (
            leg_fv is None
            or recomp_fwd_bp is None
            or not _matches_serialized_ratio(leg_fv, recomp_fwd_bp, is_raw=False, digits=2)
        ):
            up_fwd_sp_ok = False

    up_step_sp_ok = True
    up_step_sp_withheld = False
    ts_d = ts_raw_d if isinstance(ts_raw_d, dict) else {}
    for src_sd in (bp_raw_d, ts_d):
        for sk_nm, is_raw_sk in (("certified_step_speedup_x_raw", True), ("certified_step_speedup_x", False)):
            if sk_nm in src_sd:
                sv_up = src_sd.get(sk_nm)
                if sv_up is None:
                    up_step_sp_withheld = True
                else:
                    sv_num = _opt_finite_nonneg(sv_up)
                    if (
                        sv_num is None
                        or recomp_step_bp is None
                        or not _matches_serialized_ratio(sv_num, recomp_step_bp, is_raw=is_raw_sk, digits=3)
                    ):
                        up_step_sp_ok = False
        # Independently audit legacy `est_step_speedup_x` even when `certified_*` keys exist (NEVER `elif`!)
        if "est_step_speedup_x" in src_sd and src_sd.get("est_step_speedup_x") is not None:
            leg_sv = _opt_finite_nonneg(src_sd.get("est_step_speedup_x"))
            if (
                leg_sv is None
                or recomp_step_bp is None
                or not _matches_serialized_ratio(leg_sv, recomp_step_bp, is_raw=False, digits=2)
            ):
                up_step_sp_ok = False

    return up_fwd_sp_ok, up_fwd_sp_withheld, up_step_sp_ok, up_step_sp_withheld


def _budget_tol_mb(bud_mb: float) -> float:
    """Scale activation-budget tolerance with budget magnitude so tiny budgets cannot pass 500x over-budget."""
    return min(1e-9, 1e-6 * max(0.0, bud_mb))


def _raw_first(d: dict[str, Any], raw_key: str, disp_key: str) -> Any:
    """Presence-based authoritative raw-key lookup: an explicit raw key (even None) NEVER falls back to display."""
    if raw_key in d:
        return d[raw_key]
    return d.get(disp_key)


def _is_valid_training_step_summary(ts_raw: Any) -> bool:
    """Single canonical training-step summary completeness check shared by optimizer and Blueprint verifier."""
    if not isinstance(ts_raw, dict) or not isinstance(ts_raw.get("memory_budget_exceeded"), bool):
        return False
    req_pairs = (
        ("saved_activations_planned_mb_raw", "saved_activations_planned_mb"),
        ("t_step_unfused_us_raw", "t_step_unfused_us"),
        ("t_step_fused_us_raw", "t_step_fused_us"),
        ("total_hbm_unfused_mb_raw", "total_hbm_unfused_mb"),
        ("total_hbm_fused_mb_raw", "total_hbm_fused_mb"),
    )
    for rk, dk in req_pairs:
        rv = _opt_finite_nonneg(_raw_first(ts_raw, rk, dk))
        if rv is None:
            return False
        if rk in ts_raw and ts_raw[rk] is not None and _opt_finite_nonneg(ts_raw[rk]) is None:
            return False
        if dk in ts_raw and ts_raw[dk] is not None:
            dv = _opt_finite_nonneg(ts_raw[dk])
            if dv is None:
                return False
            if rk in ts_raw and ts_raw[rk] is not None:
                if (rv == 0.0) != (dv == 0.0) or abs(rv - dv) > max(0.015, 1e-3 * max(rv, dv)):
                    return False
    for opt_rk, opt_dk in (
        ("saved_activations_unfused_mb_raw", "saved_activations_unfused_mb"),
        ("saved_activations_store_all_mb_raw", "saved_activations_store_all_mb"),
        ("t_bwd_fused_overlapped_us_raw", "t_bwd_fused_overlapped_us"),
        ("t_bwd_fused_serial_us_raw", "t_bwd_fused_serial_us"),
        ("t_bwd_dx_critical_us_raw", "t_bwd_dx_critical_us"),
        ("t_bwd_dw_parallel_us_raw", "t_bwd_dw_parallel_us"),
    ):
        if not _raw_disp_pair_consistent(ts_raw, opt_rk, opt_dk):
            return False
    return True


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


def _audit_blueprint_budgets(
    bp_raw: Any,
    ts_raw: Any,
    caller_budget_mb: float | None = None,
    *,
    include_backward: bool | None = None,
) -> dict[str, Any]:
    """Shared strict budget auditor across top-level, upstream_memory_budget_mb, training_step_summary, & caller budget."""
    budgets: list[tuple[str, float]] = []
    caller_bud_num: float | None = None
    if caller_budget_mb is not None:
        caller_bud_num = float(caller_budget_mb)
        budgets.append(("caller", caller_bud_num))

    up_bud_raw_val: Any = None
    up_bud_present = False
    pos_up_buds: list[float] = []
    if isinstance(bp_raw, dict):
        for b_key_top in ("memory_budget_mb", "upstream_memory_budget_mb"):
            if b_key_top in bp_raw and bp_raw[b_key_top] is not None:
                if not up_bud_present:
                    up_bud_raw_val = bp_raw[b_key_top]
                    up_bud_present = True
                _bv_top = _opt_finite_nonneg(bp_raw[b_key_top])
                if _bv_top is not None and _bv_top > 0.0:
                    pos_up_buds.append(_bv_top)
        if pos_up_buds:
            up_bud_raw_val = min(pos_up_buds)
    up_bud_invalid = False
    if isinstance(bp_raw, dict):
        if bp_raw.get("upstream_budget_inconsistent") is True:
            up_bud_invalid = True
        for b_key in ("memory_budget_mb", "upstream_memory_budget_mb"):
            if b_key in bp_raw and bp_raw[b_key] is not None:
                bv = _opt_finite_nonneg(bp_raw[b_key])
                if bv is None or bv <= 0.0:
                    up_bud_invalid = True
                else:
                    budgets.append((f"blueprint.{b_key}", bv))
    if isinstance(ts_raw, dict) and ("memory_budget_mb" in ts_raw) and (ts_raw["memory_budget_mb"] is not None):
        tsv = _opt_finite_nonneg(ts_raw["memory_budget_mb"])
        if tsv is None or tsv <= 0.0:
            up_bud_invalid = True
        else:
            budgets.append(("training_step_summary.memory_budget_mb", tsv))

    any_budget = len(budgets) > 0 or up_bud_invalid
    ts_ok = _is_valid_training_step_summary(ts_raw)
    if not isinstance(ts_raw, dict) or not ts_ok:
        if include_backward is False and ts_raw is None and not any_budget and not up_bud_invalid:
            return {
                "any_budget": False,
                "upstream_budget_present": False,
                "upstream_budget_raw": None,
                "upstream_budget_contradiction": False,
                "candidate_budget_ok": True,
                "baseline_budget_ok": True,
                "budget_status": "not_applicable",
            }
        if not any_budget:
            return {
                "any_budget": False,
                "upstream_budget_present": up_bud_present,
                "upstream_budget_raw": up_bud_raw_val if up_bud_present else None,
                "upstream_budget_contradiction": up_bud_invalid,
                "candidate_budget_ok": False,
                "baseline_budget_ok": False,
                "budget_status": "invalid_budget" if up_bud_invalid else "unknown",
            }
        return {
            "any_budget": True,
            "upstream_budget_present": up_bud_present,
            "upstream_budget_raw": up_bud_raw_val if up_bud_present else None,
            "upstream_budget_contradiction": up_bud_invalid,
            "candidate_budget_ok": False,
            "baseline_budget_ok": False,
            "budget_status": "invalid_budget" if up_bud_invalid else "unknown",
        }

    assert isinstance(ts_raw, dict)
    plan_mb = _opt_finite_nonneg(_raw_first(ts_raw, "saved_activations_planned_mb_raw", "saved_activations_planned_mb"))
    flag_exc = bool(ts_raw["memory_budget_exceeded"])
    if up_bud_invalid:
        return {
            "any_budget": True,
            "upstream_budget_present": up_bud_present,
            "upstream_budget_raw": up_bud_raw_val if up_bud_present else None,
            "upstream_budget_contradiction": True,
            "candidate_budget_ok": False,
            "baseline_budget_ok": False,
            "budget_status": "inconsistent_upstream_budget_report",
        }

    if not budgets:
        if flag_exc:
            return {
                "any_budget": False,
                "upstream_budget_present": up_bud_present,
                "upstream_budget_raw": up_bud_raw_val if up_bud_present else None,
                "upstream_budget_contradiction": True,
                "candidate_budget_ok": False,
                "baseline_budget_ok": False,
                "budget_status": "inconsistent_budget_report",
            }
        return {
            "any_budget": False,
            "upstream_budget_present": False,
            "upstream_budget_raw": None,
            "upstream_budget_contradiction": False,
            "candidate_budget_ok": True,
            "baseline_budget_ok": True,
            "budget_status": "not_applicable",
        }

    up_exceeded = any(plan_mb is None or plan_mb > b_v + _budget_tol_mb(b_v) for src, b_v in budgets if src != "caller")
    caller_exceeded = any(
        plan_mb is None or plan_mb > b_v + _budget_tol_mb(b_v) for src, b_v in budgets if src == "caller"
    )
    any_exceeded = up_exceeded or caller_exceeded
    up_contra = bool(up_exceeded and not flag_exc)
    if up_contra:
        cand_ok = False
        b_stat = "inconsistent_upstream_budget_report"
    elif caller_exceeded and not flag_exc:
        cand_ok = False
        b_stat = "inconsistent_budget_report"
    elif flag_exc or any_exceeded:
        cand_ok = False
        b_stat = "exceeded"
    else:
        cand_ok = True
        b_stat = "satisfied"

    base_mb = _extract_primary_baseline_act_mb(ts_raw)
    base_ok = bool(base_mb is not None and all(base_mb <= b_v + _budget_tol_mb(b_v) for _, b_v in budgets))
    return {
        "any_budget": True,
        "upstream_budget_present": up_bud_present,
        "upstream_budget_raw": up_bud_raw_val if up_bud_present else None,
        "upstream_budget_contradiction": up_contra,
        "candidate_budget_ok": cand_ok,
        "baseline_budget_ok": base_ok,
        "budget_status": b_stat,
    }


def _kernel_has_raw_lat(kd: dict[str, Any]) -> bool:
    return ("T_fused_us_raw" in kd and kd.get("T_fused_us_raw") is not None) or (
        "t_est_us_raw" in kd and kd.get("t_est_us_raw") is not None
    )


def _validate_kernel_lat_entry(kd: dict[str, Any], idx_l: int, prefix: str, errors: list[str]) -> float | None:
    """Validate optional per-kernel `T_fused_us*` and `t_est_us*` fields uniformly without permitting null raw with display."""
    parsed_entries: list[tuple[float, bool]] = []
    had_decl = False
    any_null_raw = False
    for rk, dk in (("T_fused_us_raw", "T_fused_us"), ("t_est_us_raw", "t_est_us")):
        has_r = rk in kd
        has_d = dk in kd and kd.get(dk) is not None
        if has_r or has_d:
            had_decl = True
        if has_r and kd[rk] is None:
            any_null_raw = True
            if has_d:
                errors.append(f"null_raw_with_display_{prefix}_kernel_latency[{idx_l}]")
                return None
            continue
        if has_r and kd[rk] is not None:
            rv = _opt_finite_nonneg(kd[rk])
            if rv is None:
                errors.append(f"invalid_{prefix}_kernel_latency_raw[{idx_l}]")
                return None
            if has_d:
                dv_chk = _opt_finite_nonneg(kd[dk])
                if dv_chk is None:
                    errors.append(f"invalid_{prefix}_kernel_latency[{idx_l}]")
                    return None
                if (rv == 0.0) != (dv_chk == 0.0) or abs(rv - dv_chk) > max(0.015, 1e-3 * max(rv, dv_chk)):
                    errors.append(f"conflicting_{prefix}_kernel_latency_raw_vs_display[{idx_l}]")
                    return None
            parsed_entries.append((rv, True))
        elif has_d:
            dv = _opt_finite_nonneg(kd[dk])
            if dv is None:
                errors.append(f"invalid_{prefix}_kernel_latency[{idx_l}]")
                return None
            parsed_entries.append((dv, False))
    if any_null_raw:
        errors.append(f"invalid_or_null_{prefix}_kernel_latency[{idx_l}]")
        return None
    if len(parsed_entries) == 2:
        (v1, is_r1), (v2, is_r2) = parsed_entries
        if is_r1 and is_r2:
            if v1 != v2:
                errors.append(f"conflicting_{prefix}_kernel_latency_raw[{idx_l}]")
                return None
        elif (v1 == 0.0) != (v2 == 0.0) or abs(v1 - v2) > max(0.015, 1e-3 * max(v1, v2)):
            errors.append(f"conflicting_{prefix}_kernel_latency[{idx_l}]")
            return None
    for val_e, is_r_e in parsed_entries:
        if is_r_e:
            return val_e
    if not parsed_entries:
        if had_decl:
            errors.append(f"invalid_or_null_{prefix}_kernel_latency[{idx_l}]")
        return None
    return parsed_entries[0][0]
