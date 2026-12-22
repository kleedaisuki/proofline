"""Revalidate candidate claims against the actual manifest and model bounds."""

from __future__ import annotations

import math
from typing import Any

from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.compiler.plans.constraints import (
    _audit_blueprint_budgets,
    _audit_upstream_bp_speedup_decls,
    _infer_blueprint_has_work_standalone,
    _infer_blueprint_scope,
    _is_bounds_consistent,
    _is_valid_training_step_summary,
    _matches_serialized_ratio,
    _megakernel_raw_feas_ok,
    _raw_first,
    _strict_opt_bool,
)
from proofline.compiler.plans.manifest import _validate_blueprint_completeness


def evaluate_megakernel_certification(mk_raw: Any) -> dict[str, Any]:
    """Single canonical Megakernel certification & bounds verifier shared by optimizer CLI and HTML reports."""
    if not isinstance(mk_raw, dict) or mk_raw.get("applicable") is not True:
        return {
            "applicable": False,
            "certified": False,
            "feasible": False,
            "bounds_consistent": False,
            "seq_bounds_consistent": False,
            "speedup_vs_seq_graph_x": None,
            "t_seq_graph_us": None,
            "t_megakernel_est_us": None,
            "t_abs_floor_us": None,
        }
    mk_n_st = mk_raw.get("n_stages")
    stages_ok = isinstance(mk_n_st, int) and not isinstance(mk_n_st, bool) and mk_n_st >= 2
    mk_t_v = _opt_finite_nonneg(_raw_first(mk_raw, "t_megakernel_est_us_raw", "t_megakernel_est_us"))
    mk_seq_v = _opt_finite_nonneg(_raw_first(mk_raw, "t_seq_graph_us_raw", "t_seq_graph_us"))
    mk_fl_v = _opt_finite_nonneg(_raw_first(mk_raw, "t_abs_floor_us_raw", "t_abs_floor_us"))
    # Require explicit work evidence for all-zero records; any positive metric implies non-zero work
    any_pos_mk = bool(
        (mk_fl_v is not None and mk_fl_v > 0.0)
        or (mk_seq_v is not None and mk_seq_v > 0.0)
        or (mk_t_v is not None and mk_t_v > 0.0)
    )
    explicit_work = mk_raw.get("has_nonzero_work")
    if isinstance(explicit_work, bool):
        has_work_mk = bool(explicit_work or any_pos_mk)
        work_evidence_ok = True
    else:
        has_work_mk = any_pos_mk
        work_evidence_ok = any_pos_mk
    recheck_bounds_ok = bool(
        stages_ok
        and work_evidence_ok
        and mk_t_v is not None
        and mk_fl_v is not None
        and _is_bounds_consistent(mk_t_v, mk_fl_v, has_work=has_work_mk)
    )
    recheck_seq_bounds_ok = bool(
        stages_ok
        and work_evidence_ok
        and mk_seq_v is not None
        and mk_fl_v is not None
        and _is_bounds_consistent(mk_seq_v, mk_fl_v, has_work=has_work_mk)
    )
    ratio_elig = bool(mk_t_v is not None and mk_seq_v is not None and mk_t_v > 0.0 and mk_seq_v > 0.0)
    recomp_sp: float | None = None
    if ratio_elig and mk_t_v is not None and mk_seq_v is not None:
        _r_sp = mk_seq_v / mk_t_v
        if math.isfinite(_r_sp) and _r_sp > 0.0:
            recomp_sp = _r_sp

    c_feas = mk_raw.get("certified_megakernel_feasible")
    c_bnds = mk_raw.get("certified_bounds_consistent")
    c_seq = mk_raw.get("certified_seq_bounds_consistent")
    has_full_cert = isinstance(c_feas, bool) and isinstance(c_bnds, bool) and isinstance(c_seq, bool)

    if has_full_cert:
        bounds_ok = bool(c_bnds is True and recheck_bounds_ok)
        seq_bounds_ok = bool(c_seq is True and recheck_seq_bounds_ok)
        # Share raw feasibility predicate with optimizer P4
        raw_feas_ok = _megakernel_raw_feas_ok(mk_raw, has_full_cert=True)
        feasible = bool(c_feas is True and raw_feas_ok and bounds_ok)
        certified = feasible
        has_raw_sp_key = "certified_speedup_vs_seq_graph_x_raw" in mk_raw
        has_sp_key = "certified_speedup_vs_seq_graph_x" in mk_raw
        sp_mismatch = False
        # Audit legacy `est_speedup_vs_seq_graph_x` independently alongside certified keys
        if "est_speedup_vs_seq_graph_x" in mk_raw and mk_raw.get("est_speedup_vs_seq_graph_x") is not None:
            leg_sp_v = _opt_finite_nonneg(mk_raw.get("est_speedup_vs_seq_graph_x"))
            if (
                leg_sp_v is None
                or recomp_sp is None
                or not _matches_serialized_ratio(leg_sp_v, recomp_sp, is_raw=False, digits=2)
            ):
                sp_mismatch = True
        if has_raw_sp_key or has_sp_key:
            raw_sp_val = mk_raw.get("certified_speedup_vs_seq_graph_x_raw") if has_raw_sp_key else None
            disp_sp_val = mk_raw.get("certified_speedup_vs_seq_graph_x") if has_sp_key else None
            # Unify withheld semantics across verifier and optimizer: ANY explicit None key withholds speedup
            sp_withheld = bool((has_raw_sp_key and raw_sp_val is None) or (has_sp_key and disp_sp_val is None))
            any_decl_sp = False
            if raw_sp_val is not None:
                any_decl_sp = True
                sp_rv = _opt_finite_nonneg(raw_sp_val)
                if (
                    sp_rv is None
                    or recomp_sp is None
                    or not _matches_serialized_ratio(sp_rv, recomp_sp, is_raw=True, digits=3)
                ):
                    sp_mismatch = True
            if disp_sp_val is not None:
                any_decl_sp = True
                sp_dv = _opt_finite_nonneg(disp_sp_val)
                if (
                    sp_dv is None
                    or recomp_sp is None
                    or not _matches_serialized_ratio(sp_dv, recomp_sp, is_raw=False, digits=3)
                ):
                    sp_mismatch = True
            if sp_mismatch:
                certified = False
                feasible = False
                speedup_x: float | None = None
            elif sp_withheld or not any_decl_sp:
                speedup_x = None
            else:
                speedup_x = recomp_sp if (certified and seq_bounds_ok) else None
        elif sp_mismatch:
            certified = False
            feasible = False
            speedup_x = None
        else:
            speedup_x = recomp_sp if (certified and seq_bounds_ok and recomp_sp is not None) else None
    else:
        # Legacy or incomplete/partial certification record: NEVER promote to certified and NEVER fall back to raw speedup
        certified = False
        explicit_reject = (c_feas is False) or (c_bnds is False)
        bounds_ok = (not explicit_reject) and recheck_bounds_ok
        seq_bounds_ok = (c_seq is not False) and recheck_seq_bounds_ok
        feasible = bool((not explicit_reject) and _megakernel_raw_feas_ok(mk_raw, has_full_cert=False) and bounds_ok)
        speedup_x = None

    return {
        "applicable": True,
        "certified": certified,
        "feasible": feasible,
        "bounds_consistent": bounds_ok,
        "seq_bounds_consistent": seq_bounds_ok,
        "speedup_vs_seq_graph_x": speedup_x,
        "t_seq_graph_us": mk_seq_v,
        "t_megakernel_est_us": mk_t_v,
        "t_abs_floor_us": mk_fl_v,
    }


def evaluate_blueprint_step_certification(
    bp_raw: Any,
    val_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Single canonical Blueprint forward & training-step certification/budget gate shared by optimizer & HTML reports."""
    if not isinstance(bp_raw, dict):
        return {
            "whole_plan_feasible": False,
            "certified": False,
            "fwd_speedup_x": None,
            "fwd_certified": False,
            "step_speedup_x": None,
            "step_certified": False,
            "hbm_reduction_x": None,
            "hbm_reduction_verified": False,
            "budget_ok": False,
            "candidate_budget_ok": False,
            "baseline_budget_ok": False,
            "budget_status": "invalid",
            "fwd_bounds_consistent": False,
            "fwd_speedup_withheld": False,
            "fwd_speedup_conflict": False,
            "step_speedup_withheld": False,
            "step_speedup_conflict": False,
        }
    auto_bwd, auto_eval = _infer_blueprint_scope(bp_raw)
    inferred_bwd = (
        bool(val_info["include_backward"])
        if (isinstance(val_info, dict) and isinstance(val_info.get("include_backward"), bool))
        else auto_bwd
    )
    inferred_eval = (
        bool(val_info["eval_mode"])
        if (isinstance(val_info, dict) and isinstance(val_info.get("eval_mode"), bool))
        else auto_eval
    )
    req_ids_ext = (
        set(val_info["verified_required_op_ids"])
        if (isinstance(val_info, dict) and isinstance(val_info.get("verified_required_op_ids"), list))
        else None
    )
    all_ids_ext = (
        set(val_info["verified_all_op_ids"])
        if (isinstance(val_info, dict) and isinstance(val_info.get("verified_all_op_ids"), list))
        else None
    )
    has_work_bp = bool(
        _infer_blueprint_has_work_standalone(bp_raw)
        or (req_ids_ext is not None and len(req_ids_ext) > 0)
        or (all_ids_ext is not None and len(all_ids_ext) > 0)
    )
    # ALWAYS re-validate live mutable `bp_raw` (preserving verified eval_mode & DAG op-id identity)
    live_val_info = _validate_blueprint_completeness(
        bp_raw,
        include_backward=inferred_bwd,
        raw_dag_has_work=has_work_bp,
        eval_mode=inferred_eval,
        required_dag_op_ids=req_ids_ext,
        all_dag_op_ids=all_ids_ext,
    )
    whole_feas = bool(
        live_val_info.get("whole_plan_feasible")
        and (val_info is None or (isinstance(val_info, dict) and bool(val_info.get("whole_plan_feasible"))))
    )

    # Audit ALL budgets (top-level, upstream_memory_budget_mb, AND training_step_summary) uniformly!
    tsum = bp_raw.get("training_step_summary")
    ts_complete = _is_valid_training_step_summary(tsum)
    bud_audit = _audit_blueprint_budgets(bp_raw, tsum, caller_budget_mb=None, include_backward=inferred_bwd)
    candidate_budget_ok = bool(bud_audit["candidate_budget_ok"])
    baseline_budget_ok = bool(bud_audit["baseline_budget_ok"])
    budget_status = str(bud_audit["budget_status"])

    # Extract required candidate costs BEFORE overall certification (enforces fwd_bounds_consistent in BOTH forward & training scopes)
    tf_u = _opt_finite_nonneg(_raw_first(bp_raw, "T_unfused_est_us_raw", "T_unfused_est_us"))
    tf_f = _opt_finite_nonneg(_raw_first(bp_raw, "T_fused_est_us_raw", "T_fused_est_us"))
    hbm_u = _opt_finite_nonneg(_raw_first(bp_raw, "HBM_unfused_MB_raw", "HBM_unfused_MB"))
    hbm_f = _opt_finite_nonneg(_raw_first(bp_raw, "HBM_fused_MB_raw", "HBM_fused_MB"))
    fwd_b_valid, fwd_b_val = _strict_opt_bool(bp_raw, "fwd_bounds_consistent")
    fwd_bounds_ok = bool(fwd_b_valid and (fwd_b_val is not False))

    ts_u_check: float | None = None
    ts_f_check: float | None = None
    if isinstance(tsum, dict) and ts_complete:
        ts_u_check = _opt_finite_nonneg(_raw_first(tsum, "t_step_unfused_us_raw", "t_step_unfused_us"))
        ts_f_check = _opt_finite_nonneg(_raw_first(tsum, "t_step_fused_us_raw", "t_step_fused_us"))
    has_unfused_t_decl = ("T_unfused_est_us_raw" in bp_raw and bp_raw.get("T_unfused_est_us_raw") is not None) or (
        "T_unfused_est_us" in bp_raw and bp_raw.get("T_unfused_est_us") is not None
    )
    has_unfused_hbm_decl = ("HBM_unfused_MB_raw" in bp_raw and bp_raw.get("HBM_unfused_MB_raw") is not None) or (
        "HBM_unfused_MB" in bp_raw and bp_raw.get("HBM_unfused_MB") is not None
    )
    fwd_unfused_t_ok = (not has_unfused_t_decl) or (tf_u is not None and ((not has_work_bp) or tf_u > 0.0))
    fwd_unfused_hbm_ok = (not has_unfused_hbm_decl) or (hbm_u is not None)
    if inferred_bwd:
        scope_cost_ok = bool(
            fwd_bounds_ok
            and fwd_unfused_t_ok
            and fwd_unfused_hbm_ok
            and ts_complete
            and ts_u_check is not None
            and ts_f_check is not None
            and tf_f is not None
            and hbm_f is not None
            and ((ts_u_check > 0.0 and ts_f_check > 0.0 and tf_f > 0.0) if has_work_bp else True)
        )
    else:
        scope_cost_ok = bool(
            fwd_bounds_ok
            and fwd_unfused_t_ok
            and fwd_unfused_hbm_ok
            and tf_f is not None
            and hbm_f is not None
            and (tf_f > 0.0 if has_work_bp else True)
        )

    # Candidate budget failure, missing/zero scope cost, or fwd_bounds_consistent=False/non-bool revokes overall certification!
    bp_cert = bool(
        whole_feas
        and candidate_budget_ok
        and scope_cost_ok
        and bp_raw.get("certified_feasible") is True
        and bp_raw.get("bounds_consistent") is True
    )

    # Recompute ratios and audit ALL upstream certified_* + legacy est_* speedup declarations via SINGLE shared auditor
    recomp_fwd: float | None = None
    if tf_u is not None and tf_f is not None and tf_u > 0.0 and tf_f > 0.0:
        _rf = tf_u / tf_f
        if math.isfinite(_rf) and _rf > 0.0:
            recomp_fwd = _rf

    recomp_step: float | None = None
    if (
        isinstance(tsum, dict)
        and ts_complete
        and ts_u_check is not None
        and ts_f_check is not None
        and ts_u_check > 0.0
        and ts_f_check > 0.0
    ):
        _rs = ts_u_check / ts_f_check
        if math.isfinite(_rs) and _rs > 0.0:
            recomp_step = _rs

    up_fwd_sp_ok, up_fwd_sp_withheld, up_step_sp_ok, up_step_sp_withheld = _audit_upstream_bp_speedup_decls(
        bp_raw, tsum if isinstance(tsum, dict) else None, recomp_fwd, recomp_step
    )

    fwd_sp_out: float | None = None
    fwd_cert = False
    if whole_feas and fwd_bounds_ok and recomp_fwd is not None and up_fwd_sp_ok and not up_fwd_sp_withheld:
        fwd_sp_out = recomp_fwd
        fwd_cert = bp_cert

    # Recompute & verify HBM reduction ratio
    recomp_hbm: float | None = None
    if hbm_u is not None and hbm_f is not None and hbm_u > 0.0 and hbm_f > 0.0:
        _rh = hbm_u / hbm_f
        if math.isfinite(_rh) and _rh > 0.0:
            recomp_hbm = _rh
    hbm_red_out: float | None = None
    hbm_red_verified = False
    if whole_feas and recomp_hbm is not None:
        decl_hbm = bp_raw.get("HBM_reduction_x")
        if decl_hbm is None:
            hbm_red_out = recomp_hbm
            hbm_red_verified = bp_cert
        else:
            dh_v = _opt_finite_nonneg(decl_hbm)
            if dh_v is not None and _matches_serialized_ratio(dh_v, recomp_hbm, is_raw=False, digits=2):
                hbm_red_out = recomp_hbm
                hbm_red_verified = bp_cert

    # Training-step speedup: uses the SAME shared declaration auditor
    step_sp_out: float | None = None
    step_cert = False
    budget_ok = bool(candidate_budget_ok and baseline_budget_ok)
    if (
        isinstance(tsum, dict)
        and ts_complete
        and whole_feas
        and budget_ok
        and recomp_step is not None
        and up_step_sp_ok
        and not up_step_sp_withheld
    ):
        step_sp_out = recomp_step
        step_cert = bp_cert

    return {
        "whole_plan_feasible": whole_feas,
        "certified": bp_cert,
        "fwd_speedup_x": fwd_sp_out,
        "fwd_certified": fwd_cert,
        "step_speedup_x": step_sp_out,
        "step_certified": step_cert,
        "hbm_reduction_x": hbm_red_out,
        "hbm_reduction_verified": hbm_red_verified,
        "budget_ok": budget_ok,
        "candidate_budget_ok": candidate_budget_ok,
        "baseline_budget_ok": baseline_budget_ok,
        "budget_status": budget_status,
        "fwd_bounds_consistent": fwd_bounds_ok,
        "fwd_speedup_withheld": up_fwd_sp_withheld,
        "fwd_speedup_conflict": not up_fwd_sp_ok,
        "step_speedup_withheld": up_step_sp_withheld,
        "step_speedup_conflict": not up_step_sp_ok,
    }
