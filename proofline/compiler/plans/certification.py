"""Revalidate candidate claims against the actual manifest and model bounds."""

from __future__ import annotations

from typing import Any

from proofline._native import assessment
from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.compiler.plans.constraints import (
    _infer_blueprint_has_work_standalone,
    _infer_blueprint_scope,
    _raw_first,
    _strict_opt_bool,
    budget_facts,
    speedup_claims,
)
from proofline.compiler.plans.manifest import _validate_blueprint_completeness
from proofline.compiler.plans.persistent import evaluate_megakernel_certification

__all__ = ["evaluate_blueprint_step_certification", "evaluate_megakernel_certification"]


def read_blueprint_claims(
    bp: dict[str, Any],
    *,
    include_backward: bool,
    has_work: bool,
    whole_plan_feasible: bool,
) -> assessment.BlueprintClaims:
    """Project manifest and raw observables to an owned native snapshot."""
    step: Any = bp.get("training_step_summary")
    ts: dict[str, Any] = step if isinstance(step, dict) else {}
    claims: assessment.BlueprintClaims = assessment.BlueprintClaims()
    claims.whole_plan_feasible = whole_plan_feasible
    claims.has_work = has_work
    claims.include_backward = include_backward
    claims.certified_feasible = bp.get("certified_feasible") is True
    claims.bounds_consistent = bp.get("bounds_consistent") is True
    valid, flag = _strict_opt_bool(bp, "fwd_bounds_consistent")
    claims.fwd_bounds_consistent = valid and flag is not False
    claims.unfused_time_declared = bp.get("T_unfused_est_us_raw") is not None or bp.get("T_unfused_est_us") is not None
    claims.unfused_hbm_declared = bp.get("HBM_unfused_MB_raw") is not None or bp.get("HBM_unfused_MB") is not None
    claims.unfused_us = _opt_finite_nonneg(_raw_first(bp, "T_unfused_est_us_raw", "T_unfused_est_us"))
    claims.fused_us = _opt_finite_nonneg(_raw_first(bp, "T_fused_est_us_raw", "T_fused_est_us"))
    claims.unfused_mb = _opt_finite_nonneg(_raw_first(bp, "HBM_unfused_MB_raw", "HBM_unfused_MB"))
    claims.fused_mb = _opt_finite_nonneg(_raw_first(bp, "HBM_fused_MB_raw", "HBM_fused_MB"))
    claims.step_unfused_us = _opt_finite_nonneg(_raw_first(ts, "t_step_unfused_us_raw", "t_step_unfused_us"))
    claims.step_fused_us = _opt_finite_nonneg(_raw_first(ts, "t_step_fused_us_raw", "t_step_fused_us"))
    if bp.get("HBM_reduction_x") is not None:
        # A malformed declaration must remain distinct from an absent ratio.
        claims.hbm_reduction_x = _opt_finite_nonneg(bp["HBM_reduction_x"]) or 0.0
    claims.budget = budget_facts(bp, step, include_backward=include_backward)
    claims.forward, claims.step = speedup_claims(bp, ts)
    return claims


def verify_manifest_scope(
    bp_raw: dict[str, Any],
    val_info: dict[str, Any] | None = None,
) -> tuple[bool, bool, bool]:
    """Read the coverage and work scope of the record visible to a standalone consumer."""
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

    return inferred_bwd, has_work_bp, whole_feas


def blueprint_claims(
    bp_raw: dict[str, Any],
    val_info: dict[str, Any] | None = None,
) -> assessment.BlueprintClaims:
    inferred_bwd, has_work_bp, whole_feas = verify_manifest_scope(bp_raw, val_info)
    return read_blueprint_claims(
        bp_raw, include_backward=inferred_bwd, has_work=has_work_bp, whole_plan_feasible=whole_feas
    )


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
    verdict: assessment.BlueprintAssessment = assessment.certify_blueprint(blueprint_claims(bp_raw, val_info))
    budget: assessment.BudgetAssessment = verdict.budget
    return {
        "whole_plan_feasible": verdict.whole_plan_feasible,
        "certified": verdict.certified,
        "fwd_speedup_x": verdict.fwd_speedup_x,
        "fwd_certified": verdict.fwd_certified,
        "step_speedup_x": verdict.step_speedup_x,
        "step_certified": verdict.step_certified,
        "hbm_reduction_x": verdict.hbm_reduction_x,
        "hbm_reduction_verified": verdict.hbm_reduction_verified,
        "budget_ok": budget.candidate_budget_ok and budget.baseline_budget_ok,
        "candidate_budget_ok": budget.candidate_budget_ok,
        "baseline_budget_ok": budget.baseline_budget_ok,
        "budget_status": budget.budget_status,
        "fwd_bounds_consistent": verdict.fwd_bounds_consistent,
        "fwd_speedup_withheld": verdict.forward.withheld,
        "fwd_speedup_conflict": not verdict.forward.ok,
        "step_speedup_withheld": verdict.step.withheld,
        "step_speedup_conflict": not verdict.step.ok,
    }
