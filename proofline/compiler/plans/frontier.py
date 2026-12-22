"""Filter by certification, budget and timing scope before comparing effort and latency."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from proofline.compiler.plans.constraints import (
    _is_bounds_consistent,
    _round_preserve_pos,
)
from proofline.compiler.plans.policy import current_policy


@dataclass(frozen=True)
class Frontier:
    inconsistent_plan_ids: list[str]
    below_floor_plan_ids: list[str]
    upstream_veto_plan_ids: list[str]
    inconsistent_reasons_by_plan: dict[str, str]
    inconsistent_bounds: bool
    inconsistent_bounds_reason: str | None
    pareto_unconstrained: list[str]
    pareto_frontier: list[str]
    budget_verified_pareto: list[str]
    counterfactual_plans: list[dict[str, Any]]
    compiler_captures_pct: float | None
    headroom_status: str
    unconstrained_compiler_captures_pct: float | None
    unconstrained_headroom_status: str


def compare_candidates(
    raw_plans: list[dict[str, Any]],
    *,
    baseline_bounds_ok: bool,
    baseline_budget_verified: bool,
    budget_requested: bool,
    dag_work_valid: bool,
    effective_budget_active: bool,
    is_baseline_proxy: bool,
    p0_bstat: str,
    p0_us: float,
    p2_bstat: str,
    p2_us: float,
    p3_cert_feasible_final: bool,
    p3_struct_feasible: bool,
    p3_us: float | None,
    raw_dag_has_work: bool,
    t_abs_floor_us: float,
) -> Frontier:
    # Strictly separate `structurally_feasible`, `bounds_consistent`, and `budget_verified` (gated by `dag_work_valid`)
    inconsistent_plan_ids: list[str] = []
    below_floor_plan_ids: list[str] = []
    upstream_veto_plan_ids: list[str] = []
    inconsistent_reasons_by_plan: dict[str, str] = {}
    pareto_unconstrained: list[str] = []
    pareto_frontier: list[str] = []
    budget_verified_pareto: list[str] = []
    best_unconstrained_lat = float("inf")
    best_lat_so_far = float("inf")
    best_budget_lat = float("inf")
    counterfactual_plans: list[dict[str, Any]] = []
    for rp in raw_plans:
        ru = float(rp["_raw_us"])
        rh = float(rp["_raw_hbm"])
        struct_feas = bool(rp["structurally_feasible"])
        floor_ok = _is_bounds_consistent(ru, t_abs_floor_us, has_work=raw_dag_has_work)
        up_bounds_veto = bool(rp.get("_upstream_bounds_veto"))
        if "_override_bounds_consistent" in rp:
            bounds_consistent = bool(rp["_override_bounds_consistent"])
            plan_bounds_reason: str | None = rp.get("_override_bounds_reason")
        else:
            bounds_consistent = bool(dag_work_valid and floor_ok and not up_bounds_veto)
            plan_bounds_reason = (
                "invalid_dag_work"
                if (not bounds_consistent and not dag_work_valid)
                else (
                    "below_absolute_floor"
                    if (not bounds_consistent and not floor_ok)
                    else ("upstream_bounds_veto" if (not bounds_consistent and up_bounds_veto) else None)
                )
            )
        bounds_inconsistent = not bounds_consistent
        plan_alert = bool(bounds_inconsistent and (struct_feas or plan_bounds_reason == "upstream_bounds_veto"))
        if plan_alert:
            inconsistent_plan_ids.append(rp["plan_id"])
            if plan_bounds_reason is not None:
                inconsistent_reasons_by_plan[rp["plan_id"]] = plan_bounds_reason
            if dag_work_valid and (not floor_ok or plan_bounds_reason == "blueprint_fwd_below_floor"):
                below_floor_plan_ids.append(rp["plan_id"])
            elif dag_work_valid and plan_bounds_reason == "upstream_bounds_veto":
                upstream_veto_plan_ids.append(rp["plan_id"])
        plan_bstat = rp.get("activation_budget_status")
        budget_verified = bool(
            (plan_bstat == "satisfied") if effective_budget_active else (plan_bstat == "not_applicable")
        )
        plan_feas_flag = bool(rp.get("feasible", True))
        plan_is_proxy = bool(rp.get("is_baseline_proxy", False))
        plan_cert_feas = (
            bool(rp["_override_certified_feasible"])
            if "_override_certified_feasible" in rp
            else bool(
                (not plan_is_proxy)
                and dag_work_valid
                and struct_feas
                and plan_feas_flag
                and bounds_consistent
                and budget_verified
            )
        )

        # 1. Unconstrained effort-latency frontier: structurally feasible AND bounds-consistent (budget-independent!)
        if struct_feas and bounds_consistent and ru < best_unconstrained_lat:
            pareto_unconstrained.append(rp["plan_id"])
            best_unconstrained_lat = ru
        # 2. Primary certified frontier: strictly gated on final `plan_cert_feas` (NEVER disagrees with Blueprint!)
        if plan_cert_feas and ru < best_lat_so_far:
            pareto_frontier.append(rp["plan_id"])
            best_lat_so_far = ru
        # 3. Budget-verified frontier (when budget requested)
        if budget_requested and plan_cert_feas and ru < best_budget_lat:
            budget_verified_pareto.append(rp["plan_id"])
            best_budget_lat = ru

        suppress_sp = bool(rp.get("_suppress_speedup"))
        can_compare_unconstrained = bool(
            dag_work_valid
            and baseline_bounds_ok
            and not is_baseline_proxy
            and struct_feas
            and bounds_consistent
            and not suppress_sp
            and p0_us > 0.0
            and ru > 0.0
        )
        can_compare_speedup = bool(can_compare_unconstrained and plan_cert_feas and baseline_budget_verified)
        _raw_sp_uncon_v = (p0_us / ru) if can_compare_unconstrained else None
        _raw_sp_uncon = (
            _raw_sp_uncon_v
            if (_raw_sp_uncon_v is not None and math.isfinite(_raw_sp_uncon_v) and _raw_sp_uncon_v > 0.0)
            else None
        )
        _raw_sp_v = (p0_us / ru) if can_compare_speedup else None
        _raw_sp = _raw_sp_v if (_raw_sp_v is not None and math.isfinite(_raw_sp_v) and _raw_sp_v > 0.0) else None
        pub = {k: v for k, v in rp.items() if not k.startswith("_")}
        pub["structurally_feasible"] = struct_feas
        pub["bounds_consistent"] = bounds_consistent
        pub["bounds_inconsistent"] = bounds_inconsistent
        pub["bounds_inconsistent_reason"] = plan_bounds_reason
        pub["inconsistent_bounds_alert"] = plan_alert
        pub["budget_verified"] = budget_verified
        pub["certified_feasible"] = plan_cert_feas
        pub["est_latency_us"] = _round_preserve_pos(ru, 3)
        pub["est_latency_us_raw"] = ru
        pub["est_hbm_mb"] = _round_preserve_pos(rh, 3)
        pub["est_hbm_mb_raw"] = rh
        pub["speedup_vs_baseline_x"] = _round_preserve_pos(_raw_sp, 3) if _raw_sp is not None else None
        pub["speedup_vs_baseline_x_raw"] = _raw_sp
        pub["unconstrained_speedup_vs_baseline_x"] = (
            _round_preserve_pos(_raw_sp_uncon, 3) if _raw_sp_uncon is not None else None
        )
        counterfactual_plans.append(pub)
    inconsistent_bounds = len(inconsistent_plan_ids) > 0
    _uniq_inc_reasons = {r for r in inconsistent_reasons_by_plan.values() if r}
    if not dag_work_valid:
        inconsistent_bounds_reason: str | None = "invalid_dag_work"
    elif not inconsistent_bounds:
        inconsistent_bounds_reason = None
    elif len(_uniq_inc_reasons) == 1:
        inconsistent_bounds_reason = next(iter(_uniq_inc_reasons))
    else:
        inconsistent_bounds_reason = "mixed_bounds_violations"

    # Honest compiler headroom capture (division-first to avoid 100.0 * 1e308 overflow!)
    p0_p2_p3_inconsistent = bool(
        (not baseline_bounds_ok)
        or "P2_compile_cudagraph_stage_fused" in inconsistent_plan_ids
        or "P3_custom_fusion_blueprint" in inconsistent_plan_ids
        or "P0_baseline_eager" in inconsistent_plan_ids
        or "P0_stage_training_proxy" in inconsistent_plan_ids
    )
    if p0_p2_p3_inconsistent:
        unconstrained_compiler_captures_pct: float | None = None
        unconstrained_headroom_status = "inconsistent_bounds"
    elif p3_us is None or not p3_struct_feasible:
        unconstrained_compiler_captures_pct = None
        unconstrained_headroom_status = "no_comparable_custom_plan"
    elif (p0_us - p3_us) <= current_policy().advice.headroom_resolution_us:
        unconstrained_compiler_captures_pct = None
        unconstrained_headroom_status = "no_resolvable_headroom"
    elif p2_us < p3_us:
        unconstrained_compiler_captures_pct = None
        unconstrained_headroom_status = "compiler_outperforms_blueprint"
    else:
        _hr_ratio = ((p0_us - p2_us) / (p0_us - p3_us)) * 100.0
        if not math.isfinite(_hr_ratio):
            unconstrained_compiler_captures_pct = None
            unconstrained_headroom_status = "nonfinite_headroom_ratio"
        elif p2_us > p0_us:
            unconstrained_compiler_captures_pct = round(_hr_ratio, 1)
            unconstrained_headroom_status = "compiler_regression_vs_baseline"
        else:
            unconstrained_compiler_captures_pct = round(_hr_ratio, 1)
            unconstrained_headroom_status = "comparable"

    if p0_p2_p3_inconsistent:
        compiler_captures_pct: float | None = None
        headroom_status = "inconsistent_bounds"
    elif p3_us is None or not p3_cert_feasible_final:
        compiler_captures_pct = None
        headroom_status = "no_comparable_custom_plan"
    elif effective_budget_active and p0_bstat == "exceeded":
        compiler_captures_pct = None
        headroom_status = "baseline_budget_exceeded"
    elif effective_budget_active and p0_bstat != "satisfied":
        compiler_captures_pct = None
        headroom_status = "baseline_budget_unverified"
    elif effective_budget_active and p2_bstat != "satisfied":
        compiler_captures_pct = None
        headroom_status = "compiler_budget_unverified"
    else:
        compiler_captures_pct = unconstrained_compiler_captures_pct
        headroom_status = unconstrained_headroom_status

    return Frontier(
        inconsistent_plan_ids=inconsistent_plan_ids,
        below_floor_plan_ids=below_floor_plan_ids,
        upstream_veto_plan_ids=upstream_veto_plan_ids,
        inconsistent_reasons_by_plan=inconsistent_reasons_by_plan,
        inconsistent_bounds=inconsistent_bounds,
        inconsistent_bounds_reason=inconsistent_bounds_reason,
        pareto_unconstrained=pareto_unconstrained,
        pareto_frontier=pareto_frontier,
        budget_verified_pareto=budget_verified_pareto,
        counterfactual_plans=counterfactual_plans,
        compiler_captures_pct=compiler_captures_pct,
        headroom_status=headroom_status,
        unconstrained_compiler_captures_pct=unconstrained_compiler_captures_pct,
        unconstrained_headroom_status=unconstrained_headroom_status,
    )
