"""Assemble and certify matched-scope counterfactual execution plans."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.compiler.plans.certification import evaluate_blueprint_step_certification
from proofline.compiler.plans.constraints import (
    _audit_blueprint_budgets,
    _audit_upstream_bp_speedup_decls,
    _budget_tol_mb,
    _extract_primary_baseline_act_mb,
    _is_bounds_consistent,
    _is_valid_training_step_summary,
    _raw_first,
    _require_finite_nonneg,
    _round_preserve_pos,
    _strict_opt_bool,
)
from proofline.compiler.plans.frontier import Frontier, compare_candidates
from proofline.compiler.plans.persistent import append_persistent_candidate
from proofline.compiler.plans.schedules import _DEPTH_RANK, Schedules
from proofline.graph.autodiff_bounds import ComputeDAG
from proofline.hardware.devices import GPU


@dataclass(frozen=True)
class Comparison:
    frontier: Frontier
    baseline_us: float
    is_baseline_proxy: bool
    budget_evaluated: bool
    budget_requested: bool
    epilogue_opportunities: list[dict[str, Any]]


def compare_execution_plans(
    schedules: Schedules,
    raw_dag: ComputeDAG,
    device: GPU,
    *,
    megakernel_rep: dict[str, Any],
    canon_stats: dict[str, Any],
    layout_rep: dict[str, Any],
    m_rep: dict[str, Any],
    phase_scope: str,
    include_backward: bool,
    eff_eval_mode: bool,
    d_rank: int,
    memory_budget_mb: float | None,
    t_abs_floor_us: float,
    t_fwd_abs_floor_us: float,
    t_canon_stage_us: float,
    t_eager_fwd_us: float,
    hbm_canon_stage_mb: float,
    hbm_unfused_mb: float,
    evaluate_dag_bounds: Callable[..., dict[str, Any]],
) -> Comparison:
    bp_generated_p = schedules.bp_val_info["generated"]
    bp_ok_for_plan = schedules.bp_val_info["whole_plan_feasible"]
    n_bp_infeasible_p = schedules.bp_val_info["n_infeasible_kernels"]
    ts_raw = (
        schedules.bp_raw.get("training_step_summary")
        if (bp_generated_p and isinstance(schedules.bp_raw, dict))
        else None
    )
    # Training baseline requires manifest-complete blueprint + canonical training_step_summary
    ts_valid = bool(schedules.bp_val_info["manifest_complete"] and _is_valid_training_step_summary(ts_raw))
    budget_requested = bool(include_backward and memory_budget_mb is not None)
    is_baseline_proxy = False
    p0_saved_act_mb: float | None = None
    p3_budget_status_override: str | None = None

    # Shared strict budget audit across caller, top-level blueprint, & training_step_summary for BOTH candidate & baseline
    bud_res_opt = _audit_blueprint_budgets(
        schedules.bp_raw,
        ts_raw,
        caller_budget_mb=(float(memory_budget_mb) if budget_requested else None),
        include_backward=include_backward,
    )
    up_bud_raw_val = bud_res_opt["upstream_budget_raw"]
    up_bud_present = bool(bud_res_opt["upstream_budget_present"])
    up_bud_contradiction = bool(bud_res_opt["upstream_budget_contradiction"])
    up_has_any_bud = bool(
        isinstance(schedules.bp_raw, dict)
        and (
            up_bud_present
            or up_bud_contradiction
            or (isinstance(ts_raw, dict) and ts_raw.get("memory_budget_mb") is not None)
        )
    )
    effective_budget_active = bool(budget_requested or up_has_any_bud)
    budget_evaluated = bool(effective_budget_active and ts_valid)
    if include_backward and ts_valid:
        assert isinstance(ts_raw, dict)
        # Raw-first extraction BEFORE certification & Pareto ranking
        p0_us = _require_finite_nonneg(
            _raw_first(ts_raw, "t_step_unfused_us_raw", "t_step_unfused_us"), "t_step_unfused_us"
        )
        p0_hbm = _require_finite_nonneg(
            _raw_first(ts_raw, "total_hbm_unfused_mb_raw", "total_hbm_unfused_mb"), "total_hbm_unfused_mb"
        )
        p2_us = _require_finite_nonneg(t_canon_stage_us, "t_canon_stage_train_us")
        p2_hbm = _require_finite_nonneg(hbm_canon_stage_mb, "hbm_canon_train_mb")
        p3_us = _require_finite_nonneg(_raw_first(ts_raw, "t_step_fused_us_raw", "t_step_fused_us"), "t_step_fused_us")
        p3_hbm = _require_finite_nonneg(
            _raw_first(ts_raw, "total_hbm_fused_mb_raw", "total_hbm_fused_mb"), "total_hbm_fused_mb"
        )
        p3_struct_feasible = bp_ok_for_plan
        p3_peak_act_mb = _require_finite_nonneg(
            _raw_first(ts_raw, "saved_activations_planned_mb_raw", "saved_activations_planned_mb"),
            "saved_activations_planned_mb",
        )
        p3_budget_ok = bool(bud_res_opt["candidate_budget_ok"])
        p3_budget_status_override = str(bud_res_opt["budget_status"])
        p0_saved_act_mb = _extract_primary_baseline_act_mb(ts_raw)
        up_baseline_budget_ok = bool(bud_res_opt["baseline_budget_ok"])
    elif include_backward:
        # Graph-depth or failed/invalid-summary blueprint training scope: explicitly label stage-based training proxy!
        is_baseline_proxy = True
        ev_raw_train = evaluate_dag_bounds(raw_dag, device, phase="train_store")
        tau_e = float(device.tau_eager) if device.tau_eager is not None else max(float(device.tau_graph) * 4.0, 3.5e-6)
        tau_diff_us = max(0.0, tau_e - float(device.tau_graph)) * 1e6
        p0_us = _require_finite_nonneg(
            _require_finite_nonneg(ev_raw_train["T_stage_floor_us"], "raw_train_stage_us")
            + float(2 * len(raw_dag.nodes)) * tau_diff_us,
            "p0_stage_train_proxy_us",
        )
        p0_hbm = _require_finite_nonneg(ev_raw_train["Q_stage_MB"], "raw_train_stage_mb")
        p2_us = _require_finite_nonneg(t_canon_stage_us, "t_canon_stage_train_us")
        p2_hbm = _require_finite_nonneg(hbm_canon_stage_mb, "hbm_canon_train_mb")
        p3_struct_feasible = False
        p3_us = None
        p3_hbm = None
        p3_peak_act_mb = None
        p3_budget_ok = False
        up_baseline_budget_ok = False
    else:
        p0_us = t_eager_fwd_us
        p0_hbm = hbm_unfused_mb
        p2_us = t_canon_stage_us
        p2_hbm = hbm_canon_stage_mb
        p3_struct_feasible = bp_ok_for_plan
        p3_us = (
            _opt_finite_nonneg(_raw_first(schedules.bp_raw, "T_fused_est_us_raw", "T_fused_est_us"))
            if bp_generated_p and isinstance(schedules.bp_raw, dict)
            else None
        )
        p3_hbm = (
            _opt_finite_nonneg(_raw_first(schedules.bp_raw, "HBM_fused_MB_raw", "HBM_fused_MB"))
            if bp_generated_p and isinstance(schedules.bp_raw, dict)
            else None
        )
        if p3_us is None or p3_hbm is None:
            p3_struct_feasible = False
        p3_peak_act_mb = None
        if effective_budget_active:
            p3_budget_ok = bool(bud_res_opt["candidate_budget_ok"])
            up_baseline_budget_ok = bool(bud_res_opt["baseline_budget_ok"])
            p3_budget_status_override = str(bud_res_opt["budget_status"])
        else:
            p3_budget_ok = True
            up_baseline_budget_ok = True

    # Single pre-Pareto Blueprint & P3 certification pass
    baseline_bounds_ok = bool(
        schedules.dag_work_valid and _is_bounds_consistent(p0_us, t_abs_floor_us, has_work=schedules.raw_dag_has_work)
    )
    bp_raw_d_pre = schedules.bp_raw if isinstance(schedules.bp_raw, dict) else {}
    ts_raw_d_pre = (
        bp_raw_d_pre.get("training_step_summary") if isinstance(bp_raw_d_pre.get("training_step_summary"), dict) else {}
    )
    up_gen_b_valid, up_gen_b_val = _strict_opt_bool(bp_raw_d_pre, "bounds_consistent")
    up_gen_bounds_ok = bool(up_gen_b_valid and (up_gen_b_val is not False))
    up_fwd_b_valid, up_fwd_b_val = _strict_opt_bool(bp_raw_d_pre, "fwd_bounds_consistent")
    up_fwd_bounds_ok = bool(up_fwd_b_valid and (up_fwd_b_val is not False))
    bp_t_unfused_fwd_pre = _opt_finite_nonneg(_raw_first(bp_raw_d_pre, "T_unfused_est_us_raw", "T_unfused_est_us"))
    bp_t_fused_fwd_pre = _opt_finite_nonneg(_raw_first(bp_raw_d_pre, "T_fused_est_us_raw", "T_fused_est_us"))
    bp_hbm_fused_fwd_pre = _opt_finite_nonneg(_raw_first(bp_raw_d_pre, "HBM_fused_MB_raw", "HBM_fused_MB"))
    recomp_fwd_bp_pre: float | None = None
    if (
        bp_t_unfused_fwd_pre is not None
        and bp_t_fused_fwd_pre is not None
        and bp_t_unfused_fwd_pre > 0.0
        and bp_t_fused_fwd_pre > 0.0
    ):
        _cfwd_sp0 = bp_t_unfused_fwd_pre / bp_t_fused_fwd_pre
        if math.isfinite(_cfwd_sp0) and _cfwd_sp0 > 0.0:
            recomp_fwd_bp_pre = _cfwd_sp0
    recomp_step_bp_pre: float | None = None
    if isinstance(ts_raw_d_pre, dict) and ts_raw_d_pre:
        _tsu0 = _opt_finite_nonneg(_raw_first(ts_raw_d_pre, "t_step_unfused_us_raw", "t_step_unfused_us"))
        _tsf0 = _opt_finite_nonneg(_raw_first(ts_raw_d_pre, "t_step_fused_us_raw", "t_step_fused_us"))
        if _tsu0 is not None and _tsf0 is not None and _tsu0 > 0.0 and _tsf0 > 0.0:
            _rsb0 = _tsu0 / _tsf0
            if math.isfinite(_rsb0) and _rsb0 > 0.0:
                recomp_step_bp_pre = _rsb0
    up_fwd_sp_ok, up_fwd_sp_withheld, up_step_sp_ok, up_step_sp_withheld = _audit_upstream_bp_speedup_decls(
        bp_raw_d_pre, ts_raw_d_pre, recomp_fwd_bp_pre, recomp_step_bp_pre
    )
    # Honor upstream speedup withholding symmetrically across BOTH forward and training scopes
    p3_up_speedup_withheld = bool(
        (include_backward and up_step_sp_withheld) or ((not include_backward) and up_fwd_sp_withheld)
    )
    p3_suppress_speedup = bool(
        (include_backward and (up_step_sp_withheld or not up_step_sp_ok))
        or ((not include_backward) and (up_fwd_sp_withheld or not up_fwd_sp_ok))
    )
    p3_up_speedup_conflict = bool(
        (include_backward and not up_step_sp_ok) or ((not include_backward) and not up_fwd_sp_ok)
    )

    unverified_copy_us = _opt_finite_nonneg(layout_rep.get("est_explicit_copy_us"))
    unverified_copy_mb = _opt_finite_nonneg(layout_rep.get("total_explicit_copy_mb"))
    p1_us = p0_us
    p1_hbm = p0_hbm

    feasible_ws_vals: list[float] = []
    for sa in schedules.schedule_assignments:
        if sa.get("feasible"):
            ws_v = _opt_finite_nonneg(sa.get("split_k_workspace_mib"))
            if ws_v is not None:
                feasible_ws_vals.append(ws_v * (1024.0**2 / 1e6))
    peak_sched_workspace_mb: float | None = max(feasible_ws_vals) if feasible_ws_vals else None

    epilogue_opportunities = [
        {
            "target": ks["target"],
            "instance_count": ks.get("instance_count", 1),
            **ks["epilogue_fusion"],
        }
        for ks in schedules.kernel_schedules
        if (ks.get("epilogue_fusion") or {}).get("ops")
    ]

    if not effective_budget_active:
        p0_bstat = p1_bstat = p2_bstat = "not_applicable"
    elif budget_requested:
        assert memory_budget_mb is not None
        p0_caller_ok = bool(
            p0_saved_act_mb is not None
            and p0_saved_act_mb <= float(memory_budget_mb) + _budget_tol_mb(float(memory_budget_mb))
        )
        if p0_saved_act_mb is None or not ts_valid:
            p0_bstat = "unknown"
        elif p0_caller_ok and up_baseline_budget_ok:
            p0_bstat = "satisfied"
        else:
            p0_bstat = "exceeded"
        p1_bstat = p0_bstat
        p2_bstat = "unknown"
    else:
        # Upstream blueprint/summary declared an activation memory budget even without caller memory_budget_mb.
        if p0_saved_act_mb is None or not ts_valid:
            p0_bstat = "unknown"
        elif up_baseline_budget_ok:
            p0_bstat = "satisfied"
        else:
            p0_bstat = "exceeded"
        p1_bstat = p0_bstat
        p2_bstat = "unknown"
    baseline_budget_verified = bool(
        ((not effective_budget_active) or (p0_bstat == "satisfied")) and up_baseline_budget_ok
    )

    # Finalize Blueprint certification ONCE BEFORE constructing P3 / Pareto / Headroom so all consumers ALWAYS agree!
    p3_present = bool(bp_generated_p and p3_us is not None and p3_hbm is not None)
    p3_bstat = p3_budget_status_override or (
        "not_applicable" if not effective_budget_active else ("satisfied" if p3_budget_ok else "exceeded")
    )
    p3_budget_verified_pre = bool(
        p3_bstat == "satisfied" if effective_budget_active else (p3_bstat == "not_applicable")
    )
    p3_full_feas_pre = bool(p3_struct_feasible and p3_budget_ok)
    fwd_fused_ok = bool(
        schedules.dag_work_valid
        and up_fwd_bounds_ok
        and bp_t_fused_fwd_pre is not None
        and _is_bounds_consistent(bp_t_fused_fwd_pre, t_fwd_abs_floor_us, has_work=schedules.raw_dag_has_work)
    )
    has_unfused_fwd_decl = (
        "T_unfused_est_us_raw" in bp_raw_d_pre and bp_raw_d_pre["T_unfused_est_us_raw"] is not None
    ) or ("T_unfused_est_us" in bp_raw_d_pre and bp_raw_d_pre["T_unfused_est_us"] is not None)
    fwd_unfused_ok = bool(
        schedules.dag_work_valid
        and up_fwd_bounds_ok
        and (
            (not has_unfused_fwd_decl)
            or (
                bp_t_unfused_fwd_pre is not None
                and _is_bounds_consistent(bp_t_unfused_fwd_pre, t_fwd_abs_floor_us, has_work=schedules.raw_dag_has_work)
            )
        )
    )
    bp_fwd_bounds_ok = bool(up_fwd_bounds_ok and fwd_fused_ok and fwd_unfused_ok)
    p3_floor_ok = bool(
        p3_us is not None and _is_bounds_consistent(p3_us, t_abs_floor_us, has_work=schedules.raw_dag_has_work)
    )
    # Preserve general upstream `bounds_consistent=False` veto into published bounds verdict
    p3_bounds_consistent_final = bool(
        schedules.dag_work_valid and up_gen_bounds_ok and p3_floor_ok and bp_fwd_bounds_ok
    )
    if not p3_bounds_consistent_final:
        if not schedules.dag_work_valid:
            p3_bounds_reason_final: str | None = "invalid_dag_work"
        elif not p3_floor_ok:
            p3_bounds_reason_final = "below_absolute_floor"
        elif not up_gen_bounds_ok or not up_fwd_bounds_ok:
            p3_bounds_reason_final = "upstream_bounds_veto"
        else:
            p3_bounds_reason_final = "blueprint_fwd_below_floor"
    else:
        p3_bounds_reason_final = None
    p3_cert_feasible_final = bool(
        p3_present
        and schedules.dag_work_valid
        and bp_hbm_fused_fwd_pre is not None
        and p3_struct_feasible
        and p3_full_feas_pre
        and p3_bounds_consistent_final
        and p3_budget_verified_pre
    )

    if isinstance(schedules.blueprint_summary, dict):
        schedules.blueprint_summary["raw_est_speedup_x"] = bp_raw_d_pre.get("est_speedup_x")
        schedules.blueprint_summary["structurally_feasible"] = bool(schedules.bp_val_info["whole_plan_feasible"])
        schedules.blueprint_summary["upstream_memory_budget_mb"] = up_bud_raw_val if up_bud_present else None
        schedules.blueprint_summary["upstream_budget_inconsistent"] = up_bud_contradiction
        schedules.blueprint_summary["memory_budget_mb"] = (
            float(memory_budget_mb) if memory_budget_mb is not None else bp_raw_d_pre.get("memory_budget_mb")
        )
        schedules.blueprint_summary["upstream_speedup_conflict"] = p3_up_speedup_conflict
        schedules.blueprint_summary["upstream_speedup_withheld"] = p3_up_speedup_withheld
        if p3_present:
            schedules.blueprint_summary["bounds_consistent"] = p3_bounds_consistent_final
            schedules.blueprint_summary["fwd_bounds_consistent"] = bp_fwd_bounds_ok
            schedules.blueprint_summary["certified_feasible"] = p3_cert_feasible_final
            schedules.blueprint_summary["feasible"] = p3_cert_feasible_final
            cert_fwd_sp_raw: float | None = None
            cert_fwd_sp: float | None = None
            if (
                schedules.bp_val_info["whole_plan_feasible"]
                and bp_fwd_bounds_ok
                and up_fwd_sp_ok
                and (not up_fwd_sp_withheld)
                and recomp_fwd_bp_pre is not None
            ):
                cert_fwd_sp_raw = recomp_fwd_bp_pre
                cert_fwd_sp = _round_preserve_pos(recomp_fwd_bp_pre, 3)
            p3_step_sp_raw: float | None = None
            if (
                include_backward
                and p3_cert_feasible_final
                and baseline_bounds_ok
                and (not is_baseline_proxy)
                and baseline_budget_verified
                and up_step_sp_ok
                and (not up_step_sp_withheld)
                and p0_us > 0.0
                and p3_us is not None
                and p3_us > 0.0
            ):
                _r_st_pre = p0_us / p3_us
                if math.isfinite(_r_st_pre) and _r_st_pre > 0.0:
                    p3_step_sp_raw = _r_st_pre
            cert_step_sp: float | None = _round_preserve_pos(p3_step_sp_raw, 3) if p3_step_sp_raw is not None else None
            schedules.blueprint_summary["certified_fwd_speedup_x"] = cert_fwd_sp
            schedules.blueprint_summary["certified_fwd_speedup_x_raw"] = cert_fwd_sp_raw
            schedules.blueprint_summary["certified_step_speedup_x"] = cert_step_sp
            schedules.blueprint_summary["certified_step_speedup_x_raw"] = p3_step_sp_raw
            # Serialize legacy 2-digit fields at their own precision contract BEFORE final standalone verification
            schedules.blueprint_summary["est_speedup_x"] = (
                _round_preserve_pos(cert_fwd_sp_raw, 2)
                if (p3_cert_feasible_final and p3_budget_verified_pre and cert_fwd_sp_raw is not None)
                else None
            )
            if isinstance(schedules.blueprint_summary.get("training_step_summary"), dict):
                ts_pub = schedules.blueprint_summary["training_step_summary"]
                for _up_k in ("certified_step_speedup_x", "certified_step_speedup_x_raw", "est_step_speedup_x"):
                    if _up_k in ts_pub and f"raw_{_up_k}" not in ts_pub:
                        ts_pub[f"raw_{_up_k}"] = ts_pub[_up_k]
                ts_pub["certified_step_speedup_x"] = cert_step_sp
                ts_pub["certified_step_speedup_x_raw"] = p3_step_sp_raw
                ts_pub["est_step_speedup_x"] = (
                    _round_preserve_pos(p3_step_sp_raw, 2)
                    if (p3_cert_feasible_final and p3_step_sp_raw is not None)
                    else None
                )
            # Final standalone + external-DAG cross-verification AFTER synchronizing ALL public & legacy fields (guarantees idempotence!)
            bp_recheck_ext = evaluate_blueprint_step_certification(schedules.blueprint_summary, schedules.bp_val_info)
            bp_recheck_standalone = evaluate_blueprint_step_certification(schedules.blueprint_summary, None)
            p3_cert_feasible_final = bool(
                p3_cert_feasible_final and bp_recheck_ext["certified"] and bp_recheck_standalone["certified"]
            )
            fwd_cert_final = bool(bp_recheck_ext["fwd_certified"] and bp_recheck_standalone["fwd_certified"])
            step_cert_final = bool(bp_recheck_ext["step_certified"] and bp_recheck_standalone["step_certified"])
            schedules.blueprint_summary["certified_feasible"] = p3_cert_feasible_final
            schedules.blueprint_summary["feasible"] = p3_cert_feasible_final
            if not fwd_cert_final:
                schedules.blueprint_summary["certified_fwd_speedup_x"] = None
                schedules.blueprint_summary["certified_fwd_speedup_x_raw"] = None
                schedules.blueprint_summary["est_speedup_x"] = None
            elif not (p3_cert_feasible_final and p3_budget_verified_pre):
                schedules.blueprint_summary["est_speedup_x"] = None
            if not step_cert_final:
                schedules.blueprint_summary["certified_step_speedup_x"] = None
                schedules.blueprint_summary["certified_step_speedup_x_raw"] = None
            if isinstance(schedules.blueprint_summary.get("training_step_summary"), dict):
                ts_pub = schedules.blueprint_summary["training_step_summary"]
                ts_pub["certified_step_speedup_x"] = schedules.blueprint_summary["certified_step_speedup_x"]
                ts_pub["certified_step_speedup_x_raw"] = schedules.blueprint_summary["certified_step_speedup_x_raw"]
                ts_pub["est_step_speedup_x"] = (
                    _round_preserve_pos(schedules.blueprint_summary["certified_step_speedup_x_raw"], 2)
                    if (
                        p3_cert_feasible_final
                        and step_cert_final
                        and schedules.blueprint_summary["certified_step_speedup_x_raw"] is not None
                    )
                    else None
                )
        else:
            p3_cert_feasible_final = False
            schedules.blueprint_summary["bounds_consistent"] = False
            schedules.blueprint_summary["fwd_bounds_consistent"] = False
            schedules.blueprint_summary["certified_feasible"] = False
            schedules.blueprint_summary["feasible"] = False
            schedules.blueprint_summary["certified_fwd_speedup_x"] = None
            schedules.blueprint_summary["certified_fwd_speedup_x_raw"] = None
            schedules.blueprint_summary["certified_step_speedup_x"] = None
            schedules.blueprint_summary["certified_step_speedup_x_raw"] = None
            schedules.blueprint_summary["est_speedup_x"] = None
            if isinstance(schedules.blueprint_summary.get("training_step_summary"), dict):
                ts_pub = schedules.blueprint_summary["training_step_summary"]
                for _up_k in ("certified_step_speedup_x", "certified_step_speedup_x_raw", "est_step_speedup_x"):
                    if _up_k in ts_pub and f"raw_{_up_k}" not in ts_pub:
                        ts_pub[f"raw_{_up_k}"] = ts_pub[_up_k]
                ts_pub["certified_step_speedup_x"] = None
                ts_pub["certified_step_speedup_x_raw"] = None
                ts_pub["est_step_speedup_x"] = None

    proxy_reason = (
        "graph depth; unfused training blueprint requires depth='kernel'"
        if d_rank < _DEPTH_RANK["kernel"]
        else "blueprint unavailable or invalid training_step_summary"
    )
    canon_stage_n = (
        int(canon_stats.get("n_canon_nodes", m_rep.get("n_stages", 0)))
        if isinstance(canon_stats, dict)
        else int(m_rep.get("n_stages", 0))
    )
    raw_node_n = (
        int(canon_stats.get("n_raw_nodes", m_rep.get("n_kernels", 0)))
        if isinstance(canon_stats, dict)
        else int(m_rep.get("n_kernels", 0))
    )

    raw_plans: list[dict[str, Any]] = [
        {
            "plan_id": "P0_stage_training_proxy" if is_baseline_proxy else "P0_baseline_eager",
            "title": (
                f"Stage-Based Training Proxy ({proxy_reason})" if is_baseline_proxy else "Baseline Eager PyTorch"
            ),
            "phase_scope": phase_scope,
            "is_baseline_proxy": is_baseline_proxy,
            "effort_rank": 0,
            "effort": "none",
            "structurally_feasible": True,
            "feasible": bool(p0_bstat != "exceeded" and ((not effective_budget_active) or p0_bstat == "satisfied")),
            "activation_budget_status": p0_bstat,
            "_raw_us": p0_us,
            "_raw_hbm": p0_hbm,
            "changes": (
                ["Stage-floor training proxy (+2N eager launch delta; not a verified unfused eager trace)"]
                if is_baseline_proxy
                else ["Unmodified PyTorch eager execution"]
            ),
        },
        {
            "plan_id": "P1_graph_layout_cleanup",
            "title": "PyTorch Graph & Layout Audit (guard-verified copies only)",
            "phase_scope": phase_scope,
            "is_baseline_proxy": is_baseline_proxy,
            "effort_rank": 1,
            "effort": "low_pytorch",
            "structurally_feasible": True,
            "feasible": bool(p1_bstat != "exceeded" and ((not effective_budget_active) or p1_bstat == "satisfied")),
            "activation_budget_status": p1_bstat,
            "_raw_us": p1_us,
            "_raw_hbm": p1_hbm,
            "potential_unverified_copy_savings_us": _round_preserve_pos(unverified_copy_us, 3)
            if unverified_copy_us is not None
            else None,
            "potential_unverified_copy_savings_mb": _round_preserve_pos(unverified_copy_mb, 4)
            if unverified_copy_mb is not None
            else None,
            "changes": [p["title"] for p in layout_rep["layout_plans"][:2]]
            or ["No guard-verified copy elimination without compiler/kernel changes"],
        },
        {
            "plan_id": "P2_compile_cudagraph_stage_fused",
            "title": "torch.compile + CUDA Graph + Canonical Stage Fusion",
            "phase_scope": phase_scope,
            "effort_rank": 2,
            "effort": "low_compiler",
            "structurally_feasible": True,
            "feasible": bool((not effective_budget_active) or p2_bstat == "satisfied"),
            "activation_budget_status": p2_bstat,
            "_raw_us": p2_us,
            "_raw_hbm": p2_hbm,
            "changes": [
                f"Canonical DAG stage fusion ({raw_node_n} raw ops -> {canon_stage_n} canonical nodes) + CUDA Graph",
                "Canonicalize redundant ops, sibling linear projections, and FlashAttention SDPA",
            ],
        },
    ]
    if p3_present and p3_us is not None and p3_hbm is not None:
        p3_err_note = (
            f"manifest_errors={len(schedules.bp_val_info['completeness_errors'])}"
            if not schedules.bp_val_info["manifest_complete"]
            else f"infeasible_kernels={n_bp_infeasible_p}"
        )
        changes: list[str] = [
            f"Partition into {schedules.blueprint_summary['n_kernels_fused'] if schedules.blueprint_summary else 0} fused blueprint kernel(s) (infeasible={n_bp_infeasible_p})",
        ]
        coverage: dict[str, Any] | None = schedules.gemm_coverage_info
        if coverage is not None:
            changes.append(
                f"Solved {coverage['feasible_unique_shapes']} unique GEMM/1x1-Conv shape(s) "
                f"across {coverage['feasible_assigned_gemm_nodes']} feasible instance(s)"
            )
        raw_plans.append(
            {
                "plan_id": "P3_custom_fusion_blueprint",
                "title": (
                    "Custom Fusion Blueprint (single-model blueprint cost; local GEMM schedules reported separately)"
                    if p3_struct_feasible
                    else f"Custom Fusion Blueprint (INFEASIBLE / PARTIAL: status={schedules.bp_raw.get('status') if isinstance(schedules.bp_raw, dict) else 'unknown'}, {p3_err_note})"
                ),
                "phase_scope": phase_scope,
                "effort_rank": 3,
                "effort": "high_custom_kernel",
                "structurally_feasible": p3_struct_feasible,
                "feasible": bool(p3_cert_feasible_final),
                "whole_blueprint_feasible": p3_struct_feasible,
                "activation_budget_status": p3_bstat,
                "activation_budget_satisfied": p3_budget_ok
                if (budget_requested or p3_budget_status_override)
                else None,
                "saved_activations_planned_mb": _round_preserve_pos(p3_peak_act_mb, 4)
                if p3_peak_act_mb is not None
                else None,
                "saved_activations_planned_mb_raw": p3_peak_act_mb,
                "peak_schedule_workspace_mb": _round_preserve_pos(peak_sched_workspace_mb, 4)
                if peak_sched_workspace_mb is not None
                else None,
                "peak_schedule_workspace_mb_raw": peak_sched_workspace_mb,
                "upstream_speedup_conflict": p3_up_speedup_conflict,
                "_override_bounds_consistent": p3_bounds_consistent_final,
                "_override_bounds_reason": p3_bounds_reason_final,
                "_override_certified_feasible": p3_cert_feasible_final,
                "_suppress_speedup": p3_suppress_speedup,
                "_raw_us": p3_us,
                "_raw_hbm": p3_hbm,
                "changes": changes,
            }
        )

    append_persistent_candidate(
        raw_plans,
        megakernel_rep,
        schedules,
        phase_scope=phase_scope,
        include_backward=include_backward,
        eff_eval_mode=eff_eval_mode,
        effective_budget_active=effective_budget_active,
        t_abs_floor_us=t_abs_floor_us,
        d_rank=d_rank,
    )
    frontier: Frontier = compare_candidates(
        raw_plans,
        baseline_bounds_ok=baseline_bounds_ok,
        baseline_budget_verified=baseline_budget_verified,
        budget_requested=budget_requested,
        dag_work_valid=schedules.dag_work_valid,
        effective_budget_active=effective_budget_active,
        is_baseline_proxy=is_baseline_proxy,
        p0_bstat=p0_bstat,
        p0_us=p0_us,
        p2_bstat=p2_bstat,
        p2_us=p2_us,
        p3_cert_feasible_final=p3_cert_feasible_final,
        p3_struct_feasible=p3_struct_feasible,
        p3_us=p3_us,
        raw_dag_has_work=schedules.raw_dag_has_work,
        t_abs_floor_us=t_abs_floor_us,
    )

    return Comparison(
        frontier,
        p0_us,
        is_baseline_proxy,
        budget_evaluated,
        budget_requested,
        epilogue_opportunities,
    )
