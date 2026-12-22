"""Render a native whole-plan decision into the public optimization report."""

from __future__ import annotations

from typing import Any

from proofline._native import selection
from proofline._native.selection import PlanKind
from proofline._utils import opt_finite_nonneg
from proofline.compiler.plans.constraints import _round_preserve_pos
from proofline.compiler.plans.persistent import publish_persistent
from proofline.compiler.plans.schedules import Schedules


def _display(value: float | None, digits: int = 3) -> float | None:
    return _round_preserve_pos(value, digits) if value is not None else None


# Plan IDs and effort names are part of the CLI, MCP and saved JSON contract.
_LABELS: dict[PlanKind, tuple[str, str]] = {
    PlanKind.BASELINE: ("P0_baseline_eager", "none"),
    PlanKind.LAYOUT: ("P1_graph_layout_cleanup", "low_pytorch"),
    PlanKind.COMPILED: ("P2_compile_cudagraph_stage_fused", "low_compiler"),
    PlanKind.BLUEPRINT: ("P3_custom_fusion_blueprint", "high_custom_kernel"),
    PlanKind.PERSISTENT: ("P4_persistent_megakernel", "very_high_megakernel"),
}


def _percentage(headroom: selection.Headroom) -> float | None:
    value: float | None = headroom.captured_percent
    return round(value, 1) if value is not None else None


def _publish_blueprint(
    schedules: Schedules,
    request: selection.SelectionRequest,
    decision: selection.BlueprintDecision,
    plan: selection.PlanDecision | None,
) -> None:
    summary: dict[str, Any] | None = schedules.blueprint.summary
    if summary is None:
        return
    raw: dict[str, Any] = schedules.blueprint.source
    upstream: Any = decision.budget.upstream_mb
    if decision.budget.upstream_budget_present and upstream is None:
        upstream = raw.get("memory_budget_mb")
        if upstream is None:
            upstream = raw.get("upstream_memory_budget_mb")
    limit: float | None = request.scope.activation_budget_mb
    certified: bool = plan is not None and plan.certified
    summary.update(
        raw_est_speedup_x=raw.get("est_speedup_x"),
        structurally_feasible=schedules.blueprint.structurally_feasible,
        upstream_memory_budget_mb=upstream,
        upstream_budget_inconsistent=decision.budget.upstream_budget_contradiction,
        memory_budget_mb=limit if limit is not None else raw.get("memory_budget_mb"),
        upstream_speedup_conflict=decision.speedup_conflict,
        upstream_speedup_withheld=decision.speedup_withheld,
        bounds_consistent=plan is not None and plan.issue is None,
        fwd_bounds_consistent=decision.forward_bounds_ok,
        certified_feasible=certified,
        feasible=certified,
        certified_fwd_speedup_x=_display(decision.forward_speedup),
        certified_fwd_speedup_x_raw=decision.forward_speedup,
        certified_step_speedup_x=_display(decision.step_speedup),
        certified_step_speedup_x_raw=decision.step_speedup,
        est_speedup_x=_display(decision.forward_speedup, 2),
    )
    step: Any = summary.get("training_step_summary")
    if isinstance(step, dict):
        for key in ("certified_step_speedup_x", "certified_step_speedup_x_raw", "est_step_speedup_x"):
            if key in step:
                step.setdefault(f"raw_{key}", step[key])
        step.update(
            certified_step_speedup_x=summary["certified_step_speedup_x"],
            certified_step_speedup_x_raw=decision.step_speedup,
            est_step_speedup_x=_display(decision.step_speedup, 2),
        )


def _blueprint_annotations(
    schedules: Schedules,
    plan: selection.PlanDecision,
    decision: selection.BlueprintDecision,
) -> dict[str, Any]:
    summary: dict[str, Any] = schedules.blueprint.summary or {}
    infeasible: int = summary["n_infeasible_kernels"]
    reason: str = (
        f"manifest_errors={len(summary['completeness_errors'])}"
        if not summary["manifest_complete"]
        else f"infeasible_kernels={infeasible}"
    )
    changes: list[str] = [
        f"Partition into {summary.get('n_kernels_fused', 0)} fused blueprint kernel(s) (infeasible={infeasible})"
    ]
    coverage: dict[str, Any] | None = schedules.gemm_coverage_info
    if coverage is not None:
        changes.append(
            f"Solved {coverage['feasible_unique_shapes']} unique GEMM/1x1-Conv shape(s) "
            f"across {coverage['feasible_assigned_gemm_nodes']} feasible instance(s)"
        )
    workspace: float | None = max(
        (
            value * (1024.0**2 / 1e6)
            for item in schedules.schedule_assignments
            if item.get("feasible") and (value := opt_finite_nonneg(item.get("split_k_workspace_mib"))) is not None
        ),
        default=None,
    )
    return {
        "title": (
            "Custom Fusion Blueprint (single-model blueprint cost; local GEMM schedules reported separately)"
            if plan.structural
            else f"Custom Fusion Blueprint (INFEASIBLE / PARTIAL: status={summary.get('status')}, {reason})"
        ),
        "whole_blueprint_feasible": plan.structural,
        "activation_budget_satisfied": decision.budget_satisfied,
        "saved_activations_planned_mb": _display(decision.planned_mb, 4),
        "saved_activations_planned_mb_raw": decision.planned_mb,
        "peak_schedule_workspace_mb": _display(workspace, 4),
        "peak_schedule_workspace_mb_raw": workspace,
        "upstream_speedup_conflict": decision.speedup_conflict,
        "changes": changes,
    }


def _row(
    plan: selection.PlanDecision,
    annotations: dict[str, Any],
    plan_id: str,
    phase: str,
) -> dict[str, Any]:
    return {
        "plan_id": plan_id,
        "phase_scope": phase,
        "effort_rank": int(plan.kind),
        "effort": _LABELS[plan.kind][1],
        "structurally_feasible": plan.structural,
        "feasible": plan.feasible,
        "activation_budget_status": plan.budget_status,
        "bounds_consistent": plan.issue is None,
        "bounds_inconsistent": plan.issue is not None,
        "bounds_inconsistent_reason": plan.issue,
        "inconsistent_bounds_alert": plan.alert,
        "budget_verified": plan.budget_verified,
        "certified_feasible": plan.certified,
        "est_latency_us": _display(plan.cost.latency_us),
        "est_latency_us_raw": plan.cost.latency_us,
        "est_hbm_mb": _display(plan.cost.hbm_mb),
        "est_hbm_mb_raw": plan.cost.hbm_mb,
        "speedup_vs_baseline_x": _display(plan.speedup),
        "speedup_vs_baseline_x_raw": plan.speedup,
        "unconstrained_speedup_vs_baseline_x": _display(plan.unconstrained_speedup),
        **annotations,
    }


def render_selection(
    request: selection.SelectionRequest,
    result: selection.PlanSelection,
    schedules: Schedules,
    *,
    layout: dict[str, Any],
    persistent: dict[str, Any],
    raw_nodes: int,
    canonical_nodes: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the bounds annotations and plan fields shared by all transports."""
    plans: dict[PlanKind, selection.PlanDecision] = {plan.kind: plan for plan in result.candidates}
    ids: dict[PlanKind, str] = {kind: _LABELS[kind][0] for kind in plans}
    baseline: selection.PlanDecision = plans[PlanKind.BASELINE]
    if baseline.proxy:
        ids[PlanKind.BASELINE] = "P0_stage_training_proxy"

    proxy_reason: str = (
        "blueprint unavailable or invalid training_step_summary"
        if request.scope.kernel_depth
        else "graph depth; unfused training blueprint requires depth='kernel'"
    )
    annotations: dict[PlanKind, dict[str, Any]] = {
        PlanKind.BASELINE: {
            "title": f"Stage-Based Training Proxy ({proxy_reason})" if baseline.proxy else "Baseline Eager PyTorch",
            "is_baseline_proxy": baseline.proxy,
            "changes": [
                "Stage-floor training proxy (+2N eager launch delta; not a verified unfused eager trace)"
                if baseline.proxy
                else "Unmodified PyTorch eager execution"
            ],
        },
        PlanKind.LAYOUT: {
            "title": "PyTorch Graph & Layout Audit (guard-verified copies only)",
            "is_baseline_proxy": baseline.proxy,
            "potential_unverified_copy_savings_us": _display(opt_finite_nonneg(layout.get("est_explicit_copy_us"))),
            "potential_unverified_copy_savings_mb": _display(
                opt_finite_nonneg(layout.get("total_explicit_copy_mb")), 4
            ),
            "changes": [p["title"] for p in layout["layout_plans"][:2]]
            or ["No guard-verified copy elimination without compiler/kernel changes"],
        },
        PlanKind.COMPILED: {
            "title": "torch.compile + CUDA Graph + Canonical Stage Fusion",
            "changes": [
                f"Canonical DAG stage fusion ({raw_nodes} raw ops -> {canonical_nodes} canonical nodes) + CUDA Graph",
                "Canonicalize redundant ops, sibling linear projections, and FlashAttention SDPA",
            ],
        },
    }
    bp: selection.PlanDecision | None = plans.get(PlanKind.BLUEPRINT)
    _publish_blueprint(schedules, request, result.blueprint, bp)
    if bp is not None:
        annotations[PlanKind.BLUEPRINT] = _blueprint_annotations(schedules, bp, result.blueprint)
    mk: dict[str, Any] | None = publish_persistent(persistent, result.persistent)
    if mk is not None:
        annotations[PlanKind.PERSISTENT] = mk
    phase: str = "fwd_bwd" if request.scope.backward else "fwd"
    alerts: dict[str, str | None] = {ids[k]: p.issue for k, p in plans.items() if p.alert}
    frontier: list[str] = [ids[kind] for kind in result.frontier]
    return {
        "T_baseline_phase_us": _display(baseline.cost.latency_us),
        "baseline_phase_is_proxy": baseline.proxy,
        "compiler_captures_headroom_pct": _percentage(result.headroom),
        "headroom_status": result.headroom.status,
        "unconstrained_compiler_captures_headroom_pct": _percentage(result.unconstrained_headroom),
        "unconstrained_headroom_status": result.unconstrained_headroom.status,
        "inconsistent_bounds": bool(alerts),
        "inconsistent_bounds_reason": result.issue,
        "inconsistent_plan_ids": list(alerts),
        "below_floor_plan_ids": [
            key for key, reason in alerts.items() if reason in ("below_absolute_floor", "blueprint_fwd_below_floor")
        ],
        "upstream_veto_plan_ids": [key for key, reason in alerts.items() if reason == "upstream_bounds_veto"],
        "inconsistent_bounds_reasons_by_plan": alerts,
    }, {
        "counterfactual_plans": [_row(p, annotations[k], ids[k], phase) for k, p in plans.items()],
        "pareto_frontier_unconstrained": [ids[kind] for kind in result.unconstrained],
        "pareto_frontier_effort_latency": frontier,
        "pareto_frontier": frontier,
        "budget_feasible_pareto_frontier": list(frontier) if result.budget_requested else None,
        "epilogue_fusion_opportunities": [
            {"target": ks["target"], "instance_count": ks.get("instance_count", 1), **ks["epilogue_fusion"]}
            for ks in schedules.kernel_schedules
            if (ks.get("epilogue_fusion") or {}).get("ops")
        ],
    }
