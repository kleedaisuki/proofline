"""Whole-plan selection evaluates native observations, never rounded report projections."""

from __future__ import annotations

from typing import Any

from proofline._native import persistence, selection
from proofline.compiler.plans.certification import evaluate_blueprint_step_certification
from proofline.compiler.plans.comparison import CapturedBlueprint, capture_blueprint
from proofline.compiler.plans.frontier import render_selection
from proofline.compiler.plans.schedules import Schedules


def test_native_decision_survives_projection_and_fresh_report_rechecks_mutations() -> (
    None
):
    raw: dict[str, Any] = {
        "status": "ok",
        "kernels": [{"kernel_id": "fused", "op_ids": [7, 42], "infeasible": False}],
        "n_kernels_fused": 1,
        "HBM_fused_MB": 1.0,
        "T_fused_est_us_raw": 8.0001,
        "T_fused_est_us": 8.0,
        "T_unfused_est_us": 10.0,
    }
    bp: CapturedBlueprint = capture_blueprint(
        raw,
        backward=False,
        evaluation=True,
        required={7, 42},
        universe={7, 42},
        invalid=set(),
    )
    scope: selection.ExecutionScope = selection.ExecutionScope(
        backward=False,
        evaluation=True,
        kernel_depth=True,
        work=selection.GraphWork.NONZERO,
        floor_us=1.0,
        forward_floor_us=1.0,
        resolution_us=0.01,
        activation_budget_mb=None,
    )
    estimates: selection.PlanEstimates = selection.PlanEstimates(
        selection.ExecutionCost(10.0, 2.0), selection.ExecutionCost(8.0002, 2.0)
    )
    request: selection.SelectionRequest = selection.SelectionRequest(
        scope, estimates, bp.offer, persistence.PersistentFacts()
    )
    decision: selection.PlanSelection = selection.select_execution_plan(request)
    assert decision.frontier == [
        selection.PlanKind.BASELINE,
        selection.PlanKind.COMPILED,
        selection.PlanKind.BLUEPRINT,
    ]
    schedules: Schedules = Schedules(scope.work, bp, None, [], None, [])
    _, fields = render_selection(
        request,
        decision,
        schedules,
        layout={"layout_plans": []},
        persistent={},
        raw_nodes=2,
        canonical_nodes=1,
    )
    assert fields["pareto_frontier"][-1] == "P3_custom_fusion_blueprint"
    assert [row["est_latency_us"] for row in fields["counterfactual_plans"]][-2:] == [
        8.0,
        8.0,
    ]
    assert bp.summary is not None
    assert bp.summary["n_ops_unfused_source"] == "verified_from_dag"
    assert evaluate_blueprint_step_certification(bp.summary)["certified"]
    bp.summary["kernels"][0]["op_ids"].pop()
    assert not evaluate_blueprint_step_certification(bp.summary)["certified"]
    assert selection.select_execution_plan(request).frontier == decision.frontier
