"""A saved training blueprint and its projected assessment carry distinct lifetimes."""

from typing import Any

from proofline._native.assessment import BlueprintClaims, certify_blueprint
from proofline.compiler.plans.certification import (
    blueprint_claims,
    evaluate_blueprint_step_certification,
)
from proofline.compiler.plans.manifest import _validate_blueprint_completeness


def test_replay_preserves_identity_and_reevaluates_the_budget() -> None:
    op: int = 2**80 + 17
    summary: dict[str, Any] = {
        "t_step_unfused_us": 6.0,
        "t_step_fused_us": 3.0,
        "total_hbm_fused_mb": 3.0,
        "total_hbm_unfused_mb": 6.0,
        "saved_activations_planned_mb": 3.0,
        "saved_activations_unfused_mb": 6.0,
        "memory_budget_exceeded": False,
        "t_bwd_fused_overlapped_us": 2.0,
        "t_bwd_fused_serial_us": 2.0,
        "n_bwd_kernels": 1,
    }
    report: dict[str, Any] = {
        "status": "ok",
        "phase": "train",
        "n_ops_unfused": 1,
        "kernels": [
            {"kernel_id": "a", "op_ids": [op], "infeasible": False, "T_fused_us": 1.0}
        ],
        "backward_kernels": [{"kernel_id": "b", "t_est_us": 2.0, "infeasible": False}],
        "T_fused_est_us": 1.0,
        "T_unfused_est_us": 2.0,
        "HBM_fused_MB": 1.0,
        "HBM_unfused_MB": 2.0,
        "certified_feasible": True,
        "bounds_consistent": True,
        "training_step_summary": summary,
    }
    external: dict[str, Any] = _validate_blueprint_completeness(
        report,
        include_backward=True,
        raw_dag_has_work=True,
        eval_mode=False,
        required_dag_op_ids={op},
        all_dag_op_ids={op},
    )
    captured: BlueprintClaims = blueprint_claims(report, external)
    summary["memory_budget_mb"] = 4.0
    replay: dict[str, Any] = evaluate_blueprint_step_certification(report, external)
    assert replay["certified"] and replay["candidate_budget_ok"]
    assert not replay["baseline_budget_ok"] and replay["step_speedup_x"] is None
    assert certify_blueprint(captured).step_speedup_x == 2.0

    # A different operation with the same count is acceptable to a standalone
    # reader but conflicts with the original capture's external coverage.
    report["kernels"][0]["op_ids"] = [op + 1]
    assert evaluate_blueprint_step_certification(report)["certified"]
    assert not evaluate_blueprint_step_certification(report, external)["certified"]
    report["kernels"][0]["op_ids"] = [op]
    summary["t_bwd_fused_overlapped_us_raw"] = 2.1
    assert not evaluate_blueprint_step_certification(report)["certified"]
