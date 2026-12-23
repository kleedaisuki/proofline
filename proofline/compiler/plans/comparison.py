"""Bind a live fusion manifest to its cost observations and publication fields."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from proofline._native import assessment, selection
from proofline._utils import opt_finite_nonneg
from proofline.compiler.plans.certification import (
    read_blueprint_claims,
    verify_manifest_scope,
)
from proofline.compiler.plans.constraints import (
    _raw_first,
    _strict_opt_bool,
    budget_facts,
)
from proofline.compiler.plans.manifest import _validate_blueprint_completeness


@dataclass(frozen=True)
class CapturedBlueprint:
    # Only the native offer participates in whole-plan selection. The two
    # mutable dictionaries belong to the legacy host input and output adapters.
    offer: selection.BlueprintOffer
    source: dict[str, Any]
    summary: dict[str, Any] | None
    structurally_feasible: bool


def _project_manifest(
    raw: dict[str, Any],
    verified: dict[str, Any],
    backward: bool,
    evaluation: bool,
) -> dict[str, Any]:
    phase: Any = raw.get("phase")
    if not isinstance(phase, str) or not phase.strip():
        phase = "fwd_bwd" if backward else "fwd"
    declared: Any = raw.get("n_ops_unfused")
    count_source: str = "declared" if declared is not None else "missing"
    if declared is None and verified["manifest_complete"]:
        declared = verified["n_covered_ops"]
        count_source = "verified_from_dag"
    step: Any = raw.get("training_step_summary")
    summary: dict[str, Any] = {
        "status": raw.get("status"),
        "phase": phase,
        "eval_mode": raw.get("eval_mode") if isinstance(raw.get("eval_mode"), bool) else evaluation,
        "trace_error": raw.get("trace_error"),
        "generated": verified["generated"],
        "manifest_complete": verified["manifest_complete"],
        "completeness_errors": verified["completeness_errors"],
        "partial_opportunities_only": verified["partial_only"],
        "n_infeasible_kernels": verified["n_infeasible_kernels"],
        "n_ops_unfused": declared,
        "n_ops_unfused_source": count_source,
        "n_kernels_fused": raw.get("n_kernels_fused"),
        "HBM_reduction_x": raw.get("HBM_reduction_x"),
        "training_step_summary": dict(step) if isinstance(step, dict) else step,
    }
    for key in ("HBM_unfused_MB", "HBM_fused_MB", "T_unfused_est_us", "T_fused_est_us"):
        summary[key] = raw.get(key)
        if key + "_raw" in raw:
            summary[key + "_raw"] = raw[key + "_raw"]
    for key in ("kernels", "backward_kernels", "eval_cached_subgraphs", "warnings"):
        summary[key] = raw.get(key, [])
    return summary


def capture_blueprint(
    record: Any,
    *,
    backward: bool,
    evaluation: bool,
    required: set[int],
    universe: set[int],
    invalid: set[int],
) -> CapturedBlueprint:
    """Decode and validate the captured manifest before passing it to other consumers."""
    raw: dict[str, Any] = record if isinstance(record, dict) else {}
    has_work: bool = bool(required or invalid)
    validation: dict[str, Any] = _validate_blueprint_completeness(
        raw,
        include_backward=backward,
        raw_dag_has_work=has_work,
        eval_mode=evaluation,
        required_dag_op_ids=required,
        all_dag_op_ids=universe,
        invalid_dag_op_ids=invalid,
    )
    summary: dict[str, Any] = _project_manifest(raw, validation, backward, evaluation)
    step: Any = raw.get("training_step_summary")
    ts: dict[str, Any] = step if isinstance(step, dict) else {}
    claims: assessment.BlueprintClaims = read_blueprint_claims(
        raw,
        include_backward=backward,
        has_work=has_work,
        whole_plan_feasible=validation["whole_plan_feasible"],
    )
    if not validation["generated"]:
        claims.budget = budget_facts(raw, None, include_backward=backward)

    # A nonempty verified partition carries the same kernel lists, counts,
    # phase and work into its projection. An empty capture can acquire work
    # obligations from a standalone reader interpreting positive timings or
    # externally supplied IDs. Re-evaluate those two distinct scopes only.
    replay: selection.ManifestReplay | None = None
    if not has_work and validation["whole_plan_feasible"]:
        _, external_work, external_ok = verify_manifest_scope(summary, validation)
        standalone_backward, standalone_work, standalone_ok = verify_manifest_scope(summary)
        claims.has_work = external_work
        replay = selection.ManifestReplay(
            matches_dag=external_ok,
            portable=standalone_ok,
            portable_backward=standalone_backward,
            portable_has_work=standalone_work,
        )
    valid, flag = _strict_opt_bool(raw, "bounds_consistent")
    offer: selection.BlueprintOffer = selection.BlueprintOffer(
        claims=claims,
        generated=validation["generated"],
        manifest_complete=validation["manifest_complete"],
        upstream_bounds_ok=valid and flag is not False,
        step_unfused_mb=opt_finite_nonneg(_raw_first(ts, "total_hbm_unfused_mb_raw", "total_hbm_unfused_mb")),
        step_fused_mb=opt_finite_nonneg(_raw_first(ts, "total_hbm_fused_mb_raw", "total_hbm_fused_mb")),
        replay=replay,
    )
    return CapturedBlueprint(offer, raw, summary, claims.whole_plan_feasible)


def no_blueprint() -> CapturedBlueprint:
    offer: selection.BlueprintOffer = selection.BlueprintOffer(
        claims=assessment.BlueprintClaims(),
        generated=False,
        manifest_complete=False,
        upstream_bounds_ok=True,
        step_unfused_mb=None,
        step_fused_mb=None,
        replay=None,
    )
    return CapturedBlueprint(offer, {}, None, False)
