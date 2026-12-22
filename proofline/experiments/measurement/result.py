"""Resolve statistical and parity evidence after the device context has unwound."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import torch
import torch.nn

from proofline._utils import sanitize_json as _sanitize_json
from proofline.experiments.measurement.contracts import (
    _BENCH_SCHEMA_VERSION,
    _BOUND_MODULE_IDENTITY_KINDS,
    _OFFICIAL_BOOTSTRAP_RESAMPLES,
    _OFFICIAL_BOOTSTRAP_SEED,
    MIN_INFERENCE_BLOCKS,
    MIN_INFERENCE_ITERS,
)
from proofline.experiments.measurement.statistics import (
    _evaluate_bench_decision,
    _paired_bootstrap_stats_with_exact,
    _summarize_samples,
)

from .probe import Probe
from .timing import Samples
from .trial import Trial


def _finalize_parity(trial: Trial, probe: Probe, samples: Samples) -> None:
    # Keep `delayed_mutation_detected` (historical input mutated later) distinct from `timing_phase_mutation_detected` (current timing input mutated.)
    # Sync side-effect parity flags if delayed/post-warmup mutation flipped one side's mutates_input flag
    if probe.parity["baseline_mutates_input"] != probe.parity["candidate_mutates_input"]:
        probe.side_effects_ok = False
        probe.parity["input_side_effect_parity"] = {
            "passed": False,
            "baseline_mutates_input": bool(probe.parity["baseline_mutates_input"]),
            "candidate_mutates_input": bool(probe.parity["candidate_mutates_input"]),
            "reason": (
                f"asymmetric_input_mutation(baseline={probe.parity['baseline_mutates_input']}, "
                f"candidate={probe.parity['candidate_mutates_input']})"
            ),
        }
    elif isinstance(probe.parity.get("input_side_effect_parity"), dict):
        probe.parity["input_side_effect_parity"]["baseline_mutates_input"] = bool(
            probe.parity["baseline_mutates_input"]
        )
        probe.parity["input_side_effect_parity"]["candidate_mutates_input"] = bool(
            probe.parity["candidate_mutates_input"]
        )
        if (
            probe.parity["baseline_mutates_input"]
            and probe.parity["candidate_mutates_input"]
            and probe.parity["input_side_effect_parity"].get("reason") == "ok_neither_mutated"
        ):
            probe.parity["input_side_effect_parity"]["reason"] = "ok_matching_input_mutation_detected_later"

    if (
        trial.check_parity
        and samples.repeated_precision_downcast
        and probe.fp32_status in ("SKIPPED_HIGHER_PRECISION_FP64", "IDENTICAL_TO_SAME_DTYPE", "PASSED")
    ):
        probe.fp32_status = "INTERNAL_DOWNCAST_UNVERIFIED"
        probe.parity["fp32_reference"] = {
            "status": probe.fp32_status,
            "passed": None,
            "output_precision_verified": False,
            "reason": "Post-warmup or timing output leaf downcast below required workload precision.",
        }
        if not isinstance(probe.parity.get("baseline_low_vs_fp32"), dict):
            probe.parity["baseline_low_vs_fp32"] = None

    # Aggregate actual timing-loop output parity evidence
    timing_parity_ok = True
    if trial.check_parity:
        if not samples.timing_parity_checks:
            timing_parity_ok = False
            probe.parity["timing_output_parity"] = {
                "passed": False,
                "reason": "no_timing_outputs_verified",
                "n_iters_checked": 0,
                "n_iters_total": trial.iters,
                "checked_indices": [],
                "coverage": "none",
                "n_tensors": 0,
                "min_n_tensors": 0,
                "max_n_tensors": 0,
                "n_elements_compared": 0,
                "n_numeric_non_tensor_leaves": 0,
                "n_non_tensor_leaves": 0,
                "n_metadata_leaves": 0,
                "min_n_metadata_leaves": 0,
                "max_n_metadata_leaves": 0,
                "output_alias_consistent": False,
                "output_storage_alias_consistent": False,
                "first_alias_mismatch_iter": None,
                "first_storage_alias_mismatch_iter": None,
                "max_abs_diff": None,
                "max_rel_diff": None,
                "max_norm_violation": None,
                "has_nan_or_inf": False,
                "diff_overflow": False,
            }
        else:
            first_fail = next(
                ((idx_f, r_f) for idx_f, r_f in samples.timing_parity_checks if not r_f["passed"]), None
            )
            first_alias_mm = next(
                (
                    idx_a
                    for idx_a, r_a in samples.timing_parity_checks
                    if not r_a.get("output_alias_consistent", True)
                ),
                None,
            )
            first_st_alias_mm = next(
                (
                    idx_a
                    for idx_a, r_a in samples.timing_parity_checks
                    if not r_a.get("output_storage_alias_consistent", True)
                ),
                None,
            )
            timing_parity_ok = (first_fail is None) and (first_alias_mm is None) and (first_st_alias_mm is None)
            any_nan = any(r["has_nan_or_inf"] for _, r in samples.timing_parity_checks)
            any_ovf = any(r["diff_overflow"] for _, r in samples.timing_parity_checks)
            any_nv_none = any(r.get("max_norm_violation") is None for _, r in samples.timing_parity_checks)
            max_abs_vals = [
                r["max_abs_diff"] for _, r in samples.timing_parity_checks if r.get("max_abs_diff") is not None
            ]
            max_rel_vals = [
                r["max_rel_diff"] for _, r in samples.timing_parity_checks if r.get("max_rel_diff") is not None
            ]
            max_nv_vals = [
                r["max_norm_violation"]
                for _, r in samples.timing_parity_checks
                if r.get("max_norm_violation") is not None
            ]
            min_ev_rec = min(
                (r for _, r in samples.timing_parity_checks),
                key=lambda r: r["n_elements_compared"] + r["n_numeric_non_tensor_leaves"],
            )
            probe.parity["timing_output_parity"] = {
                "passed": timing_parity_ok,
                "reason": (
                    "ok"
                    if timing_parity_ok
                    else (
                        f"iter_{first_fail[0]}: {first_fail[1]['reason']}"
                        if first_fail is not None
                        else "inconsistent_output_aliasing"
                    )
                ),
                "n_iters_checked": len(samples.timing_parity_checks),
                "n_iters_total": trial.iters,
                "checked_indices": [idx_c for idx_c, _ in samples.timing_parity_checks],
                "coverage": "full" if len(samples.timing_parity_checks) == trial.iters else "sampled",
                "n_tensors": min_ev_rec["n_tensors"],
                "min_n_tensors": min(r["n_tensors"] for _, r in samples.timing_parity_checks),
                "max_n_tensors": max(r["n_tensors"] for _, r in samples.timing_parity_checks),
                "n_elements_compared": min_ev_rec["n_elements_compared"],
                "n_numeric_non_tensor_leaves": min_ev_rec["n_numeric_non_tensor_leaves"],
                "n_non_tensor_leaves": min_ev_rec["n_numeric_non_tensor_leaves"],
                "n_metadata_leaves": min_ev_rec["n_metadata_leaves"],
                "min_n_metadata_leaves": min(r["n_metadata_leaves"] for _, r in samples.timing_parity_checks),
                "max_n_metadata_leaves": max(r["n_metadata_leaves"] for _, r in samples.timing_parity_checks),
                "output_alias_consistent": bool(first_alias_mm is None),
                "first_alias_mismatch_iter": first_alias_mm,
                "output_storage_alias_consistent": bool(first_st_alias_mm is None),
                "first_storage_alias_mismatch_iter": first_st_alias_mm,
                "max_abs_diff": max(max_abs_vals) if (max_abs_vals and not (any_nan or any_ovf)) else None,
                "max_rel_diff": max(max_rel_vals) if (max_rel_vals and not (any_nan or any_ovf)) else None,
                "max_norm_violation": max(max_nv_vals)
                if (max_nv_vals and not (any_nan or any_ovf or any_nv_none))
                else None,
                "has_nan_or_inf": any_nan,
                "diff_overflow": any_ovf,
            }

    # Finalize parity status (explicitly surface baseline_low_vs_fp32 drift — NEVER clean PASSED/MEASURED)
    base_low_f32_rec = probe.parity.get("baseline_low_vs_fp32")
    base_low_f32_failed = bool(isinstance(base_low_f32_rec, dict) and base_low_f32_rec.get("passed") is False)
    probe.parity["baseline_fp32_drift"] = base_low_f32_failed
    if trial.check_parity:
        same_ok = bool((probe.parity["same_dtype"] or {}).get("passed"))
        if (
            not same_ok
            or not samples.post_warmup_ok
            or not timing_parity_ok
            or not probe.side_effects_ok
            or probe.fp32_status in ("FAILED", "ERROR")
        ):
            probe.parity["passed"] = False
            probe.parity["status"] = "FAILED"
        elif probe.fp32_status in ("UNSUPPORTED", "INTERNAL_DOWNCAST_UNVERIFIED"):
            probe.parity["passed"] = True
            probe.parity["status"] = "PASSED_SAME_DTYPE_ONLY"
        elif base_low_f32_failed:
            probe.parity["passed"] = True
            probe.parity["status"] = "PASSED_BASELINE_FP32_DRIFT"
        else:
            probe.parity["passed"] = True
            probe.parity["status"] = "PASSED"


def report(trial: Trial, probe: Probe, samples: Samples) -> dict[str, Any]:
    _finalize_parity(trial, probe, samples)
    summary_overflow = False
    try:
        base_stats = _summarize_samples(samples.base_samples)
        cand_stats = _summarize_samples(samples.cand_samples)
    except ArithmeticError:
        summary_overflow = True
        base_stats = {
            "n": len(samples.base_samples),
            "min_us": None,
            "median_us": None,
            "median_us_raw": None,
            "mean_us": None,
            "mean_us_raw": None,
            "std_us": None,
            "p95_us": None,
            "worst_us": None,
        }
        cand_stats = {
            "n": len(samples.cand_samples),
            "min_us": None,
            "median_us": None,
            "median_us_raw": None,
            "mean_us": None,
            "mean_us_raw": None,
            "std_us": None,
            "p95_us": None,
            "worst_us": None,
        }
    paired, obs_reg_frac, reg_ci_frac = _paired_bootstrap_stats_with_exact(
        samples.base_samples,
        samples.cand_samples,
        n_resamples=_OFFICIAL_BOOTSTRAP_RESAMPLES,
        rng_seed=_OFFICIAL_BOOTSTRAP_SEED,
    )
    if summary_overflow:
        paired["timing_valid"] = False
        paired["reason"] = "sample_summary_arithmetic_overflow"

    side_stream_escaped = (
        (
            samples.side_stream_escape_hits > trial.policy.shared_gpu_allowed_hits
            or samples.side_stream_severe_hits >= 1
        )
        if trial.allow_shared
        else (samples.side_stream_escape_hits >= 1)
    )
    rng_isolation_intact = not (
        trial.rng_tracker.get("cuda_lazy_init_crossed")
        or trial.rng_tracker.get("cuda_rng_restore_failed")
        or trial.rng_tracker.get("mps_rng_capture_failed")
        or trial.rng_tracker.get("mps_rng_restore_failed")
        or trial.rng_tracker.get("rng_restore_failed")
    )
    if probe.escaped:
        paired["timing_valid"] = False
        paired["reason"] = "cross_device_async_work_or_output_escaped_target_device"
    elif not samples.cross_device_audit_complete:
        paired["timing_valid"] = False
        paired["reason"] = "cross_device_audit_probe_failed_or_incomplete"
    elif side_stream_escaped:
        paired["timing_valid"] = False
        paired["reason"] = "side_stream_work_escaped_timed_stream"
    elif samples.delayed_mutation_detected:
        paired["timing_valid"] = False
        paired["reason"] = "delayed_historical_input_mutation_detected"
    elif samples.timing_phase_mutation_detected:
        paired["timing_valid"] = False
        paired["reason"] = "current_input_mutation_detected_during_timing"
    elif not samples.history_audit_complete:
        paired["timing_valid"] = False
        paired["reason"] = "compact_history_audit_unverified_storage_or_container_lifecycle"
    elif not rng_isolation_intact:
        paired["timing_valid"] = False
        paired["reason"] = "rng_isolation_boundary_crossed_or_restore_failed"

    # 4. Orthogonal Decisions via shared pure `_evaluate_bench_decision` on exact rational regression & unrounded CI (incl. producer workload binding.)
    timing_valid = bool(paired["timing_valid"])
    parity_status = probe.parity["status"]
    parity_ok = (not trial.check_parity) or (probe.parity["passed"] is True)
    ab_ba_balanced = bool(paired.get("ab_ba_balanced", False))
    producer_workload_bound = bool(
        trial.identity.get("baseline_identity_kind") in _BOUND_MODULE_IDENTITY_KINDS
        and trial.identity.get("baseline_param_digest") is not None
        and trial.identity.get("candidate_identity_kind") in _BOUND_MODULE_IDENTITY_KINDS
        and trial.identity.get("candidate_structure_digest") is not None
    )

    dec = _evaluate_bench_decision(
        check_parity=trial.check_parity,
        parity_ok=parity_ok,
        parity_status=parity_status,
        timing_valid=timing_valid,
        iters=trial.iters,
        ab_ba_balanced=ab_ba_balanced,
        n_balanced_blocks=int(paired.get("n_balanced_blocks", trial.iters // 2)),
        target_isolation=samples.target_isolation,
        max_regression_pct=trial.regression_limit,
        regression_pct_raw=paired.get("regression_pct_raw"),
        speedup_ci95_x_raw=paired.get("speedup_ci95_x_raw"),
        regression_ci95_pct_raw=paired.get("regression_ci95_pct_raw"),
        conflicting_metrics=bool(paired.get("conflicting_metrics", False)),
        sign_test_p=paired.get("block_sign_test_p"),
        sign_pos=int(paired.get("block_sign_pos", 0)),
        sign_neg=int(paired.get("block_sign_neg", 0)),
        regression_pct_frac=obs_reg_frac,
        regression_ci95_frac=reg_ci_frac,
        workload_bound=producer_workload_bound,
    )
    paired["statistically_distinguishable"] = dec["statistically_distinguishable"]
    reg_gate_3state = dec["regression_gate_status"]
    point_reg_ok = dec["point_estimate_regression_ok"]
    confidence_reg_ok = dec["confidence_regression_ok"]
    perf_verdict = dec["performance_verdict"]
    top_verdict = dec["verdict"]
    evidence_tier = dec["evidence_tier"]
    speedup_valid = dec["speedup_valid"]
    point_gate_passed = dec["point_gate_passed"]
    confidence_gate_passed = dec["confidence_gate_passed"]
    gate_passed = dec["gate_passed"]

    return _sanitize_json(
        {
            "ok": True,
            "schema_version": _BENCH_SCHEMA_VERSION,
            "label_baseline": trial.label_baseline,
            "label_candidate": trial.label_candidate,
            "workload_identity": trial.identity,
            "target_isolation": samples.target_isolation,
            "verdict": top_verdict,
            "performance_verdict": perf_verdict,
            "parity_status": parity_status,
            "regression_gate_status": reg_gate_3state,
            "point_gate_passed": point_gate_passed,
            "confidence_gate_passed": confidence_gate_passed,
            "gate_passed": gate_passed,
            "parity_passed": probe.parity["passed"],
            "speedup_valid": speedup_valid,
            "evidence_tier": evidence_tier,
            "environment": {
                "backend": str(trial.device.target),
                "device_name": samples.dev_name,
                "torch_version": torch.__version__,
                "cuda_version": getattr(torch.version, "cuda", None),
                "dtype": str(trial.dtype),
                "dtype_canonical": trial.dtype_key,
                "torch_dtype": str(trial.torch_dtype),
                "eval_mode": trial.eval_mode,
                "allow_shared_gpu": trial.allow_shared,
                "idle_gate": trial.device.idle_message,
                "idle_limits": list(trial.device.idle_limits),
                "measurement_policy": asdict(trial.policy),
                "idle_gate_status": trial.device.idle_status,
                "idle_gate_device_index": trial.device.idle_index,
                "timing_boundary_contract": "single_device_current_stream_with_heuristic_post_event_drain_audit",
                "drain_audit_is_heuristic": True,
                "rng_isolation_intact": rng_isolation_intact,
                "cuda_lazy_init_crossed": bool(trial.rng_tracker.get("cuda_lazy_init_crossed", False)),
                "cuda_rng_restore_failed": bool(trial.rng_tracker.get("cuda_rng_restore_failed", False)),
                "mps_rng_capture_failed": bool(trial.rng_tracker.get("mps_rng_capture_failed", False)),
                "mps_rng_restore_failed": bool(trial.rng_tracker.get("mps_rng_restore_failed", False)),
                "rng_restore_failed": bool(trial.rng_tracker.get("rng_restore_failed", False)),
                "l2_cache_bytes_hw": samples.l2_bytes_hw,
                "l2_flush_enabled": bool(samples.l2_flush_bytes > 0),
                "cache_perturbation_status": samples.l2_note,
                "l2_flush_bytes": samples.l2_flush_bytes,
                "l2_coverage_ratio_vs_hw": round(samples.l2_flush_bytes / float(samples.l2_bytes_hw), 2)
                if (samples.l2_bytes_hw and samples.l2_flush_bytes > 0)
                else None,
                "side_stream_escape_detected": side_stream_escaped,
                "cross_device_escape_detected": probe.escaped,
                "cross_device_audit_complete": samples.cross_device_audit_complete,
                "post_warmup_mutation_detected": samples.post_warmup_mutation_detected,
                "timing_phase_mutation_detected": samples.timing_phase_mutation_detected,
                "delayed_mutation_detected": samples.delayed_mutation_detected,
                "history_audit_complete": samples.history_audit_complete,
                "history_audit_mode": (
                    "hybrid_strong_then_compact"
                    if (samples.history_used_strong and samples.history_used_compact)
                    else (
                        "compact_weakref_sha256"
                        if (samples.history_used_compact or samples.use_compact_history)
                        else "full_strong_snapshot"
                    )
                ),
                "interleaved_ab_ba": True,
                "ab_ba_balanced": ab_ba_balanced,
                "ab_pairs": samples.ab_count,
                "ba_pairs": samples.ba_count,
                "warmup": trial.warmup,
                "iters": trial.iters,
                "min_inference_iters": MIN_INFERENCE_ITERS,
                "min_inference_blocks": MIN_INFERENCE_BLOCKS,
                "seed": trial.seed,
            },
            "parity": probe.parity,
            "raw_samples_us": {
                "baseline": list(samples.base_samples),
                "candidate": list(samples.cand_samples),
            },
            "baseline_us": base_stats,
            "candidate_us": cand_stats,
            "paired_comparison": {
                **paired,
                "primary_estimand": "median_speedup_ratio(median_base/median_cand)",
                "delta_median_pct": paired.get("regression_pct"),
                "max_regression_pct": trial.regression_limit,
                "point_estimate_regression_ok": point_reg_ok,
                "confidence_regression_ok": confidence_reg_ok,
                "direction": "lower_is_better",
            },
        }
    )
