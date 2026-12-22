"""Reconcile declared graph coverage with emitted kernel and activation records."""

from __future__ import annotations

import math
import sys
from typing import Any

from proofline._native import op_coverage
from proofline._native import step_bounds as native
from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.compiler.plans.constraints import (
    _BACKWARD_TIMINGS,
    _EVAL_IMPLIED_BP_PHASES,
    _FWD_BP_PHASES,
    _TRAIN_BP_PHASES,
    _TRAIN_IMPLIED_BP_PHASES,
    _is_bounds_consistent,
    _is_valid_training_step_summary,
    _raw_disp_pair_consistent,
    _raw_first,
    _strict_opt_bool,
)


def _phase_totals(record: dict[str, Any], step: bool) -> native.PhaseTotals:
    time: str = "t_step_{}_us" if step else "T_{}_est_us"
    traffic: str = "total_hbm_{}_mb" if step else "HBM_{}_MB"

    def read(key: str) -> float | None:
        return _opt_finite_nonneg(_raw_first(record, key + "_raw", key))

    fused: str = time.format("fused")
    return native.PhaseTotals(
        native.Duration(read(fused), record.get(fused + "_raw") is not None),
        read(time.format("unfused")),
        read(traffic.format("fused")),
        read(traffic.format("unfused")),
    )


def _check_step(
    bp: dict[str, Any],
    ts: dict[str, Any],
    has_work: bool,
    backward_count: int,
    latencies: list[float],
    raw_latencies: list[float],
    errors: list[str],
) -> None:
    explicit_zero: bool = not isinstance(ts.get("n_bwd_kernels"), bool) and ts.get("n_bwd_kernels") == 0
    durations: list[native.Duration] = []
    for display in _BACKWARD_TIMINGS:
        raw: str = display + "_raw"
        for key in (raw, display):
            if ts.get(key) is not None and _opt_finite_nonneg(ts[key]) is None:
                errors.append(f"invalid_bwd_time_field({key})")
        if raw in ts and ts[raw] is None and ts.get(display) is not None:
            errors.append(f"null_raw_with_display_bwd_time({raw})")
        if not _raw_disp_pair_consistent(ts, raw, display):
            errors.append(f"raw_display_bwd_time_mismatch({raw})")
        duration: float | None = _opt_finite_nonneg(_raw_first(ts, raw, display))
        durations.append(native.Duration(duration, ts.get(raw) is not None))
        if (raw in ts and _opt_finite_nonneg(ts[raw]) != 0) or (
            ts.get(display) is not None and _opt_finite_nonneg(ts[display]) != 0
        ):
            explicit_zero = False
    overlapped, serial, dx, dw = durations
    total: float | None
    try:
        total = math.fsum(latencies)
    except OverflowError:
        total = None
    schedule: native.BackwardSchedule = native.BackwardSchedule(
        overlapped,
        serial,
        dx,
        dw,
        backward_count,
        len(latencies) - len(raw_latencies),
        max(latencies, default=None),
        max(raw_latencies, default=None),
        total,
        explicit_zero and overlapped.us == 0,
    )
    facts: native.StepBounds = native.StepBounds(
        has_work,
        _phase_totals(bp, False),
        _phase_totals(ts, True),
        schedule,
        bp.get("T_unfused_est_us_raw") is not None or bp.get("T_unfused_est_us") is not None,
        bp.get("HBM_unfused_MB_raw") is not None or bp.get("HBM_unfused_MB") is not None,
    )
    for violation in native.verify_step_bounds(facts):
        code: str = violation.code
        if violation.actual is not None:
            operator: str = "+" if code == "training_step_required_seq_sum_overflow" else "<"
            code = f"{code}({violation.actual}{operator}{violation.required})"
        errors.append(code)


def _coverage(
    cached: Any,
    kernels: list[Any],
    declared: int | None,
    required: set[int] | None,
    universe: set[int] | None,
    allow_hoist: bool,
    has_work: bool,
    errors: list[str],
) -> tuple[op_coverage.OperationCoverage, dict[int, str], list[int]]:
    if cached is not None and not isinstance(cached, list):
        errors.append("invalid_nonlist_eval_cached_subgraphs")
    groups: list[Any] = cached if isinstance(cached, list) else []
    # The report count is a cardinality rather than an allocation request.
    # An unrepresentable count necessarily mismatches this in-memory manifest.
    coverage, original = op_coverage.read_coverage(
        has_work,
        allow_hoist,
        min(declared, sys.maxsize) if declared is not None else None,
        required,
        universe,
        groups,
        kernels,
    )
    if coverage.cache_forbidden:
        errors.append("eval_cached_subgraphs_forbidden_outside_eval_forward_mode")

    def diagnostic(failure: op_coverage.GroupFailure, *, cache: bool) -> str:
        index: int = failure.group
        prefix: str = "eval_cached" if cache else "fwd_kernel"
        if failure.reason == op_coverage.CoverageError.EMPTY:
            if not cache:
                return f"missing_or_empty_fwd_kernel_op_ids[{index}]"
            if not isinstance(groups[index], dict) or not groups[index]:
                return f"invalid_eval_cached_subgraph[{index}]"
            return f"empty_eval_cached_op_ids[{index}]"
        if failure.operation is None:
            return f"invalid_{prefix}_op_id[{index}]"
        op: int = original[failure.operation]
        if failure.reason == op_coverage.CoverageError.OUTSIDE_GRAPH:
            return f"{prefix}_op_id_not_in_dag({op})"
        return f"duplicate_{prefix}_op_id({op})"

    errors.extend(diagnostic(failure, cache=True) for failure in coverage.cached_errors)
    forward_errors: dict[int, str] = {
        failure.group: diagnostic(failure, cache=False) for failure in coverage.forward_errors
    }
    return coverage, forward_errors, original


def _validate_blueprint_completeness(
    bp_raw: Any,
    *,
    include_backward: bool,
    raw_dag_has_work: bool,
    eval_mode: bool = True,
    required_dag_op_ids: set[int] | None = None,
    all_dag_op_ids: set[int] | None = None,
    invalid_dag_op_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Validate blueprint manifest completeness, op-ID partition, unique kernel IDs & feasibility once.

    Prevents empty/missing/corrupted kernel lists, duplicate `kernel_id`s or `op_ids`, overlap between
    `kernels` and `eval_cached_subgraphs`, invalid/NaN DAG node work, upstream `certified_feasible=False`
    or `bounds_consistent=False`, or non-bool `infeasible` flags from earning whole-plan feasibility.
    """
    bp_generated = bool(
        isinstance(bp_raw, dict)
        and not bp_raw.get("trace_error")
        and bp_raw.get("status") in ("ok", "optimal", "feasible", "partial")
    )
    if not bp_generated:
        return {
            "generated": False,
            "manifest_complete": False,
            "completeness_errors": ["blueprint_not_generated"],
            "n_infeasible_kernels": 0,
            "whole_plan_feasible": False,
            "partial_only": False,
            "fwd_kernels": [],
            "bwd_kernels": [],
        }

    assert isinstance(bp_raw, dict)
    errors: list[str] = []

    if invalid_dag_op_ids:
        errors.append(f"invalid_dag_node_work({sorted(invalid_dag_op_ids)[:8]})")
    # Strict boolean type validation on upstream certification/bounds flags
    for bflag_k in ("certified_feasible", "bounds_consistent", "fwd_bounds_consistent"):
        bf_ok, bf_v = _strict_opt_bool(bp_raw, bflag_k)
        if not bf_ok:
            errors.append(f"invalid_nonbool_{bflag_k}")
        elif bf_v is False and bflag_k in ("certified_feasible", "bounds_consistent"):
            errors.append(f"upstream_{bflag_k}_false")

    raw_fwd = bp_raw.get("kernels")
    if not isinstance(raw_fwd, list):
        errors.append("missing_or_nonlist_fwd_kernels")
        fwd_ks: list[Any] = []
    else:
        fwd_ks = raw_fwd

    decl_n_fwd = bp_raw.get("n_kernels_fused")
    if decl_n_fwd is not None:
        if isinstance(decl_n_fwd, bool) or not isinstance(decl_n_fwd, int) or decl_n_fwd < 0:
            errors.append("invalid_declared_n_kernels_fused")
        elif len(fwd_ks) != decl_n_fwd:
            errors.append(f"fwd_kernel_count_mismatch(declared={decl_n_fwd}, actual={len(fwd_ks)})")

    decl_n_ops = bp_raw.get("n_ops_unfused")
    if decl_n_ops is not None and (isinstance(decl_n_ops, bool) or not isinstance(decl_n_ops, int) or decl_n_ops < 0):
        errors.append("invalid_declared_n_ops_unfused")
        decl_n_ops = None
    if all_dag_op_ids is not None and decl_n_ops is not None:
        if decl_n_ops < len(required_dag_op_ids or ()):
            errors.append(
                f"declared_n_ops_below_dag_work(declared={decl_n_ops}, required={len(required_dag_op_ids or ())})"
            )
        if decl_n_ops > len(all_dag_op_ids):
            errors.append(f"declared_n_ops_exceeds_dag(declared={decl_n_ops}, dag={len(all_dag_op_ids)})")

    # Enforce explicit execution-scope phase allowlist & eval_mode consistency (including `eval` & `inference`)
    if "phase" in bp_raw and bp_raw.get("phase") is not None:
        raw_phase_chk = bp_raw.get("phase")
        if not isinstance(raw_phase_chk, str) or not raw_phase_chk.strip():
            errors.append(f"invalid_blueprint_phase({raw_phase_chk!r})")
        else:
            rp_low = raw_phase_chk.strip().lower()
            expected_phases = _TRAIN_BP_PHASES if include_backward else _FWD_BP_PHASES
            if rp_low not in expected_phases:
                errors.append(f"blueprint_phase_contradicts_scope({raw_phase_chk!r})")
            elif (rp_low in _EVAL_IMPLIED_BP_PHASES and not bool(eval_mode)) or (
                rp_low in _TRAIN_IMPLIED_BP_PHASES and bool(eval_mode)
            ):
                errors.append(f"blueprint_phase_eval_mismatch({raw_phase_chk!r})")
    if "eval_mode" in bp_raw and bp_raw.get("eval_mode") is not None:
        if not isinstance(bp_raw.get("eval_mode"), bool):
            errors.append("invalid_nonbool_eval_mode")
        elif bp_raw.get("eval_mode") is not bool(eval_mode):
            errors.append(
                f"blueprint_eval_mode_contradicts_scope({bp_raw.get('eval_mode')!r}!=expected_{bool(eval_mode)})"
            )

    coverage, forward_errors, original = _coverage(
        bp_raw.get("eval_cached_subgraphs"),
        fwd_ks,
        decl_n_ops,
        required_dag_op_ids,
        all_dag_op_ids,
        eval_mode and not include_backward,
        raw_dag_has_work,
        errors,
    )
    seen_kernels: set[str] = set()
    forward: op_coverage.KernelLedger = op_coverage.read_ledger(fwd_ks, "fwd", seen_kernels, forward_errors)
    errors.extend(forward.errors)
    n_infeasible: int = forward.infeasible

    if coverage.overlap:
        overlap_ids: list[int] = sorted(original[i] for i in coverage.overlap)
        errors.append(f"fwd_kernel_and_eval_cache_overlap({overlap_ids[:8]})")
    if coverage.missing_forward:
        errors.append("empty_fwd_kernels_for_nonempty_dag")
    elif coverage.missing:
        missing_ops: list[int] = sorted(original[i] for i in coverage.missing)
        errors.append(f"uncovered_dag_op_ids({missing_ops[:8]})")
    if coverage.missing_declaration:
        errors.append("missing_declared_n_ops_unfused_without_dag")
    if coverage.size_mismatch:
        errors.append(f"op_coverage_count_mismatch(covered={coverage.covered}, declared={decl_n_ops})")

    # Reject any explicitly supplied invalid forward cost field AND enforce required fused forward costs when work exists
    for _fc_k in (
        "T_fused_est_us_raw",
        "T_fused_est_us",
        "T_unfused_est_us_raw",
        "T_unfused_est_us",
        "HBM_fused_MB_raw",
        "HBM_fused_MB",
        "HBM_unfused_MB_raw",
        "HBM_unfused_MB",
    ):
        if _fc_k in bp_raw and bp_raw[_fc_k] is not None and _opt_finite_nonneg(bp_raw[_fc_k]) is None:
            errors.append(f"invalid_fwd_cost_field({_fc_k})")
    for _req_rk, _req_dk, _req_lbl in (
        ("T_fused_est_us_raw", "T_fused_est_us", "T_fused_est_us"),
        ("HBM_fused_MB_raw", "HBM_fused_MB", "HBM_fused_MB"),
    ):
        _has_req_d = (_req_rk in bp_raw and bp_raw[_req_rk] is not None) or (
            _req_dk in bp_raw and bp_raw[_req_dk] is not None
        )
        _val_req = _opt_finite_nonneg(_raw_first(bp_raw, _req_rk, _req_dk))
        if raw_dag_has_work or len(fwd_ks) > 0:
            if _val_req is None:
                errors.append(f"missing_or_null_raw_{_req_lbl}")
        elif _has_req_d and _val_req is None:
            errors.append(f"null_raw_with_display_{_req_lbl}")
    for _base_rk, _base_dk, _base_lbl in (
        ("T_fused_est_us_raw", "T_fused_est_us", "T_fused_est_us"),
        ("HBM_fused_MB_raw", "HBM_fused_MB", "HBM_fused_MB"),
        ("T_unfused_est_us_raw", "T_unfused_est_us", "T_unfused_est_us"),
        ("HBM_unfused_MB_raw", "HBM_unfused_MB", "HBM_unfused_MB"),
    ):
        if not _raw_disp_pair_consistent(bp_raw, _base_rk, _base_dk):
            errors.append(f"raw_display_fwd_cost_mismatch({_base_lbl})")
    for _base_rk, _base_dk, _base_lbl in (
        ("T_unfused_est_us_raw", "T_unfused_est_us", "T_unfused_est_us"),
        ("HBM_unfused_MB_raw", "HBM_unfused_MB", "HBM_unfused_MB"),
    ):
        if (_base_rk in bp_raw and bp_raw[_base_rk] is None) and (_base_dk in bp_raw and bp_raw[_base_dk] is not None):
            errors.append(f"null_raw_with_display_{_base_lbl}")

    bwd_ks: list[Any] = []
    if include_backward:
        raw_bwd: Any = bp_raw.get("backward_kernels")
        if not isinstance(raw_bwd, list):
            errors.append("missing_or_nonlist_backward_kernels")
        else:
            bwd_ks = raw_bwd
        backward: op_coverage.KernelLedger = op_coverage.read_ledger(bwd_ks, "bwd", seen_kernels, {})
        errors.extend(backward.errors)
        n_infeasible += backward.infeasible
    fwd_time: float | None = _opt_finite_nonneg(_raw_first(bp_raw, "T_fused_est_us_raw", "T_fused_est_us"))
    peak: float | None = max(forward.timings, default=None)
    if fwd_time is not None and peak is not None and not _is_bounds_consistent(fwd_time, peak, has_work=peak > 0):
        errors.append(f"fwd_total_below_single_kernel({fwd_time}<{peak})")

    if include_backward:
        ts_raw = bp_raw.get("training_step_summary")
        if ts_raw is None:
            if raw_dag_has_work or len(bwd_ks) > 0:
                errors.append("missing_training_step_summary")
        elif not isinstance(ts_raw, dict):
            errors.append("invalid_non_dict_training_step_summary")
        if isinstance(ts_raw, dict):
            if (raw_dag_has_work or len(bwd_ks) > 0) and not _is_valid_training_step_summary(ts_raw):
                errors.append("incomplete_or_invalid_training_step_summary")
            if "n_fwd_kernels" in ts_raw:
                nf_ts = ts_raw["n_fwd_kernels"]
                if isinstance(nf_ts, bool) or not isinstance(nf_ts, int) or nf_ts != len(fwd_ks):
                    errors.append("training_summary_n_fwd_mismatch")
            if "n_bwd_kernels" in ts_raw:
                nb_ts = ts_raw["n_bwd_kernels"]
                if isinstance(nb_ts, bool) or not isinstance(nb_ts, int) or nb_ts != len(bwd_ks):
                    errors.append("training_summary_n_bwd_mismatch")
            _check_step(
                bp_raw,
                ts_raw,
                raw_dag_has_work,
                len(bwd_ks),
                backward.timings,
                backward.raw,
                errors,
            )
        elif raw_dag_has_work and not bwd_ks:
            errors.append("missing_backward_kernels_for_training_work")
    else:
        # Bidirectional scope consistency: forward-only request rejects non-empty backward kernels or training summary
        raw_bwd_fwd = bp_raw.get("backward_kernels")
        if raw_bwd_fwd is not None:
            if not isinstance(raw_bwd_fwd, list):
                errors.append("invalid_nonlist_backward_kernels_in_forward_scope")
            elif len(raw_bwd_fwd) > 0:
                errors.append("unexpected_backward_kernels_in_forward_scope")
                for bk_f in raw_bwd_fwd:
                    if isinstance(bk_f, dict) and bk_f.get("infeasible") is True:
                        n_infeasible += 1
        if bp_raw.get("training_step_summary") is not None:
            errors.append("unexpected_training_step_summary_in_forward_scope")

    manifest_complete = len(errors) == 0
    whole_plan_feasible = bool(
        bp_generated
        and bp_raw.get("status") in ("ok", "optimal", "feasible")
        and manifest_complete
        and n_infeasible == 0
    )
    return {
        "generated": True,
        "include_backward": bool(include_backward),
        "eval_mode": bool(eval_mode),
        "verified_required_op_ids": sorted(required_dag_op_ids) if required_dag_op_ids is not None else None,
        "verified_all_op_ids": sorted(all_dag_op_ids) if all_dag_op_ids is not None else None,
        "manifest_complete": manifest_complete,
        "completeness_errors": errors,
        "n_infeasible_kernels": n_infeasible,
        "whole_plan_feasible": whole_plan_feasible,
        "partial_only": bool(bp_generated and not whole_plan_feasible),
        "n_covered_ops": coverage.covered,
        "fwd_kernels": fwd_ks,
        "bwd_kernels": bwd_ks,
    }
