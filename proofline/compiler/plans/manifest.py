"""Reconcile declared graph coverage with emitted kernel and activation records."""

from __future__ import annotations

import math
from typing import Any

from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.compiler.plans.constraints import (
    _EVAL_IMPLIED_BP_PHASES,
    _FWD_BP_PHASES,
    _TRAIN_BP_PHASES,
    _TRAIN_IMPLIED_BP_PHASES,
    _is_bounds_consistent,
    _is_valid_training_step_summary,
    _kernel_has_raw_lat,
    _raw_disp_pair_consistent,
    _raw_first,
    _strict_opt_bool,
    _validate_kernel_lat_entry,
)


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
            elif rp_low in _EVAL_IMPLIED_BP_PHASES and not bool(eval_mode):
                errors.append(f"blueprint_phase_eval_mismatch({raw_phase_chk!r})")
            elif rp_low in _TRAIN_IMPLIED_BP_PHASES and bool(eval_mode):
                errors.append(f"blueprint_phase_eval_mismatch({raw_phase_chk!r})")
    if "eval_mode" in bp_raw and bp_raw.get("eval_mode") is not None:
        if not isinstance(bp_raw.get("eval_mode"), bool):
            errors.append("invalid_nonbool_eval_mode")
        elif bp_raw.get("eval_mode") is not bool(eval_mode):
            errors.append(
                f"blueprint_eval_mode_contradicts_scope({bp_raw.get('eval_mode')!r}!=expected_{bool(eval_mode)})"
            )

    # Extract validated eval-cached op IDs (strictly forbidden in non-eval or training mode)
    covered_cache_ids: set[int] = set()
    eval_cache_valid = True
    raw_cached = bp_raw.get("eval_cached_subgraphs")
    if raw_cached is not None and not isinstance(raw_cached, list):
        eval_cache_valid = False
        errors.append("invalid_nonlist_eval_cached_subgraphs")
    elif isinstance(raw_cached, list) and len(raw_cached) > 0:
        if not eval_mode or include_backward:
            eval_cache_valid = False
            errors.append("eval_cached_subgraphs_forbidden_outside_eval_forward_mode")
        else:
            for sg_idx, sg in enumerate(raw_cached):
                if not isinstance(sg, dict) or len(sg) == 0:
                    eval_cache_valid = False
                    errors.append(f"invalid_eval_cached_subgraph[{sg_idx}]")
                    continue
                nids = sg.get("op_ids") if isinstance(sg.get("op_ids"), list) else sg.get("node_ids")
                if not isinstance(nids, list) or len(nids) == 0:
                    eval_cache_valid = False
                    errors.append(f"empty_eval_cached_op_ids[{sg_idx}]")
                    continue
                for nid in nids:
                    if isinstance(nid, bool) or not isinstance(nid, int) or nid < 0:
                        eval_cache_valid = False
                        errors.append(f"invalid_eval_cached_op_id[{sg_idx}]")
                        break
                    if all_dag_op_ids is not None and nid not in all_dag_op_ids:
                        eval_cache_valid = False
                        errors.append(f"eval_cached_op_id_not_in_dag({nid})")
                        break
                    if nid in covered_cache_ids:
                        eval_cache_valid = False
                        errors.append(f"duplicate_eval_cached_op_id({nid})")
                        break
                    covered_cache_ids.add(nid)

    seen_fwd_kids: set[str] = set()
    covered_fwd_ids: set[int] = set()
    fwd_kernel_lats: list[float] = []
    n_infeasible = 0
    for idx_k, kc in enumerate(fwd_ks):
        if not isinstance(kc, dict) or len(kc) == 0:
            errors.append(f"corrupt_or_empty_fwd_kernel_entry[{idx_k}]")
            continue
        kid = kc.get("kernel_id")
        if not isinstance(kid, str) or not kid.strip():
            errors.append(f"missing_fwd_kernel_id[{idx_k}]")
        else:
            kid_s = kid.strip()
            if kid_s in seen_fwd_kids:
                errors.append(f"duplicate_fwd_kernel_id({kid_s})")
            seen_fwd_kids.add(kid_s)
        if "infeasible" not in kc or not isinstance(kc["infeasible"], bool):
            errors.append(f"missing_or_nonbool_fwd_infeasible_flag[{idx_k}]")
        elif kc["infeasible"]:
            n_infeasible += 1
        k_lat = _validate_kernel_lat_entry(kc, idx_k, "fwd", errors)
        if k_lat is not None:
            fwd_kernel_lats.append(k_lat)
        # Require explicit non-empty disjoint op_ids binding on every forward kernel!
        k_op_ids = kc.get("op_ids")
        if not isinstance(k_op_ids, list) or len(k_op_ids) == 0:
            errors.append(f"missing_or_empty_fwd_kernel_op_ids[{idx_k}]")
        else:
            seen_local_oids: set[int] = set()
            for oid in k_op_ids:
                if isinstance(oid, bool) or not isinstance(oid, int) or oid < 0:
                    errors.append(f"invalid_fwd_kernel_op_id[{idx_k}]")
                    break
                if all_dag_op_ids is not None and oid not in all_dag_op_ids:
                    errors.append(f"fwd_kernel_op_id_not_in_dag({oid})")
                    break
                if oid in seen_local_oids or oid in covered_fwd_ids:
                    errors.append(f"duplicate_fwd_kernel_op_id({oid})")
                    break
                seen_local_oids.add(oid)
                covered_fwd_ids.add(oid)

    if eval_cache_valid and covered_cache_ids:
        overlap_ids = sorted(covered_fwd_ids & covered_cache_ids)
        if overlap_ids:
            errors.append(f"fwd_kernel_and_eval_cache_overlap({overlap_ids[:8]})")

    all_covered_ids = covered_fwd_ids | (covered_cache_ids if eval_cache_valid else set())
    if raw_dag_has_work:
        if len(fwd_ks) == 0:
            # Empty forward kernels ONLY allowed when eval hoist covers ALL required DAG ops by exact identity!
            if required_dag_op_ids is not None:
                hoist_ok = bool(
                    eval_mode
                    and not include_backward
                    and eval_cache_valid
                    and len(covered_cache_ids) > 0
                    and required_dag_op_ids.issubset(covered_cache_ids)
                )
            else:
                hoist_ok = bool(
                    eval_mode
                    and not include_backward
                    and eval_cache_valid
                    and decl_n_ops is not None
                    and decl_n_ops > 0
                    and len(covered_cache_ids) == decl_n_ops
                )
            if not hoist_ok:
                errors.append("empty_fwd_kernels_for_nonempty_dag")
        else:
            if required_dag_op_ids is not None:
                missing_ops = sorted(required_dag_op_ids - all_covered_ids)
                if missing_ops:
                    errors.append(f"uncovered_dag_op_ids({missing_ops[:8]})")
            elif decl_n_ops is None:
                # Without an external DAG, whole-plan completeness requires an explicit valid n_ops_unfused
                errors.append("missing_declared_n_ops_unfused_without_dag")
    # Unify declared `n_ops_unfused` vs actual covered op count across ALL paths (non-empty, full-cache, AND zero-work)
    if decl_n_ops is not None and len(all_covered_ids) != decl_n_ops:
        errors.append(f"op_coverage_count_mismatch(covered={len(all_covered_ids)}, declared={decl_n_ops})")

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
    seen_bwd_kids: set[str] = set()
    bwd_kernel_lats: list[float] = []
    if include_backward:
        raw_bwd = bp_raw.get("backward_kernels")
        if not isinstance(raw_bwd, list):
            errors.append("missing_or_nonlist_backward_kernels")
        else:
            bwd_ks = raw_bwd
            for idx_b, bk in enumerate(bwd_ks):
                if not isinstance(bk, dict) or len(bk) == 0:
                    errors.append(f"corrupt_or_empty_bwd_kernel_entry[{idx_b}]")
                    continue
                bkid = bk.get("kernel_id")
                if not isinstance(bkid, str) or not bkid.strip():
                    errors.append(f"missing_bwd_kernel_id[{idx_b}]")
                else:
                    bkid_s = bkid.strip()
                    if bkid_s in seen_bwd_kids or bkid_s in seen_fwd_kids:
                        errors.append(f"duplicate_bwd_kernel_id({bkid_s})")
                    seen_bwd_kids.add(bkid_s)
                if "infeasible" not in bk or not isinstance(bk["infeasible"], bool):
                    errors.append(f"missing_or_nonbool_bwd_infeasible_flag[{idx_b}]")
                elif bk["infeasible"]:
                    n_infeasible += 1
                bk_lat = _validate_kernel_lat_entry(bk, idx_b, "bwd", errors)
                if bk_lat is not None:
                    bwd_kernel_lats.append(bk_lat)

        # Forward phase total must contain every declared forward kernel latency!
        fw_f_chk = _opt_finite_nonneg(_raw_first(bp_raw, "T_fused_est_us_raw", "T_fused_est_us"))
        if fw_f_chk is not None and fwd_kernel_lats:
            max_fkl = max(fwd_kernel_lats)
            if not _is_bounds_consistent(fw_f_chk, max_fkl, has_work=(max_fkl > 0.0)):
                errors.append(f"fwd_total_below_single_kernel({fw_f_chk}<{max_fkl})")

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
            # Validate ALL supplied backward timing fields UNCONDITIONALLY even when bwd_ks is non-empty!
            bwd_t_vals: list[float] = []
            for bk_r, bk_d in (
                ("t_bwd_fused_overlapped_us_raw", "t_bwd_fused_overlapped_us"),
                ("t_bwd_fused_serial_us_raw", "t_bwd_fused_serial_us"),
                ("t_bwd_dx_critical_us_raw", "t_bwd_dx_critical_us"),
                ("t_bwd_dw_parallel_us_raw", "t_bwd_dw_parallel_us"),
            ):
                if bk_r in ts_raw and ts_raw[bk_r] is not None and _opt_finite_nonneg(ts_raw[bk_r]) is None:
                    errors.append(f"invalid_bwd_time_field({bk_r})")
                if bk_d in ts_raw and ts_raw[bk_d] is not None and _opt_finite_nonneg(ts_raw[bk_d]) is None:
                    errors.append(f"invalid_bwd_time_field({bk_d})")
                if (bk_r in ts_raw and ts_raw[bk_r] is None) and (bk_d in ts_raw and ts_raw[bk_d] is not None):
                    errors.append(f"null_raw_with_display_bwd_time({bk_r})")
                if not _raw_disp_pair_consistent(ts_raw, bk_r, bk_d):
                    errors.append(f"raw_display_bwd_time_mismatch({bk_r})")
                bv_any = _opt_finite_nonneg(_raw_first(ts_raw, bk_r, bk_d))
                if bv_any is not None:
                    bwd_t_vals.append(bv_any)
            if raw_dag_has_work and len(bwd_ks) > 0 and bwd_t_vals and not any(v > 0.0 for v in bwd_t_vals):
                errors.append("all_zero_bwd_times_with_nonempty_bwd_kernels")
            bwd_ov_req_v = _opt_finite_nonneg(
                _raw_first(ts_raw, "t_bwd_fused_overlapped_us_raw", "t_bwd_fused_overlapped_us")
            )
            if raw_dag_has_work and len(bwd_ks) > 0 and (bwd_ov_req_v is None or bwd_ov_req_v <= 0.0):
                errors.append("zero_or_missing_bwd_overlapped_with_nonempty_bwd_kernels")
            if (not raw_dag_has_work) and any(v > 0.0 for v in bwd_t_vals):
                errors.append("nonzero_bwd_times_on_zero_work_blueprint")
            # Stage containment: training step time >= max(fwd, bwd) AND >= fwd + max(overlapped, dx_critical, max_bwd_kernel)!
            ts_f_v = _opt_finite_nonneg(_raw_first(ts_raw, "t_step_fused_us_raw", "t_step_fused_us"))
            fw_f_v = fw_f_chk
            if fw_f_v is None:
                errors.append("missing_or_invalid_fwd_fused_time_for_training")
            elif ts_f_v is not None and not _is_bounds_consistent(ts_f_v, fw_f_v, has_work=(fw_f_v > 0.0)):
                errors.append(f"training_step_fused_below_fwd_fused({ts_f_v}<{fw_f_v})")
            if bwd_kernel_lats:
                max_bkl = max(bwd_kernel_lats)
                try:
                    sum_bkl: float | None = math.fsum(bwd_kernel_lats)
                except OverflowError:
                    sum_bkl = None
                    errors.append("bwd_kernels_sum_overflow")
                if sum_bkl is not None and not math.isfinite(sum_bkl):
                    sum_bkl = None
                    errors.append("bwd_kernels_sum_nonfinite")
                if bwd_ov_req_v is not None and not _is_bounds_consistent(
                    bwd_ov_req_v, max_bkl, has_work=(max_bkl > 0.0)
                ):
                    errors.append(f"bwd_overlapped_below_single_bwd_kernel({bwd_ov_req_v}<{max_bkl})")
                bwd_ser_req_v = _opt_finite_nonneg(
                    _raw_first(ts_raw, "t_bwd_fused_serial_us_raw", "t_bwd_fused_serial_us")
                )
                if bwd_ser_req_v is not None and sum_bkl is not None:
                    bser_raw_ok = bool(
                        ("t_bwd_fused_serial_us_raw" in ts_raw and ts_raw["t_bwd_fused_serial_us_raw"] is not None)
                        and all(
                            _kernel_has_raw_lat(bk)
                            for bk in bwd_ks
                            if isinstance(bk, dict) and _validate_kernel_lat_entry(bk, 0, "bwd_s_chk", []) is not None
                        )
                    )
                    if bser_raw_ok:
                        if not _is_bounds_consistent(bwd_ser_req_v, sum_bkl, has_work=(sum_bkl > 0.0)):
                            errors.append(f"bwd_serial_below_bwd_kernels_sum({bwd_ser_req_v}<{sum_bkl})")
                    else:
                        n_disp_ser = sum(
                            1
                            for bk in bwd_ks
                            if isinstance(bk, dict)
                            and _validate_kernel_lat_entry(bk, 0, "bwd_s_chk2", []) is not None
                            and not _kernel_has_raw_lat(bk)
                        ) + (
                            0
                            if (
                                "t_bwd_fused_serial_us_raw" in ts_raw
                                and ts_raw["t_bwd_fused_serial_us_raw"] is not None
                            )
                            else 1
                        )
                        disp_ser_tol = (
                            min(max(1e-3, 0.02 * sum_bkl), max(1e-3, 0.0051 * max(1, n_disp_ser)))
                            if sum_bkl > 0.0
                            else 0.0
                        )
                        if (sum_bkl > 0.0 and bwd_ser_req_v <= 0.0) or ((bwd_ser_req_v + disp_ser_tol) < sum_bkl):
                            errors.append(f"bwd_serial_below_bwd_kernels_sum({bwd_ser_req_v}<{sum_bkl})")
                if ts_f_v is not None and not _is_bounds_consistent(ts_f_v, max_bkl, has_work=(max_bkl > 0.0)):
                    errors.append(f"training_step_fused_below_single_bwd_kernel({ts_f_v}<{max_bkl})")
            bwd_ser_req_v = _opt_finite_nonneg(_raw_first(ts_raw, "t_bwd_fused_serial_us_raw", "t_bwd_fused_serial_us"))
            bwd_dx_req_v = _opt_finite_nonneg(_raw_first(ts_raw, "t_bwd_dx_critical_us_raw", "t_bwd_dx_critical_us"))
            bwd_dw_req_v = _opt_finite_nonneg(_raw_first(ts_raw, "t_bwd_dw_parallel_us_raw", "t_bwd_dw_parallel_us"))
            if (
                bwd_ov_req_v is not None
                and bwd_dx_req_v is not None
                and not _is_bounds_consistent(bwd_ov_req_v, bwd_dx_req_v, has_work=(bwd_dx_req_v > 0.0))
            ):
                errors.append(f"bwd_overlapped_below_dx_critical({bwd_ov_req_v}<{bwd_dx_req_v})")
            if (
                bwd_ser_req_v is not None
                and bwd_ov_req_v is not None
                and not _is_bounds_consistent(bwd_ser_req_v, bwd_ov_req_v, has_work=(bwd_ov_req_v > 0.0))
            ):
                errors.append(f"bwd_serial_below_bwd_overlapped({bwd_ser_req_v}<{bwd_ov_req_v})")
            if (
                bwd_ser_req_v is not None
                and bwd_dx_req_v is not None
                and not _is_bounds_consistent(bwd_ser_req_v, bwd_dx_req_v, has_work=(bwd_dx_req_v > 0.0))
            ):
                errors.append(f"bwd_serial_below_dx_critical({bwd_ser_req_v}<{bwd_dx_req_v})")
            if (
                bwd_ser_req_v is not None
                and bwd_dw_req_v is not None
                and not _is_bounds_consistent(bwd_ser_req_v, bwd_dw_req_v, has_work=(bwd_dw_req_v > 0.0))
            ):
                errors.append(f"bwd_serial_below_dw_parallel({bwd_ser_req_v}<{bwd_dw_req_v})")
            fw_is_raw = "T_fused_est_us_raw" in bp_raw and bp_raw["T_fused_est_us_raw"] is not None
            step_is_raw = "t_step_fused_us_raw" in ts_raw and ts_raw["t_step_fused_us_raw"] is not None
            bwd_seq_checks: list[tuple[float | None, bool, str]] = []
            for bwd_lb_rk, bwd_lb_dk, bwd_lb_nm in (
                ("t_bwd_fused_overlapped_us_raw", "t_bwd_fused_overlapped_us", "bwd_overlapped"),
                ("t_bwd_dx_critical_us_raw", "t_bwd_dx_critical_us", "bwd_dx_critical"),
            ):
                bwd_lb_v = _opt_finite_nonneg(_raw_first(ts_raw, bwd_lb_rk, bwd_lb_dk))
                b_raw_flag = bool(bwd_lb_rk in ts_raw and ts_raw[bwd_lb_rk] is not None)
                bwd_seq_checks.append((bwd_lb_v, b_raw_flag, bwd_lb_nm))
            raw_bwd_lats = [
                v
                for v in (
                    _validate_kernel_lat_entry(bk, 0, "bwd_chk", [])
                    for bk in bwd_ks
                    if isinstance(bk, dict) and _kernel_has_raw_lat(bk)
                )
                if v is not None
            ]
            if raw_bwd_lats:
                bwd_seq_checks.append((max(raw_bwd_lats), True, "max_bwd_kernel_raw"))
            if bwd_kernel_lats:
                max_bkl = max(bwd_kernel_lats)
                if (not raw_bwd_lats) or max_bkl > max(raw_bwd_lats):
                    bwd_seq_checks.append((max_bkl, False, "max_bwd_kernel"))
            for bwd_lb_v, bwd_lb_is_raw, bwd_lb_nm in bwd_seq_checks:
                if bwd_lb_v is not None and ts_f_v is not None:
                    if not _is_bounds_consistent(ts_f_v, bwd_lb_v, has_work=(bwd_lb_v > 0.0)):
                        errors.append(f"training_step_fused_below_{bwd_lb_nm}({ts_f_v}<{bwd_lb_v})")
                    elif fw_f_v is not None and (fw_f_v > 0.0 or bwd_lb_v > 0.0):
                        req_seq_sum = fw_f_v + bwd_lb_v
                        if not math.isfinite(req_seq_sum):
                            errors.append(f"training_step_required_seq_sum_overflow({fw_f_v}+{bwd_lb_v})")
                            continue
                        b_all_raw = fw_is_raw and step_is_raw and bwd_lb_is_raw
                        if b_all_raw:
                            seq_tol = (
                                min(1e-9 * max(1.0, req_seq_sum), 0.25 * min(fw_f_v, bwd_lb_v))
                                if (fw_f_v > 0.0 and bwd_lb_v > 0.0)
                                else (1e-9 * max(1.0, req_seq_sum))
                            )
                        else:
                            disp_sum = (
                                (0.0 if fw_is_raw else fw_f_v)
                                + (0.0 if bwd_lb_is_raw else bwd_lb_v)
                                + (0.0 if step_is_raw else ts_f_v)
                            )
                            seq_tol = min(1e-3, 1e-3 * disp_sum)
                            if (
                                (not step_is_raw or (not fw_is_raw and not bwd_lb_is_raw))
                                and fw_f_v > 0.0
                                and bwd_lb_v > 0.0
                                and ts_f_v > fw_f_v
                                and ts_f_v > bwd_lb_v
                            ):
                                seq_tol = max(seq_tol, 0.0101 if disp_sum >= 0.2 else (0.05 * disp_sum))
                            if (not fw_is_raw) and fw_f_v > 0.0:
                                seq_tol = min(seq_tol, 0.25 * fw_f_v)
                            if (not bwd_lb_is_raw) and bwd_lb_v > 0.0:
                                seq_tol = min(seq_tol, 0.25 * bwd_lb_v)
                        both_raw_fw_step = fw_is_raw and step_is_raw
                        both_raw_bwd_step = bwd_lb_is_raw and step_is_raw
                        if (
                            (ts_f_v < (req_seq_sum - seq_tol))
                            or (both_raw_fw_step and fw_f_v > 0.0 and bwd_lb_v > 0.0 and ts_f_v <= fw_f_v)
                            or (both_raw_bwd_step and fw_f_v > 0.0 and bwd_lb_v > 0.0 and ts_f_v <= bwd_lb_v)
                        ):
                            errors.append(f"training_step_fused_below_fwd_plus_{bwd_lb_nm}({ts_f_v}<{req_seq_sum})")
            ts_u_v = _opt_finite_nonneg(_raw_first(ts_raw, "t_step_unfused_us_raw", "t_step_unfused_us"))
            has_fw_u_decl = ("T_unfused_est_us_raw" in bp_raw and bp_raw["T_unfused_est_us_raw"] is not None) or (
                "T_unfused_est_us" in bp_raw and bp_raw["T_unfused_est_us"] is not None
            )
            fw_u_v = _opt_finite_nonneg(_raw_first(bp_raw, "T_unfused_est_us_raw", "T_unfused_est_us"))
            if has_fw_u_decl and fw_u_v is None:
                errors.append("invalid_or_null_raw_fwd_unfused_time_for_training")
            elif (
                ts_u_v is not None
                and fw_u_v is not None
                and not _is_bounds_consistent(ts_u_v, fw_u_v, has_work=(fw_u_v > 0.0))
            ):
                errors.append(f"training_step_unfused_below_fwd_unfused({ts_u_v}<{fw_u_v})")
            ts_hbm_f = _opt_finite_nonneg(_raw_first(ts_raw, "total_hbm_fused_mb_raw", "total_hbm_fused_mb"))
            fw_hbm_f = _opt_finite_nonneg(_raw_first(bp_raw, "HBM_fused_MB_raw", "HBM_fused_MB"))
            if fw_hbm_f is None:
                errors.append("missing_or_invalid_fwd_hbm_fused_for_training")
            elif ts_hbm_f is not None and not _is_bounds_consistent(ts_hbm_f, fw_hbm_f, has_work=(fw_hbm_f > 0.0)):
                errors.append(f"training_step_hbm_fused_below_fwd_hbm({ts_hbm_f}<{fw_hbm_f})")
            ts_hbm_u = _opt_finite_nonneg(_raw_first(ts_raw, "total_hbm_unfused_mb_raw", "total_hbm_unfused_mb"))
            has_fw_hbm_u_decl = ("HBM_unfused_MB_raw" in bp_raw and bp_raw["HBM_unfused_MB_raw"] is not None) or (
                "HBM_unfused_MB" in bp_raw and bp_raw["HBM_unfused_MB"] is not None
            )
            fw_hbm_u = _opt_finite_nonneg(_raw_first(bp_raw, "HBM_unfused_MB_raw", "HBM_unfused_MB"))
            if has_fw_hbm_u_decl and fw_hbm_u is None:
                errors.append("invalid_or_null_raw_fwd_hbm_unfused_for_training")
            elif (
                ts_hbm_u is not None
                and fw_hbm_u is not None
                and not _is_bounds_consistent(ts_hbm_u, fw_hbm_u, has_work=(fw_hbm_u > 0.0))
            ):
                errors.append(f"training_step_hbm_unfused_below_fwd_hbm({ts_hbm_u}<{fw_hbm_u})")

        if raw_dag_has_work and len(bwd_ks) == 0:
            bwd_ov_raw = (
                _opt_finite_nonneg(_raw_first(ts_raw, "t_bwd_fused_overlapped_us_raw", "t_bwd_fused_overlapped_us"))
                if isinstance(ts_raw, dict)
                else None
            )
            any_pos_or_bad_bwd_t = False
            if isinstance(ts_raw, dict):
                for bk_r, bk_d in (
                    ("t_bwd_fused_overlapped_us_raw", "t_bwd_fused_overlapped_us"),
                    ("t_bwd_fused_serial_us_raw", "t_bwd_fused_serial_us"),
                    ("t_bwd_dx_critical_us_raw", "t_bwd_dx_critical_us"),
                    ("t_bwd_dw_parallel_us_raw", "t_bwd_dw_parallel_us"),
                ):
                    if bk_r in ts_raw:
                        bv_r = _opt_finite_nonneg(ts_raw[bk_r])
                        if bv_r is None or bv_r > 0.0:
                            any_pos_or_bad_bwd_t = True
                            break
                    if bk_d in ts_raw and ts_raw[bk_d] is not None:
                        bv_d = _opt_finite_nonneg(ts_raw[bk_d])
                        if bv_d is None or bv_d > 0.0:
                            any_pos_or_bad_bwd_t = True
                            break
            explicit_zero_bwd = bool(
                isinstance(ts_raw, dict)
                and not isinstance(ts_raw.get("n_bwd_kernels"), bool)
                and ts_raw.get("n_bwd_kernels") == 0
                and bwd_ov_raw == 0.0
                and not any_pos_or_bad_bwd_t
            )
            if not explicit_zero_bwd:
                errors.append("missing_backward_kernels_for_training_work")
    else:
        # Forward scope still checks per-kernel latency containment against T_fused_est_us!
        fw_f_only = _opt_finite_nonneg(_raw_first(bp_raw, "T_fused_est_us_raw", "T_fused_est_us"))
        if fw_f_only is not None and fwd_kernel_lats:
            max_fkl_o = max(fwd_kernel_lats)
            if not _is_bounds_consistent(fw_f_only, max_fkl_o, has_work=(max_fkl_o > 0.0)):
                errors.append(f"fwd_total_below_single_kernel({fw_f_only}<{max_fkl_o})")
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
        "n_covered_ops": len(all_covered_ids),
        "fwd_kernels": fwd_ks,
        "bwd_kernels": bwd_ks,
    }
