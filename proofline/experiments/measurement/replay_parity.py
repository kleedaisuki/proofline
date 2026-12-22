"""Derive model and input-side-effect parity from per-leaf measurement evidence."""

from __future__ import annotations

import math
import sys
from typing import Any

import torch

from proofline.experiments.measurement.contracts import (
    _FP32_REFERENCE_SCOPE,
    _REFERENCE_PRECISION_POLICY,
    _TIMING_PRECISION_SCOPE,
    _VALID_FP32_STATUSES,
)

from .records import (
    Parity,
    Protocol,
    Record,
    Validation,
    _finite_nonneg_num,
)


def _validate_leaf_parity_record(
    rec: Any,
    *,
    name: str,
    rtol: float | None = None,
    atol: float | None = None,
    is_aggregated: bool = False,
) -> tuple[bool, bool, str]:
    """Validate a single-call or aggregated leaf comparison dict (including tensor/metadata leaf counts, non-negative finite diff bounds & tolerance consistency)."""
    if not isinstance(rec, dict):
        return False, False, f"missing_{name}_record"
    passed = rec.get("passed")
    has_nan = rec.get("has_nan_or_inf")
    diff_ovf = rec.get("diff_overflow")
    n_el = rec.get("n_elements_compared")
    n_num = rec.get("n_numeric_non_tensor_leaves")
    if not isinstance(passed, bool):
        return False, False, f"invalid_{name}_passed_flag"
    if not isinstance(has_nan, bool) or not isinstance(diff_ovf, bool):
        return False, False, f"missing_{name}_nan_or_overflow_flags"
    if isinstance(n_el, bool) or not isinstance(n_el, int) or n_el < 0:
        return False, False, f"invalid_{name}_n_elements_compared"
    if isinstance(n_num, bool) or not isinstance(n_num, int) or n_num < 0:
        return False, False, f"invalid_{name}_n_numeric_non_tensor_leaves"
    # Distinguish single-call vs aggregated schema and enforce non-negative int leaf counts, exact `n_non_tensor_leaves == n_numeric_non_tensor_leaves`, & element/tensor consistency
    if not is_aggregated:
        n_tens = rec.get("n_tensors")
        n_meta = rec.get("n_metadata_leaves")
        if isinstance(n_tens, bool) or not isinstance(n_tens, int) or n_tens < 0:
            return False, False, f"invalid_{name}_n_tensors"
        if isinstance(n_meta, bool) or not isinstance(n_meta, int) or n_meta < 0:
            return False, False, f"invalid_{name}_n_metadata_leaves"
        if n_tens == 0 and n_el > 0:
            return False, False, f"contradictory_{name}_elements_compared_with_zero_tensors"
        if "n_non_tensor_leaves" not in rec:
            return False, False, f"missing_{name}_n_non_tensor_leaves"
        n_nt = rec["n_non_tensor_leaves"]
        if isinstance(n_nt, bool) or not isinstance(n_nt, int) or n_nt != n_num:
            return False, False, f"invalid_or_mismatched_{name}_n_non_tensor_leaves"
        if "unique_tensor_pairs_compared" not in rec:
            return False, False, f"missing_{name}_unique_tensor_pairs_compared"
        utp = rec["unique_tensor_pairs_compared"]
        if (
            isinstance(utp, bool)
            or not isinstance(utp, int)
            or utp < 0
            or utp > n_tens
            or (n_tens > 0 and utp < 1)
            or (n_tens == 0 and utp != 0)
        ):
            return False, False, f"invalid_{name}_unique_tensor_pairs_compared"
        if "output_alias_consistent" not in rec or not isinstance(rec["output_alias_consistent"], bool):
            return False, False, f"missing_or_invalid_{name}_output_alias_consistent"
        if "output_storage_alias_consistent" not in rec or not isinstance(
            rec["output_storage_alias_consistent"], bool
        ):
            return False, False, f"missing_or_invalid_{name}_output_storage_alias_consistent"
        if passed and ((not rec["output_alias_consistent"]) or (not rec["output_storage_alias_consistent"])):
            return False, False, f"contradictory_{name}_passed_with_inconsistent_output_aliasing"
    else:
        for req_ck in ("n_tensors", "n_metadata_leaves"):
            if req_ck not in rec:
                return False, False, f"missing_{name}_{req_ck}"
            ov = rec[req_ck]
            if isinstance(ov, bool) or not isinstance(ov, int) or ov < 0:
                return False, False, f"invalid_{name}_{req_ck}"
            if req_ck == "n_tensors" and ov == 0 and n_el > 0:
                return False, False, f"contradictory_{name}_elements_compared_with_zero_tensors"
        for b_lo, b_mid, b_hi in (
            ("min_n_tensors", "n_tensors", "max_n_tensors"),
            ("min_n_metadata_leaves", "n_metadata_leaves", "max_n_metadata_leaves"),
        ):
            if b_lo not in rec or b_hi not in rec:
                return False, False, f"missing_{name}_{b_lo}_or_{b_hi}"
            v_lo, v_mid, v_hi = rec[b_lo], rec[b_mid], rec[b_hi]
            if (
                isinstance(v_lo, bool)
                or not isinstance(v_lo, int)
                or v_lo < 0
                or isinstance(v_hi, bool)
                or not isinstance(v_hi, int)
                or v_hi < 0
                or not (v_lo <= v_mid <= v_hi)
            ):
                return False, False, f"invalid_{name}_{b_lo}_or_{b_hi}"
        if "output_alias_consistent" not in rec or not isinstance(rec["output_alias_consistent"], bool):
            return False, False, f"missing_or_invalid_{name}_output_alias_consistent"
        if "output_storage_alias_consistent" not in rec or not isinstance(
            rec["output_storage_alias_consistent"], bool
        ):
            return False, False, f"missing_or_invalid_{name}_output_storage_alias_consistent"
        if passed and ((not rec["output_alias_consistent"]) or (not rec["output_storage_alias_consistent"])):
            return False, False, f"contradictory_{name}_passed_with_inconsistent_output_aliasing"
        n_chk_i = rec.get("n_iters_checked")
        for flag_k, iter_k in (
            ("output_alias_consistent", "first_alias_mismatch_iter"),
            ("output_storage_alias_consistent", "first_storage_alias_mismatch_iter"),
        ):
            if iter_k not in rec:
                return False, False, f"missing_{name}_{iter_k}"
            iv_m = rec[iter_k]
            if rec[flag_k] is True or (isinstance(n_chk_i, int) and not isinstance(n_chk_i, bool) and n_chk_i == 0):
                if iv_m is not None:
                    return False, False, f"contradictory_{name}_{iter_k}_non_null"
            else:
                if (
                    isinstance(iv_m, bool)
                    or not isinstance(iv_m, int)
                    or iv_m < 0
                    or (isinstance(n_chk_i, int) and not isinstance(n_chk_i, bool) and iv_m >= n_chk_i)
                ):
                    return False, False, f"invalid_{name}_{iter_k}({iv_m!r})"
        if "n_non_tensor_leaves" not in rec:
            return False, False, f"missing_{name}_n_non_tensor_leaves"
        n_nt = rec["n_non_tensor_leaves"]
        if isinstance(n_nt, bool) or not isinstance(n_nt, int) or n_nt != n_num:
            return False, False, f"invalid_or_mismatched_{name}_n_non_tensor_leaves"
    abs_f: float | None = None
    rel_f: float | None = None
    for dk_m in ("max_abs_diff", "max_rel_diff"):
        dv = rec.get(dk_m)
        if has_nan or diff_ovf:
            if dv is not None:
                return False, False, f"contradictory_{name}_{dk_m}_non_null_on_nan_or_overflow"
        elif passed is True:
            # Passed non-overflow records MUST supply finite non-negative max_abs_diff & max_rel_diff
            fv = _finite_nonneg_num(dv)
            if dv is None or fv is None:
                return False, False, f"missing_or_invalid_{name}_{dk_m}({dv!r})"
            if dk_m == "max_abs_diff":
                abs_f = fv
            else:
                rel_f = fv
        elif dv is not None:
            fv = _finite_nonneg_num(dv)
            if fv is None:
                return False, False, f"invalid_{name}_{dk_m}({dv!r})"
            if dk_m == "max_abs_diff":
                abs_f = fv
            else:
                rel_f = fv

    mnv = rec.get("max_norm_violation")
    if has_nan or diff_ovf:
        if mnv is not None:
            return False, False, f"contradictory_{name}_max_norm_violation_non_null_on_nan_or_overflow"
    elif passed is True:
        mnv_f = _finite_nonneg_num(mnv)
        if mnv is None or mnv_f is None:
            return False, False, f"missing_or_invalid_{name}_max_norm_violation({mnv!r})"
        if mnv_f > 1.0:
            return False, False, f"contradictory_{name}_max_norm_violation_exceeds_one({mnv_f!r})"
        # Mathematical zero-error & tolerance consistency bounds
        if abs_f is not None and abs_f == 0.0:
            if (rel_f is not None and rel_f > 0.0) or mnv_f > 0.0:
                return (
                    False,
                    False,
                    f"contradictory_{name}_zero_abs_diff_with_nonzero_rel_or_norm_violation({rel_f!r},{mnv_f!r})",
                )
        if abs_f is not None and abs_f > 0.0:
            if (rel_f is not None and rel_f == 0.0) and mnv_f == 0.0:
                return (
                    False,
                    False,
                    f"contradictory_{name}_nonzero_abs_diff_with_zero_rel_and_norm_violation({abs_f!r})",
                )
            if rel_f is not None and rel_f == 0.0 and abs_f >= 1e-15:
                return False, False, f"contradictory_{name}_nonzero_abs_diff_with_zero_rel_diff({abs_f!r})"
            if (
                mnv_f == 0.0
                and rtol is not None
                and atol is not None
                and math.isfinite(atol + rtol * sys.float_info.max)
                and (abs_f / max(atol + rtol * sys.float_info.max, 1e-308)) >= 1e-300
            ):
                return False, False, f"contradictory_{name}_nonzero_abs_diff_with_zero_norm_violation({abs_f!r})"
        if rtol is not None and atol is not None:
            if (
                rtol == 0.0
                and atol == 0.0
                and ((abs_f is not None and abs_f > 0.0) or (rel_f is not None and rel_f > 0.0))
            ):
                return False, False, f"contradictory_{name}_nonzero_diff_with_zero_tolerance"
            if rtol == 0.0 and abs_f is not None and abs_f > atol:
                return False, False, f"contradictory_{name}_max_abs_diff_exceeds_atol_with_zero_rtol"
            if rtol == 0.0 and atol > 0.0 and abs_f is not None and abs_f > 0.0:
                exp_nv = abs_f / atol
                if abs(mnv_f - exp_nv) > max(1e-9, 1e-6 * exp_nv):
                    return False, False, f"contradictory_{name}_max_norm_violation_vs_atol({mnv_f!r}_vs_{exp_nv!r})"
            if atol == 0.0 and rtol > 0.0 and rel_f is not None and rel_f > 0.0:
                min_nv = rel_f / rtol
                if (not math.isfinite(min_nv)) or (mnv_f + max(1e-12, 1e-6 * min_nv) < min_nv):
                    return (
                        False,
                        False,
                        f"contradictory_{name}_max_norm_violation_below_rel_over_rtol({mnv_f!r}_vs_{min_nv!r})",
                    )
            elif (atol + rtol * 1e-12) > 0.0 and rel_f is not None and rel_f > 0.0:
                univ_min_nv = (rel_f * 1e-12) / (atol + rtol * 1e-12)
                if math.isfinite(univ_min_nv) and (mnv_f + max(1e-12, 1e-6 * univ_min_nv) < univ_min_nv):
                    return (
                        False,
                        False,
                        f"contradictory_{name}_max_norm_violation_below_universal_rel_bound({mnv_f!r}_vs_{univ_min_nv!r})",
                    )
            # Universal joint bounds across `(abs_f, rel_f, mnv_f)` + exact single-element normalized error reconstruction
            if abs_f is not None and rel_f is not None and abs_f > 1e-300:
                max_possible_rel = abs_f / 1e-12
                if math.isfinite(max_possible_rel) and rel_f > max_possible_rel * (1.0 + 1e-6) + 1e-15:
                    return (
                        False,
                        False,
                        f"contradictory_{name}_max_rel_diff_exceeds_clamp_bound({rel_f!r}_vs_{max_possible_rel!r})",
                    )
                if atol > 0.0:
                    univ_max_nv_abs = abs_f / atol
                    if math.isfinite(univ_max_nv_abs) and mnv_f > univ_max_nv_abs * (1.0 + 1e-6) + 1e-12:
                        return (
                            False,
                            False,
                            f"contradictory_{name}_max_norm_violation_exceeds_abs_over_atol({mnv_f!r}_vs_{univ_max_nv_abs!r})",
                        )
                    if rtol > 0.0 and rel_f > 0.0:
                        univ_max_nv_rel = max(rel_f / rtol, (rel_f * 1e-12) / atol)
                        if math.isfinite(univ_max_nv_rel) and mnv_f > univ_max_nv_rel * (1.0 + 1e-6) + 1e-12:
                            return (
                                False,
                                False,
                                f"contradictory_{name}_max_norm_violation_exceeds_joint_rel_bound({mnv_f!r}_vs_{univ_max_nv_rel!r})",
                            )
                eff_n_chk = rec.get("n_iters_checked", 1) if is_aggregated else 1
                if (n_el + n_num) == 1 and eff_n_chk == 1:
                    if rel_f == 0.0:
                        if abs_f >= 1e-10:
                            return (
                                False,
                                False,
                                f"contradictory_{name}_single_element_nonzero_abs_with_zero_rel({abs_f!r})",
                            )
                    else:
                        clamp_threshold_rel = abs_f / 1e-12
                        if rel_f * (1.0 + 1e-5) < clamp_threshold_rel:
                            r_mag_1 = abs_f / rel_f
                            tol_1 = atol + rtol * r_mag_1
                            if not math.isfinite(tol_1) or tol_1 <= 0.0:
                                return False, False, f"contradictory_{name}_single_element_unverifiable_tolerance"
                            exp_nv_1 = abs_f / tol_1
                            if math.isfinite(exp_nv_1) and abs(mnv_f - exp_nv_1) > max(1e-9, 1e-4 * exp_nv_1):
                                return (
                                    False,
                                    False,
                                    f"contradictory_{name}_single_element_norm_violation({mnv_f!r}_vs_{exp_nv_1!r})",
                                )
                        else:
                            lo_nv_1 = (
                                abs_f / (atol + rtol * 1e-12 * (1.0 + 1e-5)) if (atol + rtol * 1e-12) > 0.0 else 0.0
                            )
                            if math.isfinite(lo_nv_1) and (mnv_f + max(1e-12, 1e-4 * lo_nv_1) < lo_nv_1):
                                return (
                                    False,
                                    False,
                                    f"contradictory_{name}_single_element_clamped_norm_violation_below({mnv_f!r}_vs_{lo_nv_1!r})",
                                )
                            if atol > 0.0:
                                hi_nv_1 = abs_f / atol
                                if math.isfinite(hi_nv_1) and mnv_f > hi_nv_1 * (1.0 + 1e-4) + 1e-9:
                                    return (
                                        False,
                                        False,
                                        f"contradictory_{name}_single_element_clamped_norm_violation_above({mnv_f!r}_vs_{hi_nv_1!r})",
                                    )
    elif mnv is not None:
        if _finite_nonneg_num(mnv) is None:
            return False, False, f"invalid_{name}_max_norm_violation({mnv!r})"

    if passed is True:
        reason_r = rec.get("reason")
        if not isinstance(reason_r, str) or reason_r != "ok":
            return False, False, f"contradictory_{name}_passed_reason({reason_r!r})"
        if has_nan or diff_ovf or (n_el + n_num) <= 0:
            return False, False, f"contradictory_{name}_pass_evidence"
    return True, passed, "ok"


def parity(bench_rep: Record, par: Record, run: Protocol, parsed_env_tdt: torch.dtype) -> Parity | Validation:
    par_rtol: float = run.rtol
    par_atol: float = run.atol
    n_b: int = run.iterations

    # Strict parity record re-derivation (fail closed on ANY missing/contradictory leaf or top-level flag!)
    def _validate_side_effect_rec(se_obj: Any) -> tuple[bool, bool, str]:
        if not isinstance(se_obj, dict) or not isinstance(se_obj.get("passed"), bool):
            return False, False, "missing_or_invalid_input_side_effect_parity"
        if (
            se_obj.get("baseline_mutates_input") is not par["baseline_mutates_input"]
            or se_obj.get("candidate_mutates_input") is not par["candidate_mutates_input"]
        ):
            return False, False, "contradictory_input_side_effect_mutation_flags"
        se_reason = se_obj.get("reason")
        if not isinstance(se_reason, str) or not se_reason.strip():
            return False, False, "missing_or_empty_input_side_effect_reason"
        bm_f = bool(par["baseline_mutates_input"])
        cm_f = bool(par["candidate_mutates_input"])
        if bm_f != cm_f and se_obj["passed"] is True:
            return False, False, "contradictory_input_side_effect_pass_on_asymmetric_mutation"
        if (bm_f or cm_f) and se_reason == "ok_neither_mutated":
            return False, False, "contradictory_input_side_effect_ok_neither_mutated_reason"
        if (not bm_f) and (not cm_f) and ((se_obj["passed"] is not True) or se_reason != "ok_neither_mutated"):
            return False, False, f"contradictory_unmutated_input_side_effect_record({se_reason!r})"
        if se_obj["passed"] is True and (
            (not se_reason.startswith("ok")) or se_reason.startswith(("asymmetric_", "divergent_"))
        ):
            return False, False, f"contradictory_passed_input_side_effect_reason({se_reason!r})"
        return True, bool(se_obj["passed"]), "ok"

    # Lock producer precision-policy and reference/timing scope declarations
    if par.get("reference_precision_policy") != _REFERENCE_PRECISION_POLICY:
        return (
            False,
            "UNMEASURED",
            f"missing_or_invalid_reference_precision_policy({par.get('reference_precision_policy')!r})",
        )
    if par.get("fp32_reference_scope") != _FP32_REFERENCE_SCOPE:
        return False, "UNMEASURED", f"missing_or_invalid_fp32_reference_scope({par.get('fp32_reference_scope')!r})"
    if par.get("timing_precision_scope") != _TIMING_PRECISION_SCOPE:
        return (
            False,
            "UNMEASURED",
            f"missing_or_invalid_timing_precision_scope({par.get('timing_precision_scope')!r})",
        )

    checked = par["checked"]
    if not checked:
        if par.get("passed") is not None or par.get("status") != "SKIPPED":
            return False, "UNMEASURED", "contradictory_parity_skipped_subrecord"
        if bench_rep.get("parity_passed") is not None or bench_rep.get("parity_status") != "SKIPPED":
            return False, "UNMEASURED", "contradictory_top_level_parity_when_skipped"
        # Reject contradictory non-null parity sub-records on skipped parity AND validate input_side_effect_parity.
        for sk_null in (
            "same_dtype",
            "fp32_reference",
            "baseline_low_vs_fp32",
            "post_warmup_parity",
            "timing_output_parity",
        ):
            if par.get(sk_null) is not None:
                return False, "UNMEASURED", f"contradictory_non_null_{sk_null}_when_parity_skipped"
        if par.get("baseline_fp32_drift") is not False:
            return False, "UNMEASURED", "missing_or_contradictory_baseline_fp32_drift_when_parity_skipped"
        se_ok_sk, _, se_err_sk = _validate_side_effect_rec(par.get("input_side_effect_parity"))
        if not se_ok_sk:
            return False, "UNMEASURED", se_err_sk

        return Parity(False, True, "SKIPPED", "NOT_RUN")

    passed_decl = par.get("passed")
    p_stat = par.get("status")
    sd = par.get("same_dtype")
    f32 = par.get("fp32_reference")
    base_low_f32 = par.get("baseline_low_vs_fp32")
    pw = par.get("post_warmup_parity")
    tp = par.get("timing_output_parity")
    se = par.get("input_side_effect_parity")
    if not isinstance(passed_decl, bool) or not isinstance(p_stat, str):
        return False, "UNMEASURED", "incomplete_parity_verdict_fields"
    if not isinstance(bench_rep.get("parity_passed"), bool) or not isinstance(bench_rep.get("parity_status"), str):
        return False, "UNMEASURED", "incomplete_top_level_parity_fields"

    sd_ok_schema, sd_passed, sd_err = _validate_leaf_parity_record(
        sd, name="same_dtype", rtol=par_rtol, atol=par_atol
    )
    if not sd_ok_schema or not isinstance(sd, dict):
        return False, "UNMEASURED", sd_err
    pw_ok_schema, pw_passed, pw_err = _validate_leaf_parity_record(
        pw, name="post_warmup_parity", rtol=par_rtol, atol=par_atol
    )
    if not pw_ok_schema:
        return False, "UNMEASURED", pw_err
    tp_ok_schema, tp_passed, tp_err = _validate_leaf_parity_record(
        tp, name="timing_output_parity", rtol=par_rtol, atol=par_atol, is_aggregated=True
    )
    if not tp_ok_schema or not isinstance(tp, dict):
        return False, "UNMEASURED", tp_err

    # Strict full timing-loop output parity coverage verification (zero blind spot!)
    tp_n_chk = tp.get("n_iters_checked")
    tp_n_tot = tp.get("n_iters_total")
    tp_idx = tp.get("checked_indices")
    tp_cov = tp.get("coverage")
    if (
        isinstance(tp_n_chk, bool)
        or not isinstance(tp_n_chk, int)
        or isinstance(tp_n_tot, bool)
        or not isinstance(tp_n_tot, int)
        or tp_n_tot != n_b
        or tp_n_chk != n_b
        or tp_cov != "full"
        or not isinstance(tp_idx, list)
        or len(tp_idx) != n_b
        or any(isinstance(ix, bool) or not isinstance(ix, int) for ix in tp_idx)
        or tp_idx != list(range(n_b))
    ):
        return False, "UNMEASURED", "incomplete_or_tampered_timing_output_parity_coverage"

    # Strict input side-effect parity validation
    se_ok_s, se_passed, se_err = _validate_side_effect_rec(se)
    if not se_ok_s:
        return False, "UNMEASURED", se_err

    # Strict dtype x status FP32 reference state machine + baseline_low_vs_fp32 validation
    if not isinstance(f32, dict) or str(f32.get("status") or "") not in _VALID_FP32_STATUSES:
        return False, "UNMEASURED", "missing_or_invalid_fp32_reference_record"
    f32_stat = str(f32["status"])
    if parsed_env_tdt == torch.float64:
        allowed_f32_for_dt = frozenset({"SKIPPED_HIGHER_PRECISION_FP64", "INTERNAL_DOWNCAST_UNVERIFIED"})
    elif parsed_env_tdt == torch.float32:
        allowed_f32_for_dt = frozenset(
            {"IDENTICAL_TO_SAME_DTYPE", "PASSED", "FAILED", "UNSUPPORTED", "INTERNAL_DOWNCAST_UNVERIFIED", "ERROR"}
        )
    else:
        allowed_f32_for_dt = frozenset({"PASSED", "FAILED", "UNSUPPORTED", "INTERNAL_DOWNCAST_UNVERIFIED", "ERROR"})
    if f32_stat not in allowed_f32_for_dt:
        return False, "UNMEASURED", f"illegal_fp32_reference_status({f32_stat!r}_for_{parsed_env_tdt})"

    if (
        f32_stat in ("SKIPPED_HIGHER_PRECISION_FP64", "IDENTICAL_TO_SAME_DTYPE", "UNSUPPORTED", "ERROR")
        and base_low_f32 is not None
    ):
        return False, "UNMEASURED", f"unexpected_baseline_low_vs_fp32_on_fp32_{f32_stat.lower()}_record"
    if f32_stat in ("PASSED", "FAILED") and base_low_f32 is None:
        return False, "UNMEASURED", f"missing_baseline_low_vs_fp32_for_dedicated_fp32_{f32_stat.lower()}"
    bl_passed: bool | None = None
    if base_low_f32 is not None:
        bl_ok_s, bl_p_val, bl_err = _validate_leaf_parity_record(
            base_low_f32, name="baseline_low_vs_fp32", rtol=par_rtol, atol=par_atol
        )
        if not bl_ok_s:
            return False, "UNMEASURED", bl_err
        bl_passed = bl_p_val
    exp_base_drift = bool(base_low_f32 is not None and bl_passed is False)
    if par.get("baseline_fp32_drift") is not exp_base_drift:
        return False, "UNMEASURED", "missing_or_contradictory_baseline_fp32_drift_flag"

    _fp32_numeric_evidence_keys = frozenset(
        {
            "n_tensors",
            "unique_tensor_pairs_compared",
            "n_elements_compared",
            "n_numeric_non_tensor_leaves",
            "n_metadata_leaves",
            "n_non_tensor_leaves",
            "output_alias_consistent",
            "output_storage_alias_consistent",
            "max_abs_diff",
            "max_rel_diff",
            "max_norm_violation",
            "has_nan_or_inf",
            "diff_overflow",
        }
    )
    if f32_stat == "SKIPPED_HIGHER_PRECISION_FP64":
        if (
            f32.get("output_precision_verified") is not True
            or not isinstance(f32.get("passed"), bool)
            or f32["passed"] is not sd_passed
        ):
            return False, "UNMEASURED", "invalid_fp64_skip_for_dtype_or_unverified_precision"
        if any(k in f32 for k in _fp32_numeric_evidence_keys):
            return False, "UNMEASURED", "contradictory_numeric_evidence_on_fp64_skip_record"
    elif f32_stat == "IDENTICAL_TO_SAME_DTYPE":
        if f32.get("output_precision_verified") is not True:
            return False, "UNMEASURED", "missing_or_false_output_precision_verified_on_identical_fp32"
        f32_ok_s, f32_p, f32_err = _validate_leaf_parity_record(
            f32, name="fp32_reference", rtol=par_rtol, atol=par_atol
        )
        if not f32_ok_s or f32_p is not sd_passed:
            return False, "UNMEASURED", f32_err if not f32_ok_s else "contradictory_identical_fp32_passed"
        for cmp_k in (
            "reason",
            "n_tensors",
            "unique_tensor_pairs_compared",
            "n_elements_compared",
            "n_numeric_non_tensor_leaves",
            "n_non_tensor_leaves",
            "n_metadata_leaves",
            "output_alias_consistent",
            "output_storage_alias_consistent",
            "max_abs_diff",
            "max_rel_diff",
            "max_norm_violation",
            "has_nan_or_inf",
            "diff_overflow",
        ):
            if f32.get(cmp_k) != sd.get(cmp_k):
                return False, "UNMEASURED", f"identical_fp32_diverges_from_same_dtype({cmp_k})"
    elif f32_stat == "PASSED":
        if f32.get("output_precision_verified") is not True:
            return False, "UNMEASURED", "missing_or_false_output_precision_verified_on_fp32_passed"
        f32_ok_s, f32_p, f32_err = _validate_leaf_parity_record(
            f32, name="fp32_reference", rtol=par_rtol, atol=par_atol
        )
        if not f32_ok_s or f32_p is not True:
            return False, "UNMEASURED", f32_err if not f32_ok_s else "contradictory_fp32_passed_false"
    elif f32_stat == "FAILED":
        f32_ok_s, f32_p, f32_err = _validate_leaf_parity_record(
            f32, name="fp32_reference", rtol=par_rtol, atol=par_atol
        )
        if not f32_ok_s or f32_p is not False:
            return False, "UNMEASURED", f32_err if not f32_ok_s else "contradictory_fp32_failed_passed_flag"
    elif f32_stat == "ERROR":
        if f32.get("passed") is not False:
            return False, "UNMEASURED", "contradictory_fp32_error_passed_flag"
        if any(k in f32 for k in _fp32_numeric_evidence_keys) or f32.get("output_precision_verified") is True:
            return False, "UNMEASURED", "contradictory_numeric_evidence_on_fp32_error_record"
    elif f32_stat in ("UNSUPPORTED", "INTERNAL_DOWNCAST_UNVERIFIED"):
        if f32.get("passed") is not None:
            return False, "UNMEASURED", "contradictory_fp32_unverified_passed_flag"
        if any(k in f32 for k in _fp32_numeric_evidence_keys):
            return False, "UNMEASURED", f"contradictory_numeric_evidence_on_fp32_{f32_stat.lower()}_record"
        if f32_stat == "UNSUPPORTED" and "output_precision_verified" in f32:
            return False, "UNMEASURED", "contradictory_output_precision_verified_on_fp32_unsupported_record"
        if (
            f32_stat == "INTERNAL_DOWNCAST_UNVERIFIED"
            and "output_precision_verified" in f32
            and f32["output_precision_verified"] is not False
        ):
            return False, "UNMEASURED", "contradictory_output_precision_verified_on_fp32_downcast_record"

    # Re-derive exact ground-truth parity status from verified leaf evidence (explicitly surfacing baseline FP32 drift.)
    if (not sd_passed) or (not pw_passed) or (not tp_passed) or (not se_passed) or f32_stat in ("FAILED", "ERROR"):
        derived_passed = False
        derived_pstat = "FAILED"
    elif f32_stat in ("UNSUPPORTED", "INTERNAL_DOWNCAST_UNVERIFIED"):
        derived_passed = True
        derived_pstat = "PASSED_SAME_DTYPE_ONLY"
    elif exp_base_drift:
        derived_passed = True
        derived_pstat = "PASSED_BASELINE_FP32_DRIFT"
    else:
        derived_passed = True
        derived_pstat = "PASSED"

    # Reject internal AND top-level contradictions in forged reports.
    if (
        passed_decl is not derived_passed
        or p_stat != derived_pstat
        or bench_rep["parity_passed"] is not derived_passed
        or bench_rep["parity_status"] != derived_pstat
    ):
        return (
            False,
            "UNMEASURED",
            f"contradictory_parity_record(declared={passed_decl}/{p_stat}, derived={derived_passed}/{derived_pstat})",
        )

    return Parity(True, derived_passed, derived_pstat, f32_stat)
