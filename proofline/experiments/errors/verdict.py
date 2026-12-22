"""Project native diagnoses into the error-localization report contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

from proofline._native import diagnosis
from proofline.experiments.errors.execution import Comparison, Evidence, Row
from proofline.experiments.errors.intervention import Layers, public_layer
from proofline.experiments.errors.policy import policy
from proofline.experiments.errors.scalars import _sanitize_json


@dataclass(frozen=True, slots=True)
class Verdict:
    passed: bool
    causes: list[Row]
    primary: str
    has_shared_nonfinite: bool
    witness: Comparison


def _contrast(case: Evidence, structural: bool) -> diagnosis.Contrast:
    summary: Row = case.vs_reference.summary
    promoted: Row = case.vs_promoted.summary
    flush: int = int(summary.get("underflow_flush_count") or 0)
    # A finite or structural discrepancy is informative even if another
    # element of the promoted reference is itself nonfinite.
    independent: bool = not promoted["passed"] and any(
        not witness.get("passed")
        and (
            witness.get("kind") in ("shape_mismatch", "structural_mismatch", "dtype_mismatch")
            or not (witness.get("ref_nan_count") or witness.get("ref_inf_count"))
            or int(witness.get("n_fail_finite") or 0) > 0
            or int(witness.get("ref_finite_cand_nonfinite_count") or 0) > 0
        )
        for witness in case.vs_promoted.leaves
    )
    return diagnosis.Contrast(
        vs_reference=summary["passed"],
        vs_baseline=case.vs_baseline.summary["passed"],
        vs_promoted=promoted["passed"],
        structural=structural,
        shared_nonfinite=case.nonfinite,
        reference_nonfinite=bool(summary.get("ref_nan_count") or summary.get("ref_inf_count")),
        candidate_nonfinite=bool(summary["nan_count"] or summary["inf_count"]),
        nonfinite_mismatch=bool(summary["nonfinite_mismatch_count"]),
        only_underflow=flush > 0 and flush == int(summary.get("n_fail_finite") or 0),
        promoted_reference_nonfinite=bool(promoted.get("ref_nan_count") or promoted.get("ref_inf_count")),
        independent_promoted_mismatch=independent,
    )


def classify(
    case: Evidence,
    dk: str,
    allow_matching_nonfinite: bool,
    static_check: Row | None,
    tf32_caused: bool | None,
    tf32_probe_error: str | None,
    has_struct_mm: bool,
) -> Verdict:
    # Root-cause attribution
    static_bound_exceeded: bool = bool(
        static_check is not None
        and static_check.get("exceeds_static_rounding_bound")
        and not static_check.get("observed_nonfinite")
    )
    has_static_high_finding: bool = static_check is not None and any(
        isinstance(finding, Mapping) and str(finding.get("severity") or "").strip().lower() == "high"
        for finding in static_check.get("findings") or []
    )
    has_static_incomplete: bool = bool(
        static_check is not None
        and (
            static_check.get("analysis_complete") is False
            or static_check.get("budget_exhausted") is True
            or str(static_check.get("status") or "pass").strip().lower() not in ("pass", "warn")
        )
    )
    runs: diagnosis.Replays = diagnosis.Replays(
        reference=case.reference.deterministic,
        baseline=case.baseline.deterministic,
        candidate=case.candidate.deterministic,
        promoted=case.promoted.deterministic,
        opaque=case.opaque,
        repeats_match=case.repeat_consistent,
    )
    passed, reasons, witness = diagnosis.diagnose(
        runs,
        _contrast(case, has_struct_mm),
        bound_exceeded=static_bound_exceeded,
        high=has_static_high_finding,
        incomplete=has_static_incomplete,
        tf32_confirmed=tf32_caused is True,
        tf32_failed=tf32_probe_error is not None,
        allow_matching_nonfinite=allow_matching_nonfinite,
    )
    causes: list[Row] = [_describe(reason, case, dk, static_check, tf32_probe_error) for reason in reasons]
    if not passed and static_check:
        findings: list[Row] = list(static_check.get("findings") or [])
        findings.sort(key=lambda sf: str(sf.get("severity") or "").strip().lower() != "high")
        for sf in findings[:5]:
            causes.append(
                {
                    "cause": f"STATIC_{sf['code']}",
                    "confidence": "STATIC",
                    "detail": f"Line {sf.get('line')}: {sf.get('message')}",
                }
            )
    primary: str = "NONE_PASSED" if passed else causes[0]["cause"] if causes else "UNKNOWN"
    return Verdict(passed, causes, primary, case.nonfinite, case.comparisons[witness])


def _describe(
    reason: str,
    case: Evidence,
    dk: str,
    static_check: Row | None,
    tf32_probe_error: str | None,
) -> Row:
    match reason:
        case "reference_instability":
            rdet_abs = case.reference.determinism_check["max_abs_diff"]
            rdet_desc = f"{rdet_abs:.4g}" if rdet_abs is not None else "shape/nonfinite_mismatch"
            return {
                "cause": "BASELINE_NON_DETERMINISTIC",
                "confidence": "CONFIRMED",
                "detail": (
                    f"Two identical strict-FP32 baseline runs on fresh isolated instances disagreed (max_abs_diff={rdet_desc}); "
                    "cannot attribute discrepancy to a candidate formula bug while the reference baseline is non-deterministic."
                ),
            }
        case "candidate_instability":
            det_abs = case.candidate.determinism_check["max_abs_diff"]
            det_desc = f"{det_abs:.4g}" if det_abs is not None else "shape/nonfinite_mismatch"
            return {
                "cause": "NON_DETERMINISTIC_OR_RACE",
                "confidence": "CONFIRMED",
                "detail": (
                    f"Two identical candidate runs on fresh isolated instances disagreed (max_abs_diff={det_desc}); "
                    "indicates race condition, atomic non-determinism, uninitialized memory, or unisolated shared-state mutation."
                ),
            }
        case "promotion_instability":
            fdet_abs = case.promoted.determinism_check["max_abs_diff"]
            fdet_desc = f"{fdet_abs:.4g}" if fdet_abs is not None else "shape/nonfinite_mismatch"
            return {
                "cause": "NON_DETERMINISTIC_OR_RACE",
                "confidence": "CONFIRMED",
                "detail": (
                    f"Two identical strict-FP32 candidate runs disagreed (max_abs_diff={fdet_desc}); "
                    "cannot confirm a deterministic formula bug while the strict-FP32 candidate path is non-deterministic."
                ),
            }
        case "opaque":
            return {
                "cause": "UNCOPYABLE_OPAQUE_OUTPUT",
                "confidence": "CONFIRMED",
                "detail": (
                    "Model output contains an uncopyable/opaque object whose snapshot fell back to "
                    "`_OpaqueDetachedSnapshot`; failing closed because determinism and numerical parity cannot be verified."
                ),
            }
        case "mutation":
            return {
                "cause": "STATEFUL_MUTATION_ACROSS_CALLS",
                "confidence": "CONFIRMED",
                "detail": (
                    f"Repeated invocation on the same instance diverged across calls "
                    f"(candidate_stateful={case.candidate_stateful}, baseline_stateful={case.baseline_stateful}, "
                    f"vs_fp32_rep_passed={case.vs_reference.repeat_passed}, vs_same_rep_passed={case.vs_baseline.repeat_passed}, cand_fp32_rep_passed={case.vs_promoted.repeat_passed})."
                ),
            }
        case "unresolved_promotion":
            c32_ref_nf = int(case.vs_promoted.summary.get("ref_nan_count") or 0) + int(
                case.vs_promoted.summary.get("ref_inf_count") or 0
            )
            return {
                "cause": "REFERENCE_NONFINITE_UNRESOLVED",
                "confidence": "INCONCLUSIVE",
                "detail": (
                    f"Strict IEEE FP32 reference itself produced {c32_ref_nf} nonfinite value(s) "
                    f"(ref_nan={case.vs_promoted.summary.get('ref_nan_count', 0)}, ref_inf={case.vs_promoted.summary.get('ref_inf_count', 0)}; "
                    f"cand_nan={case.vs_promoted.summary.get('nan_count', 0)}, cand_inf={case.vs_promoted.summary.get('inf_count', 0)}); "
                    "cannot confirm a candidate formula bug when the strict FP32 reference output is nonfinite."
                ),
            }
        case "formula":
            c32_abs = case.vs_promoted.summary["max_abs_diff"]
            c32_str = f"{c32_abs:.4g}" if c32_abs is not None else "nonfinite_or_shape_mismatch"
            return {
                "cause": "SEMANTIC_OR_FORMULA_BUG",
                "confidence": "CONFIRMED",
                "detail": (
                    f"Candidate STILL diverges under strict IEEE FP32 (allow_tf32=False, highest) "
                    f"with max_abs_diff={c32_str}, norm_violation={case.vs_promoted.summary['max_norm_violation']:.4g}; "
                    "cannot be blamed on BF16/FP16/TF32 rounding."
                ),
            }
        case "structure":
            return {
                "cause": "SEMANTIC_OR_FORMULA_BUG",
                "confidence": "CONFIRMED",
                "detail": (
                    f"Candidate produced a structural/shape/dtype mismatch in {dk} despite passing in strict FP32; "
                    "indicates dtype-dependent control flow or structural defect rather than rounding loss."
                ),
            }
        case "tf32":
            return {
                "cause": "TF32_MANTISSA_TRUNCATION",
                "confidence": "CONFIRMED",
                "detail": "Error clears when TF32-eligible matmul/conv ops are forced to strict IEEE FP32; caused by TF32 10-bit mantissa truncation.",
            }
        case "indeterminate_tf32":
            return {
                "cause": "TF32_OR_PRECISION_UNVERIFIED",
                "confidence": "INCONCLUSIVE",
                "detail": (
                    f"Candidate failed under ambient CUDA FP32/TF32 and passed under strict FP32, "
                    f"but TF32 dispatch intervention probe failed ({tf32_probe_error}); cannot confirm or rule out TF32."
                ),
            }
        case "unresolved_reference":
            return {
                "cause": "REFERENCE_NONFINITE_UNRESOLVED",
                "confidence": "INCONCLUSIVE",
                "detail": (
                    f"Strict IEEE FP32 reference produced {case.vs_reference.summary['nonfinite_mismatch_count']} nonfinite value(s) "
                    f"(ref_nan={case.vs_reference.summary.get('ref_nan_count', 0)}, ref_inf={case.vs_reference.summary.get('ref_inf_count', 0)}) "
                    f"while candidate remained finite in {dk}; strict FP32 outputs themselves contained nonfinite values."
                ),
            }
        case "overflow":
            c32_any_nf = (
                int(case.vs_promoted.summary.get("ref_nan_count") or 0)
                + int(case.vs_promoted.summary.get("ref_inf_count") or 0)
                + int(case.vs_promoted.summary.get("nan_count") or 0)
                + int(case.vs_promoted.summary.get("inf_count") or 0)
            )
            if c32_any_nf > 0:
                fp32_clause = (
                    "whereas strict IEEE FP32 matched elementwise "
                    "(note: strict FP32 outputs also contained matching nonfinite values)."
                )
            else:
                fp32_clause = (
                    "whereas strict IEEE FP32 succeeded cleanly "
                    "(exponent range overflow or singular domain under quantization)."
                )
            nf_detail = (
                f"Candidate produced {case.vs_reference.summary['nonfinite_mismatch_count']} nonfinite mismatch(es) "
                f"(nan={case.vs_reference.summary['nan_count']}, inf={case.vs_reference.summary['inf_count']}, "
                f"ref_nan={case.vs_reference.summary.get('ref_nan_count', 0)}, ref_inf={case.vs_reference.summary.get('ref_inf_count', 0)}) in {dk}, "
                f"{fp32_clause}"
            )
            return {
                "cause": "NONFINITE_NAN_OR_OVERFLOW",
                "confidence": "CONFIRMED",
                "detail": nf_detail,
            }
        case "underflow":
            return {
                "cause": "SUBNORMAL_FLUSH_OR_UNDERFLOW",
                "confidence": "CONFIRMED",
                "detail": (
                    f"Candidate flushed {case.vs_reference.summary['underflow_flush_count']} non-zero reference value(s) "
                    f"to exact zero in {dk} while strict IEEE FP32 preserved them."
                ),
            }
        case "precision":
            v32_abs = case.vs_reference.summary["max_abs_diff"]
            v32_str = f"{v32_abs:.4g}" if v32_abs is not None else "mismatch"
            c32_any_nf = (
                int(case.vs_promoted.summary.get("ref_nan_count") or 0)
                + int(case.vs_promoted.summary.get("ref_inf_count") or 0)
                + int(case.vs_promoted.summary.get("nan_count") or 0)
                + int(case.vs_promoted.summary.get("inf_count") or 0)
            )
            fp32_lead = (
                f"Strict IEEE FP32 promotion matched elementwise (note: strict FP32 outputs also contained matching nonfinite values; max_abs_diff={case.vs_promoted.summary['max_abs_diff']:.4g})"
                if c32_any_nf > 0
                else f"Strict IEEE FP32 promotion passes cleanly (max_abs_diff={case.vs_promoted.summary['max_abs_diff']:.4g})"
            )
            return {
                "cause": "PRECISION_ACCUM_OR_DTYPE_LOSS",
                "confidence": "LIKELY",
                "detail": (
                    f"{fp32_lead}, "
                    f"indicating the {dk} discrepancy ({v32_str}) is dtype/precision-dependent "
                    "(typically low-precision rounding/accumulation loss; dtype-specific branching or dispatch "
                    "cannot be ruled out from FP32 promotion alone)."
                ),
            }
        case "baseline_instability":
            bld_abs = case.baseline.determinism_check["max_abs_diff"]
            bld_desc = f"{bld_abs:.4g}" if bld_abs is not None else "shape/nonfinite_mismatch"
            return {
                "cause": "BASELINE_NON_DETERMINISTIC",
                "confidence": "CONFIRMED",
                "detail": (
                    f"Two identical baseline runs at target dtype {dk} disagreed (max_abs_diff={bld_desc}); "
                    f"cannot attribute target-dtype divergence to deterministic baseline {dk} rounding."
                ),
            }
        case "baseline_drift":
            vs_abs = case.vs_baseline.summary["max_abs_diff"]
            vs_str = f"{vs_abs:.4g}" if vs_abs is not None else "mismatch"
            return {
                "cause": "BASELINE_LOW_PRECISION_DIVERGENCE",
                "confidence": "LIKELY",
                "detail": (
                    f"Candidate passes vs strict IEEE FP32 reference, but differs from baseline at target dtype {dk} "
                    f"(max_abs_diff={vs_str}); baseline behavior is dtype-dependent under {dk} "
                    "(typically baseline low-precision rounding/accumulation, or dtype-specific baseline behavior)."
                ),
            }
        case "shared_nonfinite":
            return {
                "cause": "SHARED_NONFINITE_OUTPUT",
                "confidence": "CONFIRMED",
                "detail": (
                    f"Baseline and candidate outputs match elementwise, but contain nonfinite NaN/Inf values "
                    f"(vs_fp32: nan={case.vs_reference.summary['nan_count']}, inf={case.vs_reference.summary['inf_count']}, "
                    f"ref_nan={case.vs_reference.summary.get('ref_nan_count', 0)}, ref_inf={case.vs_reference.summary.get('ref_inf_count', 0)}); "
                    "failing closed consistent with Proofline parity checks "
                    "(pass allow_matching_nonfinite=True to accept matching NaN/Inf masks)."
                ),
            }
        case "static_bound":
            assert static_check is not None
            return {
                "cause": "EXCEEDS_STATIC_ROUNDING_BOUND",
                "confidence": "STATIC",
                "detail": (
                    f"Observed error ({case.vs_reference.summary['max_abs_diff']}) exceeds the static ULP rounding bound "
                    f"({static_check['theoretical_max_total_error']:.4g}) of the user-supplied static artifact "
                    "(binding unverified; assumes the supplied artifact models the executed candidate); "
                    "inspect indexing, masks, synchronization, or artifact-to-model correspondence."
                ),
            }
        case "static_incomplete":
            assert static_check is not None
            st_st = str(static_check.get("status") or "inconclusive").strip().lower()
            st_reasons = "; ".join(str(x) for x in (static_check.get("inconclusive_reasons") or []))
            return {
                "cause": "STATIC_VERIFICATION_FAILED"
                if st_st in ("fail", "parse_error")
                else "STATIC_VERIFICATION_INCONCLUSIVE",
                "confidence": "CONFIRMED",
                "detail": (
                    f"Static kernel verification did not certify clean ({st_reasons or st_st}); "
                    "refusing to fail open to passed=True."
                ),
            }
    raise ValueError(f"Unknown native diagnosis: {reason}")


def _culprit(layers: Layers) -> Row | None:
    source, index = layers.localization
    if source == "unknown":
        return None
    if source == "substitution":
        best_c: Row = layers.interventions[index]
        return {
            "path": best_c["module_path"],
            "occ_idx": best_c.get("occ_idx", 0),
            "source": (
                "causal_fp32_substitution"
                if (best_c.get("fp32_preserved") is True and best_c.get("input_fp32_preserved") is not False)
                else "causal_reference_substitution"
            ),
            "error_reduction_pct": best_c["error_reduction_pct"],
        }
    row: Row = layers.rows[index]
    upstream: bool = source == "upstream_unhooked_op"
    return {
        "path": "<root>" if upstream else row["path"],
        "occ_idx": row.get("occ_idx", 0),
        "source": source,
        "module_type": row.get("module_type_cand")
        if upstream
        else row["module_type_cand"] or row["module_type_ref"],
        "output_max_abs_diff": row.get("output_max_abs_diff"),
    }


def report(
    case: Evidence,
    verdict: Verdict,
    layers: Layers,
    ref_capture_meta: Row,
    cand_capture_meta: Row,
    *,
    dk: str,
    dev_obj: torch.device,
    allow_matching_nonfinite: bool,
    eff_rtol: float,
    eff_atol: float,
    max_module_probes: int,
    static_check: Row | None,
) -> Row:
    trace_truncated: bool = bool(ref_capture_meta["truncated"] or cand_capture_meta["truncated"])
    primary_culprit_op: Row | None = _culprit(layers)
    primary_root_cause: str = verdict.primary
    overall_passed: bool = verdict.passed
    has_shared_nonfinite: bool = verdict.has_shared_nonfinite
    causal_interventions: list[Row] = layers.interventions
    clean_layer_rows: list[Row] = [public_layer(row) for row in layers.rows]

    recommendations: list[str] = []
    if not overall_passed:
        if primary_culprit_op is not None:
            recommendations.append(
                f"Inspect culprit operator `{primary_culprit_op['path']}` ({primary_culprit_op['source']})."
            )
        if primary_root_cause == "SEMANTIC_OR_FORMULA_BUG":
            recommendations.append(
                "Fix mathematical formula, broadcast/stride, reduction axis, or mask before tuning precision."
            )
        elif primary_root_cause == "PRECISION_ACCUM_OR_DTYPE_LOSS":
            recommendations.append(
                f"Check whether `{primary_culprit_op['path'] if primary_culprit_op else 'sensitive reductions/norms'}` "
                f"loses precision under {dk} (try FP32 accumulator/weights) or uses dtype-specific dispatch."
            )
        elif primary_root_cause == "NONFINITE_NAN_OR_OVERFLOW":
            recommendations.append(
                f"Keep `{primary_culprit_op['path'] if primary_culprit_op else 'sensitive reductions/norms'}` accumulator or weights in FP32."
            )
        elif primary_root_cause == "NON_DETERMINISTIC_OR_RACE":
            recommendations.append(
                "Audit shared memory barriers, atomic reductions, or uninitialized output buffers."
            )
        elif primary_root_cause == "TF32_MANTISSA_TRUNCATION":
            recommendations.append(
                "Disable TF32 (`allow_tf32=False` / `highest`) on sensitive matmul/conv layers."
            )
        elif primary_root_cause == "BASELINE_LOW_PRECISION_DIVERGENCE":
            recommendations.append(
                f"Baseline diverges under {dk} while candidate already matches strict FP32 reference."
            )
        elif primary_root_cause == "REFERENCE_NONFINITE_UNRESOLVED":
            recommendations.append(
                "Inspect input domain or baseline numerical stability; strict IEEE FP32 reference produced NaN/Inf."
            )
        elif primary_root_cause == "SHARED_NONFINITE_OUTPUT":
            recommendations.append(
                "Inspect input domain and intermediate numerical stability (both baseline and candidate emitted NaN/Inf; "
                "pass allow_matching_nonfinite=True only for intentional masked -inf/NaN outputs)."
            )
        elif primary_root_cause == "EXCEEDS_STATIC_ROUNDING_BOUND":
            recommendations.append(
                "Observed error exceeds the static ULP rounding bound of the supplied artifact (assuming artifact matches executed candidate); "
                "inspect indexing, masks, reduction order, synchronization, or artifact binding."
            )
        elif primary_root_cause == "STATIC_VERIFICATION_INCONCLUSIVE":
            recommendations.append(
                "Static kernel verification was inconclusive or incomplete; provide a complete single-kernel static artifact or resolve the reported static inconclusive reasons before trusting kernel correctness."
            )
        elif primary_root_cause == "STATIC_VERIFICATION_FAILED":
            recommendations.append(
                "Static kernel verification failed; inspect static_ulp_cross_check findings and parse/verification errors before trusting kernel correctness."
            )
        elif primary_root_cause.startswith("STATIC_"):
            recommendations.append(
                f"Resolve high-severity static verification finding `{primary_root_cause}` before trusting kernel correctness."
            )
    elif has_shared_nonfinite:
        recommendations.append(
            "Outputs matched with allow_matching_nonfinite=True despite containing NaN/Inf values; verify nonfinite entries are intentional masks."
        )

    localization_inconclusive_reason: str | None = None
    if primary_culprit_op is None and not overall_passed:
        if trace_truncated:
            omitted_n = max(
                int(ref_capture_meta["omitted_child_modules"]),
                int(cand_capture_meta["omitted_child_modules"]),
            )
            localization_inconclusive_reason = (
                f"hook_trace_truncated: omitted {omitted_n} child module(s) under max_module_probes={max_module_probes}; "
                "increase max_module_probes to localize diverging child module"
            )
            recommendations.append(
                f"Layer hook trace was truncated (omitted {omitted_n} child module(s) under max_module_probes={max_module_probes}); "
                "rerun with a larger max_module_probes to localize the diverging child operator."
            )
        elif any(c.get("probe_failed") or c.get("input_probe_failed") for c in causal_interventions):
            localization_inconclusive_reason = (
                "causal_probe_inconclusive: one or more causal substitution/input probes failed; "
                "refusing to publish an unverified primary culprit"
            )
        elif causal_interventions and not any(c.get("causal_culprit_verified") for c in causal_interventions):
            localization_inconclusive_reason = (
                "causal_probe_subthreshold_or_multi_origin: probed suspect layer(s) did not individually "
                f"reach the {policy().causal_reduction_pct:g}% causal verification threshold (or were exonerated without a verified single origin); "
                "inspect causal_interventions and increase causal_probes to localize distributed/multi-op errors"
            )

    primary_worst_witness: Any = verdict.witness.summary.get("worst_witness")
    primary_leaf_witnesses: list[Row] = verdict.witness.leaves

    return _sanitize_json(
        {
            "ok": True,
            "passed": overall_passed,
            "dtype": dk,
            "backend": str(dev_obj),
            "candidate_isolation": case.candidate.isolation,
            "tolerances": {"rtol": eff_rtol, "atol": eff_atol},
            "summary": {
                "primary_root_cause": primary_root_cause,
                "primary_culprit_op": primary_culprit_op,
                "deterministic": case.candidate.deterministic,
                "cand_fp32_deterministic": case.promoted.deterministic,
                "baseline_deterministic": case.reference.deterministic,
                "baseline_low_deterministic": case.baseline.deterministic,
                "candidate_stateful_across_calls": case.candidate_stateful,
                "baseline_stateful_across_calls": case.baseline_stateful,
                "allow_matching_nonfinite": allow_matching_nonfinite,
                "shared_nonfinite_detected": has_shared_nonfinite,
                "fp32_promotion_passed": bool(case.vs_promoted.summary["passed"]),
                "fp32_promotion_max_abs_diff": case.vs_promoted.summary["max_abs_diff"],
                "fp32_promotion_tolerances": {"rtol": eff_rtol, "atol": eff_atol},
                "vs_fp32_ref": {
                    "passed": bool(case.vs_reference.summary["passed"]),
                    "max_abs_diff": case.vs_reference.summary["max_abs_diff"],
                    "max_rel_diff": case.vs_reference.summary["max_rel_diff"],
                    "max_norm_violation": case.vs_reference.summary["max_norm_violation"],
                    "nan_count": case.vs_reference.summary["nan_count"],
                    "inf_count": case.vs_reference.summary["inf_count"],
                    "nonfinite_mismatch_count": case.vs_reference.summary["nonfinite_mismatch_count"],
                },
                "vs_same_dtype": {
                    "passed": bool(case.vs_baseline.summary["passed"]),
                    "max_abs_diff": case.vs_baseline.summary["max_abs_diff"],
                    "max_rel_diff": case.vs_baseline.summary["max_rel_diff"],
                    "max_norm_violation": case.vs_baseline.summary["max_norm_violation"],
                },
            },
            "worst_output_witness": primary_worst_witness,
            "output_leaf_witnesses": primary_leaf_witnesses,
            "same_dtype_worst_output_witness": case.vs_baseline.summary.get("worst_witness"),
            "same_dtype_output_leaf_witnesses": case.vs_baseline.leaves,
            "layer_localization": {
                "alignment_mode": layers.alignment,
                "trace_truncated": trace_truncated,
                "max_module_probes": max_module_probes,
                "omitted_child_modules_ref": int(ref_capture_meta["omitted_child_modules"]),
                "omitted_child_modules_cand": int(cand_capture_meta["omitted_child_modules"]),
                "total_child_modules_ref": int(ref_capture_meta["total_child_modules"]),
                "total_child_modules_cand": int(cand_capture_meta["total_child_modules"]),
                "localization_inconclusive_reason": localization_inconclusive_reason,
                "n_aligned_modules": (
                    len(
                        {
                            (bool(r.get("is_root", False)), str(r["path"]))
                            for r in clean_layer_rows
                            if (not r.get("call_count_mismatch")) and not bool(r.get("is_root", False))
                        }
                    )
                    or len(
                        {
                            (bool(r.get("is_root", False)), str(r["path"]))
                            for r in clean_layer_rows
                            if not r.get("call_count_mismatch")
                        }
                    )
                ),
                "first_divergence_layer": layers.first,
                "worst_amplifier_layer": layers.amplifier,
                "causal_interventions": causal_interventions,
                "trace": clean_layer_rows,
            },
            "root_cause_attribution": verdict.causes,
            "static_ulp_cross_check": static_check,
            "recommendations": recommendations,
        }
    )
