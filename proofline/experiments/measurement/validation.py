"""Replay the v2 benchmark protocol, attach measured evidence and render reports."""

from __future__ import annotations

import copy
import math
from typing import Any

from proofline._utils import sanitize_json as _sanitize_json
from proofline.experiments.measurement.contracts import (
    _BENCH_SCHEMA_VERSION,
    _OFFICIAL_BOOTSTRAP_RESAMPLES,
    _OFFICIAL_BOOTSTRAP_SEED,
    _VALID_EVIDENCE_TIERS,
)
from proofline.experiments.measurement.statistics import (
    _evaluate_bench_decision,
)
from proofline.experiments.measurement.workload import (
    _module_structure_fingerprint,
    _parse_bench_dtype_strict,
)

from .records import _finite_nonneg_num as _finite_nonneg_num
from .records import _finite_num as _finite_num
from .records import _finite_pos_num as _finite_pos_num
from .records import _safe_parse_bounded_int as _safe_parse_bounded_int
from .replay_environment import environment, protocol
from .replay_identity import binding
from .replay_inference import inference
from .replay_parity import _validate_leaf_parity_record as _validate_leaf_parity_record
from .replay_parity import parity


def validate_bench_report(
    bench_rep: Any,
    *,
    expected_device: str | None = None,
    expected_dtype: str | None = None,
    expected_workload: dict[str, Any] | None = None,
    require_workload_binding: bool = False,
    expected_bootstrap_resamples: int = _OFFICIAL_BOOTSTRAP_RESAMPLES,
    expected_bootstrap_seed: int = _OFFICIAL_BOOTSTRAP_SEED,
) -> tuple[bool, str, str]:
    """Fail-closed schema, raw-sample recomputation, consistency, hardware, and workload-identity validator for `benchmark_pair` dicts.

    Re-derives summaries, bootstrap CIs (under the fixed expected bootstrap protocol), exact sign test, parity,
    timing validity, formatter-required fields, and evidence tier strictly from underlying raw paired samples and
    verified records; malformed, contradictory, or forged reports ALWAYS return `(False, "UNMEASURED", reason)` —
    NEVER a `MEASURED*` prefix."""
    # Lock official validator strictly to the official producer bootstrap protocol `(2000, 0)`
    if (
        isinstance(expected_bootstrap_resamples, bool)
        or not isinstance(expected_bootstrap_resamples, int)
        or expected_bootstrap_resamples != _OFFICIAL_BOOTSTRAP_RESAMPLES
    ):
        raise ValueError(
            f"validate_bench_report locks expected_bootstrap_resamples={_OFFICIAL_BOOTSTRAP_RESAMPLES}, "
            f"got {expected_bootstrap_resamples!r}"
        )
    if (
        isinstance(expected_bootstrap_seed, bool)
        or not isinstance(expected_bootstrap_seed, int)
        or expected_bootstrap_seed != _OFFICIAL_BOOTSTRAP_SEED
    ):
        raise ValueError(
            f"validate_bench_report locks expected_bootstrap_seed={_OFFICIAL_BOOTSTRAP_SEED}, "
            f"got {expected_bootstrap_seed!r}"
        )

    if not isinstance(bench_rep, dict) or bench_rep.get("ok") is not True:
        return False, "UNMEASURED", "missing_or_failed_bench_report"
    if bench_rep.get("schema_version") != _BENCH_SCHEMA_VERSION:
        return False, "UNMEASURED", f"missing_or_unsupported_schema_version({bench_rep.get('schema_version')!r})"
    if not isinstance(bench_rep.get("label_baseline"), str) or not bench_rep["label_baseline"].strip():
        return False, "UNMEASURED", "missing_or_invalid_label_baseline"
    if not isinstance(bench_rep.get("label_candidate"), str) or not bench_rep["label_candidate"].strip():
        return False, "UNMEASURED", "missing_or_invalid_label_candidate"

    env = bench_rep.get("environment")
    bu = bench_rep.get("baseline_us")
    cu = bench_rep.get("candidate_us")
    pc = bench_rep.get("paired_comparison")
    par = bench_rep.get("parity")
    wi = bench_rep.get("workload_identity")
    raw_s = bench_rep.get("raw_samples_us")
    if not all(isinstance(x, dict) for x in (env, bu, cu, pc, par, wi, raw_s)):
        return False, "UNMEASURED", "incomplete_bench_report_schema_or_missing_raw_samples"

    machine = environment(env, wi)
    if isinstance(machine, tuple):
        return machine
    run = protocol(bench_rep, env, pc, par, bu, cu)
    if isinstance(run, tuple):
        return run
    stats = inference(raw_s, pc, bu, cu, run, expected_bootstrap_resamples, expected_bootstrap_seed)
    if isinstance(stats, tuple):
        return stats
    identity = binding(
        bench_rep,
        wi,
        machine,
        run.isolation,
        expected_device=expected_device,
        expected_dtype=expected_dtype,
        expected_workload=expected_workload,
        require_workload_binding=require_workload_binding,
    )
    if isinstance(identity, tuple):
        return identity
    checks = parity(bench_rep, par, run, machine.dtype)
    if isinstance(checks, tuple):
        return checks

    def _verify_all_decisions(exp_dec: dict[str, Any]) -> tuple[bool, str]:
        checks = (
            ("regression_gate_status", bench_rep.get("regression_gate_status"), exp_dec["regression_gate_status"]),
            (
                "point_estimate_regression_ok",
                pc.get("point_estimate_regression_ok"),
                exp_dec["point_estimate_regression_ok"],
            ),
            ("confidence_regression_ok", pc.get("confidence_regression_ok"), exp_dec["confidence_regression_ok"]),
            ("performance_verdict", bench_rep.get("performance_verdict"), exp_dec["performance_verdict"]),
            ("verdict", bench_rep.get("verdict"), exp_dec["verdict"]),
            ("evidence_tier", bench_rep.get("evidence_tier"), exp_dec["evidence_tier"]),
            ("speedup_valid", bench_rep.get("speedup_valid"), exp_dec["speedup_valid"]),
            ("point_gate_passed", bench_rep.get("point_gate_passed"), exp_dec["point_gate_passed"]),
            ("confidence_gate_passed", bench_rep.get("confidence_gate_passed"), exp_dec["confidence_gate_passed"]),
            ("gate_passed", bench_rep.get("gate_passed"), exp_dec["gate_passed"]),
            (
                "statistically_distinguishable",
                pc.get("statistically_distinguishable"),
                exp_dec["statistically_distinguishable"],
            ),
        )
        for nm, got_v, exp_v in checks:
            if type(got_v) is not type(exp_v) or got_v != exp_v:
                return False, f"contradictory_{nm}({got_v!r} vs {exp_v!r})"
        return True, "ok"

    exp_dec = _evaluate_bench_decision(
        check_parity=checks.checked,
        parity_ok=checks.passed,
        parity_status=checks.status,
        timing_valid=True,
        iters=run.iterations,
        ab_ba_balanced=run.balanced,
        n_balanced_blocks=run.blocks,
        target_isolation=run.isolation,
        max_regression_pct=run.regression_limit,
        regression_pct_raw=stats.regression_pct,
        speedup_ci95_x_raw=stats.speedup_ci,
        regression_ci95_pct_raw=stats.regression_ci,
        conflicting_metrics=pc["conflicting_metrics"],
        sign_test_p=stats.sign_p,
        sign_pos=stats.positive,
        sign_neg=stats.negative,
        regression_pct_frac=stats.regression,
        regression_ci95_frac=stats.bounds,
        workload_bound=identity.bound,
    )
    dec_ok, dec_err = _verify_all_decisions(exp_dec)
    if not dec_ok:
        return False, "UNMEASURED", dec_err
    if not checks.checked:
        return True, "MEASURED_UNVERIFIED_PARITY", "parity_skipped"
    if not checks.passed:
        return True, "MEASURED_PARITY_FAILED", "parity_failed"
    if run.isolation != "ISOLATED_CLONE":
        return True, "MEASURED_UNISOLATED_CALLABLE", "unisolated_callable_target"
    if identity.unbound_workload:
        return True, "MEASURED_UNBOUND_WORKLOAD", "plan_or_callable_missing_verifiable_workload_or_layout_identity"
    if identity.baseline_only_bound:
        return (
            True,
            "MEASURED_BASELINE_ONLY_BOUND",
            "baseline_and_input_bound_but_expected_plan_lacks_candidate_identity",
        )
    if checks.status == "PASSED_SAME_DTYPE_ONLY":
        return True, "MEASURED_SAME_DTYPE_ONLY", f"fp32_reference_{checks.reference_status.lower()}"
    if checks.status == "PASSED_BASELINE_FP32_DRIFT":
        return True, "MEASURED_BASELINE_FP32_DRIFT", "baseline_low_vs_fp32_failed"
    return True, "MEASURED", "verified_paired_measurement"


def attach_bench_to_plan(
    plan: dict[str, Any],
    bench_rep: dict[str, Any],
    *,
    expected_candidate: Any | None = None,
) -> dict[str, Any]:
    """Attach a validated `benchmark_pair` report to an `optimize_module` plan without allowing fake candidate-bound MEASURED."""
    out = copy.deepcopy(plan)
    ext = dict(out.get("external_evidence") or {})
    ext["paired_benchmark"] = copy.deepcopy(bench_rep)
    out["external_evidence"] = ext

    exp_wl = copy.deepcopy(out.get("workload_identity")) if isinstance(out.get("workload_identity"), dict) else None
    candidate_plan_conflict: str | None = None
    if exp_wl is not None and expected_candidate is not None:
        _, dk_plan = _parse_bench_dtype_strict(out.get("dtype") or exp_wl.get("dtype_canonical") or "fp32")
        c_dig, c_cnt, c_kind = _module_structure_fingerprint(expected_candidate, dk_plan)
        c_cls = type(expected_candidate).__qualname__
        # NEVER overwrite existing plan candidate identity: check digest, class, param_count, AND identity_kind first.
        existing_dig = exp_wl.get("candidate_structure_digest")
        existing_cls = exp_wl.get("candidate_class")
        existing_cnt = exp_wl.get("candidate_param_count")
        existing_kind = exp_wl.get("candidate_identity_kind")
        if existing_dig is not None and (not isinstance(existing_dig, str) or existing_dig != c_dig):
            candidate_plan_conflict = "expected_candidate_structure_conflicts_with_plan_workload_identity"
        elif existing_cls is not None and (not isinstance(existing_cls, str) or existing_cls != c_cls):
            candidate_plan_conflict = f"expected_candidate_class_conflicts_with_plan({c_cls!r}_vs_{existing_cls!r})"
        elif existing_cnt is not None and (
            isinstance(existing_cnt, bool) or not isinstance(existing_cnt, int) or existing_cnt != c_cnt
        ):
            candidate_plan_conflict = (
                f"expected_candidate_param_count_conflicts_with_plan({c_cnt!r}_vs_{existing_cnt!r})"
            )
        elif existing_kind is not None and (
            not isinstance(existing_kind, str) or (existing_kind != "unspecified" and existing_kind != c_kind)
        ):
            candidate_plan_conflict = (
                f"expected_candidate_identity_kind_conflicts_with_plan({c_kind!r}_vs_{existing_kind!r})"
            )
        else:
            if existing_cls is None:
                exp_wl["candidate_class"] = c_cls
            if existing_dig is None:
                exp_wl["candidate_identity_kind"] = c_kind
                exp_wl["candidate_structure_digest"] = c_dig
                exp_wl["candidate_param_count"] = c_cnt

    if candidate_plan_conflict is not None:
        b_ok, derived_tier, reason = False, "UNMATCHED_WORKLOAD", candidate_plan_conflict
    else:
        b_ok, derived_tier, reason = validate_bench_report(
            bench_rep,
            expected_device=out.get("device"),
            expected_dtype=out.get("dtype"),
            expected_workload=exp_wl,
            require_workload_binding=True,
        )
    ev = dict(out.get("evidence_tiers") or {})
    # Never write a MEASURED* tier when validation failed.
    if b_ok and derived_tier in _VALID_EVIDENCE_TIERS:
        ev["paired_candidate_speedup"] = derived_tier
    elif derived_tier == "UNMATCHED_WORKLOAD":
        ev["paired_candidate_speedup"] = "UNMATCHED_WORKLOAD"
    else:
        ev["paired_candidate_speedup"] = "UNMEASURED"
    out["evidence_tiers"] = ev
    # Preserve original baseline-only plan identity AND persist validated candidate-bound identity so re-validation is self-contained & reproducible
    if exp_wl is not None and expected_candidate is not None and candidate_plan_conflict is None and b_ok:
        if "plan_workload_identity" not in out and isinstance(out.get("workload_identity"), dict):
            out["plan_workload_identity"] = copy.deepcopy(out["workload_identity"])
        out["workload_identity"] = copy.deepcopy(exp_wl)
    ext["paired_benchmark_validation"] = {
        "valid": b_ok,
        "derived_evidence_tier": ev["paired_candidate_speedup"],
        "reason": reason,
        "validated_workload_identity": copy.deepcopy(exp_wl)
        if (b_ok and exp_wl is not None and candidate_plan_conflict is None)
        else None,
    }
    return _sanitize_json(out)


def format_bench_report(rep: dict[str, Any]) -> str:
    """Format a `benchmark_pair` output directly from raw verified floats where available."""
    if not rep.get("ok"):
        return f"[Bench] ABORTED: {rep.get('reason', 'unknown error')}"
    env = rep["environment"]
    b = rep["baseline_us"]
    c = rep["candidate_us"]
    p = rep["paired_comparison"]
    par = rep["parity"]
    timing_ok = bool(p.get("timing_valid", True))
    if timing_ok:
        sp_val = (
            p.get("speedup_median_x_raw")
            if p.get("speedup_median_x_raw") is not None
            else p.get("speedup_median_x")
        )
        sp_s = f"{float(sp_val):.3f}x" if sp_val is not None else "n/a"
        sp_ci = p.get("speedup_ci95_x_raw") or p.get("speedup_ci95_x")
        ci_s = f"[{float(sp_ci[0]):.3f}x, {float(sp_ci[1]):.3f}x]" if sp_ci else "n/a"
        reg_val = (
            p.get("regression_pct_raw") if p.get("regression_pct_raw") is not None else p.get("regression_pct")
        )
        reg_s = f"{float(reg_val):+.2f}%" if reg_val is not None else "n/a"
        perf_line = f"  Primary Speedup (↑): {sp_s} (95% CI {ci_s}) | Median Regression (↓): {reg_s} | speedup_valid={rep.get('speedup_valid')}"
    else:
        t_reason = p.get("reason") or "timing_invalid"
        perf_line = f"  Primary Speedup (↑): N/A (timing_valid=False; reason={t_reason}) | Median Regression (↓): N/A | speedup_valid=False"

    def _fmt_us(v: Any) -> str:
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            return f"{float(v):.2f} us"
        return "n/a"

    b_med = b.get("median_us_raw") if b.get("median_us_raw") is not None else b.get("median_us")
    b_mean = b.get("mean_us_raw") if b.get("mean_us_raw") is not None else b.get("mean_us")
    c_med = c.get("median_us_raw") if c.get("median_us_raw") is not None else c.get("median_us")
    c_mean = c.get("mean_us_raw") if c.get("mean_us_raw") is not None else c.get("mean_us")
    lines = [
        f"[Bench] {rep['label_baseline']} vs {rep['label_candidate']} on {env['device_name']} ({env['dtype']})",
        f"  Verdict : {rep['verdict']} (perf={rep.get('performance_verdict')}, parity={rep.get('parity_status')}, reg_gate={rep.get('regression_gate_status')}) | Gate={'PASS' if rep['gate_passed'] else 'FAIL'} (point={'PASS' if rep.get('point_gate_passed') else 'FAIL'}, ci={'PASS' if rep.get('confidence_gate_passed') else 'FAIL'}) | Evidence={rep['evidence_tier']}",
        f"  Protocol: n={b['n']} interleaved (AB={env.get('ab_pairs')}, BA={env.get('ba_pairs')}, blocks={p.get('n_balanced_blocks')}) | cache_perturb={env.get('cache_perturbation_status')} ({env['l2_flush_bytes'] // (1024 * 1024)} MiB) | seed={env['seed']}",
        f"  Baseline  (↓): median={_fmt_us(b_med)} | mean={_fmt_us(b_mean)} | p95={_fmt_us(b.get('p95_us'))} | worst={_fmt_us(b.get('worst_us'))}",
        f"  Candidate (↓): median={_fmt_us(c_med)} | mean={_fmt_us(c_mean)} | p95={_fmt_us(c.get('p95_us'))} | worst={_fmt_us(c.get('worst_us'))}",
        perf_line,
    ]
    if par.get("checked"):
        sd = par.get("same_dtype") or {}
        f32 = par.get("fp32_reference") or {}
        drift_note = " | WARNING: baseline_low_vs_fp32 FAILED" if par.get("baseline_fp32_drift") else ""
        lines.append(
            f"  Parity Gate  : status={par.get('status')} (rtol={par['rtol']}, atol={par['atol']}) | "
            f"same_dtype max_abs={sd.get('max_abs_diff')} | fp32_ref={f32.get('status')} max_abs={f32.get('max_abs_diff')}{drift_note}"
        )
    else:
        lines.append(
            "  Parity Gate  : SKIPPED (--no-parity; numerical equivalence not verified; speedup_valid=False)"
        )
    return "\n".join(lines)
