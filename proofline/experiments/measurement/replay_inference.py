"""Recompute raw timing statistics and check agreement with the persisted estimands."""

from __future__ import annotations

from typing import Any, TypeGuard

from proofline.experiments.measurement.contracts import (
    MIN_INFERENCE_BLOCKS,
    MIN_INFERENCE_ITERS,
)
from proofline.experiments.measurement.statistics import (
    _paired_bootstrap_stats_with_exact,
    _summarize_samples,
)

from .records import (
    Inference,
    Protocol,
    Record,
    Validation,
    _finite_nonneg_num,
    _finite_num,
    _finite_pos_num,
)


def _is_sign_count(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def inference(
    raw_s: Record,
    pc: Record,
    bu: Record,
    cu: Record,
    run: Protocol,
    expected_bootstrap_resamples: int,
    expected_bootstrap_seed: int,
) -> Inference | Validation:
    n_b: int = run.iterations
    n_blk: int = run.blocks
    is_bal: bool = run.balanced
    # Recompute ALL summaries, bootstrap CIs, exact sign test, and display fields from `raw_samples_us`
    raw_b_list = raw_s.get("baseline")
    raw_c_list = raw_s.get("candidate")
    if not (
        isinstance(raw_b_list, list)
        and isinstance(raw_c_list, list)
        and len(raw_b_list) == n_b
        and len(raw_c_list) == n_b
    ):
        return False, "UNMEASURED", "missing_or_mismatched_raw_samples_length"
    raw_b: list[float] = []
    raw_c: list[float] = []
    for x in raw_b_list:
        fx = _finite_pos_num(x)
        if fx is None:
            return False, "UNMEASURED", "non_positive_or_invalid_raw_baseline_sample"
        raw_b.append(fx)
    for x in raw_c_list:
        fx = _finite_pos_num(x)
        if fx is None:
            return False, "UNMEASURED", "non_positive_or_invalid_raw_candidate_sample"
        raw_c.append(fx)

    def _close(a: Any, b: float, atol_c: float, rtol_c: float = 1e-6) -> bool:
        fa = _finite_num(a)
        if fa is None:
            return False
        return abs(fa - b) <= max(atol_c, rtol_c * abs(b))

    try:
        exp_bu = _summarize_samples(raw_b)
        exp_cu = _summarize_samples(raw_c)
    except ArithmeticError:
        return False, "UNMEASURED", "raw_samples_summary_arithmetic_overflow"
    for lbl, got_s, exp_s in (("baseline_us", bu, exp_bu), ("candidate_us", cu, exp_cu)):
        for k_raw in ("median_us_raw", "mean_us_raw"):
            v_raw = got_s.get(k_raw)
            if _finite_pos_num(v_raw) is None or not _close(v_raw, float(exp_s[k_raw]), 1e-9, 1e-7):
                return False, "UNMEASURED", f"{lbl}_{k_raw}_inconsistent_with_raw_samples"
        for k_disp in ("min_us", "median_us", "mean_us", "std_us", "p95_us", "worst_us"):
            dv_disp = _finite_nonneg_num(got_s.get(k_disp))
            if dv_disp is None or not _close(dv_disp, float(exp_s[k_disp]), 1.5e-3, 1e-6):
                return False, "UNMEASURED", f"{lbl}_{k_disp}_inconsistent_with_raw_samples"

    boot_res = pc.get("bootstrap_resamples")
    boot_seed = pc.get("bootstrap_seed")
    if isinstance(boot_res, bool) or not isinstance(boot_res, int):
        return False, "UNMEASURED", "invalid_bootstrap_resamples"
    if isinstance(boot_seed, bool) or not isinstance(boot_seed, int):
        return False, "UNMEASURED", "invalid_bootstrap_seed"
    if pc.get("bootstrap_method") != "paired_ab_ba_block_bootstrap_plus_exact_block_sign_test":
        return False, "UNMEASURED", f"invalid_bootstrap_method({pc.get('bootstrap_method')!r})"
    if pc.get("primary_estimand") != "median_speedup_ratio(median_base/median_cand)":
        return False, "UNMEASURED", f"invalid_primary_estimand({pc.get('primary_estimand')!r})"
    if pc.get("direction") != "lower_is_better":
        return False, "UNMEASURED", f"invalid_direction({pc.get('direction')!r})"
    # Lock statistical assumption & finite-sample Type-I guarantee fields against tampering
    if pc.get("sign_test_estimand") != "per_block_mean_dominance_P(B_block>C_block)":
        return False, "UNMEASURED", f"invalid_sign_test_estimand({pc.get('sign_test_estimand')!r})"
    if pc.get("statistical_null_assumption") != "independent_per_block_treatment_exchangeability":
        return (
            False,
            "UNMEASURED",
            f"invalid_statistical_null_assumption({pc.get('statistical_null_assumption')!r})",
        )
    if pc.get("median_null_finite_sample_type1_guaranteed") is not False:
        return (
            False,
            "UNMEASURED",
            f"invalid_median_null_finite_sample_type1_guaranteed({pc.get('median_null_finite_sample_type1_guaranteed')!r})",
        )

    # Lock bootstrap protocol to fixed official producer configuration
    suff_inf = bool(n_b >= MIN_INFERENCE_ITERS and is_bal and n_blk >= MIN_INFERENCE_BLOCKS)
    if boot_seed != expected_bootstrap_seed:
        return False, "UNMEASURED", f"unexpected_bootstrap_seed({boot_seed}_vs_{expected_bootstrap_seed})"
    exp_res_req = expected_bootstrap_resamples if suff_inf else 0
    if boot_res != exp_res_req:
        return False, "UNMEASURED", f"unexpected_bootstrap_resamples({boot_res}_vs_{exp_res_req})"

    try:
        exp_pc, exp_reg_frac, exp_reg_ci_frac = _paired_bootstrap_stats_with_exact(
            raw_b,
            raw_c,
            n_resamples=exp_res_req,
            rng_seed=expected_bootstrap_seed,
        )
    except ArithmeticError:
        return False, "UNMEASURED", "raw_samples_paired_bootstrap_arithmetic_error"
    if exp_pc.get("timing_valid") is not True:
        return False, "UNMEASURED", str(exp_pc.get("reason") or "recomputed_paired_stats_invalid")

    # Cross-check ALL point estimates & display fields against recomputed paired stats (require strictly positive raw speedup!)
    sp_raw_v = _finite_pos_num(pc.get("speedup_median_x_raw"))
    if sp_raw_v is None or not _close(sp_raw_v, float(exp_pc["speedup_median_x_raw"]), 1e-12, 1e-12):
        return False, "UNMEASURED", "speedup_median_x_raw_inconsistent_with_raw_samples"
    if not _close(pc.get("speedup_median_x"), float(exp_pc["speedup_median_x"]), 1.5e-4, 1e-6):
        return False, "UNMEASURED", "speedup_median_x_display_inconsistent_with_raw_samples"
    if not _close(pc.get("regression_pct_raw"), float(exp_pc["regression_pct_raw"]), 1e-9, 1e-10):
        return False, "UNMEASURED", "regression_pct_raw_inconsistent_with_raw_samples"
    if not _close(pc.get("regression_pct"), float(exp_pc["regression_pct"]), 1.5e-2, 1e-5):
        return False, "UNMEASURED", "regression_pct_display_inconsistent_with_raw_samples"
    if not _close(pc.get("delta_median_pct"), float(exp_pc["regression_pct"]), 1.5e-2, 1e-5):
        return False, "UNMEASURED", "delta_median_pct_inconsistent_with_regression_pct"
    if not _close(pc.get("delta_mean_us"), float(exp_pc["delta_mean_us"]), 1.5e-3, 1e-5):
        return False, "UNMEASURED", "delta_mean_us_inconsistent_with_raw_samples"
    if not _close(pc.get("delta_median_us"), float(exp_pc["delta_median_us"]), 1.5e-3, 1e-5):
        return False, "UNMEASURED", "delta_median_us_inconsistent_with_raw_samples"

    sp_ci_raw: list[float] | None = None
    reg_ci_raw: list[float] | None = None
    sign_p_val: float | None = None
    s_pos: object = pc.get("block_sign_pos")
    s_neg: object = pc.get("block_sign_neg")
    s_tie: object = pc.get("block_sign_ties")
    if not (_is_sign_count(s_pos) and _is_sign_count(s_neg) and _is_sign_count(s_tie)):
        return False, "UNMEASURED", "invalid_block_sign_counts"

    if suff_inf:
        # Verify exact block sign counts & exact p-value
        if (s_pos, s_neg, s_tie) != (exp_pc["block_sign_pos"], exp_pc["block_sign_neg"], exp_pc["block_sign_ties"]):
            return False, "UNMEASURED", "block_sign_counts_inconsistent_with_raw_samples"
        exp_sign_p = float(exp_pc["block_sign_test_p"])
        p_raw = _finite_num(pc.get("block_sign_test_p"))
        if p_raw is None or p_raw < 0.0 or p_raw > 1.0 or not _close(p_raw, exp_sign_p, 1e-12, 1e-9):
            return False, "UNMEASURED", "block_sign_test_p_inconsistent_with_raw_samples"
        if pc["block_sign_test_significant"] is not bool(exp_pc["block_sign_test_significant"]):
            return False, "UNMEASURED", "contradictory_block_sign_test_significant"
        sign_p_val = exp_sign_p

        # Verify speedup CI (tight raw tolerance AND feed ONLY recomputed `exp_pc` CI into `_evaluate_bench_decision`.)
        ci_raw = pc.get("speedup_ci95_x_raw")
        ci_disp = pc.get("speedup_ci95_x")
        exp_sp_ci_raw = exp_pc["speedup_ci95_x_raw"]
        exp_sp_ci_disp = exp_pc["speedup_ci95_x"]
        if not (isinstance(ci_raw, list) and len(ci_raw) == 2 and isinstance(ci_disp, list) and len(ci_disp) == 2):
            return False, "UNMEASURED", "missing_speedup_ci95"
        ci_lo = _finite_pos_num(ci_raw[0])
        ci_hi = _finite_pos_num(ci_raw[1])
        ci_d_lo = _finite_nonneg_num(ci_disp[0])
        ci_d_hi = _finite_nonneg_num(ci_disp[1])
        if (
            ci_lo is None
            or ci_hi is None
            or ci_lo > ci_hi
            or ci_d_lo is None
            or ci_d_hi is None
            or ci_d_lo > ci_d_hi
        ):
            return False, "UNMEASURED", "invalid_speedup_ci95_bounds"
        if not (_close(ci_lo, exp_sp_ci_raw[0], 1e-12, 1e-12) and _close(ci_hi, exp_sp_ci_raw[1], 1e-12, 1e-12)):
            return False, "UNMEASURED", "speedup_ci95_raw_inconsistent_with_raw_samples"
        if not (_close(ci_d_lo, exp_sp_ci_disp[0], 2e-4, 1e-6) and _close(ci_d_hi, exp_sp_ci_disp[1], 2e-4, 1e-6)):
            return False, "UNMEASURED", "speedup_ci95_display_inconsistent_with_raw"
        sp_ci_raw = [float(exp_sp_ci_raw[0]), float(exp_sp_ci_raw[1])]

        # Verify regression CI (raw & display) and feed ONLY recomputed `exp_pc` CI into `_evaluate_bench_decision`!
        rci_raw = pc.get("regression_ci95_pct_raw")
        rci_disp = pc.get("regression_ci95_pct")
        exp_r_raw = exp_pc["regression_ci95_pct_raw"]
        exp_r_disp = exp_pc["regression_ci95_pct"]
        if not (
            isinstance(rci_raw, list) and len(rci_raw) == 2 and isinstance(rci_disp, list) and len(rci_disp) == 2
        ):
            return False, "UNMEASURED", "missing_regression_ci95"
        rci_lo, rci_hi = _finite_num(rci_raw[0]), _finite_num(rci_raw[1])
        rci_d_lo, rci_d_hi = _finite_num(rci_disp[0]), _finite_num(rci_disp[1])
        if (
            rci_lo is None
            or rci_hi is None
            or rci_lo > rci_hi
            or rci_d_lo is None
            or rci_d_hi is None
            or rci_d_lo > rci_d_hi
        ):
            return False, "UNMEASURED", "invalid_regression_ci95_bounds"
        if not (_close(rci_lo, exp_r_raw[0], 1e-9, 1e-10) and _close(rci_hi, exp_r_raw[1], 1e-9, 1e-10)):
            return False, "UNMEASURED", "regression_ci95_raw_inconsistent_with_raw_samples"
        if not (_close(rci_d_lo, exp_r_disp[0], 0.02, 1e-5) and _close(rci_d_hi, exp_r_disp[1], 0.02, 1e-5)):
            return False, "UNMEASURED", "regression_ci95_display_inconsistent_with_raw"
        reg_ci_raw = [float(exp_r_raw[0]), float(exp_r_raw[1])]

        # Verify delta_mean_ci95_us & delta_median_ci95_us (BOTH raw AND display + ordering lo<=hi.)
        dm_ci_raw = pc.get("delta_mean_ci95_us_raw")
        dm_ci_disp = pc.get("delta_mean_ci95_us")
        exp_dm_raw = exp_pc["delta_mean_ci95_us_raw"]
        exp_dm_disp = exp_pc["delta_mean_ci95_us"]
        if not (
            isinstance(dm_ci_raw, list)
            and len(dm_ci_raw) == 2
            and isinstance(dm_ci_disp, list)
            and len(dm_ci_disp) == 2
        ):
            return False, "UNMEASURED", "missing_delta_mean_ci95"
        dm_lo, dm_hi = _finite_num(dm_ci_raw[0]), _finite_num(dm_ci_raw[1])
        dm_d_lo, dm_d_hi = _finite_num(dm_ci_disp[0]), _finite_num(dm_ci_disp[1])
        if (
            dm_lo is None
            or dm_hi is None
            or dm_lo > dm_hi
            or dm_d_lo is None
            or dm_d_hi is None
            or dm_d_lo > dm_d_hi
        ):
            return False, "UNMEASURED", "invalid_delta_mean_ci95_bounds"
        if not (_close(dm_lo, exp_dm_raw[0], 1e-9, 1e-9) and _close(dm_hi, exp_dm_raw[1], 1e-9, 1e-9)):
            return False, "UNMEASURED", "delta_mean_ci95_raw_inconsistent_with_raw_samples"
        if not (_close(dm_d_lo, exp_dm_disp[0], 2e-3, 1e-5) and _close(dm_d_hi, exp_dm_disp[1], 2e-3, 1e-5)):
            return False, "UNMEASURED", "delta_mean_ci95_display_inconsistent_with_raw"

        dmed_ci_raw = pc.get("delta_median_ci95_us_raw")
        dmed_ci_disp = pc.get("delta_median_ci95_us")
        exp_dmed_raw = exp_pc["delta_median_ci95_us_raw"]
        exp_dmed_disp = exp_pc["delta_median_ci95_us"]
        if not (
            isinstance(dmed_ci_raw, list)
            and len(dmed_ci_raw) == 2
            and isinstance(dmed_ci_disp, list)
            and len(dmed_ci_disp) == 2
        ):
            return False, "UNMEASURED", "missing_delta_median_ci95"
        dmed_lo, dmed_hi = _finite_num(dmed_ci_raw[0]), _finite_num(dmed_ci_raw[1])
        dmed_d_lo, dmed_d_hi = _finite_num(dmed_ci_disp[0]), _finite_num(dmed_ci_disp[1])
        if (
            dmed_lo is None
            or dmed_hi is None
            or dmed_lo > dmed_hi
            or dmed_d_lo is None
            or dmed_d_hi is None
            or dmed_d_lo > dmed_d_hi
        ):
            return False, "UNMEASURED", "invalid_delta_median_ci95_bounds"
        if not (_close(dmed_lo, exp_dmed_raw[0], 1e-9, 1e-9) and _close(dmed_hi, exp_dmed_raw[1], 1e-9, 1e-9)):
            return False, "UNMEASURED", "delta_median_ci95_raw_inconsistent_with_raw_samples"
        if not (
            _close(dmed_d_lo, exp_dmed_disp[0], 2e-3, 1e-5) and _close(dmed_d_hi, exp_dmed_disp[1], 2e-3, 1e-5)
        ):
            return False, "UNMEASURED", "delta_median_ci95_inconsistent_with_raw_samples"

        if pc["conflicting_metrics"] is not bool(exp_pc["conflicting_metrics"]):
            return (
                False,
                "UNMEASURED",
                f"contradictory_conflicting_metrics({pc['conflicting_metrics']!r} vs {exp_pc['conflicting_metrics']!r})",
            )
    else:
        if (
            pc.get("speedup_ci95_x") is not None
            or pc.get("speedup_ci95_x_raw") is not None
            or pc.get("regression_ci95_pct") is not None
            or pc.get("regression_ci95_pct_raw") is not None
            or pc.get("delta_mean_ci95_us") is not None
            or pc.get("delta_mean_ci95_us_raw") is not None
            or pc.get("delta_median_ci95_us") is not None
            or pc.get("delta_median_ci95_us_raw") is not None
            or pc.get("block_sign_test_p") is not None
            or pc["block_sign_test_significant"] is not False
            or pc["conflicting_metrics"] is not False
            or pc["statistically_distinguishable"] is not False
            or (s_pos, s_neg, s_tie) != (0, 0, 0)
        ):
            return False, "UNMEASURED", "ci_or_inference_must_be_withheld_for_insufficient_or_odd_samples"

    reg_raw = float(exp_pc["regression_pct_raw"])

    return Inference(reg_raw, sp_ci_raw, reg_ci_raw, sign_p_val, s_pos, s_neg, exp_reg_frac, exp_reg_ci_frac)
