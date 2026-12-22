"""Deterministic paired block inference and performance decision policy."""

from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from proofline.experiments.measurement.contracts import (
    _OFFICIAL_BOOTSTRAP_RESAMPLES,
    _OFFICIAL_BOOTSTRAP_SEED,
    MIN_INFERENCE_BLOCKS,
    MIN_INFERENCE_ITERS,
)


def _quantile(sorted_vals: list[float], q: float) -> float:
    """Exact single-rounding IEEE-754 linear quantile interpolation (fast-path normal midpoint; exact `Fraction` on subnormals/extremes/non-midpoint)."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    if q == 0.5:
        lo = (n - 1) >> 1
        hi = n >> 1
        lo_v = sorted_vals[lo]
        hi_v = sorted_vals[hi]
        if lo == hi or lo_v == hi_v:
            return lo_v
        alo = abs(lo_v)
        ahi = abs(hi_v)
        if (alo == 0.0 or 1e-300 < alo < 1e300) and (ahi == 0.0 or 1e-300 < ahi < 1e300):
            # When sum is normal (|lo_v + hi_v| >= 1e-300), single IEEE addition + exact exponent decrement by 1 is exact single-rounding.
            s_v = lo_v + hi_v
            if s_v == 0.0 or abs(s_v) >= 1e-300:
                return s_v * 0.5
        return float((Fraction.from_float(lo_v) + Fraction.from_float(hi_v)) * Fraction(1, 2))
    pos_f = Fraction.from_float(float(q)) * (n - 1)
    lo = int(pos_f // 1)
    hi = min(n - 1, lo + 1)
    lo_v = sorted_vals[lo]
    hi_v = sorted_vals[hi]
    if lo == hi or lo_v == hi_v:
        return lo_v
    frac_f = pos_f - lo
    exact_v = Fraction.from_float(lo_v) + (Fraction.from_float(hi_v) - Fraction.from_float(lo_v)) * frac_f
    return float(exact_v)


def _safe_mean(vals: list[float]) -> float:
    """Exact/overflow-safe sample mean preserving subnormal/cancellation residuals without premature scaling."""
    n = len(vals)
    if n == 0:
        return 0.0
    if any(not math.isfinite(x) for x in vals):
        raise OverflowError("non-finite value in mean")
    try:
        s_direct = math.fsum(vals)
        if math.isfinite(s_direct):
            out = s_direct / float(n)
            if math.isfinite(out):
                return out
    except OverflowError:
        pass
    mean_fr = sum((Fraction.from_float(float(x)) for x in vals), Fraction(0)) / n
    out = float(mean_fr)
    if not math.isfinite(out):
        raise OverflowError("sample mean overflowed float64")
    return out


def _summarize_samples(samples: list[float]) -> dict[str, Any]:
    s = sorted(samples)
    n = len(s)
    mean_v = _safe_mean(s)
    # Scale before squaring: deviations such as 1e200 overflow when squared.
    diffs = [abs(x - mean_v) for x in s]
    max_d = max(diffs) if diffs else 0.0
    if not math.isfinite(max_d):
        raise OverflowError("sample deviation overflowed float64")
    if max_d == 0.0 or n <= 1:
        std_v = 0.0
    else:
        scaled_sq = math.fsum((d / max_d) ** 2 for d in diffs)
        std_v = max_d * math.sqrt(scaled_sq / float(n - 1))
        if not math.isfinite(std_v):
            raise OverflowError("sample std overflowed float64")
    med_raw = _quantile(s, 0.5)
    p95_v = _quantile(s, 0.95)
    if not (math.isfinite(med_raw) and math.isfinite(p95_v)):
        raise OverflowError("sample quantile overflowed float64")
    return {
        "n": n,
        "min_us": round(s[0], 3),
        "median_us": round(med_raw, 3),
        "median_us_raw": med_raw,
        "mean_us": round(mean_v, 3),
        "mean_us_raw": mean_v,
        "std_us": round(std_v, 3),
        "p95_us": round(p95_v, 3),
        "worst_us": round(s[-1], 3),
    }


def _exact_two_sided_sign_test_p(n_pos: int, n_neg: int) -> float:
    """Exact two-sided binomial sign-test p-value for paired balanced blocks (overflow-safe via exact `Fraction` for arbitrary n)."""
    n_nz = n_pos + n_neg
    if n_nz <= 0:
        return 1.0
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n_nz, r) for r in range(k + 1))
    p_frac = Fraction(2 * tail, 1 << n_nz)
    return 1.0 if p_frac >= 1 else float(p_frac)


def _median_exact_frac(sorted_vals: list[float]) -> Fraction:
    """Compute exact rational median preserving exact `(a + b) / 2` midpoints without float ties-to-even loss."""
    n_v = len(sorted_vals)
    if n_v == 0:
        return Fraction(0)
    mid = n_v // 2
    if n_v % 2 == 1:
        return Fraction.from_float(sorted_vals[mid])
    return (Fraction.from_float(sorted_vals[mid - 1]) + Fraction.from_float(sorted_vals[mid])) / 2


def _regression_interval(
    counts: list[tuple[float, float, float, float, int]], size: int
) -> tuple[Fraction, Fraction]:
    """Exact percentile bounds without converting every replicate to Fraction."""
    from bisect import bisect_left, bisect_right

    # Cancel the common factor 1/2 in the two medians. Keep exact integer
    # ratios unreduced: only the few selected endpoints need an expensive GCD.
    def unreduced_sum(left: float, right: float) -> tuple[int, int]:
        left_num, left_den = left.as_integer_ratio()
        right_num, right_den = right.as_integer_ratio()
        return left_num * right_den + right_num * left_den, left_den * right_den

    frequencies: list[tuple[float, int, int, int]] = []
    for b0, b1, c0, c1, frequency in counts:
        base_num, base_den = unreduced_sum(b0, b1)
        candidate_num, candidate_den = unreduced_sum(c0, c1)
        numerator: int = candidate_num * base_den
        denominator: int = base_num * candidate_den
        # A single int/int division rounds monotonically. Floating-point
        # addition before the division would destroy this ordering guarantee.
        frequencies.append((numerator / denominator, numerator, denominator, frequency))

    frequencies.sort()
    keys: list[float] = []
    ends: list[int] = []
    total: int = 0
    for key, _, _, count in frequencies:
        total += count
        keys.append(key)
        ends.append(total)

    def at(rank: int) -> Fraction:
        index: int = bisect_right(ends, rank)
        key: float = keys[index]
        left: int = bisect_left(keys, key)
        right: int = bisect_right(keys, key)
        if right == left + 1:
            _, num, den, _ = frequencies[index]
            return Fraction(num, den)
        # Re-sort the tied window exactly, retaining duplicate multipliers.
        offset: int = rank - (ends[left - 1] if left else 0)
        tied: list[tuple[Fraction, int]] = sorted(
            (Fraction(num, den), count) for _, num, den, count in frequencies[left:right]
        )
        for ratio, count in tied:
            if offset < count:
                return ratio
            offset -= count
        raise RuntimeError("inconsistent bootstrap frequencies")

    def estimate(quantile: Fraction) -> Fraction:
        pos: Fraction = quantile * (size - 1)
        lo: int = int(pos)
        low: Fraction = at(lo)
        high: Fraction = at(min(lo + 1, size - 1))
        return 100 * (low + (high - low) * (pos - lo) - 1)

    return estimate(Fraction(1, 40)), estimate(Fraction(39, 40))


def _restore_overflow_means(
    means: list[float],
    overflows: list[tuple[list[int], int]],
    deltas: list[float],
) -> None:
    """An overflowing partial sum can still have a finite mean."""
    blocks: list[Fraction] = [
        Fraction.from_float(deltas[i]) + Fraction.from_float(deltas[i + 1]) for i in range(0, len(deltas), 2)
    ]
    for weights, frequency in overflows:
        total: Fraction = sum((w * d for w, d in zip(weights, blocks) if w), start=Fraction(0))
        means.extend([float(total / len(deltas))] * frequency)
    means.sort()


def _paired_bootstrap_stats_with_exact(
    base_us: list[float],
    cand_us: list[float],
    *,
    n_resamples: int = _OFFICIAL_BOOTSTRAP_RESAMPLES,
    rng_seed: int = _OFFICIAL_BOOTSTRAP_SEED,
) -> tuple[dict[str, Any], Fraction | None, tuple[Fraction, Fraction] | None]:
    """Single consistent estimand (`S = median(B)/median(C)`) with AB/BA block bootstrap, exact sign test, and exact rational regression bounds."""
    n = len(base_us)
    if n == 0 or len(cand_us) != n:
        raise ValueError("Paired sample lists must be non-empty and equal length")

    def _invalid_paired(reason_s: str) -> tuple[dict[str, Any], Fraction | None, tuple[Fraction, Fraction] | None]:
        return (
            {
                "timing_valid": False,
                "reason": reason_s,
                "n_pairs": n,
                "n_balanced_blocks": n // 2,
                "ab_ba_balanced": bool(n >= 2 and (n % 2 == 0)),
                "speedup_median_x": None,
                "speedup_median_x_raw": None,
                "speedup_ci95_x": None,
                "speedup_ci95_x_raw": None,
                "regression_pct": None,
                "regression_pct_raw": None,
                "regression_ci95_pct": None,
                "regression_ci95_pct_raw": None,
                "delta_mean_us": None,
                "delta_mean_ci95_us": None,
                "delta_mean_ci95_us_raw": None,
                "delta_median_us": None,
                "delta_median_ci95_us": None,
                "delta_median_ci95_us_raw": None,
                "block_sign_pos": 0,
                "block_sign_neg": 0,
                "block_sign_ties": 0,
                "block_sign_test_p": None,
                "block_sign_test_significant": False,
                "statistically_distinguishable": False,
                "conflicting_metrics": False,
                "sign_test_estimand": "per_block_mean_dominance_P(B_block>C_block)",
                "statistical_null_assumption": "independent_per_block_treatment_exchangeability",
                "median_null_finite_sample_type1_guaranteed": False,
                "bootstrap_method": "paired_ab_ba_block_bootstrap_plus_exact_block_sign_test",
                "bootstrap_seed": rng_seed,
                "bootstrap_resamples": 0,
            },
            None,
            None,
        )

    if any((not math.isfinite(x) or x <= 0.0) for x in base_us) or any(
        (not math.isfinite(x) or x <= 0.0) for x in cand_us
    ):
        return _invalid_paired("non_positive_or_non_finite_latency_sample")

    try:
        deltas = [c - b for b, c in zip(base_us, cand_us)]
        if any(not math.isfinite(d) for d in deltas):
            return _invalid_paired("non_finite_paired_delta")
        s_base = sorted(base_us)
        s_cand = sorted(cand_us)
        base_med = _quantile(s_base, 0.5)
        cand_med = _quantile(s_cand, 0.5)
        if not (math.isfinite(base_med) and math.isfinite(cand_med) and base_med > 0.0 and cand_med > 0.0):
            return _invalid_paired("non_positive_or_non_finite_median")
        obs_speedup = base_med / cand_med
        if not (math.isfinite(obs_speedup) and obs_speedup > 0.0):
            return _invalid_paired("speedup_overflow_or_underflow")
        f_bm = _median_exact_frac(s_base)
        f_cm = _median_exact_frac(s_cand)
        obs_reg_frac = Fraction(100) * (f_cm - f_bm) / f_bm
        obs_reg_pct = float(obs_reg_frac)
        obs_d_mean = _safe_mean(deltas)
        obs_d_med = _quantile(sorted(deltas), 0.5)
        if not (math.isfinite(obs_reg_pct) and math.isfinite(obs_d_mean) and math.isfinite(obs_d_med)):
            return _invalid_paired("derived_paired_stat_overflow")
    except ArithmeticError:
        return _invalid_paired("arithmetic_error_in_paired_stats")
    n_blocks = n // 2

    ab_ba_balanced = bool(n >= 2 and (n % 2 == 0))
    if not ab_ba_balanced or n < MIN_INFERENCE_ITERS or n_blocks < MIN_INFERENCE_BLOCKS:
        return (
            {
                "timing_valid": True,
                "n_pairs": n,
                "n_balanced_blocks": n_blocks,
                "ab_ba_balanced": ab_ba_balanced,
                "speedup_median_x": round(obs_speedup, 4),
                "speedup_median_x_raw": obs_speedup,
                "speedup_ci95_x": None,
                "speedup_ci95_x_raw": None,
                "regression_pct": round(obs_reg_pct, 2),
                "regression_pct_raw": obs_reg_pct,
                "regression_ci95_pct": None,
                "regression_ci95_pct_raw": None,
                "delta_mean_us": round(obs_d_mean, 3),
                "delta_mean_ci95_us": None,
                "delta_mean_ci95_us_raw": None,
                "delta_median_us": round(obs_d_med, 3),
                "delta_median_ci95_us": None,
                "delta_median_ci95_us_raw": None,
                "block_sign_pos": 0,
                "block_sign_neg": 0,
                "block_sign_ties": 0,
                "block_sign_test_p": None,
                "block_sign_test_significant": False,
                "statistically_distinguishable": False,
                "conflicting_metrics": False,
                "sign_test_estimand": "per_block_mean_dominance_P(B_block>C_block)",
                "statistical_null_assumption": "independent_per_block_treatment_exchangeability",
                "median_null_finite_sample_type1_guaranteed": False,
                "bootstrap_method": "paired_ab_ba_block_bootstrap_plus_exact_block_sign_test",
                "bootstrap_caveat": (
                    f"Formal order-balanced AB/BA inference requires an even number of paired iterations >= {MIN_INFERENCE_ITERS} "
                    f"(>= {MIN_INFERENCE_BLOCKS} balanced blocks); CI and sign test withheld."
                ),
                "bootstrap_seed": rng_seed,
                "bootstrap_resamples": 0,
            },
            obs_reg_frac,
            None,
        )

    blocks: list[tuple[int, int]] = [(bi, bi + 1) for bi in range(0, n, 2)]
    nb = len(blocks)

    # Exact two-sided paired sign test across order-balanced AB/BA blocks (exact Fraction sums avoid 1e308+1e308 overflow ties)
    sign_pos = 0
    sign_neg = 0
    sign_ties = 0
    for i0, i1 in blocks:
        b_blk_f = Fraction.from_float(base_us[i0]) + Fraction.from_float(base_us[i1])
        c_blk_f = Fraction.from_float(cand_us[i0]) + Fraction.from_float(cand_us[i1])
        if b_blk_f > c_blk_f:
            sign_pos += 1
        elif b_blk_f < c_blk_f:
            sign_neg += 1
        else:
            sign_ties += 1
    sign_p = _exact_two_sided_sign_test_p(sign_pos, sign_neg)
    sign_sig = bool(sign_p <= 0.05)

    from proofline._native.statistics import paired_bootstrap

    # Keep Python's seeded random stream for replay of v2 reports. The native
    # engine consumes batches of words, never a Python call per sampled block.
    rng: random.Random = random.Random(rng_seed)
    try:
        boot_sp, boot_dm, boot_dmed, counts, overflows = paired_bootstrap(
            base_us, cand_us, n_resamples, rng.randbytes
        )
    except OverflowError:
        return _invalid_paired("bootstrap_resample_overflow_or_underflow")

    try:
        if overflows:
            _restore_overflow_means(boot_dm, overflows, deltas)
        sp_lo, sp_hi = _quantile(boot_sp, 0.025), _quantile(boot_sp, 0.975)
        dm_lo, dm_hi = _quantile(boot_dm, 0.025), _quantile(boot_dm, 0.975)
        dmed_lo, dmed_hi = _quantile(boot_dmed, 0.025), _quantile(boot_dmed, 0.975)
        if not (math.isfinite(sp_lo) and math.isfinite(sp_hi) and sp_lo > 0.0 and sp_hi > 0.0):
            return _invalid_paired("bootstrap_speedup_ci_overflow_or_underflow")
        reg_lo_frac, reg_hi_frac = _regression_interval(counts, n_resamples)
        reg_lo = float(reg_lo_frac)
        reg_hi = float(reg_hi_frac)
        if not all(math.isfinite(x) for x in (dm_lo, dm_hi, dmed_lo, dmed_hi, reg_lo, reg_hi)):
            return _invalid_paired("bootstrap_ci_overflow")
    except ArithmeticError:
        return _invalid_paired("arithmetic_error_in_bootstrap")

    med_faster = sp_lo > 1.0
    med_slower = sp_hi < 1.0
    mean_faster = dm_hi < 0.0
    mean_slower = dm_lo > 0.0
    sign_faster = bool(sign_sig and sign_pos > sign_neg)
    sign_slower = bool(sign_sig and sign_neg > sign_pos)
    conflicting = bool(
        (med_faster and (mean_slower or sign_slower)) or (med_slower and (mean_faster or sign_faster))
    )
    sufficient_n = bool(n >= MIN_INFERENCE_ITERS and nb >= MIN_INFERENCE_BLOCKS and ab_ba_balanced)
    distinguishable = bool(
        sufficient_n and not conflicting and ((med_faster and sign_faster) or (med_slower and sign_slower))
    )

    return (
        {
            "timing_valid": True,
            "n_pairs": n,
            "n_balanced_blocks": n_blocks,
            "ab_ba_balanced": True,
            "speedup_median_x": round(obs_speedup, 4),
            "speedup_median_x_raw": obs_speedup,
            "speedup_ci95_x": [round(sp_lo, 4), round(sp_hi, 4)],
            "speedup_ci95_x_raw": [sp_lo, sp_hi],
            "regression_pct": round(obs_reg_pct, 2),
            "regression_pct_raw": obs_reg_pct,
            "regression_ci95_pct": [round(reg_lo, 2), round(reg_hi, 2)],
            "regression_ci95_pct_raw": [reg_lo, reg_hi],
            "delta_mean_us": round(obs_d_mean, 3),
            "delta_mean_ci95_us": [round(dm_lo, 3), round(dm_hi, 3)],
            "delta_mean_ci95_us_raw": [dm_lo, dm_hi],
            "delta_median_us": round(obs_d_med, 3),
            "delta_median_ci95_us": [round(dmed_lo, 3), round(dmed_hi, 3)],
            "delta_median_ci95_us_raw": [dmed_lo, dmed_hi],
            "block_sign_pos": sign_pos,
            "block_sign_neg": sign_neg,
            "block_sign_ties": sign_ties,
            "block_sign_test_p": sign_p,
            "block_sign_test_significant": sign_sig,
            "statistically_distinguishable": distinguishable,
            "conflicting_metrics": conflicting,
            "sign_test_estimand": "per_block_mean_dominance_P(B_block>C_block)",
            "statistical_null_assumption": "independent_per_block_treatment_exchangeability",
            "median_null_finite_sample_type1_guaranteed": False,
            "bootstrap_method": "paired_ab_ba_block_bootstrap_plus_exact_block_sign_test",
            "bootstrap_caveat": (
                f"Percentile AB/BA 2-pair block bootstrap 95% CI targets the median speedup ratio S = median(B)/median(C) "
                f"asymptotically (no universal finite-sample Type-I error bound for arbitrary asymmetric equal-median "
                f"distributions). The companion exact two-sided balanced-block sign test (p <= 0.05, >= {MIN_INFERENCE_BLOCKS} "
                f"blocks) tests per-block treatment dominance P(B_block > C_block) = P(C_block > B_block) and achieves exact "
                f"Type-I error <= 5% ONLY under independent per-block treatment-exchangeability (not general equal-median "
                f"nulls, shared global sign dependence, or thermal/clock drift)."
            ),
            "bootstrap_seed": rng_seed,
            "bootstrap_resamples": n_resamples,
        },
        obs_reg_frac,
        (reg_lo_frac, reg_hi_frac),
    )


def _paired_bootstrap_stats(
    base_us: list[float],
    cand_us: list[float],
    *,
    n_resamples: int = _OFFICIAL_BOOTSTRAP_RESAMPLES,
    rng_seed: int = _OFFICIAL_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Single consistent estimand (`S = median(B)/median(C)`) with AB/BA block bootstrap + exact paired block sign test."""
    return _paired_bootstrap_stats_with_exact(base_us, cand_us, n_resamples=n_resamples, rng_seed=rng_seed)[0]


def _evaluate_bench_decision(
    *,
    check_parity: bool,
    parity_ok: bool,
    parity_status: str,
    timing_valid: bool,
    iters: int,
    ab_ba_balanced: bool,
    n_balanced_blocks: int,
    target_isolation: str,
    max_regression_pct: float | None,
    regression_pct_raw: float | None,
    speedup_ci95_x_raw: list[float] | None,
    regression_ci95_pct_raw: list[float] | None,
    conflicting_metrics: bool,
    sign_test_p: float | None,
    sign_pos: int,
    sign_neg: int,
    regression_pct_frac: Fraction | None = None,
    regression_ci95_frac: tuple[Fraction, Fraction] | None = None,
    workload_bound: bool = True,
) -> dict[str, Any]:
    """Single pure decision function shared by `benchmark_pair` and `validate_bench_report` (exact rational regression boundary)."""
    sufficient_inference = bool(
        iters >= MIN_INFERENCE_ITERS and ab_ba_balanced and n_balanced_blocks >= MIN_INFERENCE_BLOCKS
    )

    reg_gate_3state = "NOT_SET"
    point_reg_ok = True
    confidence_reg_ok = True
    if max_regression_pct is not None:
        if not timing_valid or regression_pct_raw is None:
            reg_gate_3state = "INVALID_TIMING"
            point_reg_ok = False
            confidence_reg_ok = False
        else:
            f_max_reg = Fraction.from_float(float(max_regression_pct))
            f_pt_reg = (
                regression_pct_frac
                if regression_pct_frac is not None
                else Fraction.from_float(float(regression_pct_raw))
            )
            point_reg_ok = f_pt_reg <= f_max_reg
            if regression_ci95_pct_raw is not None and sufficient_inference:
                if regression_ci95_frac is not None:
                    f_r_lo, f_r_hi = regression_ci95_frac
                else:
                    f_r_lo = Fraction.from_float(float(regression_ci95_pct_raw[0]))
                    f_r_hi = Fraction.from_float(float(regression_ci95_pct_raw[1]))
                if f_r_hi <= f_max_reg:
                    reg_gate_3state = "PASS"
                    confidence_reg_ok = True
                elif f_r_lo > f_max_reg:
                    reg_gate_3state = "FAIL"
                    confidence_reg_ok = False
                else:
                    reg_gate_3state = "INCONCLUSIVE"
                    confidence_reg_ok = False
            else:
                reg_gate_3state = "PASS_POINT_ONLY" if point_reg_ok else "FAIL_POINT_ONLY"
                confidence_reg_ok = False

    sign_sig = bool(sign_test_p is not None and sign_test_p <= 0.05)
    sign_faster = bool(sign_sig and sign_pos > sign_neg)
    sign_slower = bool(sign_sig and sign_neg > sign_pos)
    distinguishable = False

    if not timing_valid:
        perf_verdict = "INVALID_TIMING"
    elif iters < MIN_INFERENCE_ITERS:
        perf_verdict = "INSUFFICIENT_SAMPLES"
    elif not ab_ba_balanced:
        perf_verdict = "UNBALANCED_ODD_ITERS"
    elif conflicting_metrics:
        perf_verdict = "CONFLICTING_METRICS"
    else:
        assert speedup_ci95_x_raw is not None
        sp_lo_raw, sp_hi_raw = float(speedup_ci95_x_raw[0]), float(speedup_ci95_x_raw[1])
        if sp_lo_raw > 1.0 and sign_faster:
            perf_verdict = "FASTER"
            distinguishable = True
        elif sp_hi_raw < 1.0 and sign_slower:
            perf_verdict = "SLOWER"
            distinguishable = True
        else:
            perf_verdict = "INCONCLUSIVE_NOISE"

    if check_parity and not parity_ok:
        top_verdict = "PARITY_FAILED"
        evidence_tier = "MEASURED_PARITY_FAILED"
    elif not timing_valid:
        top_verdict = "INVALID_TIMING"
        evidence_tier = "MEASURED_INVALID_TIMING"
    elif not check_parity:
        top_verdict = "REGRESSION_EXCEEDED" if not point_reg_ok else perf_verdict
        evidence_tier = "MEASURED_UNVERIFIED_PARITY"
    elif target_isolation != "ISOLATED_CLONE":
        top_verdict = "REGRESSION_EXCEEDED" if not point_reg_ok else perf_verdict
        evidence_tier = "MEASURED_UNISOLATED_CALLABLE"
    elif not workload_bound:
        top_verdict = "REGRESSION_EXCEEDED" if not point_reg_ok else perf_verdict
        evidence_tier = "MEASURED_UNBOUND_WORKLOAD"
    else:
        top_verdict = "REGRESSION_EXCEEDED" if not point_reg_ok else perf_verdict
        if parity_status == "PASSED_SAME_DTYPE_ONLY":
            evidence_tier = "MEASURED_SAME_DTYPE_ONLY"
        elif parity_status == "PASSED_BASELINE_FP32_DRIFT":
            evidence_tier = "MEASURED_BASELINE_FP32_DRIFT"
        else:
            evidence_tier = "MEASURED"

    speedup_valid = bool(
        check_parity
        and parity_ok
        and timing_valid
        and sufficient_inference
        and target_isolation == "ISOLATED_CLONE"
        and not conflicting_metrics
    )
    point_gate_passed = bool(check_parity and parity_ok and timing_valid and point_reg_ok)
    confidence_gate_passed = bool(speedup_valid and (max_regression_pct is None or reg_gate_3state == "PASS"))
    gate_passed = bool(speedup_valid and point_reg_ok and (max_regression_pct is None or confidence_reg_ok))

    return {
        "regression_gate_status": reg_gate_3state,
        "point_estimate_regression_ok": point_reg_ok,
        "confidence_regression_ok": confidence_reg_ok,
        "performance_verdict": perf_verdict,
        "verdict": top_verdict,
        "evidence_tier": evidence_tier,
        "speedup_valid": speedup_valid,
        "point_gate_passed": point_gate_passed,
        "confidence_gate_passed": confidence_gate_passed,
        "gate_passed": gate_passed,
        "statistically_distinguishable": distinguishable,
    }
