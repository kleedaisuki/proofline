"""Prepare exact bench.v2 statistics and project native pair decisions."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from proofline._native import paired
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
    return paired.probability(n_pos, n_neg)


def _median_exact_frac(sorted_vals: list[float]) -> Fraction:
    """Compute exact rational median preserving exact `(a + b) / 2` midpoints without float ties-to-even loss."""
    n_v = len(sorted_vals)
    if n_v == 0:
        return Fraction(0)
    mid = n_v // 2
    if n_v % 2 == 1:
        return Fraction.from_float(sorted_vals[mid])
    return (Fraction.from_float(sorted_vals[mid - 1]) + Fraction.from_float(sorted_vals[mid])) / 2


def _regression_interval(counts: list[tuple[float, float, float, float, int]], size: int) -> tuple[Fraction, Fraction]:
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


@dataclass(frozen=True, slots=True)
class Point:
    speedup: float
    regression: Fraction
    mean_delta: float
    median_delta: float


@dataclass(frozen=True, slots=True)
class Intervals:
    speedup: tuple[float, float]
    regression: tuple[Fraction, Fraction]
    mean_delta: tuple[float, float]
    median_delta: tuple[float, float]
    positive: int
    negative: int
    tied: int
    probability: float

    def confidence(self) -> paired.Confidence:
        return paired.Confidence(self.speedup, self.mean_delta, self.probability, self.positive, self.negative)


def _display(bounds: tuple[float, float] | None, digits: int) -> list[float] | None:
    return [round(x, digits) for x in bounds] if bounds is not None else None


@dataclass(frozen=True, slots=True)
class PairedStatistics:
    """An observation first; the v2 record is a presentation of this result."""

    count: int
    seed: int
    point: Point | None = None
    intervals: Intervals | None = None
    resamples: int = 0
    reason: str | None = None

    @property
    def confidence(self) -> paired.Confidence | None:
        return self.intervals.confidence() if self.intervals is not None else None

    @property
    def regression(self) -> paired.Regression | None:
        if self.point is None:
            return None
        return regression_observation(self.point.regression, self.intervals.regression if self.intervals else None)

    def report(self) -> dict[str, Any]:
        point: Point | None = self.point
        ci: Intervals | None = self.intervals
        test: paired.Confidence | None = self.confidence
        regression: float | None = float(point.regression) if point else None
        bounds: tuple[float, float] | None = (float(ci.regression[0]), float(ci.regression[1])) if ci else None
        result: dict[str, Any] = {
            "timing_valid": point is not None,
            "n_pairs": self.count,
            "n_balanced_blocks": self.count // 2,
            "ab_ba_balanced": self.count >= 2 and self.count % 2 == 0,
            "speedup_median_x": round(point.speedup, 4) if point else None,
            "speedup_median_x_raw": point.speedup if point else None,
            "speedup_ci95_x": _display(ci.speedup, 4) if ci else None,
            "speedup_ci95_x_raw": list(ci.speedup) if ci else None,
            "regression_pct": round(regression, 2) if regression is not None else None,
            "regression_pct_raw": regression,
            "regression_ci95_pct": _display(bounds, 2),
            "regression_ci95_pct_raw": list(bounds) if bounds else None,
            "delta_mean_us": round(point.mean_delta, 3) if point else None,
            "delta_mean_ci95_us": _display(ci.mean_delta, 3) if ci else None,
            "delta_mean_ci95_us_raw": list(ci.mean_delta) if ci else None,
            "delta_median_us": round(point.median_delta, 3) if point else None,
            "delta_median_ci95_us": _display(ci.median_delta, 3) if ci else None,
            "delta_median_ci95_us_raw": list(ci.median_delta) if ci else None,
            "block_sign_pos": ci.positive if ci else 0,
            "block_sign_neg": ci.negative if ci else 0,
            "block_sign_ties": ci.tied if ci else 0,
            "block_sign_test_p": ci.probability if ci else None,
            "block_sign_test_significant": test.significant if test else False,
            "statistically_distinguishable": test.distinguishable if test else False,
            "conflicting_metrics": test.conflict if test else False,
            "sign_test_estimand": "per_block_mean_dominance_P(B_block>C_block)",
            "statistical_null_assumption": "independent_per_block_treatment_exchangeability",
            "median_null_finite_sample_type1_guaranteed": False,
            "bootstrap_method": "paired_ab_ba_block_bootstrap_plus_exact_block_sign_test",
            "bootstrap_seed": self.seed,
            "bootstrap_resamples": self.resamples,
        }
        if self.reason is not None:
            result["reason"] = self.reason
        elif ci is None:
            result["bootstrap_caveat"] = (
                f"Formal order-balanced AB/BA inference requires an even number of paired iterations >= {MIN_INFERENCE_ITERS} "
                f"(>= {MIN_INFERENCE_BLOCKS} balanced blocks); CI and sign test withheld."
            )
        else:
            result["bootstrap_caveat"] = (
                f"Percentile AB/BA 2-pair block bootstrap 95% CI targets the median speedup ratio S = median(B)/median(C) "
                f"asymptotically (no universal finite-sample Type-I error bound for arbitrary asymmetric equal-median "
                f"distributions). The companion exact two-sided balanced-block sign test (p <= 0.05, >= {MIN_INFERENCE_BLOCKS} "
                f"blocks) tests per-block treatment dominance P(B_block > C_block) = P(C_block > B_block) and achieves exact "
                f"Type-I error <= 5% ONLY under independent per-block treatment-exchangeability (not general equal-median "
                f"nulls, shared global sign dependence, or thermal/clock drift)."
            )
        return result


def infer_pairs(
    base_us: list[float],
    cand_us: list[float],
    *,
    n_resamples: int = _OFFICIAL_BOOTSTRAP_RESAMPLES,
    rng_seed: int = _OFFICIAL_BOOTSTRAP_SEED,
) -> PairedStatistics:
    """Prepare exact v2 observations for the native decision service."""
    n: int = len(base_us)
    if n == 0 or len(cand_us) != n:
        raise ValueError("Paired sample lists must be non-empty and equal length")

    def _invalid_paired(reason_s: str) -> PairedStatistics:
        return PairedStatistics(n, rng_seed, reason=reason_s)

    if any((not math.isfinite(x) or x <= 0.0) for x in base_us) or any(
        (not math.isfinite(x) or x <= 0.0) for x in cand_us
    ):
        return _invalid_paired("non_positive_or_non_finite_latency_sample")

    try:
        deltas: list[float] = [c - b for b, c in zip(base_us, cand_us)]
        if any(not math.isfinite(d) for d in deltas):
            return _invalid_paired("non_finite_paired_delta")
        s_base: list[float] = sorted(base_us)
        s_cand: list[float] = sorted(cand_us)
        base_med: float = _quantile(s_base, 0.5)
        cand_med: float = _quantile(s_cand, 0.5)
        if not (math.isfinite(base_med) and math.isfinite(cand_med) and base_med > 0.0 and cand_med > 0.0):
            return _invalid_paired("non_positive_or_non_finite_median")
        obs_speedup: float = base_med / cand_med
        if not (math.isfinite(obs_speedup) and obs_speedup > 0.0):
            return _invalid_paired("speedup_overflow_or_underflow")
        f_bm: Fraction = _median_exact_frac(s_base)
        f_cm: Fraction = _median_exact_frac(s_cand)
        obs_reg_frac: Fraction = Fraction(100) * (f_cm - f_bm) / f_bm
        obs_reg_pct: float = float(obs_reg_frac)
        obs_d_mean: float = _safe_mean(deltas)
        obs_d_med: float = _quantile(sorted(deltas), 0.5)
        if not (math.isfinite(obs_reg_pct) and math.isfinite(obs_d_mean) and math.isfinite(obs_d_med)):
            return _invalid_paired("derived_paired_stat_overflow")
    except ArithmeticError:
        return _invalid_paired("arithmetic_error_in_paired_stats")
    point: Point = Point(obs_speedup, obs_reg_frac, obs_d_mean, obs_d_med)
    if n % 2 or n < MIN_INFERENCE_ITERS:
        return PairedStatistics(n, rng_seed, point)

    sign_pos, sign_neg, sign_ties, sign_p = paired.sign_test(base_us, cand_us)

    from proofline._native.statistics import paired_bootstrap

    # Keep Python's seeded random stream for replay of v2 reports. The native
    # engine consumes batches of words, never a Python call per sampled block.
    rng: random.Random = random.Random(rng_seed)
    try:
        boot_sp, boot_dm, boot_dmed, counts, overflows = paired_bootstrap(base_us, cand_us, n_resamples, rng.randbytes)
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
        reg_lo: float = float(reg_lo_frac)
        reg_hi: float = float(reg_hi_frac)
        if not all(math.isfinite(x) for x in (dm_lo, dm_hi, dmed_lo, dmed_hi, reg_lo, reg_hi)):
            return _invalid_paired("bootstrap_ci_overflow")
    except ArithmeticError:
        return _invalid_paired("arithmetic_error_in_bootstrap")

    ci: Intervals = Intervals(
        (sp_lo, sp_hi),
        (reg_lo_frac, reg_hi_frac),
        (dm_lo, dm_hi),
        (dmed_lo, dmed_hi),
        sign_pos,
        sign_neg,
        sign_ties,
        sign_p,
    )
    return PairedStatistics(n, rng_seed, point, ci, n_resamples)


def _paired_bootstrap_stats_with_exact(
    base_us: list[float],
    cand_us: list[float],
    *,
    n_resamples: int = _OFFICIAL_BOOTSTRAP_RESAMPLES,
    rng_seed: int = _OFFICIAL_BOOTSTRAP_SEED,
) -> tuple[dict[str, Any], Fraction | None, tuple[Fraction, Fraction] | None]:
    """Legacy report and exact arithmetic fields for bench.v2 consumers."""
    result: PairedStatistics = infer_pairs(base_us, cand_us, n_resamples=n_resamples, rng_seed=rng_seed)
    return (
        result.report(),
        result.point.regression if result.point else None,
        result.intervals.regression if result.intervals else None,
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
    """Legacy keyword adapter to the typed bench.v2 comparison service."""
    regression: paired.Regression | None = None
    if timing_valid and regression_pct_raw is not None:
        point: Fraction = regression_pct_frac if regression_pct_frac is not None else Fraction(regression_pct_raw)
        bounds: tuple[Fraction, Fraction] | None = regression_ci95_frac
        if bounds is None and regression_ci95_pct_raw is not None:
            bounds = (Fraction(regression_ci95_pct_raw[0]), Fraction(regression_ci95_pct_raw[1]))
        regression = regression_observation(point, bounds)
    confidence: paired.Confidence | None = None
    if speedup_ci95_x_raw is not None:
        confidence = paired.Confidence(
            speedup_ci95_x_raw,
            (0.0, 0.0),
            1.0 if sign_test_p is None else sign_test_p,
            sign_pos,
            sign_neg,
            conflicting_metrics,
        )
    status: str = "SKIPPED" if not check_parity else parity_status if parity_ok else "FAILED"
    return paired.assess_pair(
        iters,
        status,
        target_isolation == "ISOLATED_CLONE",
        workload_bound,
        regression,
        confidence,
        max_regression_pct,
    )


def _inclusive_limit(value: Fraction) -> float:
    # v2 accepts binary64 limits but compares the original rational observation.
    # Rounding *up* encodes that order exactly: for every binary64 threshold t,
    # value <= t if and only if ceil_binary64(value) <= t.
    nearest: float = float(value)
    return math.nextafter(nearest, math.inf) if nearest < value else nearest


def regression_observation(point: Fraction, bounds: tuple[Fraction, Fraction] | None) -> paired.Regression:
    interval: tuple[float, float] | None = None
    if bounds is not None:
        interval = (_inclusive_limit(bounds[0]), _inclusive_limit(bounds[1]))
    return paired.Regression(_inclusive_limit(point), interval)
