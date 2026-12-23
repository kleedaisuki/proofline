"""Exact bench.v2 inference at the native evidence boundary."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

from proofline._native import paired
from proofline.experiments.measurement.statistics import (
    infer_pairs,
    regression_observation,
)


@pytest.mark.parametrize(
    ("positive", "negative"),
    [
        (0, 0),
        (6, 0),
        (7, 1),
        (250, 244),
        (989, 59),
        (1800, 153),
        (1701, 1420),
        (1075, 0),
    ],
)
def test_block_tail_is_singly_rounded(positive: int, negative: int) -> None:
    n: int = positive + negative
    tail: int = sum(math.comb(n, r) for r in range(min(positive, negative) + 1))
    assert paired.probability(positive, negative) == min(
        float(Fraction(2 * tail, 1 << n)), 1.0
    )


def test_same_observations_can_be_descriptive_or_conclusive() -> None:
    baseline: list[float] = [100.0] * 13
    candidate: list[float] = [125.0] * 13
    for n, status in [
        (11, "INSUFFICIENT_SAMPLES"),
        (12, "SLOWER"),
        (13, "UNBALANCED_ODD_ITERS"),
    ]:
        stats = infer_pairs(baseline[:n], candidate[:n])
        row: dict[str, bool | str] = paired.assess_pair(
            n, "PASSED", True, True, stats.regression, stats.confidence, 25.0
        )
        assert row["performance_verdict"] == status
        assert row["point_gate_passed"] is True
        assert row["gate_passed"] is (n == 12)


def test_rational_gate_preserves_limits_one_fraction_of_an_ulp_apart() -> None:
    exact: Fraction = Fraction(10) + Fraction(1, 2**80)
    assert float(exact) == 10.0
    regression: paired.Regression = regression_observation(exact, (exact, exact))
    observation: paired.Confidence = paired.Confidence(
        [0.89, 0.92], [4, 6], 0.03125, 0, 6
    )
    for limit, status in [(10.0, "FAIL"), (math.nextafter(10.0, math.inf), "PASS")]:
        row: dict[str, bool | str] = paired.assess_pair(
            12, "PASSED", True, True, regression, observation, limit
        )
        assert row["regression_gate_status"] == status
        assert row["gate_passed"] is (status == "PASS")


def test_evidence_tier_is_scoped_to_consumer() -> None:
    assert paired.evidence_tier("PASSED", True, False, False) == "MEASURED"
    assert (
        paired.evidence_tier("PASSED", True, False, True)
        == "MEASURED_BASELINE_ONLY_BOUND"
    )
    assert (
        paired.evidence_tier("PASSED", True, True, True) == "MEASURED_UNBOUND_WORKLOAD"
    )
    assert paired.evidence_tier("FAILED", True, True, True) == "MEASURED_PARITY_FAILED"
