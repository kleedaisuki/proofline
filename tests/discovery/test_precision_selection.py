"""Replay calibrated host observations against the native precision policy."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

from proofline._native import precision_selection as selection
from proofline.discovery import accuracy_model
from proofline.discovery.accuracy_pareto import analyze_operator_pareto


def test_shared_rounding_bound_is_reused_only_inside_a_study() -> None:
    with patch.object(
        accuracy_model,
        "infer_fp_error_bound",
        wraps=accuracy_model.infer_fp_error_bound,
    ) as probe:
        study: dict[str, Any] = analyze_operator_pareto(
            "gemm", "h100", m=128, k=4096, n=1024
        )
        first: int = probe.call_count
        assert 0 < first < study["n_recipes_evaluated"]
        replay: dict[str, Any] = analyze_operator_pareto(
            "gemm", "h100", m=128, k=4096, n=1024
        )
        assert replay == study and probe.call_count == 2 * first


def test_operator_budgets_follow_error_order_and_preserve_catalog_order_for_ties() -> (
    None
):
    rows: list[tuple[float | None, float]] = [
        (0.25, 2.0),
        (None, 0.125),
        (0.01, 4.0),
        (0.01, 4.0),
        (0.5, 1.0),
        (0.04, 4.0),
    ]
    budgets: list[float] = [0.25, 0.04, 0.0001, 0.25, 1.0]
    answer: selection.RecipeSelection = selection.select_recipes(rows, budgets)
    assert answer.frontier == [2, 0, 4]
    assert answer.recommendations == [0, 2, None, 0, 4]
    assert (
        selection.select_recipes([(None, 1.0)], budgets).recommendations == [None] * 5
    )


def test_calibrated_uniform_can_rescue_a_budget_with_no_linear_assignment() -> None:
    # Recipe 0 only exists on the second layer. The linear error .04 + .04
    # exceeds .05, but replay measures cancellation in the composition.
    session: selection.PrecisionSession = selection.start(
        [
            (16, [(1, 0.04, 2, 2)]),
            (16, [(0, 0.03, 1, 2), (1, 0.04, 2, 2)]),
        ],
        recipe_count=2,
        budgets=[0.01, 0.05],
        buckets=64,
        bandwidth=1e12,
        cast_traffic_ratio=1.0,
        verify=True,
        tighten=True,
    )
    first: selection.PrecisionTrial | None = session.pending()
    assert first is not None and first.assignment == [0, 1]
    session.observe(first.id, 0.02)
    replay: selection.PrecisionTrial | None = session.pending()
    assert replay is not None and replay.assignment == [0, 1]
    session.observe(replay.id, 0.03)
    assert session.pending() is None
    assert [row.recipe for row in session.uniforms] == [1]
    tight, loose = session.allocations
    assert tight.assignment is None and not tight.feasible
    assert loose.assignment == [0, 1] and loose.feasible
    assert loose.predicted_error == 0.08 and loose.trial == replay.id
    assert loose.best_uniform == 0 and loose.cast_us == 0.0
