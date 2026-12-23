"""A shape policy is a choice over whole workloads, including uncovered calls."""

from __future__ import annotations

import itertools
from typing import Final

import pytest

from proofline._native import codegen, specialization

_KERNEL: Final[codegen.KernelSpec] = codegen.KernelSpec(
    "pointwise", "triton", "fp32", "exact", ["add", "relu", "mul"]
)


@pytest.mark.parametrize("capacity", [0, 1, 2, 4])
@pytest.mark.parametrize("setup", [0.0, 4.0, 250.0])
def test_profile_optimum_including_guard_and_fallback(
    capacity: int, setup: float
) -> None:
    # Repeated shape 128: one launch is selected for both observations.
    rows: tuple[tuple[int, int, float, float], ...] = (
        (128, 10, 4.0, 12.0),
        (128, 50, 9.0, 1.0),
        (256, 21, 20.0, 13.0),
        (512, 16, 40.0, 10.0),
        (1024, 3, 5.0, 6.0),
    )
    dispatch: float = 0.25
    horizon: int = 20
    shapes: set[int] = {width for width, *_ in rows}

    def expected(selected: tuple[int, ...]) -> float:
        execution: float = sum(
            weight * (kernel if width in selected else reference)
            for width, weight, reference, kernel in rows
        ) / sum(weight for _, weight, _, _ in rows)
        return (
            execution + (dispatch if selected else 0) + len(selected) * setup / horizon
        )

    optimal: float = min(
        expected(portfolio)
        for size in range(capacity + 1)
        for portfolio in itertools.combinations(shapes, size)
    )
    plan: specialization.Portfolio = specialization.plan(
        [_KERNEL],
        [specialization.Scenario([n], w, a, b) for n, w, a, b in rows],
        mode="hybrid",
        dynamic=True,
        bandwidth=1e12,
        launch_us=1,
        dispatch_us=dispatch,
        setup_us=setup,
        reuse=horizon,
        max_variants=capacity,
    )[0]
    chosen: tuple[int, ...] = tuple(v.shape[0] for v in plan.variants if v.shape)
    assert expected(chosen) == pytest.approx(optimal)
    assert plan.expected_us == pytest.approx(optimal)
    if chosen:
        assert plan.variants[-1].shape == []
        assert {n for (n,) in plan.excluded_shapes} == shapes.difference(chosen)
