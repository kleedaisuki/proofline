"""Dominance includes all competing rows, even if tolerance creates cycles."""

from __future__ import annotations

import math
import random
from array import array

import pytest

from proofline._native.pareto import frontier


def test_price_speed_ties_and_buffer() -> None:
    rows: list[list[float]] = [[3, 5], [1, 6], [3, 5], [4, 8], [0, 9], [3, 6]]
    expected: list[int] = [0, 1, 2, 4]
    assert frontier(rows) == expected
    data: array[float] = array("d", (x for row in rows for x in row))
    view: memoryview = memoryview(data).cast("B").cast("d", shape=(len(rows), 2))
    assert frontier(view) == expected
    assert frontier([]) == []


def test_dominated_witness_and_cycle() -> None:
    # 0 dominates 1, 1 dominates 2, but 0 is not a witness against 2.
    assert frontier([(0, 2), (2, 1), (4, 0)], (1, 1)) == [0]
    assert frontier([(0, 1, 2), (2, 0, 1), (1, 2, 0)], (1, 1, 1)) == []
    assert frontier([(0,), (1,), (2,)], (1,)) == [0, 1]


@pytest.mark.parametrize("width", [1, 2, 3, 4, 7])
def test_unsorted_tradeoffs_against_definition(width: int) -> None:
    rng: random.Random = random.Random(127)
    rows: list[list[float]] = [
        [t, -t + rng.uniform(-0.2, 0.2), *(rng.random() for _ in range(width))][:width]
        for t in (rng.random() for _ in range(195))
    ]
    eps: list[float] = [rng.random() / 20 for _ in range(width)]

    def dominates(a: list[float], b: list[float]) -> bool:
        return all(x <= y + e for x, y, e in zip(a, b, eps)) and any(
            x < y - e for x, y, e in zip(a, b, eps)
        )

    assert frontier(rows, eps) == [
        i for i, b in enumerate(rows) if not any(dominates(a, b) for a in rows)
    ]


def test_invalid_objectives_and_tolerances() -> None:
    with pytest.raises(TypeError, match="row 0, column 1"):
        frontier([[0, "missing"]])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="columns"):
        frontier([[0, 1], [1]])
    with pytest.raises(ValueError, match="row 1, column 0"):
        frontier([[0], [math.nan]])
    with pytest.raises(ValueError, match="column"):
        frontier([[1, 2]], (0,))
    for epsilon in (math.inf, math.nan, -0.1):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            frontier([[1]], (epsilon,))
