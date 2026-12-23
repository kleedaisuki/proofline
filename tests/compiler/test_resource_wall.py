"""Resource evidence at the exact byte and disjoint-coverage boundaries."""

from fractions import Fraction

from proofline._native import resource_wall


def test_verified_pool_boundary_and_ambiguous_pairs() -> None:
    stages: list[tuple[Fraction, int]] = [(Fraction(1), 8)] * 3
    tiny: Fraction = Fraction(1, 1 << 120)
    exact: resource_wall.Wall = resource_wall.assess(
        [[], [0], [1]],
        stages,
        [(Fraction(8), 64, [0], False, False), (Fraction(6), 32, [1, 2], False, False)],
        True,
        False,
        True,
        Fraction(2),
        4,
        16,
        68,
    )
    assert exact.dual_bytes == 16 and exact.dual_fits
    assert exact.verified and exact.registers_fit
    over: resource_wall.Wall = resource_wall.assess(
        [[], [0], [1]],
        stages,
        [
            (Fraction(8) + tiny, 64, [0], False, False),
            (Fraction(6), 32, [1, 2], False, False),
        ],
        True,
        False,
        True,
        Fraction(2),
        4,
        16,
        68,
    )
    assert over.dual_bytes == 16 + tiny and over.dual_fits is False
    unknown: resource_wall.Wall = resource_wall.assess(
        [[], [0], [1]],
        stages,
        [
            (Fraction(8) + tiny, 64, [], False, False),
            (Fraction(6), 32, [1, 2], False, False),
        ],
        True,
        False,
        True,
        Fraction(2),
        4,
        16,
        68,
    )
    assert unknown.dual_bytes == 16 + tiny and unknown.dual_fits is None


def test_contraction_cycle_keeps_heuristics() -> None:
    stages: list[tuple[Fraction, int]] = [(Fraction(13), 40)] * 4
    wall: resource_wall.Wall = resource_wall.assess(
        [[], [], [0], [1]],
        stages,
        [
            (Fraction(3), 8, [0, 3], False, False),
            (Fraction(2), 8, [1, 2], False, False),
        ],
        True,
        False,
        True,
        Fraction(1),
        0,
        100,
        64,
    )
    assert wall.basis == "conservative_partial_blueprint_upper_bound"
    assert wall.registers == 40 and wall.dual_bytes == 27


def test_sparse_overlap_crosses_word_boundaries() -> None:
    # The first compatible partner for the largest claim is over 64
    # positions away. A later pair has a larger sum despite lower rank.
    n: int = 150
    groups: list[list[int]] = [[0, 1], *[[0, i] for i in range(2, 72)], [1, 72], [73]]
    claims: list[tuple[Fraction, int, list[int], bool, bool]] = [
        (Fraction(500 - i), 8, group, False, False) for i, group in enumerate(groups)
    ]
    claims[-1] = (Fraction(100), 8, [73], False, False)
    wall: resource_wall.Wall = resource_wall.assess(
        [[] for _ in range(n)],
        [(Fraction(1), 16)] * n,
        claims,
        False,
        False,
        True,
        Fraction(2),
        0,
        1000,
        64,
    )
    assert wall.dual_bytes == 499 + 429 + 2
