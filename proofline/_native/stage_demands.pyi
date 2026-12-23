from collections.abc import Sequence
from enum import Enum
from fractions import Fraction

from proofline.compiler.plans.policy import Tiles
from proofline.compiler.plans.stages import _Grid, _Machine, _Storage, _Work

class WeightOrigin(Enum):
    NONE = 0
    EXPLICIT = 1
    EMBEDDING = 2
    PROJECTION = 3
    DENSE_RESIDUAL = 4
    AFFINE_NORM = 5

def prepare(
    tiles: Tiles, rates: _Machine, batch: Sequence[_Work], /
) -> list[
    tuple[
        int,
        Fraction,
        Fraction,
        Fraction,
        Fraction,
        Fraction,
        Fraction,
        Fraction,
        Fraction,
        Fraction,
        Fraction,
    ]
]: ...
def transfers(
    tiles: Tiles, rates: _Machine, row: _Storage, traffic: Fraction, /
) -> tuple[Fraction, Fraction]: ...
def blocks(
    tiles: Tiles,
    rates: _Machine,
    row: _Grid,
    work: Fraction,
    traffic: Fraction,
    tiled: Fraction,
    /,
) -> int: ...
