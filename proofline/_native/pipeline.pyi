from collections.abc import Sequence
from fractions import Fraction

def stable_order(children: Sequence[Sequence[int]], /) -> list[int]: ...
def max_intersections(count: int, slice_width: int, tile: int, /) -> int: ...
def allocate_bytes(
    parents: Sequence[Sequence[int]],
    outputs: Sequence[int],
    reads: Sequence[int],
    capacity: int,
    budget: int,
    /,
) -> list[tuple[int, int, int]]: ...
def allocate_exact(
    parents: Sequence[Sequence[int]],
    outputs: Sequence[Fraction],
    reads: Sequence[Fraction],
    capacity: Fraction,
    budget: Fraction,
    /,
) -> list[tuple[int, int, Fraction]]: ...
def wave_cost(
    rows: int,
    columns: int,
    batch: int,
    tile_rows: int,
    tile_columns: int,
    units: int,
    ideal_seconds: float,
    efficiency_floor: float,
    /,
) -> tuple[float, int, float]: ...
