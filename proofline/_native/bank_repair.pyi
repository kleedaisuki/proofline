from collections.abc import Sequence

def phase_lanes(warp: int, vector_bytes: int, phase_lane_bytes: int, /) -> int: ...
def repair(
    tile: tuple[int, int, int, int, int],
    mode: str,
    geometry: tuple[int, int, int, int],
    choices: Sequence[tuple[int, int, int]],
    /,
) -> tuple[int | None, list[int], tuple[int, int] | None, tuple[int, int] | None]: ...
