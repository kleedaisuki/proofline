from typing import TypeAlias

_Tile: TypeAlias = tuple[
    int, int, int, int, int
]  # rows, cols, elem bytes, stride elems, vector bytes
_Swizzle: TypeAlias = tuple[int, int, int]
_Geometry: TypeAlias = tuple[
    int, int, int, int
]  # banks, bank bytes, warp size, phase lanes

def classify(
    shape: tuple[int, ...],
    strides: tuple[int, ...] | None,
    contiguous: bool,
    channels_last: bool,
    /,
) -> str: ...
def alignment(
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    element: int,
    offset: int,
    axis: int,
    width: int,
    base: int | None,
    /,
) -> tuple[int, int, bool]: ...
def vector_width(element: int, limit: int, alignment: int, /) -> int: ...
def sector_count(
    lanes: int, offset: int, step: int, span: int, sector: int, /
) -> int: ...
def mapped_extent(spec: _Tile, params: _Swizzle, /) -> tuple[bool, int, int, int]: ...
def bank_conflicts(
    spec: _Tile, mode: str, geometry: _Geometry, params: _Swizzle, /
) -> tuple[int, list[int]]: ...
