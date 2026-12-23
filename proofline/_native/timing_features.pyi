from collections.abc import Sequence
from typing import TypeAlias

from .occupancy import Limits

_Time: TypeAlias = tuple[float, float]
_Rates: TypeAlias = tuple[float, float, float]
_Features: TypeAlias = tuple[float, float, float, float]
_Machine: TypeAlias = tuple[float, float, float, float, float]
_Problem: TypeAlias = tuple[float, float, float, float, float, float]

def normalize(raw: _Features, wall: float, /) -> _Features: ...
def generic(
    time: _Time, launch_cap: float, compute_ratio: float, cache_ratio: float, /
) -> _Features: ...
def matrix(
    time: _Time,
    problem: _Problem,
    machine: _Machine,
    traffic: tuple[float, float, float, float],
    /,
) -> _Features: ...
def attention(
    time: _Time,
    rates: _Rates,
    shape: tuple[int, int, int, int, int, int],
    estimate: tuple[float, float, float],
    cache: tuple[float, float],
    capacity: float,
    /,
) -> _Features: ...
def experts(
    time: _Time,
    rates: _Rates,
    shape: tuple[int, int, int, int, int],
    fraction: float,
    /,
) -> _Features: ...
def reduction(
    time: _Time, rates: _Rates, shape: tuple[int, int, int, float], fraction: float, /
) -> _Features: ...
def neighbor(
    problem: _Problem,
    machine: _Machine,
    limits: Limits,
    sms: float,
    launch_us: float,
    tile: tuple[int, int, int, int, int, int, int, bool],
    penalties: tuple[float, float, float, float, float, float, float],
    depth: Sequence[float],
    /,
) -> tuple[float, float, int, _Features]: ...
