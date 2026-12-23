from collections.abc import Callable
from enum import Enum
from typing import TypeAlias

Dims: TypeAlias = tuple[int, ...] | None
View: TypeAlias = tuple[
    int | None, int | None, Dims, Dims, int | None, int | None, bool, bool
]
Row: TypeAlias = tuple[
    int,
    str,
    str,
    list[int],
    float,
    View,
    View | None,
    View,
    int | None,
    bool | None,
    bool,
    float | None,
    float | None,
    list[int],
    list[int | None] | None,
]
Footprint: TypeAlias = tuple[int, int, float, float]
Reduced: TypeAlias = tuple[str, Dims, Dims, int | None]

class Target:
    def __init__(
        self,
        bandwidth: float,
        launch_us: float,
        warp: int,
        sector: int,
        vector: int,
        minimum_operand_bytes: float,
        amplification: float,
        /,
    ) -> None: ...

class Cause(Enum):
    CONVERSION = ...
    CLONE_PRESERVED = ...
    CLONE_UNKNOWN = ...
    MATERIALIZATION = ...
    CHANNELS_FIRST = ...
    CLONE = ...
    COPY = ...

class Candidates:
    @property
    def copies(self) -> list[int]: ...
    @property
    def bytes(self) -> float: ...
    @property
    def microseconds(self) -> float: ...

class ChannelsLast:
    @property
    def affected(self) -> int: ...
    @property
    def dense(self) -> int: ...
    @property
    def activation_bytes(self) -> float | None: ...
    @property
    def savings(self) -> Candidates: ...

class Attention:
    @property
    def affected(self) -> int: ...
    @property
    def unverified(self) -> list[int]: ...
    @property
    def savings(self) -> Candidates: ...

class Study:
    @property
    def channels_last(self) -> ChannelsLast | None: ...
    @property
    def attention(self) -> Attention | None: ...
    @property
    def copy_bytes(self) -> float: ...
    @property
    def copy_us(self) -> float: ...
    @property
    def padding(self) -> list[int]: ...
    @property
    def risks(self) -> list[tuple[int, list[int], list[int]]]: ...
    @property
    def transfers(
        self,
    ) -> list[tuple[int, list[int], list[int], Cause, str, str, float, float]]: ...
    @property
    def alignment(self) -> list[tuple[int, int, str, int, int, int, bool]]: ...
    @property
    def hotspots(self) -> list[tuple[int, str, Footprint, Footprint | None]]: ...

def analyze(
    rows: list[Row], target: Target, wide: Callable[[View], Reduced], /
) -> Study: ...
