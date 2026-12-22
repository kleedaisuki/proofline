from collections.abc import Sequence
from enum import Enum

from .region import Region
from .spatial import SpatialModel

class Role(Enum):
    POINTWISE = ...
    NORM = ...
    GEMM = ...
    ATTENTION = ...
    BARRIER = ...
    FFT = ...
    DOWNSAMPLE = ...
    UPSAMPLE = ...
    STENCIL = ...

class Projection:
    @staticmethod
    def linear(view: int, batch: int, m: int, k: int, /) -> Projection: ...
    @staticmethod
    def pointwise(
        view: int, batch: int, h: int, w: int, channels: int, /
    ) -> Projection: ...

class Facts:
    def __init__(
        self,
        id: int,
        role: Role,
        pure_internal: bool,
        invariant_source: bool,
        trainable: bool,
        layout_copy: bool,
        point_projection: bool,
        radius: int,
        output_bytes: float,
        projection: Projection | None,
        expansions: Sequence[int],
    ) -> None: ...

class Limits:
    def __init__(
        self,
        small_tensor_bytes: float,
        shared_kib: float,
        registers: int,
        overhead_pct: float,
        halo: int | None,
    ) -> None: ...

class Group:
    @property
    def kind(self) -> str: ...
    @property
    def members(self) -> list[int]: ...
    @property
    def manual_attention(self) -> int | None: ...
    @property
    def expansions(self) -> list[int]: ...

class Blueprint:
    def __init__(
        self, region: Region, facts: Sequence[Facts], evaluation: bool, backward: bool
    ) -> None: ...
    @property
    def active(self) -> list[int]: ...
    def partition(
        self, patterns: Sequence[Sequence[int]], spatial: SpatialModel, limits: Limits
    ) -> list[Group]: ...
