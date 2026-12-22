from collections.abc import Sequence

from proofline.compiler.rewrite_policy import RewritePolicy
from proofline.graph.ir import OpNode

from .region import Region

class StageCost:
    @property
    def work(self) -> float: ...
    @property
    def traffic(self) -> float: ...
    @property
    def steps(self) -> float: ...

class Association:
    @property
    def dimensions(self) -> list[int]: ...
    @property
    def original_score(self) -> float: ...
    @property
    def optimal_score(self) -> float: ...
    @property
    def improvement(self) -> StageCost | None: ...

class PackedColumns:
    @property
    def root(self) -> int: ...
    @property
    def width(self) -> int: ...
    @property
    def packed(self) -> StageCost: ...

class ConvolutionMethods:
    @property
    def kh(self) -> int: ...
    @property
    def kw(self) -> int: ...
    @property
    def winograd_work(self) -> float | None: ...
    @property
    def fft_work(self) -> float | None: ...
    @property
    def tile_bytes(self) -> float: ...

class Recompute:
    @property
    def work(self) -> float: ...

class AlternativeGroup:
    @property
    def members(self) -> list[int]: ...
    @property
    def baseline(self) -> StageCost: ...
    @property
    def choice(
        self,
    ) -> Association | PackedColumns | ConvolutionMethods | Recompute: ...

def enumerate_alternatives(
    region: Region,
    nodes: Sequence[OpNode],
    element_bytes: float,
    sram: float,
    training: bool,
    policy: RewritePolicy,
    /,
) -> list[AlternativeGroup]: ...
