from collections.abc import Sequence

from .expression import Expression

class ChainPlan:
    @property
    def work(self) -> float: ...
    @property
    def written_elements(self) -> float: ...
    @property
    def steps(self) -> list[tuple[int, int]]: ...

class Product:
    def __init__(
        self, rows: int, inner: int, columns: int, batch: int, left: int | None, right: int | None
    ) -> None: ...

class ProductTree:
    @property
    def root(self) -> int: ...
    @property
    def members(self) -> list[int]: ...
    @property
    def leaves(self) -> list[tuple[int, int]]: ...
    @property
    def dimensions(self) -> list[int]: ...
    @property
    def original_work(self) -> float: ...
    @property
    def original_written_elements(self) -> float: ...
    @property
    def plan(self) -> ChainPlan: ...

class ConvolutionCost:
    @property
    def winograd_work(self) -> float: ...
    @property
    def tile_bytes(self) -> float: ...
    @property
    def fft_work(self) -> float: ...

def matrix_chain(
    dimensions: Sequence[int], write_cost: float, contraction: Expression, batch: int
) -> ChainPlan: ...
def plan_products(
    products: Sequence[Product], write_cost: float, contraction: Expression
) -> list[ProductTree]: ...
def convolution_cost(
    batch: int,
    channels_in: int,
    channels_out: int,
    height: int,
    width: int,
    element_bytes: float,
    channel_tile: int,
    fft_butterfly_cost: float,
    complex_multiply_cost: float,
) -> ConvolutionCost: ...
