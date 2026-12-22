from collections.abc import Mapping, Sequence

class Machine:
    def __init__(
        self, element_bytes: float, throughput: float, bandwidth: float, step_seconds: float
    ) -> None: ...

class Cost:
    @property
    def work(self) -> float: ...
    @property
    def traffic(self) -> float: ...
    @property
    def wall_us(self) -> float: ...

class Step:
    @property
    def lhs(self) -> int: ...
    @property
    def rhs(self) -> int | None: ...
    @property
    def output(self) -> str: ...
    @property
    def cost(self) -> Cost: ...

class Path:
    @property
    def steps(self) -> list[Step]: ...
    @property
    def total(self) -> Cost: ...
    @property
    def intermediate_bytes(self) -> float: ...
    @property
    def width(self) -> int: ...

def contract(
    operands: Sequence[str], output: str, dimensions: Mapping[str, float], machine: Machine, exact: bool
) -> list[Path]: ...
def balance_tiles(
    tiles: Sequence[float],
    limits: Sequence[float],
    projections: Sequence[Sequence[int]],
    budgets: Sequence[float],
    fill_rounds: int,
    balance_rounds: int,
    tolerance: float,
) -> list[float]: ...
def projection_lp(
    axes: int, projections: Sequence[Sequence[int]], capacities: Sequence[int], limit: int
) -> tuple[list[int], list[int], int, int]: ...
