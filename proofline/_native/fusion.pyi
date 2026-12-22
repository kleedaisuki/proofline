from typing import Sequence

class Graph:
    def __init__(self, ids: Sequence[int], parents: Sequence[Sequence[int]], /) -> None: ...
    def convex(self, members: Sequence[int], /) -> bool: ...
    def quotient(self, groups: Sequence[Sequence[int]], /) -> list[int] | None: ...

class TileSpace:
    def __init__(self, candidates: Sequence[tuple[int, int, int]], /) -> None: ...
    def allocate(
        self,
        params: Sequence[float],
        max_rows: float,
        budgets: Sequence[float],
        register_file: float,
        register_limit: float,
        /,
    ) -> tuple[int, int, int, float, float, bool]: ...

class Timing:
    serialized: float
    parallel: float
    traffic: float
    makespan: float

Cost = tuple[float, float, float, float, float]
def timeline(
    rows: Sequence[tuple[Cost, Cost, bool]],
    edges: Sequence[tuple[int, int]],
    rates: Sequence[float],
    /,
) -> tuple[Timing, Timing]: ...
