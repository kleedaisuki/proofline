from collections.abc import Sequence
from typing import TypeAlias

from .expression import Expression

Formula: TypeAlias = tuple[str, Expression]

def result_names(resources: Sequence[str], stages: Sequence[str]) -> list[str]: ...

class Capacity:
    def __init__(
        self, name: str, amount: Expression, seconds_per_unit: bool = False
    ) -> None: ...

class Stage:
    def __init__(
        self,
        name: str,
        after: Sequence[int],
        demand: Sequence[tuple[int, Expression]],
        latency: Expression | None,
        repeat: Expression | None,
        when: Expression | None,
    ) -> None: ...

class Record:
    id: int
    frame: list[float]
    violations: list[int]
    critical_path: list[int]
    binding_resource: int | None
    stage_bindings: list[int | None]

class Solution:
    evaluated: int
    feasible: int
    rejected: list[int]
    frontier: list[int]
    rows: list[Record]

class Plan:
    def __init__(
        self,
        parameters: int,
        definitions: Sequence[Formula],
        requirements: Sequence[Formula],
        rates: Sequence[Capacity],
        stages: Sequence[Stage],
        metrics: Sequence[Formula],
        constraints: Sequence[Formula],
        objectives: Sequence[tuple[int, bool]],
    ) -> None: ...
    def run(
        self,
        contexts: Sequence[Sequence[float]],
        axes: Sequence[Sequence[float]],
        frontier_only: bool = False,
    ) -> Solution: ...
