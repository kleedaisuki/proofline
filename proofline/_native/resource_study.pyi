from collections.abc import Sequence
from enum import Enum
from typing import Any, TypeAlias

from .expression import Expression
from .program import Capacity, Formula

NamedAxis: TypeAlias = tuple[str, Sequence[float]]

class MachineSample:
    def __init__(self, device: str, dtype: str, values: Sequence[float]) -> None: ...

class StudyStage:
    def __init__(
        self,
        name: str,
        after: Sequence[str],
        demand: Sequence[Formula],
        latency: Expression | None,
        repeat: Expression | None,
        when: Expression | None,
    ) -> None: ...

class Goal(Enum):
    MIN = ...
    MAX = ...

class ResourceStudy:
    def __init__(
        self,
        name: str,
        machine_fields: Sequence[str],
        machines: Sequence[MachineSample],
        case_fields: Sequence[str],
        cases: Sequence[NamedAxis],
        inputs: Sequence[NamedAxis],
        definitions: Sequence[Formula],
        requirements: Sequence[Formula],
        resources: Sequence[Capacity],
        stages: Sequence[StudyStage],
        metrics: Sequence[Formula],
        constraints: Sequence[Formula],
        objectives: Sequence[tuple[str, Goal]],
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def inputs(self) -> list[str]: ...
    @property
    def results(self) -> list[str]: ...
    def solve(
        self, overrides: Sequence[NamedAxis], frontier_only: bool
    ) -> dict[str, Any]: ...
