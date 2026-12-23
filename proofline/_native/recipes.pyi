from collections.abc import Mapping, Sequence
from typing import TypeAlias

from .expression import Expression

def dependency_order(edges: Sequence[tuple[str, Sequence[str]]]) -> list[str]: ...

class Inputs:
    def __init__(
        self,
        element_bytes: float,
        fast_bytes: float,
        backward_ratio: float,
        overrides: Mapping[str, float],
        /,
    ) -> None: ...

class Stage:
    def __init__(
        self,
        kind: str,
        after: Sequence[int],
        repeat: Expression,
        work: Expression,
        traffic: Expression,
        tiled: Expression | Sequence[Expression],
        costs: Mapping[str, Expression],
        /,
    ) -> None: ...

_StageRow: TypeAlias = tuple[
    int,
    int,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    float,
    tuple[int, ...],
    bool,
    bool,
]

class OperatorRecipe:
    def __init__(
        self,
        name: str,
        assignments: Sequence[tuple[str, Expression]],
        stages: Sequence[Stage],
        /,
    ) -> None: ...
    def variables(self, inputs: Inputs, /) -> list[float]: ...
    def instantiate(
        self, inputs: Inputs, /
    ) -> tuple[list[float], list[_StageRow], float, float, float]: ...

class AttentionAccounting:
    def __init__(
        self,
        dot: Expression,
        softmax: Expression,
        softcap: Expression,
        dropout: Expression,
        sfu: Expression,
        /,
    ) -> None: ...
    def evaluate(
        self,
        pairs: float,
        qk: int,
        value: int,
        masked: bool,
        softcap: bool,
        dropout: bool,
        /,
    ) -> tuple[float, float, float]: ...
