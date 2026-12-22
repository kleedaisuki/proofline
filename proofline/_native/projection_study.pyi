from collections.abc import Mapping, Sequence
from typing import TypeAlias

from proofline._native.discovery import Machine, Path

Certificate: TypeAlias = tuple[list[int], list[int], int, int]

class Level:
    bytes: float
    words: float
    minimum_io: float
    objective: float
    atomic_exceeds: bool
    tiles: list[float]

class Study:
    free_axes: str
    projections: list[list[int]]
    levels: list[Level]
    compulsory: float
    work: float
    compute_seconds: float
    memory_seconds: float
    floor_seconds: float
    paths: list[Path] | None
    binding: str

def analyze(
    operands: Sequence[str],
    output: str,
    dimensions: Mapping[str, float],
    atomic: str,
    machine: Machine,
    capacities: Sequence[float],
    pivots: int,
    fill: int,
    balance: int,
    tolerance: float,
    exact_operand_limit: int | None,
    /,
) -> tuple[Study, list[Certificate]]: ...
