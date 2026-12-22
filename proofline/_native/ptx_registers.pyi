from collections.abc import Mapping, Sequence
from typing import Any

from .ptx_program import SiteProgram

class LaneBits: ...

class Operation:
    KILL: Operation
    PARAMETER: Operation
    MOVE: Operation
    ADDRESS: Operation
    ELECTION: Operation
    VOTE: Operation
    TEST: Operation
    COMPARE: Operation
    WAIT: Operation
    SELECT: Operation
    BIT: Operation
    MULTIPLY: Operation
    ADD: Operation
    ARITHMETIC: Operation
    CONVERT: Operation
    MAXIMUM: Operation
    SUBTRACT: Operation
    FLOAT: Operation

class Instruction:
    def __init__(
        self,
        op: Operation,
        opcode: str,
        writes: Sequence[str],
        sources: Sequence[str],
        reads: Sequence[str],
        predicated: bool,
        pointer: tuple[str, int | None] | None,
        /,
    ) -> None: ...

class Induction:
    update: int
    comparison: int
    variable: str
    step: int | None
    bound: int | None
    inclusive: bool
    signed_32_range: bool

class RegisterTrace:
    inputs: dict[int, dict[str, dict[str, Any]]]
    outgoing_constants: list[dict[str, int]]
    ready: list[dict[str, Any]]
    converged: bool
    inductions: list[Induction | None]

def analyze(
    program: SiteProgram,
    instructions: Sequence[Instruction],
    lines: Sequence[int],
    integers: Mapping[str, int],
    floats: Mapping[str, tuple[float, str]],
    shared: set[str],
    minimum_normal: float,
    max_threads: int | None,
    one_dimensional: bool,
    budget: int,
    branches: Sequence[tuple[int, int, str, bool]],
) -> RegisterTrace: ...
