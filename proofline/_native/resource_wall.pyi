from collections.abc import Sequence
from fractions import Fraction

from .occupancy import Limits

class Wall:
    bytes: Fraction
    registers: int
    stage_registers: int
    dual_bytes: Fraction | None
    dual_fits: bool | None
    memory_fits: bool
    registers_fit: bool
    infeasible_claim: bool
    verified: bool
    basis: str
    def admit(
        self, limits: Limits, threads: int, gain_sign: int, /
    ) -> tuple[int, float, bool]: ...

def assess(
    parents: Sequence[Sequence[int]],
    stages: Sequence[tuple[Fraction | int, int]],
    claims: Sequence[
        tuple[Fraction | int | None, int | None, Sequence[int], bool, bool]
    ],
    substitute: bool,
    infeasible: bool,
    supported: bool,
    scheduler: Fraction,
    tax: int,
    bytes: int,
    registers: int,
    /,
) -> Wall: ...
