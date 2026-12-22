from collections.abc import Sequence
from fractions import Fraction
from typing import TypeAlias

from proofline.compiler.plans.stages import StageRecord

Price: TypeAlias = tuple[Fraction, Fraction, Fraction, Fraction, Fraction, int]

class Ledger:
    active_us: Fraction
    hidden_us: Fraction
    l2_us: Fraction
    stream_us: Fraction
    saved_bytes: Fraction
    remaining_bytes: Fraction
    observed_us: Fraction
    recovered_us: Fraction
    unrecovered_us: Fraction
    overlap: list[Fraction]
    recovery: list[Fraction]
    parents: list[list[int]]
    handoffs: list[tuple[int, int, Fraction, Fraction]]

    def price(
        self,
        floor: Fraction,
        graph: Fraction,
        eager: Fraction,
        atomic: Fraction,
        drain: Fraction,
        /,
    ) -> Price: ...

def allocate(
    records: Sequence[StageRecord],
    parents: Sequence[Sequence[int]],
    ready: Sequence[Fraction],
    budget: Sequence[Fraction],
    /,
) -> Ledger: ...
def classify(
    supported: bool,
    resident: bool,
    sign: int,
    gross: float,
    graph: float,
    persistent: float | None,
    min_tax: float,
    high_tax: float,
    min_speedup: float,
    /,
) -> tuple[str, float]: ...
def floor(
    work: Sequence[Fraction],
    traffic: Sequence[Fraction],
    tiled: Sequence[Fraction],
    edges: Fraction,
    parameters: Fraction,
    us_per_flop: Fraction,
    us_per_byte: Fraction,
    /,
) -> tuple[Fraction, Fraction, Fraction]: ...
