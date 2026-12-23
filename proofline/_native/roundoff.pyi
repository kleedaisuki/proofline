from typing import Any

class Format:
    def __init__(self, name: str, bits: int, exponent: int, maximum: float) -> None: ...

class Bound:
    @property
    def dtype(self) -> str: ...
    @property
    def lo(self) -> float | None: ...
    @property
    def hi(self) -> float | None: ...
    @property
    def atol(self) -> float | None: ...
    @property
    def rtol(self) -> float | None: ...
    @property
    def domain_issue(self) -> str | None: ...
    @property
    def domain_valid(self) -> bool: ...
    @property
    def may_overflow(self) -> bool: ...
    @property
    def proved_invalid(self) -> bool: ...
    @property
    def max_total_error(self) -> float | None: ...

class SplitAttentionBounds:
    @property
    def score_scale(self) -> float: ...
    @property
    def score(self) -> Bound: ...
    @property
    def output(self) -> Bound: ...
    @property
    def lse(self) -> Bound: ...
    @property
    def aggregate(self) -> Bound: ...
    @property
    def max_total_error(self) -> float | None: ...

def estimate(
    kind: str,
    output: Format,
    accumulator: Format,
    length: int,
    bound: float,
    approximate: bool,
    writers: int,
    head_dimension: int | None,
    score_scale: float | None,
    auxiliary: Format,
) -> tuple[Bound, list[dict[str, Any]]]: ...
def split_attention(
    length: int,
    head_dimension: int,
    bound: float,
    approximate: bool,
    score_scale: float | None,
    accumulator: Format,
) -> SplitAttentionBounds: ...
def merge_attention(
    partials: SplitAttentionBounds,
    splits: int,
    output: Format,
    approximate: bool,
) -> Bound: ...
def sum_writers(
    lo: float, hi: float, atol: float, rtol: float, count: int, accumulator: Format
) -> Bound: ...
def assess(
    lo: float,
    hi: float,
    atol: float,
    rtol: float,
    proved_inexact: bool,
    mode: str,
    absolute: float,
    relative: float,
    scale: float | None,
) -> tuple[bool, float | None, str]: ...
def accumulation_factor(n: int, unit: float) -> float | None: ...
def sum_range(a: float, b: float, c: float, d: float, /) -> tuple[float, float]: ...
def product_range(
    a: float, b: float, c: float, d: float, e: float, f: float, /
) -> tuple[float, float]: ...
