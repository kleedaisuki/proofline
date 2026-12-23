from typing import ClassVar

class CoverageError:
    EMPTY: ClassVar[CoverageError]
    INVALID: ClassVar[CoverageError]
    OUTSIDE_GRAPH: ClassVar[CoverageError]
    DUPLICATE: ClassVar[CoverageError]

class GroupFailure:
    group: int
    reason: CoverageError
    operation: int | None

class OperationCoverage:
    cached_errors: list[GroupFailure]
    forward_errors: list[GroupFailure]
    overlap: list[int]
    missing: list[int]
    cache_forbidden: bool
    missing_forward: bool
    missing_declaration: bool
    size_mismatch: bool
    covered: int
    complete: bool

def read_coverage(
    has_work: bool,
    allow_hoist: bool,
    declared: int | None,
    required: set[int] | None,
    universe: set[int] | None,
    cached: list[object],
    forward: list[object],
    /,
) -> tuple[OperationCoverage, list[int]]: ...

class KernelLedger:
    errors: list[str]
    timings: list[float]
    raw: list[float]
    infeasible: int

def read_ledger(
    rows: list[object], phase: str, seen: set[str], errors: dict[int, str], /
) -> KernelLedger: ...
def kernel_latency(
    row: dict[str, object], index: int, phase: str, /
) -> tuple[float | None, list[str]]: ...
def display_agrees(raw: float, display: float, /) -> bool: ...
