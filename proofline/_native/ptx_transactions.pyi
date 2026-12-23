from collections.abc import Sequence
from typing import ClassVar

from .ptx_program import SiteProgram

class Kind:
    INIT: ClassVar[Kind]
    EXPECT: ClassVar[Kind]
    DELIVER: ClassVar[Kind]
    ARRIVE: ClassVar[Kind]
    WAIT: ClassVar[Kind]
    SYNC: ClassVar[Kind]

class Predicate:
    THREAD: ClassVar[Predicate]
    UNIFORM: ClassVar[Predicate]
    CONSTANT: ClassVar[Predicate]

class Issue:
    NO_TRANSFER: ClassVar[Issue]
    RUNTIME_EXPECTED: ClassVar[Issue]
    RUNTIME_WAIT: ClassVar[Issue]
    UNPROVED_WAIT: ClassVar[Issue]
    SHORTFALL: ClassVar[Issue]
    RUNTIME_DELIVERY: ClassVar[Issue]
    UNPROVED_TOTAL: ClassVar[Issue]
    MISMATCH: ClassVar[Issue]
    NO_PRODUCER: ClassVar[Issue]
    MISSING_ARRIVALS: ClassVar[Issue]
    INSUFFICIENT_ARRIVALS: ClassVar[Issue]
    CONDITIONAL_ARRIVALS: ClassVar[Issue]
    NO_EPOCH_PRODUCER: ClassVar[Issue]
    INSUFFICIENT_TOTAL: ClassVar[Issue]
    AMBIGUOUS_PHASE: ClassVar[Issue]

class Guard:
    def __init__(
        self,
        predicate: str,
        definition: int | None,
        branch: int | None,
        truth: bool,
        kind: Predicate,
        constant: bool,
        /,
    ) -> None: ...

class Site:
    def __init__(
        self,
        instruction: int,
        kind: Kind,
        barriers: Sequence[int],
        operand: int | None,
        guards: Sequence[Guard],
        min_issuers: int,
        max_issuers: int | None,
        /,
    ) -> None: ...

class Finding:
    @property
    def unproved(self) -> bool: ...
    @property
    def issue(self) -> Issue: ...
    @property
    def instruction(self) -> int: ...
    @property
    def barrier(self) -> int | None: ...
    @property
    def mismatch(self) -> tuple[int, int] | None: ...
    @property
    def progress(self) -> tuple[int, int, int] | None: ...

class Audit:
    @property
    def findings(self) -> list[Finding]: ...
    @property
    def instructions(self) -> list[int]: ...
    @property
    def program_edges(self) -> int: ...
    @property
    def dependency_edges(self) -> int: ...
    @property
    def ranks(self) -> list[int]: ...
    @property
    def cycle_node(self) -> int | None: ...

def check(
    program: SiteProgram, sites: Sequence[Site], spin_loops: Sequence[int]
) -> Audit: ...
