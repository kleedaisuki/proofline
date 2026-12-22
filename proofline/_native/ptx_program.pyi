from collections.abc import Sequence

from .ptx import ControlFlow

class PollKind:
    OTHER: PollKind
    WAIT: PollKind
    COPY: PollKind
    BRANCH: PollKind
    EXCLUDED: PollKind

class PollSite:
    def __init__(
        self,
        kind: PollKind,
        destination: str = ...,
        predicate: str = ...,
        negated: bool = ...,
        target: int | None = ...,
    ) -> None: ...

class SiteProgram:
    def __init__(
        self, successors: Sequence[Sequence[int]], offsets: Sequence[int]
    ) -> None: ...
    @property
    def flow(self) -> ControlFlow: ...
    @property
    def exit(self) -> int: ...
    @property
    def size(self) -> int: ...
    def block(self, site: int) -> int: ...
    def wait_spins(self, code: Sequence[PollSite]) -> list[bool]: ...
