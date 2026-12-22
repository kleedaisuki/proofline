from typing import Any

class IssuerFacts:
    @property
    def status(self) -> str: ...
    @property
    def zero_axes(self) -> int: ...
    @property
    def minimum(self) -> int: ...
    @property
    def maximum(self) -> int | None: ...
    @property
    def participant_limit(self) -> int | None: ...

def classify(
    guards: list[dict[str, Any]],
    max_threads: int | None,
    required_threads: int | None,
    dimensions: tuple[int, int, int] | None,
) -> IssuerFacts: ...
