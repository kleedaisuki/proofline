from collections.abc import Sequence
from fractions import Fraction
from typing import Any

class Change:
    index: int
    delta: Fraction
    percent: Fraction | None
    status: str

class Result:
    changes: list[Change]
    rejected: list[int]
    primary: str | None
    passed: bool
    ordering: int | None
    status: str
    regression_pct: Fraction | None

class Policy:
    def __init__(
        self, definitions: Sequence[tuple[str, str, int, bool]], /
    ) -> None: ...
    def compare(
        self,
        baseline: dict[str, Any],
        candidate: dict[str, Any],
        limit: float | None,
        primary: str | None,
        baseline_error: str | None,
        candidate_error: str | None,
        /,
    ) -> Result: ...
