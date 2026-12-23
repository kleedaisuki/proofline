from collections.abc import Sequence
from typing import TypeAlias

Instruction: TypeAlias = tuple[list[str], list[str], bool, bool, bool, list[str] | None]
Summary: TypeAlias = tuple[int, int, str | None, int, str | None, list[int], int, int | None]

def analyze(instructions: Sequence[Instruction], near_distance: int) -> Summary: ...
