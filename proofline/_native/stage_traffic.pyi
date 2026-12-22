from collections.abc import Mapping, Sequence
from typing import Final, TypeAlias

OperandRead: TypeAlias = tuple[
    int, int, int | None, bool, tuple[int, int] | None, int | None
]
StageRead: TypeAlias = tuple[int, int, OperandRead | None]

class StageTraffic:
    reads: Final[list[int]]
    traffic: Final[list[int]]
    cache_hits: Final[list[int]]
    external_inputs: Final[dict[int, int]]
    reuse: Final[dict[int, int]]
    unique_parameters: Final[int]
    peak_activations: Final[int]
    max_reuse: Final[int]

def account_stages(
    reads: Sequence[StageRead], returned: Sequence[Mapping[int, int]]
) -> StageTraffic: ...
