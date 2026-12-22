from collections.abc import Sequence

class Block:
    saved_bytes: int
    checkpoint_bytes: int
    recompute_seconds: float
    eligible: bool
    def __init__(
        self,
        saved_bytes: int,
        checkpoint_bytes: int,
        recompute_seconds: float,
        eligible: bool,
    ) -> None: ...

class Plan:
    feasible: bool
    baseline_bytes: int
    selected_bytes: int
    recompute_seconds: float
    indices: list[int]
    reason: str

def plan(
    blocks: Sequence[Block],
    memory_budget_bytes: int | None,
    minimize_memory: bool,
    fixed_bytes: int = 0,
) -> Plan: ...
