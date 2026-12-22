from collections.abc import Sequence
from typing import Final

from proofline.compiler.fusion.attention_contract import FlashInputs
from proofline.compiler.fusion.policy import AttentionPolicy

from .capability import EffectiveArchitecture
from .fusion import TileSpace
from .profile import ResourceProfile
from .recipes import AttentionAccounting

class Target:
    def __init__(
        self,
        profile: ResourceProfile,
        arch: EffectiveArchitecture,
        format: str,
        policy: AttentionPolicy,
        forward: TileSpace,
        backward: TileSpace,
        work: AttentionAccounting,
        /,
    ) -> None: ...

def tile_space(
    rows: Sequence[int],
    columns: Sequence[int],
    threads: Sequence[int],
    wide: int,
    backward: bool,
    /,
) -> TileSpace: ...

class Allocation:
    rows: Final[int]
    columns: Final[int]
    threads: Final[int]
    shared: Final[float]
    registers: Final[float]
    resident: Final[float]
    occupancy: Final[float]
    feasible: Final[bool]
    risk: Final[str]

class ForwardPlan:
    tile: Final[Allocation]
    group: Final[int]
    key_group: Final[int | None]
    value_group: Final[int | None]
    reduction_ctas: Final[int]
    split: Final[int]
    base_ctas: Final[int]
    ctas: Final[int]
    pairs: Final[int]
    wave: Final[float]
    output: Final[float]
    unfused: Final[float]
    main: Final[float]
    partial_output: Final[float]
    lse: Final[float]
    reduction: Final[float]
    work: Final[float]
    reduction_work: Final[float]
    unfused_us: Final[float]
    main_us: Final[float]
    reduction_us: Final[float]
    reduction_occupancy: Final[float]
    empty: Final[bool]

def plan(
    target: Target,
    inputs: FlashInputs,
    *,
    absorbed_gqa: bool,
    aliased_qk: bool,
    inference: bool,
    max_registers: float,
    observed: Sequence[tuple[float, float | None]],
) -> ForwardPlan: ...
