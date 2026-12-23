from collections.abc import Sequence
from typing import ClassVar

from .edit_policy import Policy
from .region import Region

class Kind:
    OTHER: ClassVar[Kind]
    ZEROS: ClassVar[Kind]
    ONES: ClassVar[Kind]
    ADD: ClassVar[Kind]
    SUBTRACT: ClassVar[Kind]
    MULTIPLY: ClassVar[Kind]
    DIVIDE: ClassVar[Kind]
    PRODUCT: ClassVar[Kind]
    LINEAR: ClassVar[Kind]
    CONVOLUTION: ClassVar[Kind]
    BATCH_NORM: ClassVar[Kind]
    OBSERVE_LAYOUT: ClassVar[Kind]

class Action:
    SUBSTITUTE: ClassVar[Action]
    ZERO: ClassVar[Action]
    REUSE: ClassVar[Action]
    REASSOCIATE: ClassVar[Action]
    PACK: ClassVar[Action]
    FOLD: ClassVar[Action]
    name: str

class Traits:
    def __init__(
        self,
        kind: Kind,
        signature: int = 0,
        placement: int = 0,
        in_features: int = 0,
        out_features: int = 0,
        bias: bool = False,
        scalar: float | None = None,
        scalar_first: bool = False,
        alpha: float = 1.0,
    ) -> None: ...

class Edit:
    @property
    def action(self) -> Action: ...
    @property
    def members(self) -> list[int]: ...
    @property
    def materialized_outputs(self) -> list[int]: ...
    @property
    def operands(self) -> list[int]: ...
    @property
    def steps(self) -> list[tuple[int, int]]: ...
    @property
    def original_work(self) -> float: ...
    @property
    def replacement_work(self) -> float: ...
    @property
    def original_elements(self) -> float: ...
    @property
    def replacement_elements(self) -> float: ...

class Plan:
    @property
    def edits(self) -> list[Edit]: ...
    @property
    def effects(self) -> list[int]: ...

def plan(region: Region, traits: Sequence[Traits], policy: Policy, /) -> Plan: ...
