from enum import Enum
from typing import Any

from proofline.compiler.plans.policy import GGUF
from proofline.hardware.devices import GPU

from .routing import Placement

class Change(Enum):
    LOOKUP = ...
    HORIZONTAL = ...
    PERSISTENT = ...
    DRAFT_LENGTH = ...
    OFFLOAD = ...
    STRIP = ...

class Recommendation:
    change: Change
    saved_us: float
    share_pct: float

class Trial:
    tokens: int
    verify_batch: int
    expected: float
    throughput: float

class Blocker:
    layer: int
    formats: list[tuple[str, int]]

class Advice:
    ranked: list[Recommendation]
    blockers: list[Blocker]
    sweep: list[Trial]
    verify_batch: int
    siblings: int
    pairs: int
    skinny: int
    best_tokens: int
    best_batch: int
    nonlinear_share: float
    ssm_state_bytes: float
    ssm_intermediate_bytes: float
    alpha: float
    gain: float
    floor_ms: float
    reference_ms: float
    headroom_ms: float

class Study:
    def __init__(
        self,
        report: dict[str, Any],
        device: GPU,
        policy: GGUF,
        batch: int,
        external_draft: bool,
        measured_ms: float | None,
        /,
    ) -> None: ...
    @property
    def needs_offload(self) -> bool: ...
    def advise(
        self,
        tensors: dict[str, tuple[tuple[int, ...], int, int]],
        nonlinear: set[int],
        placement: Placement | None,
        /,
    ) -> Advice: ...
