from collections.abc import Sequence
from typing import ClassVar

from .compiler import ChainPlan
from .expression import Expression
from .graph import Machine

class Numerics:
    EXACT: ClassVar[Numerics]
    ALGEBRAIC: ClassVar[Numerics]
    NUMERICAL: ClassVar[Numerics]

class Policy:
    def __init__(
        self,
        contraction: Expression,
        write_cost: float,
        projection_min_count: int,
        numerics: Numerics,
        identities: bool,
        cse: bool,
        matrix_chain: bool,
        shared_input: bool,
        eval_batch_norm: bool,
        manual_sdpa: bool,
    ) -> None: ...

class Verdict:
    @property
    def apply(self) -> bool: ...
    @property
    def reason(self) -> str: ...

class ProductChoice:
    @property
    def verdict(self) -> Verdict: ...
    @property
    def original_work(self) -> float: ...
    @property
    def original_elements(self) -> float: ...
    @property
    def original_score(self) -> float: ...
    @property
    def candidate_score(self) -> float: ...
    @property
    def candidate(self) -> ChainPlan: ...

class ChainSample:
    def __init__(self, shape: Sequence[int], weight: float, /) -> None: ...

class ChainVariant:
    @property
    def shape(self) -> list[int]: ...
    @property
    def weight(self) -> float: ...
    @property
    def weighted_gain(self) -> float: ...
    @property
    def choice(self) -> ProductChoice: ...

class Projection:
    def __init__(
        self,
        widths: Sequence[int],
        input_width: int,
        rows: int,
        element_bytes: int,
        has_bias: bool,
        copy_outputs: bool,
        pack_each_call: bool,
        training: bool,
    ) -> None: ...

class ProjectionChoice:
    @property
    def verdict(self) -> Verdict: ...
    @property
    def original_seconds(self) -> float: ...
    @property
    def packed_seconds(self) -> float: ...
    @property
    def original_bytes(self) -> float: ...
    @property
    def packed_bytes(self) -> float: ...
    @property
    def packing_bytes(self) -> float: ...
    @property
    def copy_bytes(self) -> float: ...

def chain(
    shapes: Sequence[tuple[int, int]],
    steps: Sequence[tuple[int, int]],
    policy: Policy,
    /,
) -> ProductChoice: ...
def chains(
    operands: Sequence[Sequence[int] | None],
    steps: Sequence[tuple[int, int]],
    samples: Sequence[ChainSample],
    max_variants: int,
    policy: Policy,
    /,
) -> list[ChainVariant]: ...
def projections(
    p: Projection, machine: Machine, policy: Policy, /
) -> ProjectionChoice: ...
def cse(
    pure: bool, observable: bool, crosses_effect: bool, policy: Policy, /
) -> Verdict: ...
def batch_norm(training: bool, policy: Policy, /) -> Verdict: ...
def sdpa(policy: Policy, /) -> Verdict: ...
def select_edits(spans: Sequence[tuple[int, int, float]], /) -> list[int]: ...
