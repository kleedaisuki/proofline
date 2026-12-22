from typing import Any, TypeAlias

from proofline.graph.ir import OpNode

External: TypeAlias = tuple[str, int | None, bool, tuple[int, ...], float, str]
Operation: TypeAlias = tuple[
    OpNode, int | None, bool, bool, bool, bool, bool, list[External]
]
Kernel: TypeAlias = tuple[
    str, str, float, list[int], list[int], str, str, str, dict[str, Any], bool
]

class ProducerProfile:
    kernel: str
    backend: str
    mandatory: bool
    cheap: bool
    work: float
    rate: float

class PrimalCandidate:
    tensor_id: str
    producer_kernel: str
    consumer_bwd_kernels: list[str]
    shape: list[int]
    bytes: int
    is_mandatory: bool
    is_cheap: bool
    producer_backend: str
    recompute_w: float
    recompute_f: float
    decision_fixed: str | None
    score_matrix_bytes: float
    is_internal: bool
    owner_fk_idx: int | None
    dag_pid: int | None
    custom_reason: str | None

class PrimalPlan:
    candidates: list[PrimalCandidate]
    producers: dict[int, ProducerProfile]
    reads: list[tuple[str, str, list[int], float]]
    writes: list[tuple[int, str, list[int], float]]

def collect(
    rows: list[Operation],
    kernels: list[Kernel],
    width: float,
    alu: float,
    tensor: float,
    /,
) -> PrimalPlan: ...
def recomputable(node: OpNode, impure: bool, /) -> bool: ...
def needs_input(node: OpNode, /) -> bool: ...
def needs_parameter(node: OpNode, /) -> bool: ...
def requirements(
    node: OpNode, dx: bool, dw: bool, materialized: bool, /
) -> dict[str, Any]: ...
