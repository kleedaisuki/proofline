from collections.abc import Sequence
from typing import TypeAlias

class Resources:
    def __init__(
        self,
        tensor_rate: float,
        alu_rate: float,
        sfu_rate: float,
        hbm_rate: float,
        l2_rate: float,
        host_rate: float,
        l2_budget: float,
        vram_budget: float,
        context_bytes: float,
        graph_step: float,
        eager_step: float,
    ) -> None: ...

class Job:
    tensor: float
    alu: float
    sfu: float
    cold: float
    reused: float
    shared: float
    host: float
    working_set: float
    peak: float
    shared_static: float
    critical: float
    kernels: float
    def __init__(
        self,
        tensor: float,
        alu: float,
        sfu: float,
        cold: float,
        reused: float,
        shared: float,
        host: float,
        working_set: float,
        peak: float,
        shared_static: float,
        critical: float,
        kernels: float,
    ) -> None: ...

class Bound:
    ceilings: list[float]
    serial: float
    launch: float
    peak: float
    spill: float
    evicted: bool

class Probe:
    def __init__(self, work: float, traffic: float, activations: float) -> None: ...

class BatchFit:
    activation_slope: float
    activation_intercept: float
    store_limit: float
    remat_limit: float
    saturation: float
    store_rate: float
    remat_rate: float

_Point: TypeAlias = tuple[float, int, float, bool, bool]

def concurrent(
    capacity: Resources, jobs: Sequence[Job], packed: bool, share_weights: bool
) -> Bound: ...
def sweep(
    capacity: Resources, job: Job, count: int, share_weights: bool
) -> list[tuple[_Point, _Point]]: ...
def fit_batches(
    one: Probe,
    two: Probe,
    compute_rate: float,
    bandwidth: float,
    serial: float,
    clip: float,
    optimizer: float,
    free_bytes: float,
    keep_fraction: float,
    remat_work_ratio: float,
    remat_extra_traffic: float,
    candidates: Sequence[float],
    reference_batch: float,
    target_fraction: float,
    current_batch: float,
    probe_ratio: float,
) -> BatchFit: ...
