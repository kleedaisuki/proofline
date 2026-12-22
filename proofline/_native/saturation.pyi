from collections.abc import Sequence
from typing import TypeAlias

from . import training

class Update:
    def __init__(self, state: float, traffic: float, work: float) -> None: ...
    state: float
    traffic: float
    work: float

class PackingPolicy:
    def __init__(self, max_jobs: int, min_gain: float) -> None: ...

class ConcurrentSummary:
    bottleneck: int
    seconds: float
    eager: float
    speedup: float
    slower: bool
    throughput: float
    eager_throughput: float

class Workload:
    def __init__(
        self, weights: str, inference: bool, samples: float, demand: training.Job
    ) -> None: ...

class CoSchedule:
    bound: training.Bound
    summary: ConcurrentSummary
    shared_weights: bool

def co_schedule(
    capacity: training.Resources,
    workloads: Sequence[Workload],
    packed: bool,
    serial_tolerance: float,
    /,
) -> CoSchedule: ...

_PackingRow: TypeAlias = tuple[
    float, float, float, bool, int, float, float, float, bool
]

class PackingChoice:
    jobs: int
    samples_per_second: float

class PackingPlan:
    rows: list[_PackingRow]
    independent: PackingChoice
    packed: PackingChoice

class Load:
    def __init__(
        self,
        parameters: float,
        trainable: float,
        buffers: float,
        element_bytes: float,
        update_tensors: float,
    ) -> None: ...

class UpdatePolicy:
    def __init__(
        self,
        eager_launches: float,
        fused_launches: float,
        clip_work: float,
        unfused_traffic_ratio: float,
    ) -> None: ...

class Operator:
    def __init__(
        self,
        tensor: float,
        alu: float,
        sfu: float,
        forward: float,
        backward: float,
        gemm: tuple[float, float, float] | None,
    ) -> None: ...

class Work:
    tensor_work: float
    alu_work: float
    sfu_work: float
    mean_occupancy: float

class ModuleProfile:
    def __init__(
        self,
        work: Work,
        forward_bytes: float,
        resident_bytes: float,
        backward_bytes: float,
        activation_bytes: float,
        input_transfer: float,
        execution: float,
        eager: float,
        kernels: float,
    ) -> None: ...

class ModuleJob:
    demand: training.Job
    eager: float

class StepProfile:
    def __init__(
        self,
        batch: float,
        work: float,
        input_bytes: float,
        stages: float,
        forward: float,
        backward: float,
        eager: float,
    ) -> None: ...

class Loop:
    def __init__(
        self,
        accumulation: float,
        clip: bool,
        sync_free_clip: bool,
        fused_update: bool,
        pinned: bool,
        sync_item: bool,
        locked_batch: bool,
        cpu_per_sample: float,
    ) -> None: ...

class Scaling:
    def __init__(
        self,
        batches: Sequence[float],
        target_fraction: float,
        reference_ratio: float,
        probe_ratio: float,
        keep_min: float,
        keep_max: float,
        remat_work_ratio: float,
        remat_extra_traffic: float,
        remat_min_gain: float,
    ) -> None: ...

class Overheads:
    def __init__(
        self,
        sync: float,
        clip_traffic_ratio: float,
        optimizer_traffic_ratio: float,
        pageable_bandwidth_fraction: float,
        pageable_overhead: float,
        compile_threshold: float,
        optimizer_threshold: float,
        packing_threshold_pct: float,
    ) -> None: ...

class Request:
    def __init__(
        self,
        capacity: training.Resources,
        compute_rate: float,
        unified: bool,
        load: Load,
        update: Update,
        update_policy: UpdatePolicy,
        step: StepProfile,
        loop: Loop,
        one: training.Probe,
        two: training.Probe,
        critical_steps: float,
        scaling: Scaling,
        overheads: Overheads,
        seed: training.Job,
        packing: PackingPolicy,
    ) -> None: ...

class Timing:
    clip: float
    optimizer: float
    pinned: float
    current: float
    compiled: float
    current_mfu_pct: float
    compiled_mfu_pct: float
    min_accumulation: float
    min_loader_rate: float

class Actions:
    compile: float | None
    fuse_optimizer: float | None
    remove_sync: float | None
    target_batch: float | None
    checkpoint: bool
    pack_seeds: bool

class Plan:
    timing: Timing
    fit: training.BatchFit
    static_bytes: float
    total_bytes: float
    fits: bool
    recommend_remat: bool
    packing: PackingPlan
    actions: Actions

def optimizer_update(
    state_bytes: float,
    flops: float,
    enabled: bool,
    element_bytes: float,
    master_fp32: bool,
    /,
) -> Update: ...
def summarize(
    bound: training.Bound, samples: float, serial_tolerance: float, /
) -> ConcurrentSummary: ...
def aggregate(
    ops: Sequence[Operator], train: bool, ieee: bool, gemm_tile: float, sms: float, /
) -> Work: ...
def project(
    capacity: training.Resources,
    profile: ModuleProfile,
    load: Load,
    activation_fraction: float,
    train: bool,
    update: Update,
    policy: UpdatePolicy,
    accumulation: float,
    fused: bool,
    /,
) -> ModuleJob: ...
def pack(
    capacity: training.Resources,
    job: training.Job,
    batch: float,
    share_weights: bool,
    policy: PackingPolicy,
    /,
) -> PackingPlan: ...
def analyze(request: Request, /) -> Plan: ...
