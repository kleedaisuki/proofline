from collections.abc import Sequence
from enum import Enum

class Operation(Enum):
    REDUCE = ...
    PARTITION = ...
    EXCHANGE = ...
    SEND = ...

class Fabric:
    def __init__(
        self,
        per_node: int,
        local_gbs: float,
        uplink_gbs: float,
        local_us: float,
        uplink_us: float,
        barrier_us: float,
        switched: bool,
        symmetric_memory: bool,
        multicast: bool,
    ) -> None: ...

def collective(
    op: Operation,
    message: float,
    ranks: int,
    fabric: Fabric,
    symmetric: bool,
    skew: float,
) -> tuple[float, float, float]: ...
def divisors(n: int) -> list[int]: ...
def layouts(
    world: int,
    batch: int,
    blocks: int,
    query_heads: int,
    kv_heads: int,
    experts: int,
    context_parallel: bool,
) -> list[list[int]]: ...

class Wave:
    def __init__(
        self,
        work: float,
        work_per_row: float,
        element_work: float,
        element_per_row: float,
        bytes: float,
        bytes_per_kv_row: float,
        kv_shards: int,
        row_budget: int,
        index_stride: int,
    ) -> None: ...

class Capacity:
    def __init__(
        self,
        matrix_per_us: float,
        elements_per_us: float,
        bytes_per_us: float,
        serial_us: float,
        available_fraction: float,
        microbatches: int,
        stages: int,
    ) -> None: ...

class Communication:
    def __init__(
        self,
        exposed: Sequence[tuple[str, float]],
        hidden: Sequence[tuple[str, float]],
        tp_windows: Sequence[tuple[float, float]],
        bytes: float,
    ) -> None: ...

class Trajectory:
    elapsed_us: float
    exposed_us: float
    tensor_us: float
    expert_us: float
    bottleneck: str

def trajectory(
    wave: Wave, capacity: Capacity, comm: Communication, first_context: int, count: int
) -> Trajectory: ...

class Module:
    def __init__(
        self,
        work: float,
        traffic: float,
        activations: float,
        weights: float,
        gradients: float,
        buffers: float,
        gather_unit: float,
        optimizer_bytes: float,
        optimizer_traffic: float,
        optimizer_work: float,
    ) -> None: ...

class Placement:
    def __init__(
        self,
        dp: int,
        tp: int,
        pp: int,
        cp: int,
        microbatches: int,
        weight_shards: int,
        gradient_shards: int,
        optimizer_shards: int,
        shardable_fraction: float,
        training: bool,
    ) -> None: ...

class Partition:
    static_bytes: float
    activation_bytes: float
    traffic: float
    model_work: float
    optimizer_work: float

class Step:
    compute_us: float
    hbm_us: float
    busy_us: float
    bubble_fraction: float
    elapsed_us: float
    solo_us: float

def partition(module: Module, plan: Placement) -> Partition: ...
def price(
    rank: Partition,
    plan: Placement,
    matrix_rate: float,
    alu_rate: float,
    available_share: float,
    bandwidth: float,
    communication_bytes: float,
    hidden_us: float,
    exposed_us: float,
) -> Step: ...
