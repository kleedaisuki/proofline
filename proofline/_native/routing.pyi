class Layer:
    def __init__(
        self,
        tokens: int,
        experts: int,
        top_k: int,
        shared: int,
        ranks: int,
        tile: int,
        width: float,
        expert_params: float,
        activation_flops: float,
        gate_flops: float,
    ) -> None: ...

class Rates:
    def __init__(
        self,
        tensor_flops: float,
        scalar_flops: float,
        bandwidth: float,
        step_seconds: float,
        weight_bytes: float,
        activation_bytes: float,
    ) -> None: ...

class Distribution:
    @property
    def loads(self) -> list[int]: ...
    @property
    def active(self) -> int: ...
    @property
    def max_load(self) -> int: ...
    @property
    def min_active_load(self) -> int: ...
    @property
    def max_rank_load(self) -> int: ...
    @property
    def work(self) -> float: ...
    @property
    def padded_work(self) -> float: ...
    @property
    def weight_bytes(self) -> float: ...
    @property
    def total_bytes(self) -> float: ...
    @property
    def seconds(self) -> float: ...

class Envelope:
    @property
    def collapsed(self) -> Distribution: ...
    @property
    def uniform(self) -> Distribution: ...
    @property
    def concentrated(self) -> Distribution: ...
    @property
    def interpolated(self) -> Distribution: ...
    @property
    def rank_optimistic_seconds(self) -> float: ...
    @property
    def expected_active(self) -> float: ...

class Footprint:
    def __init__(
        self,
        layers: int,
        experts: int,
        top_k: int,
        verify_tokens: int,
        backbone: float,
        expert_pool: float,
        host_table: float,
        speculative: float,
        state: float,
        link_bytes_per_layer: float,
        link_table_bytes: float,
    ) -> None: ...

class Cache:
    def __init__(
        self,
        global_layers: int,
        sliding_layers: int,
        window: int,
        budget: int,
        compression_stride: int,
        prompt: int,
        generated: int,
        bytes_per_position: float,
    ) -> None: ...

class Tiers:
    def __init__(
        self,
        unified: bool,
        device_bytes: float,
        host_bytes: float,
        device_bandwidth: float,
        host_bandwidth: float,
        link_bandwidth: float,
    ) -> None: ...

class Placement:
    @property
    def active_fraction(self) -> float: ...
    @property
    def pinned_bytes(self) -> float: ...
    @property
    def resident_fraction(self) -> float: ...
    @property
    def resident_layers(self) -> int: ...
    @property
    def host_bytes(self) -> float: ...
    @property
    def fits(self) -> bool: ...
    @property
    def hybrid_seconds(self) -> float: ...
    @property
    def stream_seconds(self) -> float: ...
    @property
    def swap_seconds(self) -> float: ...

def evaluate(layer: Layer, rates: Rates, skew: float) -> Envelope: ...
def evaluate_loads(layer: Layer, rates: Rates, loads: list[int]) -> Distribution: ...
def place(model: Footprint, cache: Cache, tiers: Tiers) -> Placement: ...
