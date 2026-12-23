from collections.abc import Sequence

from .occupancy import Limits

def capacity(
    limits: Limits,
    threads: int,
    register_limit: int,
    reserve: int,
    shared_registers: int,
    scratch: float,
    bytes_per_element: float,
    /,
) -> tuple[int, int]: ...
def admit(
    limits: Limits, registers: int, threads: int, size: float, /
) -> tuple[bool, int, float, str, int]: ...
def causal_floor(
    query: int,
    keys: int,
    rows: int,
    columns: int,
    splits: int,
    groups: int,
    processors: int,
    /,
) -> tuple[int, int] | None: ...

class WaveShape:
    def __init__(
        self,
        long_waves: float,
        long_width: float,
        active_waves: float,
        tail_width: float,
        all_waves: float,
        /,
    ) -> None: ...

class Work:
    def __init__(
        self,
        traffic: float,
        alu: float,
        scalar: float,
        memory_efficiency: float,
        compute_efficiency: float,
        alu_per_element: float,
        alu_per_block: float,
        scalar_per_element: float,
        scalar_per_block: float,
        /,
    ) -> None: ...

class Projection:
    def __init__(
        self,
        up_flops: float,
        down_flops: float,
        up_slot_flops: float,
        down_slot_flops: float,
        activation_bytes: float,
        /,
    ) -> None: ...

class Machine:
    def __init__(
        self,
        tensor_rate: float,
        alu_rate: float,
        scalar_rate: float,
        bandwidth: float,
        launch: float,
        processors: float,
        /,
    ) -> None: ...
    def overlap(
        self,
        tensor: float,
        scalar: float,
        local_tensor: float,
        local_scalar: float,
        efficiency: float,
        imbalance: float,
        exposed: float,
        /,
    ) -> tuple[float, float, float]: ...
    def grouped(
        self,
        projections: Sequence[Projection],
        order: Sequence[int],
        up: float,
        down: float,
        /,
    ) -> tuple[list[float], float, int]: ...
    def reduction(
        self, shape: WaveShape, local: Work, merge: Work | None, scalar: bool, /
    ) -> tuple[float, int]: ...
