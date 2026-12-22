from collections.abc import Sequence
from typing import Final

class Machine:
    cache_capacity: Final[float]
    def __init__(
        self,
        throughput: float,
        bandwidth: float,
        step_seconds: float,
        dispatch_seconds: float,
        cache_capacity: float,
        cache_bandwidth: float,
    ) -> None: ...

class Policy:
    def __init__(
        self,
        backward_work_ratio: float,
        backward_traffic_ratio: float,
        recurrent_l2_fraction: float,
    ) -> None: ...

class Trace:
    def __init__(
        self,
        costs: Sequence[tuple[float, float]],
        *,
        minimum_io: float,
        unfused_bytes: float,
        kernels: int,
        serial_steps: Sequence[float],
        backward_ratios: Sequence[float],
        cache_hits: Sequence[float],
        parameter_bytes: float,
        peak_activation_bytes: float,
        max_reuse: int,
        parameter_reads: Sequence[float],
        weight_scale: float,
        activation_scale: float,
    ) -> None: ...

class Estimate:
    work: Final[float]
    fused_bytes: Final[float]
    unfused_bytes: Final[float]
    minimum_io: Final[float]
    repeated_bytes: Final[float]
    intensity: Final[float]
    compute: Final[float]
    memory: Final[float]
    serial: Final[float]
    forward: Final[float]
    train: Final[float]
    floor: Final[float]
    unfused: Final[float]
    eager: Final[float]
    cached_forward: Final[float]
    cached_floor: Final[float]
    working_set: Final[float]
    resident: Final[bool]
    binding: Final[str]
    scaled_costs: Final[list[tuple[float, float]]]

def evaluate(trace: Trace, machine: Machine, policy: Policy) -> Estimate: ...
def evaluate_phase(
    costs: Sequence[tuple[float, float]],
    machine: Machine,
    policy: Policy,
    minimum_io: float,
    parameters: float,
    input_output: float,
) -> Estimate: ...
