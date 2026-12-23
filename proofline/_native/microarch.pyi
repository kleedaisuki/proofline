from typing import TypeAlias

StageRow: TypeAlias = tuple[
    float, float, float, float, float, float, float, float, float, float, bool, bool
]

class Machine:
    def __init__(
        self,
        *,
        tensor_rate: float,
        alu_rate: float,
        sfu_rate: float,
        bandwidth: float,
        l2_bandwidth: float,
        spill_bandwidth: float,
        fabric_bandwidth: float,
        usable_bytes: float,
        l2_bytes: float,
        on_chip_bytes: float,
        sms: float,
        cluster_size: float,
        array_width: float,
        launch_us: float,
        grid_sync_us: float,
        cluster_sync_us: float,
    ) -> None: ...

class Scenario:
    def __init__(
        self,
        *,
        traffic: float,
        serial_steps: float,
        params: float,
        inputs: float,
        outputs: float,
        cache: float,
        work_scale: float,
        sync_scale: float,
        param_copies: float,
        spill_transfers: float,
        tile_side: float,
        split_depth: float,
        split_occupancy: float,
    ) -> None: ...

class Estimate:
    @property
    def tensor(self) -> float: ...
    @property
    def alu(self) -> float: ...
    @property
    def sfu(self) -> float: ...
    @property
    def wave_us(self) -> float: ...
    @property
    def tensor_us(self) -> float: ...
    @property
    def alu_us(self) -> float: ...
    @property
    def sfu_us(self) -> float: ...
    @property
    def memory_us(self) -> float: ...
    @property
    def l2_us(self) -> float: ...
    @property
    def serial_us(self) -> float: ...
    @property
    def sync_us(self) -> float: ...
    @property
    def spill_us(self) -> float: ...
    @property
    def fabric_us(self) -> float: ...
    @property
    def wave_efficiency(self) -> float: ...
    @property
    def cluster_capacity(self) -> float: ...
    @property
    def total_params(self) -> float: ...
    @property
    def working_set(self) -> float: ...
    @property
    def required(self) -> float: ...
    @property
    def spill(self) -> float: ...
    @property
    def chips(self) -> float: ...
    @property
    def grid_syncs(self) -> int: ...
    @property
    def cluster_syncs(self) -> int: ...
    @property
    def l2_resident(self) -> bool: ...

class Plan:
    def __init__(self, stages: list[StageRow]) -> None: ...
    def evaluate(self, machine: Machine, scenario: Scenario) -> Estimate: ...
