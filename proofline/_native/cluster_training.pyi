from proofline._native.fleet import Device, Model, Network, Step
from proofline.fleet.cluster_training import Layout, Run
from proofline.fleet.profiles import (
    ClusterReliabilitySpec,
    ClusterStorageSpec,
    Roi,
    Search,
    Training,
)

class Estimate:
    @property
    def layout(self) -> tuple[int, int, int, int, int, int, str, bool, bool]: ...
    @property
    def step(self) -> Step: ...
    @property
    def fits(self) -> bool: ...
    @property
    def days(self) -> float: ...
    @property
    def hourly(self) -> float: ...
    @property
    def cost(self) -> float: ...
    @property
    def breakdown(self) -> list[float]: ...
    @property
    def dominant(self) -> int: ...

class Impact:
    @property
    def lever(self) -> str: ...
    @property
    def gain(self) -> float: ...
    @property
    def mfu(self) -> float: ...
    @property
    def saved(self) -> float: ...
    @property
    def fits(self) -> bool: ...

class Ranking:
    @property
    def evaluated(self) -> int: ...
    @property
    def fitting(self) -> int: ...
    @property
    def top(self) -> list[Estimate]: ...
    @property
    def impacts(self) -> list[Impact]: ...

class Study:
    def __init__(
        self,
        model: Model,
        device: Device,
        network: Network,
        run: Run,
        policy: Training,
        reliability: ClusterReliabilitySpec,
        storage: ClusterStorageSpec,
        hourly: float,
        /,
    ) -> None: ...
    def analyze(
        self, layout: Layout, roi: Roi | None, /
    ) -> tuple[Estimate, list[Impact]]: ...
    def recommend(self, axes: Search, limit: int, roi: Roi, /) -> Ranking: ...
