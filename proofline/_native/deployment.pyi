from collections.abc import Sequence
from enum import Enum

from . import inference

class Scenario:
    def __init__(
        self,
        prompt: int,
        generated: int,
        prefix_hit: float,
        ttft_ms: float,
        tpot_ms: float,
        routing: inference.Routing,
    ) -> None: ...
    prompt: int
    generated: int
    prefix_hit: float
    ttft_ms: float
    tpot_ms: float

class Policy:
    def __init__(
        self,
        tp_degrees: Sequence[int],
        batch_growth: float,
        frontier_steps: int,
        prefix_hit_cap: float,
        kv_pool_util: float,
        min_link_gbs: float,
        fallback_link_gbs: float,
        fast_link_gbs: float,
        fast_collective_us: float,
        slow_collective_us: float,
        pd_min_speedup: float,
        chunked_prefill: bool,
        allow_pd_disagg: bool,
    ) -> None: ...

class Offer:
    def __init__(
        self,
        machine: inference.Machine,
        precision: inference.Precision,
        devices: int,
        usable_bytes: float,
        link_gbs: float,
        hourly_usd: float,
    ) -> None: ...
    devices: int
    machine: inference.Machine
    precision: inference.Precision
    usable_bytes: float

class Rate:
    tokens_per_second: float
    usd_per_million: float

class Batch:
    latency: inference.BatchPoint
    meets_slo: bool
    output: Rate
    total: Rate

class Split:
    degree: int
    prefill_replicas: int
    decode_replicas: int
    decode: inference.BatchPoint
    output: Rate

class Mode(Enum):
    infeasible = ...
    prefill_only = ...
    colocated = ...
    pd_disaggregated = ...

class Outcome:
    degree: int
    replicas: int
    max_batch: int
    fits_vram: bool
    mode: Mode
    objective: Rate
    colocated: Batch | None
    disaggregated: Split | None
    grid: list[Batch]
    weights_bytes: float
    cache_bytes: float
    fleet_hourly_usd: float
    meets_slo: bool

class Comparison:
    offer: int
    outcome: Outcome

class Recommendation:
    primary: Outcome
    sweep: list[Outcome]
    economics: list[Comparison]
    evaluate_expert_offload: bool

class Study:
    def __init__(
        self,
        model: inference.Architecture,
        costs: inference.Coefficients,
        scenario: Scenario,
        policy: Policy,
    ) -> None: ...
    def assess(self, offer: Offer) -> Outcome: ...
    def sweep(self, precisions: Sequence[Offer]) -> list[Outcome]: ...
    def compare(self, offers: Sequence[Offer]) -> list[Comparison]: ...
    def fit(
        self, primary: Offer, precisions: Sequence[Offer], comparisons: Sequence[Offer]
    ) -> Recommendation: ...
