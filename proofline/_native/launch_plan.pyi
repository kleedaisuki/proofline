from proofline._native import deployment, inference, model_shape, routing
from proofline.serving.routing import _GGUFLayout

class OffloadPolicy:
    def __init__(
        self,
        link_element_bytes: float,
        table_sync_rows: float,
        ssm_state_bytes: float,
        compressed_kv_stride: int,
    ) -> None: ...

class ExpertTiers:
    def __init__(
        self, model: routing.Footprint, cache: routing.Cache, tiers: routing.Tiers, /
    ) -> None: ...
    layers: int
    experts: int
    top_k: int
    verified: int
    expert_pool: float
    host_table: float
    def place(self) -> routing.Placement: ...

def expert_tiers(
    shape: model_shape.ModelShape,
    precision: inference.Precision,
    tiers: routing.Tiers,
    policy: OffloadPolicy,
    prompt: int,
    generated: int,
    batch: int = 1,
    spec_tokens: int = 0,
) -> ExpertTiers: ...
def stored_tiers(
    header: _GGUFLayout,
    tiers: routing.Tiers,
    policy: OffloadPolicy,
    prompt: int,
    generated: int,
    batch: int,
    spec_tokens: int,
    /,
) -> ExpertTiers: ...

class LaunchPolicy:
    def __init__(
        self,
        max_fallback_seqs: int,
        max_parallel: int,
        minimum_weights_bytes: float,
        usable_bytes: float,
    ) -> None: ...

class LaunchTarget:
    def __init__(
        self,
        devices: int,
        layers: int,
        prompt: int,
        generated: int,
        moe: bool,
        tp: int = 0,
        pp: int = 0,
        dp: int = 0,
        ep: int = 0,
    ) -> None: ...

class OffloadAssessment:
    @property
    def supports_pinning(self) -> bool: ...
    def __init__(self, fits: bool, host_layers: int) -> None: ...

class LaunchSizing:
    def __init__(
        self,
        degree: int,
        replicas: int,
        max_batch: int,
        batch: int,
        fits_vram: bool,
        evaluate_expert_offload: bool,
        weights_bytes: float,
        prior: OffloadAssessment | None = None,
    ) -> None: ...
    evaluate_expert_offload: bool

def launch_sizing(study: deployment.Recommendation, /) -> LaunchSizing: ...

class LaunchPlan:
    tp: int
    pp: int
    dp: int
    ep: int
    context: int
    batch: int
    parallel: int
    gpu_layers: int
    expert_parallel: int
    fits: bool
    pinned: bool
    offload: routing.Placement | None

def plan_launch(
    target: LaunchTarget,
    policy: LaunchPolicy,
    sizing: LaunchSizing,
    tiers: ExpertTiers | None = None,
) -> LaunchPlan: ...
