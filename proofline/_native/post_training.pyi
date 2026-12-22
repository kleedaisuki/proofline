from . import inference

class Policy:
    def __init__(
        self,
        quantized_threshold: float,
        fallback_fraction: float,
        remat_fraction: float,
        remat_streams: float,
        scratch_streams: float,
        saved_streams: float,
        full_update_ratio: float,
        rollout_threshold_pct: float,
    ) -> None: ...

class Adapter:
    def __init__(
        self,
        rank: int,
        target_modules: int,
        accumulation: int,
        base_bytes: float,
        activation_bytes: float,
        checkpointing: bool,
    ) -> None: ...

class Device:
    def __init__(
        self,
        matrix_rate: float,
        bandwidth: float,
        launch_seconds: float,
        usable_bytes: float,
    ) -> None: ...

class Module:
    def __init__(
        self,
        parameters: float,
        linear_widths: float,
        forward_work: float,
        forward_traffic: float,
        saved: float,
        stages: float,
    ) -> None: ...

class AdapterEstimate:
    @property
    def quantized(self) -> bool: ...
    @property
    def fits(self) -> bool: ...
    @property
    def parameters(self) -> float: ...
    @property
    def trainable(self) -> float: ...
    @property
    def frozen_bytes(self) -> float: ...
    @property
    def adapter_bytes(self) -> float: ...
    @property
    def activation_bytes(self) -> float: ...
    @property
    def total_bytes(self) -> float: ...
    @property
    def full_bytes(self) -> float: ...
    @property
    def step_seconds(self) -> float: ...
    @property
    def binding(self) -> str: ...

class Group:
    def __init__(
        self, prompts: int, size: int, resident_reference: bool, update: Adapter
    ) -> None: ...

class GroupEstimate:
    @property
    def sequences(self) -> int: ...
    @property
    def rollout_ms(self) -> float: ...
    @property
    def reference_ms(self) -> float: ...
    @property
    def policy_ms(self) -> float: ...
    @property
    def peak_gib(self) -> float: ...
    @property
    def rollout_share(self) -> float: ...
    @property
    def rollout_limited(self) -> bool: ...
    @property
    def fits(self) -> bool: ...

class Diffusion:
    def __init__(
        self,
        stage_us: float,
        floor_us: float,
        decoder_us: float,
        work_gflop: float,
        traffic_mb: float,
    ) -> None: ...

class GenerationEstimate:
    @property
    def multiplier(self) -> int: ...
    @property
    def step_ms(self) -> float: ...
    @property
    def denoise_ms(self) -> float: ...
    @property
    def floor_ms(self) -> float: ...
    @property
    def decoder_ms(self) -> float: ...
    @property
    def work_tflop(self) -> float: ...
    @property
    def traffic_gb(self) -> float: ...

def lora(
    base: inference.Architecture | Module,
    policy: Policy,
    adapter: Adapter,
    device: Device,
    batch: int,
    sequence: int,
) -> AdapterEstimate: ...
def grpo(
    rollout: inference.Plan,
    ref_machine: inference.Machine,
    ref_precision: inference.Precision,
    device: Device,
    policy: Policy,
    group: Group,
) -> GroupEstimate: ...
def diffusion(model: Diffusion, steps: int, guidance: float) -> GenerationEstimate: ...
