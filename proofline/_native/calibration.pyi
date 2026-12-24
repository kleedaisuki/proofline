from enum import Enum
from typing import Sequence

class Fit:
    @property
    def scale(self) -> float: ...
    @property
    def offset(self) -> float: ...
    @property
    def train_mape(self) -> float: ...
    @property
    def loo_mape(self) -> float: ...

class Scores:
    @property
    def raw_mape(self) -> float: ...
    @property
    def median(self) -> Fit: ...
    @property
    def affine(self) -> Fit: ...

class LaunchRegime(Enum):
    GraphReplay = ...
    EagerHost = ...
    EagerTritonPython = ...

class DecisionAction(Enum):
    Accept = ...
    ProbeRecommended = ...
    Reject = ...

class StepDemand:
    t_compute_us: float
    tier_t_us: list[float]
    t_span_us: float
    t_reduction_us: float
    launches: float
    launch_base_us: float
    triton_wrapper_us: float
    regime: LaunchRegime
    def __init__(
        self,
        t_compute_us: float = 0.0,
        tier_t_us: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
        t_span_us: float = 0.0,
        t_reduction_us: float = 0.0,
        launches: float = 1.0,
        launch_base_us: float = 1.0,
        triton_wrapper_us: float = 0.0,
        regime: LaunchRegime = LaunchRegime.GraphReplay,
    ) -> None: ...

class ProgramDemand:
    group_id: str
    steps: list[StepDemand]
    def __init__(
        self,
        group_id: str = "",
        steps: Sequence[StepDemand] = (),
    ) -> None: ...

class FitOptions:
    reg_lambda: float
    p_cm: float
    p_mem: float
    theta_min: float
    theta_max: float
    span_min: float
    span_max: float
    max_iterations: int
    tolerance: float
    paired_corr_scale: float
    def __init__(
        self,
        reg_lambda: float = 0.03,
        p_cm: float = 2.0,
        p_mem: float = 8.0,
        theta_min: float = -1.5,
        theta_max: float = 1.5,
        span_min: float = -2.5,
        span_max: float = 1.5,
        max_iterations: int = 80,
        tolerance: float = 1e-7,
        paired_corr_scale: float = 1.1,
    ) -> None: ...

class CalibratedProfile:
    theta: list[float]
    cov: list[float]
    p_cm: float
    p_mem: float
    sigma_res: float
    paired_corr_scale: float
    reg_lambda: float
    n_samples: int
    n_groups: int
    train_mape_pct: float
    group_loo_mape_pct: float
    converged: bool
    iterations: int
    def __init__(self) -> None: ...

class Prediction:
    @property
    def us(self) -> float: ...
    @property
    def log_sigma(self) -> float: ...
    @property
    def log_grad(self) -> list[float]: ...

class Comparison:
    @property
    def pred_speedup(self) -> float: ...
    @property
    def log_margin(self) -> float: ...
    @property
    def paired_log_sigma(self) -> float: ...
    @property
    def effective_min_gain(self) -> float: ...
    @property
    def action(self) -> DecisionAction: ...

def cross_validate(
    samples: Sequence[tuple[float, float]], scale_min: float, scale_max: float,
    affine_min: float, affine_max: float,
) -> Scores: ...
def classify(points: Sequence[tuple[int, float, float | None]]) -> tuple[list[int], list[int]]: ...
def predict(model: CalibratedProfile, program: ProgramDemand) -> Prediction: ...
def compare(
    model: CalibratedProfile,
    reference: ProgramDemand,
    candidate: ProgramDemand,
    z_threshold: float = 1.0,
) -> Comparison: ...
def fit_log_map(
    programs: Sequence[ProgramDemand],
    observed_us: Sequence[float],
    options: FitOptions = ...,
) -> CalibratedProfile: ...
def group_loo_mape(
    programs: Sequence[ProgramDemand],
    observed_us: Sequence[float],
    options: FitOptions = ...,
) -> float: ...
