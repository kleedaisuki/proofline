from collections.abc import Sequence
from typing import Literal

from .calibration import Fit

class ResidualModel:
    @property
    def mode(self) -> Literal["identity", "median_scale", "affine"]: ...
    @property
    def fit(self) -> Fit: ...
    @property
    def raw_mape(self) -> float: ...
    @property
    def sample_count(self) -> int: ...
    @property
    def predicted_range_us(self) -> tuple[float, float] | None: ...
    def predict_us(self, raw_us: float) -> float: ...

def fit_residual(
    samples: Sequence[tuple[float, float]],
    scale_min: float,
    scale_max: float,
    affine_min: float,
    affine_max: float,
    min_fit_gain_pct: float,
    min_loo_gain_pct: float,
) -> ResidualModel: ...
