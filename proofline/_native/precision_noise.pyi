from collections.abc import Sequence

from .expression import Expression

class NoisePolicy:
    def __init__(
        self,
        reduction: float,
        accumulation_tile: float,
        outlier_ratio: float,
        crest: float,
        tensor_penalty: float,
        block_penalty: float,
        svd_tail_scale: float,
        svd_decay: float,
        envelope_min: float,
        envelope_max: float,
        envelope_scale: float,
    ) -> None: ...

class RecipeNoise:
    def __init__(
        self,
        weight: tuple[float, bool],
        activation: tuple[float, bool],
        block_size: float,
        scale_multiplier: float,
        rotate: bool,
        accumulator_roundoff: float,
        special_roundoff: float,
        kv_only: bool,
        amplification: float,
        sparse_rms: float,
        retained_rank_ratio: float | None,
        rounding_bound: float | None,
    ) -> None: ...

class ErrorEstimate:
    rms: float
    envelope: float

def estimate_noise(
    policy: NoisePolicy, variance: Expression, recipes: Sequence[RecipeNoise]
) -> list[ErrorEstimate]: ...
