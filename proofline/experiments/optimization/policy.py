"""Portable fitting policies. Session state stores resolved values rather than catalog names."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Mapping, TypeVar

from proofline.config import Catalog, effective_settings, settings


@dataclass(frozen=True)
class ResidualPolicy:
    scale_min: float
    scale_max: float
    affine_min: float
    affine_max: float
    min_fit_gain_pct: float
    min_loo_gain_pct: float

    def __post_init__(self) -> None:
        for field in fields(self):
            value: float = getattr(self, field.name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{field.name} must be finite and nonnegative")
        if not 0 < self.scale_min <= self.scale_max:
            raise ValueError("expected 0 < scale_min <= scale_max")
        if self.affine_min >= self.affine_max:
            raise ValueError("expected affine_min < affine_max")


def _decode(_key: str, values: Mapping[str, Any]) -> ResidualPolicy:
    return ResidualPolicy(**values)


RESIDUALS: Catalog[ResidualPolicy] = Catalog("residuals", _decode)


T = TypeVar("T")


def option(key: str, value: T | None) -> T:
    """Explicit call options win over autoloop options, then analysis defaults."""
    if value is not None:
        return value
    return effective_settings("autoloop")[key]


def validate_catalogs() -> None:
    """Check semantic domains for the optimization-specific policy sections."""
    match: Mapping[str, Any] = settings("workload_match")
    if any(v < 0 for v in match.values()) or match["min_ratio"] > match["max_ratio"]:
        raise ValueError("defaults.workload_match expects nonnegative, ordered ratios")
    gaps: Mapping[str, Any] = settings("gap_attribution")
    for key, value in gaps.items():
        if key == "signal_limit":
            if value < 0:
                raise ValueError("defaults.gap_attribution.signal_limit must be nonnegative")
        elif not 0 <= value <= (100 if key.endswith("_pct") else 1):
            raise ValueError(f"defaults.gap_attribution.{key}: invalid share")
    tiles: Mapping[str, Any] = settings("optimization_tiles")
    for key, value in tiles.items():
        if (
            value < 0
            or value == 0
            and key
            not in ("base_registers", "registers_per_stage", "register_stage_cap", "wave_floor")
        ):
            raise ValueError(f"defaults.optimization_tiles.{key}: invalid count")
        if (key.startswith("BLOCK_") or key == "num_warps") and value & (value - 1):
            raise ValueError(f"defaults.optimization_tiles.{key}: expected a power of two")
    if tiles["wave_floor"] > 1:
        raise ValueError("defaults.optimization_tiles.wave_floor must be at most one")
    for kind, dims in settings("optimization_shapes").items():
        for key, value in dims.items():
            if type(value) in (int, float) and value <= 0:
                raise ValueError(
                    f"defaults.optimization_shapes.{kind}.{key}: expected positive value"
                )
