"""Small, immutable CPU calibration and analytical probe policies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from proofline._utils import strict_float, strict_int
from proofline.config import Catalog
from proofline.evidence.formats import ALIASES


@dataclass(frozen=True, slots=True)
class Limits:
    matrix_m: int
    matrix_n: int
    matrix_k: int
    conv_channels: int
    conv_height: int
    conv_width: int
    conv_kernel: int
    query_length: int
    kv_length: int
    head_dim: int
    reduction_rows: int
    reduction_width: int


@dataclass(frozen=True, slots=True)
class Sampling:
    minimum_sigma: float
    outlier_threshold: float
    outlier_min_channels: int
    outlier_stride: int
    hadamard_block: int
    accumulation_chunk: int
    scale_floor: float
    fp16_scale_floor: float
    norm_epsilon: float
    relative_floor: float
    relative_rms_fraction: float
    sfu_error_units: float


@dataclass(frozen=True, slots=True)
class Calibration:
    minimum_sensitivity: float
    maximum_sensitivity: float
    minimum_bound: float
    invalid_bound: float
    e4m3_block: int
    small_block: int
    global_scale_limit: float
    accumulator_crest_limit: float
    accumulator_headroom: float
    accumulator_worst_case_from: float
    softmax_mean: float
    normalized_weight_floor: float
    unstable_error: float
    rank_min: float
    rank_max: float
    envelope_min: float
    envelope_max: float
    envelope_scale: float


@dataclass(frozen=True, slots=True)
class ProbeFormats:
    bound_proxies: Mapping[str, str]
    quantized_operands: tuple[str, ...]
    integral_maxima: Mapping[str, int]
    e2m1_levels: tuple[float, ...]
    mxfp6_max: float
    mxfp6_fraction_bits: int
    mxfp6_min_exp: int


Policy = Limits | Sampling | Calibration | ProbeFormats


def _decode(name: str, row: Mapping[str, Any]) -> Policy:
    if name == "limits":
        for key, value in row.items():
            strict_int(value, key, min_val=1)
        return Limits(**row)
    if name == "sampling":
        for key, value in row.items():
            if key in {"outlier_stride", "outlier_min_channels", "hadamard_block", "accumulation_chunk"}:
                strict_int(value, key, min_val=1)
            else:
                strict_float(
                    value,
                    key,
                    min_val=0,
                    exclusive_min=key not in {"relative_rms_fraction", "sfu_error_units"},
                )
        block: int = row["hadamard_block"]
        if block & (block - 1):
            raise ValueError("hadamard_block must be a power of two")
        return Sampling(**row)
    if name == "calibration":
        for key, value in row.items():
            if key in {"e4m3_block", "small_block"}:
                strict_int(value, key, min_val=1)
            elif key in {"rank_min", "rank_max", "softmax_mean", "accumulator_headroom"}:
                strict_float(value, key, min_val=0, max_val=1)
            else:
                strict_float(value, key, min_val=0)
        for low, high in (
            ("minimum_sensitivity", "maximum_sensitivity"),
            ("rank_min", "rank_max"),
            ("envelope_min", "envelope_max"),
            ("minimum_bound", "invalid_bound"),
        ):
            if row[low] > row[high]:
                raise ValueError(f"{low} must be <= {high}")
        return Calibration(**row)
    if name == "formats":
        formats: ProbeFormats = ProbeFormats(**row)
        if not isinstance(formats.bound_proxies, Mapping) or not isinstance(
            formats.integral_maxima, Mapping
        ):
            raise ValueError("bound_proxies and integral_maxima must be mappings")
        for fmt, target in formats.bound_proxies.items():
            if not isinstance(target, str) or target not in ALIASES:
                raise ValueError(f"Unknown binary bounds proxy {target!r} for {fmt}")
        for fmt, maximum in formats.integral_maxima.items():
            strict_int(maximum, fmt, min_val=1)
        if not isinstance(formats.quantized_operands, tuple) or not all(
            isinstance(operand, str) and operand for operand in formats.quantized_operands
        ):
            raise ValueError("quantized_operands must be an array of names")
        levels: tuple[float, ...] = formats.e2m1_levels
        if not isinstance(levels, tuple) or len(levels) < 2:
            raise ValueError("e2m1_levels must contain at least two levels")
        for level in levels:
            strict_float(level, "e2m1_levels", min_val=0)
        if levels[0] != 0 or any(lo >= hi for lo, hi in zip(levels, levels[1:])):
            raise ValueError("e2m1_levels must begin at zero and increase strictly")
        strict_float(formats.mxfp6_max, "mxfp6_max", exclusive_min=0.0)
        strict_int(formats.mxfp6_fraction_bits, "mxfp6_fraction_bits", min_val=0)
        strict_int(formats.mxfp6_min_exp, "mxfp6_min_exp")
        return formats
    raise ValueError(f"Unknown precision probe section {name!r}")


PROBES: Catalog[Policy] = Catalog("precision_probes", _decode)


def limits() -> Limits:
    return cast(Limits, PROBES["limits"])


def sampling() -> Sampling:
    return cast(Sampling, PROBES["sampling"])


def calibration() -> Calibration:
    return cast(Calibration, PROBES["calibration"])


def probe_formats() -> ProbeFormats:
    return cast(ProbeFormats, PROBES["formats"])
