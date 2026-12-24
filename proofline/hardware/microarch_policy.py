"""Editable assumptions for stage fusion and the microarchitecture model."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any

from proofline.config import Catalog, ConfigError, settings

Mix = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class MicroarchPolicy:
    comparison: tuple[str, ...]
    fp16_fallback_arches: frozenset[str]
    fp8_formats: frozenset[str]
    fp4_formats: frozenset[str]
    unified_spill_gbs: float
    usable_fraction: float
    training_work: float
    training_param_copies: float
    training_syncs: float
    training_spill_transfers: float
    tile_memory_floor: float
    tile_buffers: float
    tile_side_min: float
    tile_side_max: float
    split_depth: float
    split_occupancy: float
    wave_advice: float
    sfu_advice: float
    barriers: frozenset[str]
    local_reductions: frozenset[str]
    local_output_fraction: float
    pointwise: frozenset[str]
    nonlinear: frozenset[str]
    pure_sfu: frozenset[str]
    mixed_sfu: frozenset[str]
    kind_mix: Mapping[str, Mix]
    mix: Mapping[str, Mix]
    attention_softmax_cap: float
    attention_softmax_flops: float
    sfu_alu_emulation_cost: float = 6.0

    def tile_side(self, on_chip_bytes: float, element_bytes: int) -> float:
        from proofline._native import silicon

        return silicon.Policy(self).tile_side(on_chip_bytes, element_bytes)


def _number(key: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{key} must be finite and nonnegative")
    return float(value)


def _mixes(key: str, rows: Mapping[str, Any]) -> Mapping[str, Mix]:
    result: dict[str, Mix] = {}
    if not isinstance(rows, Mapping):
        raise TypeError(f"{key} must map classification names to [tensor, ALU, SFU] fractions")
    if key == "mix":
        required: set[str] = {
            "softmax",
            "norm",
            "attention",
            "complex_sfu",
            "mixed_sfu",
        }
        if required != rows.keys():
            raise ValueError(f"{key}: expected {sorted(required)}; use kind_mix for new stages")
    for kind, values in rows.items():
        if not isinstance(values, (tuple, list)) or len(values) != 3:
            raise ValueError(f"{key}.{kind} requires [tensor, ALU, SFU] fractions")
        a, b, c = (_number(f"{key}.{kind}", item) for item in values)
        if not math.isclose(a + b + c, 1):
            raise ValueError(f"{key}.{kind} fractions must sum to 1")
        result[kind] = a, b, c
    return MappingProxyType(result)


def _decode(name: str, row: Mapping[str, Any]) -> MicroarchPolicy:
    all_fields: set[str] = {field.name for field in fields(MicroarchPolicy)}
    optional: set[str] = {"sfu_alu_emulation_cost"}
    missing: set[str] = (all_fields - optional) - row.keys()
    unknown: set[str] = row.keys() - all_fields
    if missing or unknown:
        raise ValueError(
            f"microarch.{name}: missing or unknown fields: {sorted(missing | unknown)}"
        )
    selections: set[str] = {
        "comparison",
        "fp16_fallback_arches",
        "fp8_formats",
        "fp4_formats",
        "barriers",
        "local_reductions",
        "pointwise",
        "nonlinear",
        "pure_sfu",
        "mixed_sfu",
    }
    positive: set[str] = {
        "tile_memory_floor",
        "tile_buffers",
        "tile_side_min",
        "tile_side_max",
        "split_depth",
        "unified_spill_gbs",
        "usable_fraction",
        "training_work",
        "training_param_copies",
    }
    fractions: set[str] = {
        "split_occupancy",
        "wave_advice",
        "sfu_advice",
        "usable_fraction",
        "attention_softmax_cap",
    }
    values: dict[str, Any] = {}
    for key, raw in row.items():
        if key in ("mix", "kind_mix"):
            values[key] = _mixes(key, raw)
        elif key in selections:
            if not isinstance(raw, (tuple, list)) or not all(isinstance(s, str) and s for s in raw):
                raise ValueError(f"{key} must be an array of nonempty strings")
            values[key] = tuple(raw) if key == "comparison" else frozenset(raw)
        else:
            value: float = _number(key, raw)
            if key in positive and value <= 0:
                raise ValueError(f"{key} must be positive")
            if key in fractions and value > 1:
                raise ValueError(f"{key} must be a fraction in [0, 1]")
            values[key] = value
    if values["tile_side_min"] > values["tile_side_max"]:
        raise ValueError("tile_side_min must be at most tile_side_max")
    return MicroarchPolicy(**values)


POLICIES: Catalog[MicroarchPolicy] = Catalog("microarch", _decode)


def current_policy() -> MicroarchPolicy:
    key: str = settings("microarch")["policy"]
    try:
        return POLICIES[key]
    except KeyError as exc:
        raise ConfigError(f"defaults.microarch.policy: unknown policy {key!r}") from exc


def validate_catalogs() -> None:
    from proofline.hardware.devices import parse_device_spec

    current_policy()
    for key, policy in POLICIES.items():
        for spec in policy.comparison:
            try:
                _, count = parse_device_spec(spec)
            except (KeyError, OSError, ValueError) as exc:
                raise ConfigError(f"microarch.{key}.comparison: {spec!r}: {exc}") from exc
            if count != 1:
                raise ConfigError(f"microarch.{key}.comparison: expected one accelerator per entry")
