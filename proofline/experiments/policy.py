"""Scoped measurement defaults shared by benchmark and error localization."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum, auto
from functools import lru_cache
from typing import Any

from proofline.config import Catalog, load_config, settings


class _Default(Enum):
    """Resolve at invocation time while preserving explicit None as invalid input."""

    CURRENT = auto()


_DEFAULT: _Default = _Default.CURRENT


def _decode_tolerances(key: str, values: Mapping[str, Any]) -> tuple[float, float]:
    if values.keys() != {"atol", "rtol"}:
        raise ValueError(f"{key} requires exactly rtol and atol")
    for field, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key}.{field} needs a number, got {value!r}")
        if value < 0 or not math.isfinite(value):
            raise ValueError(f"{key}.{field} needs a finite nonnegative number, got {value!r}")
    return float(values["rtol"]), float(values["atol"])


tolerances: Catalog[tuple[float, float]] = Catalog("tolerances", _decode_tolerances)


DEFAULT_HISTORY_BYTES: int = load_config(discover=False).settings("bench")["history_bytes"]


def history_budget_bytes() -> int:
    # Preserve the old process-wide override used by existing benchmark integrations.
    # Scoped settings remain independent whenever the caller leaves that hook alone.
    from proofline.experiments import bench

    override: int = bench._HISTORY_STRONG_BUDGET_BYTES
    if override != DEFAULT_HISTORY_BYTES:
        return override
    return _configured_budget()


def _configured_budget() -> int:
    budget: int = settings("bench")["history_bytes"]
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError("defaults.bench.history_bytes must be a nonnegative integer")
    return budget


@dataclass(frozen=True, slots=True)
class MeasurementPolicy:
    """Thresholds for cache perturbation and detecting asynchronous work."""

    cache_floor_mib: int
    cache_cap_mib: int
    cache_multiplier: float
    free_memory_fraction: float
    foreign_device_drain_us: float
    host_cuda_drain_us: float
    stream_drain_us: float
    stream_drain_fraction: float
    severe_drain_us: float
    severe_drain_fraction: float
    shared_gpu_allowed_hits: int

    def __post_init__(self) -> None:
        for field in fields(self):
            value: Any = getattr(self, field.name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{field.name} needs a nonnegative finite number")
        for key in ("cache_floor_mib", "cache_cap_mib", "shared_gpu_allowed_hits"):
            if type(getattr(self, key)) is not int:
                raise ValueError(f"{key} must be an integer")
        if self.cache_cap_mib < self.cache_floor_mib:
            raise ValueError("cache_cap_mib must cover cache_floor_mib")
        if self.free_memory_fraction > 1:
            raise ValueError("free_memory_fraction must be at most one")

    def desired_cache_bytes(self, cache_bytes: int | None, requested_mib: float | None) -> int:
        mib: int = 1024**2
        if requested_mib is not None:
            return int(min(requested_mib, self.cache_cap_mib) * mib)
        floor: int = self.cache_floor_mib * mib
        scaled: float = self.cache_multiplier * (cache_bytes or floor)
        return int(min(max(floor, scaled), self.cache_cap_mib * mib))

    def classify_drain(self, elapsed_us: float, drain_us: float) -> tuple[bool, bool]:
        duration: float = max(elapsed_us, 1.0)
        hit: bool = drain_us > max(self.stream_drain_us, duration * self.stream_drain_fraction)
        severe: bool = hit and drain_us > max(self.severe_drain_us, duration * self.severe_drain_fraction)
        return hit, severe


def _measurement(key: str, values: Mapping[str, Any]) -> MeasurementPolicy:
    return MeasurementPolicy(**values)


measurements: Catalog[MeasurementPolicy] = Catalog("measurements", _measurement)


@lru_cache(maxsize=1)
def _legacy_measurement() -> MeasurementPolicy:
    return MeasurementPolicy(**load_config(discover=False).catalog("measurements")["paired"])


def report_policy(environment: Mapping[str, Any]) -> MeasurementPolicy:
    """Use the embedded policy when available; v2 reports predate local overrides."""
    if "measurement_policy" not in environment:
        return _legacy_measurement()
    return MeasurementPolicy(**environment["measurement_policy"])


def parity_chunk_elements() -> int:
    size: int = settings("bench")["parity_chunk_elements"]
    if type(size) is not int or size < 1:
        raise ValueError("defaults.bench.parity_chunk_elements must be a positive integer")
    return size


def validate_catalogs() -> None:
    parity_chunk_elements()
    _configured_budget()


@dataclass(frozen=True, slots=True)
class DeviceNames:
    ignored: frozenset[str]
    annotations: re.Pattern[str]
    prefix: re.Pattern[str]
    suffix: re.Pattern[str]
    models: frozenset[str]
    model_pattern: re.Pattern[str]
    families: tuple[tuple[str, re.Pattern[str]], ...]


def _device_names(key: str, row: Mapping[str, Any]) -> DeviceNames:
    def tokens(field: str) -> frozenset[str]:
        values: Any = row.get(field)
        if not isinstance(values, tuple) or not all(
            isinstance(t, str) and t.strip() and len(t.split()) == 1 for t in values
        ):
            raise ValueError(f"{field} must be a sequence of tokens")
        return frozenset(t.lower() for t in values)

    def options(field: str) -> str:
        # Empty sets deliberately match no text.
        return "|".join(re.escape(t) for t in sorted(tokens(field))) or "(?!)"

    fields_seen: set[str] = {
        "ignored",
        "annotations",
        "joined_prefixes",
        "joined_suffixes",
        "models",
        "extra_models",
        "model_pattern",
        "families",
    }
    if row.keys() != fields_seen:
        raise ValueError(f"unexpected or missing fields in {key}: {sorted(row.keys() ^ fields_seen)}")
    if not isinstance(row["families"], Mapping):
        raise ValueError("families must map model family tokens to patterns")
    try:
        return DeviceNames(
            ignored=tokens("ignored"),
            annotations=re.compile(r"\(\s*(?:" + options("annotations") + r")\s*\)"),
            prefix=re.compile(r"(" + options("joined_prefixes") + r")(\d+)([a-z]*)"),
            suffix=re.compile(r"(\d{3,4})(" + options("joined_suffixes") + r")"),
            models=tokens("models") | tokens("extra_models"),
            model_pattern=re.compile(row["model_pattern"]),
            families=tuple((name.lower(), re.compile(pattern)) for name, pattern in row["families"].items()),
        )
    except re.error as exc:
        raise ValueError(f"invalid model name pattern: {exc}") from exc


DEVICE_NAMES: Catalog[DeviceNames] = Catalog("measurement_devices", _device_names)
