"""Editable sampling and reporting choices, shared by live and offline measurements."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, TypeAlias

from proofline.config import Catalog, load_config


def _integer(value: Any, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class TimelinePolicy:
    top_kernels: int
    projection_min_bytes: int
    gpu_categories: tuple[str, ...]
    copy_categories: tuple[str, ...]
    copy_name_pattern: str
    host_categories: tuple[str, ...]
    step_categories: tuple[str, ...]
    step_prefix: str
    stream_marker: str
    copy_label: re.Pattern[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _integer(self.top_kernels, "top_kernels")
        _integer(self.projection_min_bytes, "projection_min_bytes")
        for key in (
            "gpu_categories",
            "copy_categories",
            "host_categories",
            "step_categories",
        ):
            categories: Any = getattr(self, key)
            if not isinstance(categories, tuple) or not all(
                isinstance(s, str) for s in categories
            ):
                raise ValueError(f"{key} must be a sequence of category names")
            object.__setattr__(self, key, tuple(s.lower() for s in categories))
        if not isinstance(self.step_prefix, str) or not self.step_prefix:
            raise ValueError("step_prefix must be a non-empty string")
        if not isinstance(self.stream_marker, str):
            raise ValueError("stream_marker must be a string")
        object.__setattr__(self, "stream_marker", self.stream_marker.lower())
        if not isinstance(self.copy_name_pattern, str) or not self.copy_name_pattern:
            raise ValueError("copy_name_pattern must be a non-empty string")
        try:
            object.__setattr__(
                self, "copy_label", re.compile(self.copy_name_pattern, re.IGNORECASE)
            )
        except re.error as exc:
            raise ValueError(f"invalid copy_name_pattern: {exc}") from exc


@dataclass(frozen=True, slots=True)
class LivePolicy:
    warmup: int
    iterations: int
    graph_repeat: int
    idle_gpu_percent: int
    idle_memory_mib: int
    query_timeout_s: float

    def __post_init__(self) -> None:
        _integer(self.warmup, "warmup")
        _integer(self.iterations, "iterations", 1)
        _integer(self.graph_repeat, "graph_repeat", 1)
        if _integer(self.idle_gpu_percent, "idle_gpu_percent") > 100:
            raise ValueError("idle_gpu_percent must be <= 100")
        _integer(self.idle_memory_mib, "idle_memory_mib")
        if type(self.query_timeout_s) not in (int, float) or self.query_timeout_s <= 0:
            raise ValueError("query_timeout_s must be positive")


@dataclass(frozen=True, slots=True)
class RolloutPolicy:
    batch_candidates: tuple[int, ...]
    latency_tolerance: float

    def __post_init__(self) -> None:
        if not isinstance(self.batch_candidates, tuple):
            raise ValueError("batch_candidates must be a sequence")
        for candidate in self.batch_candidates:
            _integer(candidate, "batch_candidates entry", 1)
        if (
            type(self.latency_tolerance) not in (int, float)
            or self.latency_tolerance < 0
        ):
            raise ValueError("latency_tolerance must be non-negative")


Policy: TypeAlias = LivePolicy | TimelinePolicy | RolloutPolicy


def _decode(name: str, row: Mapping[str, Any]) -> Policy:
    if name == "live":
        return LivePolicy(**row)
    if name == "timeline":
        return TimelinePolicy(**row)
    if name == "rollout":
        return RolloutPolicy(**row)
    raise ValueError(f"Unknown profiling policy {name!r}")


PROFILING: Catalog[Policy] = Catalog("profiling", _decode)


def live_policy() -> LivePolicy:
    policy: Policy = PROFILING["live"]
    assert isinstance(policy, LivePolicy)
    return policy


def rollout_policy() -> RolloutPolicy:
    policy: Policy = PROFILING["rollout"]
    assert isinstance(policy, RolloutPolicy)
    return policy


def timeline_policy() -> TimelinePolicy:
    policy: Policy = PROFILING["timeline"]
    assert isinstance(policy, TimelinePolicy)
    return policy


@lru_cache(maxsize=1)
def _builtin_live() -> LivePolicy:
    return LivePolicy(**load_config(discover=False).catalog("profiling")["live"])


def idle_limits(*, builtin: bool = False) -> tuple[int, int]:
    """Return max GPU utilization (%) and memory (MiB); historical records use shipped limits."""
    live: LivePolicy = _builtin_live() if builtin else live_policy()
    return live.idle_gpu_percent, live.idle_memory_mib
