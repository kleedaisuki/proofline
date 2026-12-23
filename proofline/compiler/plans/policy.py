"""Validated, scope-local policy for pipeline analysis. No framework imports."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any, TypeVar

from proofline.config import Catalog, settings

VALID_DEPTHS: tuple[str, ...] = ("graph", "kernel", "warp", "instruction")


@dataclass(frozen=True)
class Advice:
    min_gain_us: float
    headroom_resolution_us: float
    layout_floor_us: float
    reuse_steps: int
    panel_factor: float
    small_rank: int
    panel_floor_us: float
    scatter_fan_in: float
    scatter_extra_transfers: float
    scatter_floor_us: float


@dataclass(frozen=True)
class Search:
    gemm_signatures: int
    attention_signatures: int
    reduction_signatures: int
    scaffold_candidates: int


@dataclass(frozen=True)
class Wave:
    small_rows: int
    middle_rows: int
    large_rows: int
    narrow_columns: int
    wide_columns: int
    wide_after: int
    efficiency_floor: float
    skinny_below: float
    min_penalty_us: float
    min_schedule_gain_us: float
    fallback_recovery: float


@dataclass(frozen=True)
class Tiles:
    gemm_small_rows: int
    gemm_large_rows: int
    gemm_columns: int
    attention_rows: int
    reduction_elements: int
    convolution_elements: int
    elementwise_elements: int
    unknown_dense_elements: int
    unknown_other_elements: int


@dataclass(frozen=True)
class Footprint:
    cap_kib: float
    share: float
    registers: int


@dataclass(frozen=True)
class Launch:
    l2_share: float
    overlap_share: float
    overlap_efficiency: float
    sync_floor_us: float
    fallback_smem_kib: float
    scheduler_base_kib: float
    scheduler_stage_kib: float
    scheduler_stage_cap: int
    fixed_registers: int
    extra_family_registers: int
    specialization_factor: float
    threads_per_block: int
    min_tax_pct: float
    high_tax_pct: float
    min_speedup: float


@dataclass(frozen=True)
class GGUF:
    dispatch_steps: float
    dispatch_floor_us: float
    rows_per_block: int
    idle_tax: float
    nonlinear_share: float
    mmvq_max_batch: int
    small_batch_tax: float
    large_batch_tax: float
    gap_share: float
    max_draft_length: int
    moe_scale: float
    dense_scale: float
    min_gain: float


@dataclass(frozen=True)
class Pipeline:
    advice: Advice
    search: Search
    wave: Wave
    tiles: Tiles
    footprints: Mapping[str, Footprint]
    launch: Launch
    gguf: GGUF
    detect: Mapping[str, tuple[tuple[str, str], ...]]


_Section = TypeVar("_Section", Advice, Search, Wave, Tiles, Footprint, Launch, GGUF)
_SHARES: frozenset[str] = frozenset(
    {
        "share",
        "efficiency_floor",
        "skinny_below",
        "fallback_recovery",
        "l2_share",
        "overlap_share",
        "overlap_efficiency",
        "specialization_factor",
        "nonlinear_share",
        "gap_share",
    }
)


def _section(kind: type[_Section], params: Mapping[str, Any]) -> _Section:
    section: _Section = kind(**params)
    for field in fields(section):
        name: str = field.name
        value: Any = getattr(section, name)
        if field.type in ("int", int):
            minimum: int = 0 if name in {"fixed_registers", "extra_family_registers"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{kind.__name__}.{name} requires an integer >= {minimum}")
        elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{kind.__name__}.{name} requires a finite nonnegative number")
        if name in _SHARES and value > 1:
            raise ValueError(f"{kind.__name__}.{name} must be <= 1")
    return section


def _decode(key: str, data: Mapping[str, Any]) -> Pipeline:
    expected: set[str] = {field.name for field in fields(Pipeline)}
    if expected != set(data):
        raise ValueError(f"pipeline fields differ: {sorted(expected ^ set(data))}")
    launch: Launch = _section(Launch, data["launch"])
    wave: Wave = _section(Wave, data["wave"])
    if wave.efficiency_floor <= 0 or not wave.small_rows <= wave.middle_rows <= wave.large_rows:
        raise ValueError("wave requires positive efficiency_floor and increasing row sizes")
    if launch.min_tax_pct > launch.high_tax_pct:
        raise ValueError("min_tax_pct must be <= high_tax_pct")
    footprints: Any = data["footprints"]
    if not isinstance(footprints, Mapping) or "default" not in footprints:
        raise ValueError("footprints must include default")
    detect: Any = data["detect"]
    if not isinstance(detect, Mapping) or set(detect) != {"cuda", "mps"}:
        raise ValueError("detect must specify cuda and mps")
    for device, pairs in detect.items():
        if not isinstance(pairs, tuple) or any(
            not isinstance(pair, tuple) or len(pair) != 2 or not all(isinstance(s, str) and s.strip() for s in pair)
            for pair in pairs
        ):
            raise ValueError(f"detect.{device} requires pairs of [pattern, preset]")
    return Pipeline(
        advice=_section(Advice, data["advice"]),
        search=_section(Search, data["search"]),
        wave=wave,
        tiles=_section(Tiles, data["tiles"]),
        launch=launch,
        footprints=MappingProxyType({k: _section(Footprint, v) for k, v in footprints.items()}),
        gguf=_section(GGUF, data["gguf"]),
        detect=detect,
    )


POLICIES: Catalog[Pipeline] = Catalog("pipeline", _decode)


def current_policy() -> Pipeline:
    key: str = settings("pipeline")["policy"]
    if not isinstance(key, str) or not key.strip():
        raise ValueError("defaults.pipeline.policy must be a nonempty preset name")
    try:
        return POLICIES[key]
    except KeyError as exc:
        raise ValueError(f"Unknown defaults.pipeline.policy {key!r}") from exc


def validate_catalogs() -> None:
    current_policy()
