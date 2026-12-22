"""Compile a snapshot's ordered candidate policy into immutable native tile spaces."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from typing import Any, Mapping

from proofline._native.fusion import TileSpace
from proofline.config import Catalog


@dataclass(frozen=True, slots=True)
class AttentionPolicy:
    rows: tuple[int, ...]
    columns: tuple[int, ...]
    threads: tuple[int, ...]
    wide_tile_threshold: int
    preferred_smem_fraction: float
    short_query_rows: int
    max_query_multiplier: int
    decode_query_limit: int
    decode_grid_fraction: float
    decode_target_waves: float
    decode_min_split_tokens: int
    decode_max_splits: int
    min_wave_fraction: float
    reduction_threads: int
    reduction_registers: int
    decode_reduction_registers: int
    forward_reg_floor: int
    forward_reg_base: int
    backward_reg_floor: int
    backward_reg_base: int
    medium_registers: int
    high_registers: int

    def space(self, *, backward: bool) -> TileSpace:
        candidates: list[tuple[int, int, int]] = []
        r: int
        c: int
        for r in self.rows:
            for c in self.columns:
                extent: int = max(r, c) if backward else r
                threads: tuple[int, ...] = (
                    (max(self.threads),) if extent >= self.wide_tile_threshold else self.threads
                )
                candidates.extend((r, c, t) for t in threads)
        return TileSpace(candidates)


@dataclass(frozen=True, slots=True)
class AttentionSearch:
    policy: AttentionPolicy
    forward: TileSpace
    backward: TileSpace


@dataclass(frozen=True, slots=True)
class SpatialSearch:
    tiles: tuple[tuple[int, int], ...]
    channels: tuple[int, ...]
    preferred_smem_fraction: float
    depth: int
    threads_per_cta: int
    max_pointwise_channels: int
    gradient_tile_side: int
    gradient_reduction_elements: int
    gradient_registers: int
    gradient_channels: int
    fallback_occupancy_fraction: float
    min_tile_size: int
    register_base: int
    registers_per_op: int
    registers_per_stencil: int
    registers_per_norm: int
    registers_per_halo: int
    backward_smem_scale: float
    backward_register_scale: float
    backward_register_base: int
    backward_register_floor: int
    medium_registers: int
    high_registers: int

    def threads(self, warp: int, limit: int) -> int:
        return _align_threads(self.threads_per_cta, warp, limit)

    def backward_registers(self, forward_registers: int) -> int:
        return max(
            self.backward_register_floor,
            round(self.backward_register_scale * forward_registers) + self.backward_register_base,
        )


@dataclass(frozen=True, slots=True)
class PartitionPolicy:
    l2_residency_fraction: float
    small_tensor_l2_fraction: float
    small_tensor_min_bytes: int
    split_smem_fraction: float
    max_halo_overhead_pct: float

    def small_tensor_bytes(self, capacity: float) -> float:
        return max(self.small_tensor_min_bytes, self.small_tensor_l2_fraction * capacity)


FusionPolicy = AttentionSearch | SpatialSearch | PartitionPolicy


def _positive_int(value: Any, key: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{key} must be a positive integer, got {value!r}")


def _decode(name: str, values: Mapping[str, Any]) -> FusionPolicy:
    schema: type[AttentionPolicy] | type[SpatialSearch] | type[PartitionPolicy]
    if name == "partition" or "l2_residency_fraction" in values:
        schema = PartitionPolicy
    elif name == "spatial" or "tiles" in values:
        schema = SpatialSearch
    else:
        schema = AttentionPolicy
    expected: set[str] = {field.name for field in fields(schema)}
    if expected != set(values):
        raise ValueError(
            f"{name}: missing {sorted(expected - values.keys())}, unknown {sorted(values.keys() - expected)}"
        )
    key: str
    x: Any
    for key, x in values.items():
        if key in {"tiles", "channels", "rows", "columns", "threads"}:
            if not isinstance(x, tuple) or not x:
                raise ValueError(f"{key} requires a nonempty array")
            item: Any
            for item in x:
                if key == "tiles":
                    if not isinstance(item, tuple) or len(item) != 2:
                        raise ValueError("tiles requires [height, width] pairs")
                    _positive_int(item[0], key)
                    _positive_int(item[1], key)
                else:
                    _positive_int(item, key)
                    if item > 2**32 - 1 and schema is AttentionPolicy:
                        raise ValueError(f"{key} must fit in an unsigned 32-bit tile extent")
        elif key == "max_halo_overhead_pct":
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        elif key in ("l2_residency_fraction", "small_tensor_l2_fraction", "decode_grid_fraction"):
            if type(x) not in (int, float) or not 0 <= x <= 1:
                raise ValueError(f"{key} expects a value in [0, 1], got {x!r}")
        elif key.endswith(("_fraction", "_scale")) or key == "decode_target_waves":
            if (
                type(x) not in (int, float)
                or not math.isfinite(x)
                or x <= 0
                or (key.endswith("fraction") and x > 1)
            ):
                raise ValueError(f"{key} expects a finite positive value (fractions <= 1), got {x!r}")
        else:
            _positive_int(x, key)
    if schema is PartitionPolicy:
        return PartitionPolicy(**values)
    if values["medium_registers"] > values["high_registers"]:
        raise ValueError("medium_registers must be <= high_registers")
    if schema is SpatialSearch:
        return SpatialSearch(**values)
    policy: AttentionPolicy = AttentionPolicy(**values)
    return AttentionSearch(policy, policy.space(backward=False), policy.space(backward=True))


FUSION_POLICIES: Catalog[FusionPolicy] = Catalog("fusion", _decode)


def spatial_search() -> SpatialSearch:
    search: FusionPolicy = FUSION_POLICIES["spatial"]
    if not isinstance(search, SpatialSearch):
        raise ValueError("Expected spatial fusion policy")
    return search


def _align_threads(count: int, warp: int, limit: int) -> int:
    if not 0 < warp <= limit:
        raise ValueError(f"Bad fusion target thread geometry: {warp=}, {limit=}")
    return min(limit // warp, (count + warp - 1) // warp) * warp


@lru_cache(maxsize=64)
def _bind_threads(policy: AttentionPolicy, warp: int, max_threads: int) -> AttentionSearch:
    # Thread counts are ordering preferences. Round up to resident warps,
    # then cap at whole warps fitting the target and coalesce duplicates.
    def align(threads: int) -> int:
        return _align_threads(threads, warp, max_threads)

    policy = replace(
        policy,
        threads=tuple(dict.fromkeys(align(t) for t in policy.threads)),
        reduction_threads=align(policy.reduction_threads),
    )
    return AttentionSearch(policy, policy.space(backward=False), policy.space(backward=True))


def attention_search(warp: int, max_threads: int) -> AttentionSearch:
    search: FusionPolicy = FUSION_POLICIES["attention"]
    if not isinstance(search, AttentionSearch):
        raise ValueError("Expected attention fusion policy")
    if all(
        t <= max_threads and t % warp == 0 for t in (*search.policy.threads, search.policy.reduction_threads)
    ):
        return search
    return _bind_threads(search.policy, warp, max_threads)


def partition_policy() -> PartitionPolicy:
    policy: FusionPolicy = FUSION_POLICIES["partition"]
    if not isinstance(policy, PartitionPolicy):
        raise ValueError("Expected fusion partition policy")
    return policy


def fits_l2(traffic: float, capacity: float) -> bool:
    return capacity > 0 and traffic <= capacity * partition_policy().l2_residency_fraction


def register_risk(raw: int, budget: int, policy: AttentionPolicy | SpatialSearch) -> str:
    if raw > budget or raw >= policy.high_registers:
        return "high"
    return "medium" if raw >= policy.medium_registers else "low"
