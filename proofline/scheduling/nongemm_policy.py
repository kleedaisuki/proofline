"""Immutable search domains: the same inputs determine both search and memoization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, TypeVar, get_type_hints

from proofline.config import Catalog, catalog

Axis = tuple[int, ...]


@dataclass(frozen=True)
class Attention:
    decode_max_rows: int
    decode_rows: Axis
    decode_columns: Axis
    decode_warps: Axis
    decode_splits: Axis
    rows: Axis
    columns: Axis
    warps: Axis
    splits: Axis
    async_stages: Axis
    sync_stages: Axis
    max_split_waves: int
    register_reserve: int
    async_barrier_bytes: int
    sync_barrier_bytes: int
    overlap_min_warps: int
    overlap_min_tiles: int
    exposed_fraction: float
    kv_cache_fraction: float
    kv_reload_fraction: float
    query_cache_fraction: float
    aligned_page_factor: float
    unaligned_page_factor: float
    sfu_alert: float
    imbalance_alert: float
    oversize_floor: int
    oversize_multiple: int


@dataclass(frozen=True)
class MoE:
    weight_cache_fraction: float
    block_m: Axis
    block_n: Axis
    block_k: Axis
    warps: Axis
    async_stages: Axis
    sync_stages: Axis
    register_reserve: int


@dataclass(frozen=True)
class Reduction:
    threads: Axis
    split_min_width: int
    splits: Axis
    register_reserve: int
    shared_reserve: int
    online_reserve: int
    looped_reserve: int
    split_reserve: int
    fast_vector_bytes: int
    narrow_bandwidth_fraction: float
    bandwidth_floor_fraction: float
    cache_fraction: float
    cache_traffic_fraction: float


@dataclass(frozen=True)
class RowOperation:
    pattern: str
    alu_per_element: float
    parameter_vectors: int
    saved_vectors: int


Policy = Attention | MoE | Reduction | RowOperation
_P = TypeVar("_P", bound=Policy)
_TYPES: dict[str, type[Policy]] = {
    "attention": Attention,
    "moe": MoE,
    "row": RowOperation,
    "reduction": Reduction,
}


def decode(key: str, row: Mapping[str, Any]) -> Policy:
    kind: str = row["kind"]
    schema: type[Policy] | None = _TYPES.get(kind)
    if schema is None or (key in _TYPES and kind != key):
        raise ValueError(f"Unknown nongemm scheduling family: {key!r}")
    fields: dict[str, Any] = get_type_hints(schema)
    values: dict[str, Any] = {}
    row = {name: val for name, val in row.items() if name != "kind"}
    if row.keys() != fields.keys():
        raise ValueError(f"Unexpected or missing nongemm.{key} fields: {sorted(row.keys() ^ fields.keys())}")
    name: str
    for name in fields:
        path: str = f"nongemm.{key}.{name}"
        value: Any = row[name]
        if fields[name] is str:
            if value not in ("normalized", "paired_residual", "exponential", "scalar_loss"):
                raise ValueError(f"{path}: unknown row pattern {value!r}")
            values[name] = value
        elif fields[name] == Axis:
            if (
                not isinstance(value, (tuple, list))
                or not value
                or any(type(x) is not int or x <= 0 for x in value)
            ):
                raise ValueError(f"{path} requires a nonempty axis of positive integers")
            values[name] = tuple(dict.fromkeys(value))
        elif fields[name] is int:
            minimum: int = 0 if name.endswith(("_reserve", "_barrier_bytes", "_vectors")) else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{path} requires an integer >= {minimum}")
            values[name] = value
        else:
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{path} must be finite and nonnegative")
            if name.endswith("_fraction") and not 0 <= value <= 1:
                raise ValueError(f"{path} must be between zero and one")
            if name == "bandwidth_floor_fraction" and value <= 0:
                raise ValueError(f"{path} must be positive")
            if name.endswith("_factor") and value < 1:
                raise ValueError(f"{path} must be at least one")
            values[name] = float(value)
    policy: Policy = schema(**values)
    if isinstance(policy, Attention) and min(policy.decode_rows) < policy.decode_max_rows:
        raise ValueError("nongemm.attention.decode_rows must cover decode_max_rows in one tile")
    if isinstance(policy, RowOperation) and policy.pattern == "scalar_loss" and policy.parameter_vectors:
        raise ValueError("scalar_loss reads logits and labels only; parameter_vectors must be zero")
    return policy


POLICIES: Catalog[Policy] = Catalog("nongemm", decode)


def resolve_policy(key: str, expected: type[_P]) -> _P:
    if not isinstance(key, str):
        raise ValueError(f"Expected a nongemm policy name, got {key!r}")
    try:
        policy: Policy = POLICIES[key]
    except KeyError as exc:
        raise ValueError(f"Unknown nongemm policy {key!r}") from exc
    if not isinstance(policy, expected):
        raise ValueError(f"nongemm.{key}: expected {expected.__name__}")
    return policy


def row_operations() -> tuple[str, ...]:
    """Report the row-operation names visible in this configuration."""
    return tuple(name for name, row in catalog("nongemm").items() if row.get("kind") == "row")


def resolve_row_operation(op_kind: str) -> tuple[str, RowOperation]:
    """Prefer a custom spelling, then accept legacy aliases such as RMSNorm."""
    if not isinstance(op_kind, str):
        raise ValueError(f"op_kind must be a string in {row_operations()}, got {op_kind!r}")
    kind: str = op_kind.strip()
    if kind not in catalog("nongemm"):
        kind = kind.lower()
    return kind, resolve_policy(kind, RowOperation)
