"""Bind the active catalog to trusted shape handlers once per configuration."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Any

from proofline.config import current_config

from ..operator_policy import CUSTOM_OPERATORS, CustomPolicy
from . import attention, deform, scan
from .base import CustomOpCost, CustomOpSpec

_HANDLERS: dict[str, tuple[Callable[..., Any], Callable[..., CustomOpCost]]] = {
    "scaled_dot_product_attention": (attention._sdpa_meta, attention._sdpa_cost),
    "selective_scan_fn": (scan._selective_scan_meta, scan._selective_scan_cost),
    "mamba_chunk_scan": (
        scan._selective_scan_chunk_meta,
        scan._selective_scan_chunk_cost,
    ),
    "cross_scan_fn": (scan._cross_scan_meta, scan._cross_scan_cost),
    "cross_merge_fn": (scan._cross_merge_meta, scan._cross_merge_cost),
    "flash_attn_func": (attention._flash_attn_meta, attention._flash_attn_cost),
    "dcnv4_func": (deform._dcnv4_meta, deform._dcnv4_cost),
    "dcnv3_func": (deform._dcnv3_meta, deform._dcnv3_cost),
    "ms_deform_attn_func": (deform._ms_deform_attn_meta, deform._ms_deform_attn_cost),
}


@dataclass(frozen=True)
class BuiltinRegistry:
    canonical: Mapping[str, CustomOpSpec]
    aliases: MappingProxyType[str, CustomOpSpec]


def _bind() -> BuiltinRegistry:
    canonical: dict[str, CustomOpSpec] = {}
    aliases: dict[str, CustomOpSpec] = {}
    policy: CustomPolicy
    for policy in CUSTOM_OPERATORS.values():
        meta: Callable[..., Any]
        cost: Callable[..., CustomOpCost]
        meta, cost = _HANDLERS[policy.adapter]
        if policy.shape:
            meta = partial(meta, _policy=policy)
        spec: CustomOpSpec = CustomOpSpec(
            name=policy.name,
            meta_fn=meta,
            cost_fn=partial(cost, _policy=policy),
            match_names=(policy.name, *policy.aliases),
        )
        canonical[policy.name] = spec
        for alias in policy.aliases:
            aliases.setdefault(alias, spec)
    aliases.update(canonical)
    return BuiltinRegistry(MappingProxyType(canonical), MappingProxyType(aliases))


def builtin_registry() -> BuiltinRegistry:
    return current_config().memoize(_bind)
