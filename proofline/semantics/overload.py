"""Immutable ATen write destinations and RNG effects for capture adapters."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class OverloadEffects:
    writes: tuple[tuple[int, str], ...]
    seeded: bool
    mutable: bool
    name: str


@lru_cache(maxsize=256)
def overload_effects(target: Any) -> OverloadEffects:
    """Decode a schema once per overload, including keyword-only out arguments."""
    schema: Any = getattr(target, "_schema", None)
    mutable: bool = bool(schema is not None and schema.is_mutable)
    writes: tuple[tuple[int, str], ...] = ()
    if mutable:
        writes = tuple(
            (index, argument.name)
            for index, argument in enumerate(schema.arguments)
            if argument.alias_info is not None and argument.alias_info.is_write
        )
    seeded: bool = torch.Tag.nondeterministic_seeded in getattr(target, "tags", ())
    return OverloadEffects(writes, seeded, mutable, getattr(schema, "name", ""))
