"""Typed wire record for assembling one region in the native application."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from proofline._native.region import Effect


class Instruction(NamedTuple):
    """IDs reference earlier values; storage tokens are scoped to this capture."""

    id: int
    name: str
    inputs: Sequence[int]
    effect: Effect = Effect.PURE
    alias: int | None = None
    storage: int | None = None
    origin: str = ""
    shape: Sequence[int] | None = None
    dtype: str = ""
    writes: Sequence[int] = ()
