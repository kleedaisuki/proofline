"""Shape products for frontend metadata with unknown dimensions."""

from __future__ import annotations

from typing import Sequence


def _prod(shape: Sequence[int]) -> int:
    out = 1
    for d in shape:
        out *= max(1, int(d))
    return out
