"""Shared layout policy for schedule enumeration and layout diagnostics."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields

from proofline.config import Catalog

Swizzle = tuple[str, tuple[int, int, int]]


@dataclass(frozen=True)
class LayoutPolicy:
    alignment_bytes: int
    max_vector_bytes: int
    phase_lane_bytes: int
    high_conflict_way: int
    min_operand_bytes: int
    sector_amplification: float
    swizzles: tuple[Swizzle, ...]


def _decode(key: str, data: Mapping[str, object]) -> LayoutPolicy:
    path: str = f"catalogs.layout.{key}"
    names: set[str] = {field.name for field in fields(LayoutPolicy)}
    if data.keys() != names:
        raise ValueError(f"{path}: unexpected or missing fields: {sorted(names ^ data.keys())}")

    def integer(name: str, lower: int, *, power_of_two: bool = False) -> int:
        value: object = data[name]
        if type(value) is not int or value < lower:
            raise ValueError(f"{path}.{name} must be an integer >= {lower}")
        if power_of_two and value & (value - 1):
            raise ValueError(f"{path}.{name} must be a power of two")
        return value

    threshold: object = data["sector_amplification"]
    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or not math.isfinite(threshold)
        or threshold < 1
    ):
        raise ValueError(f"{path}.sector_amplification must be finite and >= 1")
    rows: object = data["swizzles"]
    if not isinstance(rows, (tuple, list)):
        raise TypeError(f"{path}.swizzles must be an ordered array")
    swizzles: list[Swizzle] = []
    for index, row in enumerate(rows):
        if not (
            isinstance(row, (tuple, list))
            and len(row) == 4
            and isinstance(row[0], str)
            and row[0].strip()
            and all(type(bit) is int and 0 <= bit < 64 for bit in row[1:])
            and row[1] <= row[3]
        ):
            raise ValueError(
                f"{path}.swizzles[{index}] requires [label, B, M, S], 0 <= B <= S and 64-bit address bits"
            )
        swizzles.append((row[0], (row[1], row[2], row[3])))
    return LayoutPolicy(
        alignment_bytes=integer("alignment_bytes", 1, power_of_two=True),
        max_vector_bytes=integer("max_vector_bytes", 1, power_of_two=True),
        phase_lane_bytes=integer("phase_lane_bytes", 1, power_of_two=True),
        high_conflict_way=integer("high_conflict_way", 2),
        min_operand_bytes=integer("min_operand_bytes", 0),
        sector_amplification=threshold,
        swizzles=tuple(swizzles),
    )


LAYOUT: Catalog[LayoutPolicy] = Catalog("layout", _decode)
