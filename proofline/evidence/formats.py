"""Binary formats shared by rounding proofs and numerical stability policies."""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from proofline.config import Catalog


def _decode_format(name: str, row: Mapping[str, Any]) -> Mapping[str, int | float]:
    if not name or name != name.lower().strip():
        raise ValueError("format names must be nonempty and lowercase")
    extra: set[str] = set(row) - {
        "sig_bits",
        "min_normal_exp",
        "max_val",
        "stability_u_multiplier",
    }
    if extra:
        raise ValueError(f"unknown binary format field(s): {sorted(extra)}")
    bits: int = row["sig_bits"]
    exponent: int = row["min_normal_exp"]
    maximum: float = row["max_val"]
    multiplier: float = row.get("stability_u_multiplier", 2.0)
    if type(bits) is not int or bits < 1:
        raise ValueError(
            "sig_bits must be a positive integer including the implicit leading bit"
        )
    if type(exponent) is not int:
        raise ValueError("min_normal_exp must be an integer")
    unit: float = math.ldexp(1.0, -bits)
    minimum: float = math.ldexp(1.0, exponent)
    if unit == 0 or minimum == 0:
        raise ValueError(
            "unit roundoff and min_normal must be representable as positive binary64"
        )
    if (
        type(maximum) not in (int, float)
        or not minimum <= maximum <= sys.float_info.max
    ):
        raise ValueError("expected min_normal <= max_val <= binary64 maximum")
    if type(multiplier) not in (int, float) or multiplier <= 0:
        raise ValueError("stability_u_multiplier must be positive")
    sub_exponent: int = exponent - (bits - 1)
    # Half a binary64 subnormal spacing rounds to zero. Use the tight positive
    # upper envelope instead, including for user-supplied formats with smaller steps.
    sub_floor: float = max(math.ldexp(1.0, sub_exponent - 1), math.ulp(0.0))
    return MappingProxyType(
        {
            "u": unit,
            "min_normal": minimum,
            "sub_floor": sub_floor,
            "sub_step_exp": sub_exponent,
            "max_val": float(maximum),
            "sig_bits": bits,
            "min_normal_exp": exponent,
            "stability_epsilon": unit * multiplier,
        }
    )


FORMATS: Catalog[Mapping[str, int | float]] = Catalog("fp_formats", _decode_format)


def _decode_alias(name: str, row: Mapping[str, Any]) -> str:
    if not name or name != name.lower().strip() or name in FORMATS:
        raise ValueError(
            "expected lowercase alias distinct from all canonical format names"
        )
    target: str = row["format"]
    if len(row) != 1 or not isinstance(target, str) or target not in FORMATS:
        raise ValueError(f"expected a canonical 'format', got {target!r}")
    return target


_SHORT_NAMES: Catalog[str] = Catalog("fp_aliases", _decode_alias)


class _Names(Mapping[str, str]):
    """Canonical names always resolve to themselves, including newly declared formats."""

    def __getitem__(self, key: str) -> str:
        return key if key in FORMATS else _SHORT_NAMES[key]

    def __iter__(self) -> Iterator[str]:
        yield from FORMATS
        yield from _SHORT_NAMES

    def __len__(self) -> int:
        return len(FORMATS) + len(_SHORT_NAMES)


ALIASES: Mapping[str, str] = _Names()


@dataclass(frozen=True, slots=True)
class AnalysisPolicy:
    """Assumptions for the numerical model, independent of hardware storage formats."""

    dtype: str
    accum_dtype: str
    reduction_len: int
    triton_atomic_writers: int
    allclose_atol: float
    allclose_rtol: float
    scaled_tol: float
    scaled_floor: float

    def __post_init__(self) -> None:
        for field in ("dtype", "accum_dtype"):
            spelling: Any = getattr(self, field)
            if not isinstance(spelling, str) or spelling.lower().strip() not in ALIASES:
                raise ValueError(f"{field} must name a binary format, got {spelling!r}")
            object.__setattr__(self, field, ALIASES[spelling.lower().strip()])
        for field in ("reduction_len", "triton_atomic_writers"):
            count: Any = getattr(self, field)
            if type(count) is not int or count < 1:
                raise ValueError(f"{field} must be a positive integer")
        for field in ("allclose_atol", "allclose_rtol", "scaled_tol", "scaled_floor"):
            value: Any = getattr(self, field)
            if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max:
                raise ValueError(f"{field} must be a finite nonnegative number")


def _decode_policy(name: str, row: Mapping[str, Any]) -> AnalysisPolicy:
    return AnalysisPolicy(**row)


FP_ANALYSIS: Catalog[AnalysisPolicy] = Catalog("fp_analysis", _decode_policy)
