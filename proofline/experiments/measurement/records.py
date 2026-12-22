"""Typed facts recovered from the public nested benchmark wire format."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import torch

Validation = tuple[bool, str, str]
Record = dict[str, Any]


@dataclass(frozen=True, slots=True)
class Environment:
    device_name: str
    dtype_key: str
    dtype: torch.dtype


@dataclass(frozen=True, slots=True)
class Protocol:
    iterations: int
    blocks: int
    balanced: bool
    isolation: str
    rtol: float
    atol: float
    regression_limit: float | None


@dataclass(frozen=True, slots=True)
class Inference:
    regression_pct: float
    speedup_ci: list[float] | None
    regression_ci: list[float] | None
    sign_p: float | None
    positive: int
    negative: int
    regression: Fraction | None
    bounds: tuple[Fraction, Fraction] | None


@dataclass(frozen=True, slots=True)
class Binding:
    bound: bool
    unbound_workload: bool
    baseline_only_bound: bool


@dataclass(frozen=True, slots=True)
class Parity:
    checked: bool
    passed: bool
    status: str
    reference_status: str


def _finite_num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except OverflowError:
        return None
    return f if math.isfinite(f) else None


def _finite_nonneg_num(v: Any) -> float | None:
    f = _finite_num(v)
    return f if (f is not None and f >= 0.0) else None


def _safe_parse_bounded_int(s: str, *, max_digits: int = 10) -> int | None:
    """Parse a non-negative ASCII decimal integer with bounded digit count so huge digit strings never raise `ValueError`."""
    if not isinstance(s, str) or not s or len(s) > max_digits or not s.isascii() or not s.isdigit():
        return None
    return int(s)


def _finite_pos_num(v: Any) -> float | None:
    f = _finite_num(v)
    return f if (f is not None and f > 0.0) else None
