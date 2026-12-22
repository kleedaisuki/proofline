"""Exact conservation-ledger input conversion and safe report serialization."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any


def _ceil_div(a: int, b: int) -> int:
    """Exact integer ceiling division (immune to float64 rounding above 2**53)."""
    if a <= 0:
        return 0
    return (a + b - 1) // b


def _req_finite_nonneg(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a real number, got {val!r}")
    try:
        f = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} overflowed float: {val!r}") from exc
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return f


def _req_exact_nonneg(val: Any, name: str) -> Fraction:
    """Validate finiteness/range via float64 while preserving exact `int`/`Fraction` precision and exact sign."""
    if isinstance(val, bool) or not isinstance(val, (int, float, Fraction)):
        raise ValueError(f"{name} must be a real number, got {val!r}")
    if isinstance(val, (int, Fraction)):
        if val < 0:
            raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
        try:
            f = float(val)
        except OverflowError as exc:
            raise ValueError(f"{name} overflowed float: {val!r}") from exc
        if not math.isfinite(f):
            raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
        return Fraction(val)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return Fraction(val)


def _req_exact_pos(val: Any, name: str) -> Fraction:
    fr = _req_exact_nonneg(val, name)
    if fr <= 0:
        raise ValueError(f"{name} must be > 0, got {val!r}")
    return fr


def _opt_exact_nonneg(val: Any) -> Fraction | None:
    """Optional exact `Fraction` validator accepting `int`/`float`/`Fraction` >= 0."""
    if isinstance(val, bool) or not isinstance(val, (int, float, Fraction)):
        return None
    if isinstance(val, (int, Fraction)):
        if val < 0:
            return None
        try:
            f = float(val)
        except OverflowError:
            return None
        if not math.isfinite(f):
            return None
        return Fraction(val)
    if not math.isfinite(val) or val < 0.0:
        return None
    return Fraction(val)


def _ceil_frac_int(fr: Fraction) -> int:
    """Exact ceiling integer of a non-negative `Fraction`."""
    return -((-fr.numerator) // fr.denominator) if fr > 0 else 0


def _assert_all_finite_tree(obj: Any, path: str = "root") -> None:
    """Recursively verify strict JSON finiteness of every float in the output tree."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite derived megakernel metric at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite_tree(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_all_finite_tree(v, f"{path}[{idx}]")


def _prod_shape_strict(shape: Any) -> tuple[str, int | None]:
    """Classify a shape attribute as `('missing', None)`, `('invalid', None)`, or `('valid', prod >= 0)`.

    Empty tuple/list `()` or `[]` represents a valid 0-D PyTorch scalar tensor (`prod = 1`).
    """
    if shape is None:
        return "missing", None
    if not isinstance(shape, (list, tuple)):
        return "invalid", None
    if len(shape) == 0:
        return "valid", 1
    prod = 1
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            return "invalid", None
        prod *= dim
        if prod > 10**18:
            return "invalid", None
    return "valid", prod


def _fr_to_float(val: Fraction, label: str) -> float:
    try:
        out = float(val)
    except OverflowError as exc:
        raise ValueError(f"{label} overflowed float64: {exc}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{label} produced non-finite float value {out!r}")
    return 0.0 if out == 0.0 else float(out)
