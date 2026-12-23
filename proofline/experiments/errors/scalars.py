"""Exact tolerance decisions, scalar formatting and rank conventions."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

from proofline.experiments.errors.inspection import (
    _safe_type_name,
)


def _finite_float_or_none(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        fv = float(v)
    except OverflowError:
        return None
    return fv if math.isfinite(fv) else None


def _safe_float_inf(v: int | float | Fraction) -> float:
    try:
        return float(v)
    except OverflowError:
        return float("inf") if v > 0 else float("-inf")


def _safe_sqrt_pos_fraction(q: Fraction) -> float:
    """Compute `sqrt(q)` for a nonnegative `Fraction` without intermediate `float(q)` overflow/underflow."""
    if q <= 0:
        return 0.0
    k2 = (q.numerator.bit_length() - q.denominator.bit_length()) // 2
    if k2 > 0:
        scaled = q / (1 << (2 * k2))
    elif k2 < 0:
        scaled = q * (1 << (-2 * k2))
    else:
        scaled = q
    s = math.sqrt(float(scaled))
    try:
        out = math.ldexp(s, k2)
        return out if math.isfinite(out) else float("inf")
    except OverflowError:
        return float("inf")


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, int) and not isinstance(obj, bool) and obj.bit_length() > 14000:
        return _safe_scalar_val(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _p99_index0(numel: int) -> int:
    """Nearest-rank 99th-percentile 0-based index for a sorted sequence of length `numel`."""
    if numel <= 1:
        return 0
    return min(numel - 1, max(0, math.ceil(0.99 * numel) - 1))


def _fmt_fraction_failing(n_fail: int, numel: int) -> float:
    """Format failing element fraction without ever rounding a positive failure rate down to 0.0."""
    if n_fail <= 0 or numel <= 0:
        return 0.0
    frac = n_fail / float(numel)
    r = round(frac, 6)
    return r if r > 0.0 else frac


def _safe_scalar_val(v: Any) -> Any:
    if isinstance(v, complex):
        return {"real": _safe_scalar_val(float(v.real)), "imag": _safe_scalar_val(float(v.imag))}
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "+Inf" if v > 0 else "-Inf"
        return float(v)
    if isinstance(v, bool) or isinstance(v, str) or v is None:
        return v
    if isinstance(v, int):
        if abs(v) <= 2**53:
            return int(v)
        try:
            return str(v)
        except ValueError:
            bl = v.bit_length()
            sign = "-" if v < 0 else ""
            top = abs(v) >> max(0, bl - 64)
            return f"{sign}0x{top:x}...({bl} bits)"
    try:
        return str(v)
    except Exception:
        return f"<{_safe_type_name(v)}>"


def _unravel_flat_index(flat_idx: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    coords: list[int] = []
    rem = int(flat_idx)
    for dim in reversed(shape):
        if dim <= 0:
            coords.append(0)
        else:
            coords.append(rem % dim)
            rem //= dim
    return tuple(reversed(coords))


def _np_float_to_exact_fraction(v_f: Any, np_mod: Any) -> Fraction:
    """Convert a finite NumPy floating scalar to an exact `Fraction` without truncating extended-precision dtypes (`longdouble` / 80-bit / 128-bit) through IEEE float64 or finite-precision Decimal rounding."""
    dt_f = getattr(v_f, "dtype", None)
    try:
        fi = np_mod.finfo(dt_f)
        if int(fi.nmant) <= 52 and int(fi.maxexp) <= 1024:
            return Fraction(float(v_f))
        neg = bool(np_mod.signbit(v_f))
        av = -v_f if neg else v_f
        m, e = np_mod.frexp(av)
        if m == 0:
            return Fraction(0)
        rem = m
        max_bits = max(int(fi.nmant) + 1, 256)
        sig = 0
        extracted = 0
        while extracted < max_bits and rem != 0:
            step = min(32, max_bits - extracted)
            scaled = np_mod.ldexp(rem, step)
            chunk_f = np_mod.floor(scaled)
            chunk_i = int(float(chunk_f))
            sig = (sig << step) | chunk_i
            rem = scaled - chunk_f
            extracted += step
        exp2 = int(e) - extracted
        if sig != 0:
            tz = (sig & -sig).bit_length() - 1
            if tz > 0:
                sig >>= tz
                exp2 += tz
        if neg:
            sig = -sig
        if exp2 >= 0:
            return Fraction(sig << exp2, 1)
        return Fraction(sig, 1 << (-exp2))
    except Exception:
        return Fraction(str(v_f))


def _exact_fraction_tol_check_real(
    r_f: Fraction,
    c_f: Fraction,
    atol_f: Fraction,
    rtol_f: Fraction,
) -> tuple[bool, float, float, float]:
    """Exact real tolerance decision `|c - r| > atol + rtol * |r|` with overflow-safe float metrics."""
    ad_q = abs(c_f - r_f)
    rm_q = abs(r_f)
    tol_q = atol_f + rtol_f * rm_q
    failed = bool(ad_q > tol_q)
    ad_flt = _safe_float_inf(ad_q)
    if ad_q == 0:
        return False, 0.0, 0.0, 0.0
    rel_flt = float("inf") if rm_q <= 0 else _safe_float_inf(ad_q / rm_q)
    if tol_q <= 0:
        nv_flt = float("inf")
    else:
        nv_flt = _safe_float_inf(ad_q / tol_q)
        if failed and nv_flt <= 1.0:
            nv_flt = math.nextafter(1.0, float("inf"))
        elif (not failed) and nv_flt > 1.0:
            nv_flt = 1.0
    return failed, ad_flt, rel_flt, nv_flt


def _exact_fraction_tol_check_complex(
    r_re: Fraction,
    r_im: Fraction,
    c_re: Fraction,
    c_im: Fraction,
    atol_f: Fraction,
    rtol_f: Fraction,
) -> tuple[bool, float, float, float]:
    """Exact complex tolerance decision `sqrt(dr^2+di^2) > atol + rtol * sqrt(re^2+im^2)` via exact two-squaring polynomial identity."""
    dr = c_re - r_re
    di = c_im - r_im
    a_sq = dr * dr + di * di
    r_sq = r_re * r_re + r_im * r_im
    if a_sq == 0:
        return False, 0.0, 0.0, 0.0
    lhs = a_sq - (atol_f * atol_f) - (rtol_f * rtol_f * r_sq)
    failed = bool(lhs > 0 and (lhs * lhs > 4 * (atol_f * atol_f) * (rtol_f * rtol_f) * r_sq))
    ad_flt = _safe_sqrt_pos_fraction(a_sq)
    rel_flt = float("inf") if r_sq <= 0 else _safe_sqrt_pos_fraction(a_sq / r_sq)
    if atol_f <= 0 and (rtol_f <= 0 or r_sq <= 0):
        nv_flt = float("inf")
    elif atol_f == 0:
        nv_flt = _safe_sqrt_pos_fraction((a_sq / r_sq) / (rtol_f * rtol_f))
    elif rtol_f == 0 or r_sq <= 0:
        nv_flt = _safe_sqrt_pos_fraction(a_sq / (atol_f * atol_f))
    else:
        exps = [
            (a_sq.numerator.bit_length() - a_sq.denominator.bit_length()) // 2,
            (r_sq.numerator.bit_length() - r_sq.denominator.bit_length()) // 2,
            atol_f.numerator.bit_length() - atol_f.denominator.bit_length(),
        ]
        exp_s = max(exps)
        pow2 = Fraction(1, 1 << exp_s) if exp_s >= 0 else Fraction(1 << (-exp_s), 1)
        ad_s = _safe_sqrt_pos_fraction(a_sq * pow2 * pow2)
        rm_s = _safe_sqrt_pos_fraction(r_sq * pow2 * pow2)
        tol_s = _safe_float_inf(atol_f * pow2) + (_safe_float_inf(rtol_f) * rm_s)
        if tol_s <= 0.0:
            nv_flt = float("inf")
        elif math.isinf(tol_s):
            nv_flt = 0.0
        else:
            nv_flt = ad_s / tol_s
            if not math.isfinite(nv_flt):
                nv_flt = float("inf")
    if failed and nv_flt <= 1.0:
        nv_flt = math.nextafter(1.0, float("inf"))
    elif (not failed) and nv_flt > 1.0:
        nv_flt = 1.0
    return failed, ad_flt, rel_flt, nv_flt
