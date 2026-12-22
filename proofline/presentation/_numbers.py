"""Exact metric arithmetic and lossless display codecs shared by output formats."""

from __future__ import annotations

import math
from decimal import ROUND_HALF_EVEN, Context, Decimal
from fractions import Fraction
from typing import Any


def _exact_nonneg_fraction(val: Any) -> Fraction | None:
    """Convert non-negative finite int/float (never bool) into an exact rational `Fraction`."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if isinstance(val, int):
        return Fraction(val) if val >= 0 else None
    if not math.isfinite(val) or val < 0.0:
        return None
    return Fraction(val)


def _exact_finite_fraction(val: Any) -> Fraction | None:
    """Convert any finite int/float (never bool) into an exact rational `Fraction`."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if isinstance(val, int):
        return Fraction(val)
    if not math.isfinite(val):
        return None
    return Fraction(val)


def _finite_pos_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        fv = float(val)
    except OverflowError:
        return None
    if not math.isfinite(fv) or fv <= 0.0:
        return None
    return fv


def _finite_nonneg_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        fv = float(val)
    except OverflowError:
        return None
    if not math.isfinite(fv) or fv < 0.0:
        return None
    return fv


_SUBNORMAL_MIN = 2.2250738585072014e-308


def _safe_tflops(w_flops: float, t_us: float | None) -> float | None:
    """Compute TFLOP/s without intermediate overflow OR subnormal double-rounding."""
    if t_us is None or not math.isfinite(t_us) or t_us <= 0.0 or not math.isfinite(w_flops) or w_flops <= 0.0:
        return None
    if 1e-290 <= w_flops <= 1e290 and 1e-290 <= t_us <= 1e290:
        q1 = (w_flops / t_us) if t_us >= 1.0 else (w_flops / 1e6)
        if math.isfinite(q1) and q1 >= _SUBNORMAL_MIN:
            tf = (q1 / 1e6) if t_us >= 1.0 else (q1 / t_us)
            if math.isfinite(tf) and tf >= _SUBNORMAL_MIN:
                return tf
    try:
        tf_ex = float(Fraction.from_float(w_flops) / (Fraction.from_float(t_us) * 1_000_000))
        return tf_ex if (math.isfinite(tf_ex) and tf_ex > 0.0) else None
    except (OverflowError, ZeroDivisionError):
        return None


def _safe_scaled_ratio(num: float, den: float, mult: float) -> float | None:
    """Compute `(num / den) * mult` without pre-scaling overflow or intermediate subnormal loss."""
    if not (math.isfinite(num) and math.isfinite(den) and math.isfinite(mult)) or num <= 0.0 or den <= 0.0 or mult <= 0.0:
        return None
    if 1e-290 <= num <= 1e290 and 1e-290 <= den <= 1e290 and 1e-290 <= mult <= 1e290:
        q1 = num / den
        if math.isfinite(q1) and q1 >= _SUBNORMAL_MIN:
            val = q1 * mult
            if math.isfinite(val) and val >= _SUBNORMAL_MIN:
                return val
    try:
        ex = float((Fraction.from_float(num) / Fraction.from_float(den)) * Fraction.from_float(mult))
        return ex if (math.isfinite(ex) and ex > 0.0) else None
    except (OverflowError, ZeroDivisionError):
        return None


_INT_STR_SAFE_BITS = 13000  # 2**13000 ~ 10**3913, safely below Python 3.11+ 4300-digit int->str limit


def _format_hex_int(iv: int) -> str:
    return f"-{hex(-iv)}" if iv < 0 else hex(iv)


def _format_safe_int(iv: int, *, sig_sci: int = 6) -> str:
    """Render arbitrary-precision Python int without hitting Python 3.11+ 4300-digit int->str ValueError."""
    if iv.bit_length() <= _INT_STR_SAFE_BITS:
        return str(iv)
    d_iv = _fraction_to_decimal(Fraction(iv), prec=max(18, sig_sci + 12))
    return f"{d_iv:.{sig_sci}e}"


def _safe_cell_str(v: Any) -> str:
    if isinstance(v, int) and not isinstance(v, bool):
        return _format_safe_int(v)
    if isinstance(v, dict) and v.get("encoding") == "hex_int" and isinstance(v.get("value"), str):
        try:
            return _format_safe_int(_parse_int_dec_or_hex(v["value"]))
        except ValueError:
            return str(v.get("value"))
    return str(v)


def _encode_json_safe_int(v: int | float | None) -> tuple[Any, bool]:
    """Keep normal ints intact; encode >3900-digit ints losslessly with hex_int metadata so json.dumps never raises ValueError."""
    if isinstance(v, int) and not isinstance(v, bool) and v.bit_length() > _INT_STR_SAFE_BITS:
        return {"encoding": "hex_int", "value": _format_hex_int(v)}, True
    return v, False


def _decode_json_safe_num(v: Any) -> int | float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, dict) and v.get("encoding") == "hex_int" and isinstance(v.get("value"), str):
        try:
            return _parse_int_dec_or_hex(v["value"])
        except ValueError:
            return None
    return None


def _format_exact_frac_str(fr: Fraction) -> str:
    """Serialize exact rational without hitting Python 3.11+ 4300-digit decimal conversion ValueError."""
    n, d = fr.numerator, fr.denominator
    if n.bit_length() <= _INT_STR_SAFE_BITS and d.bit_length() <= _INT_STR_SAFE_BITS:
        return f"{n}/{d}"
    return f"{_format_hex_int(n)}/{_format_hex_int(d)}"


def _parse_int_dec_or_hex(s: str) -> int:
    s_st = s.strip()
    if s_st.startswith(("0x", "-0x", "+0x", "0X", "-0X", "+0X")):
        return int(s_st, 16)
    return int(s_st, 10)


def _parse_exact_frac_str(raw: Any) -> Fraction | None:
    if not isinstance(raw, str) or "/" not in raw:
        return None
    parts = raw.split("/", 1)
    try:
        return Fraction(_parse_int_dec_or_hex(parts[0]), _parse_int_dec_or_hex(parts[1]))
    except (ValueError, ZeroDivisionError):
        return None


def _fraction_to_decimal(fr: Fraction, prec: int = 50) -> Decimal:
    ctx = Context(prec=prec, rounding=ROUND_HALF_EVEN, Emin=-999999999, Emax=999999999)
    n, d = fr.numerator, fr.denominator
    if n == 0:
        return Decimal(0)
    if n.bit_length() <= _INT_STR_SAFE_BITS and d.bit_length() <= _INT_STR_SAFE_BITS:
        return ctx.divide(Decimal(n), Decimal(d))
    # Huge rational (>~3900 digits): scale via exact integer arithmetic into a small `prec+4`-digit quotient (no int->str limit hit!)
    an = abs(n)
    exp10 = int(math.floor((an.bit_length() - d.bit_length()) * math.log10(2.0)))
    shift = (prec + 4) - exp10
    if shift >= 0:
        q_int, rem = divmod(an * (10 ** shift), d)
    else:
        denom_s = d * (10 ** (-shift))
        q_int, rem = divmod(an, denom_s)
    # Round-to-nearest-even using exact remainder
    twice_rem = rem * 2
    denom_eff = d if shift >= 0 else (d * (10 ** (-shift)))
    if twice_rem > denom_eff or (twice_rem == denom_eff and (q_int & 1)):
        q_int += 1
    signed_q = -q_int if n < 0 else q_int
    # Scale inside private guard-digit Context so ambient 28-digit Decimal context NEVER truncates precision
    guard_ctx = Context(prec=prec + 16, rounding=ROUND_HALF_EVEN, Emin=-999999999, Emax=999999999)
    scaled = guard_ctx.scaleb(Decimal(signed_q), Decimal(-shift))
    return ctx.plus(scaled)


def _sanitize_html_json(v: Any) -> Any:
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, int):
        return _format_safe_int(v) if v.bit_length() > _INT_STR_SAFE_BITS else v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {_safe_cell_str(k): _sanitize_html_json(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_sanitize_html_json(val) for val in v]
    return _safe_cell_str(v)


def _fmt_num(val: Any, fmt: str = ".2f", fallback: str = "n/a") -> str:
    if val is None or isinstance(val, bool):
        return fallback
    if isinstance(val, int) and val.bit_length() > _INT_STR_SAFE_BITS:
        return _format_safe_int(val)
    if isinstance(val, (int, float)):
        try:
            f = float(val)
            if not math.isfinite(f):
                return fallback
            s = format(f, fmt)
            if f != 0.0:
                try:
                    if float(s.strip()) == 0.0:
                        return f"{f:.2e}"
                except ValueError:
                    pass
            return s
        except (OverflowError, TypeError, ValueError):
            return fallback
    return _safe_cell_str(val)


def _safe_int(val: Any, default: int | None = None) -> int | None:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, float) and math.isfinite(val):
        return int(round(val))
    return default
