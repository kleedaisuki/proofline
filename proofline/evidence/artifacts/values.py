"""Shared finite-number, exact-decimal and artifact source handling."""

from __future__ import annotations

import decimal
import math
import os
import re
import sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any

_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
_PLAIN_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _sanitize_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, int):
        if obj.bit_length() <= 64:
            return obj
        max_digits = getattr(sys, "get_int_max_str_digits", lambda: 4300)()
        if max_digits > 0:
            safe_bits = max(64, int((max_digits - 16) * 3.32))
            if obj.bit_length() > safe_bits:
                try:
                    str(obj)
                except ValueError:
                    return _fmt_int_safe(obj)
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, decimal.Decimal):
        try:
            f = float(obj)
            return f if math.isfinite(f) else None
        except OverflowError:
            return None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {
            (
                k
                if isinstance(k, str)
                else (_fmt_int_safe(k) if isinstance(k, int) and not isinstance(k, bool) else _fmt_val_safe(k))
            ): _sanitize_json(v)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, set):
        return [_sanitize_json(v) for v in sorted(obj, key=_fmt_val_safe)]
    return _fmt_val_safe(obj)


def _finite_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        try:
            f = float(val)
        except OverflowError:
            return None
        return f if math.isfinite(f) else None
    return None


def _valid_pct_domain(val: Any, *, allow_above_100: bool = False) -> float | None:
    f = _finite_float_or_none(val)
    if f is None or f < 0.0:
        return None
    hi = 300.0 if allow_above_100 else 100.0
    return f if f <= hi else None


def _valid_regs_domain(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return int(val) if 1 <= val <= 255 else None
    if isinstance(val, float):
        if not math.isfinite(val) or abs(val - round(val)) > 1e-6:
            return None
        iv = int(round(val))
        return iv if 1 <= iv <= 255 else None
    return None


def _strict_nonneg_int(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        return None
    return int(val)


def _valid_nonneg_domain(val: Any) -> float | None:
    f = _finite_float_or_none(val)
    return f if (f is not None and f >= 0.0) else None


def _looks_like_file_path(src: str) -> bool:
    s = src.strip()
    if not s or "\n" in s or "\r" in s or "\x00" in s or len(s) > 512:
        return False
    # Inline SASS address/comment prefixes (e.g. `/*0000*/ EXIT`) are disassembly text, never file paths!
    if s.lstrip().startswith("/*"):
        return False
    low = s.lower()
    if low.endswith((".csv", ".sass", ".asm", ".txt", ".log", ".ptx", ".cubin", ".json")):
        if "," in s or ";" in s:
            return False
        return True
    if os.path.sep in s or "/" in s:
        if "," in s or ";" in s:
            return False
        return True
    return False


def _load_text_source(source: str | Path, kind_label: str) -> tuple[str, str | None]:
    """Load text from a Path/file path or raw string; fail closed if an explicit path does not exist."""
    if isinstance(source, Path):
        if not source.is_file():
            raise FileNotFoundError(f"{kind_label} file not found: {source}")
        return source.read_text(encoding="utf-8", errors="replace"), str(source)
    if not isinstance(source, str):
        raise TypeError(f"{kind_label} must be a file path or string, got {type(source).__name__}")
    s = source.strip()
    if not s:
        return "", None
    if "\n" not in s and "\r" not in s and "\x00" not in s and len(s) <= 4096:
        p = Path(s)
        is_existing = False
        try:
            is_existing = p.is_file()
        except OSError:
            is_existing = False
        if is_existing:
            return p.read_text(encoding="utf-8", errors="replace"), str(p)
        if _looks_like_file_path(s):
            raise FileNotFoundError(f"{kind_label} file not found: {s}")
    return source, None


def _norm_arch_exact(arch: str) -> str:
    """Normalize architecture tag preserving architecture-specific suffixes (`sm_90` != `sm_90a`, `sm_100` != `sm_100f`)."""
    return arch.strip().lower().replace("_", "")


_SCI_EXP_RE = re.compile(r"[eE]([+-]?\d+)$")


def _fmt_int_safe(n: int) -> str:
    """Format arbitrary-precision Python ints safely respecting active `sys.get_int_max_str_digits()`."""
    if n < 0:
        return "-" + _fmt_int_safe(-n)
    max_digits = getattr(sys, "get_int_max_str_digits", lambda: 4300)()
    # 0 means unlimited; otherwise keep safe margin below max_digits (~3.3219 bits/digit)
    safe_bits = 3322 if max_digits == 0 else max(64, int((max_digits - 16) * 3.32))
    if n.bit_length() <= safe_bits:
        try:
            return str(n)
        except ValueError:
            pass
    shift = n.bit_length() - 53
    top = n >> shift
    log10_val = math.log10(top) + shift * math.log10(2.0)
    exp = int(math.floor(log10_val))
    mant = 10.0 ** (log10_val - exp)
    return f"~{mant:.3f}e+{exp}"


def _fmt_val_safe(v: Any) -> str:
    """Format arbitrary values safely in error messages/notes without triggering int-to-str digit limits."""
    if isinstance(v, bool) or v is None:
        return repr(v)
    if isinstance(v, int):
        return _fmt_int_safe(v)
    if isinstance(v, Fraction):
        return _fmt_frac_safe(v)
    if isinstance(v, (float, str)):
        return repr(v)
    try:
        return repr(v)
    except ValueError:
        return f"<{type(v).__name__}>"


def _fmt_frac_safe(val: Fraction, *, high_precision: bool = False) -> str:
    """Format Fraction safely without risking huge decimal string conversion errors."""
    try:
        f = float(val)
        if math.isfinite(f) and (val == 0 or f != 0.0):
            return f"{f:.17g}" if high_precision else f"{f:.6g}"
    except OverflowError:
        pass
    return f"{_fmt_int_safe(val.numerator)}/{_fmt_int_safe(val.denominator)}"


def _parse_number_strict(raw: Any) -> tuple[Fraction | None, bool]:
    """Parse strict US/POSIX numeric string into exact `Fraction` (zero float rounding drift, bounded exponent)."""
    if raw is None or isinstance(raw, bool):
        return None, False
    if isinstance(raw, int):
        try:
            f_i = float(raw)
        except OverflowError:
            return None, False
        if not math.isfinite(f_i):
            return None, False
        return Fraction(raw), False
    if isinstance(raw, float):
        if not math.isfinite(raw):
            return None, False
        return Fraction.from_float(raw), False
    s = str(raw).strip()
    if not s or len(s) > 256:
        return None, False
    return _parse_decimal(s)


@lru_cache(maxsize=2048)
def _parse_decimal(s: str) -> tuple[Fraction | None, bool]:
    """Counter values repeat across launches; cache bounded, context-free lexemes only."""
    low: str = s.lower()
    if low in ("n/a", "na", "nan", "inf", "-inf", "+inf", "none", "null", "-", "—"):
        return None, False
    had_pct = False
    if s.endswith("%"):
        had_pct = True
        s = s[:-1].strip()
    if _THOUSANDS_RE.match(s):
        s_clean = s.replace(",", "")
    elif _PLAIN_NUM_RE.match(s):
        s_clean = s
    else:
        return None, False
    # Reject extreme positive OR negative exponents (e.g. `1e-5000`, `1e999999`) before Fraction construction
    m_exp = _SCI_EXP_RE.search(s_clean)
    if m_exp is not None:
        try:
            if abs(int(m_exp.group(1))) > 300:
                return None, False
        except ValueError:
            return None, False
    try:
        f_chk = float(s_clean)
        if not math.isfinite(f_chk):
            return None, False
        frac = Fraction(s_clean)
    except (ValueError, OverflowError, ZeroDivisionError):
        return None, False
    # Reject non-zero values that underflow to 0.0 in IEEE-754 float64 (e.g. `1e-400` masking positive counts)
    if f_chk == 0.0 and frac != 0:
        return None, False
    return frac, had_pct


def _frac_to_finite_float(val: Fraction) -> float | None:
    try:
        f = float(val)
    except OverflowError:
        return None
    if not math.isfinite(f):
        return None
    if f == 0.0 and val != 0:
        return None
    return f


def _safe_sectors_per_req(sec: Any, req: Any) -> tuple[float | None, str | None]:
    """Single shared sectors/request ratio helper catching BOTH float64 overflow AND positive-numerator underflow to 0.0."""
    if sec is None or req is None:
        return None, None
    try:
        sf = float(sec)
        rf = float(req)
    except (TypeError, ValueError, OverflowError):
        return None, "invalid numeric operands"
    if not (math.isfinite(sf) and math.isfinite(rf)) or rf <= 0.0 or sf < 0.0:
        return None, None
    raw = sf / rf
    if not math.isfinite(raw):
        return None, "overflowed float64"
    if sf > 0.0 and raw == 0.0:
        return None, "underflowed to 0.0"
    return raw, None
