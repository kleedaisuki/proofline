"""
_fp_bounds -- Inductive Floating-Point Round-Off Bound Engine (TensorLean Section 4.4).

Extracted from `ptx_verify.py` so lightweight solvers (`schedule_solver`, `fusion_blueprint`,
`op_autoopt`) can call `infer_fp_error_bound` without parsing the full PTX/Z3/Lean verifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
import math
from typing import Any

_FP_FORMAT_PARAMS: dict[str, dict[str, Any]] = {
    "fp64": {
        "u": 2.0**-53, "min_normal": 2.0**-1022, "sub_floor": 2.0**-1074,
        "sub_step_exp": -1074,
        "max_val": 1.7976931348623157e308, "sig_bits": 53, "min_normal_exp": -1022,
    },
    "fp32": {
        "u": 2.0**-24, "min_normal": 2.0**-126, "sub_floor": 2.0**-150,
        "sub_step_exp": -149,
        "max_val": 3.4028234663852886e38, "sig_bits": 24, "min_normal_exp": -126,
    },
    "tf32": {
        "u": 2.0**-11, "min_normal": 2.0**-126, "sub_floor": 2.0**-137,
        "sub_step_exp": -136,
        "max_val": 3.4028234663852886e38, "sig_bits": 11, "min_normal_exp": -126,
    },
    "fp16": {
        "u": 2.0**-11, "min_normal": 2.0**-14, "sub_floor": 2.0**-25,
        "sub_step_exp": -24,
        "max_val": 65504.0, "sig_bits": 11, "min_normal_exp": -14,
    },
    "bf16": {
        "u": 2.0**-8, "min_normal": 2.0**-126, "sub_floor": 2.0**-134,
        "sub_step_exp": -133,
        "max_val": 3.3895313892515355e38, "sig_bits": 8, "min_normal_exp": -126,
    },
    "fp8_e4m3": {
        "u": 2.0**-4, "min_normal": 2.0**-6, "sub_floor": 2.0**-10,
        "sub_step_exp": -9,
        "max_val": 448.0, "sig_bits": 4, "min_normal_exp": -6,
    },
    "fp8_e5m2": {
        "u": 2.0**-3, "min_normal": 2.0**-14, "sub_floor": 2.0**-17,
        "sub_step_exp": -16,
        "max_val": 57344.0, "sig_bits": 3, "min_normal_exp": -14,
    },
    "fp4": {
        "u": 2.0**-2, "min_normal": 1.0, "sub_floor": 0.25,
        "sub_step_exp": -1,
        "max_val": 6.0, "sig_bits": 2, "min_normal_exp": 0,
    },
}

_CANON_DTYPE: dict[str, str] = {
    "f64": "fp64", "fp64": "fp64", "float64": "fp64",
    "f32": "fp32", "fp32": "fp32", "float32": "fp32",
    "tf32": "tf32",
    "f16": "fp16", "fp16": "fp16", "float16": "fp16", "half": "fp16",
    "bf16": "bf16", "bfloat16": "bf16",
    "fp8": "fp8_e4m3", "fp8_e4m3": "fp8_e4m3", "e4m3": "fp8_e4m3", "e4m3fn": "fp8_e4m3",
    "fp8_e5m2": "fp8_e5m2", "e5m2": "fp8_e5m2",
    "fp4": "fp4", "e2m1": "fp4",
}

_MAX_INPUT_BOUND = 1e150
_MAX_REDUCTION_LEN = 10**12


def _ensure_json_finite(obj: Any) -> Any:
    """Recursively verify that no float in `obj` is NaN or Inf (strict allow_nan=False)."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite numeric value in ptx_verify output: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {k: _ensure_json_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_ensure_json_finite(v) for v in obj]
    if isinstance(obj, tuple):
        return [_ensure_json_finite(v) for v in obj]
    return obj



def _normalize_fp_dtype(dtype: str, param_name: str = "dtype") -> str:
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"{param_name} must be a non-empty string, got {dtype!r}")
    key = dtype.strip().lower()
    if key not in _CANON_DTYPE:
        raise ValueError(
            f"Unknown {param_name} {dtype!r}; supported: fp64, fp32, tf32, fp16, bf16, fp8, fp8_e4m3, fp8_e5m2, fp4"
        )
    return _CANON_DTYPE[key]


def _validate_positive_int(val: Any, name: str, *, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    if max_val is not None and val > max_val:
        raise ValueError(f"{name} exceeds supported upper bound {max_val}, got {val!r}")
    return int(val)


def _validate_input_bound(val: Any, name: str = "input_bound", *, allow_zero: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or (fv < 0.0 if allow_zero else fv <= 0.0):
        cmp_txt = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be finite and {cmp_txt}, got {val!r}")
    if fv > _MAX_INPUT_BOUND:
        raise ValueError(f"{name} exceeds maximum supported magnitude ({_MAX_INPUT_BOUND:g}), got {val!r}")
    return fv


def _validate_spec_tol(spec_tol: dict[str, Any] | None) -> dict[str, Any] | None:
    if spec_tol is None:
        return None
    if not isinstance(spec_tol, dict):
        raise ValueError(f"spec_tol must be a dict or None, got {type(spec_tol).__name__}")

    mode_keys = [k for k in ("mode", "format", "kind") if k in spec_tol]
    if len(mode_keys) > 1:
        raise ValueError(f"conflicting tolerance mode alias keys in spec_tol: {mode_keys}")
    raw_mode = spec_tol[mode_keys[0]] if mode_keys else "allclose"
    if not isinstance(raw_mode, str) or raw_mode.strip().lower() not in ("equal", "allclose", "scaled"):
        raise ValueError(f"spec_tol.mode must be 'equal', 'allclose', or 'scaled', got {raw_mode!r}")
    mode = raw_mode.strip().lower()

    if "scale" in spec_tol and "s" in spec_tol:
        raise ValueError("conflicting tolerance scale alias keys in spec_tol: ['scale', 's']")

    if mode == "equal":
        allowed = set(mode_keys)
    elif mode == "allclose":
        allowed = set(mode_keys) | {"atol", "rtol"}
    else:  # scaled
        allowed = set(mode_keys) | {"tol", "floor", "scale", "s"}

    extra = set(spec_tol.keys()) - allowed
    if extra:
        raise ValueError(f"unsupported or mode-irrelevant spec_tol field(s) for mode={mode!r}: {sorted(extra)}")

    def _num(key: str, default: float) -> float:
        v = spec_tol.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
            raise ValueError(f"spec_tol.{key} must be a finite number >= 0, got {v!r}")
        return float(v)

    if mode == "equal":
        return {"mode": "equal"}
    if mode == "allclose":
        return {"mode": "allclose", "atol": _num("atol", 1e-2), "rtol": _num("rtol", 1e-2)}

    scale_val: float | None = None
    scale_key = "scale" if "scale" in spec_tol else ("s" if "s" in spec_tol else None)
    if scale_key is not None and spec_tol[scale_key] is not None:
        sv = spec_tol[scale_key]
        if isinstance(sv, bool) or not isinstance(sv, (int, float)) or not math.isfinite(float(sv)) or float(sv) < 0.0:
            raise ValueError(f"spec_tol.{scale_key} must be a finite number >= 0, got {sv!r}")
        scale_val = float(sv)
    return {
        "mode": "scaled",
        "tol": _num("tol", 1e-2),
        "floor": _num("floor", 1e-5),
        "scale": scale_val,
    }



# ---------------------------------------------------------------------------
# Pillar 3: Sound Inductive Floating-Point Round-Off Bound Engine (Section 4.4)
# ---------------------------------------------------------------------------


@dataclass
class _FPState:
    """Abstract inductive floating-point value enclosure + affine error coefficients."""

    lo: float | None
    hi: float | None
    atol: float | None
    rtol: float | None
    dtype: str
    may_overflow: bool = False
    domain_valid: bool = True
    domain_issue: str | None = None
    exact_point: bool = False
    exact_frac: Fraction | None = None
    proved_inexact: bool = False
    proved_invalid: bool = False


def _outward_float_bounds(val: Fraction) -> tuple[float, float]:
    """Convert an exact `Fraction` to outward-rounded IEEE-754 float64 bounds `[lo, hi]` enclosing `val`."""
    try:
        fv = float(val)
    except OverflowError:
        return (-math.inf, -math.inf) if val < 0 else (math.inf, math.inf)
    if not math.isfinite(fv):
        return fv, fv
    qfv = Fraction(fv)
    if qfv == val:
        return fv, fv
    if qfv < val:
        return fv, math.nextafter(fv, math.inf)
    return math.nextafter(fv, -math.inf), fv


def _fp_invalid(
    dtype: str,
    issue: str,
    *,
    may_overflow: bool = False,
    lo: float | None = None,
    hi: float | None = None,
    proved_invalid: bool = False,
) -> _FPState:
    safe_lo = float(lo) if (lo is not None and math.isfinite(lo)) else None
    safe_hi = float(hi) if (hi is not None and math.isfinite(hi)) else None
    return _FPState(
        lo=safe_lo,
        hi=safe_hi,
        atol=None,
        rtol=None,
        dtype=dtype,
        may_overflow=may_overflow,
        domain_valid=False,
        domain_issue=issue,
        exact_point=False,
        exact_frac=None,
        proved_inexact=False,
        proved_invalid=proved_invalid,
    )


def _fraction_is_exact_in_dtype(val: Fraction, dt: str, *, ftz_out: bool = False) -> bool:
    """Exact rational check whether `val` is representable without rounding (or FTZ flush) in `dt`."""
    if val == 0:
        return True
    p = _FP_FORMAT_PARAMS[dt]
    aval = abs(val)
    if aval > Fraction(p["max_val"]):
        return False
    if ftz_out and aval < Fraction(p["min_normal"]):
        # Output FTZ flushes every nonzero subnormal to zero -> strictly inexact!
        return False
    den = aval.denominator
    # Binary floating-point numbers MUST have power-of-2 denominator!
    if den & (den - 1) != 0:
        return False
    num = aval.numerator
    # Strip trailing binary zeros from numerator so `num` is odd
    tz = (num & -num).bit_length() - 1
    num_odd = num >> tz
    # Effective binary exponent of LSB is `tz - (den.bit_length() - 1)`; MSB is `lsb + num_odd.bit_length() - 1`
    den_pow = den.bit_length() - 1
    lsb_exp = tz - den_pow
    msb_exp = lsb_exp + num_odd.bit_length() - 1
    sig_bits = int(p["sig_bits"])
    min_exp = int(p["min_normal_exp"])
    min_sub_lsb = min_exp - (sig_bits - 1)
    if lsb_exp < min_sub_lsb:
        return False
    return num_odd.bit_length() <= sig_bits


def _is_exact_in_dtype(val: float, dt: str, *, ftz_out: bool = False) -> bool:
    """Return True iff `val` is exactly representable as a finite number in IEEE/custom format `dt`."""
    if not math.isfinite(val):
        return False
    return _fraction_is_exact_in_dtype(Fraction(val), dt, ftz_out=ftz_out)


def _accum_factor(n: int, u: float) -> tuple[float | None, bool]:
    """Universal, strictly monotonic upward-enclosed accumulation factor >= (1 + u)^n - 1 (exact Decimal ceiling)."""
    if n <= 0:
        return 0.0, False
    log_est = float(n) * math.log1p(u)
    if not math.isfinite(log_est) or log_est > 709.0:
        return None, True
    with localcontext() as ctx:
        ctx.prec = 80
        ctx.rounding = ROUND_CEILING
        du = Decimal.from_float(u)
        d_val = (Decimal(1) + du) ** int(n) - Decimal(1)
        try:
            fv = float(d_val)
        except OverflowError:
            return None, True
        if not math.isfinite(fv):
            return None, True
        # Guarantee binary64 representation is >= exact ceiling `d_val`
        if Decimal.from_float(fv) < d_val:
            fv = math.nextafter(fv, math.inf)
        if not math.isfinite(fv):
            return None, True
    return fv, False


def _fp_input_err_envelope(st: _FPState) -> float | None:
    if not st.domain_valid or st.may_overflow or st.lo is None or st.hi is None or st.atol is None or st.rtol is None:
        return None
    mag = max(abs(st.lo), abs(st.hi))
    try:
        err = st.atol + st.rtol * mag
    except OverflowError:
        return None
    return err if math.isfinite(err) else None


def _round_mode_ulp_mult(round_mode: str) -> float:
    rm = (round_mode or "rn").strip().lower()
    if rm in ("rn", "rne", "rni", ""):
        return 1.0
    # Directed rounding modes (.ru, .rd, .rz, .rm, .rp, .rzi, .rmi, .rpi) have max rounding error 2*u = 1 ulp!
    return 2.0


def _fp_apply_rounding(
    lo: float,
    hi: float,
    atol: float,
    rtol: float,
    out_dtype: str,
    *,
    ulp_mult: float = 1.0,
    round_mode: str = "rn",
    ftz_in_err: float = 0.0,
    ftz_out: bool = False,
    exact_point_candidate: bool = False,
    exact_frac: Fraction | None = None,
) -> _FPState:
    """Apply rounding error in `out_dtype`, explicitly checking overflow, output FTZ & exact rational representability."""
    if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(atol) and math.isfinite(rtol) and math.isfinite(ftz_in_err)):
        return _fp_invalid(out_dtype, f"non-finite intermediate value or error in {out_dtype}", may_overflow=True)

    spec = _FP_FORMAT_PARAMS[out_dtype]
    max_val = float(spec["max_val"])
    rm_mult = _round_mode_ulp_mult(round_mode)
    u_eff = float(spec["u"]) * float(ulp_mult) * rm_mult
    # Exact subnormal absolute floor: full subnormal spacing for directed rounding (`.ru/.rd/.rp/.rm/.rz`),
    # half-spacing for `.rn`, rounded UPWARD to a positive representable float64 (>= 2^-1074)! (#72 #4, #73 #3)
    sub_exp = int(spec["sub_step_exp"])
    if ftz_out:
        sub_floor_frac = Fraction(spec["min_normal"])
    elif rm_mult > 1.0:
        sub_floor_frac = Fraction(1, 1 << (-sub_exp)) if sub_exp < 0 else Fraction(1 << sub_exp, 1)
    else:
        e_half = sub_exp - 1
        sub_floor_frac = Fraction(1, 1 << (-e_half)) if e_half < 0 else Fraction(1 << e_half, 1)
    sub_floor = _outward_float_bounds(sub_floor_frac)[1]
    if sub_floor <= 0.0:
        sub_floor = math.nextafter(0.0, math.inf)

    # Outward-round ideal interval `[lo, hi]` whenever an exact rational singleton is known (`Q(1/3)` in `[lo, hi]`! #73 P1)
    if exact_frac is not None and exact_point_candidate:
        lo, hi = _outward_float_bounds(exact_frac)
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return _fp_invalid(
                out_dtype,
                f"overflow: exact magnitude exceeds IEEE float64 / {out_dtype} max_val ({max_val:g})",
                may_overflow=True,
                proved_invalid=True,
            )

    max_ideal = max(abs(lo), abs(hi))
    # Exact IEEE-754 overflow & clamping semantics by rounding mode & sign (#83 P1, #84 #12, #91 #3):
    # - RN (`rn`): overflows iff |x| >= max_val + 0.5 * ulp(max_val); otherwise finite +/-max_val with residual |x| - max_val.
    # - RZ (`rz`): NEVER overflows for finite x; every |x| > max_val rounds to finite +/-max_val with residual |x| - max_val.
    # - RP (`rp`): x > max_val overflows to +inf; x < -max_val rounds to finite -max_val with residual |x| - max_val.
    # - RM (`rm`): x < -max_val overflows to -inf; x > max_val rounds to finite +max_val with residual |x| - max_val.
    rm_low = str(round_mode).strip().lower()
    max_q = Fraction(max_val)
    ulp_max_exp = int(math.floor(math.log2(max_val))) - (int(spec["sig_bits"]) - 1)
    ulp_max_q = Fraction(1 << ulp_max_exp, 1) if ulp_max_exp >= 0 else Fraction(1, 1 << (-ulp_max_exp))
    rn_cutoff_q = max_q + ulp_max_q / 2
    try:
        rn_cutoff_f = float(rn_cutoff_q)
    except OverflowError:
        rn_cutoff_f = math.inf

    if exact_frac is not None and abs(exact_frac) > max_q:
        exact_ovf = (
            (rm_low == "rn" and abs(exact_frac) >= rn_cutoff_q)
            or (rm_low == "rp" and exact_frac > max_q)
            or (rm_low == "rm" and exact_frac < -max_q)
        )
        if exact_ovf:
            cut_lbl = (
                (f"{rn_cutoff_f:g}" if math.isfinite(rn_cutoff_f) else f">{max_val:g}")
                if rm_low == "rn"
                else f"{max_val:g} ({rm_low})"
            )
            return _fp_invalid(
                out_dtype,
                f"overflow: exact magnitude exceeds {out_dtype} overflow threshold ({cut_lbl})",
                may_overflow=True,
                lo=lo,
                hi=hi,
                proved_invalid=True,
            )
        if exact_point_candidate and atol == 0.0 and rtol == 0.0 and ftz_in_err == 0.0 and ulp_mult <= 1.0 and rm_low in ("rn", "rz", "rp", "rm"):
            # Exact finite rounding to `+/- max_val` (e.g. `+/-65505 -> +/-65504` in fp16 RN/RTZ with exact residual `1.0`)!
            res_q = abs(exact_frac) - max_q
            res_hi = _outward_float_bounds(res_q)[1]
            if not math.isfinite(res_hi):
                return _fp_invalid(
                    out_dtype,
                    f"overflow: residual after {rm_low} clamping exceeds host float64 range",
                    may_overflow=True,
                    lo=lo,
                    hi=hi,
                    proved_invalid=False,
                )
            return _FPState(lo, hi, res_hi, 0.0, out_dtype, exact_point=False, exact_frac=None, proved_inexact=True)

    try:
        pert_max = max_ideal * (1.0 + rtol) + atol + ftz_in_err
    except OverflowError:
        return _fp_invalid(
            out_dtype, f"overflow in {out_dtype} (exceeds max_val={max_val:g})",
            may_overflow=True, lo=lo, hi=hi, proved_invalid=(lo == hi and atol == 0.0 and rtol == 0.0 and rm_low != "rz"),
        )
    if not math.isfinite(pert_max) or max_ideal > max_val or pert_max > max_val:
        min_ideal = 0.0 if (lo <= 0.0 <= hi) else min(abs(lo), abs(hi))
        if rm_low == "rz":
            definitely_ovf = False
        elif rm_low == "rp":
            definitely_ovf = bool((math.isfinite(lo) and Fraction(lo) > max_q) or (exact_frac is not None and exact_frac > max_q))
        elif rm_low == "rm":
            definitely_ovf = bool((math.isfinite(hi) and Fraction(hi) < -max_q) or (exact_frac is not None and exact_frac < -max_q))
        else:
            definitely_ovf = bool(
                (math.isfinite(min_ideal) and Fraction(min_ideal) >= rn_cutoff_q)
                or (exact_frac is not None and abs(exact_frac) >= rn_cutoff_q)
            )
        return _fp_invalid(
            out_dtype,
            f"overflow: perturbed magnitude {pert_max:.6g} exceeds {out_dtype} max_val ({max_val:g})",
            may_overflow=True,
            lo=lo,
            hi=hi,
            proved_invalid=definitely_ovf,
        )

    # Exact rational representability check (NEVER relies on pre-rounded host FP64! Fixes #61 #3, #64 #3, #72 #4, #73 #3)
    if (
        exact_point_candidate
        and exact_frac is not None
        and atol == 0.0
        and rtol == 0.0
        and ftz_in_err == 0.0
        and ulp_mult <= 1.0
    ):
        if _fraction_is_exact_in_dtype(exact_frac, out_dtype, ftz_out=ftz_out):
            fv = float(exact_frac)
            return _FPState(fv, fv, 0.0, 0.0, out_dtype, exact_point=True, exact_frac=exact_frac, proved_inexact=False)
        # We PROVED this exact rational value cannot be represented without rounding/FTZ in `out_dtype`!
        # Charge at least the upward-rounded subnormal/FTZ floor (full subnormal step for directed modes!)
        atol_out = max(sub_floor, float(abs(exact_frac)) if (ftz_out and abs(exact_frac) < Fraction(spec["min_normal"])) else 0.0)
        return _FPState(lo, hi, atol_out, u_eff, out_dtype, exact_point=False, exact_frac=None, proved_inexact=True)

    atol_out = (1.0 + u_eff) * (atol + ftz_in_err) + sub_floor
    rtol_out = rtol + u_eff + rtol * u_eff
    if not (math.isfinite(atol_out) and math.isfinite(rtol_out)):
        return _fp_invalid(out_dtype, f"error bound overflow in {out_dtype}", may_overflow=True, lo=lo, hi=hi)
    return _FPState(lo, hi, atol_out, rtol_out, out_dtype, exact_point=False, exact_frac=None, proved_inexact=False)


def _ftz_subnormal_delta(st: _FPState, ftz: bool) -> float:
    """Maximum input perturbation if FTZ flushes a subnormal operand in `st` to zero (MATH-16)."""
    if not ftz or st.lo is None or st.hi is None:
        return 0.0
    mn = float(_FP_FORMAT_PARAMS[st.dtype]["min_normal"])
    if st.lo < mn and st.hi > -mn:
        return mn
    return 0.0


def _fp_step_op(
    op_name: str,
    inputs: list[_FPState],
    out_dtype: str,
    *,
    ftz: bool = False,
    round_mode: str = "rn",
) -> _FPState:
    """Inductive FP error transfer for a single op (Section 4.4 Eqs. 1-7 + exact rational/domain/overflow/FTZ checks)."""
    op = op_name.strip().lower()

    for inp in inputs:
        if not inp.domain_valid or inp.may_overflow or inp.lo is None or inp.hi is None or inp.atol is None or inp.rtol is None:
            return _fp_invalid(
                out_dtype,
                inp.domain_issue or f"propagated invalid/overflow state into {op}",
                may_overflow=inp.may_overflow,
                proved_invalid=inp.proved_invalid,
            )

    if op in ("add", "sub"):
        if len(inputs) != 2:
            raise ValueError(f"FP op '{op}' requires 2 inputs, got {len(inputs)}")
        a, b = inputs
        # Exact rational outward-bounded interval endpoints prevent catastrophic FP64 host cancellation! (#84 #8)
        lo_q = (Fraction(a.lo) + Fraction(b.lo)) if op == "add" else (Fraction(a.lo) - Fraction(b.hi))
        hi_q = (Fraction(a.hi) + Fraction(b.hi)) if op == "add" else (Fraction(a.hi) - Fraction(b.lo))
        lo = _outward_float_bounds(lo_q)[0]
        hi = _outward_float_bounds(hi_q)[1]
        ea = _fp_input_err_envelope(a)
        eb = _fp_input_err_envelope(b)
        if ea is None or eb is None:
            return _fp_invalid(out_dtype, f"input error envelope overflow in {op}", may_overflow=True)
        ftz_err = _ftz_subnormal_delta(a, ftz) + _ftz_subnormal_delta(b, ftz)
        ex_f = (a.exact_frac + b.exact_frac if op == "add" else a.exact_frac - b.exact_frac) if (a.exact_frac is not None and b.exact_frac is not None and ftz_err == 0.0) else None
        exact_pt = bool(a.exact_point and b.exact_point and ex_f is not None)
        return _fp_apply_rounding(
            lo, hi, ea + eb, 0.0, out_dtype,
            round_mode=round_mode, ftz_in_err=ftz_err, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )

    if op == "mul":
        if len(inputs) != 2:
            raise ValueError(f"FP op 'mul' requires 2 inputs, got {len(inputs)}")
        a, b = inputs
        qa_lo, qa_hi = Fraction(a.lo), Fraction(a.hi)
        qb_lo, qb_hi = Fraction(b.lo), Fraction(b.hi)
        q_corners = [qa_lo * qb_lo, qa_lo * qb_hi, qa_hi * qb_lo, qa_hi * qb_hi]
        lo = _outward_float_bounds(min(q_corners))[0]
        hi = _outward_float_bounds(max(q_corners))[1]
        ma, mb = max(abs(a.lo), abs(a.hi)), max(abs(b.lo), abs(b.hi))
        fa = _ftz_subnormal_delta(a, ftz)
        fb = _ftz_subnormal_delta(b, ftz)
        da = a.atol + fa
        db = b.atol + fb
        try:
            atol_in = da * mb + db * ma + da * db + da * b.rtol * mb + db * a.rtol * ma
            rtol_in = a.rtol + b.rtol + a.rtol * b.rtol
        except OverflowError:
            return _fp_invalid(out_dtype, "error overflow in mul", may_overflow=True)
        ex_f = (a.exact_frac * b.exact_frac) if (a.exact_frac is not None and b.exact_frac is not None and fa == 0.0 and fb == 0.0) else None
        exact_pt = bool(a.exact_point and b.exact_point and ex_f is not None)
        return _fp_apply_rounding(
            lo, hi, atol_in, rtol_in, out_dtype,
            round_mode=round_mode, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )

    if op == "fma":
        if len(inputs) != 3:
            raise ValueError(f"FP op 'fma' requires 3 inputs, got {len(inputs)}")
        a, b, c = inputs
        # Exact rational fused product + addend outward endpoints so `fma(1+2^-27, 1-2^-27, -1)` never collapses to `[0, 0]`! (#84 #8)
        qa_lo, qa_hi = Fraction(a.lo), Fraction(a.hi)
        qb_lo, qb_hi = Fraction(b.lo), Fraction(b.hi)
        qc_lo, qc_hi = Fraction(c.lo), Fraction(c.hi)
        q_corners = [qa_lo * qb_lo, qa_lo * qb_hi, qa_hi * qb_lo, qa_hi * qb_hi]
        lo = _outward_float_bounds(min(q_corners) + qc_lo)[0]
        hi = _outward_float_bounds(max(q_corners) + qc_hi)[1]
        ma, mb, mc = max(abs(a.lo), abs(a.hi)), max(abs(b.lo), abs(b.hi)), max(abs(c.lo), abs(c.hi))
        fa = _ftz_subnormal_delta(a, ftz)
        fb = _ftz_subnormal_delta(b, ftz)
        fc = _ftz_subnormal_delta(c, ftz)
        da = a.atol + fa
        db = b.atol + fb
        dc = c.atol + fc
        try:
            prod_err = da * mb + db * ma + da * db + (a.rtol + b.rtol + a.rtol * b.rtol) * (ma * mb) + da * b.rtol * mb + db * a.rtol * ma
            c_err = dc + c.rtol * mc
        except OverflowError:
            return _fp_invalid(out_dtype, "error overflow in fma", may_overflow=True)
        ex_f = (
            a.exact_frac * b.exact_frac + c.exact_frac
            if (a.exact_frac is not None and b.exact_frac is not None and c.exact_frac is not None and fa == 0.0 and fb == 0.0 and fc == 0.0)
            else None
        )
        exact_pt = bool(a.exact_point and b.exact_point and c.exact_point and ex_f is not None)
        return _fp_apply_rounding(
            lo, hi, prod_err + c_err, 0.0, out_dtype,
            round_mode=round_mode, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )

    if op == "cvt":
        if len(inputs) != 1:
            raise ValueError(f"FP op 'cvt' requires 1 input, got {len(inputs)}")
        x = inputs[0]
        src_p = _FP_FORMAT_PARAMS[x.dtype]
        dst_p = _FP_FORMAT_PARAMS[out_dtype]
        fx = _ftz_subnormal_delta(x, ftz)
        # Never take lossless shortcut if exact rational literal is NOT representable in out_dtype (e.g. cvt([2**53+1], "fp64")! #73 #4)
        frac_exact_dst = (x.exact_frac is None) or _fraction_is_exact_in_dtype(x.exact_frac, out_dtype, ftz_out=ftz)
        if (
            fx == 0.0
            and not ftz
            and frac_exact_dst
            and dst_p["sig_bits"] >= src_p["sig_bits"]
            and dst_p["max_val"] >= src_p["max_val"]
            and dst_p["min_normal_exp"] <= src_p["min_normal_exp"]
        ):
            return _FPState(x.lo, x.hi, x.atol, x.rtol, out_dtype, exact_point=x.exact_point, exact_frac=x.exact_frac, proved_inexact=x.proved_inexact)
        ex_f = x.exact_frac if (x.exact_frac is not None and fx == 0.0) else None
        exact_pt = bool(x.exact_point and ex_f is not None)
        return _fp_apply_rounding(
            x.lo, x.hi, x.atol, x.rtol, out_dtype,
            round_mode=round_mode, ftz_in_err=fx, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )

    if op in ("exp", "ex2_approx"):
        if len(inputs) != 1:
            raise ValueError(f"FP op '{op}' requires 1 input, got {len(inputs)}")
        x = inputs[0]
        fx = _ftz_subnormal_delta(x, ftz)
        dx = x.atol + x.rtol * max(abs(x.lo), abs(x.hi)) + fx
        base_log = math.log(2.0) if op == "ex2_approx" else 1.0
        work_dt = "fp32" if op == "ex2_approx" else out_dtype
        max_val_work = float(_FP_FORMAT_PARAMS[work_dt]["max_val"])
        max_arg = math.log(max_val_work) / base_log
        if (x.hi + dx) > max_arg:
            return _fp_invalid(
                out_dtype,
                f"{op} upper argument {x.hi + dx:.6g} overflows {work_dt} (limit {max_arg:.4g})",
                may_overflow=True,
            )
        try:
            if op == "ex2_approx":
                # Evaluate exact powers of 2 via math.ldexp (fixes MATH-03: ex2_approx(100) has lo == 2**100 == hi!)
                if x.lo == math.floor(x.lo) and -1074 <= int(x.lo) <= 1023:
                    lo = math.ldexp(1.0, int(x.lo))
                else:
                    lo = math.nextafter(2.0 ** x.lo, -math.inf) if x.lo > -1074.0 else 0.0
                if x.hi == math.floor(x.hi) and -1074 <= int(x.hi) <= 1023:
                    hi = math.ldexp(1.0, int(x.hi))
                else:
                    hi = math.nextafter(2.0 ** x.hi, math.inf)
            else:
                lo = 1.0 if x.lo == 0.0 else (math.nextafter(math.exp(x.lo), -math.inf) if x.lo > -745.0 else 0.0)
                hi = 1.0 if x.hi == 0.0 else math.nextafter(math.exp(x.hi), math.inf)
            lo = max(0.0, lo)
            if base_log * dx > 700.0:
                return _fp_invalid(out_dtype, f"{op} error amplification overflows", may_overflow=True)
            rel_amp = math.expm1(base_log * dx)
            abs_err_in = hi * rel_amp
        except OverflowError:
            return _fp_invalid(out_dtype, f"{op} evaluation overflow", may_overflow=True)
        ulp_m = 2.0 if op == "ex2_approx" else 1.0
        st = _fp_apply_rounding(lo, hi, abs_err_in, 0.0, work_dt, ulp_mult=ulp_m, round_mode=round_mode, ftz_out=ftz)
        if op == "ex2_approx" and out_dtype != "fp32" and st.domain_valid:
            st = _fp_step_op("cvt", [st], out_dtype, ftz=ftz, round_mode=round_mode)
        return st

    if op in ("rcp", "rcp_approx"):
        if len(inputs) != 1:
            raise ValueError(f"FP op '{op}' requires 1 input, got {len(inputs)}")
        x = inputs[0]
        fx = _ftz_subnormal_delta(x, ftz)
        dx = x.atol + x.rtol * max(abs(x.lo), abs(x.hi)) + fx
        pert_lo = x.lo - dx
        pert_hi = x.hi + dx
        if pert_lo <= 0.0 <= pert_hi:
            return _fp_invalid(
                out_dtype,
                f"{op} denominator perturbed interval [{pert_lo:.6g}, {pert_hi:.6g}] contains zero",
                may_overflow=True,
                proved_invalid=(x.lo == 0.0 and x.hi == 0.0),
            )
        try:
            lo, hi = sorted((1.0 / x.lo, 1.0 / x.hi))
            if dx == 0.0:
                # Avoid underflow of `d_ideal_min * d_pert_min` on tiny finite denominators like 1e-200! (#64 #4)
                err_in = 0.0
            else:
                d_pert_min = min(abs(pert_lo), abs(pert_hi))
                d_ideal_min = min(abs(x.lo), abs(x.hi))
                err_in = (dx / d_ideal_min) / d_pert_min
        except (OverflowError, ZeroDivisionError):
            return _fp_invalid(out_dtype, f"{op} sensitivity overflow", may_overflow=True)
        work_dt = "fp32" if op == "rcp_approx" else out_dtype
        ex_f = (Fraction(1, 1) / x.exact_frac) if (op == "rcp" and x.exact_frac is not None and x.exact_frac != 0 and fx == 0.0) else None
        exact_pt = bool(op == "rcp" and x.exact_point and ex_f is not None)
        st = _fp_apply_rounding(
            lo, hi, err_in, 0.0, work_dt,
            ulp_mult=1.0, round_mode=round_mode, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )
        if op == "rcp_approx" and out_dtype != "fp32" and st.domain_valid:
            st = _fp_step_op("cvt", [st], out_dtype, ftz=ftz, round_mode=round_mode)
        return st

    if op in ("rsqrt", "rsqrt_approx"):
        if len(inputs) != 1:
            raise ValueError(f"FP op '{op}' requires 1 input, got {len(inputs)}")
        x = inputs[0]
        fx = _ftz_subnormal_delta(x, ftz)
        dx = x.atol + x.rtol * max(abs(x.lo), abs(x.hi)) + fx
        pert_lo = x.lo - dx
        if pert_lo <= 0.0 or x.lo <= 0.0:
            return _fp_invalid(
                out_dtype,
                f"{op} perturbed lower bound {pert_lo:.6g} is not strictly positive",
                may_overflow=(pert_lo == 0.0),
                proved_invalid=(x.hi <= 0.0),
            )
        try:
            lo = 1.0 / math.sqrt(x.hi)
            hi = 1.0 / math.sqrt(x.lo)
            if dx == 0.0:
                err_in = 0.0
            else:
                err_in = (0.5 * (dx / pert_lo)) / math.sqrt(pert_lo)
        except (OverflowError, ZeroDivisionError):
            return _fp_invalid(out_dtype, f"{op} sensitivity overflow", may_overflow=True)
        work_dt = "fp32" if op == "rsqrt_approx" else out_dtype
        ulp_m = 2.0 if op == "rsqrt_approx" else 1.0
        st = _fp_apply_rounding(lo, hi, err_in, 0.0, work_dt, ulp_mult=ulp_m, round_mode=round_mode, ftz_out=ftz)
        if op == "rsqrt_approx" and out_dtype != "fp32" and st.domain_valid:
            st = _fp_step_op("cvt", [st], out_dtype, ftz=ftz, round_mode=round_mode)
        return st

    if op in ("sqrt", "sqrt_approx"):
        if len(inputs) != 1:
            raise ValueError(f"FP op '{op}' requires 1 input, got {len(inputs)}")
        x = inputs[0]
        fx = _ftz_subnormal_delta(x, ftz)
        dx = x.atol + x.rtol * max(abs(x.lo), abs(x.hi)) + fx
        if (x.lo - dx) < 0.0 or x.lo < 0.0:
            return _fp_invalid(
                out_dtype,
                f"{op} perturbed lower bound {x.lo - dx:.6g} is negative",
                proved_invalid=(x.hi < 0.0),
            )
        lo = math.sqrt(x.lo)
        hi = math.sqrt(x.hi)
        if dx == 0.0:
            err_in = 0.0
        elif (x.lo - dx) > 0.0:
            err_in = min(math.sqrt(dx), dx / (2.0 * math.sqrt(x.lo - dx)))
        else:
            err_in = math.sqrt(dx)
        work_dt = "fp32" if op == "sqrt_approx" else out_dtype
        ulp_m = 2.0 if op == "sqrt_approx" else 1.0
        # Exact rational check for perfect-square binary floats only: check `s^2 == exact_frac`
        ex_f: Fraction | None = None
        if op == "sqrt" and x.exact_frac is not None and fx == 0.0:
            cand_f = Fraction(lo)
            if cand_f * cand_f == x.exact_frac:
                ex_f = cand_f
        exact_pt = bool(op == "sqrt" and x.exact_point and ex_f is not None)
        st = _fp_apply_rounding(
            lo, hi, err_in, 0.0, work_dt,
            ulp_mult=ulp_m, round_mode=round_mode, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )
        if op == "sqrt_approx" and out_dtype != "fp32" and st.domain_valid:
            st = _fp_step_op("cvt", [st], out_dtype, ftz=ftz, round_mode=round_mode)
        return st

    if op == "div":
        if len(inputs) != 2:
            raise ValueError(f"FP op 'div' requires 2 inputs, got {len(inputs)}")
        a, b = inputs
        fa = _ftz_subnormal_delta(a, ftz)
        fb = _ftz_subnormal_delta(b, ftz)
        da = a.atol + a.rtol * max(abs(a.lo), abs(a.hi)) + fa
        db = b.atol + b.rtol * max(abs(b.lo), abs(b.hi)) + fb
        pert_b_lo = b.lo - db
        pert_b_hi = b.hi + db
        if pert_b_lo <= 0.0 <= pert_b_hi:
            return _fp_invalid(
                out_dtype,
                f"div denominator perturbed interval [{pert_b_lo:.6g}, {pert_b_hi:.6g}] contains zero",
                may_overflow=True,
                proved_invalid=(b.lo == 0.0 and b.hi == 0.0),
            )
        try:
            corners = [a.lo / b.lo, a.lo / b.hi, a.hi / b.lo, a.hi / b.hi]
            lo, hi = min(corners), max(corners)
            ma = max(abs(a.lo), abs(a.hi))
            d_pert_min = min(abs(pert_b_lo), abs(pert_b_hi))
            d_ideal_min = min(abs(b.lo), abs(b.hi))
            term1 = 0.0 if da == 0.0 else (da / d_pert_min)
            term2 = 0.0 if (db == 0.0 or ma == 0.0) else ((ma / d_ideal_min) * (db / d_pert_min))
            err_in = term1 + term2
        except (OverflowError, ZeroDivisionError):
            return _fp_invalid(out_dtype, "div evaluation/sensitivity overflow", may_overflow=True)
        ex_f = (a.exact_frac / b.exact_frac) if (a.exact_frac is not None and b.exact_frac is not None and b.exact_frac != 0 and fa == 0.0 and fb == 0.0) else None
        exact_pt = bool(a.exact_point and b.exact_point and ex_f is not None)
        return _fp_apply_rounding(
            lo, hi, err_in, 0.0, out_dtype,
            round_mode=round_mode, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )

    if op in ("max", "min"):
        if len(inputs) != 2:
            raise ValueError(f"FP op '{op}' requires 2 inputs, got {len(inputs)}")
        a, b = inputs
        lo = max(a.lo, b.lo) if op == "max" else min(a.lo, b.lo)
        hi = max(a.hi, b.hi) if op == "max" else min(a.hi, b.hi)
        fa = _ftz_subnormal_delta(a, ftz)
        fb = _ftz_subnormal_delta(b, ftz)
        err_a = a.atol + a.rtol * max(abs(a.lo), abs(a.hi)) + fa
        err_b = b.atol + b.rtol * max(abs(b.lo), abs(b.hi)) + fb
        err_in = max(err_a, err_b)
        dst_p = _FP_FORMAT_PARAMS[out_dtype]
        max_val = float(dst_p["max_val"])
        # Always check overflow against destination format max_val (catches max([100000, 0], "fp16")! MATH-01)
        if max(abs(lo), abs(hi)) + err_in > max_val:
            return _fp_invalid(
                out_dtype,
                f"overflow in {op}: magnitude exceeds {out_dtype} max_val ({max_val:g})",
                may_overflow=True,
                lo=lo,
                hi=hi,
            )
        ex_f = (max(a.exact_frac, b.exact_frac) if op == "max" else min(a.exact_frac, b.exact_frac)) if (a.exact_frac is not None and b.exact_frac is not None and fa == 0.0 and fb == 0.0) else None
        needs_round = (
            ftz
            or any(
                dst_p["sig_bits"] < _FP_FORMAT_PARAMS[x.dtype]["sig_bits"]
                or dst_p["max_val"] < _FP_FORMAT_PARAMS[x.dtype]["max_val"]
                or dst_p["min_normal_exp"] > _FP_FORMAT_PARAMS[x.dtype]["min_normal_exp"]
                for x in (a, b)
            )
            or (ex_f is not None and not _fraction_is_exact_in_dtype(ex_f, out_dtype, ftz_out=ftz))
        )
        if not needs_round:
            return _FPState(
                lo, hi, err_in, 0.0, out_dtype,
                exact_point=(a.exact_point and b.exact_point and err_in == 0.0 and ex_f is not None),
                exact_frac=ex_f if err_in == 0.0 else None,
            )
        exact_pt = bool(a.exact_point and b.exact_point and ex_f is not None and err_in == 0.0)
        return _fp_apply_rounding(
            lo, hi, err_in, 0.0, out_dtype,
            round_mode=round_mode, ftz_out=ftz,
            exact_point_candidate=exact_pt, exact_frac=ex_f,
        )

    if op in ("sin_approx", "cos_approx", "sin", "cos"):
        if len(inputs) != 1:
            raise ValueError(f"FP op '{op}' requires 1 input, got {len(inputs)}")
        x = inputs[0]
        fx = _ftz_subnormal_delta(x, ftz)
        dx = x.atol + x.rtol * max(abs(x.lo), abs(x.hi)) + fx
        if x.lo == x.hi:
            v = math.sin(x.lo) if op.startswith("sin") else math.cos(x.lo)
            lo, hi = v, v
        else:
            lo, hi = -1.0, 1.0
        work_dt = "fp32" if op.endswith("_approx") else out_dtype
        ulp_m = 4.0 if op.endswith("_approx") else 1.0
        st = _fp_apply_rounding(lo, hi, dx, 0.0, work_dt, ulp_mult=ulp_m, round_mode=round_mode, ftz_out=ftz)
        if op.endswith("_approx") and out_dtype != "fp32" and st.domain_valid:
            st = _fp_step_op("cvt", [st], out_dtype, ftz=ftz, round_mode=round_mode)
        return st

    if op in ("lg2", "lg2_approx", "log", "log2"):
        if len(inputs) != 1:
            raise ValueError(f"FP op '{op}' requires 1 input, got {len(inputs)}")
        x = inputs[0]
        fx = _ftz_subnormal_delta(x, ftz)
        dx = x.atol + x.rtol * max(abs(x.lo), abs(x.hi)) + fx
        pert_lo = x.lo - dx
        if pert_lo <= 0.0 or x.lo <= 0.0:
            return _fp_invalid(out_dtype, f"{op} perturbed lower bound {pert_lo:.6g} is not strictly positive")
        scale = 1.0 / math.log(2.0) if op in ("lg2", "lg2_approx", "log2") else 1.0
        lo = math.log(x.lo) * scale
        hi = math.log(x.hi) * scale
        err_in = 0.0 if dx == 0.0 else ((dx / pert_lo) * scale)
        work_dt = "fp32" if op.endswith("_approx") else out_dtype
        ulp_m = 2.0 if op.endswith("_approx") else 1.0
        st = _fp_apply_rounding(lo, hi, err_in, 0.0, work_dt, ulp_mult=ulp_m, round_mode=round_mode, ftz_out=ftz)
        if op.endswith("_approx") and out_dtype != "fp32" and st.domain_valid:
            st = _fp_step_op("cvt", [st], out_dtype, ftz=ftz, round_mode=round_mode)
        return st

    raise ValueError(
        f"Unsupported FP op {op_name!r}; supported: input, add, sub, mul, fma, cvt, "
        "exp, ex2_approx, rcp, rcp_approx, rsqrt, rsqrt_approx, sqrt, sqrt_approx, div, max, min, sin, cos, sin_approx, cos_approx, lg2, lg2_approx"
    )


def _apply_permutation_invariant_atomics(state: _FPState, atomic_writers: int, accum_dtype: str) -> _FPState:
    """Order-independent atomic summation error bound accounting for cancellation & admitted machine writer magnitude (MATH-05)."""
    if atomic_writers <= 1:
        return state
    if not state.domain_valid or state.may_overflow or state.lo is None or state.hi is None or state.atol is None or state.rtol is None:
        return _fp_invalid(accum_dtype, state.domain_issue or "invalid state in atomic reduction", may_overflow=state.may_overflow)

    spec = _FP_FORMAT_PARAMS[accum_dtype]
    u_acc = float(spec["u"])
    sub_floor = float(spec["sub_floor"])
    max_val = float(spec["max_val"])

    m = int(atomic_writers)
    theta_m, ovf = _accum_factor(m - 1, u_acc)
    if ovf or theta_m is None:
        return _fp_invalid(accum_dtype, f"atomic accumulation factor overflows for m={m} in {accum_dtype}", may_overflow=True)

    s_part = max(abs(state.lo), abs(state.hi))
    in_err_each = state.atol + state.rtol * s_part
    # Charge summation rounding against the MACHINE writer magnitude `s_mach = s_part + in_err_each`! (Fixes #61 #4, MATH-05!)
    s_mach = s_part + in_err_each
    lo = state.lo * float(m)
    hi = state.hi * float(m)
    s_abs_mach = float(m) * s_mach
    atol_out = float(m) * in_err_each + theta_m * s_abs_mach + float(m) * sub_floor * (1.0 + theta_m)
    pert_max = float(m) * s_part + atol_out
    if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(atol_out)) or pert_max > max_val:
        return _fp_invalid(
            accum_dtype,
            f"atomic reduction overflows {accum_dtype} max_val ({max_val:g})",
            may_overflow=True,
            lo=lo,
            hi=hi,
        )
    return _FPState(lo, hi, atol_out, 0.0, accum_dtype, exact_point=False)


def _evaluate_spec_tol_detail(
    state: _FPState,
    spec_tol: dict[str, Any] | None,
    input_bound: float,
) -> tuple[bool | None, float | None, str]:
    """Evaluate Table 3 spec_tol using exact `Fraction` boundary comparisons (MATH-06, MATH-22)."""
    if spec_tol is None:
        return None, None, "not_checked"
    if not state.domain_valid or state.may_overflow or state.lo is None or state.hi is None or state.atol is None or state.rtol is None:
        return False, None, ("refuted" if state.proved_invalid else "unproved")

    def _safe_margin_float(m_frac: Fraction) -> float | None:
        try:
            mf = float(m_frac)
        except OverflowError:
            return None
        return mf if math.isfinite(mf) else None

    mode = spec_tol["mode"]
    y_max = max(abs(state.lo), abs(state.hi))
    y_min = 0.0 if (state.lo <= 0.0 <= state.hi) else min(abs(state.lo), abs(state.hi))

    f_atol = Fraction(state.atol)
    f_rtol = Fraction(state.rtol)
    f_ymax = Fraction(y_max)
    f_ymin = Fraction(y_min)

    if mode == "equal":
        if f_atol == 0 and f_rtol == 0:
            return True, 0.0, "proved"
        max_err_f = f_atol + f_rtol * f_ymax
        # Reserve `refuted` ONLY for proved-inexact points, never transcendental upper bounds like exp(0) (MATH-22!)
        status = "refuted" if state.proved_inexact else "unproved"
        return False, _safe_margin_float(-max_err_f), status

    if mode == "allclose":
        req_a = Fraction(float(spec_tol["atol"]))
        req_r = Fraction(float(spec_tol["rtol"]))
        m_lo = (req_a + req_r * f_ymin) - (f_atol + f_rtol * f_ymin)
        m_hi = (req_a + req_r * f_ymax) - (f_atol + f_rtol * f_ymax)
        margin_f = m_lo if m_lo <= m_hi else m_hi
        if margin_f >= 0:
            return True, _safe_margin_float(margin_f), "proved"
        return False, _safe_margin_float(margin_f), "unproved"

    # mode == "scaled": exact rational comparison preserving explicit scale & avoiding 1-ULP false passes! (MATH-06)
    explicit_scale = spec_tol.get("scale")
    scale_f = Fraction(float(explicit_scale)) if explicit_scale is not None else Fraction(max(y_max, float(input_bound)))
    allowance_f = Fraction(float(spec_tol["floor"])) + Fraction(float(spec_tol["tol"])) * scale_f
    max_abs_err_f = f_atol + f_rtol * f_ymax
    margin_f = allowance_f - max_abs_err_f
    if margin_f >= 0:
        return True, _safe_margin_float(margin_f), "proved"
    return False, _safe_margin_float(margin_f), "unproved"


def _evaluate_spec_tol(
    state: _FPState,
    spec_tol: dict[str, Any] | None,
    input_bound: float,
) -> tuple[bool | None, float | None]:
    within_tol, margin, _ = _evaluate_spec_tol_detail(state, spec_tol, input_bound)
    return within_tol, margin


def _eval_named_fp_pattern(
    kind: str,
    dtype: str,
    accum_dtype: str,
    reduction_len: int,
    input_bound: float,
    approx_exp: bool,
    atomic_writers: int,
    *,
    head_dim: int | None = None,
    score_scale: float | None = None,
) -> tuple[_FPState, list[dict[str, Any]]]:
    """Evaluate inductive FP round-off bounds for standard ML kernel patterns (Section 4.4)."""
    k = kind.strip().lower()
    p_acc = _FP_FORMAT_PARAMS[accum_dtype]
    u_acc = float(p_acc["u"])
    sub_acc = float(p_acc["sub_floor"])
    b = float(input_bound)
    n_len = int(reduction_len)
    trace: list[dict[str, Any]] = []

    def _rec(step: str, st: _FPState) -> _FPState:
        trace.append({
            "step": step,
            "dtype": st.dtype,
            "lo": st.lo,
            "hi": st.hi,
            "atol": st.atol,
            "rtol": st.rtol,
            "domain_valid": st.domain_valid,
            "may_overflow": st.may_overflow,
        })
        return st

    def _finish_output(acc_st: _FPState) -> _FPState:
        st = acc_st
        if atomic_writers > 1 and st.domain_valid:
            st = _rec(f"atomic_add_x{atomic_writers}", _apply_permutation_invariant_atomics(st, atomic_writers, accum_dtype))
        if st.domain_valid and st.dtype != dtype:
            st = _rec(f"cvt_out_{dtype}", _fp_step_op("cvt", [st], dtype))
        return st

    if k == "rope":
        rk_l = _FPState(-b, b, 0.0, 0.0, accum_dtype)
        rk_r = _FPState(-b, b, 0.0, 0.0, accum_dtype)
        c_in = _FPState(-1.0, 1.0, 0.0, 0.0, accum_dtype)
        s_in = _FPState(-1.0, 1.0, 0.0, 0.0, accum_dtype)
        tx = _rec("mul_cos", _fp_step_op("mul", [rk_l, c_in], accum_dtype))
        ty = _rec("mul_sin", _fp_step_op("mul", [rk_r, s_in], accum_dtype))
        tz = _rec("sub_rot", _fp_step_op("sub", [tx, ty], accum_dtype))
        return _finish_output(tz), trace

    if k in ("gemm", "conv2d"):
        theta_k, ovf = _accum_factor(n_len, u_acc)
        if ovf or theta_k is None:
            out = _rec(f"{k}_dot_k{n_len}", _fp_invalid(accum_dtype, f"{k} accumulation factor overflows for K={n_len}", may_overflow=True))
            return out, trace
        bound_mag = b * b * float(n_len)
        acc = _rec(
            f"{k}_dot_k{n_len}",
            _fp_apply_rounding(-bound_mag, bound_mag, theta_k * bound_mag + float(n_len) * sub_acc, 0.0, accum_dtype, ulp_mult=0.0),
        )
        if k == "conv2d" and acc.domain_valid:
            bias = _FPState(-b, b, 0.0, 0.0, accum_dtype)
            acc = _rec("conv_bias_add", _fp_step_op("add", [acc, bias], accum_dtype))
        return _finish_output(acc), trace

    if k == "reduction":
        if n_len == 1:
            acc = _rec("identity", _FPState(-b, b, 0.0, 0.0, accum_dtype))
        else:
            theta_n, ovf = _accum_factor(n_len - 1, u_acc)
            if ovf or theta_n is None:
                out = _rec(f"sum_n{n_len}", _fp_invalid(accum_dtype, f"reduction overflows for n={n_len}", may_overflow=True))
                return out, trace
            mag = b * float(n_len)
            acc = _rec(
                f"sum_n{n_len}",
                _fp_apply_rounding(-mag, mag, theta_n * mag + float(n_len) * sub_acc, 0.0, accum_dtype, ulp_mult=0.0),
            )
        return _finish_output(acc), trace

    if k == "online_softmax":
        m_st = _rec("row_max", _FPState(-b, b, 0.0, 0.0, accum_dtype))
        shifted_raw = _rec("sub_max", _fp_step_op("sub", [_FPState(-b, b, 0.0, 0.0, accum_dtype), m_st], accum_dtype))
        if not shifted_raw.domain_valid:
            return shifted_raw, trace
        # x_i - max(x) <= 0 always holds mathematically
        shifted = _FPState(max(-2.0 * b, shifted_raw.lo), 0.0, shifted_raw.atol, shifted_raw.rtol, accum_dtype)
        if approx_exp:
            log2e = _FPState(math.log2(math.e), math.log2(math.e), 0.0, 0.0, accum_dtype)
            scaled_x = _rec("mul_log2e", _fp_step_op("mul", [shifted, log2e], accum_dtype))
            p_st = _rec("ex2_approx", _fp_step_op("ex2_approx", [scaled_x], accum_dtype))
        else:
            p_st = _rec("exp_exact", _fp_step_op("exp", [shifted], accum_dtype))
        if not p_st.domain_valid:
            return p_st, trace
        p_st = _FPState(max(0.0, min(p_st.lo, 1.0)), min(p_st.hi, 1.0), p_st.atol, p_st.rtol, accum_dtype)
        theta_n, ovf = _accum_factor(max(1, n_len - 1), u_acc)
        if ovf or theta_n is None:
            return _fp_invalid(accum_dtype, f"softmax denominator accumulation overflows for n={n_len}", may_overflow=True), trace
        sum_atol = float(n_len) * (p_st.atol + p_st.rtol) + theta_n * float(n_len) + float(n_len) * sub_acc
        denom = _rec(
            f"sum_exp_n{n_len}",
            _fp_apply_rounding(1.0, float(n_len), sum_atol, 0.0, accum_dtype, ulp_mult=0.0),
        )
        norm = _rec("div_norm", _fp_step_op("div", [p_st, denom], accum_dtype))
        if norm.domain_valid:
            norm = _FPState(max(0.0, norm.lo), min(1.0, norm.hi), norm.atol, norm.rtol, accum_dtype)
        return _finish_output(norm), trace

    if k == "lse_reduce":
        # FlashDecoding split-KV LSE merge: O = sum_{s=1}^S softmax(LSE_s) * O_part_s, O_part_s in [-b, b] (MATH-08)
        w_st, sub_tr = _eval_named_fp_pattern("online_softmax", accum_dtype, accum_dtype, n_len, b, approx_exp, 1)
        trace.extend(sub_tr)
        if not w_st.domain_valid or w_st.atol is None or w_st.rtol is None:
            return w_st, trace
        theta_s, ovf = _accum_factor(max(1, n_len - 1), u_acc)
        if ovf or theta_s is None:
            return _fp_invalid(accum_dtype, f"lse_reduce accumulation overflows for split_kv={n_len}", may_overflow=True), trace
        # Weights sum to 1 and each O_part_s in [-b, b], so ideal output lies in [-b, b]!
        w_err = w_st.atol + w_st.rtol
        # Each term w_s * O_part_s has error <= w_err * b + u_acc * b; sum over S splits with cancellation bound <= theta_s * b
        o_atol = float(n_len) * w_err * b + (theta_s + u_acc) * b + float(n_len) * sub_acc
        o_st = _rec(
            f"lse_weighted_sum_s{n_len}",
            _fp_apply_rounding(-b, b, o_atol, 0.0, accum_dtype, ulp_mult=0.0),
        )
        return _finish_output(o_st), trace

    if k == "flash_attention":
        # Separate QK^T head dimension `d_head` from KV sequence length `n_kv` and honor explicit `score_scale` (MATH-07, MATH-08)!
        d_head = int(head_dim) if head_dim is not None else n_len
        n_kv = n_len
        eff_scale = abs(float(score_scale)) if score_scale is not None else (1.0 / math.sqrt(float(max(1, d_head))))
        theta_d, ovf_d = _accum_factor(d_head, u_acc)
        if ovf_d or theta_d is None:
            return _fp_invalid(accum_dtype, f"QK^T dot product overflows for d_head={d_head}", may_overflow=True), trace
        # True unclipped score bound: |q . k * scale| <= d * b^2 * scale (MATH-07/08!)
        s_mag = b * b * float(d_head) * eff_scale
        score_st = _rec(
            f"qk_dot_d{d_head}",
            _fp_apply_rounding(-s_mag, s_mag, theta_d * s_mag + float(d_head) * sub_acc, u_acc, accum_dtype, ulp_mult=0.0),
        )
        if not score_st.domain_valid:
            return score_st, trace
        # Shifted score s - max(s) <= 0 => exp(shifted) in [0, 1] without clipping s_mag!
        shift_atol = (1.0 + u_acc) * 2.0 * (score_st.atol + score_st.rtol * s_mag) + sub_acc
        shifted = _FPState(-2.0 * s_mag, 0.0, shift_atol, u_acc, accum_dtype)
        if approx_exp:
            log2e = _FPState(math.log2(math.e), math.log2(math.e), 0.0, 0.0, accum_dtype)
            scaled_x = _rec("mul_log2e", _fp_step_op("mul", [shifted, log2e], accum_dtype))
            p_st = _rec("ex2_approx", _fp_step_op("ex2_approx", [scaled_x], accum_dtype))
        else:
            p_st = _rec("exp_exact", _fp_step_op("exp", [shifted], accum_dtype))
        if not p_st.domain_valid:
            return p_st, trace
        p_st = _FPState(max(0.0, min(p_st.lo, 1.0)), min(p_st.hi, 1.0), p_st.atol, p_st.rtol, accum_dtype)
        theta_kv, ovf_kv = _accum_factor(n_kv, u_acc)
        if ovf_kv or theta_kv is None:
            return _fp_invalid(accum_dtype, f"PV accumulation overflows for n_kv={n_kv}", may_overflow=True), trace
        # Online-softmax rescaled PV output O = sum_j P_j V_j lies in [-b, b] since sum_j P_j = 1 and V_j in [-b, b]
        pv_atol = (p_st.atol + p_st.rtol) * b * float(n_kv) + theta_kv * b + float(n_kv) * sub_acc
        pv_rtol = p_st.rtol + theta_kv + u_acc
        o_acc = _rec(
            f"pv_online_accum_n{n_kv}",
            _fp_apply_rounding(-b, b, pv_atol, pv_rtol, accum_dtype, ulp_mult=0.0),
        )
        return _finish_output(o_acc), trace

    if k == "layernorm":
        eps = 1e-5
        theta_n, ovf = _accum_factor(n_len, u_acc)
        if ovf or theta_n is None:
            return _fp_invalid(accum_dtype, f"layernorm reduction overflows for n={n_len}", may_overflow=True), trace
        mean_st = _rec(
            f"mean_n{n_len}",
            _fp_apply_rounding(-b, b, theta_n * b + float(n_len) * sub_acc, u_acc, accum_dtype, ulp_mult=0.0),
        )
        centered = _rec("sub_mean", _fp_step_op("sub", [_FPState(-b, b, 0.0, 0.0, accum_dtype), mean_st], accum_dtype))
        if not centered.domain_valid:
            return centered, trace
        sq = _rec("sq_centered", _fp_step_op("mul", [centered, centered], accum_dtype))
        if not sq.domain_valid:
            return sq, trace
        var_hi = (sq.hi if sq.hi is not None else 4.0 * b * b) + eps
        var_atol = (sq.atol or 0.0) + (sq.rtol or 0.0) * var_hi + theta_n * var_hi + float(n_len) * sub_acc
        var_st = _rec(
            "var_plus_eps",
            _fp_apply_rounding(eps, var_hi, var_atol, u_acc, accum_dtype, ulp_mult=0.0),
        )
        # Note: if var_atol >= eps, rsqrt cannot exclude <= 0 -> mark domain invalid unless eps dominates!
        inv_std = _rec("rsqrt_var", _fp_step_op("rsqrt_approx" if approx_exp else "rsqrt", [var_st], accum_dtype))
        if not inv_std.domain_valid:
            # Conservative fallback when variance error exceeds eps: report honestly!
            return inv_std, trace
        norm_raw = _rec("mul_inv_std", _fp_step_op("mul", [centered, inv_std], accum_dtype))
        if not norm_raw.domain_valid:
            return norm_raw, trace
        # Exact mathematical range of unit-variance standardized vector of length n is [-sqrt(n-1), sqrt(n-1)] (MATH-07!)
        y_max = math.sqrt(max(1.0, float(n_len) - 1.0)) if n_len > 1 else 0.0
        norm = _FPState(
            max(norm_raw.lo, -y_max),
            min(norm_raw.hi, y_max),
            norm_raw.atol,
            norm_raw.rtol,
            accum_dtype,
        )
        return _finish_output(norm), trace

    if k == "elementwise":
        a_st = _FPState(-b, b, 0.0, 0.0, accum_dtype)
        b_st = _FPState(-b, b, 0.0, 0.0, accum_dtype)
        c_st = _FPState(-b, b, 0.0, 0.0, accum_dtype)
        acc = _rec("fma_elem", _fp_step_op("fma", [a_st, b_st, c_st], accum_dtype))
        return _finish_output(acc), trace

    raise ValueError(
        f"Unknown kernel FP pattern {kind!r}; supported: gemm, flash_attention, online_softmax, "
        "lse_reduce, reduction, layernorm, rope, conv2d, elementwise"
    )


def infer_fp_error_bound(
    kind_or_ops: str | list[dict[str, Any]],
    *,
    dtype: str = "bf16",
    accum_dtype: str = "fp32",
    reduction_len: int = 128,
    input_bound: float = 6.0,
    approx_exp: bool = False,
    atomic_writers: int = 1,
    spec_tol: dict[str, Any] | None = None,
    head_dim: int | None = None,
    score_scale: float | None = None,
) -> dict[str, Any]:
    """Infer sound inductive floating-point round-off bounds (TensorLean Section 4.4, Eqs. 1-7 & Tables 2-3)."""
    dt = _normalize_fp_dtype(dtype, "dtype")
    acc_dt = _normalize_fp_dtype(accum_dtype, "accum_dtype")
    red_len = _validate_positive_int(reduction_len, "reduction_len", max_val=_MAX_REDUCTION_LEN)
    n_atom = _validate_positive_int(atomic_writers, "atomic_writers", max_val=_MAX_REDUCTION_LEN)
    in_bnd = _validate_input_bound(input_bound, "input_bound", allow_zero=True)
    if not isinstance(approx_exp, bool):
        raise ValueError(f"approx_exp must be a bool, got {approx_exp!r}")
    h_dim = _validate_positive_int(head_dim, "head_dim", max_val=_MAX_REDUCTION_LEN) if head_dim is not None else None
    sc_scale: float | None = None
    if score_scale is not None:
        if isinstance(score_scale, bool) or not isinstance(score_scale, (int, float)):
            raise ValueError(f"score_scale must be a finite number, got {score_scale!r}")
        fv_sc = float(score_scale)
        if not math.isfinite(fv_sc):
            raise ValueError(f"score_scale must be finite, got {score_scale!r}")
        sc_scale = fv_sc
    norm_tol = _validate_spec_tol(spec_tol)

    if isinstance(kind_or_ops, str):
        kind_label = kind_or_ops.strip().lower()
        final_st, trace = _eval_named_fp_pattern(
            kind_label, dt, acc_dt, red_len, in_bnd, approx_exp, n_atom, head_dim=h_dim, score_scale=sc_scale
        )
    elif isinstance(kind_or_ops, list):
        if not kind_or_ops:
            raise ValueError("kind_or_ops op list must be non-empty")
        kind_label = "op_dag"
        env: dict[str, _FPState] = {}
        trace = []
        last_st: _FPState | None = None
        for idx, item in enumerate(kind_or_ops):
            if not isinstance(item, dict) or "op" not in item:
                raise ValueError(f"ops[{idx}] must be a dict containing 'op'")
            op_name = str(item["op"]).strip().lower()
            name = str(item.get("name", f"v{idx}"))
            op_dt = _normalize_fp_dtype(str(item.get("dtype", item.get("dst_dtype", acc_dt))), f"ops[{idx}].dtype")
            op_ftz = bool(item.get("ftz", False))
            op_rm = str(item.get("round_mode", "rn"))
            if op_name == "input":
                raw_lo = item.get("lo", -in_bnd)
                raw_hi = item.get("hi", in_bnd)
                if isinstance(raw_lo, bool) or not isinstance(raw_lo, (int, float)):
                    raise ValueError(f"ops[{idx}]: invalid lo {raw_lo!r}")
                if isinstance(raw_hi, bool) or not isinstance(raw_hi, (int, float)):
                    raise ValueError(f"ops[{idx}]: invalid hi {raw_hi!r}")
                if isinstance(raw_lo, float) and not math.isfinite(raw_lo):
                    raise ValueError(f"ops[{idx}]: non-finite lo")
                if isinstance(raw_hi, float) and not math.isfinite(raw_hi):
                    raise ValueError(f"ops[{idx}]: non-finite hi")
                # Compare original exact endpoints BEFORE float conversion so `[2^53, 2^53+1]` never collapses to `[2^53, 2^53]`! (#83 #10)
                lo_q = Fraction(raw_lo)
                hi_q = Fraction(raw_hi)
                if lo_q > hi_q:
                    raise ValueError(f"ops[{idx}]: lo ({raw_lo}) > hi ({raw_hi})")
                lo_v = _outward_float_bounds(lo_q)[0]
                hi_v = _outward_float_bounds(hi_q)[1]
                if not (math.isfinite(lo_v) and math.isfinite(hi_v)):
                    raise ValueError(f"ops[{idx}]: non-finite outward lo/hi")
                a0 = float(item.get("atol", 0.0))
                r0 = float(item.get("rtol", 0.0))
                if not (math.isfinite(a0) and math.isfinite(r0)) or a0 < 0.0 or r0 < 0.0:
                    raise ValueError(f"ops[{idx}]: invalid input atol/rtol")
                # Check overflow & representability of declared input against `op_dt` (MATH-01, #73 #4, #83 #10)
                max_dt_q = Fraction(_FP_FORMAT_PARAMS[op_dt]["max_val"])
                if max(abs(lo_q), abs(hi_q)) > max_dt_q:
                    st = _fp_invalid(
                        op_dt, f"input range exceeds {op_dt} max_val",
                        may_overflow=True, lo=lo_v, hi=hi_v, proved_invalid=(lo_q == hi_q),
                    )
                elif lo_q == hi_q and a0 == 0.0 and r0 == 0.0:
                    if _fraction_is_exact_in_dtype(lo_q, op_dt):
                        fv_ex = float(lo_q)
                        st = _FPState(fv_ex, fv_ex, 0.0, 0.0, op_dt, exact_point=True, exact_frac=lo_q)
                    else:
                        # Non-representable mathematical singleton declared into `op_dt` (e.g. `1+2^-11` in fp16):
                        st = _fp_apply_rounding(lo_v, hi_v, 0.0, 0.0, op_dt, exact_point_candidate=True, exact_frac=lo_q)
                elif a0 == 0.0 and r0 == 0.0 and (not _fraction_is_exact_in_dtype(lo_q, op_dt) or not _fraction_is_exact_in_dtype(hi_q, op_dt)):
                    # Non-singleton declared mathematical interval containing non-representable endpoints (e.g. `[2^53, 2^53+1]` in fp64):
                    # charge initial destination quantization error instead of zero! (#83 #10)
                    st = _fp_apply_rounding(lo_v, hi_v, 0.0, 0.0, op_dt, exact_point_candidate=False, exact_frac=None)
                else:
                    st = _FPState(lo_v, hi_v, a0, r0, op_dt, exact_point=False, exact_frac=None)
            elif op_name == "sum_reduce":
                # Connected reduction node inside an op-DAG (used by Triton `tl.sum` so outer ops like `* 1e38` are NEVER dropped! #83 #5, #84 #3)
                raw_args = item.get("args", [])
                if not isinstance(raw_args, list) or len(raw_args) != 1 or not isinstance(raw_args[0], str) or raw_args[0] not in env:
                    raise ValueError(f"ops[{idx}]: sum_reduce requires 1 variable arg")
                k_red = _validate_positive_int(item.get("reduction_len", red_len), f"ops[{idx}].reduction_len", max_val=_MAX_REDUCTION_LEN)
                st = _apply_permutation_invariant_atomics(env[raw_args[0]], k_red, op_dt) if k_red > 1 else _fp_step_op("cvt", [env[raw_args[0]]], op_dt, ftz=op_ftz, round_mode=op_rm)
            else:
                raw_args = item.get("args", [])
                if not isinstance(raw_args, list):
                    raise ValueError(f"ops[{idx}].args must be a list")
                in_states: list[_FPState] = []
                for arg in raw_args:
                    if isinstance(arg, str):
                        if arg not in env:
                            raise ValueError(f"ops[{idx}] references unknown variable {arg!r}")
                        in_states.append(env[arg])
                    elif isinstance(arg, (int, float)) and not isinstance(arg, bool):
                        fv = float(arg)
                        if not math.isfinite(fv):
                            raise ValueError(f"ops[{idx}] contains non-finite literal {arg!r}")
                        lit_f = Fraction(arg) if isinstance(arg, int) else Fraction(fv)
                        lo_l, hi_l = _outward_float_bounds(lit_f)
                        in_states.append(_FPState(lo_l, hi_l, 0.0, 0.0, "fp64", exact_point=True, exact_frac=lit_f))
                    else:
                        raise ValueError(f"ops[{idx}] unsupported arg {arg!r}")
                if not in_states:
                    in_states = [_FPState(-in_bnd, in_bnd, 0.0, 0.0, dt)]
                st = _fp_step_op(op_name, in_states, op_dt, ftz=op_ftz, round_mode=op_rm)
            env[name] = st
            last_st = st
            trace.append({
                "step": f"{name}:{op_name}",
                "dtype": st.dtype,
                "lo": st.lo,
                "hi": st.hi,
                "atol": st.atol,
                "rtol": st.rtol,
                "domain_valid": st.domain_valid,
                "may_overflow": st.may_overflow,
            })
        assert last_st is not None
        final_st = _apply_permutation_invariant_atomics(last_st, n_atom, acc_dt) if n_atom > 1 else last_st
    else:
        raise ValueError(f"kind_or_ops must be a str or list[dict], got {type(kind_or_ops).__name__}")

    within_tol, tol_margin, tol_status = _evaluate_spec_tol_detail(final_st, norm_tol, in_bnd)
    if (
        final_st.domain_valid
        and not final_st.may_overflow
        and final_st.lo is not None
        and final_st.hi is not None
        and final_st.atol is not None
        and final_st.rtol is not None
    ):
        max_abs_y = max(abs(final_st.lo), abs(final_st.hi))
        max_total_err: float | None = final_st.atol + final_st.rtol * max_abs_y
        if not math.isfinite(max_total_err):
            max_total_err = None
            final_st = _fp_invalid(final_st.dtype, "total error magnitude overflows IEEE float64", may_overflow=True)
            within_tol, tol_margin, tol_status = _evaluate_spec_tol_detail(final_st, norm_tol, in_bnd)
    else:
        max_total_err = None

    return _ensure_json_finite({
        "kind": kind_label,
        "dtype": dt,
        "accum_dtype": acc_dt,
        "reduction_len": red_len,
        "head_dim": h_dim if kind_label == "flash_attention" else None,
        "score_scale": sc_scale if kind_label == "flash_attention" else None,
        "input_bound": in_bnd,
        "approx_exp": approx_exp,
        "atomic_writers": n_atom,
        "permutation_invariant": True,
        "domain_valid": bool(final_st.domain_valid),
        "may_overflow": bool(final_st.may_overflow),
        "domain_issue": final_st.domain_issue,
        "lo": final_st.lo,
        "hi": final_st.hi,
        "atol": final_st.atol,
        "rtol": final_st.rtol,
        "max_total_error": max_total_err,
        "spec_tol": norm_tol,
        "within_tol": within_tol,
        "tol_status": tol_status,
        "tol_margin": tol_margin,
        "trace": trace,
    })


