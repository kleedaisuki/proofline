"""Scalar comparison using exact ratios and native NumPy precision where available."""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from proofline.experiments.measurement.comparison import (
    _other_attrs_equal,
    _safe_eq,
)
from proofline.experiments.measurement.copy_policy import (
    _serialize_np_dtype_metadata_safe,
)
from proofline.experiments.measurement.freeze import (
    _freeze_to_cpu,
    _is_exact_np_scalar,
)
from proofline.experiments.measurement.inspection import (
    _has_inspectable_python_state,
    _iter_instance_attr_items,
)
from proofline.experiments.measurement.storage import (
    _contains_tensor,
)

if TYPE_CHECKING:
    from .parity import TreeComparison


def _scalar_to_exact_fraction(v: Any, np_mod: Any) -> Fraction:
    """Convert Python int/float or NumPy int/float (including longdouble) to an exact rational Fraction."""
    if isinstance(v, int) or (np_mod is not None and isinstance(v, np_mod.integer)):
        return Fraction(int(v))
    if isinstance(v, float):
        return Fraction.from_float(v)
    if np_mod is not None and isinstance(v, np_mod.floating):
        if getattr(v, "itemsize", 0) <= 8:
            return Fraction.from_float(float(v))
        if bool(v == 0):
            return Fraction(0)
        dt_v = type(v)
        neg_v = bool(v < 0)
        m_cur, e_cur = np_mod.frexp(abs(v))
        exp_shift = int(e_cur)
        num_acc = 0
        for _ in range(6):
            if bool(m_cur == 0):
                break
            scaled = np_mod.ldexp(m_cur, 24)
            chunk_int = int(np_mod.floor(scaled))
            num_acc = (num_acc << 24) + chunk_int
            exp_shift -= 24
            m_cur = scaled - dt_v(chunk_int)
        if neg_v:
            num_acc = -num_acc
        return Fraction(num_acc << exp_shift, 1) if exp_shift >= 0 else Fraction(num_acc, 1 << (-exp_shift))
    return Fraction.from_float(float(v))


def compare_numpy_scalar(
    ctx: TreeComparison,
    r: Any,
    c: Any,
    path: str,
    skip_device_check: bool,
    exact_scalar_keys: bool,
    np_mod: Any,
) -> None:
    if (isinstance(r, np_mod.generic) and not _is_exact_np_scalar(r, np_mod)) or (
        isinstance(c, np_mod.generic) and not _is_exact_np_scalar(c, np_mod)
    ):
        if type(r) is not type(c):
            ctx.stats.fail(
                f"numpy scalar subclass mismatch at {path}: {type(r).__qualname__} vs {type(c).__qualname__}"
            )
            return
        ctx.walk(
            _freeze_to_cpu(r),
            _freeze_to_cpu(c),
            path,
            skip_device_check=skip_device_check,
            exact_scalar_keys=exact_scalar_keys,
            track_aliases=False,
        )
        return
    if ctx.require_dtype_match and type(r) is not type(c):
        ctx.stats.fail(f"numpy scalar dtype mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
        return
    if isinstance(r, np_mod.void) or isinstance(c, np_mod.void):
        if not (isinstance(r, np_mod.void) and isinstance(c, np_mod.void)):
            ctx.stats.fail(
                f"numpy structured/void scalar type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}"
            )
            return
        if r.dtype.names != c.dtype.names:
            ctx.stats.fail(
                f"numpy structured scalar field names mismatch at {path}: {r.dtype.names} vs {c.dtype.names}"
            )
            return
        if ctx.require_dtype_match and (
            r.dtype != c.dtype
            or _serialize_np_dtype_metadata_safe(r.dtype) != _serialize_np_dtype_metadata_safe(c.dtype)
        ):
            ctx.stats.fail(f"numpy structured scalar dtype mismatch at {path}: {r.dtype!r} vs {c.dtype!r}")
            return
        if r.dtype.names:
            for fn_np in r.dtype.names:
                ctx.walk(
                    r[fn_np],
                    c[fn_np],
                    f"{path}[{fn_np!r}]",
                    skip_device_check=True,
                    exact_scalar_keys=exact_scalar_keys,
                )
            return
        rb_void, cb_void = bytes(r), bytes(c)
        if len(rb_void) != len(cb_void) or rb_void != cb_void:
            ctx.stats.fail(f"numpy void scalar bytes mismatch at {path}")
            return
        ctx.stats.n_metadata_leaves += 1
        return
    if isinstance(r, (np_mod.datetime64, np_mod.timedelta64)) or isinstance(
        c, (np_mod.datetime64, np_mod.timedelta64)
    ):
        if type(r) is not type(c) or r.dtype != c.dtype:
            ctx.stats.fail(
                f"datetime/timedelta unit or type mismatch at {path}: "
                f"{getattr(r, 'dtype', type(r).__qualname__)!r} vs {getattr(c, 'dtype', type(c).__qualname__)!r}"
            )
            return
        if not bool(_safe_eq(r, c)):
            ctx.stats.fail(f"datetime/timedelta mismatch at {path}: {r!r} vs {c!r}")
            return
        ctx.stats.n_metadata_leaves += 1
        return
    # Extended-precision NumPy float/complex scalar comparison WITHOUT float64 truncation
    r_is_ext_f = isinstance(r, np_mod.floating) and getattr(r, "itemsize", 0) > 8
    c_is_ext_f = isinstance(c, np_mod.floating) and getattr(c, "itemsize", 0) > 8
    r_is_ext_c = isinstance(r, np_mod.complexfloating) and getattr(r, "itemsize", 0) > 16
    c_is_ext_c = isinstance(c, np_mod.complexfloating) and getattr(c, "itemsize", 0) > 16
    if r_is_ext_c or c_is_ext_c:
        return _extended_complex(ctx, r, c, path, exact_scalar_keys, np_mod)
    if r_is_ext_f or c_is_ext_f:
        return _extended_real(ctx, r, c, path, exact_scalar_keys, np_mod)

    def _np_to_py_scalar(sv: Any) -> Any:
        if not isinstance(sv, np_mod.generic):
            return sv
        pv = sv.item()
        if isinstance(pv, np_mod.generic):
            if isinstance(pv, np_mod.bool_):
                return bool(pv)
            if isinstance(pv, np_mod.complexfloating):
                return complex(float(pv.real), float(pv.imag))
            if isinstance(pv, np_mod.floating):
                return float(pv)
            if isinstance(pv, np_mod.integer):
                return int(pv)
            return str(pv)
        return pv

    ctx.walk(
        _np_to_py_scalar(r),
        _np_to_py_scalar(c),
        path,
        skip_device_check=True,
        exact_scalar_keys=exact_scalar_keys,
    )
    return


def _extended_complex(ctx: TreeComparison, r: Any, c: Any, path: str, exact_scalar_keys: bool, np_mod: Any) -> None:
    if not (isinstance(r, (complex, np_mod.complexfloating)) and isinstance(c, (complex, np_mod.complexfloating))):
        ctx.stats.fail(f"extended complex scalar type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
        return
    if not (
        bool(np_mod.isfinite(r.real))
        and bool(np_mod.isfinite(r.imag))
        and bool(np_mod.isfinite(c.real))
        and bool(np_mod.isfinite(c.imag))
    ):
        ctx.stats.has_nan_or_inf = True
        ctx.stats.fail(f"non-finite extended complex scalar at {path}")
        return
    ctx.stats.n_numeric_non_tensor_leaves += 1
    dt_r = np_mod.result_type(r.real, c.real, np_mod.longdouble)
    rr, ri = dt_r.type(r.real), dt_r.type(r.imag)
    cr, ci = dt_r.type(c.real), dt_r.type(c.imag)
    half_thr_s = np_mod.finfo(dt_r).max * dt_r.type(0.25)
    re_over = False
    if bool(max(abs(cr), abs(rr)) > half_thr_s):
        dr_q = abs(cr * dt_r.type(0.25) - rr * dt_r.type(0.25))
        if bool(dr_q > half_thr_s):
            re_over = True
            dr_full = dr_q
        else:
            dr_full = dr_q * dt_r.type(4.0)
    else:
        dr_full = abs(cr - rr)
        dr_q = dr_full * dt_r.type(0.25)
    im_over = False
    if bool(max(abs(ci), abs(ri)) > half_thr_s):
        di_q = abs(ci * dt_r.type(0.25) - ri * dt_r.type(0.25))
        if bool(di_q > half_thr_s):
            im_over = True
            di_full = di_q
        else:
            di_full = di_q * dt_r.type(4.0)
    else:
        di_full = abs(ci - ri)
        di_q = di_full * dt_r.type(0.25)
    if not (bool(np_mod.isfinite(dr_full)) and bool(np_mod.isfinite(di_full))):
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"extended complex scalar diff overflow at {path}")
        return
    need_diff_sc = re_over or im_over or bool(max(dr_full, di_full) > half_thr_s)
    q_diff = dt_r.type(0.25) if need_diff_sc else dt_r.type(1.0)
    ad_sc = np_mod.hypot(dr_q if re_over else dr_full * q_diff, di_q if im_over else di_full * q_diff)
    need_ref_sc = bool(max(abs(rr), abs(ri)) > half_thr_s)
    q_ref = dt_r.type(0.25) if need_ref_sc else dt_r.type(1.0)
    ref_abs_sc = np_mod.hypot(rr * q_ref, ri * q_ref)
    if not (bool(np_mod.isfinite(ad_sc)) and bool(np_mod.isfinite(ref_abs_sc))):
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"extended complex scalar modulus overflow at {path}")
        return
    ad_ext = ad_sc * (dt_r.type(4.0) if need_diff_sc else dt_r.type(1.0))
    ad_f = float(ad_ext)
    if ad_f == 0.0 and bool(ad_sc > 0):
        ad_f = math.nextafter(0.0, 1.0)
    if math.isfinite(ad_f):
        ctx.stats.max_abs_diff = max(ctx.stats.max_abs_diff, ad_f)
        if need_diff_sc == need_ref_sc:
            rel_f = float(ad_sc / max(ref_abs_sc, dt_r.type(1e-12) * q_ref))
        elif need_diff_sc and not need_ref_sc:
            rel_f = float((ad_sc * dt_r.type(4.0)) / max(ref_abs_sc, dt_r.type(1e-12)))
        else:
            rel_f = float((ad_sc * dt_r.type(0.25)) / max(ref_abs_sc, dt_r.type(1e-12) * dt_r.type(0.25)))
        if math.isfinite(rel_f):
            ctx.stats.max_rel_diff = max(ctx.stats.max_rel_diff, rel_f)
        else:
            ctx.stats.diff_overflow = True
            ctx.stats.fail(f"extended complex scalar rel diff overflow at {path}")
    else:
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"extended complex scalar abs diff overflow at {path}")
    if exact_scalar_keys:
        tol_cmp_ad = ad_sc
        tol_cmp = dt_r.type(0)
    else:
        rtol_term_q = dt_r.type(ctx.rtol) * ref_abs_sc
        atol_d = dt_r.type(ctx.atol)
        if (
            need_diff_sc
            or (need_ref_sc and bool(rtol_term_q * dt_r.type(4.0) > half_thr_s))
            or bool(rtol_term_q > half_thr_s)
            or bool(atol_d > half_thr_s)
        ):
            tol_cmp_ad = ad_sc if need_diff_sc else ad_sc * dt_r.type(0.25)
            rtol_at_q = rtol_term_q if need_ref_sc else rtol_term_q * dt_r.type(0.25)
            tol_cmp = atol_d * dt_r.type(0.25) + rtol_at_q
        else:
            tol_cmp_ad = ad_sc
            rtol_at_1 = rtol_term_q * dt_r.type(4.0) if need_ref_sc else rtol_term_q
            tol_cmp = atol_d + rtol_at_1
    if bool(ad_sc > 0):
        if bool(tol_cmp <= 0) or not bool(np_mod.isfinite(tol_cmp)):
            ctx.stats.norm_violation_inf = True
        else:
            nv_ext = float(tol_cmp_ad / tol_cmp)
            if math.isfinite(nv_ext):
                ctx.stats.max_norm_violation = max(ctx.stats.max_norm_violation, nv_ext)
            else:
                ctx.stats.norm_violation_inf = True
    if ((cr != rr) or (ci != ri)) if exact_scalar_keys else bool(tol_cmp_ad > tol_cmp):
        ctx.stats.fail(f"extended complex scalar mismatch at {path}: {r!r} vs {c!r}")
    return


def _extended_real(ctx: TreeComparison, r: Any, c: Any, path: str, exact_scalar_keys: bool, np_mod: Any) -> None:
    if (
        isinstance(r, (bool, np_mod.bool_))
        or isinstance(c, (bool, np_mod.bool_))
        or not (
            isinstance(r, (int, float, np_mod.integer, np_mod.floating))
            and isinstance(c, (int, float, np_mod.integer, np_mod.floating))
        )
    ):
        ctx.stats.fail(f"extended float scalar type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
        return
    if (
        (isinstance(r, float) and not math.isfinite(r))
        or (isinstance(r, np_mod.floating) and not bool(np_mod.isfinite(r)))
        or (isinstance(c, float) and not math.isfinite(c))
        or (isinstance(c, np_mod.floating) and not bool(np_mod.isfinite(c)))
    ):
        ctx.stats.has_nan_or_inf = True
        ctx.stats.fail(f"non-finite extended float scalar at {path}")
        return
    ctx.stats.n_numeric_non_tensor_leaves += 1
    fr_r = _scalar_to_exact_fraction(r, np_mod)
    fr_c = _scalar_to_exact_fraction(c, np_mod)
    diff_fr = abs(fr_c - fr_r)
    tol_fr = (
        Fraction(0)
        if exact_scalar_keys
        else (Fraction.from_float(float(ctx.atol)) + Fraction.from_float(float(ctx.rtol)) * abs(fr_r))
    )
    try:
        ad_f = float(diff_fr)
        if ad_f == 0.0 and diff_fr > 0:
            ad_f = math.nextafter(0.0, 1.0)
        if math.isfinite(ad_f):
            ctx.stats.max_abs_diff = max(ctx.stats.max_abs_diff, ad_f)
            denom_fr = abs(fr_r) if abs(fr_r) > Fraction(1, 10**12) else Fraction(1, 10**12)
            rel_f = float(diff_fr / denom_fr)
            if math.isfinite(rel_f):
                ctx.stats.max_rel_diff = max(ctx.stats.max_rel_diff, rel_f)
            else:
                ctx.stats.diff_overflow = True
                ctx.stats.fail(f"extended float scalar rel diff overflow at {path}")
        else:
            ctx.stats.diff_overflow = True
            ctx.stats.fail(f"extended float scalar abs diff overflow at {path}")
    except OverflowError:
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"extended float scalar diff overflow at {path}")
    if diff_fr > 0:
        if tol_fr <= 0:
            ctx.stats.norm_violation_inf = True
        else:
            try:
                nv_f_ext = float(diff_fr / tol_fr)
                if math.isfinite(nv_f_ext):
                    ctx.stats.max_norm_violation = max(ctx.stats.max_norm_violation, nv_f_ext)
                else:
                    ctx.stats.norm_violation_inf = True
            except OverflowError:
                ctx.stats.norm_violation_inf = True
    if diff_fr > tol_fr:
        ctx.stats.fail(f"extended float scalar mismatch at {path}: {r!r} vs {c!r}")
    return


def compare_scalar(
    ctx: TreeComparison, r: Any, c: Any, path: str, skip_device_check: bool, exact_scalar_keys: bool
) -> None:
    # Strict non-tensor leaf classification (freeze raw Python scalar subclasses like `TaggedInt(int)` first so exact class + attrs are enforced.)
    if (
        isinstance(r, (int, float, complex, str, bytes)) and type(r) not in (bool, int, float, complex, str, bytes)
    ) or (
        isinstance(c, (int, float, complex, str, bytes)) and type(c) not in (bool, int, float, complex, str, bytes)
    ):
        if type(r) is not type(c):
            ctx.stats.fail(f"scalar subclass mismatch at {path}: {type(r).__qualname__} vs {type(c).__qualname__}")
            return
        ctx.walk(
            _freeze_to_cpu(r),
            _freeze_to_cpu(c),
            path,
            skip_device_check=skip_device_check,
            exact_scalar_keys=exact_scalar_keys,
            track_aliases=False,
        )
        return
    if r is None or c is None:
        if not (r is None and c is None):
            ctx.stats.fail(f"None mismatch at {path}: {r!r} vs {c!r}")
        else:
            ctx.stats.n_metadata_leaves += 1
        return
    if isinstance(r, bool) or isinstance(c, bool):
        if not (isinstance(r, bool) and isinstance(c, bool)) or r is not c:
            ctx.stats.fail(f"bool mismatch at {path}: {r!r} vs {c!r}")
        else:
            ctx.stats.n_numeric_non_tensor_leaves += 1
        return
    if isinstance(r, complex) or isinstance(c, complex):
        return _complex(ctx, r, c, path, exact_scalar_keys)
    if isinstance(r, int) and isinstance(c, int):
        ctx.stats.n_numeric_non_tensor_leaves += 1
        if r != c:
            ctx.stats.fail(f"int mismatch at {path}: {r} vs {c}")
        return
    if isinstance(r, (int, float)) and isinstance(c, (int, float)):
        return _real(ctx, r, c, path, exact_scalar_keys)
    # Pure metadata leaves (strings, inspectable custom objects, etc.) are checked for equality/attrs but NEVER count as numeric evidence.
    if type(r) is type(c):
        if type(r).__eq__ is not object.__eq__ and (_contains_tensor(r) or _contains_tensor(c)):
            ctx.stats.fail(
                f"custom object {type(r).__qualname__} defines custom __eq__ with reachable tensors at {path}; cannot verify equality"
            )
            return
        if type(r).__eq__ is object.__eq__ and _has_inspectable_python_state(r):
            ia = sorted(_iter_instance_attr_items(r, skip_nn_internal=False), key=lambda kv: str(kv[0]))
            ib = sorted(_iter_instance_attr_items(c, skip_nn_internal=False), key=lambda kv: str(kv[0]))
            if [k for k, _ in ia] != [k for k, _ in ib]:
                ctx.stats.fail(f"custom leaf attr keys mismatch at {path}: {type(r).__qualname__}")
                return
            ctx.stats.n_metadata_leaves += 1
            for (ak, rv_a), (_, cv_a) in zip(ia, ib):
                ctx.walk(rv_a, cv_a, f"{path}.{ak}")
            return
        if _safe_eq(r, c) and _other_attrs_equal(r, c):
            ctx.stats.n_metadata_leaves += 1
            return
    ctx.stats.fail(
        f"uncomparable or mismatched leaf at {path}: {type(r).__name__}({r!r}) vs {type(c).__name__}({c!r})"
    )


def _complex(ctx: TreeComparison, r: Any, c: Any, path: str, exact_scalar_keys: bool) -> None:
    if not (isinstance(r, complex) and isinstance(c, complex)):
        ctx.stats.fail(f"complex scalar type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
        return
    if not (math.isfinite(r.real) and math.isfinite(r.imag) and math.isfinite(c.real) and math.isfinite(c.imag)):
        ctx.stats.has_nan_or_inf = True
        ctx.stats.fail(f"non-finite complex scalar at {path}: {r!r} vs {c!r}")
        return
    ctx.stats.n_numeric_non_tensor_leaves += 1
    half_max_c = sys.float_info.max * 0.25
    re_over_c = False
    if max(abs(r.real), abs(c.real)) > half_max_c:
        dr_q_c = abs(c.real * 0.25 - r.real * 0.25)
        if dr_q_c > half_max_c:
            re_over_c = True
            dr_full_c = dr_q_c
        else:
            dr_full_c = dr_q_c * 4.0
    else:
        dr_full_c = abs(c.real - r.real)
        dr_q_c = dr_full_c * 0.25
    im_over_c = False
    if max(abs(r.imag), abs(c.imag)) > half_max_c:
        di_q_c = abs(c.imag * 0.25 - r.imag * 0.25)
        if di_q_c > half_max_c:
            im_over_c = True
            di_full_c = di_q_c
        else:
            di_full_c = di_q_c * 4.0
    else:
        di_full_c = abs(c.imag - r.imag)
        di_q_c = di_full_c * 0.25
    if not (math.isfinite(dr_full_c) and math.isfinite(di_full_c)):
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"complex scalar diff overflow at {path}")
        return
    need_diff_sc_c = re_over_c or im_over_c or (max(dr_full_c, di_full_c) > half_max_c)
    q_diff_c = 0.25 if need_diff_sc_c else 1.0
    ad_sc = math.hypot(dr_q_c if re_over_c else dr_full_c * q_diff_c, di_q_c if im_over_c else di_full_c * q_diff_c)
    need_ref_sc_c = max(abs(r.real), abs(r.imag)) > half_max_c
    q_ref_c = 0.25 if need_ref_sc_c else 1.0
    ref_abs_sc = math.hypot(r.real * q_ref_c, r.imag * q_ref_c)
    if not (math.isfinite(ad_sc) and math.isfinite(ref_abs_sc)):
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"complex scalar modulus overflow at {path}")
        return
    if ad_sc == 0.0:
        ad = 0.0
    elif (not need_diff_sc_c) or ad_sc <= half_max_c:
        ad = (4.0 if need_diff_sc_c else 1.0) * ad_sc
    else:
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"complex scalar abs overflow at {path}")
        return
    ctx.stats.max_abs_diff = max(ctx.stats.max_abs_diff, ad)
    if need_diff_sc_c == need_ref_sc_c:
        rel_c = ad_sc / max(ref_abs_sc, 1e-12 * q_ref_c)
    elif need_diff_sc_c and not need_ref_sc_c:
        rel_c = (ad_sc * 4.0) / max(ref_abs_sc, 1e-12)
    else:
        rel_c = (ad_sc * 0.25) / max(ref_abs_sc, 1e-12 * 0.25)
    if math.isfinite(rel_c):
        ctx.stats.max_rel_diff = max(ctx.stats.max_rel_diff, rel_c)
    else:
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"complex scalar relative diff overflow at {path}")
    # Unified complex modulus tolerance `|c - r| <= ctx.atol + ctx.rtol * |r|` without attenuating tiny components
    if exact_scalar_keys:
        tol_cmp_ad_c = ad_sc
        tol_sc_c = 0.0
    else:
        rtol_term_c = ctx.rtol * ref_abs_sc
        if (
            need_diff_sc_c
            or (need_ref_sc_c and rtol_term_c * 4.0 > half_max_c)
            or rtol_term_c > half_max_c
            or ctx.atol > half_max_c
        ):
            tol_cmp_ad_c = ad_sc if need_diff_sc_c else ad_sc * 0.25
            rtol_at_q_c = rtol_term_c if need_ref_sc_c else rtol_term_c * 0.25
            tol_sc_c = (ctx.atol * 0.25) + rtol_at_q_c
        else:
            tol_cmp_ad_c = ad_sc
            rtol_at_1_c = (rtol_term_c * 4.0) if need_ref_sc_c else rtol_term_c
            tol_sc_c = ctx.atol + rtol_at_1_c
    ctx.stats.record_normalized(tol_cmp_ad_c, tol_sc_c)
    if (r != c) if exact_scalar_keys else (tol_cmp_ad_c > tol_sc_c):
        ctx.stats.fail(f"complex scalar mismatch at {path}: {r!r} vs {c!r}")
    return


def _real(ctx: TreeComparison, r: Any, c: Any, path: str, exact_scalar_keys: bool) -> None:
    if ctx.require_dtype_match and type(r) is not type(c):
        ctx.stats.fail(f"scalar numeric type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
        return
    if (isinstance(r, float) and not math.isfinite(r)) or (isinstance(c, float) and not math.isfinite(c)):
        ctx.stats.has_nan_or_inf = True
        ctx.stats.fail(f"non-finite scalar at {path}: {r!r} vs {c!r}")
        return
    ctx.stats.n_numeric_non_tensor_leaves += 1
    # Exact rational Fraction arithmetic: 100% immune to float53 precision loss AND ambient Decimal context.
    fr = Fraction(r) if isinstance(r, int) else Fraction.from_float(r)
    fc = Fraction(c) if isinstance(c, int) else Fraction.from_float(c)
    ad_frac = abs(fc - fr)
    tol_frac = (
        Fraction(0)
        if exact_scalar_keys
        else (Fraction.from_float(ctx.atol) + Fraction.from_float(ctx.rtol) * abs(fr))
    )
    try:
        ad_f = float(ad_frac)
        if ad_f == 0.0 and ad_frac > 0:
            ad_f = math.nextafter(0.0, 1.0)
        if math.isfinite(ad_f):
            ctx.stats.max_abs_diff = max(ctx.stats.max_abs_diff, ad_f)
            denom = float(abs(fr)) if abs(fr) > Fraction(1, 10**12) else 1e-12
            if math.isfinite(denom) and denom > 0:
                rel_f = ad_f / denom
                if math.isfinite(rel_f):
                    ctx.stats.max_rel_diff = max(ctx.stats.max_rel_diff, rel_f)
                else:
                    ctx.stats.diff_overflow = True
                    ctx.stats.fail(f"scalar relative diff overflow at {path}")
            else:
                ctx.stats.diff_overflow = True
                ctx.stats.fail(f"scalar relative denom overflow at {path}")
        else:
            ctx.stats.diff_overflow = True
            ctx.stats.fail(f"scalar abs diff overflow at {path}")
    except OverflowError:
        ctx.stats.diff_overflow = True
        ctx.stats.fail(f"scalar diff overflow at {path}")
    if ad_frac > 0:
        if tol_frac <= 0:
            ctx.stats.norm_violation_inf = True
        else:
            try:
                nv_fr = float(ad_frac / tol_frac)
                if math.isfinite(nv_fr):
                    ctx.stats.max_norm_violation = max(ctx.stats.max_norm_violation, nv_fr)
                else:
                    ctx.stats.norm_violation_inf = True
            except OverflowError:
                ctx.stats.norm_violation_inf = True
    if ad_frac > tol_frac:
        ctx.stats.fail(f"scalar numeric mismatch at {path}: {r!r} vs {c!r}")
    return
