"""Extended-precision NumPy leaf comparisons."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

from proofline.experiments.errors.scalars import (
    _exact_fraction_tol_check_complex,
    _exact_fraction_tol_check_real,
    _fmt_fraction_failing,
    _np_float_to_exact_fraction,
    _p99_index0,
    _safe_float_inf,
    _safe_scalar_val,
)


def _numpy_numeric_array_witness(
    np_mod: Any,
    ref_arr: Any,
    cand_arr: Any,
    *,
    path: str,
    rtol: float,
    atol: float,
    kind: str = "ndarray",
) -> dict[str, Any]:
    """Full-precision native NumPy numerical comparison for dtypes unsupported by torch.from_numpy (e.g. longdouble, clongdouble, uint64)."""
    shape = tuple(ref_arr.shape)
    numel = int(ref_arr.size)
    if numel == 0:
        return {
            "path": path,
            "kind": kind,
            "shape": list(shape),
            "dtype_ref": str(ref_arr.dtype),
            "dtype_cand": str(cand_arr.dtype),
            "numel": 0,
            "passed": True,
            "max_abs_diff": 0.0,
            "worst_abs_diff": 0.0,
            "max_rel_diff": 0.0,
            "max_norm_violation": 0.0,
            "median_abs_diff": 0.0,
            "p99_abs_diff": 0.0,
            "worst_index": None,
            "max_abs_index": None,
            "ref_value": None,
            "cand_value": None,
            "nan_count": 0,
            "inf_count": 0,
            "ref_nan_count": 0,
            "ref_inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "n_fail_finite": 0,
            "underflow_flush_count": 0,
            "fraction_failing": 0.0,
            "sign_flipped": False,
        }
    r_flat = ref_arr.reshape(-1)
    c_flat = cand_arr.reshape(-1)
    is_int_only = ref_arr.dtype.kind in ("b", "i", "u") and cand_arr.dtype.kind in ("b", "i", "u")
    if is_int_only:
        atol_fr = Fraction(float(atol))
        rtol_fr = Fraction(float(rtol))
        n_fail = 0
        worst_idx_flat = 0
        max_abs_idx_flat = 0
        worst_nv = -1.0
        max_abs_f = 0.0
        max_rel_f = 0.0
        abs_list: list[float] = []
        for i in range(numel):
            rv = int(r_flat[i])
            cv = int(c_flat[i])
            ad_fr = abs(Fraction(cv) - Fraction(rv))
            tol_fr = atol_fr + rtol_fr * abs(Fraction(rv))
            ok_i = ad_fr <= tol_fr
            ad_f = _safe_float_inf(ad_fr)
            abs_list.append(ad_f)
            rel_f = _safe_float_inf(ad_fr / abs(Fraction(rv))) if rv != 0 else (0.0 if ad_fr == 0 else float("inf"))
            if ok_i:
                nv_f = 0.0 if tol_fr <= 0 else _safe_float_inf(ad_fr / tol_fr)
            else:
                n_fail += 1
                nv_f = float("inf") if tol_fr <= 0 else max(_safe_float_inf(ad_fr / tol_fr), math.nextafter(1.0, float("inf")))
            if ad_f > max_abs_f:
                max_abs_f = ad_f
                max_abs_idx_flat = i
            if rel_f > max_rel_f:
                max_rel_f = rel_f
            if nv_f > worst_nv:
                worst_nv = nv_f
                worst_idx_flat = i
        if worst_nv <= 0.0 and max_abs_f > 0.0:
            worst_idx_flat = max_abs_idx_flat
        rv_wi = int(r_flat[worst_idx_flat])
        cv_wi = int(c_flat[worst_idx_flat])
        sign_flip = bool((rv_wi > 0 and cv_wi < 0) or (rv_wi < 0 and cv_wi > 0))
        abs_sorted = sorted(abs_list)
        w_coord = [] if kind == "numpy_scalar" else list(np_mod.unravel_index(worst_idx_flat, shape))
        m_coord = [] if kind == "numpy_scalar" else list(np_mod.unravel_index(max_abs_idx_flat, shape))
        return {
            "path": path,
            "kind": kind,
            "shape": list(shape),
            "dtype_ref": str(ref_arr.dtype),
            "dtype_cand": str(cand_arr.dtype),
            "numel": numel,
            "passed": n_fail == 0,
            "max_abs_diff": max_abs_f,
            "worst_abs_diff": abs_list[worst_idx_flat],
            "max_rel_diff": max_rel_f,
            "max_norm_violation": max(0.0, worst_nv),
            "median_abs_diff": abs_sorted[numel // 2],
            "p99_abs_diff": abs_sorted[_p99_index0(numel)],
            "worst_index": [int(x) for x in w_coord],
            "max_abs_index": [int(x) for x in m_coord],
            "ref_value": _safe_scalar_val(rv_wi),
            "cand_value": _safe_scalar_val(cv_wi),
            "nan_count": 0,
            "inf_count": 0,
            "ref_nan_count": 0,
            "ref_inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "n_fail_finite": n_fail,
            "underflow_flush_count": 0,
            "fraction_failing": _fmt_fraction_failing(n_fail, numel),
            "sign_flipped": sign_flip,
        }
    if (
        (r_flat.dtype.kind in ("i", "u") and r_flat.dtype.itemsize >= 8 and c_flat.dtype.kind in ("f", "c"))
        or (c_flat.dtype.kind in ("i", "u") and c_flat.dtype.itemsize >= 8 and r_flat.dtype.kind in ("f", "c"))
    ):
        # Exact mixed 64-bit integer vs float/complex comparison via infinite-precision Fractions (zero float64/Decimal rounding).
        is_cx_m = r_flat.dtype.kind == "c" or c_flat.dtype.kind == "c"

        def _is_extended_float_dtype(dt_x: Any) -> bool:
            try:
                fi_x = np_mod.finfo(dt_x)
                return bool(int(fi_x.nmant) > 52 or int(fi_x.maxexp) > 1024)
            except Exception:
                return int(getattr(dt_x, "itemsize", 8)) > 8

        atol_fm = Fraction(float(atol))
        rtol_fm = Fraction(float(rtol))

        def _elem_to_frac_pair(el: Any, knd: str) -> tuple[Fraction | None, Fraction | None, bool, bool]:
            if knd in ("i", "u"):
                return Fraction(int(el)), Fraction(0), False, False
            if knd == "c":
                re_v, im_v = el.real, el.imag
                has_nan = bool(np_mod.isnan(re_v) or np_mod.isnan(im_v))
                has_inf = bool(np_mod.isinf(re_v) or np_mod.isinf(im_v))
                if has_nan or has_inf:
                    return None, None, has_nan, has_inf
                rd = _np_float_to_exact_fraction(re_v, np_mod)
                id_ = _np_float_to_exact_fraction(im_v, np_mod)
                return rd, id_, False, False
            has_nan = bool(np_mod.isnan(el))
            has_inf = bool((not has_nan) and np_mod.isinf(el))
            if has_nan or has_inf:
                return None, None, has_nan, has_inf
            fd = _np_float_to_exact_fraction(el, np_mod)
            return fd, Fraction(0), False, False

        nan_c_m = inf_c_m = ref_nan_m = ref_inf_m = nf_mm_m = ref_fin_cand_nf_m = n_fail_fin_m = 0
        max_abs_m = worst_abs_m = max_rel_m = worst_nv_m = 0.0
        worst_i_m = max_abs_i_m = 0
        abs_vals_m: list[float] = []
        for idx_m in range(numel):
            re_r, im_r, r_nan, r_inf = _elem_to_frac_pair(r_flat[idx_m], r_flat.dtype.kind)
            re_c, im_c, c_nan, c_inf = _elem_to_frac_pair(c_flat[idx_m], c_flat.dtype.kind)
            if r_nan:
                ref_nan_m += 1
            if r_inf:
                ref_inf_m += 1
            if c_nan:
                nan_c_m += 1
            if c_inf:
                inf_c_m += 1
            if re_r is None or re_c is None:
                if re_r is not None and re_c is None:
                    ref_fin_cand_nf_m += 1
                nf_mm_m += 1
                abs_vals_m.append(float("inf"))
                if nf_mm_m == 1:
                    worst_i_m = idx_m
                    max_abs_i_m = idx_m
                worst_nv_m = float("inf")
                worst_abs_m = float("inf")
                max_abs_m = float("inf")
                max_rel_m = float("inf")
                continue
            assert im_r is not None and im_c is not None
            if is_cx_m:
                failed_m, ad_fm, rel_fm, nv_fm = _exact_fraction_tol_check_complex(
                    re_r, im_r, re_c, im_c, atol_fm, rtol_fm
                )
            else:
                failed_m, ad_fm, rel_fm, nv_fm = _exact_fraction_tol_check_real(re_r, re_c, atol_fm, rtol_fm)
            abs_vals_m.append(ad_fm)
            if rel_fm > max_rel_m:
                max_rel_m = rel_fm
            if nf_mm_m == 0 and ad_fm > max_abs_m:
                max_abs_m = ad_fm
                max_abs_i_m = idx_m
            if failed_m:
                n_fail_fin_m += 1
            if nf_mm_m == 0 and (nv_fm > worst_nv_m or (nv_fm == worst_nv_m and ad_fm > worst_abs_m)):
                worst_nv_m = nv_fm
                worst_abs_m = ad_fm
                worst_i_m = idx_m
        abs_vals_m.sort()
        n_fail_tot_m = nf_mm_m + n_fail_fin_m
        w_coord_m = [] if kind == "numpy_scalar" else [int(x) for x in np_mod.unravel_index(worst_i_m, shape)]
        m_coord_m = [] if kind == "numpy_scalar" else [int(x) for x in np_mod.unravel_index(max_abs_i_m, shape)]
        rv_m_el = r_flat[worst_i_m]
        cv_m_el = c_flat[worst_i_m]
        sign_flip_m = False
        if not is_cx_m:
            re_rw_m, _im_rw_m, _r_nan_w, _r_inf_w = _elem_to_frac_pair(rv_m_el, r_flat.dtype.kind)
            re_cw_m, _im_cw_m, _c_nan_w, _c_inf_w = _elem_to_frac_pair(cv_m_el, c_flat.dtype.kind)
            if re_rw_m is not None and re_cw_m is not None:
                sign_flip_m = bool((re_rw_m > 0 and re_cw_m < 0) or (re_rw_m < 0 and re_cw_m > 0))
        r_ext_m = r_flat.dtype.kind in ("i", "u") or _is_extended_float_dtype(r_flat.dtype)
        c_ext_m = c_flat.dtype.kind in ("i", "u") or _is_extended_float_dtype(c_flat.dtype)
        return {
            "path": path,
            "kind": kind,
            "shape": list(shape),
            "dtype_ref": str(ref_arr.dtype),
            "dtype_cand": str(cand_arr.dtype),
            "numel": numel,
            "passed": n_fail_tot_m == 0,
            "max_abs_diff": max_abs_m,
            "worst_abs_diff": worst_abs_m,
            "max_rel_diff": max_rel_m,
            "max_norm_violation": worst_nv_m,
            "median_abs_diff": abs_vals_m[numel // 2],
            "p99_abs_diff": abs_vals_m[_p99_index0(numel)],
            "worst_index": w_coord_m,
            "max_abs_index": m_coord_m,
            "ref_value": str(rv_m_el) if r_ext_m else _safe_scalar_val(rv_m_el.item()),
            "cand_value": str(cv_m_el) if c_ext_m else _safe_scalar_val(cv_m_el.item()),
            "nan_count": nan_c_m,
            "inf_count": inf_c_m,
            "ref_nan_count": ref_nan_m,
            "ref_inf_count": ref_inf_m,
            "nonfinite_mismatch_count": nf_mm_m,
            "ref_finite_cand_nonfinite_count": ref_fin_cand_nf_m,
            "n_fail_finite": n_fail_fin_m,
            "underflow_flush_count": 0,
            "fraction_failing": _fmt_fraction_failing(n_fail_tot_m, numel),
            "sign_flipped": sign_flip_m,
        }
    common_dt = np_mod.result_type(r_flat.dtype, c_flat.dtype)
    if common_dt.kind not in ("f", "c"):
        common_dt = np_mod.float64
    rv_a = r_flat.astype(common_dt, copy=False)
    cv_a = c_flat.astype(common_dt, copy=False)
    is_cx = common_dt.kind == "c"
    if is_cx:
        r_fin = np_mod.isfinite(rv_a.real) & np_mod.isfinite(rv_a.imag)
        c_fin = np_mod.isfinite(cv_a.real) & np_mod.isfinite(cv_a.imag)
        nan_c = int(np_mod.sum(np_mod.isnan(cv_a.real) | np_mod.isnan(cv_a.imag)))
        inf_c = int(np_mod.sum(np_mod.isinf(cv_a.real) | np_mod.isinf(cv_a.imag)))
        ref_nan_c = int(np_mod.sum(np_mod.isnan(rv_a.real) | np_mod.isnan(rv_a.imag)))
        ref_inf_c = int(np_mod.sum(np_mod.isinf(rv_a.real) | np_mod.isinf(rv_a.imag)))
        same_re = (rv_a.real == cv_a.real) | (np_mod.isnan(rv_a.real) & np_mod.isnan(cv_a.real))
        same_im = (rv_a.imag == cv_a.imag) | (np_mod.isnan(rv_a.imag) & np_mod.isnan(cv_a.imag))
        fin_both = r_fin & c_fin
        same_nf = (~fin_both) & same_re & same_im
    else:
        r_fin = np_mod.isfinite(rv_a)
        c_fin = np_mod.isfinite(cv_a)
        nan_c = int(np_mod.sum(np_mod.isnan(cv_a)))
        inf_c = int(np_mod.sum(np_mod.isinf(cv_a)))
        ref_nan_c = int(np_mod.sum(np_mod.isnan(rv_a)))
        ref_inf_c = int(np_mod.sum(np_mod.isinf(rv_a)))
        fin_both = r_fin & c_fin
        same_nf = (~fin_both) & ((rv_a == cv_a) | (np_mod.isnan(rv_a) & np_mod.isnan(cv_a)))
    bad_nf = (~fin_both) & (~same_nf)
    nf_mm = int(np_mod.sum(bad_nf))
    ref_fin_cand_nf = int(np_mod.sum(r_fin & (~c_fin)))
    with np_mod.errstate(over="ignore", divide="ignore", invalid="ignore"):
        r_mag = np_mod.abs(rv_a)
        ad_all = np_mod.where(fin_both, np_mod.abs(cv_a - rv_a), 0.0)
        tol_all = float(atol) + float(rtol) * np_mod.where(fin_both, r_mag, 0.0)
        fail_fin = fin_both & (ad_all > tol_all)
        n_fail_fin = int(np_mod.sum(fail_fin))
        if cand_arr.dtype.kind == "f":
            min_norm_c = np_mod.finfo(cand_arr.dtype).tiny
            uf_c = int(np_mod.sum(fail_fin & (r_mag > 0) & (r_mag < min_norm_c) & (np_mod.abs(cv_a) == 0)))
        else:
            uf_c = 0
        n_fail_tot = nf_mm + n_fail_fin
        nv_fin = np_mod.where(
            fin_both,
            np_mod.where(
                tol_all > 0,
                ad_all / tol_all,
                np_mod.where(ad_all > 0, np_mod.inf, 0.0),
            ),
            0.0,
        )
        rel_fin = np_mod.where(
            fin_both,
            np_mod.where(r_mag > 0, ad_all / r_mag, np_mod.where(ad_all > 0, np_mod.inf, 0.0)),
            0.0,
        )
        over_np = fin_both & (~np_mod.isfinite(ad_all) | ~np_mod.isfinite(tol_all) | ~np_mod.isfinite(r_mag))
        eps_np = float(np_mod.finfo(ad_all.dtype).eps) if ad_all.dtype.kind == "f" else float(np_mod.finfo(np_mod.float64).eps)
        near_bnd_np = fin_both & (~over_np) & (
            ((ad_all > 0) & (np_mod.abs(ad_all - tol_all) <= (64.0 * eps_np) * np_mod.maximum(ad_all, tol_all)))
            | ((ad_all == 0) & (rv_a != cv_a))
        )
        still_over_np = np_mod.zeros(rv_a.shape, dtype=bool)
        if bool(np_mod.any(over_np)):
            sc_dt = rv_a.real.dtype if is_cx else rv_a.dtype
            sc_val = sc_dt.type(0.25)
            r_sc = rv_a * sc_val
            c_sc = cv_a * sc_val
            ad_sc = np_mod.where(fin_both, np_mod.abs(c_sc - r_sc), 0.0)
            rm_sc = np_mod.where(fin_both, np_mod.abs(r_sc), 0.0)
            tol_sc = (float(atol) * 0.25) + float(rtol) * rm_sc
            ok_sc = over_np & np_mod.isfinite(ad_sc) & np_mod.isfinite(rm_sc) & np_mod.isfinite(tol_sc)
            near_sc = ok_sc & (ad_sc > 0) & (np_mod.abs(ad_sc - tol_sc) <= (64.0 * eps_np) * np_mod.maximum(ad_sc, tol_sc))
            ok_sc_clean = ok_sc & (~near_sc)
            fail_sc = ad_sc > tol_sc
            nv_sc = np_mod.where(tol_sc > 0, ad_sc / tol_sc, np_mod.where(ad_sc > 0, np_mod.inf, 0.0))
            rel_sc = np_mod.where(rm_sc > 0, ad_sc / rm_sc, np_mod.where(ad_sc > 0, np_mod.inf, 0.0))
            fail_fin = np_mod.where(ok_sc_clean, fail_sc, fail_fin)
            nv_fin = np_mod.where(ok_sc_clean, nv_sc, nv_fin)
            rel_fin = np_mod.where(ok_sc_clean, rel_sc, rel_fin)
            still_over_np = over_np & (~ok_sc_clean)
        need_exact_np = still_over_np | near_bnd_np
        if bool(np_mod.any(need_exact_np)):
            atol_fn = Fraction(float(atol))
            rtol_fn = Fraction(float(rtol))
            for oi_np in np_mod.flatnonzero(need_exact_np).tolist():
                rv_o_np = rv_a[oi_np]
                cv_o_np = cv_a[oi_np]
                if is_cx:
                    r_re_f = _np_float_to_exact_fraction(rv_o_np.real, np_mod)
                    r_im_f = _np_float_to_exact_fraction(rv_o_np.imag, np_mod)
                    c_re_f = _np_float_to_exact_fraction(cv_o_np.real, np_mod)
                    c_im_f = _np_float_to_exact_fraction(cv_o_np.imag, np_mod)
                    failed_ex, _ad_ex, rel_ex, nv_ex = _exact_fraction_tol_check_complex(
                        r_re_f, r_im_f, c_re_f, c_im_f, atol_fn, rtol_fn
                    )
                else:
                    r_f = _np_float_to_exact_fraction(rv_o_np, np_mod)
                    c_f = _np_float_to_exact_fraction(cv_o_np, np_mod)
                    failed_ex, _ad_ex, rel_ex, nv_ex = _exact_fraction_tol_check_real(r_f, c_f, atol_fn, rtol_fn)
                fail_fin[oi_np] = failed_ex
                nv_fin[oi_np] = nv_ex
                rel_fin[oi_np] = rel_ex
        if bool(np_mod.any(over_np)) or bool(np_mod.any(need_exact_np)):
            n_fail_fin = int(np_mod.sum(fail_fin))
            if cand_arr.dtype.kind == "f":
                min_norm_c = np_mod.finfo(cand_arr.dtype).tiny
                uf_c = int(np_mod.sum(fail_fin & (r_mag > 0) & (r_mag < min_norm_c) & (np_mod.abs(cv_a) == 0)))
            n_fail_tot = nf_mm + n_fail_fin
    nv_all = np_mod.where(bad_nf, np_mod.inf, nv_fin)
    if nf_mm > 0:
        max_abs_idx_flat = int(np_mod.flatnonzero(bad_nf)[0])
        worst_idx_flat = max_abs_idx_flat
        worst_nv_f = float("inf")
        worst_abs_f = float("inf")
        max_abs_f = float("inf")
        max_rel_f = float("inf")
    else:
        max_abs_idx_flat = int(np_mod.argmax(ad_all))
        worst_idx_flat = int(np_mod.argmax(nv_all if float(np_mod.max(nv_all)) > 0.0 else ad_all))
        worst_nv_f = float(nv_all[worst_idx_flat])
        if n_fail_fin > 0 and worst_nv_f <= 1.0:
            worst_nv_f = math.nextafter(1.0, float("inf"))
        worst_abs_f = float(ad_all[worst_idx_flat])
        max_abs_f = float(ad_all[max_abs_idx_flat])
        max_rel_f = float(np_mod.max(rel_fin))
    eff_diff = np_mod.where(bad_nf, np_mod.inf, ad_all)
    eff_sorted = np_mod.sort(eff_diff)
    med_f = float(eff_sorted[numel // 2])
    p99_f = float(eff_sorted[_p99_index0(numel)])
    rv_el = rv_a[worst_idx_flat]
    cv_el = cv_a[worst_idx_flat]

    def _np_loses_f64_precision(el: Any) -> bool:
        if is_cx:
            re_e, im_e = el.real, el.imag
            re_f, im_f = float(re_e), float(im_e)
            return bool(
                (bool(np_mod.isfinite(re_e)) and (not math.isfinite(re_f) or type(re_e)(re_f) != re_e))
                or (bool(np_mod.isfinite(im_e)) and (not math.isfinite(im_f) or type(im_e)(im_f) != im_e))
            )
        ef = float(el)
        return bool(np_mod.isfinite(el)) and (not math.isfinite(ef) or type(el)(ef) != el)

    use_exact_str = _np_loses_f64_precision(rv_el) or _np_loses_f64_precision(cv_el)
    if is_cx:
        rv_val_out: Any = str(rv_el) if use_exact_str else _safe_scalar_val(complex(float(rv_el.real), float(rv_el.imag)))
        cv_val_out: Any = str(cv_el) if use_exact_str else _safe_scalar_val(complex(float(cv_el.real), float(cv_el.imag)))
        sign_flip = False
    else:
        rv_val_out = str(rv_el) if use_exact_str else _safe_scalar_val(float(rv_el))
        cv_val_out = str(cv_el) if use_exact_str else _safe_scalar_val(float(cv_el))
        sign_flip = bool(
            bool(np_mod.isfinite(rv_el))
            and bool(np_mod.isfinite(cv_el))
            and ((rv_el > 0 and cv_el < 0) or (rv_el < 0 and cv_el > 0))
        )
    w_coord = [] if kind == "numpy_scalar" else [int(x) for x in np_mod.unravel_index(worst_idx_flat, shape)]
    m_coord = [] if kind == "numpy_scalar" else [int(x) for x in np_mod.unravel_index(max_abs_idx_flat, shape)]
    return {
        "path": path,
        "kind": kind,
        "shape": list(shape),
        "dtype_ref": str(ref_arr.dtype),
        "dtype_cand": str(cand_arr.dtype),
        "numel": numel,
        "passed": n_fail_tot == 0,
        "max_abs_diff": max_abs_f,
        "worst_abs_diff": worst_abs_f,
        "max_rel_diff": max_rel_f,
        "max_norm_violation": worst_nv_f,
        "median_abs_diff": med_f,
        "p99_abs_diff": p99_f,
        "worst_index": w_coord,
        "max_abs_index": m_coord,
        "ref_value": rv_val_out,
        "cand_value": cv_val_out,
        "nan_count": nan_c,
        "inf_count": inf_c,
        "ref_nan_count": ref_nan_c,
        "ref_inf_count": ref_inf_c,
        "nonfinite_mismatch_count": nf_mm,
        "ref_finite_cand_nonfinite_count": ref_fin_cand_nf,
        "n_fail_finite": n_fail_fin,
        "underflow_flush_count": uf_c,
        "fraction_failing": _fmt_fraction_failing(n_fail_tot, numel),
        "sign_flipped": sign_flip,
    }
