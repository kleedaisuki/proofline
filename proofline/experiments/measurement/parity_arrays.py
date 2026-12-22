"""Preserve NumPy view, mask, dtype, endian and extended precision semantics."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch

from proofline.experiments.measurement.copy_policy import (
    _serialize_np_dtype_metadata_safe,
)
from proofline.experiments.measurement.freeze import (
    _freeze_to_cpu,
)
from proofline.experiments.measurement.frozen import (
    _FrozenNdarray,
    _FrozenNdarraySubclass,
)

from .parity_tensor import _compare_tensor_leaf

if TYPE_CHECKING:
    from .parity import TreeComparison


def compare_array_subclass(ctx: TreeComparison, r: Any, c: Any, path: str, exact_scalar_keys: bool) -> None:
    if not (isinstance(r, _FrozenNdarraySubclass) and isinstance(c, _FrozenNdarraySubclass)):
        ctx.stats.fail(f"ndarray subclass mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
        return
    if r.cls is not c.cls or r.is_masked != c.is_masked:
        ctx.stats.fail(f"ndarray subclass type mismatch at {path}: {r.cls.__qualname__} vs {c.cls.__qualname__}")
        return
    if r.unverified_custom_eq or c.unverified_custom_eq:
        ctx.stats.fail(
            f"ndarray subclass {r.cls.__qualname__} defines custom __eq__ at {path}; cannot verify equality"
        )
        return
    if [k for k, _ in r.custom_attrs] != [k for k, _ in c.custom_attrs]:
        ctx.stats.fail(f"ndarray subclass attr keys mismatch at {path}: {r.cls.__qualname__}")
        return
    for (ak, rv), (_, cv) in zip(r.custom_attrs, c.custom_attrs):
        ctx.walk(rv, cv, f"{path}.<attr:{ak}>", exact_scalar_keys=exact_scalar_keys)
    if isinstance(r.frozen_nd, _FrozenNdarray) and isinstance(c.frozen_nd, _FrozenNdarray):
        if (
            r.frozen_nd.orig_writeable != c.frozen_nd.orig_writeable
            or r.frozen_nd.orig_aligned != c.frozen_nd.orig_aligned
        ):
            ctx.stats.fail(
                f"ndarray subclass flags mismatch at {path}: "
                f"writeable/aligned=({r.frozen_nd.orig_writeable}, {r.frozen_nd.orig_aligned}) vs "
                f"({c.frozen_nd.orig_writeable}, {c.frozen_nd.orig_aligned})"
            )
            return
    if r.is_masked:
        np_mod_m: Any = ctx.numpy
        if r.data.shape != c.data.shape:
            ctx.stats.fail(f"MaskedArray shape mismatch at {path}: {r.data.shape} vs {c.data.shape}")
            return
        if ctx.require_dtype_match and r.data.dtype != c.data.dtype:
            ctx.stats.fail(f"MaskedArray dtype mismatch at {path}: {r.data.dtype} vs {c.data.dtype}")
            return
        if r.hardmask != c.hardmask:
            ctx.stats.fail(f"MaskedArray hardmask mismatch at {path}: {r.hardmask} vs {c.hardmask}")
            return

        def _np_eq_collapsed(a_n: Any, b_n: Any) -> bool:
            if np_mod_m is None:
                return True
            if a_n.size == 0:
                return True
            ac_n, bc_n = a_n, b_n
            if ac_n.size > 1 and any(
                d > 1 and sa == 0 and sb == 0 for d, sa, sb in zip(ac_n.shape, ac_n.strides, bc_n.strides)
            ):
                idx_n = tuple(
                    slice(0, 1) if (d > 1 and sa == 0 and sb == 0) else slice(None)
                    for d, sa, sb in zip(ac_n.shape, ac_n.strides, bc_n.strides)
                )
                ac_n = ac_n[idx_n]
                bc_n = bc_n[idx_n]
            if ac_n.size > 2 * ctx.chunk_elements:
                ax_m = max(range(ac_n.ndim), key=lambda k: ac_n.shape[k])
                d_m = ac_n.shape[ax_m]
                if d_m > 1:
                    step_m = max(1, ctx.chunk_elements // max(1, ac_n.size // d_m))
                    if step_m < d_m:
                        sl_m = [slice(None)] * ac_n.ndim
                        for off_m in range(0, d_m, step_m):
                            sl_m[ax_m] = slice(off_m, min(d_m, off_m + step_m))
                            if not _np_eq_collapsed(ac_n[tuple(sl_m)], bc_n[tuple(sl_m)]):
                                return False
                        return True
            return bool(np_mod_m.array_equal(ac_n, bc_n))

        if r.mask.shape != c.mask.shape or r.mask.dtype != c.mask.dtype or not _np_eq_collapsed(r.mask, c.mask):
            ctx.stats.fail(f"MaskedArray mask mismatch at {path}")
            return
        # Verify fill_value and _optinfo purely as MaskedArray metadata so fill_value never satisfies numeric output evidence.
        pre_el_m = ctx.stats.n_elements_compared
        pre_num_m = ctx.stats.n_numeric_non_tensor_leaves
        pre_abs_m = ctx.stats.max_abs_diff
        pre_rel_m = ctx.stats.max_rel_diff
        pre_nv_m = ctx.stats.max_norm_violation
        pre_nv_inf_m = ctx.stats.norm_violation_inf
        ctx.walk(
            r.fill_value,
            c.fill_value,
            f"{path}.fill_value",
            skip_device_check=True,
            exact_scalar_keys=exact_scalar_keys,
            track_aliases=False,
        )
        ctx.walk(
            r.optinfo,
            c.optinfo,
            f"{path}._optinfo",
            skip_device_check=True,
            exact_scalar_keys=exact_scalar_keys,
            track_aliases=False,
        )
        ctx.stats.max_abs_diff = pre_abs_m
        ctx.stats.max_rel_diff = pre_rel_m
        ctx.stats.max_norm_violation = pre_nv_m
        ctx.stats.norm_violation_inf = pre_nv_inf_m
        if ctx.stats.n_elements_compared > pre_el_m or ctx.stats.n_numeric_non_tensor_leaves > pre_num_m:
            ctx.stats.n_elements_compared = pre_el_m
            ctx.stats.n_numeric_non_tensor_leaves = pre_num_m
            ctx.stats.n_metadata_leaves += 1
        r_names_m = getattr(r.data.dtype, "names", None)
        c_names_m = getattr(c.data.dtype, "names", None)
        if bool(r_names_m) != bool(c_names_m) or (r_names_m and r_names_m != c_names_m):
            ctx.stats.fail(f"MaskedArray structured field names mismatch at {path}: {r_names_m} vs {c_names_m}")
            return

        def _walk_masked_fields(rd_f: Any, cd_f: Any, rm_f: Any, cm_f: Any, f_path: str) -> None:
            if rd_f.size == 0:
                return
            rd_c, cd_c, rm_c, cm_c = rd_f, cd_f, rm_f, cm_f
            if rd_c.size > 1 and any(
                d > 1 and srd == 0 and scd == 0 and srm == 0 and scm == 0
                for d, srd, scd, srm, scm in zip(rd_c.shape, rd_c.strides, cd_c.strides, rm_c.strides, cm_c.strides)
            ):
                idx_f = tuple(
                    slice(0, 1) if (d > 1 and srd == 0 and scd == 0 and srm == 0 and scm == 0) else slice(None)
                    for d, srd, scd, srm, scm in zip(
                        rd_c.shape, rd_c.strides, cd_c.strides, rm_c.strides, cm_c.strides
                    )
                )
                rd_c, cd_c, rm_c, cm_c = rd_c[idx_f], cd_c[idx_f], rm_c[idx_f], cm_c[idx_f]
            scale_f = int(rd_f.size) // max(1, int(rd_c.size))
            rd_names = getattr(rd_c.dtype, "names", None)
            cd_names = getattr(cd_c.dtype, "names", None)
            if bool(rd_names) != bool(cd_names) or (rd_names and rd_names != cd_names):
                ctx.stats.fail(f"MaskedArray structured sub-field mismatch at {f_path}: {rd_names} vs {cd_names}")
                return
            pre_el_f = ctx.stats.n_elements_compared
            if rd_names:
                rm_names = getattr(rm_c.dtype, "names", None)
                cm_names = getattr(cm_c.dtype, "names", None)
                for fn_sub in rd_names:
                    rm_sub = rm_c[fn_sub] if (rm_names and fn_sub in rm_names) else rm_c
                    cm_sub = cm_c[fn_sub] if (cm_names and fn_sub in cm_names) else cm_c
                    _walk_masked_fields(rd_c[fn_sub], cd_c[fn_sub], rm_sub, cm_sub, f"{f_path}[{fn_sub!r}]")
            else:
                if rd_c.size > 2 * ctx.chunk_elements:
                    ax_c = max(range(rd_c.ndim), key=lambda k: rd_c.shape[k])
                    d_c = rd_c.shape[ax_c]
                    if d_c > 1:
                        step_c = max(1, ctx.chunk_elements // max(1, rd_c.size // d_c))
                        if step_c < d_c:
                            sl_c = [slice(None)] * rd_c.ndim
                            for off_c in range(0, d_c, step_c):
                                sl_c[ax_c] = slice(off_c, min(d_c, off_c + step_c))
                                t_sl = tuple(sl_c)
                                _walk_masked_fields(rd_c[t_sl], cd_c[t_sl], rm_c[t_sl], cm_c[t_sl], f_path)
                            if scale_f > 1:
                                ctx.stats.n_elements_compared = (
                                    pre_el_f + (ctx.stats.n_elements_compared - pre_el_f) * scale_f
                                )
                            return
                valid_r = rd_c[~rm_c]
                valid_c = cd_c[~cm_c]
                ctx.walk(
                    valid_r,
                    valid_c,
                    f_path,
                    skip_device_check=True,
                    exact_scalar_keys=exact_scalar_keys,
                    track_aliases=False,
                )
            if scale_f > 1:
                ctx.stats.n_elements_compared = pre_el_f + (ctx.stats.n_elements_compared - pre_el_f) * scale_f

        _walk_masked_fields(r.data, c.data, r.mask, c.mask, f"{path}.valid_data")
        return
    ctx.walk(
        r.data,
        c.data,
        f"{path}.data",
        skip_device_check=True,
        exact_scalar_keys=exact_scalar_keys,
        track_aliases=False,
    )
    return


def _np_dt_cat(dt_o: Any) -> str:
    k_c = getattr(dt_o, "kind", "")
    if k_c == "b":
        return "bool"
    if k_c in ("i", "u"):
        return "int"
    if k_c == "f":
        return "float"
    if k_c == "c":
        return "complex"
    nm_c = str(dt_o).lower()
    if any(tok in nm_c for tok in ("float", "bfloat", "fp8", "fp4")):
        return "float"
    if "complex" in nm_c:
        return "complex"
    return f"other:{k_c}:{nm_c}"


def _iter_ndarray_chunks(ra: Any, ca: Any, max_elems: int) -> Any:
    if ra.size > max_elems:
        split_ax = None
        best_dim = 1
        for ax_i, d_sz in enumerate(ra.shape):
            if d_sz > best_dim:
                best_dim = d_sz
                split_ax = ax_i
        if split_ax is not None and best_dim > 1:
            sub_st = max(1, ra.size // best_dim)
            step_np = max(1, max_elems // sub_st)
            if step_np < best_dim:
                for off_np in range(0, best_dim, step_np):
                    sl_t = tuple(
                        slice(off_np, min(best_dim, off_np + step_np)) if i == split_ax else slice(None)
                        for i in range(ra.ndim)
                    )
                    yield from _iter_ndarray_chunks(ra[sl_t], ca[sl_t], max_elems)
                return
    yield ra, ca


def _to_native_torch_chunk(arr_c: Any) -> torch.Tensor:
    dt_c = arr_c.dtype
    if getattr(dt_c, "byteorder", "=") not in ("=", "|") and not getattr(dt_c, "isnative", True):
        arr_native = arr_c.astype(dt_c.newbyteorder("="), copy=True)
    else:
        arr_native = arr_c.copy()
    return torch.from_numpy(arr_native)


def compare_array(
    ctx: TreeComparison, r: Any, c: Any, path: str, skip_device_check: bool, exact_scalar_keys: bool
) -> None:
    np_mod: Any = ctx.numpy
    if isinstance(r, _FrozenNdarray) or isinstance(c, _FrozenNdarray):
        if not (isinstance(r, _FrozenNdarray) and isinstance(c, _FrozenNdarray)):
            ctx.stats.fail(f"ndarray type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
            return
        r_arr = r.array
        c_arr = c.array
    else:
        if np_mod is None or not (isinstance(r, np_mod.ndarray) and isinstance(c, np_mod.ndarray)):
            ctx.stats.fail(f"ndarray type mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
            return
        if type(r) is not type(c):
            ctx.stats.fail(f"ndarray subclass mismatch at {path}: {type(r).__qualname__} vs {type(c).__qualname__}")
            return
        if type(r) is not np_mod.ndarray:
            ctx.walk(
                _freeze_to_cpu(r),
                _freeze_to_cpu(c),
                path,
                skip_device_check=skip_device_check,
                exact_scalar_keys=exact_scalar_keys,
                track_aliases=False,
            )
            return
        r_arr = r
        c_arr = c
    if r_arr.shape != c_arr.shape:
        ctx.stats.fail(f"ndarray shape mismatch at {path}: {r_arr.shape} vs {c_arr.shape}")
        return
    if ctx.require_dtype_match and r_arr.dtype != c_arr.dtype:
        ctx.stats.fail(f"ndarray dtype mismatch at {path}: {r_arr.dtype} vs {c_arr.dtype}")
        return
    r_names_a = getattr(r_arr.dtype, "names", None)
    c_names_a = getattr(c_arr.dtype, "names", None)
    if bool(r_names_a) != bool(c_names_a) or (r_names_a and r_names_a != c_names_a):
        ctx.stats.fail(f"ndarray structured field names mismatch at {path}: {r_names_a} vs {c_names_a}")
        return
    if (
        ctx.require_dtype_match
        and r_names_a
        and _serialize_np_dtype_metadata_safe(r_arr.dtype) != _serialize_np_dtype_metadata_safe(c_arr.dtype)
    ):
        ctx.stats.fail(f"ndarray structured dtype mismatch at {path}: {r_arr.dtype!r} vs {c_arr.dtype!r}")
        return
    if not r_names_a:
        if _np_dt_cat(r_arr.dtype) != _np_dt_cat(c_arr.dtype):
            ctx.stats.fail(f"ndarray dtype category mismatch at {path}: {r_arr.dtype} vs {c_arr.dtype}")
            return
    r_wr = r.orig_writeable if isinstance(r, _FrozenNdarray) else bool(r_arr.flags.writeable)
    c_wr = c.orig_writeable if isinstance(c, _FrozenNdarray) else bool(c_arr.flags.writeable)
    r_al = r.orig_aligned if isinstance(r, _FrozenNdarray) else bool(r_arr.flags.aligned)
    c_al = c.orig_aligned if isinstance(c, _FrozenNdarray) else bool(c_arr.flags.aligned)
    if r_wr != c_wr or r_al != c_al:
        ctx.stats.fail(f"ndarray flags mismatch at {path}: writeable/aligned=({r_wr}, {r_al}) vs ({c_wr}, {c_al})")
        return
    r_cmp_arr, c_cmp_arr = r_arr, c_arr
    if r_arr.size > 1 and any(
        d > 1 and sr == 0 and sc == 0 for d, sr, sc in zip(r_arr.shape, r_arr.strides, c_arr.strides)
    ):
        idx_sl_nd = tuple(
            slice(0, 1) if (d > 1 and sr == 0 and sc == 0) else slice(None)
            for d, sr, sc in zip(r_arr.shape, r_arr.strides, c_arr.strides)
        )
        r_cmp_arr = r_arr[idx_sl_nd]
        c_cmp_arr = c_arr[idx_sl_nd]
    if r_names_a:
        if r_arr.size == 0:
            return
        pre_el_st = ctx.stats.n_elements_compared
        for fn_a in r_names_a:
            ctx.walk(
                r_cmp_arr[fn_a],
                c_cmp_arr[fn_a],
                f"{path}[{fn_a!r}]",
                skip_device_check=True,
                exact_scalar_keys=exact_scalar_keys,
                track_aliases=False,
            )
        if r_cmp_arr.size != r_arr.size and r_cmp_arr.size > 0:
            ctx.stats.n_elements_compared = pre_el_st + (ctx.stats.n_elements_compared - pre_el_st) * (
                int(r_arr.size) // int(r_cmp_arr.size)
            )
        return
    is_ext_f = (r_arr.dtype.kind == "f" and r_arr.dtype.itemsize > 8) or (
        c_arr.dtype.kind == "f" and c_arr.dtype.itemsize > 8
    )
    is_ext_c = (r_arr.dtype.kind == "c" and r_arr.dtype.itemsize > 16) or (
        c_arr.dtype.kind == "c" and c_arr.dtype.itemsize > 16
    )
    if is_ext_f or is_ext_c:
        ctx.stats.n_tensors += 1
        ctx.stats.unique_tensor_pairs_compared += 1
        if r_arr.size == 0:
            return
        ctx.stats.n_elements_compared += int(r_arr.size)
        if np_mod is None:
            ctx.stats.fail(f"numpy unavailable for extended dtype comparison at {path}")
            return
        if is_ext_c:
            return _complex_array(ctx, r_cmp_arr, c_cmp_arr, path, np_mod)
        return _real_array(ctx, r_cmp_arr, c_cmp_arr, path, np_mod)
    try:
        pre_n_t_nd = ctx.stats.n_tensors
        pre_u_t_nd = ctx.stats.unique_tensor_pairs_compared
        pre_el_nd = ctx.stats.n_elements_compared
        for r_ch, c_ch in _iter_ndarray_chunks(r_cmp_arr, c_cmp_arr, 2 * ctx.chunk_elements):
            ok_ch = _compare_tensor_leaf(
                ctx,
                _to_native_torch_chunk(r_ch),
                _to_native_torch_chunk(c_ch),
                "cpu",
                "cpu",
                (),
                (),
                path,
                t_skip_device_check=True,
            )
            ctx.stats.n_tensors = pre_n_t_nd + 1
            ctx.stats.unique_tensor_pairs_compared = pre_u_t_nd + 1
            if not ok_ch:
                break
        if r_cmp_arr.size != r_arr.size:
            ctx.stats.n_elements_compared = pre_el_nd + int(r_arr.size)
    except Exception as exc:
        ctx.stats.fail(f"unsupported ndarray dtype at {path}: {exc}")
    return


def _complex_array(ctx: TreeComparison, r: Any, c: Any, path: str, np_mod: Any) -> None:
    half_thr_np = np_mod.finfo(r.real.dtype).max * np_mod.asarray(0.25, dtype=r.real.dtype)
    one_np = np_mod.asarray(1.0, dtype=r.real.dtype)
    q_np = np_mod.asarray(0.25, dtype=r.real.dtype)
    inv_np = np_mod.asarray(4.0, dtype=r.real.dtype)
    for r_ch, c_ch in _iter_ndarray_chunks(r, c, 2 * ctx.chunk_elements):
        if not (
            bool(np_mod.isfinite(r_ch.real).all())
            and bool(np_mod.isfinite(r_ch.imag).all())
            and bool(np_mod.isfinite(c_ch.real).all())
            and bool(np_mod.isfinite(c_ch.imag).all())
        ):
            ctx.stats.has_nan_or_inf = True
            ctx.stats.fail(f"non-finite extended complex ndarray at {path}")
            return
        re_mask = (np_mod.abs(r_ch.real) > half_thr_np) | (np_mod.abs(c_ch.real) > half_thr_np)
        im_mask = (np_mod.abs(r_ch.imag) > half_thr_np) | (np_mod.abs(c_ch.imag) > half_thr_np)
        re_sc_np = np_mod.where(re_mask, q_np, one_np)
        im_sc_np = np_mod.where(im_mask, q_np, one_np)
        dr_sc = np_mod.abs(c_ch.real * re_sc_np - r_ch.real * re_sc_np)
        di_sc = np_mod.abs(c_ch.imag * im_sc_np - r_ch.imag * im_sc_np)
        if not (bool(np_mod.isfinite(dr_sc).all()) and bool(np_mod.isfinite(di_sc).all())):
            ctx.stats.diff_overflow = True
            ctx.stats.fail(f"extended complex ndarray diff overflow at {path}")
            return
        dr_full = np_mod.where(re_mask, dr_sc * inv_np, dr_sc)
        di_full = np_mod.where(im_mask, di_sc * inv_np, di_sc)
        diff_big_np = (
            (dr_full > half_thr_np)
            | (di_full > half_thr_np)
            | (~np_mod.isfinite(dr_full))
            | (~np_mod.isfinite(di_full))
        )
        dr_norm = np_mod.where(diff_big_np, np_mod.where(re_mask, dr_sc, dr_sc * q_np), dr_full)
        di_norm = np_mod.where(diff_big_np, np_mod.where(im_mask, di_sc, di_sc * q_np), di_full)
        ad_sc_m = np_mod.hypot(dr_norm, di_norm)
        ad_ext_full = np_mod.where(diff_big_np, ad_sc_m * inv_np, ad_sc_m)
        if not (bool(np_mod.isfinite(ad_sc_m).all()) and bool(np_mod.isfinite(ad_ext_full).all())):
            ctx.stats.diff_overflow = True
            ctx.stats.fail(f"extended complex ndarray modulus overflow at {path}")
            return
        r_big_np = (np_mod.abs(r_ch.real) > half_thr_np) | (np_mod.abs(r_ch.imag) > half_thr_np)
        r_sc_arr = np_mod.where(r_big_np, q_np, one_np)
        ref_abs_sc = np_mod.hypot(r_ch.real * r_sc_arr, r_ch.imag * r_sc_arr)
        if not bool(np_mod.isfinite(ref_abs_sc).all()):
            ctx.stats.diff_overflow = True
            ctx.stats.fail(f"extended complex ndarray ref modulus overflow at {path}")
            return
        ref_full_np = np_mod.where(r_big_np, ref_abs_sc * inv_np, ref_abs_sc)
        max_ad_full = np_mod.max(ad_ext_full)
        cur_abs = float(max_ad_full)
        if cur_abs == 0.0 and bool(max_ad_full > 0):
            cur_abs = math.nextafter(0.0, 1.0)
        rel_den_np = np_mod.maximum(
            ref_abs_sc, np_mod.where(r_big_np, q_np, one_np) * np_mod.asarray(1e-12, dtype=ad_sc_m.dtype)
        )
        d_rel_np = np_mod.where(r_big_np, np_mod.where(diff_big_np, ad_sc_m, ad_ext_full * q_np), ad_ext_full)
        cur_rel = float(np_mod.max(d_rel_np / rel_den_np))
        if math.isfinite(cur_abs):
            ctx.stats.max_abs_diff = max(ctx.stats.max_abs_diff, cur_abs)
        else:
            ctx.stats.diff_overflow = True
            ctx.stats.fail(f"extended complex ndarray abs diff overflow at {path}")
            return
        if math.isfinite(cur_rel):
            ctx.stats.max_rel_diff = max(ctx.stats.max_rel_diff, cur_rel)
        else:
            ctx.stats.diff_overflow = True
            ctx.stats.fail(f"extended complex ndarray rel diff overflow at {path}")
            return
        tol_full_np = (
            np_mod.asarray(ctx.atol, dtype=ad_sc_m.dtype)
            + np_mod.asarray(ctx.rtol, dtype=ad_sc_m.dtype) * ref_full_np
        )
        use_sc_np = r_big_np & (ctx.rtol > 0.0) & (diff_big_np | (~np_mod.isfinite(tol_full_np)))
        ad_sc = np_mod.where(use_sc_np, np_mod.where(diff_big_np, ad_sc_m, ad_ext_full * q_np), ad_ext_full)
        tol_sc = np_mod.where(
            use_sc_np,
            np_mod.asarray(ctx.atol, dtype=ad_sc_m.dtype) * q_np
            + np_mod.asarray(ctx.rtol, dtype=ad_sc_m.dtype) * ref_abs_sc,
            tol_full_np,
        )
        nz_p = ad_sc > 0
        if bool(nz_p.any()):
            if bool((nz_p & (tol_sc <= 0)).any()):
                ctx.stats.norm_violation_inf = True
            else:
                nv_p = float(np_mod.max(ad_sc[nz_p] / tol_sc[nz_p]))
                if math.isfinite(nv_p):
                    ctx.stats.max_norm_violation = max(ctx.stats.max_norm_violation, nv_p)
                else:
                    ctx.stats.norm_violation_inf = True
        if not bool((ad_sc <= tol_sc).all()):
            ctx.stats.fail(f"extended complex ndarray mismatch at {path}")
            return
    return


def _real_array(ctx: TreeComparison, r: Any, c: Any, path: str, np_mod: Any) -> None:
    for r_ch, c_ch in _iter_ndarray_chunks(r, c, 2 * ctx.chunk_elements):
        if not (bool(np_mod.isfinite(r_ch).all()) and bool(np_mod.isfinite(c_ch).all())):
            ctx.stats.has_nan_or_inf = True
            ctx.stats.fail(f"non-finite extended float ndarray at {path}")
            return
        diff_arr = np_mod.abs(c_ch - r_ch)
        if not bool(np_mod.isfinite(diff_arr).all()):
            ctx.stats.diff_overflow = True
            ctx.stats.fail(f"extended float ndarray diff overflow at {path}")
            return
        max_df_ext = np_mod.max(diff_arr)
        cur_abs = float(max_df_ext)
        if cur_abs == 0.0 and bool(max_df_ext > 0):
            cur_abs = math.nextafter(0.0, 1.0)
        cur_rel = float(np_mod.max(diff_arr / np_mod.maximum(np_mod.abs(r_ch), 1e-12)))
        if math.isfinite(cur_abs):
            ctx.stats.max_abs_diff = max(ctx.stats.max_abs_diff, cur_abs)
        else:
            ctx.stats.diff_overflow = True
            ctx.stats.fail(f"extended float ndarray abs diff overflow at {path}")
            return
        if math.isfinite(cur_rel):
            ctx.stats.max_rel_diff = max(ctx.stats.max_rel_diff, cur_rel)
        else:
            ctx.stats.diff_overflow = True
            ctx.stats.fail(f"extended float ndarray rel diff overflow at {path}")
            return
        tol_arr = np_mod.asarray(ctx.atol, dtype=diff_arr.dtype) + np_mod.asarray(
            ctx.rtol, dtype=diff_arr.dtype
        ) * np_mod.abs(r_ch)
        nz_f = diff_arr > 0
        if bool(nz_f.any()):
            if bool((nz_f & (tol_arr <= 0)).any()):
                ctx.stats.norm_violation_inf = True
            else:
                nv_f = float(np_mod.max(diff_arr[nz_f] / tol_arr[nz_f]))
                if math.isfinite(nv_f):
                    ctx.stats.max_norm_violation = max(ctx.stats.max_norm_violation, nv_f)
                else:
                    ctx.stats.norm_violation_inf = True
        if not bool((diff_arr <= tol_arr).all()):
            ctx.stats.fail(f"extended float ndarray mismatch at {path}")
            return
