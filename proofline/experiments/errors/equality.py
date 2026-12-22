"""Bit-exact equality of nested activation records."""

from __future__ import annotations

import collections
import dataclasses
import enum
import math
import sys
import types
from decimal import Decimal
from typing import Any

import torch

from proofline.experiments.errors.inspection import (
    _is_custom_attr_obj,
    _is_plain_record_obj,
    _raw_complex,
    _raw_float,
    _safe_cls_dict,
    _safe_dc_field,
    _safe_mro,
    _type_is_any,
)
from proofline.experiments.errors.snapshot import (
    _OpaqueDetachedSnapshot,
)
from proofline.experiments.measurement.inspection import (
    _static_dict_items,
    _static_instance_dict,
    _static_len,
    _static_seq_iter,
)


def _structured_direct_padding_indices(dt: Any) -> tuple[int, ...]:
    """Return sorted byte offsets in `[0, dt.itemsize)` not covered by any direct named field of a non-object structured NumPy dtype."""
    if dt is None or (not getattr(dt, "names", None)) or bool(getattr(dt, "hasobject", False)):
        return ()
    isz = int(getattr(dt, "itemsize", 0) or 0)
    if isz <= 0:
        return ()
    fields_m = getattr(dt, "fields", None)
    if fields_m is None:
        return ()
    covered = bytearray(isz)
    for fn_m in dt.names:
        f_info = fields_m[fn_m]
        f_dt, f_off = f_info[0], int(f_info[1])
        end = min(isz, f_off + int(f_dt.itemsize))
        for p in range(max(0, f_off), end):
            covered[p] = 1
    return tuple(i for i, c in enumerate(covered) if c == 0)


def _structured_padding_equal(a: Any, b: Any, pad_idxs: tuple[int, ...], np_mod: Any) -> bool:
    """Compare raw padding bytes of two same-dtype non-object structured NumPy arrays or `np.void` scalars without losing padding through fieldwise copy."""
    if not pad_idxs:
        return True
    if isinstance(a, np_mod.ndarray):
        if int(a.size) == 0:
            return True
        isz = int(a.dtype.itemsize)
        v_dt = np_mod.dtype(f"V{isz}")
        ra = np_mod.ascontiguousarray(np_mod.ndarray.view(a, np_mod.ndarray).view(v_dt)).view(np_mod.uint8).reshape(-1, isz)[:, pad_idxs]
        rb = np_mod.ascontiguousarray(np_mod.ndarray.view(b, np_mod.ndarray).view(v_dt)).view(np_mod.uint8).reshape(-1, isz)[:, pad_idxs]
        return bool(np_mod.array_equal(ra, rb))
    ba = bytes(a)
    bb = bytes(b)
    if len(ba) != len(bb):
        return False
    return all(ba[i] == bb[i] for i in pad_idxs)


def _trees_bit_exact_equal(
    a: Any,
    b: Any,
    _seen: set[tuple[int, int]] | None = None,
    *,
    ignore_float_dtype: bool = False,
    allow_matching_nan: bool = False,
) -> bool:
    """Bit-exact recursive equality across tensors, NumPy arrays, scalars, and Python containers."""
    if isinstance(a, _OpaqueDetachedSnapshot) or isinstance(b, _OpaqueDetachedSnapshot):
        return False
    seen = _seen if _seen is not None else set()
    np_m = sys.modules.get("numpy")
    if torch.is_tensor(a) and torch.is_tensor(b):
        if a.shape != b.shape or a.layout != b.layout:
            return False
        if a.layout != torch.strided:
            a = a.to_dense()
            b = b.to_dense()
        if getattr(a, "is_quantized", False) or getattr(b, "is_quantized", False):
            if a.dtype != b.dtype or bool(getattr(a, "is_quantized", False)) != bool(getattr(b, "is_quantized", False)):
                return False
            qa_s = a.qscheme()
            qb_s = b.qscheme()
            if qa_s != qb_s:
                return False
            if qa_s in (torch.per_tensor_affine, torch.per_tensor_symmetric):
                sa_f = float(a.q_scale())
                sb_f = float(b.q_scale())
                if (
                    math.isnan(sa_f)
                    or math.isnan(sb_f)
                    or sa_f != sb_f
                    or math.copysign(1.0, sa_f) != math.copysign(1.0, sb_f)
                    or int(a.q_zero_point()) != int(b.q_zero_point())
                ):
                    return False
            elif qa_s in (
                torch.per_channel_affine,
                torch.per_channel_symmetric,
                torch.per_channel_affine_float_qparams,
            ):
                if int(a.q_per_channel_axis()) != int(b.q_per_channel_axis()):
                    return False
                sa_t = a.q_per_channel_scales()
                sb_t = b.q_per_channel_scales()
                zpa_t = a.q_per_channel_zero_points()
                zpb_t = b.q_per_channel_zero_points()
                if not (
                    sa_t.shape == sb_t.shape
                    and sa_t.dtype == sb_t.dtype
                    and torch.equal(sa_t, sb_t)
                    and torch.equal(torch.signbit(sa_t), torch.signbit(sb_t))
                    and zpa_t.shape == zpb_t.shape
                    and zpa_t.dtype == zpb_t.dtype
                    and torch.equal(zpa_t, zpb_t)
                    and (not zpa_t.is_floating_point() or torch.equal(torch.signbit(zpa_t), torch.signbit(zpb_t)))
                ):
                    return False
            else:
                return False
            da = a.dequantize()
            db = b.dequantize()
            return bool(
                torch.equal(a.int_repr(), b.int_repr())
                and torch.equal(da, db)
                and torch.equal(torch.signbit(da), torch.signbit(db))
            )
        if a.is_floating_point() and b.is_floating_point():
            if (not ignore_float_dtype) and a.dtype != b.dtype:
                return False
            a_cmp = a.to(torch.float64) if (a.dtype != b.dtype or a.element_size() == 1) else a
            b_cmp = b.to(torch.float64) if (a.dtype != b.dtype or b.element_size() == 1) else b
            if allow_matching_nan:
                a_nan = torch.isnan(a_cmp)
                b_nan = torch.isnan(b_cmp)
                if not torch.equal(a_nan, b_nan):
                    return False
                fin_m = ~a_nan
                return bool(
                    torch.equal(a_cmp[fin_m], b_cmp[fin_m])
                    and torch.equal(torch.signbit(a_cmp[fin_m]), torch.signbit(b_cmp[fin_m]))
                )
            return bool(torch.equal(a_cmp, b_cmp) and torch.equal(torch.signbit(a_cmp), torch.signbit(b_cmp)))
        if a.is_complex() and b.is_complex():
            if (not ignore_float_dtype) and a.dtype != b.dtype:
                return False
            a_cmp = a.to(torch.complex128) if a.dtype != b.dtype else a
            b_cmp = b.to(torch.complex128) if a.dtype != b.dtype else b
            if allow_matching_nan:
                for ap, bp in ((a_cmp.real, b_cmp.real), (a_cmp.imag, b_cmp.imag)):
                    an = torch.isnan(ap)
                    bn = torch.isnan(bp)
                    if not torch.equal(an, bn):
                        return False
                    fm = ~an
                    if not (torch.equal(ap[fm], bp[fm]) and torch.equal(torch.signbit(ap[fm]), torch.signbit(bp[fm]))):
                        return False
                return True
            return bool(
                torch.equal(a_cmp.real, b_cmp.real)
                and torch.equal(torch.signbit(a_cmp.real), torch.signbit(b_cmp.real))
                and torch.equal(a_cmp.imag, b_cmp.imag)
                and torch.equal(torch.signbit(a_cmp.imag), torch.signbit(b_cmp.imag))
            )
        if a.dtype != b.dtype:
            return False
        return bool(torch.equal(a, b))
    if type(a) is not type(b):
        return False
    if a is b and not (
        isinstance(a, (float, complex))
        or (np_m is not None and isinstance(a, (np_m.ndarray, np_m.generic)))
    ):
        return True
    if type(a) is float:
        if math.isnan(a) and math.isnan(b):
            return bool(allow_matching_nan)
        return bool((allow_matching_nan or math.isfinite(a)) and a == b and math.copysign(1.0, a) == math.copysign(1.0, b))
    if type(a) is complex:
        for ap_f, bp_f in ((a.real, b.real), (a.imag, b.imag)):
            if math.isnan(ap_f) and math.isnan(bp_f):
                if not allow_matching_nan:
                    return False
                continue
            if not ((allow_matching_nan or math.isfinite(ap_f)) and ap_f == bp_f and math.copysign(1.0, ap_f) == math.copysign(1.0, bp_f)):
                return False
        return True
    if _type_is_any(a, (bool, int, str, bytes, type(None))):
        return bool(a == b)
    if np_m is not None and isinstance(a, np_m.ndarray):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.dtype.hasobject:
            pk = (id(a), id(b))
            if pk in seen:
                return True
            seen.add(pk)
            return all(
                _trees_bit_exact_equal(
                    x, y, seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                )
                for x, y in zip(a.flat, b.flat)
            )
        if a.dtype.names:
            pad_nd = _structured_direct_padding_indices(a.dtype)
            if pad_nd and not _structured_padding_equal(a, b, pad_nd, np_m):
                return False
            return all(
                _trees_bit_exact_equal(
                    a[fn], b[fn], seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                )
                for fn in a.dtype.names
            )
        if np_m.issubdtype(a.dtype, np_m.floating):
            if allow_matching_nan:
                an = np_m.isnan(a)
                bn = np_m.isnan(b)
                if not bool(np_m.array_equal(an, bn)):
                    return False
                fm = ~an
                return bool(np_m.array_equal(a[fm], b[fm]) and np_m.array_equal(np_m.signbit(a[fm]), np_m.signbit(b[fm])))
            return bool(
                np_m.all(np_m.isfinite(a))
                and np_m.array_equal(a, b)
                and np_m.array_equal(np_m.signbit(a), np_m.signbit(b))
            )
        if np_m.issubdtype(a.dtype, np_m.complexfloating):
            if allow_matching_nan:
                for ap, bp in ((a.real, b.real), (a.imag, b.imag)):
                    an = np_m.isnan(ap)
                    bn = np_m.isnan(bp)
                    if not bool(np_m.array_equal(an, bn)):
                        return False
                    fm = ~an
                    if not (bool(np_m.array_equal(ap[fm], bp[fm])) and bool(np_m.array_equal(np_m.signbit(ap[fm]), np_m.signbit(bp[fm])))):
                        return False
                return True
            return bool(
                np_m.all(np_m.isfinite(a.real) & np_m.isfinite(a.imag))
                and np_m.array_equal(a.real, b.real)
                and np_m.array_equal(np_m.signbit(a.real), np_m.signbit(b.real))
                and np_m.array_equal(a.imag, b.imag)
                and np_m.array_equal(np_m.signbit(a.imag), np_m.signbit(b.imag))
            )
        return bool(np_m.array_equal(a, b))
    if np_m is not None and isinstance(a, np_m.generic):
        if a.dtype != b.dtype:
            return False
        if isinstance(a, np_m.void):
            if a.dtype.names:
                pk_v = (id(a), id(b))
                if pk_v in seen:
                    return True
                seen.add(pk_v)
                pad_vd = _structured_direct_padding_indices(a.dtype)
                if pad_vd and not _structured_padding_equal(a, b, pad_vd, np_m):
                    return False
                return all(
                    _trees_bit_exact_equal(
                        a[fn], b[fn], seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                    )
                    for fn in a.dtype.names
                )
            return bytes(a) == bytes(b)
        if np_m.issubdtype(a.dtype, np_m.floating):
            if bool(np_m.isnan(a)) and bool(np_m.isnan(b)):
                return bool(allow_matching_nan)
            return bool((allow_matching_nan or bool(np_m.isfinite(a))) and a == b and bool(np_m.signbit(a)) == bool(np_m.signbit(b)))
        if np_m.issubdtype(a.dtype, np_m.complexfloating):
            for ap, bp in ((a.real, b.real), (a.imag, b.imag)):
                if bool(np_m.isnan(ap)) and bool(np_m.isnan(bp)):
                    if not allow_matching_nan:
                        return False
                    continue
                if not ((allow_matching_nan or bool(np_m.isfinite(ap))) and ap == bp and bool(np_m.signbit(ap)) == bool(np_m.signbit(bp))):
                    return False
            return True
        return bool(a == b)
    pk = (id(a), id(b))
    if pk in seen:
        return True
    seen.add(pk)

    def _extra_bit_eq(x_o: Any, y_o: Any, skip_n: set[str] | None = None) -> bool:
        xd: dict[str, Any] = _static_instance_dict(x_o) or {}
        yd: dict[str, Any] = _static_instance_dict(y_o) or {}
        xk: set[str] = {k for k in xd if not (skip_n and k in skip_n)}
        yk: set[str] = {k for k in yd if not (skip_n and k in skip_n)}
        if xk != yk:
            return False
        for k in xk:
            if not _trees_bit_exact_equal(
                xd[k], yd[k], seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
            ):
                return False
        for cm in _safe_mro(x_o):
            md = _safe_cls_dict(cm)
            sl = md.get("__slots__", ())
            if isinstance(sl, str):
                sl = (sl,)
            for sn in sl:
                if sn in ("__dict__", "__weakref__") or (skip_n and sn in skip_n):
                    continue
                ds = md.get(sn)
                if not isinstance(ds, types.MemberDescriptorType):
                    continue
                try:
                    xv = ds.__get__(x_o, type(x_o))
                    hx = True
                except AttributeError:
                    xv, hx = None, False
                try:
                    yv = ds.__get__(y_o, type(y_o))
                    hy = True
                except AttributeError:
                    yv, hy = None, False
                if hx != hy or (
                    hx
                    and not _trees_bit_exact_equal(
                        xv, yv, seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                    )
                ):
                    return False
        return True

    if isinstance(a, bytearray):
        return bool(bytearray.__eq__(a, b) and (type(a) is bytearray or _extra_bit_eq(a, b)))
    if isinstance(a, (tuple, list, collections.deque)):
        if _static_len(a) != _static_len(b):
            return False
        if isinstance(a, collections.deque) and a.maxlen != b.maxlen:
            return False
        if not all(
            _trees_bit_exact_equal(x, y, seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan)
            for x, y in zip(_static_seq_iter(a), _static_seq_iter(b))
        ):
            return False
        return True if _type_is_any(a, (tuple, list, collections.deque)) else _extra_bit_eq(a, b)
    if isinstance(a, dict):
        if _static_len(a) != _static_len(b):
            return False
        if isinstance(a, collections.defaultdict) and a.default_factory is not b.default_factory:
            return False
        a_items_be = _static_dict_items(a)
        b_items_be = _static_dict_items(b)
        if isinstance(a, collections.OrderedDict):
            if not all(
                _trees_bit_exact_equal(ka, kb, seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan)
                and _trees_bit_exact_equal(va, vb, seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan)
                for (ka, va), (kb, vb) in zip(a_items_be, b_items_be)
            ):
                return False
            return True if type(a) is collections.OrderedDict else _extra_bit_eq(a, b)
        try:
            a_keys_be = [ka for ka, _ in a_items_be]
            b_keys_be = [kb for kb, _ in b_items_be]
            same_ks = set(a_keys_be) == set(b_keys_be)
        except Exception:
            same_ks = False
        if same_ks:
            b_kmap = {kb: (kb, vb) for kb, vb in b_items_be}
            if not all(
                _trees_bit_exact_equal(
                    ka, b_kmap[ka][0], seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                )
                and _trees_bit_exact_equal(
                    va, b_kmap[ka][1], seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                )
                for ka, va in a_items_be
            ):
                return False
        else:
            used_b = [False] * len(b_items_be)
            for ka, va in a_items_be:
                matched_kv = False
                for bi, (kb, vb) in enumerate(b_items_be):
                    if not used_b[bi] and _trees_bit_exact_equal(
                        ka, kb, set(seen), ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                    ) and _trees_bit_exact_equal(
                        va, vb, set(seen), ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                    ):
                        used_b[bi] = True
                        matched_kv = True
                        break
                if not matched_kv:
                    return False
        return True if type(a) is dict else _extra_bit_eq(a, b)
    if isinstance(a, (set, frozenset)):
        if _static_len(a) != _static_len(b):
            return False
        a_elems_be = list(_static_seq_iter(a))
        b_elems_be = list(_static_seq_iter(b))
        a_types = {type(e) for e in a_elems_be}
        b_types = {type(e) for e in b_elems_be}
        if _type_is_any(a, (set, frozenset)) and len(a_types) <= 1 and a_types == b_types and a_types.issubset({str, bytes, int, bool, type(None)}):
            if a != b:
                return False
        else:
            used_sb = [False] * len(b_elems_be)
            for ea in a_elems_be:
                matched_e = False
                for sbi, eb in enumerate(b_elems_be):
                    if not used_sb[sbi] and _trees_bit_exact_equal(
                        ea, eb, set(seen), ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
                    ):
                        used_sb[sbi] = True
                        matched_e = True
                        break
                if not matched_e:
                    return False
        return True if _type_is_any(a, (set, frozenset)) else _extra_bit_eq(a, b)
    if isinstance(a, int) and not isinstance(a, bool):
        return bool(int.__eq__(a, b) and (isinstance(a, enum.Enum) or _extra_bit_eq(a, b)))
    if isinstance(a, float):
        fa_s, fb_s = _raw_float(a), _raw_float(b)
        if math.isnan(fa_s) and math.isnan(fb_s):
            val_ok_f = bool(allow_matching_nan)
        else:
            val_ok_f = bool((allow_matching_nan or math.isfinite(fa_s)) and fa_s == fb_s and math.copysign(1.0, fa_s) == math.copysign(1.0, fb_s))
        return bool(val_ok_f and _extra_bit_eq(a, b))
    if isinstance(a, complex):
        ca_s, cb_s = _raw_complex(a), _raw_complex(b)
        for ap_f, bp_f in ((ca_s.real, cb_s.real), (ca_s.imag, cb_s.imag)):
            if math.isnan(ap_f) and math.isnan(bp_f):
                if not allow_matching_nan:
                    return False
                continue
            if not ((allow_matching_nan or math.isfinite(ap_f)) and ap_f == bp_f and math.copysign(1.0, ap_f) == math.copysign(1.0, bp_f)):
                return False
        return _extra_bit_eq(a, b)
    if isinstance(a, str):
        return bool(str.__eq__(a, b) and (isinstance(a, enum.Enum) or _extra_bit_eq(a, b)))
    if isinstance(a, bytes):
        return bool(bytes.__eq__(a, b) and _extra_bit_eq(a, b))
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        fnames: set[str] = set()
        _m = object()
        for f in dataclasses.fields(type(a)):
            fnames.add(f.name)
            va = _safe_dc_field(a, f.name, _m)
            vb = _safe_dc_field(b, f.name, _m)
            if (va is _m) != (vb is _m):
                return False
            if va is not _m and not _trees_bit_exact_equal(
                va, vb, seen, ignore_float_dtype=ignore_float_dtype, allow_matching_nan=allow_matching_nan
            ):
                return False
        return _extra_bit_eq(a, b, fnames)
    if _is_plain_record_obj(a):
        return _extra_bit_eq(a, b)
    if _is_custom_attr_obj(a):
        try:
            eq_c = a == b
            eq_ok = bool(eq_c.numel() == 1 and eq_c.item()) if torch.is_tensor(eq_c) else bool(eq_c)
        except Exception:
            eq_ok = False
        return bool(eq_ok and _extra_bit_eq(a, b))
    if isinstance(a, Decimal) and isinstance(b, Decimal):
        if a.is_nan() or b.is_nan():
            val_dec_ok = bool(
                allow_matching_nan
                and a.is_nan()
                and b.is_nan()
                and a.is_snan() == b.is_snan()
                and a.is_signed() == b.is_signed()
            )
        else:
            val_dec_ok = bool(a == b and a.is_signed() == b.is_signed())
        return bool(val_dec_ok and (type(a) is Decimal or _extra_bit_eq(a, b)))
    try:
        eq_o = a == b
        return bool(eq_o.numel() == 1 and eq_o.item()) if torch.is_tensor(eq_o) else bool(eq_o)
    except Exception:
        return False
