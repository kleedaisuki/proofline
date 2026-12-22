"""Restore a captured activation tree using the candidate input layout."""

from __future__ import annotations

import collections
import dataclasses
import enum
import math
import sys
import types
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable

import torch

from proofline._native import witness
from proofline.experiments.errors.arrays import (
    _CAST_FAILED,
    _clone_ndarray_preserve_storage,
    _numpy_root_base,
    _numpy_storage_key_and_offset,
)
from proofline.experiments.errors.copy_state import StorageState, TreeCopy
from proofline.experiments.errors.equality import (
    _trees_bit_exact_equal,
)
from proofline.experiments.errors.inspection import (
    _is_custom_attr_obj,
    _is_genuine_trusted_class,
    _is_plain_record_obj,
    _iter_slot_values,
    _raw_bytes,
    _raw_complex,
    _raw_float,
    _raw_int,
    _raw_str,
    _safe_cls_dict,
    _safe_dc_field,
    _safe_mro,
    _type_is_any,
)
from proofline.experiments.errors.snapshot import (
    _TreeCycleRef,
)
from proofline.experiments.measurement.inspection import (
    _static_dict_items,
    _static_seq_iter,
)
from proofline.experiments.measurement.storage import _storage_identity_key
from proofline.experiments.measurement.type_inspection import (
    _has_custom_copy_protocol,
    _static_cls_attr,
)


def _cast_activation_tree_to(
    val: Any,
    tmpl: Any,
    *,
    cast_dtype: bool = True,
    _memo: dict[Any, Any] | None = None,
    _st_state: StorageState | None = None,
    _active_imm: set[Any] | None = None,
    _deferred: list[Callable[[], None]] | None = None,
) -> Any:
    """Move reference activation tree to candidate device, preserving tensor alias/storage topology and non-tensor leaves cleanly."""
    transaction: _ActivationCopy = _ActivationCopy(_memo, _st_state, _active_imm, _deferred)
    transaction.cast_dtype = cast_dtype
    result: Any = transaction.visit(val, tmpl)
    if _memo is None:
        if result is _CAST_FAILED:
            transaction.deferred.clear()
        else:
            transaction.complete()
    return result


class _ActivationCopy(TreeCopy):
    """Reuse the same activation only for matching destination signatures."""

    cast_dtype: bool

    def probe(self, key: torch.Tensor, template: torch.Tensor) -> Any:
        # A speculative tensor-key lookup can reuse storage but must not
        # commit object identity before establishing key compatibility.
        return _cast_activation_tree_to(
            key, template, cast_dtype=self.cast_dtype, _memo=self.memo.copy(),
            _st_state=self.st_state, _active_imm=self.active_imm.copy(), _deferred=self.deferred.copy()
        )

    def visit(self, val: Any, tmpl: Any) -> Any:
        if torch.is_tensor(val) and torch.is_tensor(tmpl):
            return self._tensor(val, tmpl)
        if self.np_mod is not None and isinstance(val, self.np_mod.ndarray) and isinstance(tmpl, self.np_mod.ndarray):
            return self._array(val, tmpl)
        if self.np_mod is not None and isinstance(val, self.np_mod.generic) and isinstance(tmpl, self.np_mod.generic):
            return self._numpy_scalar(val, tmpl)
        if type(val) is type(tmpl) and isinstance(val, tuple) and len(val) == len(tmpl):
            return self._tuple(val, tmpl)
        if (
            type(val) is type(tmpl)
            and isinstance(val, collections.deque)
            and len(val) == len(tmpl)
            and val.maxlen == tmpl.maxlen
        ):
            return self._deque(val, tmpl)
        if type(val) is type(tmpl) and isinstance(val, list) and len(val) == len(tmpl):
            return self._list(val, tmpl)
        if type(val) is type(tmpl) and isinstance(val, dict) and len(val) == len(tmpl):
            return self._mapping(val, tmpl)
        if (
            type(val) is type(tmpl)
            and dataclasses.is_dataclass(val)
            and not isinstance(val, type)
        ):
            return self._dataclass(val, tmpl)
        if (
            type(val) is type(tmpl)
            and isinstance(val, (int, float, complex, str, bytes))
            and not isinstance(val, (bool, enum.Enum))
            and not _type_is_any(val, (int, float, complex, str, bytes))
        ):
            return self._primitive_subclass(val, tmpl)
        if type(val) is type(tmpl) and (
            _is_plain_record_obj(val) or (_is_custom_attr_obj(val) and not _has_custom_copy_protocol(val))
        ):
            return self._record(val, tmpl)
        if type(val) is type(tmpl) and isinstance(val, (set, frozenset)):
            return self._set(val, tmpl)
        if val is None and tmpl is None:
            return None
        if type(val) is bool and type(tmpl) is bool:
            return val
        if (
            _type_is_any(val, (int, float, complex))
            and _type_is_any(tmpl, (int, float, complex))
        ):
            if type(val) is type(tmpl):
                return val
            if type(val) is complex and type(tmpl) is not complex:
                return _CAST_FAILED
            if not self.cast_dtype:
                return val
            if type(tmpl) is complex:
                return complex(val)
            if type(tmpl) is float:
                return float(val)
            if type(tmpl) is int:
                if type(val) is float and math.isfinite(val) and val.is_integer():
                    return int(val)
                return _CAST_FAILED
        if type(val) is Decimal and type(tmpl) is Decimal:
            if val.is_nan() and tmpl.is_nan() and val.is_signed() == tmpl.is_signed():
                return val
            if (not val.is_nan()) and (not tmpl.is_nan()) and val == tmpl and val.is_signed() == tmpl.is_signed():
                return val
            return _CAST_FAILED
        if type(val) is type(tmpl) and _type_is_any(val, (str, bytes, Fraction, range, type(Ellipsis), type(NotImplemented))) and val == tmpl:
            return val
        if type(val) is type(tmpl) and isinstance(val, Path) and _is_genuine_trusted_class(type(val)) and val == tmpl:
            return val
        if type(val) is type(tmpl) and isinstance(val, enum.Enum) and val is tmpl:
            return val
        return _CAST_FAILED

    def _tmpl_cast_sig(self, node: Any, _seen_s: set[int] | None = None) -> Any:
        """Structural target-(device, dtype) signature of `tmpl` (independent of `id(tmpl)`) so reference aliasing is preserved across distinct template objects."""
        if torch.is_tensor(node):
            return ("T", str(node.device), str(node.dtype) if self.cast_dtype else "*")
        if node is None or _type_is_any(node, (bool, int, float, complex, str, bytes)):
            return type(node).__qualname__ if self.cast_dtype else "*"
        if self.np_mod is not None and isinstance(node, self.np_mod.generic):
            return ("NPG", str(node.dtype) if self.cast_dtype else "*")
        if self.np_mod is not None and isinstance(node, self.np_mod.ndarray) and not node.dtype.hasobject:
            return ("NP", str(node.dtype) if self.cast_dtype else "*")
        ss = _seen_s if _seen_s is not None else set()
        nid = id(node)
        if nid in ss:
            return "<cycle>"
        ss = ss | {nid}
        if self.np_mod is not None and isinstance(node, self.np_mod.ndarray) and node.dtype.hasobject:
            return ("NPO", node.shape, tuple(self._tmpl_cast_sig(e, ss) for e in node.flat))
        if isinstance(node, (tuple, list, collections.deque)):
            return (type(node).__qualname__, tuple(self._tmpl_cast_sig(e, ss) for e in _static_seq_iter(node)))
        if isinstance(node, (set, frozenset)):
            return (type(node).__qualname__, tuple(sorted(str(self._tmpl_cast_sig(e, ss)) for e in _static_seq_iter(node))))
        if isinstance(node, dict):
            return (
                type(node).__qualname__,
                tuple(
                    sorted(
                        (
                            (
                                f"T:{k.device}:{k.dtype}:{tuple(k.shape)}"
                                if torch.is_tensor(k)
                                else (
                                    f"{type(k).__qualname__}:{k!r}"
                                    if _type_is_any(k, (str, bytes, int, float, complex, bool, type(None)))
                                    else repr(self._tmpl_cast_sig(k, ss))
                                ),
                                self._tmpl_cast_sig(v, ss),
                            )
                            for k, v in _static_dict_items(node)
                        ),
                        key=lambda kv: kv[0],
                    )
                ),
            )
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            _m_s = object()
            return (
                type(node).__qualname__,
                tuple((f.name, self._tmpl_cast_sig(_safe_dc_field(node, f.name, _m_s), ss)) for f in dataclasses.fields(type(node))),
            )
        if _is_plain_record_obj(node) or _is_custom_attr_obj(node):
            try:
                nd = object.__getattribute__(node, "__dict__")
            except AttributeError:
                nd = None
            d_sig = (
                tuple((str(k), self._tmpl_cast_sig(v, ss)) for k, v in sorted(_static_dict_items(nd), key=lambda kv: str(kv[0])))
                if isinstance(nd, dict)
                else ()
            )
            sl_items: list[tuple[str, Any]] = []
            seen_sl_s: set[int] = set()
            for cls_mro_s in _safe_mro(node):
                mro_ds = _safe_cls_dict(cls_mro_s)
                slots_s = mro_ds.get("__slots__", ())
                if isinstance(slots_s, str):
                    slots_s = (slots_s,)
                for sname_s in slots_s:
                    if sname_s in ("__dict__", "__weakref__"):
                        continue
                    desc_s = mro_ds.get(sname_s)
                    if isinstance(desc_s, types.MemberDescriptorType) and id(desc_s) not in seen_sl_s:
                        seen_sl_s.add(id(desc_s))
                        try:
                            sv_s = desc_s.__get__(node, type(node))
                            sl_items.append((str(sname_s), self._tmpl_cast_sig(sv_s, ss)))
                        except AttributeError:
                            sl_items.append((str(sname_s), "<unset>"))
            return (type(node).__qualname__, d_sig, tuple(sl_items))
        return type(node).__qualname__

    def _cast_extra_attrs(
        self,
        src_o: Any,
        tmpl_o: Any,
        dst_o: Any,
        skip_names: set[str] | None = None,
        tmpl_dev: torch.device | None = None,
    ) -> bool:
        try:
            src_d = object.__getattribute__(src_o, "__dict__")
        except AttributeError:
            src_d = None
        try:
            tmpl_d = object.__getattribute__(tmpl_o, "__dict__")
        except AttributeError:
            tmpl_d = None
        if isinstance(src_d, dict) and src_d:
            for ek, ev in src_d.items():
                if skip_names and ek in skip_names:
                    continue
                if isinstance(tmpl_d, dict) and ek in tmpl_d:
                    cev = self.visit(ev, tmpl_d[ek])
                    if cev is _CAST_FAILED:
                        return False
                elif torch.is_tensor(ev) and tmpl_dev is not None:
                    cev = ev.to(device=tmpl_dev)
                else:
                    cev = self.visit(ev, ev)
                    if cev is _CAST_FAILED:
                        cev = ev
                try:
                    object.__setattr__(dst_o, ek, cev)
                except Exception:
                    return False
                if isinstance(cev, _TreeCycleRef):
                    self.deferred.append(lambda tgt=dst_o, k_a=ek, rk=cev.key: object.__setattr__(tgt, k_a, self.memo[rk]))
        for cls_mro in _safe_mro(src_o):
            mro_d = _safe_cls_dict(cls_mro)
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__") or (skip_names and sname in skip_names):
                    continue
                desc = mro_d.get(sname)
                if not isinstance(desc, types.MemberDescriptorType):
                    continue
                try:
                    sv = desc.__get__(src_o, type(src_o))
                except AttributeError:
                    continue
                try:
                    ts = desc.__get__(tmpl_o, type(tmpl_o))
                    has_ts = True
                except AttributeError:
                    ts = None
                    has_ts = False
                if has_ts:
                    csv = self.visit(sv, ts)
                    if csv is _CAST_FAILED:
                        return False
                elif torch.is_tensor(sv) and tmpl_dev is not None:
                    csv = sv.to(device=tmpl_dev)
                else:
                    csv = self.visit(sv, sv)
                    if csv is _CAST_FAILED:
                        csv = sv
                try:
                    desc.__set__(dst_o, csv)
                except Exception:
                    return False
                if isinstance(csv, _TreeCycleRef):
                    self.deferred.append(lambda tgt=dst_o, d=desc, rk=csv.key: d.__set__(tgt, self.memo[rk]))
        return True


    def _tensor(self, val: Any, tmpl: Any) -> Any:
        dt_use = tmpl.dtype if self.cast_dtype else val.dtype
        tkey = ("T", id(val), str(tmpl.device), str(dt_use))
        if tkey in self.memo:
            return self.memo[tkey]
        self.keepalive.append(val)
        out_t: torch.Tensor = self.clone_tensor(val, tmpl.device, dt_use)
        self.memo[tkey] = out_t
        return out_t

    def _array(self, val: Any, tmpl: Any) -> Any:
        if val.dtype.hasobject or tmpl.dtype.hasobject:
            if not (val.dtype.hasobject and tmpl.dtype.hasobject and val.shape == tmpl.shape):
                return _CAST_FAILED
            okey = ("NPO", id(val), self._tmpl_cast_sig(tmpl))
            if okey in self.memo:
                return self.memo[okey]
            self.keepalive.append(val)
            out_oarr = self.np_mod.empty(val.shape, dtype=val.dtype)
            self.memo[okey] = out_oarr
            for idx_n in self.np_mod.ndindex(val.shape):
                ce = self.visit(val[idx_n], tmpl[idx_n])
                if ce is _CAST_FAILED:
                    self.memo.pop(okey, None)
                    return _CAST_FAILED
                out_oarr[idx_n] = ce
                if isinstance(ce, _TreeCycleRef):
                    self.deferred.append(lambda tgt=out_oarr, ix=idx_n, rk=ce.key: tgt.__setitem__(ix, self.memo[rk]))
            return out_oarr
        akey = ("NP", id(val), str(tmpl.dtype) if self.cast_dtype else str(val.dtype))
        if akey in self.memo:
            return self.memo[akey]
        self.keepalive.append(val)
        if (not self.cast_dtype) or val.dtype == tmpl.dtype:
            out_arr = _clone_ndarray_preserve_storage(
                val, self.np_mod, self.storage_memo, keepalive=self.keepalive, fail_on_unpreservable=True
            )
            if out_arr is _CAST_FAILED:
                return _CAST_FAILED
        else:
            # Preserve shared-storage topology across overlapping NumPy views during dtype casting.
            try:
                root_np = _numpy_root_base(val, self.np_mod)
                self.keepalive.append(root_np)
                st_np_k, off_b = _numpy_storage_key_and_offset(val, self.np_mod)
                elem_in = int(val.itemsize)
                elem_out = int(tmpl.dtype.itemsize)
                can_cast_st = (
                    st_np_k is not None
                    and elem_in > 0
                    and elem_out > 0
                    and root_np.dtype == val.dtype
                    and (off_b % elem_in == 0)
                    and all(int(s) % elem_in == 0 for s in val.strides)
                )
                if not can_cast_st:
                    return _CAST_FAILED
                ckey_np = ("np_cast", st_np_k, str(val.dtype), str(tmpl.dtype))
                cast_base = self.storage_memo.get(ckey_np)
                if cast_base is None:
                    cloned_root = _clone_ndarray_preserve_storage(
                        root_np, self.np_mod, self.storage_memo, keepalive=self.keepalive, fail_on_unpreservable=True
                    )
                    if cloned_root is _CAST_FAILED:
                        return _CAST_FAILED
                    raw_u8 = _numpy_root_base(cloned_root, self.np_mod)
                    if raw_u8.dtype != self.np_mod.uint8 or (int(raw_u8.nbytes) % elem_in != 0):
                        return _CAST_FAILED
                    n_st_el = int(raw_u8.nbytes) // elem_in
                    if n_st_el == 0:
                        cast_base = self.np_mod.empty((0,), dtype=tmpl.dtype)
                    else:
                        cast_base = raw_u8.view(val.dtype).astype(tmpl.dtype, copy=True)
                    self.storage_memo[ckey_np] = cast_base
                off_el = off_b // elem_in
                strides_out = tuple((int(s) // elem_in) * elem_out for s in val.strides)
                out_arr = self.np_mod.ndarray(
                    shape=val.shape,
                    dtype=tmpl.dtype,
                    buffer=cast_base,
                    offset=max(0, off_el * elem_out),
                    strides=strides_out,
                )
                if not val.flags.writeable:
                    out_arr.flags.writeable = False
            except Exception:
                return _CAST_FAILED
        self.memo[akey] = out_arr
        return out_arr

    def _numpy_scalar(self, val: Any, tmpl: Any) -> Any:
        if isinstance(val, self.np_mod.void) and isinstance(tmpl, self.np_mod.void):
            if val.dtype != tmpl.dtype:
                return _CAST_FAILED
            if val.dtype.names and val.dtype.hasobject:
                vkey_np = ("NPV", id(val), self._tmpl_cast_sig(tmpl))
                if vkey_np in self.memo:
                    return self.memo[vkey_np]
                self.keepalive.append(val)
                arr0_c = self.np_mod.empty((), dtype=val.dtype)
                out_nv_c = arr0_c[()]
                self.memo[vkey_np] = out_nv_c
                for fn_c in val.dtype.names:
                    cf_c = self.visit(val[fn_c], tmpl[fn_c])
                    if cf_c is _CAST_FAILED:
                        self.memo.pop(vkey_np, None)
                        return _CAST_FAILED
                    if isinstance(cf_c, _TreeCycleRef):
                        self.deferred.append(lambda tgt=out_nv_c, fk=fn_c, rk=cf_c.key: tgt.__setitem__(fk, self.memo[rk]))
                    else:
                        out_nv_c[fn_c] = cf_c
                return out_nv_c
            if int(val.dtype.itemsize) > 0:
                return self.np_mod.frombuffer(bytes(val), dtype=self.np_mod.uint8).copy().view(val.dtype)[0]
            return val.copy()
        if (val.dtype.kind == "b") != (tmpl.dtype.kind == "b"):
            return _CAST_FAILED
        if not self.cast_dtype:
            return val
        try:
            return tmpl.dtype.type(val)
        except Exception:
            return _CAST_FAILED

    def _tuple(self, val: Any, tmpl: Any) -> Any:
        tpkey = ("TP", id(val), self._tmpl_cast_sig(tmpl))
        if tpkey in self.memo:
            return self.memo[tpkey]
        if tpkey in self.active_imm:
            return _TreeCycleRef(tpkey)
        self.keepalive.append(val)
        self.active_imm.add(tpkey)
        try:
            parts = [
                self.visit(a, b)
                for a, b in zip(val, tmpl)
            ]
        finally:
            self.active_imm.discard(tpkey)
        if any(p is _CAST_FAILED or isinstance(p, _TreeCycleRef) for p in parts):
            return _CAST_FAILED
        if type(val) is tuple:
            res_tp: Any = tuple(parts)
            self.memo[tpkey] = res_tp
            return res_tp
        tp_dev = next((p.device for p in parts if torch.is_tensor(p)), None)
        if hasattr(val, "_fields"):
            try:
                res_nt = type(val)(*parts)
                if type(res_nt) is not type(val):
                    return _CAST_FAILED
                self.memo[tpkey] = res_nt
                if not self._cast_extra_attrs(val, tmpl, res_nt, tmpl_dev=tp_dev):
                    self.memo.pop(tpkey, None)
                    return _CAST_FAILED
                return res_nt
            except Exception:
                self.memo.pop(tpkey, None)
                return _CAST_FAILED
        try:
            res_ts = type(val)(parts)
            if type(res_ts) is not type(val):
                return _CAST_FAILED
            self.memo[tpkey] = res_ts
            if not self._cast_extra_attrs(val, tmpl, res_ts, tmpl_dev=tp_dev):
                self.memo.pop(tpkey, None)
                return _CAST_FAILED
            return res_ts
        except Exception:
            self.memo.pop(tpkey, None)
            return _CAST_FAILED

    def _deque(self, val: Any, tmpl: Any) -> Any:
        dqkey = ("DQ", id(val), self._tmpl_cast_sig(tmpl))
        if dqkey in self.memo:
            return self.memo[dqkey]
        self.keepalive.append(val)
        try:
            out_dq_c: Any = collections.deque(maxlen=val.maxlen) if type(val) is collections.deque else type(val)(maxlen=val.maxlen)
        except Exception:
            return _CAST_FAILED
        if type(out_dq_c) is not type(val):
            return _CAST_FAILED
        self.memo[dqkey] = out_dq_c
        dq_dev: torch.device | None = None
        for idx_i, (a, b) in enumerate(zip(val, tmpl)):
            cp = self.visit(a, b)
            if cp is _CAST_FAILED:
                self.memo.pop(dqkey, None)
                return _CAST_FAILED
            out_dq_c.append(cp)
            if isinstance(cp, _TreeCycleRef):
                self.deferred.append(lambda tgt=out_dq_c, pos=idx_i, rk=cp.key: tgt.__setitem__(pos, self.memo[rk]))
            elif dq_dev is None and torch.is_tensor(cp):
                dq_dev = cp.device
        if type(val) is not collections.deque and not self._cast_extra_attrs(val, tmpl, out_dq_c, tmpl_dev=dq_dev):
            self.memo.pop(dqkey, None)
            return _CAST_FAILED
        return out_dq_c

    def _list(self, val: Any, tmpl: Any) -> Any:
        lkey = ("L", id(val), self._tmpl_cast_sig(tmpl))
        if lkey in self.memo:
            return self.memo[lkey]
        self.keepalive.append(val)
        if type(val) is list:
            out_l_c: list[Any] = []
            self.memo[lkey] = out_l_c
            for idx_i, (a, b) in enumerate(zip(val, tmpl)):
                cp = self.visit(a, b)
                if cp is _CAST_FAILED:
                    self.memo.pop(lkey, None)
                    return _CAST_FAILED
                out_l_c.append(cp)
                if isinstance(cp, _TreeCycleRef):
                    self.deferred.append(lambda tgt=out_l_c, pos=idx_i, rk=cp.key: tgt.__setitem__(pos, self.memo[rk]))
            return out_l_c
        try:
            out_ls_c = type(val)()
        except Exception:
            out_ls_c = None
        if out_ls_c is not None and type(out_ls_c) is type(val):
            self.memo[lkey] = out_ls_c
            try:
                ls_dev: torch.device | None = None
                for idx_i, (a, b) in enumerate(zip(val, tmpl)):
                    cp = self.visit(a, b)
                    if cp is _CAST_FAILED:
                        self.memo.pop(lkey, None)
                        return _CAST_FAILED
                    out_ls_c.append(cp)
                    if isinstance(cp, _TreeCycleRef):
                        self.deferred.append(lambda tgt=out_ls_c, pos=idx_i, rk=cp.key: tgt.__setitem__(pos, self.memo[rk]))
                    elif ls_dev is None and torch.is_tensor(cp):
                        ls_dev = cp.device
                if not self._cast_extra_attrs(val, tmpl, out_ls_c, tmpl_dev=ls_dev):
                    self.memo.pop(lkey, None)
                    return _CAST_FAILED
                return out_ls_c
            except Exception:
                self.memo.pop(lkey, None)
                return _CAST_FAILED
        _sentinel_l = object()
        self.memo[lkey] = _sentinel_l
        tmp_l: list[Any] = []
        for a, b in zip(val, tmpl):
            cp = self.visit(a, b)
            if cp is _CAST_FAILED or cp is _sentinel_l or isinstance(cp, _TreeCycleRef):
                self.memo.pop(lkey, None)
                return _CAST_FAILED
            tmp_l.append(cp)
        try:
            res_ls = type(val)(tmp_l)
        except Exception:
            self.memo.pop(lkey, None)
            return _CAST_FAILED
        if type(res_ls) is not type(val):
            self.memo.pop(lkey, None)
            return _CAST_FAILED
        self.memo[lkey] = res_ls
        ls_dev2 = next((e.device for e in tmp_l if torch.is_tensor(e)), None)
        if not self._cast_extra_attrs(val, tmpl, res_ls, tmpl_dev=ls_dev2):
            self.memo.pop(lkey, None)
            return _CAST_FAILED
        return res_ls

    def _mapping(self, val: Any, tmpl: Any) -> Any:
        has_tensor_key_d = any(torch.is_tensor(k) for k in val.keys()) or any(torch.is_tensor(k) for k in tmpl.keys())
        same_keys_d = (not has_tensor_key_d) and (set(val.keys()) == set(tmpl.keys()))
        dict_pairs: list[tuple[Any, Any, Any]] | None = None
        if same_keys_d:
            tmpl_kmap_d = {tk: tk for tk in tmpl.keys()}
            dict_pairs = []
            for k in val:
                tk_match = tmpl_kmap_d[k]
                if _type_is_any(k, (str, bytes, int, bool, type(None))) and type(k) is type(tk_match):
                    ck_d = k
                elif (
                    k is tk_match
                    and _static_cls_attr(type(k), "__eq__", None) is object.__eq__
                    and not _is_plain_record_obj(k)
                    and not _is_custom_attr_obj(k)
                ):
                    ck_d = k
                else:
                    ck_d = self.visit(k, tk_match)
                    if ck_d is _CAST_FAILED or isinstance(ck_d, _TreeCycleRef):
                        dict_pairs = None
                        break
                dict_pairs.append((ck_d, val[k], tmpl[k]))
        elif has_tensor_key_d:
            # Collect storage keys of all tensors reachable from dict values so we preserve
            # storage/identity aliasing (e.g. `{k: k}` or `{base: base[:1]}`) while still keeping
            # candidate keys for unaliased external lookups (`{self.k: y}`).
            def _tensor_storage_ids_in_vals(vals_iter: Any) -> tuple[set[int], set[tuple[Any, ...]]]:
                t_ids_v: set[int] = set()
                st_ids_v: set[tuple[Any, ...]] = set()
                seen_v: set[int] = set()
                q_v: list[Any] = list(vals_iter)
                while q_v:
                    cur_v = q_v.pop()
                    cid_v = id(cur_v)
                    if cid_v in seen_v:
                        continue
                    seen_v.add(cid_v)
                    if torch.is_tensor(cur_v):
                        t_ids_v.add(cid_v)
                        sk_v = _storage_identity_key(cur_v)
                        if sk_v is not None:
                            st_ids_v.add(sk_v)
                        continue
                    if isinstance(cur_v, (tuple, list, set, frozenset, collections.deque)):
                        q_v.extend(_static_seq_iter(cur_v))
                    elif isinstance(cur_v, dict):
                        for dk_v, dv_v in _static_dict_items(cur_v):
                            q_v.append(dk_v)
                            q_v.append(dv_v)
                    elif dataclasses.is_dataclass(cur_v) and not isinstance(cur_v, type):
                        _mv = object()
                        for f_v in dataclasses.fields(type(cur_v)):
                            fv_v = _safe_dc_field(cur_v, f_v.name, _mv)
                            if fv_v is not _mv:
                                q_v.append(fv_v)
                return t_ids_v, st_ids_v

            val_t_ids, val_st_ids = _tensor_storage_ids_in_vals(val.values())

            def _choose_tensor_dict_key(kr_k: torch.Tensor, kt_k: torch.Tensor, ck_k: torch.Tensor) -> torch.Tensor:
                dt_k = kt_k.dtype if self.cast_dtype else kr_k.dtype
                tkey_k = ("T", id(kr_k), str(kt_k.device), str(dt_k))
                if tkey_k in self.memo:
                    return self.memo[tkey_k]
                kr_sk = _storage_identity_key(kr_k)
                shares_storage_with_distinct_val = bool(
                    kr_sk is not None and kr_sk in val_st_ids and id(kr_k) not in val_t_ids
                )
                layout_matches = (
                    kr_k.layout == kt_k.layout
                    and (
                        kr_k.layout != torch.strided
                        or (
                            tuple(ck_k.stride()) == tuple(kt_k.stride())
                            and int(ck_k.storage_offset()) == int(kt_k.storage_offset())
                            and bool(ck_k.is_conj()) == bool(kt_k.is_conj())
                            and bool(ck_k.is_neg()) == bool(kt_k.is_neg())
                        )
                    )
                )
                if layout_matches and not shares_storage_with_distinct_val:
                    # Keep candidate key identity for external lookups (`d[self.k]`) AND bind `memo[tkey_k] = kt_k`
                    # so self-aliased dicts (`{k: k}`) and later references (`({k: v}, k)`) preserve exact `key is val` aliasing!
                    self.memo[tkey_k] = kt_k
                    return kt_k
                self.memo[tkey_k] = ck_k
                return ck_k

            def _tensor_keys_bit_equal(a_k: torch.Tensor, b_k: torch.Tensor) -> bool:
                if a_k.shape != b_k.shape or a_k.dtype != b_k.dtype or a_k.device != b_k.device or a_k.layout != b_k.layout:
                    return False
                if a_k.layout != torch.strided:
                    a_k = a_k.to_dense()
                    b_k = b_k.to_dense()
                if a_k.is_floating_point():
                    na = torch.isnan(a_k)
                    nb = torch.isnan(b_k)
                    if not torch.equal(na, nb):
                        return False
                    fin = ~na
                    return bool(
                        torch.equal(a_k[fin], b_k[fin])
                        and torch.equal(torch.signbit(a_k[fin]), torch.signbit(b_k[fin]))
                    )
                if a_k.is_complex():
                    for pa, pb in ((a_k.real, b_k.real), (a_k.imag, b_k.imag)):
                        na = torch.isnan(pa)
                        nb = torch.isnan(pb)
                        if not torch.equal(na, nb):
                            return False
                        fin = ~na
                        if not (
                            torch.equal(pa[fin], pb[fin])
                            and torch.equal(torch.signbit(pa[fin]), torch.signbit(pb[fin]))
                        ):
                            return False
                    return True
                return bool(torch.equal(a_k, b_k))

            dict_pairs = []
            if isinstance(val, collections.OrderedDict):
                for (kr, vr), (kt, vt) in zip(val.items(), tmpl.items()):
                    if torch.is_tensor(kr) and torch.is_tensor(kt):
                        dt_k = kt.dtype if self.cast_dtype else kr.dtype
                        tkey_k = ("T", id(kr), str(kt.device), str(dt_k))
                        was_in_memo = tkey_k in self.memo
                        ck = self.probe(kr, kt)
                        if (
                            ck is _CAST_FAILED
                            or isinstance(ck, _TreeCycleRef)
                            or not torch.is_tensor(ck)
                            or not _tensor_keys_bit_equal(ck, kt)
                        ):
                            dict_pairs = None
                            break
                        chosen_k = self.memo[tkey_k] if was_in_memo else _choose_tensor_dict_key(kr, kt, ck)
                        dict_pairs.append((chosen_k, vr, vt))
                    elif not torch.is_tensor(kr) and not torch.is_tensor(kt) and _trees_bit_exact_equal(kr, kt, allow_matching_nan=True):
                        dict_pairs.append((kt, vr, vt))
                    else:
                        dict_pairs = None
                        break
            else:
                tmpl_items_u = list(tmpl.items())
                used_tmpl_u = [False] * len(tmpl_items_u)
                for kr, vr in val.items():
                    matched_pair_u: tuple[Any, Any, Any] | None = None
                    for ti_u, (kt, vt) in enumerate(tmpl_items_u):
                        if used_tmpl_u[ti_u]:
                            continue
                        if torch.is_tensor(kr) and torch.is_tensor(kt):
                            dt_k = kt.dtype if self.cast_dtype else kr.dtype
                            tkey_k = ("T", id(kr), str(kt.device), str(dt_k))
                            was_in_memo = tkey_k in self.memo
                            ck = self.probe(kr, kt)
                            if (
                                ck is not _CAST_FAILED
                                and not isinstance(ck, _TreeCycleRef)
                                and torch.is_tensor(ck)
                                and _tensor_keys_bit_equal(ck, kt)
                            ):
                                used_tmpl_u[ti_u] = True
                                chosen_k = self.memo[tkey_k] if was_in_memo else _choose_tensor_dict_key(kr, kt, ck)
                                matched_pair_u = (chosen_k, vr, vt)
                                break
                        elif (not torch.is_tensor(kr)) and (not torch.is_tensor(kt)):
                            if _trees_bit_exact_equal(kr, kt, allow_matching_nan=True):
                                used_tmpl_u[ti_u] = True
                                matched_pair_u = (kt, vr, vt)
                                break
                    if matched_pair_u is None:
                        dict_pairs = None
                        break
                    dict_pairs.append(matched_pair_u)
        if dict_pairs is not None:
            dkey = ("D", id(val), self._tmpl_cast_sig(tmpl))
            if dkey in self.memo:
                return self.memo[dkey]
            self.keepalive.append(val)
            if type(val) is dict:
                out_d: dict[Any, Any] = {}
                self.memo[dkey] = out_d
                try:
                    for k_out, vr_i, vt_i in dict_pairs:
                        v = self.visit(vr_i, vt_i)
                        if v is _CAST_FAILED:
                            self.memo.pop(dkey, None)
                            return _CAST_FAILED
                        out_d[k_out] = v
                        if isinstance(v, _TreeCycleRef):
                            self.deferred.append(lambda tgt=out_d, key=k_out, rk=v.key: tgt.__setitem__(key, self.memo[rk]))
                    if len(out_d) != len(dict_pairs):
                        self.memo.pop(dkey, None)
                        return _CAST_FAILED
                    return out_d
                except Exception:
                    self.memo.pop(dkey, None)
                    return _CAST_FAILED
            out_ds: Any = None
            if type(val) is collections.defaultdict:
                if val.default_factory is not tmpl.default_factory:
                    return _CAST_FAILED
                try:
                    out_ds = collections.defaultdict(val.default_factory)
                except Exception:
                    out_ds = None
            else:
                try:
                    out_ds = type(val)()
                except Exception:
                    out_ds = None
            if out_ds is not None and type(out_ds) is type(val):
                self.memo[dkey] = out_ds
                try:
                    ds_dev: torch.device | None = None
                    for k_out, vr_i, vt_i in dict_pairs:
                        v = self.visit(vr_i, vt_i)
                        if v is _CAST_FAILED:
                            self.memo.pop(dkey, None)
                            return _CAST_FAILED
                        out_ds[k_out] = v
                        if isinstance(v, _TreeCycleRef):
                            self.deferred.append(lambda tgt=out_ds, key=k_out, rk=v.key: tgt.__setitem__(key, self.memo[rk]))
                        elif ds_dev is None and torch.is_tensor(v):
                            ds_dev = v.device
                    if len(out_ds) != len(dict_pairs):
                        self.memo.pop(dkey, None)
                        return _CAST_FAILED
                    if not self._cast_extra_attrs(val, tmpl, out_ds, tmpl_dev=ds_dev):
                        self.memo.pop(dkey, None)
                        return _CAST_FAILED
                    return out_ds
                except Exception:
                    self.memo.pop(dkey, None)
                    return _CAST_FAILED
            _sentinel_d = object()
            self.memo[dkey] = _sentinel_d
            tmp_d: dict[Any, Any] = {}
            try:
                for k_out, vr_i, vt_i in dict_pairs:
                    v = self.visit(vr_i, vt_i)
                    if v is _CAST_FAILED or v is _sentinel_d or isinstance(v, _TreeCycleRef):
                        self.memo.pop(dkey, None)
                        return _CAST_FAILED
                    tmp_d[k_out] = v
                if len(tmp_d) != len(dict_pairs):
                    self.memo.pop(dkey, None)
                    return _CAST_FAILED
            except Exception:
                self.memo.pop(dkey, None)
                return _CAST_FAILED
            try:
                res_ds = type(val)(tmp_d)
            except Exception:
                self.memo.pop(dkey, None)
                return _CAST_FAILED
            if type(res_ds) is not type(val):
                self.memo.pop(dkey, None)
                return _CAST_FAILED
            self.memo[dkey] = res_ds
            ds_dev2 = next((v.device for v in tmp_d.values() if torch.is_tensor(v)), None)
            if not self._cast_extra_attrs(val, tmpl, res_ds, tmpl_dev=ds_dev2):
                self.memo.pop(dkey, None)
                return _CAST_FAILED
            return res_ds
        return _CAST_FAILED

    def _dataclass(self, val: Any, tmpl: Any) -> Any:
        dckey = ("DC", id(val), self._tmpl_cast_sig(tmpl))
        if dckey in self.memo:
            return self.memo[dckey]
        self.keepalive.append(val)
        try:
            inst = object.__new__(type(val))
        except Exception:
            return _CAST_FAILED
        self.memo[dckey] = inst
        _dc_m = object()
        dc_field_names: set[str] = set()
        tmpl_dev: torch.device | None = None
        try:
            for f in dataclasses.fields(type(val)):
                dc_field_names.add(f.name)
                v_f = _safe_dc_field(val, f.name, _dc_m)
                t_f = _safe_dc_field(tmpl, f.name, _dc_m)
                if v_f is _dc_m and t_f is _dc_m:
                    continue
                if v_f is _dc_m or t_f is _dc_m:
                    self.memo.pop(dckey, None)
                    return _CAST_FAILED
                cv = self.visit(v_f, t_f)
                if cv is _CAST_FAILED:
                    self.memo.pop(dckey, None)
                    return _CAST_FAILED
                object.__setattr__(inst, f.name, cv)
                if isinstance(cv, _TreeCycleRef):
                    self.deferred.append(lambda tgt=inst, attr=f.name, rk=cv.key: object.__setattr__(tgt, attr, self.memo[rk]))
                elif tmpl_dev is None and torch.is_tensor(cv):
                    tmpl_dev = cv.device
            if not self._cast_extra_attrs(val, tmpl, inst, skip_names=dc_field_names, tmpl_dev=tmpl_dev):
                self.memo.pop(dckey, None)
                return _CAST_FAILED
            return inst
        except Exception:
            self.memo.pop(dckey, None)
            return _CAST_FAILED

    def _primitive_subclass(self, val: Any, tmpl: Any) -> Any:
        if isinstance(val, str) and str.__ne__(val, tmpl):
            return _CAST_FAILED
        if isinstance(val, bytes) and bytes.__ne__(val, tmpl):
            return _CAST_FAILED
        nskey = ("NSUB", id(val), self._tmpl_cast_sig(tmpl))
        if nskey in self.memo:
            return self.memo[nskey]
        self.keepalive.append(val)
        try:
            if isinstance(val, int):
                inst_n: Any = int.__new__(type(val), _raw_int(val))
            elif isinstance(val, float):
                inst_n = float.__new__(type(val), _raw_float(val))
            elif isinstance(val, complex):
                inst_n = complex.__new__(type(val), _raw_complex(val))
            elif isinstance(val, str):
                inst_n = str.__new__(type(val), _raw_str(val))
            else:
                inst_n = bytes.__new__(type(val), _raw_bytes(val))
        except Exception:
            return _CAST_FAILED
        if type(inst_n) is not type(val):
            return _CAST_FAILED
        self.memo[nskey] = inst_n
        if not self._cast_extra_attrs(val, tmpl, inst_n):
            self.memo.pop(nskey, None)
            return _CAST_FAILED
        return inst_n

    def _record(self, val: Any, tmpl: Any) -> Any:
        prkey = ("PR", id(val), self._tmpl_cast_sig(tmpl))
        if prkey in self.memo:
            return self.memo[prkey]
        self.keepalive.append(val)
        try:
            pr_inst = object.__new__(type(val))
        except Exception:
            return _CAST_FAILED
        self.memo[prkey] = pr_inst
        if not self._cast_extra_attrs(val, tmpl, pr_inst):
            self.memo.pop(prkey, None)
            return _CAST_FAILED
        return pr_inst

    def _set(self, val: Any, tmpl: Any) -> Any:
        skey = ("SET", id(val), self._tmpl_cast_sig(tmpl))
        if skey in self.memo:
            return self.memo[skey]
        if isinstance(val, frozenset) and skey in self.active_imm:
            return _TreeCycleRef(skey)
        self.keepalive.append(val)
        val_elems = list(val)
        tmpl_elems = list(tmpl)
        if len(val_elems) != len(tmpl_elems):
            return _CAST_FAILED
        tmpl_tensors = [e for e in tmpl_elems if torch.is_tensor(e)]
        set_dev = tmpl_tensors[0].device if tmpl_tensors else None
        n_set_c = len(val_elems)

        def _set_elem_compat(a_el: Any, b_el: Any) -> tuple[bool, int, float]:
            if torch.is_tensor(a_el) and torch.is_tensor(b_el):
                if (
                    tuple(a_el.shape) != tuple(b_el.shape)
                    or a_el.is_floating_point() != b_el.is_floating_point()
                    or a_el.is_complex() != b_el.is_complex()
                    or (a_el.dtype == torch.bool) != (b_el.dtype == torch.bool)
                ):
                    return False, 9, float("inf")
                tier = 0 if a_el.dtype == b_el.dtype else 1
                try:
                    if a_el.numel() == 0:
                        diff_v = 0.0
                    else:
                        da_c = a_el.detach().to(device="cpu", dtype=torch.float64 if a_el.is_floating_point() else a_el.dtype)
                        db_c = b_el.detach().to(device="cpu", dtype=torch.float64 if b_el.is_floating_point() else b_el.dtype)
                        if da_c.is_floating_point():
                            diff_v = float((da_c - db_c).abs().max().item())
                        elif da_c.dtype == torch.bool:
                            diff_v = float((da_c != db_c).sum().item())
                        else:
                            diff_v = float((da_c.to(torch.float64) - db_c.to(torch.float64)).abs().max().item())
                        if not math.isfinite(diff_v):
                            diff_v = float("inf")
                except Exception:
                    diff_v = float("inf")
                return True, tier, diff_v
            if type(a_el) is type(b_el):
                if isinstance(a_el, (tuple, list, set, frozenset, dict, collections.deque)) and len(a_el) != len(b_el):
                    return False, 9, float("inf")
                exact_el = _trees_bit_exact_equal(a_el, b_el, ignore_float_dtype=True, allow_matching_nan=True)
                return True, (0 if exact_el else 1), (0.0 if exact_el else 1.0)
            return False, 9, float("inf")

        def _exact_scalar_set_key(el_k: Any) -> tuple[Any, ...] | None:
            t_k = type(el_k)
            if t_k in (int, bool, str, bytes, type(None)):
                return (t_k, el_k)
            if t_k is float and not math.isnan(el_k):
                return (float, el_k, math.copysign(1.0, el_k))
            return None

        match_val_to_tmpl = [-1] * n_set_c
        match_tmpl_to_val = [-1] * n_set_c
        tmpl_exact_idx: dict[tuple[Any, ...], int] = {}
        for ti_s, b_el in enumerate(tmpl_elems):
            ek_b = _exact_scalar_set_key(b_el)
            if ek_b is not None and ek_b not in tmpl_exact_idx:
                tmpl_exact_idx[ek_b] = ti_s
        for ri_s, a_el in enumerate(val_elems):
            ek_a = _exact_scalar_set_key(a_el)
            if ek_a is not None:
                ti_hit = tmpl_exact_idx.get(ek_a)
                if ti_hit is not None and match_tmpl_to_val[ti_hit] == -1:
                    match_val_to_tmpl[ri_s] = ti_hit
                    match_tmpl_to_val[ti_hit] = ri_s

        rem_val_idxs = [ri_s for ri_s in range(n_set_c) if match_val_to_tmpl[ri_s] == -1]
        rem_tmpl_idxs = [ti_s for ti_s in range(n_set_c) if match_tmpl_to_val[ti_s] == -1]
        if rem_val_idxs:
            m_rem = len(rem_val_idxs)
            strict_adj: list[list[int]] = [[] for _ in range(m_rem)]
            all_adj: list[list[int]] = [[] for _ in range(m_rem)]
            for lu, ri_s in enumerate(rem_val_idxs):
                a_el = val_elems[ri_s]
                scored_s: list[tuple[int, float, int]] = []
                for lv, ti_s in enumerate(rem_tmpl_idxs):
                    ok_c, tier_c, dv_c = _set_elem_compat(a_el, tmpl_elems[ti_s])
                    if ok_c:
                        scored_s.append((tier_c, dv_c, lv))
                scored_s.sort()
                strict_adj[lu] = [lv for tier_c, _, lv in scored_s if tier_c == 0]
                all_adj[lu] = [lv for _, _, lv in scored_s]

            rem_u_to_v, _ = witness.match(strict_adj, all_adj, left_first=True)
            if any(m == -1 for m in rem_u_to_v):
                return _CAST_FAILED
            for lu, ri_s in enumerate(rem_val_idxs):
                ti_s = rem_tmpl_idxs[rem_u_to_v[lu]]
                match_val_to_tmpl[ri_s] = ti_s
                match_tmpl_to_val[ti_s] = ri_s
        if any(m == -1 for m in match_val_to_tmpl):
            return _CAST_FAILED
        matched_set_pairs = [(val_elems[ri_s], tmpl_elems[match_val_to_tmpl[ri_s]]) for ri_s in range(n_set_c)]

        if isinstance(val, frozenset):
            self.active_imm.add(skey)
            try:
                f_parts: list[Any] = []
                for a_el, t_el in matched_set_pairs:
                    ce = self.visit(a_el, t_el)
                    if ce is _CAST_FAILED or isinstance(ce, _TreeCycleRef):
                        return _CAST_FAILED
                    f_parts.append(ce)
            finally:
                self.active_imm.discard(skey)
            try:
                res_fs_c: Any = frozenset(f_parts) if type(val) is frozenset else type(val)(f_parts)
            except Exception:
                return _CAST_FAILED
            if type(res_fs_c) is not type(val) or len(res_fs_c) != len(val):
                return _CAST_FAILED
            self.memo[skey] = res_fs_c
            if type(val) is not frozenset and not self._cast_extra_attrs(val, tmpl, res_fs_c, tmpl_dev=set_dev):
                self.memo.pop(skey, None)
                return _CAST_FAILED
            return res_fs_c
        try:
            out_s_c: Any = set() if type(val) is set else type(val)()
        except Exception:
            out_s_c = None
        if out_s_c is not None and type(out_s_c) is type(val):
            self.memo[skey] = out_s_c
            has_def_s = False
            try:
                for a_el, t_el in matched_set_pairs:
                    ce = self.visit(a_el, t_el)
                    if ce is _CAST_FAILED:
                        self.memo.pop(skey, None)
                        return _CAST_FAILED
                    if isinstance(ce, _TreeCycleRef):
                        has_def_s = True
                        self.deferred.append(lambda tgt=out_s_c, rk=ce.key: tgt.add(self.memo[rk]))
                    else:
                        out_s_c.add(ce)
                if (not has_def_s) and len(out_s_c) != len(val):
                    self.memo.pop(skey, None)
                    return _CAST_FAILED
                if type(val) is not set and not self._cast_extra_attrs(val, tmpl, out_s_c, tmpl_dev=set_dev):
                    self.memo.pop(skey, None)
                    return _CAST_FAILED
                return out_s_c
            except Exception:
                self.memo.pop(skey, None)
                return _CAST_FAILED
        return _CAST_FAILED


def _tree_primary_dtype(tmpl: Any, _seen: set[int] | None = None) -> str | None:
    if torch.is_tensor(tmpl):
        return str(tmpl.dtype)
    np_mod = sys.modules.get("numpy")
    seen = _seen if _seen is not None else set()
    if np_mod is not None and isinstance(tmpl, np_mod.ndarray):
        if tmpl.dtype.names:
            tid = id(tmpl)
            if tid in seen:
                return None
            seen.add(tid)
            for fn_p in tmpl.dtype.names:
                d = _tree_primary_dtype(tmpl[fn_p], seen)
                if d is not None:
                    return d
            return f"numpy.{tmpl.dtype}"
        if tmpl.dtype.hasobject:
            tid = id(tmpl)
            if tid in seen:
                return None
            seen.add(tid)
            for x in tmpl.flat:
                d = _tree_primary_dtype(x, seen)
                if d is not None:
                    return d
            return "numpy.object"
        return f"numpy.{tmpl.dtype}"
    if np_mod is not None and isinstance(tmpl, np_mod.generic):
        if isinstance(tmpl, np_mod.void) and tmpl.dtype.names:
            tid = id(tmpl)
            if tid in seen:
                return None
            seen.add(tid)
            for fn_p in tmpl.dtype.names:
                d = _tree_primary_dtype(tmpl[fn_p], seen)
                if d is not None:
                    return d
        return f"numpy.{tmpl.dtype}"
    if isinstance(tmpl, (tuple, list, set, frozenset, collections.deque)):
        tid = id(tmpl)
        if tid in seen:
            return None
        seen.add(tid)
        for x in tmpl:
            d = _tree_primary_dtype(x, seen)
            if d is not None:
                return d
    if isinstance(tmpl, dict):
        tid = id(tmpl)
        if tid in seen:
            return None
        seen.add(tid)
        for x in tmpl.values():
            d = _tree_primary_dtype(x, seen)
            if d is not None:
                return d
    if dataclasses.is_dataclass(tmpl) and not isinstance(tmpl, type):
        tid = id(tmpl)
        if tid in seen:
            return None
        seen.add(tid)
        _dc_m = object()
        dc_field_names: set[str] = set()
        for f in dataclasses.fields(type(tmpl)):
            dc_field_names.add(f.name)
            fv = _safe_dc_field(tmpl, f.name, _dc_m)
            if fv is _dc_m:
                continue
            d = _tree_primary_dtype(fv, seen)
            if d is not None:
                return d
        try:
            extra_d = object.__getattribute__(tmpl, "__dict__")
        except AttributeError:
            extra_d = None
        if isinstance(extra_d, dict):
            for ek, ev in extra_d.items():
                if ek in dc_field_names:
                    continue
                d = _tree_primary_dtype(ev, seen)
                if d is not None:
                    return d
        for sname, sv in _iter_slot_values(tmpl, skip=dc_field_names):
            d = _tree_primary_dtype(sv, seen)
            if d is not None:
                return d
    if _is_plain_record_obj(tmpl) or _is_custom_attr_obj(tmpl):
        tid = id(tmpl)
        if tid in seen:
            return None
        seen.add(tid)
        try:
            extra_d2 = object.__getattribute__(tmpl, "__dict__")
        except AttributeError:
            extra_d2 = None
        if isinstance(extra_d2, dict):
            for _ek, ev in extra_d2.items():
                d = _tree_primary_dtype(ev, seen)
                if d is not None:
                    return d
        for sname, sv in _iter_slot_values(tmpl):
            d = _tree_primary_dtype(sv, seen)
            if d is not None:
                return d
    return None
