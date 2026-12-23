"""Detached CPU snapshots of potentially aliasing and cyclic output trees."""

from __future__ import annotations

import array
import collections
import copy
import dataclasses
import enum
import io
import types
from typing import Any, Callable

import torch

from proofline.experiments.errors.arrays import (
    _clone_ndarray_preserve_storage,
)
from proofline.experiments.errors.copy_state import StorageState, TreeCopy
from proofline.experiments.errors.inspection import (
    _PRIMITIVE_IMM_TYPES,
    _raw_bytearray_copy,
    _raw_bytes,
    _raw_complex,
    _raw_float,
    _raw_int,
    _raw_str,
    _safe_cls_dict,
    _safe_mro,
    _safe_type_name,
    _type_is_any,
)
from proofline.experiments.measurement.copy_policy import _is_strictly_immutable
from proofline.experiments.measurement.storage import _contains_tensor
from proofline.experiments.measurement.type_inspection import _has_custom_copy_protocol


class _TreeCycleRef:
    __slots__ = ("key",)

    def __init__(self, key: Any) -> None:
        self.key = key


@dataclasses.dataclass(frozen=True)
class _OpaqueDetachedSnapshot:
    """Immutable fail-closed placeholder when a mutable object cannot be deep-copied cleanly."""

    type_name: str
    copy_error: str
    frozen_attrs: tuple[tuple[str, Any], ...] = ()


def _to_cpu_detached_tree(
    val: Any,
    _memo: dict[int, Any] | None = None,
    _st_state: StorageState | None = None,
    _active_imm: set[int] | None = None,
    _deferred: list[Callable[[], None]] | None = None,
) -> Any:
    transaction: _Snapshot = _Snapshot(_memo, _st_state, _active_imm, _deferred)
    result: Any = transaction.visit(val)
    if _memo is None:
        transaction.complete()
    return result


class _Snapshot(TreeCopy):
    """Copy the observed output once, independent of later model mutations."""

    def visit(self, val: Any) -> Any:
        if _type_is_any(val, _PRIMITIVE_IMM_TYPES) or isinstance(val, range):
            return val
        if isinstance(val, (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodType)):
            if _is_strictly_immutable(val):
                return val
            return _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error="uncopyable_live_runtime_object",
            )
        vid = id(val)
        if vid in self.memo:
            return self.memo[vid]
        if vid in self.active_imm:
            return _TreeCycleRef(vid)
        self.keepalive.append(val)
        if isinstance(val, slice):
            return self._slice(val, vid)
        if torch.is_tensor(val):
            return self._tensor(val, vid)
        if self.np_mod is not None and isinstance(val, self.np_mod.ndarray):
            return self._array(val, vid)
        if self.np_mod is not None and isinstance(val, self.np_mod.generic):
            return self._numpy_scalar(val, vid)
        if type(val) is tuple:
            return self._tuple(val, vid)
        if isinstance(val, tuple):
            return self._tuple_subclass(val, vid)
        if type(val) is list:
            return self._list(val, vid)
        if isinstance(val, list):
            return self._list_subclass(val, vid)
        if isinstance(val, collections.deque):
            return self._deque(val, vid)
        if type(val) is dict:
            return self._dict(val, vid)
        if isinstance(val, dict):
            return self._dict_subclass(val, vid)
        if isinstance(val, set):
            return self._set(val, vid)
        if isinstance(val, frozenset):
            return self._frozenset(val, vid)
        if dataclasses.is_dataclass(val) and not isinstance(val, type):
            return self._dataclass(val, vid)
        if isinstance(val, bytearray):
            return self._bytearray(val, vid)
        if isinstance(val, memoryview):
            return self._memoryview(val, vid)
        if isinstance(val, types.SimpleNamespace):
            return self._namespace(val, vid)
        if (
            isinstance(val, (int, float, complex, str, bytes))
            and not isinstance(val, enum.Enum)
            and not _type_is_any(val, (bool, int, float, complex, str, bytes))
        ):
            return self._primitive_subclass(val, vid)
        return self._object(val, vid)

    def _object(self, val: Any, vid: int) -> Any:
        # Snapshot arbitrary pure-Python mutable objects (e.g. Box/custom records) so downstream in-place mutations never alias prior hook snapshots;
        # avoid object.__new__ on C-extension types (e.g. io.BytesIO) whose native state lives outside __dict__/__slots__.
        def _new_is_pure_py_or_obj(cls_mro_x: type) -> bool:
            m_new = _safe_cls_dict(cls_mro_x).get("__new__", object.__new__)
            return bool(
                m_new is object.__new__
                or isinstance(m_new, types.FunctionType)
                or (isinstance(m_new, staticmethod) and isinstance(getattr(m_new, "__func__", None), types.FunctionType))
            )

        _is_pure_py_type = all(
            cls_mro is object
            or (
                bool(getattr(cls_mro, "__flags__", 0) & (1 << 9))
                and _new_is_pure_py_or_obj(cls_mro)
                and not any(
                    isinstance(dv, types.GetSetDescriptorType) and dk not in ("__dict__", "__weakref__")
                    for dk, dv in _safe_cls_dict(cls_mro).items()
                )
            )
            for cls_mro in _safe_mro(val)
        )
        try:
            obj_d = object.__getattribute__(val, "__dict__")
        except AttributeError:
            obj_d = None
        slot_vals: list[tuple[types.MemberDescriptorType, Any]] = []
        for cls_mro in _safe_mro(val):
            mro_d = _safe_cls_dict(cls_mro)
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__"):
                    continue
                desc = mro_d.get(sname)
                if isinstance(desc, types.MemberDescriptorType):
                    try:
                        slot_vals.append((desc, desc.__get__(val, type(val))))
                    except AttributeError:
                        pass
        if _is_pure_py_type and (not _has_custom_copy_protocol(val)) and (isinstance(obj_d, dict) or slot_vals):
            try:
                snap = object.__new__(type(val))
                self.memo[vid] = snap
                if isinstance(obj_d, dict):
                    snap_d = object.__getattribute__(snap, "__dict__")
                    for ok, ov in obj_d.items():
                        cov = self.visit(ov)
                        snap_d[ok] = cov
                        if isinstance(cov, _TreeCycleRef):
                            self.deferred.append(lambda tgt=snap_d, key=ok, rk=cov.key: tgt.__setitem__(key, self.memo[rk]))
                for desc, sv in slot_vals:
                    csv = self.visit(sv)
                    desc.__set__(snap, csv)
                    if isinstance(csv, _TreeCycleRef):
                        self.deferred.append(lambda tgt=snap, d=desc, rk=csv.key: d.__set__(tgt, self.memo[rk]))
                return snap
            except Exception:
                self.memo.pop(vid, None)
        if type(val) is io.BytesIO:
            bio_snap = io.BytesIO(val.getvalue())
            bio_snap.seek(val.tell())
            self.memo[vid] = bio_snap
            return bio_snap
        if type(val) is io.StringIO:
            sio_snap = io.StringIO(val.getvalue())
            sio_snap.seek(val.tell())
            self.memo[vid] = sio_snap
            return sio_snap
        if type(val) is array.array:
            arr_snap = array.array(val.typecode, val)
            self.memo[vid] = arr_snap
            return arr_snap
        if _is_strictly_immutable(val):
            self.memo[vid] = val
            return val
        try:
            if _has_custom_copy_protocol(val):
                raise TypeError(f"refusing to invoke custom copy protocol on {_safe_type_name(val)} during isolated snapshot")
            if _contains_tensor(val):
                raise TypeError(f"refusing to deepcopy tensor-bearing non-pure-Python object {_safe_type_name(val)} without CPU detachment")
            copied = copy.deepcopy(val)
            if copied is val:
                raise TypeError(f"deepcopy returned live shared identity for {_safe_type_name(val)}")
            self.memo[vid] = copied
            return copied
        except Exception as exc:
            snap_attrs_list: list[tuple[str, Any]] = []
            self.active_imm.add(vid)
            try:
                if isinstance(obj_d, dict):
                    for ok, ov in sorted(obj_d.items(), key=lambda kv: str(kv[0])):
                        try:
                            snap_attrs_list.append((str(ok), self.visit(ov)))
                        except Exception:
                            snap_attrs_list.append((str(ok), f"<unclonable:{_safe_type_name(ov)}>"))
                for desc, sv in slot_vals:
                    sname_s = getattr(desc, "__name__", str(desc))
                    try:
                        snap_attrs_list.append((str(sname_s), self.visit(sv)))
                    except Exception:
                        snap_attrs_list.append((str(sname_s), f"<unclonable:{_safe_type_name(sv)}>"))
            finally:
                self.active_imm.discard(vid)
            opaque_snap = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=f"{type(exc).__name__}: {exc}",
                frozen_attrs=tuple(snap_attrs_list),
            )
            self.memo[vid] = opaque_snap
            return opaque_snap

    def _copy_extra_attrs(self, src: Any, dst: Any, skip_names: frozenset[str] = frozenset()) -> None:
        if type(dst) is not type(src):
            return
        try:
            src_d = object.__getattribute__(src, "__dict__")
        except AttributeError:
            src_d = None
        if isinstance(src_d, dict) and src_d:
            try:
                dst_d = object.__getattribute__(dst, "__dict__")
            except AttributeError:
                dst_d = None
            if isinstance(dst_d, dict):
                for ek, ev in src_d.items():
                    if ek in skip_names:
                        continue
                    cev = self.visit(ev)
                    dst_d[ek] = cev
                    if isinstance(cev, _TreeCycleRef):
                        self.deferred.append(lambda tgt=dst_d, key=ek, rk=cev.key: tgt.__setitem__(key, self.memo[rk]))
        for cls_mro in _safe_mro(src):
            mro_d = _safe_cls_dict(cls_mro)
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__") or sname in skip_names:
                    continue
                desc = mro_d.get(sname)
                if isinstance(desc, types.MemberDescriptorType):
                    try:
                        sv = desc.__get__(src, type(src))
                    except AttributeError:
                        continue
                    csv = self.visit(sv)
                    try:
                        desc.__set__(dst, csv)
                        if isinstance(csv, _TreeCycleRef):
                            self.deferred.append(lambda tgt=dst, d=desc, rk=csv.key: d.__set__(tgt, self.memo[rk]))
                    except Exception:
                        pass


    def _slice(self, val: Any, vid: int) -> Any:
        self.active_imm.add(vid)
        try:
            s_start = self.visit(val.start)
            s_stop = self.visit(val.stop)
            s_step = self.visit(val.step)
        finally:
            self.active_imm.discard(vid)
        sl_snap = slice(s_start, s_stop, s_step)
        self.memo[vid] = sl_snap
        return sl_snap

    def _tensor(self, val: Any, vid: int) -> Any:
        out_t: torch.Tensor = self.clone_tensor(val, torch.device("cpu"), val.dtype)
        self.memo[vid] = out_t
        return out_t

    def _array(self, val: Any, vid: int) -> Any:
        if val.dtype.hasobject:
            out_arr = self.np_mod.empty(val.shape, dtype=val.dtype)
            self.memo[vid] = out_arr
            for idx_n in self.np_mod.ndindex(val.shape):
                ce = self.visit(val[idx_n])
                out_arr[idx_n] = ce
                if isinstance(ce, _TreeCycleRef):
                    self.deferred.append(lambda tgt=out_arr, ix=idx_n, rk=ce.key: tgt.__setitem__(ix, self.memo[rk]))
            return out_arr
        out_arr = _clone_ndarray_preserve_storage(val, self.np_mod, self.storage_memo, keepalive=self.keepalive)
        self.memo[vid] = out_arr
        return out_arr

    def _numpy_scalar(self, val: Any, vid: int) -> Any:
        if isinstance(val, self.np_mod.void):
            if val.dtype.names and val.dtype.hasobject:
                arr0_v = self.np_mod.empty((), dtype=val.dtype)
                out_nv = arr0_v[()]
                self.memo[vid] = out_nv
                for fname_v in val.dtype.names:
                    cfv = self.visit(val[fname_v])
                    if isinstance(cfv, _TreeCycleRef):
                        self.deferred.append(lambda tgt=out_nv, fn_k=fname_v, rk=cfv.key: tgt.__setitem__(fn_k, self.memo[rk]))
                    else:
                        out_nv[fname_v] = cfv
                return out_nv
            if int(val.dtype.itemsize) > 0:
                out_nv = self.np_mod.frombuffer(bytes(val), dtype=self.np_mod.uint8).copy().view(val.dtype)[0]
            else:
                out_nv = val.copy()
            self.memo[vid] = out_nv
            return out_nv
        return val

    def _tuple(self, val: Any, vid: int) -> Any:
        self.active_imm.add(vid)
        try:
            res_t = tuple(self.visit(x) for x in val)
        finally:
            self.active_imm.discard(vid)
        self.memo[vid] = res_t
        return res_t

    def _tuple_subclass(self, val: Any, vid: int) -> Any:
        self.active_imm.add(vid)
        try:
            t_parts = [self.visit(x) for x in tuple.__iter__(val)]
        finally:
            self.active_imm.discard(vid)
        if type(val) is tuple:
            res_ts: Any = tuple(t_parts)
            self.memo[vid] = res_ts
            return res_ts
        res_ts = None
        snap_err_t = ""
        try:
            res_ts = tuple.__new__(type(val), t_parts)
        except Exception as exc:
            snap_err_t = f"{type(exc).__name__}: {exc}"
            res_ts = None
        if res_ts is None or type(res_ts) is not type(val):
            try:
                res_ts = type(val)(*t_parts) if hasattr(val, "_fields") else type(val)(t_parts)
            except Exception as exc:
                snap_err_t = f"{type(exc).__name__}: {exc}"
                res_ts = None
        if res_ts is None or type(res_ts) is not type(val):
            op_t = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=snap_err_t or "tuple_subclass_snapshot_failed",
            )
            self.memo[vid] = op_t
            return op_t
        self.memo[vid] = res_ts
        self._copy_extra_attrs(val, res_ts)
        return res_ts

    def _list(self, val: Any, vid: int) -> Any:
        out_l: list[Any] = []
        self.memo[vid] = out_l
        for idx_i, x in enumerate(val):
            cx = self.visit(x)
            out_l.append(cx)
            if isinstance(cx, _TreeCycleRef):
                self.deferred.append(lambda tgt=out_l, pos=idx_i, k=cx.key: tgt.__setitem__(pos, self.memo[k]))
        return out_l

    def _list_subclass(self, val: Any, vid: int) -> Any:
        out_ls: Any = None
        snap_err_l = ""
        try:
            out_ls = list.__new__(type(val))
        except Exception as exc:
            snap_err_l = f"{type(exc).__name__}: {exc}"
            out_ls = None
        if out_ls is None or type(out_ls) is not type(val):
            try:
                out_ls = type(val)()
            except Exception as exc:
                snap_err_l = f"{type(exc).__name__}: {exc}"
                out_ls = None
        if out_ls is None or type(out_ls) is not type(val):
            op_l = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=snap_err_l or "list_subclass_snapshot_failed",
            )
            self.memo[vid] = op_l
            return op_l
        self.memo[vid] = out_ls
        sub_def_l: list[Callable[[], None]] = []
        try:
            for idx_i, x in enumerate(list.__iter__(val)):
                cx = self.visit(x)
                list.append(out_ls, cx)
                if isinstance(cx, _TreeCycleRef):
                    sub_def_l.append(lambda tgt=out_ls, pos=idx_i, k=cx.key: list.__setitem__(tgt, pos, self.memo[k]))
            self._copy_extra_attrs(val, out_ls)
            self.deferred.extend(sub_def_l)
            return out_ls
        except Exception as exc:
            op_l = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=f"{type(exc).__name__}: {exc}",
            )
            self.memo[vid] = op_l
            return op_l

    def _deque(self, val: Any, vid: int) -> Any:
        out_dq: Any = None
        snap_err_dq = ""
        if type(val) is collections.deque:
            out_dq = collections.deque(maxlen=val.maxlen)
        else:
            try:
                out_dq = collections.deque.__new__(type(val))
                collections.deque.__init__(out_dq, (), val.maxlen)
            except Exception as exc:
                snap_err_dq = f"{type(exc).__name__}: {exc}"
                out_dq = None
            if out_dq is None or type(out_dq) is not type(val):
                try:
                    out_dq = type(val)(maxlen=val.maxlen)
                except Exception as exc:
                    snap_err_dq = f"{type(exc).__name__}: {exc}"
                    out_dq = None
        if out_dq is None or type(out_dq) is not type(val):
            op_dq = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=snap_err_dq or "deque_subclass_snapshot_failed",
            )
            self.memo[vid] = op_dq
            return op_dq
        self.memo[vid] = out_dq
        sub_def_dq: list[Callable[[], None]] = []
        try:
            for idx_i, x in enumerate(collections.deque.__iter__(val)):
                cx = self.visit(x)
                collections.deque.append(out_dq, cx)
                if isinstance(cx, _TreeCycleRef):
                    sub_def_dq.append(lambda tgt=out_dq, pos=idx_i, k=cx.key: collections.deque.__setitem__(tgt, pos, self.memo[k]))
            if type(val) is not collections.deque:
                self._copy_extra_attrs(val, out_dq)
            self.deferred.extend(sub_def_dq)
            return out_dq
        except Exception as exc:
            op_dq = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=f"{type(exc).__name__}: {exc}",
            )
            self.memo[vid] = op_dq
            return op_dq

    def _dict(self, val: Any, vid: int) -> Any:
        out_d: dict[Any, Any] = {}
        self.memo[vid] = out_d
        for k, v in val.items():
            ck = self.visit(k)
            cv = self.visit(v)
            if isinstance(ck, _TreeCycleRef):
                self.deferred.append(
                    lambda tgt=out_d, kr=ck, vr=cv: tgt.__setitem__(
                        self.memo[kr.key], self.memo[vr.key] if isinstance(vr, _TreeCycleRef) else vr
                    )
                )
            else:
                out_d[ck] = cv
                if isinstance(cv, _TreeCycleRef):
                    self.deferred.append(lambda tgt=out_d, key=ck, rk=cv.key: tgt.__setitem__(key, self.memo[rk]))
        return out_d

    def _dict_subclass(self, val: Any, vid: int) -> Any:
        out_ds: Any = None
        snap_err_d = ""
        is_od_snap = isinstance(val, collections.OrderedDict)
        is_dd_snap = isinstance(val, collections.defaultdict)
        if is_dd_snap:
            try:
                out_ds = collections.defaultdict.__new__(type(val))
                collections.defaultdict.__init__(out_ds, val.default_factory)
            except Exception as exc:
                snap_err_d = f"{type(exc).__name__}: {exc}"
                out_ds = None
            if out_ds is None or type(out_ds) is not type(val):
                try:
                    out_ds = type(val)(val.default_factory)
                except Exception as exc:
                    snap_err_d = f"{type(exc).__name__}: {exc}"
                    out_ds = None
        elif is_od_snap:
            try:
                out_ds = collections.OrderedDict.__new__(type(val))
            except Exception as exc:
                snap_err_d = f"{type(exc).__name__}: {exc}"
                out_ds = None
            if out_ds is None or type(out_ds) is not type(val):
                try:
                    out_ds = type(val)()
                except Exception as exc:
                    snap_err_d = f"{type(exc).__name__}: {exc}"
                    out_ds = None
        else:
            try:
                out_ds = dict.__new__(type(val))
            except Exception as exc:
                snap_err_d = f"{type(exc).__name__}: {exc}"
                out_ds = None
            if out_ds is None or type(out_ds) is not type(val):
                try:
                    out_ds = type(val)()
                except Exception as exc:
                    snap_err_d = f"{type(exc).__name__}: {exc}"
                    out_ds = None
        if out_ds is None or type(out_ds) is not type(val):
            op_d = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=snap_err_d or "dict_subclass_snapshot_failed",
            )
            self.memo[vid] = op_d
            return op_d
        self.memo[vid] = out_ds
        sub_def_d: list[Callable[[], None]] = []
        setitem_d = collections.OrderedDict.__setitem__ if is_od_snap else dict.__setitem__
        items_d = collections.OrderedDict.items(val) if is_od_snap else dict.items(val)
        try:
            for k, v in items_d:
                ck = self.visit(k)
                cv = self.visit(v)
                if isinstance(ck, _TreeCycleRef):
                    sub_def_d.append(
                        lambda tgt=out_ds, kr=ck, vr=cv, si=setitem_d: si(
                            tgt, self.memo[kr.key], self.memo[vr.key] if isinstance(vr, _TreeCycleRef) else vr
                        )
                    )
                else:
                    setitem_d(out_ds, ck, cv)
                    if isinstance(cv, _TreeCycleRef):
                        sub_def_d.append(lambda tgt=out_ds, key=ck, rk=cv.key, si=setitem_d: si(tgt, key, self.memo[rk]))
            self._copy_extra_attrs(val, out_ds)
            self.deferred.extend(sub_def_d)
            return out_ds
        except Exception as exc:
            op_d = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=f"{type(exc).__name__}: {exc}",
            )
            self.memo[vid] = op_d
            return op_d

    def _set(self, val: Any, vid: int) -> Any:
        out_s: Any = None
        snap_err_s = ""
        if type(val) is set:
            out_s = set()
        else:
            try:
                out_s = set.__new__(type(val))
            except Exception as exc:
                snap_err_s = f"{type(exc).__name__}: {exc}"
                out_s = None
            if out_s is None or type(out_s) is not type(val):
                try:
                    out_s = type(val)()
                except Exception as exc:
                    snap_err_s = f"{type(exc).__name__}: {exc}"
                    out_s = None
        if out_s is None or type(out_s) is not type(val):
            op_s = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=snap_err_s or "set_subclass_snapshot_failed",
            )
            self.memo[vid] = op_s
            return op_s
        self.memo[vid] = out_s
        sub_def_s: list[Callable[[], None]] = []
        try:
            for x in set.__iter__(val):
                cx = self.visit(x)
                if isinstance(cx, _TreeCycleRef):
                    sub_def_s.append(lambda tgt=out_s, rk=cx.key: set.add(tgt, self.memo[rk]))
                else:
                    set.add(out_s, cx)
            if type(val) is not set:
                self._copy_extra_attrs(val, out_s)
            self.deferred.extend(sub_def_s)
            return out_s
        except Exception as exc:
            op_s = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=f"{type(exc).__name__}: {exc}",
            )
            self.memo[vid] = op_s
            return op_s

    def _frozenset(self, val: Any, vid: int) -> Any:
        self.active_imm.add(vid)
        try:
            items_fs = [self.visit(x) for x in frozenset.__iter__(val)]
        finally:
            self.active_imm.discard(vid)
        if type(val) is frozenset:
            res_fs: Any = frozenset(items_fs)
        else:
            res_fs = None
            snap_err_fs = ""
            try:
                res_fs = frozenset.__new__(type(val), items_fs)
            except Exception as exc:
                snap_err_fs = f"{type(exc).__name__}: {exc}"
                res_fs = None
            if res_fs is None or type(res_fs) is not type(val):
                try:
                    res_fs = type(val)(items_fs)
                except Exception as exc:
                    snap_err_fs = f"{type(exc).__name__}: {exc}"
                    res_fs = None
            if res_fs is None or type(res_fs) is not type(val):
                op_fs = _OpaqueDetachedSnapshot(
                    type_name=_safe_type_name(val),
                    copy_error=snap_err_fs or "frozenset_subclass_snapshot_failed",
                )
                self.memo[vid] = op_fs
                return op_fs
        self.memo[vid] = res_fs
        if type(val) is not frozenset:
            self._copy_extra_attrs(val, res_fs)
        return res_fs

    def _dataclass(self, val: Any, vid: int) -> Any:
        inst = object.__new__(type(val))
        self.memo[vid] = inst
        dc_field_names: set[str] = set()
        for f in dataclasses.fields(type(val)):
            dc_field_names.add(f.name)
            try:
                fv = object.__getattribute__(val, f.name)
            except AttributeError:
                continue
            cfv = self.visit(fv)
            object.__setattr__(inst, f.name, cfv)
            if isinstance(cfv, _TreeCycleRef):
                self.deferred.append(lambda tgt=inst, attr=f.name, rk=cfv.key: object.__setattr__(tgt, attr, self.memo[rk]))
        try:
            extra_d = object.__getattribute__(val, "__dict__")
        except AttributeError:
            extra_d = None
        if isinstance(extra_d, dict):
            for ek, ev in extra_d.items():
                if ek not in dc_field_names:
                    cev = self.visit(ev)
                    object.__setattr__(inst, ek, cev)
                    if isinstance(cev, _TreeCycleRef):
                        self.deferred.append(lambda tgt=inst, attr=ek, rk=cev.key: object.__setattr__(tgt, attr, self.memo[rk]))
        for cls_mro in _safe_mro(val):
            mro_d = _safe_cls_dict(cls_mro)
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__") or sname in dc_field_names:
                    continue
                desc = mro_d.get(sname)
                if isinstance(desc, types.MemberDescriptorType):
                    try:
                        sv = desc.__get__(val, type(val))
                    except AttributeError:
                        continue
                    csv = self.visit(sv)
                    desc.__set__(inst, csv)
                    if isinstance(csv, _TreeCycleRef):
                        self.deferred.append(lambda tgt=inst, d=desc, rk=csv.key: d.__set__(tgt, self.memo[rk]))
        return inst

    def _bytearray(self, val: Any, vid: int) -> Any:
        if type(val) is bytearray:
            out_ba: Any = bytearray(val)
        else:
            out_ba = None
            snap_err_ba = ""
            try:
                out_ba = bytearray.__new__(type(val))
                bytearray.__init__(out_ba, _raw_bytearray_copy(val))
            except Exception as exc:
                snap_err_ba = f"{type(exc).__name__}: {exc}"
                out_ba = None
            if out_ba is None or type(out_ba) is not type(val):
                try:
                    out_ba = type(val)(_raw_bytearray_copy(val))
                except Exception as exc:
                    snap_err_ba = f"{type(exc).__name__}: {exc}"
                    out_ba = None
            if out_ba is None or type(out_ba) is not type(val):
                op_ba = _OpaqueDetachedSnapshot(
                    type_name=_safe_type_name(val),
                    copy_error=snap_err_ba or "bytearray_subclass_snapshot_failed",
                )
                self.memo[vid] = op_ba
                return op_ba
        self.memo[vid] = out_ba
        if type(val) is not bytearray:
            self._copy_extra_attrs(val, out_ba)
        return out_ba

    def _memoryview(self, val: Any, vid: int) -> Any:
        try:
            mv_raw = memoryview(val.tobytes())
            if val.format != "B" or val.ndim != 1:
                try:
                    mv_raw = mv_raw.cast(val.format, val.shape)
                except Exception:
                    pass
            self.memo[vid] = mv_raw
            return mv_raw
        except Exception as exc:
            op_mv = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=f"{type(exc).__name__}: {exc}",
            )
            self.memo[vid] = op_mv
            return op_mv

    def _namespace(self, val: Any, vid: int) -> Any:
        if type(val) is types.SimpleNamespace:
            ns_snap: Any = types.SimpleNamespace()
        else:
            ns_snap = None
            snap_err_ns = ""
            try:
                ns_snap = types.SimpleNamespace.__new__(type(val))
            except Exception as exc:
                snap_err_ns = f"{type(exc).__name__}: {exc}"
                ns_snap = None
            if ns_snap is None or type(ns_snap) is not type(val):
                op_ns = _OpaqueDetachedSnapshot(
                    type_name=_safe_type_name(val),
                    copy_error=snap_err_ns or "simplenamespace_subclass_snapshot_failed",
                )
                self.memo[vid] = op_ns
                return op_ns
        self.memo[vid] = ns_snap
        self._copy_extra_attrs(val, ns_snap)
        return ns_snap

    def _primitive_subclass(self, val: Any, vid: int) -> Any:
        sub_prim: Any = None
        snap_err_p = ""
        try:
            if isinstance(val, int):
                sub_prim = int.__new__(type(val), _raw_int(val))
            elif isinstance(val, float):
                sub_prim = float.__new__(type(val), _raw_float(val))
            elif isinstance(val, complex):
                sub_prim = complex.__new__(type(val), _raw_complex(val))
            elif isinstance(val, str):
                sub_prim = str.__new__(type(val), _raw_str(val))
            elif isinstance(val, bytes):
                sub_prim = bytes.__new__(type(val), _raw_bytes(val))
        except Exception as exc:
            snap_err_p = f"{type(exc).__name__}: {exc}"
            sub_prim = None
        if sub_prim is None or type(sub_prim) is not type(val):
            op_p = _OpaqueDetachedSnapshot(
                type_name=_safe_type_name(val),
                copy_error=snap_err_p or "primitive_subclass_snapshot_failed",
            )
            self.memo[vid] = op_p
            return op_p
        self.memo[vid] = sub_prim
        self._copy_extra_attrs(val, sub_prim)
        return sub_prim
