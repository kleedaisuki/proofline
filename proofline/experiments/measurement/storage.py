"""Storage and view identity across tensors, NumPy arrays and device boundaries."""

from __future__ import annotations

import collections
import functools
import sys
import types
from typing import Any, Literal, TypeAlias

import torch
import torch.nn as nn

from proofline.experiments.measurement.copy_policy import (
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
    _is_exact_immutable_scalar,
)
from proofline.experiments.measurement.frozen import (
    _FrozenBytearray,
    _FrozenContainer,
    _FrozenCustomObj,
    _FrozenCycle,
    _FrozenNdarray,
    _FrozenNdarraySubclass,
    _FrozenScalarSubclass,
    _FrozenTensor,
)
from proofline.experiments.measurement.inspection import (
    _iter_instance_attr_items,
    _iter_numpy_object_elements,
    _object_has_custom_instance_attrs_or_slots,
    _static_dict_items,
    _static_named_buffers,
    _static_named_modules,
    _static_named_parameters,
    _static_seq_iter,
)


def _tensor_will_clone_storage(t: torch.Tensor) -> bool:
    if t.layout != torch.strided or t.device.type == "meta":
        return False
    sh = tuple(t.shape)
    st = tuple(t.stride())
    if t.numel() > 1 and any(s == 0 for d, s in zip(sh, st) if d > 1):
        return True
    if t.numel() > 262_144:
        try:
            nb = int(t.untyped_storage().nbytes())
        except Exception:
            return False
        log_b = int(t.numel()) * max(1, int(t.element_size()))
        if nb > 0 and nb * 2 <= log_b:
            return True
    return False


_CpuStores: TypeAlias = dict[tuple[Any, ...], torch.UntypedStorage]
_CloneMemo: TypeAlias = dict[int | Literal["_cpu_st_memo"], torch.Tensor | _CpuStores]


def _snapshot_clone(tensor: torch.Tensor, memo: _CloneMemo) -> torch.Tensor:
    """Share both exact objects and backing allocations across one history entry."""
    key: int = id(tensor)
    cached = memo.get(key)
    if isinstance(cached, torch.Tensor):
        return cached
    stores = memo.setdefault("_cpu_st_memo", {})
    if not isinstance(stores, dict):
        raise TypeError("expected a backing storage table at _cpu_st_memo")
    copy: torch.Tensor = _clone_tensor_preserve_storage_layout(tensor, _cpu_storage_memo=stores)
    memo[key] = copy
    return copy


def _clone_tensor_preserve_storage_layout(
    t: torch.Tensor,
    *,
    _cpu_storage_memo: _CpuStores | None = None,
) -> torch.Tensor:
    """Clone tensor onto CPU preserving exact 0-stride & compact overlapping storage layouts without materializing huge virtual views."""
    if t.layout != torch.strided:
        raise ValueError(f"Unsupported non-strided tensor layout {t.layout} in benchmark output/input.")
    sh = tuple(t.shape)
    st = tuple(t.stride())
    use_st_clone = False
    try:
        use_st_clone = _tensor_will_clone_storage(t)
        if use_st_clone:
            raw_st = t.untyped_storage()
            nb = int(raw_st.nbytes())
            st_cpu = None
            memo_k = (_storage_key_from_raw(raw_st, str(t.device)), nb) if _cpu_storage_memo is not None else None
            if _cpu_storage_memo is not None and memo_k in _cpu_storage_memo:
                st_cpu = _cpu_storage_memo[memo_k]
            if st_cpu is None:
                st_u8 = torch.empty(0, dtype=torch.uint8, device=t.device).set_(raw_st, 0, (nb,), (1,))
                st_cpu = st_u8.detach().clone().cpu().untyped_storage()
                if _cpu_storage_memo is not None and memo_k is not None:
                    _cpu_storage_memo[memo_k] = st_cpu
            out = torch.empty(0, dtype=t.dtype, device="cpu").set_(st_cpu, int(t.storage_offset()), sh, st)
            if t.is_conj():
                out = out.conj()
            if t.is_neg():
                out = torch._neg_view(out) if hasattr(torch, "_neg_view") else out.neg()
            return out
    except Exception:
        if use_st_clone and t.numel() > 16_777_216:
            raise
    return t.detach().clone().cpu()


def _contains_tensor(
    obj: Any,
    _seen: set[int] | None = None,
    _memo: dict[int, bool] | None = None,
) -> bool:
    if _memo is None and _seen is None:
        _memo = {}

    def _walk_ct(cur: Any, active: set[int]) -> tuple[bool, bool]:
        if torch.is_tensor(cur) or isinstance(cur, _FrozenTensor):
            return True, False
        if _is_exact_immutable_scalar(cur) or isinstance(
            cur, (type, types.ModuleType, _FrozenBytearray, _FrozenNdarray, _FrozenCycle)
        ):
            return False, False
        oid = id(cur)
        if _memo is not None and oid in _memo:
            return _memo[oid], False
        if oid in active:
            return False, True
        active.add(oid)
        hit_cyc = False
        try:

            def _sub_ct(vals: Any) -> bool | None:
                nonlocal hit_cyc
                for el in vals:
                    has_t, cyc = _walk_ct(el, active)
                    if cyc:
                        hit_cyc = True
                    if has_t:
                        return True
                return None

            res_b = False
            if isinstance(cur, (_FrozenCustomObj, _FrozenScalarSubclass)):
                res_b = bool(_sub_ct(av for _, av in cur.attrs))
            elif isinstance(cur, _FrozenNdarraySubclass):
                res_b = bool(_sub_ct(av for _, av in cur.custom_attrs))
            elif isinstance(cur, _FrozenContainer):
                if _sub_ct(av for _, av in cur.custom_attrs):
                    res_b = True
                elif cur.kind in ("dict", "ordered_dict", "tensor_key_dict"):
                    for k_c, v_c in cur.items:
                        if _sub_ct((k_c, v_c)):
                            res_b = True
                            break
                else:
                    res_b = bool(_sub_ct(cur.items))
            elif isinstance(cur, (tuple, list, set, frozenset, collections.deque)):
                if _sub_ct(_static_seq_iter(cur)):
                    res_b = True
                elif type(cur) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(cur):
                    res_b = bool(_sub_ct(av for _, av in _iter_instance_attr_items(cur, skip_nn_internal=False)))
            elif isinstance(cur, dict):
                for k_d, v_d in _static_dict_items(cur):
                    if _sub_ct((k_d, v_d)):
                        res_b = True
                        break
                if (
                    (not res_b)
                    and type(cur) not in _EXACT_STD_DICT_CONTAINERS
                    and _object_has_custom_instance_attrs_or_slots(cur)
                ):
                    res_b = bool(_sub_ct(av for _, av in _iter_instance_attr_items(cur, skip_nn_internal=False)))
            else:
                np_mod = sys.modules.get("numpy")
                if np_mod is not None and isinstance(cur, (np_mod.ndarray, np_mod.generic)):
                    if isinstance(cur, np_mod.ndarray) and type(cur) is np_mod.ndarray and not cur.dtype.hasobject:
                        res_b = False
                    elif cur.dtype.hasobject:
                        res_b = bool(_sub_ct(_iter_numpy_object_elements(cur)))
                    elif _object_has_custom_instance_attrs_or_slots(cur):
                        res_b = bool(
                            _sub_ct(av for _, av in _iter_instance_attr_items(cur, skip_nn_internal=False))
                        )
                elif _object_has_custom_instance_attrs_or_slots(cur):
                    res_b = bool(_sub_ct(av for _, av in _iter_instance_attr_items(cur, skip_nn_internal=False)))
            if _memo is not None and (res_b or not hit_cyc):
                _memo[oid] = res_b
            return res_b, hit_cyc
        finally:
            active.discard(oid)

    return _walk_ct(obj, set(_seen) if _seen is not None else set())[0]


def _meta_storage_identity_key(t: torch.Tensor) -> tuple[Any, ...] | None:
    """Return a unique storage identity key for meta tensors so shared meta views stay aliased."""
    if t.device.type != "meta":
        return None
    try:
        raw_st = t.untyped_storage()
        cdata = getattr(raw_st, "_cdata", None)
        if cdata is not None:
            return ("meta_cdata", int(cdata))
        return ("meta_id", id(raw_st))
    except Exception:
        return None


def _storage_key_from_raw(raw_st: Any, dev_s: str) -> tuple[Any, ...]:
    """Build a unique underlying-storage identity key from C++ storage `_cdata` (never merges distinct storages sharing a base address)."""
    cdata = getattr(raw_st, "_cdata", None)
    if cdata is not None:
        return ("cdata", int(cdata), dev_s)
    return ("id", id(raw_st), dev_s)


def _storage_identity_key(t: torch.Tensor) -> tuple[Any, ...] | None:
    """Return a unique underlying-storage identity key based on C++ storage identity."""
    if t.device.type == "meta":
        return None
    try:
        raw_st = t.untyped_storage()
        return _storage_key_from_raw(raw_st, str(t.device))
    except Exception:
        return None


def _storage_byte_interval(t: torch.Tensor) -> tuple[str, int, int, tuple[Any, ...]] | None:
    """Return `(device_str, ptr_start, ptr_end, st_key)` for a materialized non-empty storage."""
    if t.device.type == "meta":
        return None
    try:
        raw_st = t.untyped_storage()
        nbytes = int(raw_st.nbytes())
        ptr = int(raw_st.data_ptr())
        if nbytes <= 0 or ptr == 0:
            return None
        st_k = _storage_identity_key(t)
        if st_k is None:
            return None
        return (str(t.device), ptr, ptr + nbytes, st_k)
    except Exception:
        return None


def _numpy_byte_intervals(arr: Any) -> list[tuple[str, int, int, tuple[Any, ...]]]:
    """Return physical CPU byte intervals for a numeric `np.ndarray` and its root `.base` ndarray (if any)."""
    np_mod = sys.modules.get("numpy")
    if np_mod is None or not isinstance(arr, np_mod.ndarray):
        return []
    if arr.dtype.hasobject:
        return []
    key = ("np", id(arr))
    out: list[tuple[str, int, int, tuple[Any, ...]]] = []

    def _span_of(a: Any) -> tuple[int, int] | None:
        if a.size <= 0 or a.itemsize <= 0 or a.dtype.hasobject:
            return None
        try:
            data_info = a.__array_interface__.get("data")
            if not isinstance(data_info, tuple) or not data_info or not data_info[0]:
                return None
            base_ptr = int(data_info[0])
            lo_off = 0
            hi_off = 0
            for dim_n, st_b in zip(a.shape, a.strides):
                if dim_n > 1:
                    span = (int(dim_n) - 1) * int(st_b)
                    if span < 0:
                        lo_off += span
                    else:
                        hi_off += span
            start = base_ptr + lo_off
            end = base_ptr + hi_off + int(a.itemsize)
            if start <= 0 or end <= start:
                return None
            return (start, end)
        except Exception:
            return None

    sp = _span_of(arr)
    if sp is not None:
        out.append(("cpu", sp[0], sp[1], key))
    # Walk `.base` chain so a slice view `a[:4]` whose `.base` covers `a[4:]` still detects physical overlap with `torch.from_numpy(a[4:])` or `a[4:]`!
    cur = getattr(arr, "base", None)
    seen_b: set[int] = {id(arr)}
    while cur is not None and id(cur) not in seen_b:
        seen_b.add(id(cur))
        if isinstance(cur, np_mod.ndarray):
            bsp = _span_of(cur)
            if bsp is not None:
                out.append(("cpu", bsp[0], bsp[1], key))
            cur = getattr(cur, "base", None)
        elif torch.is_tensor(cur):
            iv_t = _storage_byte_interval(cur)
            if iv_t is not None:
                out.append((iv_t[0], iv_t[1], iv_t[2], key))
            break
        else:
            break
    return out


def _has_overlapping_distinct_storages(
    tensors_a: list[torch.Tensor],
    tensors_b: list[torch.Tensor] | None = None,
    *,
    ndarrays_a: list[Any] | None = None,
    ndarrays_b: list[Any] | None = None,
) -> bool:
    """Detect byte-range overlap between distinct tensor storages AND/OR numeric NumPy buffers (within `a` or across `a` x `b`)."""
    if tensors_b is None and ndarrays_b is None:
        by_dev: dict[str, dict[tuple[Any, ...], tuple[int, int]]] = {}
        for t in tensors_a:
            iv = _storage_byte_interval(t)
            if iv is None:
                continue
            dev_s, start, end, st_k = iv
            dmap = by_dev.setdefault(dev_s, {})
            prev = dmap.get(st_k)
            if prev is None:
                dmap[st_k] = (start, end)
            else:
                dmap[st_k] = (min(prev[0], start), max(prev[1], end))
        for arr in ndarrays_a or ():
            for dev_s, start, end, np_k in _numpy_byte_intervals(arr):
                dmap = by_dev.setdefault(dev_s, {})
                prev = dmap.get(np_k)
                if prev is None:
                    dmap[np_k] = (start, end)
                else:
                    dmap[np_k] = (min(prev[0], start), max(prev[1], end))
        for dmap in by_dev.values():
            intervals = sorted(dmap.values(), key=lambda x: (x[0], x[1]))
            for idx in range(1, len(intervals)):
                if intervals[idx][0] < intervals[idx - 1][1]:
                    return True
        return False

    by_dev_a: dict[str, list[tuple[int, int]]] = {}
    for t in tensors_a:
        iv = _storage_byte_interval(t)
        if iv is not None:
            by_dev_a.setdefault(iv[0], []).append((iv[1], iv[2]))
    for arr in ndarrays_a or ():
        for dev_s, start, end, _ in _numpy_byte_intervals(arr):
            by_dev_a.setdefault(dev_s, []).append((start, end))
    if not by_dev_a:
        return False
    for t in tensors_b or ():
        iv = _storage_byte_interval(t)
        if iv is None:
            continue
        a_ivs = by_dev_a.get(iv[0])
        if not a_ivs:
            continue
        s_b, e_b = iv[1], iv[2]
        for s_a, e_a in a_ivs:
            if s_a < e_b and s_b < e_a:
                return True
    for arr in ndarrays_b or ():
        for dev_s, s_b, e_b, _ in _numpy_byte_intervals(arr):
            a_ivs = by_dev_a.get(dev_s)
            if not a_ivs:
                continue
            for s_a, e_a in a_ivs:
                if s_a < e_b and s_b < e_a:
                    return True
    return False


def _has_meta_tensors(obj: Any, _seen: set[int] | None = None) -> bool:
    """Recursively inspect modules (statically via `__dict__` + `__slots__`), containers, defaultdict factories, bound methods, defaults, partials, attributes, and closures for `meta` tensors."""
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return False
    seen.add(oid)
    if torch.is_tensor(obj):
        return obj.device.type == "meta"
    if _is_exact_immutable_scalar(obj) or isinstance(obj, (type, types.ModuleType)):
        return False
    if isinstance(obj, nn.Module):
        for _, p in _static_named_parameters(obj, remove_duplicate=True):
            if p.device.type == "meta":
                return True
        for _, b in _static_named_buffers(obj, remove_duplicate=True):
            if b.device.type == "meta":
                return True
        for _, sub in _static_named_modules(obj, remove_duplicate=True):
            for _, v in _iter_instance_attr_items(sub, skip_nn_internal=False):
                if _has_meta_tensors(v, seen):
                    return True
        return False
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        if any(_has_meta_tensors(v, seen) for v in _static_seq_iter(obj)):
            return True
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, v in _iter_instance_attr_items(obj, skip_nn_internal=False):
                if _has_meta_tensors(v, seen):
                    return True
        return False
    if isinstance(obj, dict):
        if isinstance(obj, collections.defaultdict) and obj.default_factory is not None:
            if _has_meta_tensors(obj.default_factory, seen):
                return True
        if any(_has_meta_tensors(k, seen) or _has_meta_tensors(v, seen) for k, v in _static_dict_items(obj)):
            return True
        if type(obj) not in _EXACT_STD_DICT_CONTAINERS:
            for _, v in _iter_instance_attr_items(obj, skip_nn_internal=False):
                if _has_meta_tensors(v, seen):
                    return True
        return False
    if isinstance(obj, functools.partial):
        if (
            _has_meta_tensors(obj.func, seen)
            or _has_meta_tensors(obj.args, seen)
            or _has_meta_tensors(obj.keywords, seen)
        ):
            return True
        for _, v in _iter_instance_attr_items(obj, skip_nn_internal=False):
            if _has_meta_tensors(v, seen):
                return True
        return False
    if isinstance(obj, (types.MethodType, types.BuiltinMethodType, types.BuiltinFunctionType)):
        b_self = getattr(obj, "__self__", None)
        if b_self is not None and not isinstance(b_self, (types.ModuleType, type)):
            if _has_meta_tensors(b_self, seen):
                return True
        if isinstance(obj, types.MethodType) and _has_meta_tensors(obj.__func__, seen):
            return True
        return False
    if isinstance(obj, types.FunctionType):
        if obj.__closure__:
            for cell in obj.__closure__:
                try:
                    if _has_meta_tensors(cell.cell_contents, seen):
                        return True
                except ValueError:
                    pass
        if obj.__defaults__ and _has_meta_tensors(obj.__defaults__, seen):
            return True
        if obj.__kwdefaults__ and _has_meta_tensors(obj.__kwdefaults__, seen):
            return True
        for _, v in _iter_instance_attr_items(obj, skip_nn_internal=False):
            if _has_meta_tensors(v, seen):
                return True
        return False
    if not isinstance(obj, (type, types.ModuleType)):
        for _, v in _iter_instance_attr_items(obj, skip_nn_internal=False):
            if _has_meta_tensors(v, seen):
                return True
    return False


def _device_matches_target(leaf_dev: str, target_dev: torch.device) -> bool:
    if target_dev.type == "cpu":
        return leaf_dev in ("cpu", "cpu:0")
    if target_dev.type == "mps":
        return leaf_dev == "mps" or leaf_dev.startswith("mps:")
    return leaf_dev == str(target_dev)


def _tensor_or_base_has_grad(t: torch.Tensor) -> bool:
    """Return True if `t` or any hidden `_base` tensor carries a non-None `.grad`."""
    cur: Any = t
    seen_ids: set[int] = set()
    while cur is not None and torch.is_tensor(cur):
        cid = id(cur)
        if cid in seen_ids:
            break
        seen_ids.add(cid)
        if cur.grad is not None:
            return True
        cur = cur._base
    return False
