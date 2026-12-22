"""Build storage and Python object topology signatures across a module tree."""

from __future__ import annotations

import collections
import functools
import sys
import types
from typing import Any

import torch
import torch.nn as nn

from proofline.experiments.measurement.copy_policy import (
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
    _is_exact_immutable_scalar,
    _serialize_np_dtype_metadata_safe,
)
from proofline.experiments.measurement.freeze import (
    _numpy_storage_and_offset,
)
from proofline.experiments.measurement.inspection import (
    _iter_instance_attr_items,
    _iter_numpy_object_elements,
    _static_dict_items,
    _static_module_registry,
    _static_named_modules,
    _static_seq_iter,
)
from proofline.experiments.measurement.reachability import (
    _canonical_set_member_sort_key,
)
from proofline.experiments.measurement.snapshots import (
    _ndarray_content_sha256,
)
from proofline.experiments.measurement.storage import (
    _meta_storage_identity_key,
    _storage_identity_key,
)


def _collect_module_alias_topology(
    mod: nn.Module,
    *,
    norm_float_dtype: str | None = None,
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    """Record full `(obj_alias_id, storage_alias_id, shape, stride, offset, is_conj, is_neg[, dtype])` topology across ALL registered parameters, buffers, AND reachable non-registered tensors with order-independent set/frozenset handling."""
    seen_obj: dict[int, int] = {}
    seen_st: dict[tuple[Any, ...], int] = {}
    seen_base: dict[int, int] = {}
    seen_np_obj: dict[int, int] = {}
    seen_np_root: dict[tuple[Any, ...], int] = {}
    np_mod_t = sys.modules.get("numpy")

    def _nd_desc(arr: Any) -> tuple[Any, ...]:
        nid = id(arr)
        if nid not in seen_np_obj:
            seen_np_obj[nid] = len(seen_np_obj)
        st_k_n, base_k_n, rel_off_n, _ = _numpy_storage_and_offset(arr, nid)
        if base_k_n not in seen_np_root:
            seen_np_root[base_k_n] = len(seen_np_root)
        if np_mod_t is not None and (not arr.dtype.hasobject):
            try:
                nd_sha = _ndarray_content_sha256(arr, np_mod_t)[:16]
            except Exception:
                nd_sha = repr(arr)
        else:
            nd_sha = "object_or_no_np"
        return (
            seen_np_obj[nid],
            seen_np_root[base_k_n],
            tuple(int(d) for d in arr.shape),
            tuple(int(s) for s in arr.strides),
            int(rel_off_n),
            bool(arr.flags.writeable),
            bool(arr.flags.aligned),
            bool(arr.flags.c_contiguous),
            bool(arr.flags.f_contiguous),
            bool(arr.base is not None),
            str(arr.dtype),
            _serialize_np_dtype_metadata_safe(arr.dtype),
            nd_sha,
        )

    def _desc(t: torch.Tensor) -> tuple[Any, ...]:
        oid = id(t)
        if oid not in seen_obj:
            seen_obj[oid] = len(seen_obj)
        st_k = _storage_identity_key(t) if t.device.type != "meta" else _meta_storage_identity_key(t)
        if st_k is not None:
            if st_k not in seen_st:
                seen_st[st_k] = len(seen_st)
            st_i = seen_st[st_k]
        else:
            st_i = seen_obj[oid]
        base_root = t._base if t._base is not None else t
        bid = id(base_root)
        if bid not in seen_base:
            seen_base[bid] = len(seen_base)
        try:
            eb_t = max(1, int(t.element_size()))
            raw_nb = int(t.untyped_storage().nbytes())
            st_cap: Any = (raw_nb // eb_t) if t.is_floating_point() else (raw_nb // eb_t, raw_nb % eb_t)
        except Exception:
            st_cap = None
        if t._base is not None:
            ob = t._base
            try:
                eb_ob = max(1, int(ob.element_size()))
                ob_raw_nb = int(ob.untyped_storage().nbytes())
                ob_cap: Any = (
                    (ob_raw_nb // eb_ob) if ob.is_floating_point() else (ob_raw_nb // eb_ob, ob_raw_nb % eb_ob)
                )
            except Exception:
                ob_cap = None
            if norm_float_dtype is not None:
                ob_dt = norm_float_dtype if ob.is_floating_point() else str(ob.dtype)
            else:
                ob_dt = "__float__" if ob.is_floating_point() else str(ob.dtype)
            ob_is_strided = ob.layout == torch.strided
            base_meta: tuple[Any, ...] = (
                tuple(ob.shape),
                tuple(ob.stride()) if ob_is_strided else (str(ob.layout),),
                int(ob.storage_offset()) if ob_is_strided else None,
                ob_dt,
                ob_cap,
                bool(type(ob) is nn.Parameter),
                bool(ob.requires_grad),
                bool(ob.is_conj()),
                bool(ob.is_neg()),
            )
        else:
            base_meta = ()
        t_is_strided = t.layout == torch.strided
        base_d: tuple[Any, ...] = (
            seen_obj[oid],
            st_i,
            bool(t._base is not None),
            seen_base[bid],
            tuple(t.shape),
            tuple(t.stride()) if t_is_strided else (str(t.layout),),
            int(t.storage_offset()) if t_is_strided else None,
            bool(type(t) is nn.Parameter),
            bool(t.requires_grad),
            bool(t.is_conj()),
            bool(t.is_neg()),
            st_cap,
            base_meta,
        )
        if norm_float_dtype is not None:
            dt_n = norm_float_dtype if t.is_floating_point() else str(t.dtype)
            return (*base_d, dt_n)
        return base_d

    # Strictly O(V + E) unique-module DAG traversal recording ALL registered child edges, params, and buffers.
    seen_mod_alias: dict[int, int] = {}

    def _mod_aid(m_obj: nn.Module) -> int:
        mid_m = id(m_obj)
        if mid_m not in seen_mod_alias:
            seen_mod_alias[mid_m] = len(seen_mod_alias)
        return seen_mod_alias[mid_m]

    reg_mods_unique: list[nn.Module] = []
    reg_mod_ids: set[int] = set()
    for _, subm in _static_named_modules(mod, remove_duplicate=True):
        mid = id(subm)
        reg_mod_ids.add(mid)
        _mod_aid(subm)
        reg_mods_unique.append(subm)

    p_top: list[tuple[Any, ...]] = []
    b_top: list[tuple[Any, ...]] = []
    extra_top: list[tuple[Any, ...]] = []
    for subm in reg_mods_unique:
        m_aid = _mod_aid(subm)
        child_edges = tuple(
            (str(cname), (_mod_aid(cmod) if isinstance(cmod, nn.Module) else None))
            for cname, cmod in _static_dict_items(_static_module_registry(subm, "_modules"))
            if isinstance(cmod, nn.Module) or cmod is None
        )
        extra_top.append((("reg_mod_edges", m_aid), type(subm).__module__, type(subm).__qualname__, child_edges))
        for pnm, p in _static_dict_items(_static_module_registry(subm, "_parameters")):
            if p is not None and torch.is_tensor(p):
                p_top.append(((m_aid, str(pnm)), *_desc(p)))
            elif p is None:
                p_top.append(((m_aid, str(pnm)), None))
        for bnm, b in _static_dict_items(_static_module_registry(subm, "_buffers")):
            if b is not None and torch.is_tensor(b):
                b_top.append(((m_aid, str(bnm)), *_desc(b)))
            elif b is None:
                b_top.append(((m_aid, str(bnm)), None))

    walk_seen: set[int] = set()
    deferred_sets: list[tuple[Any, tuple[Any, ...]]] = []

    def _walk_extra(val: Any, path: tuple[Any, ...]) -> None:
        if torch.is_tensor(val):
            extra_top.append((path, *_desc(val)))
            return
        if _is_exact_immutable_scalar(val) or isinstance(val, (type, types.ModuleType)):
            return
        if np_mod_t is not None and isinstance(val, np_mod_t.ndarray):
            extra_top.append(((*path, "np_arr"), type(val).__module__, type(val).__qualname__, _nd_desc(val)))
            if val.dtype.hasobject:
                for idx_e, el_o in enumerate(_iter_numpy_object_elements(val)):
                    _walk_extra(el_o, (*path, "np_obj", idx_e))
            return
        vid = id(val)
        # Always record EVERY submodule reference edge + alias ID BEFORE deduplicating recursion.
        if isinstance(val, nn.Module):
            v_aid = _mod_aid(val)
            extra_top.append(((*path, "mod_ref"), v_aid, type(val).__module__, type(val).__qualname__))
            if vid in walk_seen or vid in reg_mod_ids:
                return
            for _, ssub in _static_named_modules(val, remove_duplicate=True):
                sid = id(ssub)
                s_aid = _mod_aid(ssub)
                if sid in walk_seen or sid in reg_mod_ids:
                    continue
                walk_seen.add(sid)
                s_child_edges = tuple(
                    (str(cname), (_mod_aid(cmod) if isinstance(cmod, nn.Module) else None))
                    for cname, cmod in _static_dict_items(_static_module_registry(ssub, "_modules"))
                    if isinstance(cmod, nn.Module) or cmod is None
                )
                extra_top.append(
                    (
                        (*path, "unreg_mod_edges", s_aid),
                        type(ssub).__module__,
                        type(ssub).__qualname__,
                        s_child_edges,
                    )
                )
                for pnm, p in _static_dict_items(_static_module_registry(ssub, "_parameters")):
                    if p is not None and torch.is_tensor(p):
                        extra_top.append(((*path, "unreg_param", s_aid, str(pnm)), *_desc(p)))
                    elif p is None:
                        extra_top.append(((*path, "unreg_param", s_aid, str(pnm)), None))
                for bnm, b in _static_dict_items(_static_module_registry(ssub, "_buffers")):
                    if b is not None and torch.is_tensor(b):
                        extra_top.append(((*path, "unreg_buf", s_aid, str(bnm)), *_desc(b)))
                    elif b is None:
                        extra_top.append(((*path, "unreg_buf", s_aid, str(bnm)), None))
                for ak, av in sorted(
                    _iter_instance_attr_items(ssub, skip_nn_internal=True), key=lambda kv: str(kv[0])
                ):
                    _walk_extra(av, (*path, "unreg_mod", s_aid, str(ak)))
            return
        if vid in walk_seen:
            return
        walk_seen.add(vid)
        if isinstance(val, (tuple, list, collections.deque)):
            for idx, it in enumerate(_static_seq_iter(val)):
                _walk_extra(it, (*path, idx))
            if type(val) not in _EXACT_STD_SEQ_CONTAINERS:
                for ak, av in sorted(
                    _iter_instance_attr_items(val, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    _walk_extra(av, (*path, "attr", str(ak)))
            return
        if isinstance(val, (set, frozenset)):
            deferred_sets.append((val, path))
            if type(val) not in _EXACT_STD_SEQ_CONTAINERS:
                for ak, av in sorted(
                    _iter_instance_attr_items(val, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    _walk_extra(av, (*path, "attr", str(ak)))
            return
        if isinstance(val, dict):
            if isinstance(val, collections.defaultdict) and val.default_factory is not None:
                _walk_extra(val.default_factory, (*path, "default_factory"))
            for idx, (dk_i, dv_i) in enumerate(_static_dict_items(val)):
                _walk_extra(dk_i, (*path, "k", idx))
                _walk_extra(dv_i, (*path, "v", idx))
            if type(val) not in _EXACT_STD_DICT_CONTAINERS:
                for ak, av in sorted(
                    _iter_instance_attr_items(val, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    _walk_extra(av, (*path, "attr", str(ak)))
            return
        if isinstance(val, functools.partial):
            _walk_extra(val.func, (*path, "partial_func"))
            _walk_extra(val.args, (*path, "partial_args"))
            _walk_extra(val.keywords, (*path, "partial_kw"))
            for ak, av in sorted(_iter_instance_attr_items(val, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                _walk_extra(av, (*path, "attr", str(ak)))
            return
        if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodType)):
            b_self = getattr(val, "__self__", None)
            if b_self is not None and not isinstance(b_self, (types.ModuleType, type)):
                _walk_extra(b_self, (*path, "bound_self"))
            if isinstance(val, types.MethodType):
                _walk_extra(val.__func__, (*path, "method_func"))
            return
        if isinstance(val, types.FunctionType):
            if val.__closure__:
                for idx, cell in enumerate(val.__closure__):
                    try:
                        _walk_extra(cell.cell_contents, (*path, "closure", idx))
                    except ValueError:
                        pass
            if val.__defaults__:
                _walk_extra(val.__defaults__, (*path, "defaults"))
            if val.__kwdefaults__:
                _walk_extra(val.__kwdefaults__, (*path, "kwdefaults"))
            for ak, av in sorted(_iter_instance_attr_items(val, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                _walk_extra(av, (*path, "attr", str(ak)))
            return
        for ak, av in sorted(_iter_instance_attr_items(val, skip_nn_internal=False), key=lambda kv: str(kv[0])):
            _walk_extra(av, (*path, "attr", str(ak)))

    for subm in reg_mods_unique:
        m_aid = _mod_aid(subm)
        for ak, av in sorted(_iter_instance_attr_items(subm, skip_nn_internal=True), key=lambda kv: str(kv[0])):
            _walk_extra(av, (f"m#{m_aid}", str(ak)))

    # Process deferred unordered set/frozenset containers AFTER all deterministic paths so external aliases & cross-set memberships sort canonically
    if deferred_sets:
        obj_set_mem: dict[int, list[int]] = {}
        st_set_mem: dict[tuple[Any, ...], list[int]] = {}
        for s_idx, (s_val, _) in enumerate(deferred_sets):
            for it in _static_seq_iter(s_val):
                if torch.is_tensor(it):
                    obj_set_mem.setdefault(id(it), []).append(s_idx)
                    stk_m = (
                        _storage_identity_key(it) if it.device.type != "meta" else _meta_storage_identity_key(it)
                    )
                    if stk_m is not None:
                        st_set_mem.setdefault(stk_m, []).append(s_idx)
        for s_idx, (s_val, path) in enumerate(deferred_sets):
            t_items = [it for it in _static_seq_iter(s_val) if torch.is_tensor(it)]

            def _set_t_sort_key(t: torch.Tensor) -> tuple[Any, ...]:
                tid = id(t)
                stk_m = _storage_identity_key(t) if t.device.type != "meta" else _meta_storage_identity_key(t)
                dt_k = (
                    (norm_float_dtype if t.is_floating_point() else str(t.dtype))
                    if norm_float_dtype is not None
                    else str(t.dtype)
                )
                return (
                    0 if tid in seen_obj else 1,
                    seen_obj.get(tid, -1),
                    0 if (stk_m is not None and stk_m in seen_st) else 1,
                    seen_st.get(stk_m, -1) if stk_m is not None else -1,
                    tuple(obj_set_mem.get(tid, ())),
                    tuple(st_set_mem.get(stk_m, ())) if stk_m is not None else (),
                    tuple(t.shape),
                    tuple(t.stride()),
                    int(t.storage_offset()),
                    bool(t.is_conj()),
                    bool(t.is_neg()),
                    dt_k,
                )

            t_items.sort(key=_set_t_sort_key)
            for idx_t, t_it in enumerate(t_items):
                extra_top.append(((*path, "set_t", idx_t), *_desc(t_it)))
            non_t_items = [it for it in _static_seq_iter(s_val) if not torch.is_tensor(it)]
            non_t_items.sort(key=lambda x: _canonical_set_member_sort_key(x, norm_float_dtype=norm_float_dtype))
            for idx_nt, it in enumerate(non_t_items):
                _walk_extra(it, (*path, "set_item", idx_nt))

    return p_top, b_top, extra_top


def _has_dangling_tensor_alias(
    val: Any,
    replaced_ids: set[int],
    replaced_st_keys: set[tuple[Any, ...]],
    _seen: set[int] | None = None,
) -> bool:
    """Detect non-registered attributes holding dangling references or storage views to replaced tensors."""
    seen = _seen if _seen is not None else set()
    oid = id(val)
    if oid in seen:
        return False
    seen.add(oid)
    if torch.is_tensor(val):
        if oid in replaced_ids:
            return True
        st_k = _storage_identity_key(val)
        if st_k is not None and st_k in replaced_st_keys:
            return True
        return False
    if _is_exact_immutable_scalar(val) or isinstance(val, (type, types.ModuleType, nn.Module)):
        return False
    if isinstance(val, (tuple, list, set, frozenset, collections.deque)):
        if any(_has_dangling_tensor_alias(v, replaced_ids, replaced_st_keys, seen) for v in _static_seq_iter(val)):
            return True
        if type(val) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                if _has_dangling_tensor_alias(av, replaced_ids, replaced_st_keys, seen):
                    return True
        return False
    if isinstance(val, dict):
        if isinstance(val, collections.defaultdict) and val.default_factory is not None:
            if _has_dangling_tensor_alias(val.default_factory, replaced_ids, replaced_st_keys, seen):
                return True
        if any(
            _has_dangling_tensor_alias(k, replaced_ids, replaced_st_keys, seen)
            or _has_dangling_tensor_alias(v, replaced_ids, replaced_st_keys, seen)
            for k, v in _static_dict_items(val)
        ):
            return True
        if type(val) not in _EXACT_STD_DICT_CONTAINERS:
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                if _has_dangling_tensor_alias(av, replaced_ids, replaced_st_keys, seen):
                    return True
        return False
    if isinstance(val, functools.partial):
        if (
            _has_dangling_tensor_alias(val.func, replaced_ids, replaced_st_keys, seen)
            or _has_dangling_tensor_alias(val.args, replaced_ids, replaced_st_keys, seen)
            or _has_dangling_tensor_alias(val.keywords, replaced_ids, replaced_st_keys, seen)
        ):
            return True
        for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
            if _has_dangling_tensor_alias(av, replaced_ids, replaced_st_keys, seen):
                return True
        return False
    if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodType)):
        b_self = getattr(val, "__self__", None)
        if b_self is not None and not isinstance(b_self, (types.ModuleType, type)):
            if _has_dangling_tensor_alias(b_self, replaced_ids, replaced_st_keys, seen):
                return True
        if isinstance(val, types.MethodType) and _has_dangling_tensor_alias(
            val.__func__, replaced_ids, replaced_st_keys, seen
        ):
            return True
        return False
    if isinstance(val, types.FunctionType):
        if val.__closure__:
            for cell in val.__closure__:
                try:
                    if _has_dangling_tensor_alias(cell.cell_contents, replaced_ids, replaced_st_keys, seen):
                        return True
                except ValueError:
                    pass
        if val.__defaults__ and _has_dangling_tensor_alias(val.__defaults__, replaced_ids, replaced_st_keys, seen):
            return True
        if val.__kwdefaults__ and _has_dangling_tensor_alias(
            val.__kwdefaults__, replaced_ids, replaced_st_keys, seen
        ):
            return True
    for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
        if _has_dangling_tensor_alias(av, replaced_ids, replaced_st_keys, seen):
            return True
    return False
