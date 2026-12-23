"""Fingerprint materialized storage and persistent or reachable module buffers."""

from __future__ import annotations

import array
import collections
import functools
import hashlib
import sys
import types
from typing import Any, Mapping

import torch
import torch.nn as nn

from proofline.experiments.optimization.annotations import fingerprint_annotations
from proofline.experiments.optimization.identity import (
    _CLASS_META_SKIP_KEYS,
    _DYN_GLOB_ATTRS,
    _DYN_GLOB_FUNCS,
    _DYN_MOD_ATTR_FUNCS,
    _GLOBS_META_SKIP_KEYS,
    _NN_HOOK_DICT_KEYS,
    _NN_INTERNAL_DICT_KEYS,
    _collect_code_global_and_attr_names,
    _collect_code_import_names,
    _collect_code_str_consts,
    _is_framework_module_name,
)
from proofline.experiments.optimization.store import SessionStore


def _hash_dense_tensor_bytes(h: Any, dt: torch.Tensor) -> None:
    dt_c = dt.detach().cpu().contiguous()
    if dt_c.numel() > 0:
        h.update(hashlib.sha256(dt_c.reshape(-1).view(torch.uint8).numpy().tobytes()).digest())


def _hash_materialized_tensor_bytes(
    h: Any,
    t: torch.Tensor,
    label: str,
    storage_ids: dict[tuple[int, int, str], int] | None = None,
) -> bool:
    """Hash exact tensor contents, layout, strides, offset, device, and storage aliasing; returns False iff on meta device."""
    if t.device.type == "meta":
        return False
    layout = t.layout
    dev_s = str(t.device)
    h.update(f"{tuple(t.shape)}:{t.dtype}:{layout}:{dev_s}:rg={int(bool(t.requires_grad))}:".encode("utf-8"))
    try:
        if layout == torch.strided:
            h.update(f"st={tuple(t.stride())}:off={int(t.storage_offset())}:c={int(t.is_contiguous())}:".encode("utf-8"))
            if storage_ids is not None:
                try:
                    us = t.untyped_storage()
                    if us.nbytes() > 0:
                        skey = (int(us.data_ptr()), int(us.nbytes()), dev_s)
                        sord = storage_ids.setdefault(skey, len(storage_ids))
                        h.update(f"S{sord}:".encode("utf-8"))
                except Exception:
                    pass
        raw_t = t.detach().cpu()
        if layout == torch.sparse_coo or raw_t.is_sparse:
            co = raw_t.coalesce()
            h.update(b"SP_COO:")
            _hash_dense_tensor_bytes(h, co.indices())
            _hash_dense_tensor_bytes(h, co.values())
        elif layout in (
            getattr(torch, "sparse_csr", None),
            getattr(torch, "sparse_bsr", None),
        ):
            h.update(b"SP_CSR:")
            _hash_dense_tensor_bytes(h, raw_t.crow_indices())
            _hash_dense_tensor_bytes(h, raw_t.col_indices())
            _hash_dense_tensor_bytes(h, raw_t.values())
        elif layout in (
            getattr(torch, "sparse_csc", None),
            getattr(torch, "sparse_bsc", None),
        ):
            h.update(b"SP_CSC:")
            _hash_dense_tensor_bytes(h, raw_t.ccol_indices())
            _hash_dense_tensor_bytes(h, raw_t.row_indices())
            _hash_dense_tensor_bytes(h, raw_t.values())
        elif raw_t.is_quantized:
            h.update(b"QT:")
            _hash_dense_tensor_bytes(h, raw_t.int_repr())
            try:
                h.update(f"qs={raw_t.q_scale()!r}:qz={raw_t.q_zero_point()!r}".encode("utf-8"))
            except Exception:
                h.update(
                    f"qpc={raw_t.q_per_channel_scales().tolist()!r}:{raw_t.q_per_channel_zero_points().tolist()!r}:ax={int(raw_t.q_per_channel_axis())}".encode("utf-8")
                )
        else:
            _hash_dense_tensor_bytes(h, raw_t)
    except Exception as exc:
        raise ValueError(f"Cannot authenticate materialized tensor {label!r}: {type(exc).__name__}: {exc}") from exc
    return True


def _compute_module_buffer_digest(model: nn.Module) -> str | None:
    """Exact value+layout+aliasing digest of ALL materialized registered buffers and reachable unregistered tensors/Parameters/function-global tensors.

    Returns None ONLY when at least one buffer or reachable tensor/Parameter is on the `meta` device.
    Raises ValueError if a materialized tensor cannot be serialized for authentication.
    """
    h = hashlib.sha256()
    any_buf = False
    seen_containers: set[int] = set()
    seen_fns: set[int] = set()
    storage_ids: dict[tuple[int, int, str], int] = {}
    mod_idx_map_b: dict[int, int] = {id(model): 0}
    mod_queue: list[tuple[str, nn.Module]] = [("", model)]

    def _walk_unreg_tensors(root_prefix: str, root_val: Any) -> bool:
        nonlocal any_buf
        stack: list[tuple[str, Any]] = [(root_prefix, root_val)]
        while stack:
            prefix, val = stack.pop()
            if val is None or isinstance(val, (bool, int, float, complex, str, bytes)):
                continue
            def _push_sub_meta_b(pfx_s: str, obj_s: Any) -> None:
                cls_sb = type(obj_s)
                if not _is_framework_module_name(str(getattr(cls_sb, "__module__", "") or "")):
                    stack.append((f"{pfx_s}.__class__", cls_sb))
                try:
                    sd_b = object.__getattribute__(obj_s, "__dict__")
                except AttributeError:
                    sd_b = None
                if isinstance(sd_b, dict) and sd_b:
                    for dok_b in sorted(sd_b.keys()):
                        stack.append((f"{pfx_s}.{dok_b}", sd_b[dok_b]))
                try:
                    mro_sb = type.__getattribute__(cls_sb, "__mro__")
                except Exception:
                    mro_sb = ()
                for mro_cb in mro_sb:
                    if _is_framework_module_name(str(getattr(mro_cb, "__module__", "") or "")):
                        continue
                    try:
                        mro_cdb = object.__getattribute__(mro_cb, "__dict__")
                    except Exception:
                        continue
                    slots_sb = mro_cdb.get("__slots__", ())
                    if isinstance(slots_sb, str):
                        slots_sb = (slots_sb,)
                    for sn_b in slots_sb:
                        if sn_b in ("__dict__", "__weakref__"):
                            continue
                        desc_b = mro_cdb.get(sn_b)
                        if isinstance(desc_b, types.MemberDescriptorType):
                            try:
                                sv_b = desc_b.__get__(obj_s, cls_sb)
                            except AttributeError:
                                continue
                            stack.append((f"{pfx_s}.__slot__.{sn_b}", sv_b))

            if isinstance(val, bytearray):
                any_buf = True
                h.update(f"BA:{prefix}:{len(val)}:".encode("utf-8", errors="replace"))
                h.update(bytes(val))
                h.update(b"\n")
                if type(val) is not bytearray and id(val) not in seen_containers:
                    seen_containers.add(id(val))
                    _push_sub_meta_b(prefix, val)
                continue
            if isinstance(val, memoryview):
                any_buf = True
                h.update(f"MV:{prefix}:{val.format}:{val.shape}:{val.strides}:".encode("utf-8", errors="replace"))
                try:
                    h.update(val.tobytes())
                except Exception:
                    h.update(b"<released>")
                h.update(b"\n")
                continue
            if isinstance(val, array.array):
                any_buf = True
                h.update(f"ARR:{prefix}:{val.typecode}:{len(val)}:".encode("utf-8", errors="replace"))
                h.update(val.tobytes())
                h.update(b"\n")
                if type(val) is not array.array and id(val) not in seen_containers:
                    seen_containers.add(id(val))
                    _push_sub_meta_b(prefix, val)
                continue
            np_mod_b = sys.modules.get("numpy")
            if np_mod_b is not None and isinstance(val, np_mod_b.ndarray):
                any_buf = True
                h.update(f"NPA:{prefix}:{val.shape}:{val.dtype}:{val.strides}:".encode("utf-8", errors="replace"))
                if val.dtype.hasobject:
                    vid_np = id(val)
                    if vid_np not in seen_containers:
                        seen_containers.add(vid_np)
                        if type(val) is not np_mod_b.ndarray:
                            _push_sub_meta_b(prefix, val)
                        for idx_np, el_np in reversed(list(enumerate(val.flat))):
                            stack.append((f"{prefix}[{idx_np}]", el_np))
                else:
                    h.update(np_mod_b.ascontiguousarray(val).tobytes())
                    if type(val) is not np_mod_b.ndarray and id(val) not in seen_containers:
                        seen_containers.add(id(val))
                        _push_sub_meta_b(prefix, val)
                h.update(b"\n")
                continue
            if isinstance(val, nn.Module):
                mid_u = id(val)
                if mid_u not in mod_idx_map_b:
                    mod_idx_map_b[mid_u] = len(mod_queue)
                    mod_queue.append((prefix, val))
                continue
            if torch.is_tensor(val):
                any_buf = True
                tag = "UP" if isinstance(val, nn.Parameter) else "UT"
                h.update(f"{tag}:{prefix}:".encode("utf-8", errors="replace"))
                if not _hash_materialized_tensor_bytes(h, val, prefix, storage_ids=storage_ids):
                    return False
                h.update(b"\n")
                if type(val) not in (torch.Tensor, nn.Parameter) and id(val) not in seen_containers:
                    seen_containers.add(id(val))
                    _push_sub_meta_b(prefix, val)
                continue
            if isinstance(val, (classmethod, staticmethod)):
                dtag_b = "CM" if isinstance(val, classmethod) else "SM"
                stack.append((f"{prefix}.{dtag_b}", val.__func__))
                continue
            if isinstance(val, property):
                for pk, pf in (("fdel", val.fdel), ("fset", val.fset), ("fget", val.fget)):
                    if pf is not None:
                        stack.append((f"{prefix}.{pk}", pf))
                continue
            if isinstance(val, functools.cached_property):
                stack.append((f"{prefix}.func", val.func))
                continue
            if isinstance(val, functools.partial):
                vid_p = id(val)
                if vid_p in seen_containers:
                    continue
                seen_containers.add(vid_p)
                if type(val) is not functools.partial:
                    try:
                        p_dict_b = object.__getattribute__(val, "__dict__")
                    except AttributeError:
                        p_dict_b = None
                    if isinstance(p_dict_b, dict) and p_dict_b:
                        for pk_b in sorted(p_dict_b.keys(), reverse=True):
                            stack.append((f"{prefix}.{pk_b}", p_dict_b[pk_b]))
                if val.keywords:
                    stack.append((f"{prefix}.keywords", val.keywords))
                if val.args:
                    stack.append((f"{prefix}.args", val.args))
                stack.append((f"{prefix}.func", val.func))
                continue
            if isinstance(val, types.MethodType):
                stack.append((f"{prefix}.__func__", val.__func__))
                b_s = getattr(val, "__self__", None)
                if b_s is not None and not isinstance(b_s, types.ModuleType):
                    stack.append((f"{prefix}.__self__", b_s))
                continue
            if isinstance(val, types.FunctionType):
                fn_mod = str(getattr(val, "__module__", "") or "")
                if _is_framework_module_name(fn_mod):
                    continue
                fid = id(val)
                if fid in seen_fns:
                    continue
                seen_fns.add(fid)
                globs = getattr(val, "__globals__", None)
                if isinstance(globs, dict):
                    g_names_set, attr_names_set = _collect_code_global_and_attr_names(val.__code__)
                    imp_names_set_b = _collect_code_import_names(val.__code__)
                    has_dyn_glob = bool((g_names_set & _DYN_GLOB_FUNCS) or (attr_names_set & _DYN_GLOB_ATTRS))
                    has_dyn_mod_attr = bool((g_names_set & _DYN_MOD_ATTR_FUNCS) or ("__dict__" in attr_names_set))
                    extra_sys_b: list[tuple[str, types.ModuleType]] = []
                    if (
                        "modules" in attr_names_set
                        or "__import__" in g_names_set
                        or "import_module" in g_names_set
                        or "import_module" in attr_names_set
                    ):
                        for sc in sorted(_collect_code_str_consts(val.__code__)):
                            for sc_cand in (sc, sc.split(".", 1)[0]) if "." in sc else (sc,):
                                sm_b = sys.modules.get(sc_cand)
                                if isinstance(sm_b, types.ModuleType) and not _is_framework_module_name(sc_cand):
                                    extra_sys_b.append((sc_cand, sm_b))
                    fn_pkg_b = str(globs.get("__package__") or "").strip()
                    seen_imp_b: set[int] = set()
                    for imp_nb in sorted(imp_names_set_b):
                        cands_b = [imp_nb]
                        if "." in imp_nb:
                            cands_b.append(imp_nb.split(".", 1)[0])
                        if fn_pkg_b:
                            cands_b.append(f"{fn_pkg_b}.{imp_nb}")
                        for cmnb in cands_b:
                            sm_ib = sys.modules.get(cmnb)
                            if isinstance(sm_ib, types.ModuleType) and not _is_framework_module_name(cmnb) and id(sm_ib) not in seen_imp_b:
                                seen_imp_b.add(id(sm_ib))
                                extra_sys_b.append((cmnb, sm_ib))
                    if extra_sys_b:
                        sm_leaves_b: list[tuple[str, Any]] = []
                        seen_sm_walk_b: set[int] = set()
                        sm_work_b = list(extra_sys_b)
                        while sm_work_b:
                            smp_b, cur_smb = sm_work_b.pop(0)
                            cur_smnb = str(getattr(cur_smb, "__name__", "") or "")
                            if id(cur_smb) in seen_sm_walk_b or _is_framework_module_name(cur_smnb):
                                continue
                            seen_sm_walk_b.add(id(cur_smb))
                            sm_bd = getattr(cur_smb, "__dict__", None)
                            if isinstance(sm_bd, dict):
                                for sm_k in sorted(k for k in sm_bd.keys() if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS and k not in _CLASS_META_SKIP_KEYS):
                                    sm_v = sm_bd[sm_k]
                                    if isinstance(sm_v, SessionStore):
                                        continue
                                    if isinstance(sm_v, types.ModuleType):
                                        if not _is_framework_module_name(str(getattr(sm_v, "__name__", "") or "")):
                                            sm_work_b.append((f"{smp_b}.{sm_k}", sm_v))
                                        continue
                                    sm_leaves_b.append((f"{prefix}.GSM({smp_b}.{sm_k})", sm_v))
                        for lf_b in reversed(sm_leaves_b):
                            stack.append(lf_b)
                    target_gnames_b = (
                        sorted((k for k in globs.keys() if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS), reverse=True)
                        if has_dyn_glob
                        else sorted(g_names_set, reverse=True)
                    )
                    for gname in target_gnames_b:
                        if gname not in globs:
                            continue
                        gv = globs[gname]
                        if has_dyn_glob and (
                            isinstance(gv, SessionStore)
                            or (isinstance(gv, types.ModuleType) and _is_framework_module_name(str(getattr(gv, "__name__", "") or "")))
                            or (isinstance(gv, (types.FunctionType, type)) and _is_framework_module_name(str(getattr(gv, "__module__", "") or "")))
                        ):
                            continue
                        if isinstance(gv, types.ModuleType):
                            mod_work_b: list[tuple[str, types.ModuleType]] = [(gname, gv)]
                            seen_mod_b: set[int] = set()
                            mod_leaves_b: list[tuple[str, Any]] = []
                            while mod_work_b:
                                mp_b, cur_mb = mod_work_b.pop(0)
                                g_mname = str(getattr(cur_mb, "__name__", "") or "")
                                mid_mb = id(cur_mb)
                                if mid_mb in seen_mod_b or _is_framework_module_name(g_mname):
                                    continue
                                seen_mod_b.add(mid_mb)
                                md = getattr(cur_mb, "__dict__", None)
                                if isinstance(md, dict):
                                    iter_anames_b = (
                                        sorted(k for k in md.keys() if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS and k not in _CLASS_META_SKIP_KEYS)
                                        if (has_dyn_glob or has_dyn_mod_attr)
                                        else sorted(attr_names_set)
                                    )
                                    for aname in iter_anames_b:
                                        if aname in md and aname not in _CLASS_META_SKIP_KEYS:
                                            av_mb = md[aname]
                                            if isinstance(av_mb, SessionStore):
                                                continue
                                            if isinstance(av_mb, types.ModuleType):
                                                mod_work_b.append((f"{mp_b}.{aname}", av_mb))
                                            else:
                                                mod_leaves_b.append((f"{prefix}.GMA({mp_b}.{aname})", av_mb))
                            for leaf_b in reversed(mod_leaves_b):
                                stack.append(leaf_b)
                        else:
                            stack.append((f"{prefix}.G({gname})", gv))
                if val.__kwdefaults__ is not None:
                    stack.append((f"{prefix}.__kwdefaults__", val.__kwdefaults__))
                if val.__defaults__ is not None:
                    stack.append((f"{prefix}.__defaults__", val.__defaults__))
                fn_db = getattr(val, "__dict__", None)
                if isinstance(fn_db, dict) and fn_db:
                    stack.append((f"{prefix}.__dict__", fn_db))
                fn_annb: dict[str, object] | None = fingerprint_annotations(val)
                if fn_annb is None:
                    # Use the same deferred branch as the code fingerprint. A
                    # resolver can close over tensors even before evaluation.
                    stack.append((f"{prefix}.__annotate__", getattr(val, "__annotate__", None)))
                elif fn_annb:
                    stack.append((f"{prefix}.__annotations__", fn_annb))
                if val.__closure__:
                    for cname, cell in reversed(list(zip(val.__code__.co_freevars, val.__closure__))):
                        try:
                            cv = cell.cell_contents
                        except ValueError:
                            continue
                        stack.append((f"{prefix}.CL({cname})", cv))
                continue
            if isinstance(val, types.ModuleType):
                mname_b = str(getattr(val, "__name__", "") or "")
                if _is_framework_module_name(mname_b):
                    continue
                vid_mb = id(val)
                if vid_mb in seen_containers:
                    continue
                seen_containers.add(vid_mb)
                try:
                    md_b = object.__getattribute__(val, "__dict__")
                except Exception:
                    md_b = None
                if isinstance(md_b, Mapping):
                    mod_children_b: list[tuple[str, Any]] = []
                    for mk_b in sorted(
                        k
                        for k in md_b.keys()
                        if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS and k not in _CLASS_META_SKIP_KEYS
                    ):
                        mv_b = md_b[mk_b]
                        if isinstance(mv_b, SessionStore):
                            continue
                        mod_children_b.append((f"{prefix}.MOD({mname_b}.{mk_b})", mv_b))
                    for ch_mb in reversed(mod_children_b):
                        stack.append(ch_mb)
                continue
            if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodWrapperType)):
                b_self_b = getattr(val, "__self__", None)
                if b_self_b is not None and not isinstance(b_self_b, types.ModuleType):
                    stack.append((f"{prefix}.__self__", b_self_b))
                continue
            if isinstance(val, type):
                if (
                    val is object
                    or val is nn.Module
                    or _is_framework_module_name(str(getattr(val, "__module__", "") or ""))
                ):
                    continue
                vid = id(val)
                if vid in seen_containers:
                    continue
                seen_containers.add(vid)
                skip_cls_k = {
                    "__module__",
                    "__doc__",
                    "__firstlineno__",
                    "__qualname__",
                    "__annotations__",
                    "__dict__",
                    "__weakref__",
                    "__slots__",
                    "__slotnames__",
                    "__static_attributes__",
                    "__orig_bases__",
                    "__parameters__",
                    "__type_params__",
                }
                cls_children: list[tuple[str, Any]] = []
                try:
                    mro_tuple = type.__getattribute__(val, "__mro__")
                except Exception:
                    mro_tuple = ()
                for base in mro_tuple:
                    if base is object or base is nn.Module:
                        continue
                    b_mod = str(getattr(base, "__module__", "") or "")
                    if _is_framework_module_name(b_mod):
                        continue
                    try:
                        b_dict = object.__getattribute__(base, "__dict__")
                    except Exception:
                        continue
                    if not isinstance(b_dict, Mapping):
                        continue
                    for ck in sorted(b_dict.keys()):
                        if ck in skip_cls_k:
                            continue
                        cv = b_dict[ck]
                        if isinstance(cv, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                            continue
                        dtag_cb = "CM" if isinstance(cv, classmethod) else ("SM" if isinstance(cv, staticmethod) else "FN")
                        if isinstance(cv, (classmethod, staticmethod)):
                            cv = cv.__func__
                        cls_children.append((f"{prefix}.CLS({base.__qualname__}.{dtag_cb}:{ck})", cv))
                for ch in reversed(cls_children):
                    stack.append(ch)
                continue
            vid = id(val)
            if vid in seen_containers:
                continue
            seen_containers.add(vid)
            if isinstance(val, (tuple, list, collections.deque)):
                if type(val) not in (tuple, list, collections.deque):
                    _push_sub_meta_b(prefix, val)
                raw_elems_b = (
                    list(tuple.__iter__(val))
                    if isinstance(val, tuple)
                    else (list(list.__iter__(val)) if isinstance(val, list) else list(collections.deque.__iter__(val)))
                )
                for idx_i in range(len(raw_elems_b) - 1, -1, -1):
                    stack.append((f"{prefix}[{idx_i}]", raw_elems_b[idx_i]))
                continue
            if isinstance(val, dict):
                cls_db = type(val)
                if cls_db is not dict:
                    _push_sub_meta_b(prefix, val)
                if isinstance(val, collections.defaultdict) and val.default_factory is not None:
                    stack.append((f"{prefix}.default_factory", val.default_factory))
                items_ordered_b = list(dict.items(val))
                for idx_d in range(len(items_ordered_b) - 1, -1, -1):
                    dk, dv = items_ordered_b[idx_d]
                    stack.append((f"{prefix}[#{idx_d}:{dk!r}]", dv))
                    stack.append((f"{prefix}.k(#{idx_d}:{dk!r})", dk))
                continue
            if isinstance(val, (set, frozenset)):
                if type(val) not in (set, frozenset):
                    _push_sub_meta_b(prefix, val)
                raw_set_b = list(set.__iter__(val)) if isinstance(val, set) else list(frozenset.__iter__(val))
                els_sorted = sorted(raw_set_b, key=lambda x: repr(x))
                for idx_i in range(len(els_sorted) - 1, -1, -1):
                    stack.append((f"{prefix}{{{idx_i}}}", els_sorted[idx_i]))
                continue
            try:
                obj_d = object.__getattribute__(val, "__dict__")
            except AttributeError:
                obj_d = None
            children: list[tuple[str, Any]] = []
            cls_v = type(val)
            if cls_v is not object and not _is_framework_module_name(str(getattr(cls_v, "__module__", "") or "")):
                children.append((f"{prefix}.__class__", cls_v))
            if isinstance(obj_d, dict):
                for ok in sorted(obj_d.keys()):
                    children.append((f"{prefix}.{ok}", obj_d[ok]))
            for mro_c in cls_v.__mro__:
                slots = mro_c.__dict__.get("__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for sname in slots:
                    if sname in ("__dict__", "__weakref__"):
                        continue
                    desc = mro_c.__dict__.get(sname)
                    if isinstance(desc, types.MemberDescriptorType):
                        try:
                            sv = desc.__get__(val, cls_v)
                        except AttributeError:
                            continue
                        children.append((f"{prefix}.{sname}", sv))
            for ch in reversed(children):
                stack.append(ch)
        return True

    mq_idx = 0
    while mq_idx < len(mod_queue):
        name, mod = mod_queue[mq_idx]
        mq_idx += 1
        try:
            raw_md_b = object.__getattribute__(mod, "__dict__")
        except AttributeError:
            raw_md_b = None
        raw_params_b = raw_md_b.get("_parameters") if isinstance(raw_md_b, dict) else None
        param_items_b = list(raw_params_b.items()) if isinstance(raw_params_b, dict) else list(mod.named_parameters(recurse=False, remove_duplicate=False))
        for pname, param in param_items_b:
            any_buf = True
            if param is None:
                h.update(f"P:{name}.{pname}:None\n".encode("utf-8"))
                continue
            h.update(f"P:{name}.{pname}:".encode("utf-8"))
            if not _hash_materialized_tensor_bytes(h, param, f"{name}.{pname}", storage_ids=storage_ids):
                return None
            h.update(b"\n")
        raw_bufs_b = raw_md_b.get("_buffers") if isinstance(raw_md_b, dict) else None
        buf_items_b = list(raw_bufs_b.items()) if isinstance(raw_bufs_b, dict) else list(mod.named_buffers(recurse=False, remove_duplicate=False))
        for bname, buf in buf_items_b:
            any_buf = True
            if buf is None:
                h.update(f"B:{name}.{bname}:None\n".encode("utf-8"))
                continue
            h.update(f"B:{name}.{bname}:".encode("utf-8"))
            if not _hash_materialized_tensor_bytes(h, buf, f"{name}.{bname}", storage_ids=storage_ids):
                return None
            h.update(b"\n")
        raw_subs_b = raw_md_b.get("_modules") if isinstance(raw_md_b, dict) else None
        if isinstance(raw_subs_b, dict):
            for sub_kb, sub_mb in raw_subs_b.items():
                if sub_mb is None:
                    h.update(f"SUB:{name}.{sub_kb}:None\n".encode("utf-8", errors="replace"))
                elif isinstance(sub_mb, nn.Module):
                    smid_b = id(sub_mb)
                    if smid_b not in mod_idx_map_b:
                        mod_idx_map_b[smid_b] = len(mod_queue)
                        sub_path_b = f"{name}.{sub_kb}" if name else str(sub_kb)
                        mod_queue.append((sub_path_b, sub_mb))
                    h.update(f"SUB:{name}.{sub_kb}:M{mod_idx_map_b[smid_b]}\n".encode("utf-8", errors="replace"))
                else:
                    if not _walk_unreg_tensors(f"{name}._modules[{sub_kb!r}]", sub_mb):
                        return None
        mod_dict = raw_md_b if isinstance(raw_md_b, dict) else getattr(mod, "__dict__", None)
        if isinstance(mod_dict, dict):
            for hk_name in _NN_HOOK_DICT_KEYS:
                hk_reg = mod_dict.get(hk_name)
                if isinstance(hk_reg, dict) and hk_reg:
                    for hk_idx, hk_v in enumerate(hk_reg.values()):
                        if not _walk_unreg_tensors(f"{name}.{hk_name}[{hk_idx}]", hk_v):
                            return None
            for ak in sorted(mod_dict.keys()):
                if ak in _NN_INTERNAL_DICT_KEYS:
                    continue
                if not _walk_unreg_tensors(f"{name}.{ak}", mod_dict[ak]):
                    return None
        for base_sb in type(mod).__mro__:
            if base_sb is object or base_sb is nn.Module:
                continue
            if str(getattr(base_sb, "__module__", "") or "").startswith("torch.nn."):
                continue
            slots_mb = base_sb.__dict__.get("__slots__", ())
            if isinstance(slots_mb, str):
                slots_mb = (slots_mb,)
            for sname_mb in sorted(slots_mb):
                if sname_mb in ("__dict__", "__weakref__"):
                    continue
                desc_mb = base_sb.__dict__.get(sname_mb)
                if isinstance(desc_mb, types.MemberDescriptorType):
                    try:
                        sv_mb = desc_mb.__get__(mod, type(mod))
                    except AttributeError:
                        continue
                    if not _walk_unreg_tensors(f"{name}.SLOT({base_sb.__qualname__}.{sname_mb})", sv_mb):
                        return None
        for base in type(mod).__mro__:
            if base is object or base is nn.Module:
                continue
            if str(getattr(base, "__module__", "") or "").startswith("torch.nn."):
                continue
            for ck in sorted(base.__dict__.keys()):
                if ck in _CLASS_META_SKIP_KEYS:
                    continue
                cv_b = base.__dict__[ck]
                if isinstance(cv_b, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                    continue
                if not _walk_unreg_tensors(f"{name}.{base.__qualname__}.{ck}", cv_b):
                    return None
    if not any_buf:
        h.update(b"NO_BUFFERS\n")
    return h.hexdigest()[:24]
