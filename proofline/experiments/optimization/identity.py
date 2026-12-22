"""Code identity over the static dependencies of a candidate."""

from __future__ import annotations

import array
import collections
import dis
import functools
import hashlib
import re
import sys
import types
from typing import Any, Mapping

import torch
import torch.nn as nn

from proofline.experiments.optimization.annotations import fingerprint_annotations
from proofline.experiments.optimization.store import SessionStore


def _hash_code_object(h: Any, co: types.CodeType, seen_codes: set[int]) -> None:
    cid = id(co)
    if cid in seen_codes:
        return
    seen_codes.add(cid)
    h.update(co.co_code)
    h.update(b"\x00")
    h.update(getattr(co, "co_exceptiontable", b""))
    h.update(b"\x00")
    h.update(
        repr(
            (
                co.co_names,
                co.co_varnames,
                co.co_freevars,
                co.co_cellvars,
                co.co_argcount,
                co.co_posonlyargcount,
                co.co_kwonlyargcount,
                co.co_flags,
            )
        ).encode("utf-8", errors="replace")
    )
    for c in co.co_consts:
        if isinstance(c, types.CodeType):
            _hash_code_object(h, c, seen_codes)
        elif isinstance(c, frozenset):
            h.update(f"FS:{sorted((repr(el) for el in c))!r}".encode("utf-8", errors="replace"))
        elif isinstance(c, (int, float, complex, str, bytes, bool, type(None), tuple)):
            h.update(repr(c).encode("utf-8", errors="replace"))
        h.update(b"\x01")


_CODE_DIGEST_SKIP_TOP_MODULES = (
    frozenset(getattr(sys, "stdlib_module_names", frozenset()))
    | frozenset({"builtins", "torch", "numpy", "scipy", "triton", "einops", "pytest", "pluggy", "_pytest"})
)


def _is_framework_module_name(mod_name: str | None) -> bool:
    s = str(mod_name or "").strip()
    if not s:
        return False
    return s.split(".", 1)[0] in _CODE_DIGEST_SKIP_TOP_MODULES


_DYN_GLOB_FUNCS = frozenset({"globals", "eval", "exec", "vars", "__import__"})
_DYN_GLOB_ATTRS = frozenset({"globals", "eval", "exec", "vars", "__globals__", "modules", "__import__", "import_module"})
_DYN_MOD_ATTR_FUNCS = frozenset({"getattr", "vars"})
_GLOBS_META_SKIP_KEYS = frozenset(
    {
        "__builtins__",
        "__loader__",
        "__spec__",
        "__cached__",
        "__file__",
        "__package__",
        "__doc__",
        "__annotations__",
        "__name__",
    }
)


def _collect_code_global_and_attr_names(co: types.CodeType) -> tuple[set[str], set[str]]:
    global_names: set[str] = set()
    attr_names: set[str] = set()
    stack: list[types.CodeType] = [co]
    seen_co: set[int] = set()
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen_co:
            continue
        seen_co.add(cid)
        for ins in dis.get_instructions(cur):
            arg = ins.argval
            if not isinstance(arg, str):
                continue
            if ins.opname in ("LOAD_GLOBAL", "STORE_GLOBAL", "DELETE_GLOBAL", "LOAD_NAME", "STORE_NAME", "DELETE_NAME"):
                global_names.add(arg)
            elif ins.opname in ("LOAD_ATTR", "LOAD_METHOD", "STORE_ATTR", "DELETE_ATTR", "IMPORT_FROM"):
                attr_names.add(arg)
        for c in cur.co_consts:
            if isinstance(c, types.CodeType):
                stack.append(c)
    return global_names, attr_names


def _collect_code_import_names(co: types.CodeType) -> set[str]:
    imp_names: set[str] = set()
    stack: list[types.CodeType] = [co]
    seen_co: set[int] = set()
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen_co:
            continue
        seen_co.add(cid)
        for ins in dis.get_instructions(cur):
            if ins.opname == "IMPORT_NAME" and isinstance(ins.argval, str) and ins.argval:
                imp_names.add(ins.argval)
        for c in cur.co_consts:
            if isinstance(c, types.CodeType):
                stack.append(c)
    return imp_names


def _collect_code_str_consts(co: types.CodeType) -> set[str]:
    out_s: set[str] = set()
    stack: list[types.CodeType] = [co]
    seen_co: set[int] = set()
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen_co:
            continue
        seen_co.add(cid)
        for c in cur.co_consts:
            if isinstance(c, str) and c:
                out_s.add(c)
            elif isinstance(c, types.CodeType):
                stack.append(c)
    return out_s


_CLASS_META_SKIP_KEYS = frozenset(
    {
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
)


def _hash_graph_iterative(
    h: Any,
    root_kind: str,
    root_val: Any,
    seen_codes: set[int],
    *,
    cls_ref_ids: dict[int, int] | None = None,
    fn_ref_ids: dict[int, int] | None = None,
    val_ref_ids: dict[int, int] | None = None,
    mod_queue: list[tuple[str, nn.Module]] | None = None,
    mod_idx_map: dict[int, int] | None = None,
    keepalive_refs: list[Any] | None = None,
) -> None:
    """Iterative cycle-safe, depth-unbounded structural/bytecode hasher for baseline authentication."""
    c_refs = cls_ref_ids if cls_ref_ids is not None else {}
    f_refs = fn_ref_ids if fn_ref_ids is not None else {}
    v_refs = val_ref_ids if val_ref_ids is not None else {}
    ka = keepalive_refs if keepalive_refs is not None else []
    stack: list[tuple[str, Any]] = [(root_kind, root_val)]
    while stack:
        kind, obj = stack.pop()
        if kind == "BYTES":
            h.update(obj)
            continue
        if kind == "CLS":
            cls_obj = obj
            mod_n = str(getattr(cls_obj, "__module__", "") or "")
            h.update(f"T:{mod_n}.{cls_obj.__qualname__}:".encode("utf-8", errors="replace"))
            if _is_framework_module_name(mod_n) or cls_obj is object or cls_obj is nn.Module:
                h.update(b"\x02")
                continue
            cid = id(cls_obj)
            if cid in c_refs:
                h.update(f"CLSREF:{c_refs[cid]}\x02".encode("utf-8"))
                continue
            c_refs[cid] = len(c_refs)
            ka.append(cls_obj)
            ops: list[tuple[str, Any]] = []
            try:
                mro_tuple = type.__getattribute__(cls_obj, "__mro__")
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
                ops.append(("BYTES", f"CB:{base.__qualname__}:".encode("utf-8", errors="replace")))
                for k in sorted(b_dict.keys()):
                    if k in _CLASS_META_SKIP_KEYS:
                        continue
                    v = b_dict[k]
                    if isinstance(v, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                        continue
                    desc_k = "CM" if isinstance(v, classmethod) else ("SM" if isinstance(v, staticmethod) else "FN")
                    raw = v.__func__ if isinstance(v, (classmethod, staticmethod)) else v
                    if isinstance(raw, types.FunctionType):
                        ops.append(("BYTES", f"CF:{desc_k}:{k}:".encode("utf-8", errors="replace")))
                        ops.append(("FN", raw))
                    else:
                        ops.append(("BYTES", f"CA:{desc_k}:{k}:".encode("utf-8", errors="replace")))
                        ops.append(("VAL", v))
            ops.append(("BYTES", b"\x02"))
            for op in reversed(ops):
                stack.append(op)
            continue
        if kind == "FN":
            fn = obj
            fn_mod = str(getattr(fn, "__module__", "") or "")
            if _is_framework_module_name(fn_mod):
                h.update(f"EXTFN:{fn_mod}.{fn.__qualname__}\x02".encode("utf-8", errors="replace"))
                continue
            fid = id(fn)
            if fid in f_refs:
                h.update(f"FNREF:{f_refs[fid]}\x02".encode("utf-8"))
                continue
            f_refs[fid] = len(f_refs)
            ka.append(fn)
            h.update(f"FN:{fn.__qualname__}:".encode("utf-8", errors="replace"))
            _hash_code_object(h, fn.__code__, seen_codes)
            ops = []
            if fn.__closure__:
                for cname, cell in zip(fn.__code__.co_freevars, fn.__closure__):
                    ops.append(("BYTES", f"CL:{cname}:".encode("utf-8", errors="replace")))
                    try:
                        cv = cell.cell_contents
                    except ValueError:
                        ops.append(("BYTES", b"UNBOUND\x02"))
                    else:
                        ops.append(("VAL", cv))
            if fn.__defaults__ is not None:
                ops.append(("BYTES", b"DEF:"))
                ops.append(("VAL", fn.__defaults__))
            if fn.__kwdefaults__ is not None:
                ops.append(("BYTES", b"KWDEF:"))
                ops.append(("VAL", fn.__kwdefaults__))
            fn_d = getattr(fn, "__dict__", None)
            if isinstance(fn_d, dict) and fn_d:
                for fk in sorted(fn_d.keys()):
                    ops.append(("BYTES", f"FD:{fk}:".encode("utf-8", errors="replace")))
                    ops.append(("VAL", fn_d[fk]))
            fn_ann: dict[str, object] | None = fingerprint_annotations(fn)
            if fn_ann is None:
                # PEP 649: traverse the pending computation as code and captures,
                # never as a call. Cached entries retain the original digest format.
                ops.append(("BYTES", b"FA_DEFERRED:"))
                ops.append(("VAL", getattr(fn, "__annotate__", None)))
            elif fn_ann:
                for ak in sorted(fn_ann.keys(), key=lambda x: str(x)):
                    ops.append(("BYTES", f"FA:{ak!r}:".encode("utf-8", errors="replace")))
                    ops.append(("VAL", fn_ann[ak]))
            globs = getattr(fn, "__globals__", None)
            if isinstance(globs, dict):
                g_names_set, attr_names_set = _collect_code_global_and_attr_names(fn.__code__)
                imp_names_set = _collect_code_import_names(fn.__code__)
                has_dyn_glob = bool((g_names_set & _DYN_GLOB_FUNCS) or (attr_names_set & _DYN_GLOB_ATTRS))
                has_dyn_mod_attr = bool((g_names_set & _DYN_MOD_ATTR_FUNCS) or ("__dict__" in attr_names_set))
                target_gnames = (
                    sorted(k for k in globs.keys() if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS)
                    if has_dyn_glob
                    else sorted(g_names_set)
                )
                extra_sys_mods: list[tuple[str, types.ModuleType]] = []
                if (
                    "modules" in attr_names_set
                    or "__import__" in g_names_set
                    or "import_module" in g_names_set
                    or "import_module" in attr_names_set
                ):
                    for sc in sorted(_collect_code_str_consts(fn.__code__)):
                        for sc_cand in (sc, sc.split(".", 1)[0]) if "." in sc else (sc,):
                            sm = sys.modules.get(sc_cand)
                            if isinstance(sm, types.ModuleType) and not _is_framework_module_name(sc_cand):
                                extra_sys_mods.append((f"sys.modules[{sc_cand!r}]", sm))
                fn_pkg = str(globs.get("__package__") or "").strip()
                seen_imp_mods: set[int] = set()
                for imp_n in sorted(imp_names_set):
                    cand_mod_names = [imp_n]
                    if "." in imp_n:
                        cand_mod_names.append(imp_n.split(".", 1)[0])
                    if fn_pkg:
                        cand_mod_names.append(f"{fn_pkg}.{imp_n}")
                    for cmn in cand_mod_names:
                        sm_imp = sys.modules.get(cmn)
                        if isinstance(sm_imp, types.ModuleType) and not _is_framework_module_name(cmn) and id(sm_imp) not in seen_imp_mods:
                            seen_imp_mods.add(id(sm_imp))
                            extra_sys_mods.append((f"import[{cmn}]", sm_imp))
                for gname in target_gnames:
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
                        mod_work: list[tuple[str, types.ModuleType]] = [(gname, gv)]
                        seen_mod_chain: set[int] = set()
                        while mod_work:
                            m_path, cur_m = mod_work.pop(0)
                            g_mname = str(getattr(cur_m, "__name__", "") or "")
                            ops.append(("BYTES", f"GM:{m_path}:{g_mname}\x02".encode("utf-8", errors="replace")))
                            mid_c = id(cur_m)
                            if mid_c in seen_mod_chain or _is_framework_module_name(g_mname):
                                continue
                            seen_mod_chain.add(mid_c)
                            ka.append(cur_m)
                            md = getattr(cur_m, "__dict__", None)
                            if isinstance(md, dict):
                                iter_anames = (
                                    sorted(k for k in md.keys() if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS and k not in _CLASS_META_SKIP_KEYS)
                                    if (has_dyn_glob or has_dyn_mod_attr)
                                    else sorted(attr_names_set)
                                )
                                for aname in iter_anames:
                                    if aname in md and aname not in _CLASS_META_SKIP_KEYS:
                                        av_m = md[aname]
                                        if isinstance(av_m, SessionStore):
                                            continue
                                        if isinstance(av_m, types.ModuleType):
                                            mod_work.append((f"{m_path}.{aname}", av_m))
                                        else:
                                            ops.append(("BYTES", f"GMA:{m_path}.{aname}:".encode("utf-8", errors="replace")))
                                            ops.append(("VAL", av_m))
                    else:
                        ops.append(("BYTES", f"G:{gname}:".encode("utf-8", errors="replace")))
                        ops.append(("VAL", gv))
                for sm_path, sm_obj in extra_sys_mods:
                    sm_work: list[tuple[str, types.ModuleType]] = [(sm_path, sm_obj)]
                    seen_sm_c: set[int] = set()
                    while sm_work:
                        cur_smp, cur_smo = sm_work.pop(0)
                        cur_smn = str(getattr(cur_smo, "__name__", "") or "")
                        if id(cur_smo) in seen_sm_c or _is_framework_module_name(cur_smn):
                            continue
                        seen_sm_c.add(id(cur_smo))
                        sm_dict = getattr(cur_smo, "__dict__", None)
                        if isinstance(sm_dict, dict):
                            ka.append(cur_smo)
                            for sm_k in sorted(k for k in sm_dict.keys() if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS and k not in _CLASS_META_SKIP_KEYS):
                                sm_v = sm_dict[sm_k]
                                if isinstance(sm_v, SessionStore):
                                    continue
                                if isinstance(sm_v, types.ModuleType):
                                    if not _is_framework_module_name(str(getattr(sm_v, "__name__", "") or "")):
                                        sm_work.append((f"{cur_smp}.{sm_k}", sm_v))
                                    continue
                                ops.append(("BYTES", f"GSM:{cur_smp}.{sm_k}:".encode("utf-8", errors="replace")))
                                ops.append(("VAL", sm_v))
            ops.append(("BYTES", b"\x02"))
            for op in reversed(ops):
                stack.append(op)
            continue
        # kind == "VAL"
        val = obj
        if type(val) in (int, float, complex, str, bytes, bool, type(None)):
            h.update(f"S:{type(val).__name__}:{val!r}\x02".encode("utf-8", errors="replace"))
            continue
        if isinstance(val, type):
            stack.append(("CLS", val))
            continue
        if isinstance(val, types.ModuleType):
            mname_v = str(getattr(val, "__name__", "") or "")
            if _is_framework_module_name(mname_v):
                h.update(f"MOD:{mname_v}\x02".encode("utf-8", errors="replace"))
                continue
            vid_m = id(val)
            if vid_m in v_refs:
                h.update(f"REF:{v_refs[vid_m]}\x02".encode("utf-8"))
                continue
            v_refs[vid_m] = len(v_refs)
            ka.append(val)
            h.update(f"UMOD:{mname_v}:".encode("utf-8", errors="replace"))
            try:
                md_v = object.__getattribute__(val, "__dict__")
            except Exception:
                md_v = None
            if isinstance(md_v, Mapping):
                m_ops: list[tuple[str, Any]] = []
                for mk_v in sorted(
                    k
                    for k in md_v.keys()
                    if isinstance(k, str) and k not in _GLOBS_META_SKIP_KEYS and k not in _CLASS_META_SKIP_KEYS
                ):
                    mv_v = md_v[mk_v]
                    if isinstance(mv_v, SessionStore):
                        continue
                    m_ops.append(("BYTES", f"MA:{mk_v}:".encode("utf-8", errors="replace")))
                    m_ops.append(("VAL", mv_v))
                m_ops.append(("BYTES", b"\x02"))
                for op in reversed(m_ops):
                    stack.append(op)
            else:
                h.update(b"\x02")
            continue
        if isinstance(val, types.FunctionType):
            stack.append(("FN", val))
            continue
        if isinstance(val, nn.Module):
            mid_v = id(val)
            if mod_idx_map is not None and mod_queue is not None:
                if mid_v not in mod_idx_map:
                    mod_idx_map[mid_v] = len(mod_queue)
                    mod_queue.append((f"<unreg_{len(mod_queue)}>", val))
                h.update(f"MODREF:{type(val).__qualname__}:{mod_idx_map[mid_v]}\x02".encode("utf-8", errors="replace"))
            else:
                h.update(f"MODREF:{type(val).__qualname__}\x02".encode("utf-8", errors="replace"))
            continue
        vid = id(val)
        if vid in v_refs:
            h.update(f"REF:{v_refs[vid]}\x02".encode("utf-8"))
            continue
        v_refs[vid] = len(v_refs)
        ka.append(val)
        if isinstance(val, types.MethodType):
            h.update(b"METH:")
            stack.append(("VAL", val.__self__))
            stack.append(("FN", val.__func__))
            continue
        if isinstance(val, functools.partial):
            h.update(b"PARTIAL:")
            stack.append(("VAL", val.keywords))
            stack.append(("VAL", val.args))
            stack.append(("VAL", val.func))
            continue
        if isinstance(val, property):
            h.update(b"PROP:")
            stack.append(("VAL", val.fdel))
            stack.append(("VAL", val.fset))
            stack.append(("VAL", val.fget))
            continue
        if isinstance(val, functools.cached_property):
            h.update(b"CPROP:")
            stack.append(("VAL", val.func))
            continue
        def _append_subclass_ops(ops_list: list[tuple[str, Any]], obj_s: Any) -> None:
            cls_s = type(obj_s)
            if not _is_framework_module_name(str(getattr(cls_s, "__module__", "") or "")):
                ops_list.append(("BYTES", b"SC:"))
                ops_list.append(("CLS", cls_s))
            try:
                sub_d = object.__getattribute__(obj_s, "__dict__")
            except AttributeError:
                sub_d = None
            if isinstance(sub_d, dict) and sub_d:
                for dok in sorted(sub_d.keys()):
                    ops_list.append(("BYTES", f"SD:{dok}:".encode("utf-8", errors="replace")))
                    ops_list.append(("VAL", sub_d[dok]))
            try:
                mro_s = type.__getattribute__(cls_s, "__mro__")
            except Exception:
                mro_s = ()
            for mro_c in mro_s:
                if _is_framework_module_name(str(getattr(mro_c, "__module__", "") or "")):
                    continue
                try:
                    mro_cd = object.__getattribute__(mro_c, "__dict__")
                except Exception:
                    continue
                slots_s = mro_cd.get("__slots__", ())
                if isinstance(slots_s, str):
                    slots_s = (slots_s,)
                for sname in slots_s:
                    if sname in ("__dict__", "__weakref__"):
                        continue
                    desc = mro_cd.get(sname)
                    if isinstance(desc, types.MemberDescriptorType):
                        try:
                            sv = desc.__get__(obj_s, cls_s)
                        except AttributeError:
                            continue
                        ops_list.append(("BYTES", f"SS:{sname}:".encode("utf-8", errors="replace")))
                        ops_list.append(("VAL", sv))

        if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodWrapperType)):
            b_self_c = getattr(val, "__self__", None)
            b_name_c = str(getattr(val, "__name__", "") or "")
            h.update(f"BM:{type(val).__name__}:{b_name_c}:".encode("utf-8", errors="replace"))
            if b_self_c is None:
                h.update(b"NONE\x02")
            elif isinstance(b_self_c, types.ModuleType):
                h.update(f"MOD:{b_self_c.__name__}\x02".encode("utf-8", errors="replace"))
                if not _is_framework_module_name(str(b_self_c.__name__ or "")):
                    stack.append(("VAL", b_self_c))
            else:
                h.update(b"SELF:")
                stack.append(("BYTES", b"\x02"))
                stack.append(("VAL", b_self_c))
            continue
        if torch.is_tensor(val):
            cls_t = type(val)
            h.update(
                f"TEN:{cls_t.__module__}.{cls_t.__qualname__}:{tuple(val.shape)}:{val.dtype}:rg={int(bool(val.requires_grad))}".encode(
                    "utf-8", errors="replace"
                )
            )
            if cls_t not in (torch.Tensor, nn.Parameter):
                ops_t: list[tuple[str, Any]] = []
                _append_subclass_ops(ops_t, val)
                ops_t.append(("BYTES", b"\x02"))
                for op in reversed(ops_t):
                    stack.append(op)
            else:
                h.update(b"\x02")
            continue
        if isinstance(val, bytearray):
            h.update(f"BA:{type(val).__module__}.{type(val).__qualname__}:{len(val)}:".encode("utf-8", errors="replace"))
            h.update(bytes(val))
            if type(val) is not bytearray:
                ops_ba: list[tuple[str, Any]] = []
                _append_subclass_ops(ops_ba, val)
                ops_ba.append(("BYTES", b"\x02"))
                for op in reversed(ops_ba):
                    stack.append(op)
            else:
                h.update(b"\x02")
            continue
        if isinstance(val, memoryview):
            h.update(f"MV:{val.format}:{val.shape}:{val.strides}:".encode("utf-8", errors="replace"))
            try:
                h.update(val.tobytes())
            except Exception:
                h.update(b"<released>")
            h.update(b"\x02")
            continue
        if isinstance(val, array.array):
            h.update(f"ARR:{type(val).__module__}.{type(val).__qualname__}:{val.typecode}:{len(val)}:".encode("utf-8", errors="replace"))
            h.update(val.tobytes())
            if type(val) is not array.array:
                ops_ar: list[tuple[str, Any]] = []
                _append_subclass_ops(ops_ar, val)
                ops_ar.append(("BYTES", b"\x02"))
                for op in reversed(ops_ar):
                    stack.append(op)
            else:
                h.update(b"\x02")
            continue
        np_mod_c = sys.modules.get("numpy")
        if np_mod_c is not None and isinstance(val, np_mod_c.ndarray):
            h.update(
                f"NPA:{type(val).__module__}.{type(val).__qualname__}:{val.shape}:{val.dtype}:{val.strides}:".encode(
                    "utf-8", errors="replace"
                )
            )
            ops_np: list[tuple[str, Any]] = []
            if type(val) is not np_mod_c.ndarray:
                _append_subclass_ops(ops_np, val)
            if val.dtype.hasobject:
                for el_np in list(val.flat):
                    ops_np.append(("VAL", el_np))
            else:
                h.update(np_mod_c.ascontiguousarray(val).tobytes())
            ops_np.append(("BYTES", b"\x02"))
            for op in reversed(ops_np):
                stack.append(op)
            continue
        if isinstance(val, (tuple, list, collections.deque)):
            cls_sq = type(val)
            ml_tag = f":ml={val.maxlen}" if isinstance(val, collections.deque) else ""
            raw_seq_elems = (
                list(tuple.__iter__(val))
                if isinstance(val, tuple)
                else (list(list.__iter__(val)) if isinstance(val, list) else list(collections.deque.__iter__(val)))
            )
            h.update(f"SEQ:{cls_sq.__module__}.{cls_sq.__qualname__}:{len(raw_seq_elems)}{ml_tag}:".encode("utf-8", errors="replace"))
            ops_sq: list[tuple[str, Any]] = []
            if cls_sq not in (tuple, list, collections.deque):
                _append_subclass_ops(ops_sq, val)
            for el_sq in raw_seq_elems:
                ops_sq.append(("VAL", el_sq))
            ops_sq.append(("BYTES", b"\x02"))
            for op in reversed(ops_sq):
                stack.append(op)
            continue
        if isinstance(val, dict):
            cls_d = type(val)
            h.update(f"MAP:{cls_d.__module__}.{cls_d.__qualname__}:{len(val)}:".encode("utf-8", errors="replace"))
            ops_d: list[tuple[str, Any]] = []
            if cls_d is not dict:
                _append_subclass_ops(ops_d, val)
            if isinstance(val, collections.defaultdict):
                ops_d.append(("BYTES", b"DDF:"))
                ops_d.append(("VAL", val.default_factory))
            # Preserve exact dict insertion order (Python 3.7+ dicts & OrderedDicts are order-sensitive)
            for dk, dv in list(dict.items(val)):
                ops_d.append(("VAL", dk))
                ops_d.append(("VAL", dv))
            ops_d.append(("BYTES", b"\x02"))
            for op in reversed(ops_d):
                stack.append(op)
            continue
        if isinstance(val, (set, frozenset)):
            cls_st = type(val)
            raw_set_elems = list(set.__iter__(val)) if isinstance(val, set) else list(frozenset.__iter__(val))
            h.update(f"SET:{cls_st.__module__}.{cls_st.__qualname__}:{len(raw_set_elems)}:".encode("utf-8", errors="replace"))
            ops_st: list[tuple[str, Any]] = []
            if cls_st not in (set, frozenset):
                _append_subclass_ops(ops_st, val)
            for el in sorted(raw_set_elems, key=lambda x: repr(x)):
                ops_st.append(("VAL", el))
            ops_st.append(("BYTES", b"\x02"))
            for op in reversed(ops_st):
                stack.append(op)
            continue
        cls_v = type(val)
        h.update(f"OBJ:{cls_v.__module__}.{cls_v.__qualname__}:".encode("utf-8", errors="replace"))
        ops = []
        if isinstance(val, (int, float, complex, str, bytes, bool)):
            ops.append(("BYTES", f"PV:{val!r}\x02".encode("utf-8", errors="replace")))
        if cls_v is not object and not _is_framework_module_name(str(getattr(cls_v, "__module__", "") or "")):
            ops.append(("BYTES", b"OC:"))
            ops.append(("CLS", cls_v))
        has_struct = False
        try:
            obj_d = object.__getattribute__(val, "__dict__")
        except AttributeError:
            obj_d = None
        if isinstance(obj_d, dict) and obj_d:
            has_struct = True
            for ok in sorted(obj_d.keys()):
                ops.append(("BYTES", f"OD:{ok}:".encode("utf-8", errors="replace")))
                ops.append(("VAL", obj_d[ok]))
        try:
            mro_v = type.__getattribute__(cls_v, "__mro__")
        except Exception:
            mro_v = ()
        for mro_c in mro_v:
            try:
                mro_cd = object.__getattribute__(mro_c, "__dict__")
            except Exception:
                continue
            slots = mro_cd.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__"):
                    continue
                desc = mro_cd.get(sname)
                if isinstance(desc, types.MemberDescriptorType):
                    try:
                        sv = desc.__get__(val, cls_v)
                    except AttributeError:
                        continue
                    has_struct = True
                    ops.append(("BYTES", f"OS:{sname}:".encode("utf-8", errors="replace")))
                    ops.append(("VAL", sv))
        if not has_struct and cls_v.__repr__ is not object.__repr__:
            clean_r = re.sub(r" at 0x[0-9a-fA-F]+>", ">", repr(val)[:256])
            ops.append(("BYTES", f"OR:{clean_r}\x02".encode("utf-8", errors="replace")))
        ops.append(("BYTES", b"\x02"))
        for op in reversed(ops):
            stack.append(op)


_NN_INTERNAL_DICT_KEYS = frozenset(
    {
        "training",
        "_parameters",
        "_buffers",
        "_non_persistent_buffers_set",
        "_backward_pre_hooks",
        "_backward_hooks",
        "_is_full_backward_hook",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_modules",
    }
)


_NN_HOOK_DICT_KEYS = (
    "_forward_pre_hooks",
    "_forward_hooks",
    "_backward_pre_hooks",
    "_backward_hooks",
    "_forward_hooks_with_kwargs",
    "_forward_pre_hooks_with_kwargs",
    "_forward_hooks_always_called",
)


def _compute_module_code_digest(model: nn.Module) -> str:
    """Meta-safe structural + bytecode + closure + hooks + instance-config digest for authenticating a session baseline."""
    h = hashlib.sha256()
    seen_codes: set[int] = set()
    cls_ref_ids: dict[int, int] = {}
    fn_ref_ids: dict[int, int] = {}
    val_ref_ids: dict[int, int] = {}
    keepalive_refs: list[Any] = []
    mod_queue: list[tuple[str, nn.Module]] = [("", model)]
    mod_idx_map: dict[int, int] = {id(model): 0}
    param_alias_ids: dict[int, int] = {}
    buf_alias_ids: dict[int, int] = {}

    def _hash_item(kind: str, obj: Any) -> None:
        _hash_graph_iterative(
            h, kind, obj, seen_codes, cls_ref_ids=cls_ref_ids, fn_ref_ids=fn_ref_ids,
            val_ref_ids=val_ref_ids, mod_queue=mod_queue, mod_idx_map=mod_idx_map,
            keepalive_refs=keepalive_refs,
        )

    mq_idx = 0
    while mq_idx < len(mod_queue):
        name, mod = mod_queue[mq_idx]
        mq_idx += 1
        cls = type(mod)
        h.update(f"M:{name}:{cls.__qualname__}\n".encode("utf-8"))
        try:
            raw_mod_dict = object.__getattribute__(mod, "__dict__")
        except AttributeError:
            raw_mod_dict = None
        # Parameter, buffer, and submodule dictionaries authenticated WITHOUT deduplication so alias deletion/rewiring is always detected.
        raw_params = raw_mod_dict.get("_parameters") if isinstance(raw_mod_dict, dict) else None
        param_items = list(raw_params.items()) if isinstance(raw_params, dict) else list(mod.named_parameters(recurse=False, remove_duplicate=False))
        for pname, param in param_items:
            if param is None:
                h.update(f"P:{pname}:None\n".encode("utf-8"))
            else:
                pid = id(param)
                if pid not in param_alias_ids:
                    param_alias_ids[pid] = len(param_alias_ids)
                h.update(
                    f"P:{pname}:aid={param_alias_ids[pid]}:{tuple(param.shape)}:{param.dtype}:rg={int(bool(param.requires_grad))}\n".encode("utf-8")
                )
        raw_bufs = raw_mod_dict.get("_buffers") if isinstance(raw_mod_dict, dict) else None
        buf_items = list(raw_bufs.items()) if isinstance(raw_bufs, dict) else list(mod.named_buffers(recurse=False, remove_duplicate=False))
        for bname, buf in buf_items:
            if buf is None:
                h.update(f"B:{bname}:None\n".encode("utf-8"))
            else:
                bid = id(buf)
                if bid not in buf_alias_ids:
                    buf_alias_ids[bid] = len(buf_alias_ids)
                h.update(
                    f"B:{bname}:aid={buf_alias_ids[bid]}:{tuple(buf.shape)}:{buf.dtype}:rg={int(bool(buf.requires_grad))}\n".encode("utf-8")
                )
        raw_subs = raw_mod_dict.get("_modules") if isinstance(raw_mod_dict, dict) else None
        if isinstance(raw_subs, dict):
            for sub_k, sub_m in raw_subs.items():
                if sub_m is None:
                    h.update(f"SUB:{sub_k}:None\n".encode("utf-8", errors="replace"))
                elif isinstance(sub_m, nn.Module):
                    smid = id(sub_m)
                    if smid not in mod_idx_map:
                        mod_idx_map[smid] = len(mod_queue)
                        sub_path = f"{name}.{sub_k}" if name else str(sub_k)
                        mod_queue.append((sub_path, sub_m))
                    h.update(f"SUB:{sub_k}:M{mod_idx_map[smid]}\n".encode("utf-8", errors="replace"))
                else:
                    h.update(f"SUBV:{sub_k}:".encode("utf-8", errors="replace"))
                    _hash_item("VAL", sub_m)
        mod_dict = getattr(mod, "__dict__", None)
        if isinstance(mod_dict, dict):
            # Authenticate runtime forward/backward hooks (order + callable digests, ignoring ephemeral handle IDs)
            for hk_name in _NN_HOOK_DICT_KEYS:
                hk_reg = mod_dict.get(hk_name)
                if isinstance(hk_reg, dict) and hk_reg:
                    h.update(f"HK:{hk_name}:{len(hk_reg)}:".encode("utf-8"))
                    for hk_v in hk_reg.values():
                        _hash_item("VAL", hk_v)
            for ak in sorted(mod_dict.keys()):
                if ak in _NN_INTERNAL_DICT_KEYS:
                    continue
                av = mod_dict[ak]
                h.update(f"IA:{ak}:".encode("utf-8", errors="replace"))
                _hash_item("VAL", av)
        for base_s in cls.__mro__:
            if base_s is object or base_s is nn.Module:
                continue
            if str(getattr(base_s, "__module__", "") or "").startswith("torch.nn."):
                continue
            slots_m = base_s.__dict__.get("__slots__", ())
            if isinstance(slots_m, str):
                slots_m = (slots_m,)
            for sname_m in sorted(slots_m):
                if sname_m in ("__dict__", "__weakref__"):
                    continue
                desc_m = base_s.__dict__.get(sname_m)
                if isinstance(desc_m, types.MemberDescriptorType):
                    try:
                        sv_m = desc_m.__get__(mod, cls)
                    except AttributeError:
                        h.update(f"IS:{base_s.__qualname__}.{sname_m}:UNSET\x02".encode("utf-8", errors="replace"))
                        continue
                    h.update(f"IS:{base_s.__qualname__}.{sname_m}:".encode("utf-8", errors="replace"))
                    _hash_item("VAL", sv_m)
        for base in cls.__mro__:
            if base is object or base is nn.Module:
                continue
            mod_name = str(getattr(base, "__module__", "") or "")
            if mod_name.startswith("torch.nn."):
                continue
            h.update(f"C:{base.__qualname__}\n".encode("utf-8"))
            for k in sorted(base.__dict__.keys()):
                if k in _CLASS_META_SKIP_KEYS:
                    continue
                v = base.__dict__[k]
                if isinstance(v, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                    continue
                desc_k2 = "CM" if isinstance(v, classmethod) else ("SM" if isinstance(v, staticmethod) else "FN")
                raw = v.__func__ if isinstance(v, (classmethod, staticmethod)) else v
                if isinstance(raw, types.FunctionType):
                    h.update(f"F:{desc_k2}:{k}:".encode("utf-8"))
                    _hash_item("FN", raw)
                else:
                    h.update(f"A:{k}:".encode("utf-8", errors="replace"))
                    _hash_item("VAL", v)
    return h.hexdigest()[:24]
