"""Static classification of callable state and closure dependencies."""

from __future__ import annotations

import collections
import dis
import functools
import operator
import sys
import types
from decimal import Decimal
from fractions import Fraction
from typing import Any

import torch
import torch.nn as nn

from proofline.experiments.errors.inspection import (
    _PRIMITIVE_IMM_TYPES,
    _is_obj_in,
    _iter_slot_values,
    _safe_cls_dict,
    _safe_dc_field,
    _safe_mro,
    _type_is_any,
)
from proofline.experiments.measurement.bytecode import literal_getattr
from proofline.experiments.measurement.code_inspection import (
    _class_has_unisolated_state,
    _inspect_fn_unisolated_and_writes,
)
from proofline.experiments.measurement.copy_policy import _is_strictly_immutable
from proofline.experiments.measurement.inspection import (
    _static_dict_items,
    _static_seq_iter,
)
from proofline.experiments.measurement.type_inspection import _static_cls_attr

_UNSAFE_DYNAMIC_ESCAPE_NAMES = frozenset(
    {
        "setattr",
        "delattr",
        "attrgetter",
        "methodcaller",
        "setitem",
        "delitem",
        "__getattribute__",
        "__getattr__",
        "__setattr__",
        "__delattr__",
        "__setitem__",
        "__delitem__",
        "__globals__",
        "__builtins__",
        "builtins",
        "__subclasses__",
        "__closure__",
        "__code__",
        "__loader__",
        "__spec__",
        "__traceback__",
        "__context__",
        "__cause__",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "ag_code",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "f_code",
        "f_trace",
        "tb_frame",
        "tb_next",
        "cell_contents",
        "_getframe",
        "_current_frames",
        "exc_info",
        "get_referrers",
        "get_referents",
        "get_objects",
        "globals",
        "vars",
        "locals",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "__import__",
    }
)
_UNSAFE_DYNAMIC_ESCAPE_OBJS: tuple[Any, ...] = (
    getattr,
    setattr,
    delattr,
    vars,
    globals,
    locals,
    eval,
    exec,
    compile,
    open,
    input,
    breakpoint,
    __import__,
    object.__getattribute__,
    operator.attrgetter,
    operator.methodcaller,
    operator.setitem,
    operator.delitem,
)


def _code_has_unsafe_dynamic_attr_escape(
    root_fn: types.FunctionType,
    _seen_fns: set[int] | None = None,
    _seen_codes: set[int] | None = None,
) -> bool:
    """Reject dynamic/obfuscated `getattr`/`__getattribute__`/`attrgetter`/`methodcaller`/`eval`/`exec` escapes (including nested inside containers/partials/objects) while permitting static literal non-dunder `getattr(var, 'attr'[, simple_default])`."""
    seen_fns = _seen_fns if _seen_fns is not None else set()
    seen_codes = _seen_codes if _seen_codes is not None else set()
    fid = id(root_fn)
    if fid in seen_fns:
        return False
    seen_fns.add(fid)

    def _is_unsafe_escape_obj(val: Any) -> bool:
        for bad_o in _UNSAFE_DYNAMIC_ESCAPE_OBJS:
            if val is bad_o:
                return True
        tv = type(val)
        if _is_obj_in(tv, (operator.methodcaller, operator.attrgetter)):
            return True
        if _is_obj_in(tv, (types.BuiltinFunctionType, types.BuiltinMethodType, types.FunctionType, types.MethodDescriptorType, type)):
            try:
                vname = object.__getattribute__(val, "__name__")
            except Exception:
                vname = None
            if vname in (
                "getattr",
                "setattr",
                "delattr",
                "attrgetter",
                "methodcaller",
                "setitem",
                "delitem",
                "__getattribute__",
                "eval",
                "exec",
                "compile",
                "open",
                "input",
                "breakpoint",
                "__import__",
                "globals",
                "locals",
                "vars",
            ):
                return True
        return False

    seen_escape_objs: set[int] = set()

    def _tree_has_unsafe_escape(root_obj: Any) -> bool:
        np_m_e = sys.modules.get("numpy")
        q_e: list[Any] = [root_obj]
        while q_e:
            cur = q_e.pop()
            t_cur = type(cur)
            if cur is None or _is_obj_in(t_cur, (bool, int, float, complex, str, bytes, range, type(Ellipsis), type(NotImplemented))):
                continue
            if _is_unsafe_escape_obj(cur):
                return True
            cur_mro = _safe_mro(cur)
            if any(_is_obj_in(b, (types.BuiltinFunctionType, types.BuiltinMethodType)) for b in cur_mro):
                if not _is_strictly_immutable(cur):
                    return True
                continue
            cid = id(cur)
            if cid in seen_escape_objs:
                continue
            seen_escape_objs.add(cid)
            if t_cur is types.FunctionType:
                if _code_has_unsafe_dynamic_attr_escape(cur, seen_fns, seen_codes):
                    return True
                continue
            if any(b is types.MethodType for b in cur_mro):
                try:
                    q_e.append(object.__getattribute__(cur, "__func__"))
                    q_e.append(object.__getattribute__(cur, "__self__"))
                except Exception:
                    return True
                continue
            if any(b is functools.partial for b in cur_mro):
                try:
                    q_e.append(functools.partial.func.__get__(cur))
                    q_e.append(functools.partial.args.__get__(cur))
                    q_e.append(functools.partial.keywords.__get__(cur))
                except Exception:
                    return True
            elif any(_is_obj_in(b, (tuple, list, set, frozenset, collections.deque)) for b in cur_mro):
                q_e.extend(_static_seq_iter(cur))
                if _is_obj_in(t_cur, (tuple, list, set, frozenset, collections.deque)):
                    continue
            elif any(b is dict for b in cur_mro):
                for dk, dv in _static_dict_items(cur):
                    q_e.append(dk)
                    q_e.append(dv)
                if t_cur is dict:
                    continue
            elif any(_is_obj_in(b, (torch.Tensor, types.ModuleType, type)) for b in cur_mro):
                continue
            elif np_m_e is not None and any(b is np_m_e.ndarray for b in cur_mro):
                if cur.dtype.hasobject:
                    q_e.extend(cur.flat)
                continue
            elif np_m_e is not None and any(b is np_m_e.void for b in cur_mro):
                if cur.dtype.names:
                    for fn_e in cur.dtype.names:
                        q_e.append(cur[fn_e])
                continue
            elif np_m_e is not None and any(b is np_m_e.generic for b in cur_mro):
                continue
            else:
                dc_fields_e = _static_cls_attr(t_cur, "__dataclass_fields__", None)
                if type(dc_fields_e) is dict:
                    _m_e = object()
                    for fn_e in dc_fields_e.keys():
                        fv_e = _safe_dc_field(cur, fn_e, _m_e)
                        if fv_e is not _m_e:
                            q_e.append(fv_e)
            try:
                cd_e = object.__getattribute__(cur, "__dict__")
            except AttributeError:
                cd_e = None
            if type(cd_e) is dict:
                for dk, dv in _static_dict_items(cd_e):
                    q_e.append(dk)
                    q_e.append(dv)
            for cls_mro_e in cur_mro:
                mro_de = _safe_cls_dict(cls_mro_e)
                slots_e = mro_de.get("__slots__", ())
                if type(slots_e) is str:
                    slots_e = (slots_e,)
                for sname_e in slots_e:
                    if sname_e in ("__dict__", "__weakref__"):
                        continue
                    desc_e = mro_de.get(sname_e)
                    if type(desc_e) is types.MemberDescriptorType:
                        try:
                            q_e.append(desc_e.__get__(cur, t_cur))
                        except AttributeError:
                            pass
        return False

    for cell in root_fn.__closure__ or ():
        try:
            cv = cell.cell_contents
        except ValueError:
            continue
        if _tree_has_unsafe_escape(cv):
            return True
    for dv in _static_seq_iter(root_fn.__defaults__ or ()):
        if _tree_has_unsafe_escape(dv):
            return True
    for _, dv in _static_dict_items(root_fn.__kwdefaults__):
        if _tree_has_unsafe_escape(dv):
            return True

    fn_globs = root_fn.__globals__ if type(root_fn.__globals__) is dict else {}

    def _scan_code(co: types.CodeType) -> bool:
        cid = id(co)
        if cid in seen_codes:
            return False
        seen_codes.add(cid)
        instrs = list(dis.get_instructions(co))
        for idx_i, ins in enumerate(instrs):
            opn = ins.opname
            arg = ins.argval
            if opn in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_GLOBAL", "LOAD_NAME", "LOAD_DEREF") and type(arg) is str:
                if arg in _UNSAFE_DYNAMIC_ESCAPE_NAMES:
                    return True
                if opn in ("LOAD_GLOBAL", "LOAD_NAME") and arg in fn_globs:
                    gval = fn_globs[arg]
                    if gval is getattr and arg == "getattr":
                        # Explicit `from builtins import getattr` is validated below by the direct-literal check.
                        pass
                    elif _tree_has_unsafe_escape(gval):
                        return True
                if arg == "getattr":
                    literal: str | None = literal_getattr(instrs, idx_i)
                    if literal is None or literal in _UNSAFE_DYNAMIC_ESCAPE_NAMES:
                        return True
        for cc in co.co_consts:
            if isinstance(cc, types.CodeType) and _scan_code(cc):
                return True
        return False

    return _scan_code(root_fn.__code__)


def _fn_bytecode_unisolated(fn: types.FunctionType, owner_cls: type | None = None) -> bool:
    """Delegate function bytecode/globals/imports/attr-writes safety inspection to bench.py's audited engine."""
    dummy_cells = tuple(types.CellType(None) for _ in (fn.__closure__ or ())) or None
    shell = types.FunctionType(fn.__code__, fn.__globals__, fn.__name__, None, dummy_cells)
    shell.__module__ = fn.__module__
    uniso, _ = _inspect_fn_unisolated_and_writes(
        shell, owner_cls, allow_input_param_writes=False, allow_freevar_cell_writes=True
    )
    if uniso:
        return True
    return _code_has_unsafe_dynamic_attr_escape(fn)


def _is_safe_immutable_identity(obj: Any) -> bool:
    return bool(_is_strictly_immutable(obj))

def _is_safe_type_hint_annotation(obj: Any, _seen: set[int] | None = None) -> bool:
    if _type_is_any(obj, _PRIMITIVE_IMM_TYPES):
        return True
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return True
    seen.add(oid)
    if isinstance(obj, type):
        return not _class_has_unisolated_state(obj)
    union_t = getattr(types, "UnionType", ())
    if isinstance(obj, types.GenericAlias) or (union_t and isinstance(obj, union_t)):
        orig = getattr(obj, "__origin__", None)
        if orig is not None and not _is_safe_type_hint_annotation(orig, seen):
            return False
        return all(_is_safe_type_hint_annotation(a, seen) for a in getattr(obj, "__args__", ()))
    if str(getattr(type(obj), "__module__", "") or "") == "typing":
        orig = getattr(obj, "__origin__", None)
        if orig is not None and not _is_safe_type_hint_annotation(orig, seen):
            return False
        meta = getattr(obj, "__metadata__", None)
        if meta is not None and not all(_is_safe_type_hint_annotation(m, seen) for m in meta):
            return False
        args_t = getattr(obj, "__args__", ())
        if isinstance(args_t, tuple):
            return all(_is_safe_type_hint_annotation(a, seen) for a in args_t)
        return True
    if obj is Ellipsis:
        return True
    return False

def _has_custom_getattribute(obj: Any) -> bool:
    cls = type(obj)
    meta = type(cls)
    if meta is not type:
        if type(meta) is not type:
            return True
        try:
            meta_mro = type.__getattribute__(meta, "__mro__")
        except Exception:
            return True
        meta_ga = None
        for mb in meta_mro:
            try:
                mb_dict = object.__getattribute__(mb, "__dict__")
            except Exception:
                return True
            if "__getattr__" in mb_dict:
                return True
        for mb in meta_mro:
            try:
                mb_dict = object.__getattribute__(mb, "__dict__")
            except Exception:
                return True
            if "__getattribute__" in mb_dict:
                meta_ga = mb_dict["__getattribute__"]
                break
        if not _is_obj_in(meta_ga, (type.__getattribute__, object.__getattribute__)):
            return True
    try:
        cls_mro = type.__getattribute__(cls, "__mro__")
    except Exception:
        return True
    ga = None
    for b in cls_mro:
        b_meta = type(b)
        if b_meta is not type:
            if type(b_meta) is not type:
                return True
            try:
                bm_mro = type.__getattribute__(b_meta, "__mro__")
            except Exception:
                return True
            for bm in bm_mro:
                try:
                    bm_dict = object.__getattribute__(bm, "__dict__")
                except Exception:
                    return True
                if "__getattr__" in bm_dict:
                    return True
            for bm in bm_mro:
                try:
                    bm_dict = object.__getattribute__(bm, "__dict__")
                except Exception:
                    return True
                if "__getattribute__" in bm_dict:
                    if not _is_obj_in(bm_dict["__getattribute__"], (type.__getattribute__, object.__getattribute__)):
                        return True
                    break
        try:
            b_dict = object.__getattribute__(b, "__dict__")
        except Exception:
            return True
        if "__getattr__" in b_dict:
            if not (b is nn.Module and b_dict["__getattr__"] is nn.Module.__getattr__):
                return True
        if ga is None and "__getattribute__" in b_dict:
            ga = b_dict["__getattribute__"]
    if ga is object.__getattribute__:
        return False
    if isinstance(ga, types.WrapperDescriptorType):
        owner_t = getattr(ga, "__objclass__", None)
        try:
            owner_mod = str(type.__getattribute__(owner_t, "__module__") or "") if isinstance(owner_t, type) else ""
        except Exception:
            owner_mod = ""
        if (
            _is_obj_in(owner_t, (object, dict, list, tuple, set, frozenset, str, bytes, int, float, complex, bool, type(None), slice, range, Fraction, Decimal, functools.partial, types.FunctionType, types.MethodType, types.BuiltinFunctionType, types.ModuleType, type))
            or (isinstance(owner_t, type) and issubclass(owner_t, torch.Tensor))
            or owner_mod in ("builtins", "collections", "_collections", "decimal", "fractions", "functools", "numpy", "torch", "torch.nn", "torch.nn.modules.module", "torch.nn.parameter", "re", "weakref")
            or owner_mod.startswith("numpy.")
        ):
            return False
    return True

def _collect_stateful_ids(root: Any) -> tuple[set[int], bool]:
    out_ids: set[int] = set()
    seen: set[int] = set()
    has_custom_ga = False
    q: list[Any] = [root]
    while q:
        cur = q.pop()
        cid = id(cur)
        if cid in seen:
            continue
        seen.add(cid)
        if _has_custom_getattribute(cur):
            has_custom_ga = True
            out_ids.add(cid)
            try:
                cur_dict = object.__getattribute__(cur, "__dict__")
            except AttributeError:
                cur_dict = None
            if isinstance(cur_dict, dict):
                q.extend(v_d for _, v_d in _static_dict_items(cur_dict))
            q.extend(v for _, v in _iter_slot_values(cur))
            continue
        if (
            isinstance(cur, (types.ModuleType, type, types.FunctionType))
            or _type_is_any(cur, _PRIMITIVE_IMM_TYPES)
            or torch.is_tensor(cur)
            or _is_safe_immutable_identity(cur)
        ):
            continue
        if isinstance(cur, types.BuiltinFunctionType):
            b_s = getattr(cur, "__self__", None)
            if b_s is None or isinstance(b_s, (types.ModuleType, type)):
                continue
        if isinstance(cur, (tuple, frozenset)):
            if not _type_is_any(cur, (tuple, frozenset)):
                out_ids.add(cid)
            q.extend(_static_seq_iter(cur))
            if _type_is_any(cur, (tuple, frozenset)):
                continue
        elif isinstance(cur, (list, set, collections.deque)):
            out_ids.add(cid)
            q.extend(_static_seq_iter(cur))
            if _type_is_any(cur, (list, set, collections.deque)):
                continue
        elif isinstance(cur, dict):
            out_ids.add(cid)
            if isinstance(cur, collections.defaultdict):
                try:
                    df_cur = object.__getattribute__(cur, "default_factory")
                except Exception:
                    df_cur = None
                if df_cur is not None:
                    q.append(df_cur)
            for dk_c, dv_c in _static_dict_items(cur):
                q.append(dk_c)
                q.append(dv_c)
            if _type_is_any(cur, (dict, collections.defaultdict, collections.OrderedDict)):
                continue
        else:
            out_ids.add(cid)
        try:
            cur_dict = object.__getattribute__(cur, "__dict__")
        except AttributeError:
            cur_dict = None
        if isinstance(cur_dict, dict):
            q.extend(v_d for _, v_d in _static_dict_items(cur_dict))
        q.extend(v for _, v in _iter_slot_values(cur))
    return out_ids, has_custom_ga
