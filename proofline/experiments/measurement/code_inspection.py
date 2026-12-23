"""Inspect writes and shared state reachable from Python functions and classes."""

from __future__ import annotations

import collections
import dataclasses
import dis
import functools
import gc
import sys
import types
import typing
from typing import Any

import torch
import torch.nn as nn

from proofline.experiments.measurement.annotations import function_annotations
from proofline.experiments.measurement.bytecode import (
    DOUBLE_LOADS,
    LOCAL_LOADS,
    assigned_locals,
    literal_getattr,
    receiver,
)
from proofline.experiments.measurement.copy_policy import (
    _EXACT_SAFE_COPY_TYPES,
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
    _UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS,
    _is_exact_immutable_scalar,
    _is_safe_std_module,
    _is_safe_unbound_builtin,
    _is_strictly_immutable,
    _is_trusted_immutable_type,
    _is_trusted_module_obj,
    _np_dtype_has_unsafe_metadata,
)
from proofline.experiments.measurement.inspection import (
    _iter_instance_attr_items,
    _iter_numpy_object_elements,
    _static_dict_items,
    _static_named_modules,
    _static_namedtuple_fields,
    _static_seq_iter,
)
from proofline.experiments.measurement.type_inspection import (
    _has_custom_metaclass_getattribute,
    _is_clean_namedtuple_class,
    _safe_type_mro,
)

_SAFE_TORCH_CLASS_ATTRS = frozenset(
    {
        "__constants__",
        "__annotations__",
        "_parameters",
        "_buffers",
        "_modules",
        "dump_patches",
        "T_destination",
        "call_super_init",
        "training",
    }
)


_SAFE_NON_CALLABLE_CLASS_DUNDERS = frozenset(
    {
        "__module__",
        "__doc__",
        "__qualname__",
        "__dict__",
        "__weakref__",
        "__annotations__",
        "__annotations_cache__",
        "__slots__",
        "__firstlineno__",
        "__static_attributes__",
        "__match_args__",
        "__orig_bases__",
        "__parameters__",
        "__type_params__",
        "__abstractmethods__",
        "__abc_impl",
        "__slotnames__",
        "__dataclass_fields__",
        "__dataclass_params__",
    }
)


_UNSAFE_SHARED_META_ATTRS = frozenset(
    {
        "__builtins__",
        "__dict__",
        "__annotations__",
        "__annotations_cache__",
        "__annotate__",
        "__annotate_func__",
        "__classdict__",
        "__classdictcell__",
        "__slotnames__",
        "__dataclass_fields__",
        "__dataclass_params__",
        "_member_names_",
        "_member_map_",
        "_value2member_map_",
        "_hashable_values_",
        "_unhashable_values_",
        "_unhashable_values_map_",
        "__func__",
        "__globals__",
        "__closure__",
        "__defaults__",
        "__kwdefaults__",
        "__code__",
        "__getattribute__",
        "__getattr__",
        "__subclasses__",
        "__loader__",
        "__spec__",
        "__all__",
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
    }
)


_CALL_OPNAMES = frozenset(
    {"CALL", "CALL_KW", "CALL_FUNCTION", "CALL_FUNCTION_KW", "CALL_FUNCTION_EX", "CALL_METHOD"}
)


def _is_safe_type_annotation(val: Any, _seen: set[int] | None = None) -> bool:
    """Strictly validate that a type annotation / generic metadata entry contains NO mutable containers or mutable user state."""
    if (
        val is None
        or val is Ellipsis
        or any(type(val) is t for t in (str, int, float, bool, bytes))
        or isinstance(val, type)
        or type(val) is typing.ForwardRef
    ):
        return True
    seen = _seen if _seen is not None else set()
    vid = id(val)
    if vid in seen:
        return True
    seen.add(vid)
    if type(val) is tuple or type(val) is frozenset:
        return all(_is_safe_type_annotation(x, seen) for x in val)
    if isinstance(val, (types.GenericAlias, getattr(types, "UnionType", ()))):
        args = getattr(val, "__args__", ())
        return isinstance(args, tuple) and all(_is_safe_type_annotation(x, seen) for x in args)
    if isinstance(val, types.FunctionType) and str(getattr(val, "__module__", "") or "") in (
        "typing",
        "typing_extensions",
    ):
        return not any(
            not (
                _is_strictly_immutable(av)
                or (
                    isinstance(av, types.FunctionType)
                    and str(getattr(av, "__module__", "") or "") in ("typing", "typing_extensions")
                )
            )
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False)
        )
    t_mod = str(getattr(type(val), "__module__", "") or "")
    if t_mod in ("typing", "collections.abc", "typing_extensions"):
        args = getattr(val, "__args__", None)
        if args is not None and not (
            isinstance(args, tuple) and all(_is_safe_type_annotation(x, seen) for x in args)
        ):
            return False
        meta = getattr(val, "__metadata__", None)
        if meta is not None and not (
            isinstance(meta, tuple)
            and all(_is_strictly_immutable(x) or _is_safe_type_annotation(x, seen) for x in meta)
        ):
            return False
        return True
    return _is_strictly_immutable(val)


def _is_safe_annotations_dict(ann: Any) -> bool:
    if ann is None:
        return True
    if type(ann) is not dict:
        return False
    return all(type(k) is str and _is_safe_type_annotation(v) for k, v in _static_dict_items(ann))


def _namedtuple_annotation_code() -> tuple[types.CodeType, ...]:
    """Find the two stdlib resolvers for stringized and lazy NamedTuple fields."""
    meta: Any = getattr(typing, "NamedTupleMeta", None)
    factories: tuple[object, ...] = (
        getattr(typing, "_make_eager_annotate", None),
        getattr(meta, "__new__", None),
    )
    return tuple(
        code
        for factory in factories
        if isinstance(factory, types.FunctionType) and factory.__globals__ is vars(typing)
        for code in factory.__code__.co_consts
        if isinstance(code, types.CodeType) and code.co_name == "annotate"
    )


_NAMEDTUPLE_ANNOTATORS: tuple[types.CodeType, ...] = _namedtuple_annotation_code()


def _is_namedtuple_annotator(fn: object, cls: type) -> bool:
    if not isinstance(fn, types.FunctionType) or fn.__globals__ is not vars(typing):
        return False
    if not any(fn.__code__ is code for code in _NAMEDTUPLE_ANNOTATORS):
        return False
    constructor: object = vars(cls).get("__new__")
    if not isinstance(constructor, staticmethod) or getattr(constructor.__func__, "__annotate__", None) is not fn:
        return False
    if vars(fn) or fn.__defaults__ or fn.__kwdefaults__ or not _is_safe_annotations_dict(function_annotations(fn)):
        return False
    namespace_cell: object = vars(cls).get("__classdictcell__")
    for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
        try:
            captured: object = cell.cell_contents
        except ValueError:
            return False
        if name == "original_annotate":
            # The compiler-created resolver refers to the original class
            # namespace, before NamedTupleMeta builds the actual tuple class.
            if not isinstance(captured, types.FunctionType) or captured.__code__.co_name != "__annotate__":
                return False
            if namespace_cell is not None:
                # NamedTupleMeta preserves the compiler's namespace cell. It
                # must be the same cell held by the original resolver, not
                # an arbitrary mutable value attached under the reserved name.
                cells: dict[str, types.CellType] = dict(zip(captured.__code__.co_freevars, captured.__closure__ or ()))
                if not isinstance(namespace_cell, types.CellType) or cells.get("__classdict__") is not namespace_cell:
                    return False
                try:
                    namespace: object = namespace_cell.cell_contents
                except ValueError:
                    return False
                if type(namespace) is not dict or namespace.get("__annotate_func__") is not captured:
                    return False
                namespace_cell = None
        elif name not in ("checked_types", "types") or not _is_safe_annotations_dict(captured):
            return False
    return namespace_cell is None


_FIELD_METADATA_TYPE: type = type(dataclasses.field().metadata)


def _is_safe_class_metadata_dunder(attr_name: str, attr_val: Any) -> bool:
    """Validate content of whitelisted class metadata dunders instead of blindly skipping by name."""
    if attr_name in ("__module__", "__qualname__"):
        return type(attr_val) is str
    if attr_name == "__doc__":
        # 3.15 dataclasses install one lazy doc descriptor. Inspect its
        # identity instead of rendering a signature and evaluating hints.
        return attr_val is None or type(attr_val) is str or attr_val is getattr(dataclasses, "_auto_docstring", None)
    if attr_name == "__firstlineno__":
        return type(attr_val) is int
    if attr_name in ("__slots__", "__static_attributes__", "__match_args__"):
        if type(attr_val) is str:
            return True
        if type(attr_val) is tuple:
            return all(type(x) is str for x in attr_val)
        return False
    if attr_name == "__abstractmethods__":
        return type(attr_val) is frozenset and all(type(x) is str for x in attr_val)
    if attr_name == "__abc_impl":
        return str(getattr(type(attr_val), "__module__", "") or "") in ("_abc", "abc")
    if attr_name in ("__orig_bases__", "__parameters__", "__type_params__"):
        return type(attr_val) is tuple and all(_is_safe_type_annotation(x) for x in attr_val)
    if attr_name in ("__annotations__", "__annotations_cache__"):
        return _is_safe_annotations_dict(attr_val)
    if attr_name == "__slotnames__":
        return type(attr_val) is list and all(type(x) is str for x in attr_val)
    if attr_name == "__dataclass_params__":
        return type(attr_val).__name__ == "_DataclassParams" and type(attr_val).__module__ == "dataclasses"
    if attr_name == "__dataclass_fields__":
        if type(attr_val) is not dict:
            return False
        for fk, fv in _static_dict_items(attr_val):
            if type(fk) is not str or type(fv) is not dataclasses.Field:
                return False
            if fv.default is not dataclasses.MISSING and not _is_strictly_immutable(fv.default):
                return False
            if fv.default_factory is not dataclasses.MISSING:
                return False
            if not _is_safe_type_annotation(fv.type):
                return False
            meta = getattr(fv, "metadata", None)
            if meta is not None:
                # The stdlib moved from mappingproxy to frozendict in 3.15.
                if type(meta) is not _FIELD_METADATA_TYPE and not isinstance(meta, (dict, types.MappingProxyType)):
                    return False
                if not all(type(mk) is str and _is_strictly_immutable(mv) for mk, mv in meta.items()):
                    return False
        return True
    return False


def _is_genuine_std_function(fn: Any) -> bool:
    raw = fn.__func__ if isinstance(fn, (classmethod, staticmethod)) else fn
    if not isinstance(raw, types.FunctionType):
        return False
    mod_name = str(getattr(raw, "__module__", "") or "")
    mod_obj = sys.modules.get(mod_name) if _is_safe_std_module(mod_name) else None
    return bool(
        mod_obj is not None
        and _is_trusted_module_obj(mod_obj)
        and getattr(raw, "__globals__", None) is vars(mod_obj)
    )


def _is_safe_torch_class_attr(attr_name: str, attr_val: Any) -> bool:
    if attr_name == "__constants__":
        return isinstance(attr_val, (list, tuple)) and all(type(x) is str for x in attr_val)
    if attr_name == "__annotations__":
        return _is_safe_annotations_dict(attr_val)
    if attr_name == "T_destination":
        return type(attr_val).__name__ == "TypeVar" and type(attr_val).__module__ == "typing"
    if attr_name in ("dump_patches", "call_super_init", "training"):
        return type(attr_val) is bool
    if attr_name in ("_parameters", "_buffers", "_modules"):
        return attr_val is None or isinstance(attr_val, (types.GetSetDescriptorType, types.MemberDescriptorType))
    return False


def _inspect_fn_unisolated_and_writes(
    fn: Any,
    owner_cls: type | None,
    _seen: dict[tuple[int, bool, bool], tuple[bool, bool]] | None = None,
    *,
    allow_input_param_writes: bool = False,
    allow_freevar_cell_writes: bool = False,
    _cls_seen: set[int] | None = None,
) -> tuple[bool, bool]:
    """Return `(unisolated, does_attr_write)` auditing function attrs, annotations, closures, defaults, globals, shared metadata escapes, AND non-entrypoint param attr writes."""
    is_classmethod = isinstance(fn, classmethod)
    is_staticmethod = isinstance(fn, staticmethod)
    if isinstance(fn, (classmethod, staticmethod)):
        raw_f = fn.__func__
        for wak, wav in _iter_instance_attr_items(fn, skip_nn_internal=False):
            if wak in ("__func__", "__wrapped__") and wav is raw_f:
                continue
            if wak == "__annotations__" and _is_safe_annotations_dict(wav):
                continue
            if (
                wak == "__annotate__"
                and isinstance(raw_f, types.FunctionType)
                and wav is getattr(raw_f, "__annotate__", None)
            ):
                continue
            if not _is_strictly_immutable(wav):
                return True, True
        fn = raw_f
    if not isinstance(fn, types.FunctionType):
        # Fail closed on non-function callables/descriptors (e.g. `forward = SharedForward()` or `staticmethod(SharedForward())`.)
        return True, True
    seen = _seen if _seen is not None else {}
    fid_key = (id(fn), bool(allow_input_param_writes), bool(allow_freevar_cell_writes))
    if fid_key in seen:
        return seen[fid_key]
    seen[fid_key] = (False, False)

    # Audit ALL custom attributes attached to the Python function object itself (e.g. `Model.forward.history = []`.)
    for _, fn_av in _iter_instance_attr_items(fn, skip_nn_internal=False):
        if not _is_strictly_immutable(fn_av):
            seen[fid_key] = (True, True)
            return True, True
    if not _is_safe_annotations_dict(function_annotations(fn)):
        seen[fid_key] = (True, True)
        return True, True

    has_user_class_closure = False
    if fn.__closure__ is not None:
        freevars = fn.__code__.co_freevars
        for vname, cell in zip(freevars, fn.__closure__):
            try:
                val = cell.cell_contents
            except ValueError:
                seen[fid_key] = (True, True)
                return True, True
            if vname == "__class__" and owner_cls is not None and val is owner_cls:
                continue
            # Like __class__, the compiler's PEP 649 cell points back to the
            # class being inspected. A foreign namespace is still shared state.
            if (
                vname == "__classdict__"
                and owner_cls is not None
                and fn.__code__.co_name == "__annotate__"
                and vars(owner_cls).get("__annotate_func__") is fn
                and any(val is ref for ref in gc.get_referents(vars(owner_cls)))
            ):
                continue
            if type(val) is type and not _class_has_unisolated_state(val, _cls_seen=_cls_seen):
                has_user_class_closure = True
                continue
            if not _is_strictly_immutable(val):
                seen[fid_key] = (True, True)
                return True, True
        # Reject `nonlocal` writes (`STORE_DEREF`/`DELETE_DEREF`) targeting external freevars across nested code objects
        ext_freevars_root = set(fn.__code__.co_freevars)
        if ext_freevars_root and not allow_freevar_cell_writes:
            deref_stack: list[tuple[types.CodeType, set[str]]] = [(fn.__code__, ext_freevars_root)]
            while deref_stack:
                co_d, cur_ext = deref_stack.pop()
                for instr in dis.get_instructions(co_d):
                    if instr.opname in ("STORE_DEREF", "DELETE_DEREF"):
                        if not isinstance(instr.argval, str) or instr.argval in cur_ext:
                            seen[fid_key] = (True, True)
                            return True, True
                shadowed = set(co_d.co_cellvars) | set(co_d.co_varnames)
                for c_const in co_d.co_consts:
                    if isinstance(c_const, types.CodeType):
                        child_ext = (cur_ext - shadowed) & set(c_const.co_freevars)
                        if child_ext:
                            deref_stack.append((c_const, child_ext))
    if fn.__defaults__:
        for dv in fn.__defaults__:
            if not _is_strictly_immutable(dv):
                seen[fid_key] = (True, True)
                return True, True
    if fn.__kwdefaults__:
        for dv in fn.__kwdefaults__.values():
            if not _is_strictly_immutable(dv):
                seen[fid_key] = (True, True)
                return True, True

    fn_does_write = False
    if not _is_genuine_std_function(fn):
        fn_globs = getattr(fn, "__globals__", None)
        if isinstance(fn_globs, dict):
            code_stack: list[tuple[types.CodeType, bool]] = [(fn.__code__, is_classmethod)]
            while code_stack:
                co, co_is_cm = code_stack.pop()
                for c_const in co.co_consts:
                    if isinstance(c_const, types.CodeType):
                        code_stack.append((c_const, False))
                instrs = list(dis.get_instructions(co))
                has_attr_write = False
                has_non_param_attr_write = False
                has_other_param_attr_write = False
                written_other_params: set[str] = set()
                has_attr_write_builtin = False
                has_trusted_module_ref = False
                has_class_ref = co_is_cm
                callee_writes_attr = False
                has_user_helper_ref = False
                has_dyn_attr_builtin = False
                total_calls = 0
                safe_class_builtin_calls = 0
                # Compute unreassigned parameter names so `self.y = ...` stays distinct from shared/function attr writes; non-`self` param writes only permitted on root entrypoint.
                n_params_co = int(co.co_argcount) + int(co.co_kwonlyargcount)
                param_names_co = (
                    set(co.co_varnames[:n_params_co])
                    if (co is fn.__code__ and not co_is_cm and not is_staticmethod)
                    else set()
                )
                self_param_name = (
                    co.co_varnames[0]
                    if (co is fn.__code__ and not co_is_cm and not is_staticmethod and n_params_co >= 1)
                    else None
                )
                unreassigned_params: set[str] = param_names_co - assigned_locals(instrs)
                for idx_i, instr in enumerate(instrs):
                    opn = instr.opname
                    arg = instr.argval
                    if opn in ("STORE_GLOBAL", "DELETE_GLOBAL", "IMPORT_NAME"):
                        # Reject global writes AND in-function `import` statements (which introduce live module objects via locals).
                        seen[fid_key] = (True, True)
                        return True, True
                    if opn in _CALL_OPNAMES:
                        total_calls += 1
                    if opn in ("STORE_ATTR", "DELETE_ATTR"):
                        has_attr_write = True
                        recv_param_name: str | None = None
                        if idx_i > 0 and unreassigned_params:
                            p_ins = instrs[idx_i - 1]
                            recv_param_name = receiver(p_ins, unreassigned_params)
                            if (
                                opn == "STORE_ATTR"
                                and idx_i >= 5
                                and p_ins.opname in ("SWAP", "ROT_TWO")
                                and (p_ins.opname == "ROT_TWO" or p_ins.argval == 2)
                                and instrs[idx_i - 2].opname.startswith(("BINARY_OP", "INPLACE_"))
                            ):
                                for j_aug in range(idx_i - 3, max(-1, idx_i - 16), -1):
                                    ji = instrs[j_aug]
                                    if (
                                        ji.is_jump_target
                                        or ji.opname
                                        in (
                                            "STORE_ATTR",
                                            "DELETE_ATTR",
                                            "STORE_SUBSCR",
                                            "LOAD_GLOBAL",
                                            "IMPORT_NAME",
                                        )
                                        or ji.opname in _CALL_OPNAMES
                                    ):
                                        break
                                    if ji.opname == "LOAD_ATTR" and ji.argval == arg and j_aug >= 2:
                                        c_ins = instrs[j_aug - 1]
                                        r_ins = instrs[j_aug - 2]
                                        copy_ok = (c_ins.opname == "DUP_TOP") or (
                                            c_ins.opname == "COPY" and c_ins.argval == 1
                                        )
                                        if copy_ok:
                                            recv_param_name = receiver(r_ins, unreassigned_params)
                                        break
                        if recv_param_name is None:
                            has_non_param_attr_write = True
                        elif self_param_name is not None and recv_param_name == self_param_name:
                            pass
                        else:
                            has_other_param_attr_write = True
                            written_other_params.add(recv_param_name)
                    elif opn in ("LOAD_ATTR", "LOAD_METHOD") and arg in _UNSAFE_SHARED_META_ATTRS:
                        seen[fid_key] = (True, True)
                        return True, True
                    elif opn in ("LOAD_ATTR", "LOAD_METHOD") and arg in _UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS:
                        seen[fid_key] = (True, True)
                        return True, True
                    elif opn in ("LOAD_ATTR", "LOAD_METHOD") and arg in (
                        "getattr",
                        "setattr",
                        "delattr",
                        "attrgetter",
                    ):
                        has_dyn_attr_builtin = True
                        if arg in ("setattr", "delattr"):
                            has_attr_write = True
                            has_attr_write_builtin = True
                    elif opn in ("LOAD_ATTR", "LOAD_METHOD") and arg in ("__setattr__", "__delattr__"):
                        has_attr_write = True
                        has_attr_write_builtin = True
                    elif opn in ("LOAD_ATTR", "LOAD_METHOD") and arg in (
                        "__class__",
                        "__bases__",
                        "__mro__",
                        "__subclasses__",
                    ):
                        has_class_ref = True
                    elif opn == "LOAD_DEREF" and arg == "__class__":
                        prev_is_super = any(
                            instrs[j].opname == "LOAD_GLOBAL" and instrs[j].argval == "super"
                            for j in range(max(0, idx_i - 2), idx_i)
                        )
                        if not prev_is_super:
                            has_class_ref = True
                    elif opn in ("LOAD_GLOBAL", "LOAD_NAME"):
                        gname = arg
                        if not isinstance(gname, str):
                            continue
                        if gname in ("getattr", "setattr", "delattr", "attrgetter"):
                            has_dyn_attr_builtin = True
                        if gname in ("setattr", "delattr"):
                            has_attr_write = True
                            has_attr_write_builtin = True
                        if gname == "type":
                            has_class_ref = True
                            safe_class_builtin_calls += 1
                        elif gname in ("isinstance", "issubclass", "super"):
                            safe_class_builtin_calls += 1
                        if gname in fn_globs:
                            gval = fn_globs[gname]
                            if isinstance(gval, types.ModuleType) and _is_trusted_module_obj(gval):
                                has_trusted_module_ref = True
                                continue
                            if (
                                callable(gval)
                                and getattr(gval, "__name__", None) in _UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS
                            ):
                                seen[fid_key] = (True, True)
                                return True, True
                            if _is_strictly_immutable(gval):
                                continue
                            if isinstance(gval, types.FunctionType):
                                gmod = str(getattr(gval, "__module__", "") or "")
                                gmod_obj = sys.modules.get(gmod) if _is_safe_std_module(gmod) else None
                                is_genuine_std_fn = bool(
                                    gmod_obj is not None
                                    and _is_trusted_module_obj(gmod_obj)
                                    and getattr(gval, "__globals__", None) is vars(gmod_obj)
                                )
                                if is_genuine_std_fn:
                                    if gval.__closure__ is not None:
                                        try:
                                            if any(
                                                not _is_strictly_immutable(c.cell_contents)
                                                for c in gval.__closure__
                                            ):
                                                seen[fid_key] = (True, True)
                                                return True, True
                                        except ValueError:
                                            seen[fid_key] = (True, True)
                                            return True, True
                                    continue
                                has_user_helper_ref = True
                                g_uniso, g_writes = _inspect_fn_unisolated_and_writes(
                                    gval, None, seen, allow_input_param_writes=False
                                )
                                if g_uniso:
                                    seen[fid_key] = (True, True)
                                    return True, True
                                if g_writes:
                                    callee_writes_attr = True
                                continue
                            seen[fid_key] = (True, True)
                            return True, True
                        elif gname in ("globals", "eval", "exec", "__import__", "vars"):
                            seen[fid_key] = (True, True)
                            return True, True
                if has_dyn_attr_builtin and any(
                    isinstance(cc, str)
                    and (cc in _UNSAFE_SHARED_META_ATTRS or cc in _UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS)
                    for cc in co.co_consts
                ):
                    seen[fid_key] = (True, True)
                    return True, True
                if has_dyn_attr_builtin:
                    # Reject obfuscated/dynamic getattr/attrgetter (e.g. getattr(fn, '__glo' + 'bals__')) while
                    # permitting static non-dunder literal getattr(<simple var>, 'attr'[, simple_default]).
                    for idx_g, ins_g in enumerate(instrs):
                        if ins_g.opname in (
                            "LOAD_ATTR",
                            "LOAD_METHOD",
                            "LOAD_GLOBAL",
                            "LOAD_NAME",
                            "LOAD_DEREF",
                        ) and ins_g.argval in (
                            "attrgetter",
                            "methodcaller",
                            "setitem",
                            "delitem",
                        ):
                            seen[fid_key] = (True, True)
                            return True, True
                        if (
                            ins_g.opname in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_GLOBAL", "LOAD_NAME", "LOAD_DEREF")
                            and ins_g.argval == "getattr"
                        ):
                            literal: str | None = literal_getattr(instrs, idx_g)
                            if literal is None or literal in _UNSAFE_SHARED_META_ATTRS or literal in _UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS:
                                seen[fid_key] = (True, True)
                                return True, True
                if has_attr_write or callee_writes_attr:
                    fn_does_write = True
                if has_other_param_attr_write:
                    other_param_ok = (
                        allow_input_param_writes
                        and (owner_cls is not None)
                        and issubclass(owner_cls, nn.Module)
                        and (not is_classmethod)
                        and (not is_staticmethod)
                        and (co is fn.__code__)
                        and fn.__name__ in ("forward", "__call__")
                        and self_param_name is not None
                        and (not has_dyn_attr_builtin)
                        and (not has_user_helper_ref)
                        and (not has_class_ref)
                        and (not has_user_class_closure)
                    )
                    if other_param_ok and (fn.__defaults__ or fn.__kwdefaults__):
                        pos_names = list(co.co_varnames[: int(co.co_argcount)])
                        if fn.__defaults__:
                            n_def = len(fn.__defaults__)
                            for pn_d, dv_d in zip(pos_names[-n_def:], fn.__defaults__):
                                if pn_d in written_other_params and isinstance(dv_d, (types.ModuleType, type)):
                                    other_param_ok = False
                                    break
                        if other_param_ok and fn.__kwdefaults__:
                            for pn_d, dv_d in fn.__kwdefaults__.items():
                                if pn_d in written_other_params and isinstance(dv_d, (types.ModuleType, type)):
                                    other_param_ok = False
                                    break
                    if other_param_ok:
                        for idx_s, ins_s in enumerate(instrs):
                            if ins_s.opname in ("LOAD_ATTR", "LOAD_METHOD") and ins_s.argval in (
                                "forward",
                                "__call__",
                                fn.__name__,
                            ):
                                other_param_ok = False
                                break
                            if ins_s.opname in ("LOAD_GLOBAL", "LOAD_DEREF") and ins_s.argval in (
                                "forward",
                                "__call__",
                                fn.__name__,
                            ):
                                other_param_ok = False
                                break
                            if ins_s.opname in LOCAL_LOADS and ins_s.argval == self_param_name:
                                nxt_op = instrs[idx_s + 1].opname if (idx_s + 1 < len(instrs)) else ""
                                if nxt_op not in ("LOAD_ATTR", "LOAD_METHOD", "STORE_ATTR", "DELETE_ATTR"):
                                    other_param_ok = False
                                    break
                            if (
                                (ins_s.opname in DOUBLE_LOADS or ins_s.opname == "STORE_FAST_LOAD_FAST")
                                and isinstance(ins_s.argval, tuple)
                                and self_param_name in ins_s.argval
                            ):
                                other_param_ok = False
                                break
                    if not other_param_ok:
                        seen[fid_key] = (True, True)
                        return True, True
                # Reject standalone helpers (`owner_cls is None`) or nested/method bytecode performing non-`self` / callee attribute writes (catches shared function object mutation.)
                if (
                    has_non_param_attr_write
                    or has_attr_write_builtin
                    or callee_writes_attr
                    or (owner_cls is None and has_attr_write)
                    or (
                        has_dyn_attr_builtin
                        and any(isinstance(cc, str) and cc in ("__setattr__", "__delattr__") for cc in co.co_consts)
                    )
                ):
                    seen[fid_key] = (True, True)
                    return True, True
                # If a code object references a writable trusted module namespace (e.g. `torch`, `numpy`) AND performs a non-parameter attribute write, `setattr`/`delattr`, dynamic `getattr`/`attrgetter`, or calls a writing helper -> refuse strong isolation!
                if has_trusted_module_ref and (
                    has_non_param_attr_write or has_attr_write_builtin or callee_writes_attr or has_dyn_attr_builtin
                ):
                    seen[fid_key] = (True, True)
                    return True, True
                if has_user_class_closure and has_dyn_attr_builtin:
                    seen[fid_key] = (True, True)
                    return True, True
                # If a code object obtains a class reference AND performs attribute writes, calls a writing/user helper, or escapes the class ref into any non-type/isinstance call -> refuse strong isolation.
                if has_class_ref and (
                    has_attr_write
                    or callee_writes_attr
                    or has_user_helper_ref
                    or (total_calls > safe_class_builtin_calls)
                ):
                    seen[fid_key] = (True, True)
                    return True, True
    seen[fid_key] = (False, fn_does_write)
    return False, fn_does_write


def _fn_has_mutable_closure_or_defaults(
    fn: Any,
    owner_cls: type | None,
    _seen: set[int] | None = None,
    *,
    allow_input_param_writes: bool = False,
    _cls_seen: set[int] | None = None,
) -> bool:
    uniso, _ = _inspect_fn_unisolated_and_writes(
        fn, owner_cls, allow_input_param_writes=allow_input_param_writes, _cls_seen=_cls_seen
    )
    return uniso


def _recursive_repr_wrappers() -> tuple[types.FunctionType, ...]:
    """Record both stdlib wrapper identities: dataclasses uses reprlib on Python 3.13+."""
    import reprlib

    wrapper = reprlib.recursive_repr()(lambda self: "")
    wrappers: list[types.FunctionType] = [wrapper] if isinstance(wrapper, types.FunctionType) else []
    decorator: Any = getattr(dataclasses, "_recursive_repr", None)
    if callable(decorator):
        wrappers.append(decorator(lambda self: ""))
    return tuple(wrappers)


_RECURSIVE_REPR_WRAPPERS = _recursive_repr_wrappers()


def _is_safe_dataclass_recursive_repr(fn: Any, cls: type, cls_seen: set[int]) -> bool:
    if not (dataclasses.is_dataclass(cls) and isinstance(fn, types.FunctionType)):
        return False
    if not any(
        fn.__code__ is wrapper.__code__ and fn.__globals__ is wrapper.__globals__
        for wrapper in _RECURSIVE_REPR_WRAPPERS
    ):
        return False
    if fn.__defaults__ is not None or fn.__kwdefaults__ is not None:
        return False
    if not (set(fn.__dict__.keys()) <= {"__wrapped__"}):
        return False
    wrapped = getattr(fn, "__wrapped__", None)
    if not isinstance(wrapped, types.FunctionType):
        return False
    for cell in fn.__closure__ or ():
        try:
            cv = cell.cell_contents
        except ValueError:
            return False
        if cv is wrapped:
            continue
        if type(cv) is set and len(cv) == 0:
            continue
        if type(cv) is str:
            continue
        return False
    return not _fn_has_mutable_closure_or_defaults(wrapped, cls, _cls_seen=cls_seen)


def _class_has_unisolated_state(
    mod_cls: type,
    *,
    is_root_module: bool = False,
    _cls_seen: set[int] | None = None,
) -> bool:
    """Check class MRO (for both `nn.Module` AND custom helper classes, including ALL callable dunder methods & class metadata content!) for mutable class-level state, shared callable objects, properties, or method attrs/closures/globals/class writes."""
    cls_seen = _cls_seen if _cls_seen is not None else set()
    mid = id(mod_cls)
    if mid in cls_seen:
        return False
    cls_seen.add(mid)
    if _has_custom_metaclass_getattribute(mod_cls):
        return True
    for cls in _safe_type_mro(mod_cls):
        if cls is object or cls is functools.partial or cls in _EXACT_SAFE_COPY_TYPES:
            continue
        if _has_custom_metaclass_getattribute(cls):
            return True
        cls_mod = str(getattr(cls, "__module__", "") or "")
        cls_mod_obj = sys.modules.get(cls_mod) if _is_safe_std_module(cls_mod) else None
        is_genuine_std_cls = False
        if cls_mod_obj is not None and _is_trusted_module_obj(cls_mod_obj):
            qn = str(getattr(cls, "__qualname__", "") or "")
            if qn and "<locals>" not in qn:
                cur_obj: Any = cls_mod_obj
                for part in qn.split("."):
                    cur_obj = getattr(cur_obj, part, None)
                    if cur_obj is None:
                        break
                is_genuine_std_cls = cur_obj is cls
        is_torch_builtin = bool(is_genuine_std_cls and cls_mod.startswith("torch.nn."))
        is_safe_std = is_genuine_std_cls
        fields: tuple[str, ...] | None = _static_namedtuple_fields(cls) if _is_clean_namedtuple_class(cls) else None
        for attr_name, attr_val in cls.__dict__.items():
            if attr_name in ("forward", "__call__"):
                if isinstance(attr_val, (types.FunctionType, classmethod, staticmethod)):
                    raw_fn = attr_val.__func__ if isinstance(attr_val, (classmethod, staticmethod)) else attr_val
                    if not isinstance(raw_fn, types.FunctionType):
                        return True
                    allow_inp_w = bool(is_root_module and getattr(mod_cls, attr_name, None) is attr_val)
                    if not (
                        is_safe_std and _is_genuine_std_function(raw_fn)
                    ) and _fn_has_mutable_closure_or_defaults(
                        attr_val, cls, allow_input_param_writes=allow_inp_w, _cls_seen=cls_seen
                    ):
                        return True
                    continue
                if is_safe_std and isinstance(
                    attr_val,
                    (
                        types.BuiltinFunctionType,
                        types.BuiltinMethodType,
                        types.MethodDescriptorType,
                        types.ClassMethodDescriptorType,
                        types.WrapperDescriptorType,
                    ),
                ):
                    continue
                # Reject arbitrary class-level callable objects such as `forward = SharedForward()`!
                return True
            # Validate content of whitelisted non-callable Python class metadata dunders; NEVER blindly skip by name.
            if attr_name in ("__dict__", "__weakref__"):
                if isinstance(attr_val, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                    continue
                return True
            elif attr_name in _SAFE_NON_CALLABLE_CLASS_DUNDERS:
                if is_safe_std or _is_safe_class_metadata_dunder(attr_name, attr_val):
                    continue
                return True
            if attr_name == "__hash__" and attr_val is None:
                continue
            if is_torch_builtin and attr_name in _SAFE_TORCH_CLASS_ATTRS:
                if _is_safe_torch_class_attr(attr_name, attr_val):
                    continue
                return True
            if fields is not None:
                if attr_name in ("__annotate_func__", "__classdictcell__"):
                    if _is_namedtuple_annotator(vars(cls).get("__annotate_func__"), cls):
                        continue
                    return True
                # Whitelist genuine standard namedtuple `_field_defaults` (with strictly immutable defaults) and `_tuplegetter`/`itemgetter` field descriptors.
                if (
                    attr_name == "_field_defaults"
                    and type(attr_val) is dict
                    and all(
                        type(fk) is str and fk in fields and _is_strictly_immutable(fv)
                        for fk, fv in _static_dict_items(attr_val)
                    )
                ):
                    continue
                if attr_name in fields:
                    t_av = type(attr_val)
                    if t_av.__name__ == "_tuplegetter" and t_av.__module__ in ("collections", "_collections"):
                        continue
                    if (
                        t_av is property
                        and attr_val.fset is None
                        and attr_val.fdel is None
                        and type(attr_val.fget).__name__ == "itemgetter"
                        and type(attr_val.fget).__module__ in ("operator", "_operator")
                    ):
                        continue
            if isinstance(attr_val, (types.FunctionType, classmethod, staticmethod)):
                raw_fn = attr_val.__func__ if isinstance(attr_val, (classmethod, staticmethod)) else attr_val
                if not isinstance(raw_fn, types.FunctionType):
                    return True
                if attr_name == "__repr__" and _is_safe_dataclass_recursive_repr(attr_val, cls, cls_seen):
                    continue
                if not (is_safe_std and _is_genuine_std_function(raw_fn)) and _fn_has_mutable_closure_or_defaults(
                    attr_val, cls, _cls_seen=cls_seen
                ):
                    return True
                continue
            # Audit `property` getter/setter/deleter explicitly; property subclasses & custom descriptors fail closed below.
            if type(attr_val) is property:
                for pfn in (attr_val.fget, attr_val.fset, attr_val.fdel):
                    if pfn is None:
                        continue
                    if isinstance(pfn, types.FunctionType):
                        if not (
                            is_safe_std and _is_genuine_std_function(pfn)
                        ) and _fn_has_mutable_closure_or_defaults(pfn, cls, _cls_seen=cls_seen):
                            return True
                    elif isinstance(pfn, (types.BuiltinFunctionType, types.BuiltinMethodType)):
                        if not _is_safe_unbound_builtin(pfn):
                            return True
                    elif is_safe_std and isinstance(pfn, (types.WrapperDescriptorType, types.MethodDescriptorType)):
                        continue
                    else:
                        return True
                continue
            if isinstance(attr_val, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                continue
            if is_safe_std and isinstance(
                attr_val,
                (
                    types.BuiltinFunctionType,
                    types.BuiltinMethodType,
                    types.MethodDescriptorType,
                    types.ClassMethodDescriptorType,
                ),
            ):
                continue
            if not _is_strictly_immutable(attr_val):
                return True
    return False


def _has_any_unisolated_reachable_class_state(
    obj: Any,
    _seen: set[int] | None = None,
    *,
    is_root_module: bool = False,
) -> bool:
    """Pre-deepcopy scan auditing class-level mutable state on ALL reachable custom Python helper instances, NumPy dtype metadata, AND modules."""
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return False
    seen.add(oid)
    if _is_exact_immutable_scalar(obj) or torch.is_tensor(obj):
        return False
    if isinstance(obj, types.ModuleType):
        return not _is_trusted_module_obj(obj)
    if isinstance(obj, type):
        if _is_trusted_immutable_type(obj):
            return False
        return _class_has_unisolated_state(obj)
    np_mod_r = sys.modules.get("numpy")
    if np_mod_r is not None and isinstance(obj, (np_mod_r.ndarray, np_mod_r.generic)):
        if _np_dtype_has_unsafe_metadata(obj.dtype):
            return True
        if isinstance(obj, np_mod_r.ndarray) and obj.dtype.hasobject:
            return any(
                _has_any_unisolated_reachable_class_state(el, seen) for el in _iter_numpy_object_elements(obj)
            )
        return False
    cls = type(obj)
    if isinstance(obj, nn.Module):
        if _class_has_unisolated_state(cls, is_root_module=is_root_module):
            return True
        for _, subm in _static_named_modules(obj, remove_duplicate=True):
            if subm is not obj and _has_any_unisolated_reachable_class_state(subm, seen, is_root_module=False):
                return True
            for _, av in _iter_instance_attr_items(subm, skip_nn_internal=True):
                if _has_any_unisolated_reachable_class_state(av, seen, is_root_module=False):
                    return True
        return False
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        if cls not in _EXACT_SAFE_COPY_TYPES and not _is_trusted_immutable_type(cls):
            if _class_has_unisolated_state(cls):
                return True
        if any(_has_any_unisolated_reachable_class_state(v, seen) for v in _static_seq_iter(obj)):
            return True
        if cls not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                if _has_any_unisolated_reachable_class_state(av, seen):
                    return True
        return False
    if isinstance(obj, dict):
        if cls not in _EXACT_SAFE_COPY_TYPES and not _is_trusted_immutable_type(cls):
            if _class_has_unisolated_state(cls):
                return True
        if isinstance(obj, collections.defaultdict):
            df_v = getattr(obj, "default_factory", None)
            if df_v is not None and _has_any_unisolated_reachable_class_state(df_v, seen):
                return True
        if any(
            _has_any_unisolated_reachable_class_state(k, seen) or _has_any_unisolated_reachable_class_state(v, seen)
            for k, v in _static_dict_items(obj)
        ):
            return True
        if cls not in _EXACT_STD_DICT_CONTAINERS:
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                if _has_any_unisolated_reachable_class_state(av, seen):
                    return True
        return False
    if isinstance(obj, types.FunctionType):
        return _fn_has_mutable_closure_or_defaults(obj, None)
    if isinstance(obj, types.MethodType):
        b_self = getattr(obj, "__self__", None)
        if b_self is not None and issubclass(type(b_self), type):
            if not _is_trusted_immutable_type(b_self) and b_self not in _EXACT_SAFE_COPY_TYPES:
                if _class_has_unisolated_state(b_self):
                    return True
            return _fn_has_mutable_closure_or_defaults(classmethod(obj.__func__), b_self)
        if isinstance(b_self, types.ModuleType):
            return True
        if b_self is not None:
            if _has_any_unisolated_reachable_class_state(b_self, seen):
                return True
        owner_t = type(b_self) if b_self is not None else None
        return _fn_has_mutable_closure_or_defaults(obj.__func__, owner_t)
    if isinstance(obj, functools.partial):
        return True
    if isinstance(obj, (types.BuiltinFunctionType, types.BuiltinMethodType)):
        return False
    if not _is_trusted_immutable_type(cls) and cls not in _EXACT_SAFE_COPY_TYPES:
        if _class_has_unisolated_state(cls):
            return True
    for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
        if _has_any_unisolated_reachable_class_state(av, seen):
            return True
    return False
