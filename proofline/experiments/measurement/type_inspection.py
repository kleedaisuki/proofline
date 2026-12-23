"""Classify slots, copy protocols and original mutable objects before cloning."""

from __future__ import annotations

import collections
import functools
import sys
import types
from typing import Any

import torch
import torch.nn as nn

from proofline.experiments.measurement.copy_policy import (
    _BUILTIN_SAFE_COPY_HOOK_IMPLS,
    _COPY_PROTOCOL_HOOKS,
    _EXACT_SAFE_COPY_TYPES,
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
    _HOOK_DICT_ATTRS,
    _is_exact_immutable_scalar,
    _is_safe_std_module,
    _is_safe_unbound_builtin,
    _is_trusted_immutable_type,
    _is_trusted_module_obj,
    _np_dtype_has_unsafe_metadata,
)
from proofline.experiments.measurement.inspection import (
    _INTERNAL_MEMBER_DESCRIPTOR_CLASSES,
    _NN_INTERNAL_DICT_KEYS,
    _class_has_writable_slots,
    _iter_instance_attr_items,
    _iter_numpy_object_elements,
    _object_has_custom_instance_attrs_or_slots,
    _static_dict_items,
    _static_instance_dict,
    _static_len,
    _static_module_registry,
    _static_named_modules,
    _static_namedtuple_fields,
    _static_seq_iter,
)
from proofline.experiments.measurement.reachability import (
    _collect_all_reachable_modules,
)
from proofline.experiments.measurement.storage import (
    _storage_identity_key,
    _tensor_or_base_has_grad,
)


def _is_clean_namedtuple_class(cls: type) -> bool:
    """Verify `cls` is a slot-free standard `collections.namedtuple` / `typing.NamedTuple` WITHOUT custom `__new__` or copy hooks."""
    nt_fields = _static_namedtuple_fields(cls)
    if not (issubclass(cls, tuple) and nt_fields is not None):
        return False
    if _class_has_writable_slots(cls) or _class_has_custom_copy_hooks(cls, is_nn_module=False):
        return False
    new_fn = getattr(cls, "__new__", None)
    if new_fn is tuple.__new__:
        return True
    if not isinstance(new_fn, types.FunctionType):
        return False
    new_mod = str(getattr(new_fn, "__module__", "") or "")
    new_code = getattr(new_fn, "__code__", None)
    if (
        new_mod.startswith("namedtuple_")
        and getattr(new_code, "co_filename", None) == "<string>"
        and new_fn.__closure__ is None
    ):
        return True
    return False


def _collect_orig_mutable_ids(
    val: Any,
    out: set[int],
    out_st_keys: set[tuple[Any, ...]] | None = None,
    _seen: set[int] | None = None,
) -> None:
    seen = _seen if _seen is not None else set()
    oid = id(val)
    if oid in seen:
        return
    seen.add(oid)
    if _is_exact_immutable_scalar(val):
        return
    if isinstance(val, types.ModuleType):
        if not _is_trusted_module_obj(val):
            out.add(oid)
        return
    if isinstance(val, type):
        if not _is_trusted_immutable_type(val):
            out.add(oid)
        return
    if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType)):
        if _is_safe_unbound_builtin(val):
            return
        out.add(oid)
        b_self = getattr(val, "__self__", None)
        if b_self is not None:
            _collect_orig_mutable_ids(b_self, out, out_st_keys, seen)
        return
    if torch.is_tensor(val):
        out.add(oid)
        if out_st_keys is not None:
            st_k = _storage_identity_key(val)
            if st_k is not None:
                out_st_keys.add(st_k)
        return
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(val, (np_mod.ndarray, np_mod.generic)):
        if _np_dtype_has_unsafe_metadata(val.dtype):
            out.add(oid)
        if isinstance(val, np_mod.ndarray):
            out.add(oid)
            cur_nb = getattr(val, "base", None)
            seen_nb_m: set[int] = {oid}
            while cur_nb is not None and id(cur_nb) not in seen_nb_m:
                seen_nb_m.add(id(cur_nb))
                out.add(id(cur_nb))
                if torch.is_tensor(cur_nb) and out_st_keys is not None:
                    st_kn = _storage_identity_key(cur_nb)
                    if st_kn is not None:
                        out_st_keys.add(st_kn)
                cur_nb = getattr(cur_nb, "base", None)
            if val.dtype.hasobject:
                for elem in _iter_numpy_object_elements(val):
                    _collect_orig_mutable_ids(elem, out, out_st_keys, seen)
            return
        if isinstance(val, np_mod.void) and val.dtype.hasobject:
            out.add(oid)
            for elem in _iter_numpy_object_elements(val):
                _collect_orig_mutable_ids(elem, out, out_st_keys, seen)
            return
        return
    if isinstance(val, (tuple, frozenset)):
        for v in _static_seq_iter(val):
            _collect_orig_mutable_ids(v, out, out_st_keys, seen)
        is_clean_nt_shell = (
            isinstance(val, tuple) and _is_clean_namedtuple_class(type(val)) and _static_instance_dict(val) is None
        )
        if type(val) not in (tuple, frozenset) and not is_clean_nt_shell:
            out.add(oid)
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                _collect_orig_mutable_ids(av, out, out_st_keys, seen)
        return
    out.add(oid)
    if isinstance(val, (list, set, collections.deque)):
        for v in _static_seq_iter(val):
            _collect_orig_mutable_ids(v, out, out_st_keys, seen)
        if type(val) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                _collect_orig_mutable_ids(av, out, out_st_keys, seen)
        return
    if isinstance(val, dict):
        if isinstance(val, collections.defaultdict) and val.default_factory is not None:
            _collect_orig_mutable_ids(val.default_factory, out, out_st_keys, seen)
        for k, v in _static_dict_items(val):
            _collect_orig_mutable_ids(k, out, out_st_keys, seen)
            _collect_orig_mutable_ids(v, out, out_st_keys, seen)
        if type(val) not in _EXACT_STD_DICT_CONTAINERS:
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                _collect_orig_mutable_ids(av, out, out_st_keys, seen)
        return
    if isinstance(val, nn.Module):
        for _, subm in _static_named_modules(val, remove_duplicate=True):
            out.add(id(subm))
            for _, p in _static_dict_items(_static_module_registry(subm, "_parameters")):
                if p is not None:
                    _collect_orig_mutable_ids(p, out, out_st_keys, seen)
            for _, b in _static_dict_items(_static_module_registry(subm, "_buffers")):
                if b is not None:
                    _collect_orig_mutable_ids(b, out, out_st_keys, seen)
            for h_attr in _HOOK_DICT_ATTRS:
                h_map = _static_module_registry(subm, h_attr)
                if isinstance(h_map, dict):
                    for hk, hv in _static_dict_items(h_map):
                        _collect_orig_mutable_ids(hk, out, out_st_keys, seen)
                        _collect_orig_mutable_ids(hv, out, out_st_keys, seen)
            for _, av in _iter_instance_attr_items(subm, skip_nn_internal=True):
                _collect_orig_mutable_ids(av, out, out_st_keys, seen)
        return
    if isinstance(val, functools.partial):
        _collect_orig_mutable_ids(val.func, out, out_st_keys, seen)
        _collect_orig_mutable_ids(val.args, out, out_st_keys, seen)
        _collect_orig_mutable_ids(val.keywords, out, out_st_keys, seen)
    elif isinstance(val, types.MethodType):
        b_self = getattr(val, "__self__", None)
        if b_self is not None:
            _collect_orig_mutable_ids(b_self, out, out_st_keys, seen)
        _collect_orig_mutable_ids(val.__func__, out, out_st_keys, seen)
    elif isinstance(val, types.FunctionType):
        if val.__closure__:
            for cell in val.__closure__:
                try:
                    _collect_orig_mutable_ids(cell.cell_contents, out, out_st_keys, seen)
                except ValueError:
                    pass
        if val.__defaults__:
            _collect_orig_mutable_ids(val.__defaults__, out, out_st_keys, seen)
        if val.__kwdefaults__:
            _collect_orig_mutable_ids(val.__kwdefaults__, out, out_st_keys, seen)
    for _, av in _iter_instance_attr_items(val, skip_nn_internal=isinstance(val, nn.Module)):
        _collect_orig_mutable_ids(av, out, out_st_keys, seen)


def _safe_type_mro(cls_obj: type) -> tuple[type, ...]:
    """Read `cls_obj.__mro__` directly via `type.__getattribute__` without invoking custom metaclass `__getattribute__`."""
    try:
        return tuple(type.__getattribute__(cls_obj, "__mro__"))
    except Exception:
        return ()


def _safe_type_dict(cls_obj: type) -> Any:
    """Read `cls_obj.__dict__` directly via `type.__getattribute__` without invoking custom metaclass `__getattribute__`."""
    try:
        d = type.__getattribute__(cls_obj, "__dict__")
        return d if isinstance(d, (dict, types.MappingProxyType)) else {}
    except Exception:
        return {}


def _static_cls_attr(cls_obj: type, name: str, default: Any = None) -> Any:
    """Look up `name` statically across `cls_obj.__mro__` without invoking custom metaclass `__getattribute__` or `__getattr__`."""
    for base in _safe_type_mro(cls_obj):
        bd = _safe_type_dict(base)
        if name in bd:
            return bd[name]
    return default


def _has_custom_metaclass_getattribute(cls_obj: type) -> bool:
    """Return True iff `cls_obj` (or any base in its MRO) has a metaclass defining custom `__getattribute__` or `__getattr__`."""
    for base in _safe_type_mro(cls_obj):
        meta = type(base)
        if meta is type:
            continue
        if type(meta) is not type:
            return True
        meta_mro = _safe_type_mro(meta)
        for mb in meta_mro:
            md = _safe_type_dict(mb)
            if "__getattr__" in md:
                return True
        for mb in meta_mro:
            md = _safe_type_dict(mb)
            if "__getattribute__" in md:
                ga_fn = md["__getattribute__"]
                if ga_fn is not type.__getattribute__ and ga_fn is not object.__getattribute__:
                    return True
                break
    return False


def _instance_has_custom_copy_hooks(obj: Any) -> bool:
    """Statically detect instance-level copy/pickle hooks in `__dict__` or slots WITHOUT invoking descriptors or user code."""
    d = _static_instance_dict(obj)
    if isinstance(d, dict):
        for k_d, _ in _static_dict_items(d):
            if type(k_d) is str and k_d in _COPY_PROTOCOL_HOOKS:
                return True
    seen_descs: set[int] = set()
    for cls in _safe_type_mro(type(obj)):
        if cls is object or cls in _INTERNAL_MEMBER_DESCRIPTOR_CLASSES:
            continue
        cls_d = _safe_type_dict(cls)
        for h in _COPY_PROTOCOL_HOOKS:
            desc = cls_d.get(h)
            if isinstance(desc, types.MemberDescriptorType) and id(desc) not in seen_descs:
                seen_descs.add(id(desc))
                try:
                    desc.__get__(obj, type(obj))
                    return True
                except AttributeError:
                    pass
    return False


def _collect_module_slot_state(mod: nn.Module) -> list[tuple[Any, ...]]:
    """Capture non-internal slot bindings across ALL reachable modules so `nn.Module.__getstate__` slot drops after deepcopy are caught."""

    def _slot_val_sig(v: Any, depth: int = 0) -> Any:
        if torch.is_tensor(v):
            return ("tensor", tuple(v.shape), str(v.dtype))
        if _is_exact_immutable_scalar(v):
            return ("scalar", type(v).__qualname__, repr(v))
        if depth < 2 and isinstance(v, (tuple, list)) and _static_len(v) <= 32:
            return (type(v).__qualname__, tuple(_slot_val_sig(x, depth + 1) for x in _static_seq_iter(v)))
        return ("obj", type(v).__module__, type(v).__qualname__)

    rows: list[tuple[Any, ...]] = []
    for m_idx, subm in enumerate(_collect_all_reachable_modules(mod)):
        seen_descs: set[int] = set()
        mod_slots: list[tuple[Any, ...]] = []
        for cls in _safe_type_mro(type(subm)):
            if cls is object or cls in _INTERNAL_MEMBER_DESCRIPTOR_CLASSES:
                continue
            for attr_name, desc in sorted(_safe_type_dict(cls).items(), key=lambda kv: kv[0]):
                if not isinstance(desc, types.MemberDescriptorType) or id(desc) in seen_descs:
                    continue
                seen_descs.add(id(desc))
                if attr_name in ("__dict__", "__weakref__") or attr_name in _NN_INTERNAL_DICT_KEYS:
                    continue
                try:
                    val = desc.__get__(subm, type(subm))
                    mod_slots.append((cls.__qualname__, attr_name, True, _slot_val_sig(val)))
                except AttributeError:
                    mod_slots.append((cls.__qualname__, attr_name, False, None))
        rows.append((m_idx, type(subm).__qualname__, tuple(mod_slots)))
    return rows


def _class_has_shadowed_slots(cls: type) -> bool:
    """Detect shadowed inherited `__slots__` across MRO where Python's default deepcopy (`__getstate__` dict) silently drops parent slot values."""
    seen_slot_names: set[str] = set()
    seen_desc_ids: set[int] = set()
    for base in _safe_type_mro(cls):
        if base is object:
            continue
        for attr_name, desc in _safe_type_dict(base).items():
            if not isinstance(desc, types.MemberDescriptorType):
                continue
            did = id(desc)
            if did in seen_desc_ids or attr_name in ("__dict__", "__weakref__"):
                continue
            seen_desc_ids.add(did)
            if attr_name in seen_slot_names:
                return True
            seen_slot_names.add(attr_name)
    return False


def _class_has_custom_copy_hooks(cls: type, *, is_nn_module: bool = False) -> bool:
    """Check ALL 7 copy/pickle hooks (`__deepcopy__`, `__getstate__`, `__setstate__`, `__reduce__`, `__reduce_ex__`, `__getnewargs__`, `__getnewargs_ex__`) AND shadowed inherited slots on `cls`."""
    if any(cls is safe_t for safe_t in _EXACT_SAFE_COPY_TYPES):
        return False
    if _has_custom_metaclass_getattribute(cls):
        return True
    if _class_has_shadowed_slots(cls):
        return True
    ga_cls = None
    for b_ga in _safe_type_mro(cls):
        bd_ga = _safe_type_dict(b_ga)
        if "__getattr__" in bd_ga:
            if not (b_ga is nn.Module and bd_ga["__getattr__"] is nn.Module.__getattr__):
                return True
        if ga_cls is None and "__getattribute__" in bd_ga:
            ga_cls = bd_ga["__getattribute__"]
    if ga_cls is not None and ga_cls is not object.__getattribute__:
        if isinstance(ga_cls, types.WrapperDescriptorType):
            owner_ga = getattr(ga_cls, "__objclass__", None)
            try:
                owner_ga_mod = (
                    str(type.__getattribute__(owner_ga, "__module__") or "") if isinstance(owner_ga, type) else ""
                )
            except Exception:
                owner_ga_mod = ""
            if not (
                _is_safe_std_module(owner_ga_mod)
                or (isinstance(owner_ga, type) and issubclass(owner_ga, torch.Tensor))
                or owner_ga_mod
                in (
                    "builtins",
                    "collections",
                    "_collections",
                    "decimal",
                    "fractions",
                    "functools",
                    "numpy",
                    "torch",
                    "torch.nn",
                    "torch.nn.modules.module",
                    "torch.nn.parameter",
                    "re",
                    "weakref",
                )
                or owner_ga_mod.startswith("numpy.")
            ):
                return True
        else:
            return True
    try:
        cls_mod = str(type.__getattribute__(cls, "__module__") or "")
    except Exception:
        cls_mod = ""
    is_namedtuple = issubclass(cls, tuple) and _static_cls_attr(cls, "_fields", None) is not None
    for h in _COPY_PROTOCOL_HOOKS:
        fn = _static_cls_attr(cls, h, None)
        if fn is None:
            continue
        if fn in _BUILTIN_SAFE_COPY_HOOK_IMPLS[h]:
            continue
        fn_mod = str(getattr(fn, "__module__", "") or "")
        if is_nn_module:
            if h == "__deepcopy__":
                return True
            if fn is _static_cls_attr(nn.Module, h, None) or fn_mod.startswith("torch.nn."):
                continue
            return True
        if is_namedtuple and h == "__getnewargs__" and fn_mod == "collections":
            continue
        if _is_safe_std_module(cls_mod) and (not fn_mod or _is_safe_std_module(fn_mod)):
            continue
        return True
    return False


def _has_custom_copy_protocol(obj: Any, _seen: set[int] | None = None) -> bool:
    """Pre-deepcopy scan checking exact scalar/tensor/module allowlists, instance hooks, and internal module registries BEFORE recursing."""
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return False
    seen.add(oid)
    if _is_exact_immutable_scalar(obj):
        return False
    if isinstance(obj, types.ModuleType):
        return type(obj) is not types.ModuleType
    if isinstance(obj, type):
        return type(obj) is not type
    if _instance_has_custom_copy_hooks(obj):
        return True
    if torch.is_tensor(obj):
        # Exact Tensor/Parameter allowlist ONLY, reject custom Python instance attrs/slots AND non-None `.grad` (silently dropped on deepcopy/cast.)
        if type(obj) is not torch.Tensor and type(obj) is not nn.Parameter:
            return True
        if _object_has_custom_instance_attrs_or_slots(obj):
            return True
        if _tensor_or_base_has_grad(obj):
            return True
        return False
    if isinstance(obj, functools.partial):
        # Explicitly unsupported for isolated cloning
        return True
    np_mod_c = sys.modules.get("numpy")
    if np_mod_c is not None and isinstance(obj, (np_mod_c.ndarray, np_mod_c.generic)):
        if _np_dtype_has_unsafe_metadata(obj.dtype):
            return True
        if isinstance(obj, np_mod_c.ndarray) and obj.dtype.hasobject:
            return any(_has_custom_copy_protocol(el, seen) for el in _iter_numpy_object_elements(obj))
        if isinstance(obj, np_mod_c.void) and obj.dtype.names and obj.dtype.hasobject:
            return any(_has_custom_copy_protocol(obj[fn], seen) for fn in obj.dtype.names)
        return False
    if isinstance(obj, types.FunctionType):
        return False
    if isinstance(obj, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodType)):
        b_self = getattr(obj, "__self__", None)
        if b_self is not None and not isinstance(b_self, (types.ModuleType, type)):
            return _has_custom_copy_protocol(b_self, seen)
        return False

    cls = type(obj)
    if isinstance(obj, nn.Module):
        if _class_has_custom_copy_hooks(cls, is_nn_module=True):
            return True
        # Audit internal module registries THEMSELVES (reject dict/set subclasses or instance hooks on `_modules`/`_parameters`/`_buffers`/hooks).
        for reg_name in ("_modules", "_parameters", "_buffers", *_HOOK_DICT_ATTRS):
            reg = _static_module_registry(obj, reg_name)
            if reg is not None:
                if (
                    type(reg) is not dict and type(reg) is not collections.OrderedDict
                ) or _instance_has_custom_copy_hooks(reg):
                    return True
        np_set = _static_module_registry(obj, "_non_persistent_buffers_set")
        if np_set is not None:
            if type(np_set) is not set or _instance_has_custom_copy_hooks(np_set):
                return True
        for _, subm in _static_dict_items(_static_module_registry(obj, "_modules")):
            if subm is not None and _has_custom_copy_protocol(subm, seen):
                return True
        for _, p in _static_dict_items(_static_module_registry(obj, "_parameters")):
            if p is not None and _has_custom_copy_protocol(p, seen):
                return True
        for _, b in _static_dict_items(_static_module_registry(obj, "_buffers")):
            if b is not None and _has_custom_copy_protocol(b, seen):
                return True
        for h_attr in _HOOK_DICT_ATTRS:
            h_map = _static_module_registry(obj, h_attr)
            if isinstance(h_map, dict):
                for hk, hv in _static_dict_items(h_map):
                    if _has_custom_copy_protocol(hk, seen) or _has_custom_copy_protocol(hv, seen):
                        return True
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=True):
            if _has_custom_copy_protocol(av, seen):
                return True
        return False

    # Check copy protocol on container subclasses & custom objects FIRST — NEVER skip to elements before checking `type(obj)`!
    if not any(cls is safe_t for safe_t in _EXACT_SAFE_COPY_TYPES):
        if _class_has_custom_copy_hooks(cls, is_nn_module=False):
            return True

    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        if any(_has_custom_copy_protocol(v, seen) for v in _static_seq_iter(obj)):
            return True
        if not any(cls is seq_t for seq_t in _EXACT_STD_SEQ_CONTAINERS):
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                if _has_custom_copy_protocol(av, seen):
                    return True
        return False
    if isinstance(obj, dict):
        if isinstance(obj, collections.defaultdict) and obj.default_factory is not None:
            if _has_custom_copy_protocol(obj.default_factory, seen):
                return True
        if any(
            _has_custom_copy_protocol(k, seen) or _has_custom_copy_protocol(v, seen)
            for k, v in _static_dict_items(obj)
        ):
            return True
        if not any(cls is dct_t for dct_t in _EXACT_STD_DICT_CONTAINERS):
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                if _has_custom_copy_protocol(av, seen):
                    return True
        return False
    for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
        if _has_custom_copy_protocol(av, seen):
            return True
    return False
