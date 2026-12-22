"""Read container and module state without calling user accessors."""

from __future__ import annotations

import collections
import functools
import sys
import types
from typing import Any

import torch
import torch.nn as nn

_INTERNAL_MEMBER_DESCRIPTOR_CLASSES = (
    complex,  # real/imag are numeric payload, not user slots on NumPy complex128.
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    types.BuiltinMethodType,
    types.CodeType,
    types.FrameType,
    types.TracebackType,
    functools.partial,
    collections.defaultdict,
)


def _static_instance_dict(obj: Any) -> dict[str, Any] | None:
    """Read an object's `__dict__` statically via C descriptor without triggering user `__getattribute__` or user `__dict__` properties."""
    for cls in type(obj).__mro__:
        cls_d = type.__getattribute__(cls, "__dict__")
        if "__dict__" in cls_d:
            desc = cls_d["__dict__"]
            if isinstance(desc, (types.GetSetDescriptorType, types.MemberDescriptorType)):
                try:
                    d = desc.__get__(obj, type(obj))
                    return d if isinstance(d, dict) else None
                except Exception:
                    return None
            # User-defined descriptor (e.g., @property) overriding `__dict__`: never execute getter.
            return None
    return None


def _iter_instance_attr_items(obj: Any, *, skip_nn_internal: bool = False):
    """Yield `(attr_key, val)` from `__dict__` AND ALL `MemberDescriptorType` slots across MRO (including mangled private & shadowed inherited slots.) without invoking user methods."""
    d = _static_instance_dict(obj)
    if isinstance(d, dict):
        for k, v in _static_dict_items(d):
            if skip_nn_internal and k in _NN_INTERNAL_DICT_KEYS:
                continue
            yield k, v
    seen_descs: set[int] = set()
    seen_slot_names: set[str] = set()
    for cls in type(obj).__mro__:
        if cls is object or cls in _INTERNAL_MEMBER_DESCRIPTOR_CLASSES:
            continue
        for attr_name, desc in cls.__dict__.items():
            if not isinstance(desc, types.MemberDescriptorType):
                continue
            did = id(desc)
            if did in seen_descs:
                continue
            seen_descs.add(did)
            if attr_name in ("__dict__", "__weakref__"):
                continue
            if skip_nn_internal and attr_name in _NN_INTERNAL_DICT_KEYS:
                continue
            try:
                val = desc.__get__(obj, type(obj))
            except AttributeError:
                continue
            key_out = (
                attr_name
                if attr_name not in seen_slot_names
                else f"{cls.__module__}.{cls.__qualname__}.{attr_name}"
            )
            seen_slot_names.add(attr_name)
            yield key_out, val


def _static_dict_items(reg: Any):
    """Iterate a dict/OrderedDict/OrderedDict-subclass registry statically without invoking user-overridden `.items()` methods."""
    if type(reg) is dict:
        return dict.items(reg)
    if isinstance(reg, collections.OrderedDict):
        return collections.OrderedDict.items(reg)
    if isinstance(reg, dict):
        return dict.items(reg)
    return ()


def _static_seq_iter(obj: Any):
    """Iterate built-in sequence/set containers via C base-type iterators without invoking overridden subclass `__iter__`."""
    cls = type(obj)
    if cls is tuple:
        return tuple.__iter__(obj)
    if cls is list:
        return list.__iter__(obj)
    if cls is set:
        return set.__iter__(obj)
    if cls is frozenset:
        return frozenset.__iter__(obj)
    if cls is collections.deque:
        return collections.deque.__iter__(obj)
    if isinstance(obj, tuple):
        return tuple.__iter__(obj)
    if isinstance(obj, list):
        return list.__iter__(obj)
    if isinstance(obj, set):
        return set.__iter__(obj)
    if isinstance(obj, frozenset):
        return frozenset.__iter__(obj)
    if isinstance(obj, collections.deque):
        return collections.deque.__iter__(obj)
    return ()


def _static_len(obj: Any) -> int:
    """Return built-in container length via C base-type `__len__` without invoking overridden subclass `__len__`."""
    cls = type(obj)
    if cls is tuple:
        return tuple.__len__(obj)
    if cls is list:
        return list.__len__(obj)
    if cls is dict:
        return dict.__len__(obj)
    if cls is set:
        return set.__len__(obj)
    if cls is frozenset:
        return frozenset.__len__(obj)
    if cls is collections.deque:
        return collections.deque.__len__(obj)
    if cls is bytearray:
        return bytearray.__len__(obj)
    if cls is bytes:
        return bytes.__len__(obj)
    if cls is str:
        return str.__len__(obj)
    if isinstance(obj, tuple):
        return tuple.__len__(obj)
    if isinstance(obj, list):
        return list.__len__(obj)
    if isinstance(obj, dict):
        return dict.__len__(obj)
    if isinstance(obj, set):
        return set.__len__(obj)
    if isinstance(obj, frozenset):
        return frozenset.__len__(obj)
    if isinstance(obj, collections.deque):
        return collections.deque.__len__(obj)
    if isinstance(obj, bytearray):
        return bytearray.__len__(obj)
    if isinstance(obj, bytes):
        return bytes.__len__(obj)
    if isinstance(obj, str):
        return str.__len__(obj)
    return 0


def _static_deque_maxlen(obj: collections.deque) -> int | None:
    """Read `deque.maxlen` via C descriptor without invoking user `__getattribute__` or subclass property."""
    return collections.deque.maxlen.__get__(obj, collections.deque)


def _static_namedtuple_fields(cls: type) -> tuple[str, ...] | None:
    """Read `_fields` statically from class MRO `__dict__` without invoking descriptors or `__getattr__`."""
    for base in cls.__mro__:
        cdict = type.__getattribute__(base, "__dict__")
        if "_fields" in cdict:
            fval = cdict["_fields"]
            if type(fval) is tuple and all(type(x) is str for x in fval):
                return fval
            return None
    return None


def _iter_numpy_object_elements(val: Any):
    """Yield Python objects embedded inside NumPy object arrays OR structured `np.void` scalars with `dtype.hasobject`."""
    np_mod = sys.modules.get("numpy")
    if np_mod is None:
        return
    if isinstance(val, np_mod.ndarray):
        if not val.dtype.hasobject:
            return
        if val.dtype.names:
            for item in val.flat:
                yield from _iter_numpy_object_elements(item)
        else:
            for item in val.flat:
                yield item
        return
    if isinstance(val, np_mod.void) and val.dtype.hasobject:
        if val.dtype.names:
            for fname in val.dtype.names:
                fval = val[fname]
                if isinstance(fval, (np_mod.ndarray, np_mod.void)) and fval.dtype.hasobject:
                    yield from _iter_numpy_object_elements(fval)
                else:
                    yield fval
        else:
            yield val.item()


def _static_module_registry(mod: nn.Module, attr: str) -> Any:
    d = _static_instance_dict(mod)
    return dict.get(d, attr) if isinstance(d, dict) else None


def _static_named_modules(
    mod: nn.Module,
    *,
    remove_duplicate: bool = True,
    prefix: str = "",
    _memo: set[int] | None = None,
):
    """Traverse registered submodules directly via `__dict__['_modules']` without calling overridable `named_modules()`/`modules()`."""
    memo = _memo if _memo is not None else set()
    mid = id(mod)
    if mid in memo:
        return
    memo.add(mid)
    try:
        yield prefix, mod
        mods_reg = _static_module_registry(mod, "_modules")
        for name, subm in _static_dict_items(mods_reg):
            if subm is None or not isinstance(subm, nn.Module):
                continue
            sub_prefix = f"{prefix}.{name}" if prefix else str(name)
            yield from _static_named_modules(subm, remove_duplicate=remove_duplicate, prefix=sub_prefix, _memo=memo)
    finally:
        if not remove_duplicate:
            memo.discard(mid)


def _static_named_parameters(mod: nn.Module, *, remove_duplicate: bool = True):
    """Traverse registered parameters statically via `__dict__` without invoking overridable `parameters()`/`named_parameters()`."""
    seen: set[int] = set()
    for m_prefix, subm in _static_named_modules(mod, remove_duplicate=remove_duplicate):
        params_reg = _static_module_registry(subm, "_parameters")
        for name, p in _static_dict_items(params_reg):
            if p is None or not torch.is_tensor(p):
                continue
            pid = id(p)
            if remove_duplicate:
                if pid in seen:
                    continue
                seen.add(pid)
            yield (f"{m_prefix}.{name}" if m_prefix else str(name)), p


def _static_named_buffers(mod: nn.Module, *, remove_duplicate: bool = True):
    """Traverse registered buffers statically via `__dict__` without invoking overridable `buffers()`/`named_buffers()`."""
    seen: set[int] = set()
    for m_prefix, subm in _static_named_modules(mod, remove_duplicate=remove_duplicate):
        bufs_reg = _static_module_registry(subm, "_buffers")
        for name, b in _static_dict_items(bufs_reg):
            if b is None or not torch.is_tensor(b):
                continue
            bid = id(b)
            if remove_duplicate:
                if bid in seen:
                    continue
                seen.add(bid)
            yield (f"{m_prefix}.{name}" if m_prefix else str(name)), b


def _class_has_writable_slots(cls: type) -> bool:
    for base in cls.__mro__:
        if base is object or base in _INTERNAL_MEMBER_DESCRIPTOR_CLASSES:
            continue
        for attr_name, desc in base.__dict__.items():
            if isinstance(desc, types.MemberDescriptorType) and attr_name not in ("__dict__", "__weakref__"):
                return True
    return False


def _object_has_custom_instance_attrs_or_slots(obj: Any) -> bool:
    d = _static_instance_dict(obj)
    if isinstance(d, dict) and len(d) > 0:
        return True
    for cls in type(obj).__mro__:
        if cls is object or cls in _INTERNAL_MEMBER_DESCRIPTOR_CLASSES:
            continue
        for attr_name, desc in cls.__dict__.items():
            if isinstance(desc, types.MemberDescriptorType) and attr_name not in ("__dict__", "__weakref__"):
                try:
                    desc.__get__(obj, type(obj))
                    return True
                except AttributeError:
                    pass
    return False


def _has_inspectable_python_state(obj: Any) -> bool:
    """Return True iff `obj` is a pure-Python instance whose entire state resides in `__dict__`/`__slots__` (no opaque C extension base)."""
    for base in type(obj).__mro__:
        if base is object:
            continue
        if not bool(base.__flags__ & (1 << 9)):  # Py_TPFLAGS_HEAPTYPE
            return False
    return True


_NN_INTERNAL_DICT_KEYS = frozenset(
    {
        "_modules",
        "_parameters",
        "_buffers",
        "_non_persistent_buffers_set",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_is_full_backward_hook",
        "training",
        "_version",
    }
)
