"""Discover registered and reachable user state with alias deduplication."""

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
)
from proofline.experiments.measurement.inspection import (
    _iter_instance_attr_items,
    _iter_numpy_object_elements,
    _static_dict_items,
    _static_named_buffers,
    _static_named_modules,
    _static_named_parameters,
    _static_seq_iter,
)


def _canonical_set_member_sort_key(x: Any, *, norm_float_dtype: str | None = None) -> tuple[Any, ...]:
    """Deterministic structural sort key for non-tensor members of unordered sets/frozensets."""
    if _is_exact_immutable_scalar(x):
        return (0, type(x).__module__, type(x).__qualname__, repr(x), (), ())
    t_sigs = tuple(
        sorted(
            (
                tuple(t.shape),
                tuple(t.stride()),
                int(t.storage_offset()),
                bool(t.is_conj()),
                bool(t.is_neg()),
                (norm_float_dtype if t.is_floating_point() else str(t.dtype))
                if norm_float_dtype is not None
                else str(t.dtype),
            )
            for t in _collect_all_reachable_tensors(x)
        )
    )
    attr_sigs = tuple(
        sorted(
            (str(ak), type(av).__qualname__, repr(av) if _is_exact_immutable_scalar(av) else "")
            for ak, av in _iter_instance_attr_items(x, skip_nn_internal=isinstance(x, nn.Module))
        )
    )
    return (1, type(x).__module__, type(x).__qualname__, "", t_sigs, attr_sigs)


def _collect_all_reachable_modules(
    obj: Any,
    _seen: set[int] | None = None,
    _out: list[nn.Module] | None = None,
    _out_ids: set[int] | None = None,
) -> list[nn.Module]:
    """Collect ALL `nn.Module` instances reachable from `obj` statically without invoking overridable `.modules()`."""
    seen = _seen if _seen is not None else set()
    out = _out if _out is not None else []
    out_ids = _out_ids if _out_ids is not None else set()
    oid = id(obj)
    if oid in seen:
        return out
    seen.add(oid)
    if _is_exact_immutable_scalar(obj) or isinstance(obj, (type, types.ModuleType)) or torch.is_tensor(obj):
        return out
    if isinstance(obj, nn.Module):
        if oid not in out_ids:
            out_ids.add(oid)
            out.append(obj)
        for _, subm in _static_named_modules(obj, remove_duplicate=True):
            sid = id(subm)
            if sid not in out_ids:
                out_ids.add(sid)
                out.append(subm)
            for _, av in sorted(_iter_instance_attr_items(subm, skip_nn_internal=True), key=lambda kv: str(kv[0])):
                _collect_all_reachable_modules(av, seen, out, out_ids)
        return out
    if isinstance(obj, (tuple, list, collections.deque)):
        for it in _static_seq_iter(obj):
            _collect_all_reachable_modules(it, seen, out, out_ids)
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                _collect_all_reachable_modules(av, seen, out, out_ids)
        return out
    if isinstance(obj, (set, frozenset)):
        for it in sorted(_static_seq_iter(obj), key=_canonical_set_member_sort_key):
            _collect_all_reachable_modules(it, seen, out, out_ids)
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                _collect_all_reachable_modules(av, seen, out, out_ids)
        return out
    if isinstance(obj, dict):
        if isinstance(obj, collections.defaultdict) and obj.default_factory is not None:
            _collect_all_reachable_modules(obj.default_factory, seen, out, out_ids)
        for k, v in _static_dict_items(obj):
            _collect_all_reachable_modules(k, seen, out, out_ids)
            _collect_all_reachable_modules(v, seen, out, out_ids)
        if type(obj) not in _EXACT_STD_DICT_CONTAINERS:
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_all_reachable_modules(av, seen, out, out_ids)
        return out
    if isinstance(obj, functools.partial):
        _collect_all_reachable_modules(obj.func, seen, out, out_ids)
        _collect_all_reachable_modules(obj.args, seen, out, out_ids)
        _collect_all_reachable_modules(obj.keywords, seen, out, out_ids)
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
            _collect_all_reachable_modules(av, seen, out, out_ids)
        return out
    if isinstance(obj, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodType)):
        b_self = getattr(obj, "__self__", None)
        if b_self is not None and not isinstance(b_self, (types.ModuleType, type)):
            _collect_all_reachable_modules(b_self, seen, out, out_ids)
        if isinstance(obj, types.MethodType):
            _collect_all_reachable_modules(obj.__func__, seen, out, out_ids)
        return out
    if isinstance(obj, types.FunctionType):
        if obj.__closure__:
            for cell in obj.__closure__:
                try:
                    _collect_all_reachable_modules(cell.cell_contents, seen, out, out_ids)
                except ValueError:
                    pass
        if obj.__defaults__:
            _collect_all_reachable_modules(obj.__defaults__, seen, out, out_ids)
        if obj.__kwdefaults__:
            _collect_all_reachable_modules(obj.__kwdefaults__, seen, out, out_ids)
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
            _collect_all_reachable_modules(av, seen, out, out_ids)
        return out
    for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
        _collect_all_reachable_modules(av, seen, out, out_ids)
    return out


def _collect_all_reachable_tensors(
    obj: Any, _seen: set[int] | None = None, _out: list[torch.Tensor] | None = None
) -> list[torch.Tensor]:
    """Collect ALL tensors reachable from `obj` (registered + non-registered, slots, containers, defaultdict factories, frozensets, partials, bound methods, closures/defaults)."""
    seen = _seen if _seen is not None else set()
    out = _out if _out is not None else []
    oid = id(obj)
    if oid in seen:
        return out
    seen.add(oid)
    if torch.is_tensor(obj):
        out.append(obj)
        return out
    if _is_exact_immutable_scalar(obj) or isinstance(obj, (type, types.ModuleType)):
        return out
    if isinstance(obj, nn.Module):
        for _, p in _static_named_parameters(obj, remove_duplicate=True):
            _collect_all_reachable_tensors(p, seen, out)
        for _, b in _static_named_buffers(obj, remove_duplicate=True):
            _collect_all_reachable_tensors(b, seen, out)
        for _, subm in _static_named_modules(obj, remove_duplicate=True):
            for _, av in _iter_instance_attr_items(subm, skip_nn_internal=True):
                _collect_all_reachable_tensors(av, seen, out)
        return out
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        for it in _static_seq_iter(obj):
            _collect_all_reachable_tensors(it, seen, out)
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_all_reachable_tensors(av, seen, out)
        return out
    if isinstance(obj, dict):
        if isinstance(obj, collections.defaultdict) and obj.default_factory is not None:
            _collect_all_reachable_tensors(obj.default_factory, seen, out)
        for k, v in _static_dict_items(obj):
            _collect_all_reachable_tensors(k, seen, out)
            _collect_all_reachable_tensors(v, seen, out)
        if type(obj) not in _EXACT_STD_DICT_CONTAINERS:
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_all_reachable_tensors(av, seen, out)
        return out
    if isinstance(obj, functools.partial):
        _collect_all_reachable_tensors(obj.func, seen, out)
        _collect_all_reachable_tensors(obj.args, seen, out)
        _collect_all_reachable_tensors(obj.keywords, seen, out)
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
            _collect_all_reachable_tensors(av, seen, out)
        return out
    if isinstance(obj, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodType)):
        b_self = getattr(obj, "__self__", None)
        if b_self is not None and not isinstance(b_self, (types.ModuleType, type)):
            _collect_all_reachable_tensors(b_self, seen, out)
        if isinstance(obj, types.MethodType):
            _collect_all_reachable_tensors(obj.__func__, seen, out)
        return out
    if isinstance(obj, types.FunctionType):
        if obj.__closure__:
            for cell in obj.__closure__:
                try:
                    _collect_all_reachable_tensors(cell.cell_contents, seen, out)
                except ValueError:
                    pass
        if obj.__defaults__:
            _collect_all_reachable_tensors(obj.__defaults__, seen, out)
        if obj.__kwdefaults__:
            _collect_all_reachable_tensors(obj.__kwdefaults__, seen, out)
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
            _collect_all_reachable_tensors(av, seen, out)
        return out
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(obj, (np_mod.ndarray, np_mod.void)) and obj.dtype.hasobject:
        for elem in _iter_numpy_object_elements(obj):
            _collect_all_reachable_tensors(elem, seen, out)
        return out
    for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
        _collect_all_reachable_tensors(av, seen, out)
    return out


def _collect_all_reachable_ndarrays(
    obj: Any, _seen: set[int] | None = None, _out: list[Any] | None = None
) -> list[Any]:
    """Collect ALL numeric `np.ndarray` objects reachable from `obj` (for physical byte-range overlap auditing)."""
    np_mod = sys.modules.get("numpy")
    out = _out if _out is not None else []
    if np_mod is None:
        return out
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return out
    seen.add(oid)
    if isinstance(obj, np_mod.ndarray):
        if obj.dtype.hasobject:
            for elem in _iter_numpy_object_elements(obj):
                _collect_all_reachable_ndarrays(elem, seen, out)
        else:
            out.append(obj)
        return out
    if torch.is_tensor(obj) or _is_exact_immutable_scalar(obj) or isinstance(obj, (type, types.ModuleType)):
        return out
    if isinstance(obj, nn.Module):
        for _, subm in _static_named_modules(obj, remove_duplicate=True):
            for _, av in _iter_instance_attr_items(subm, skip_nn_internal=True):
                _collect_all_reachable_ndarrays(av, seen, out)
        return out
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        for it in _static_seq_iter(obj):
            _collect_all_reachable_ndarrays(it, seen, out)
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_all_reachable_ndarrays(av, seen, out)
        return out
    if isinstance(obj, dict):
        if isinstance(obj, collections.defaultdict) and obj.default_factory is not None:
            _collect_all_reachable_ndarrays(obj.default_factory, seen, out)
        for k, v in _static_dict_items(obj):
            _collect_all_reachable_ndarrays(k, seen, out)
            _collect_all_reachable_ndarrays(v, seen, out)
        if type(obj) not in _EXACT_STD_DICT_CONTAINERS:
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_all_reachable_ndarrays(av, seen, out)
        return out
    if isinstance(obj, functools.partial):
        _collect_all_reachable_ndarrays(obj.func, seen, out)
        _collect_all_reachable_ndarrays(obj.args, seen, out)
        _collect_all_reachable_ndarrays(obj.keywords, seen, out)
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
            _collect_all_reachable_ndarrays(av, seen, out)
        return out
    if isinstance(obj, (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodType)):
        b_self = getattr(obj, "__self__", None)
        if b_self is not None and not isinstance(b_self, (types.ModuleType, type)):
            _collect_all_reachable_ndarrays(b_self, seen, out)
        if isinstance(obj, types.MethodType):
            _collect_all_reachable_ndarrays(obj.__func__, seen, out)
        return out
    if isinstance(obj, types.FunctionType):
        if obj.__closure__:
            for cell in obj.__closure__:
                try:
                    _collect_all_reachable_ndarrays(cell.cell_contents, seen, out)
                except ValueError:
                    pass
        if obj.__defaults__:
            _collect_all_reachable_ndarrays(obj.__defaults__, seen, out)
        if obj.__kwdefaults__:
            _collect_all_reachable_ndarrays(obj.__kwdefaults__, seen, out)
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
            _collect_all_reachable_ndarrays(av, seen, out)
        return out
    for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
        _collect_all_reachable_ndarrays(av, seen, out)
    return out
