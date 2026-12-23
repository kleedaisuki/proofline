"""Copy, immutability and NumPy object metadata rules for isolated targets."""

from __future__ import annotations

import builtins
import collections
import copy
import enum
import operator
import sys
import types
from decimal import Decimal
from fractions import Fraction
from typing import Any

import torch
import torch.nn as nn

from proofline.experiments.measurement.inspection import (
    _static_dict_items,
)


def _clone_ndarray_preserve_layout(
    arr: Any,
    *,
    allow_broadcast_fallback: bool = False,
    _base_memo: dict[int, Any] | None = None,
    _ro_roots_out: list[Any] | None = None,
) -> Any:
    """Clone an exact NumPy `ndarray` preserving strides, writeable/aligned/contiguous flags, and root `.base` chain."""
    np_mod = sys.modules.get("numpy")
    if np_mod is None or type(arr) is not np_mod.ndarray:
        raise ValueError("Expected exact numpy.ndarray for layout-preserving clone.")
    if arr.dtype.hasobject:
        raise ValueError("Unsupported object-dtype NumPy ndarray for layout-preserving clone.")
    if (not allow_broadcast_fallback) and _np_dtype_has_unsafe_metadata(arr.dtype):
        raise ValueError("Unsupported NumPy ndarray dtype metadata with mutable state.")
    item_sz = max(1, int(arr.dtype.itemsize))
    strides_t = tuple(int(s) for s in arr.strides)
    shape_t = tuple(int(d) for d in arr.shape)
    has_zero_stride_alias = bool(arr.size > 1 and any(s == 0 for d, s in zip(shape_t, strides_t) if d > 1))
    if has_zero_stride_alias:
        if allow_broadcast_fallback:
            try:
                if item_sz > 0:
                    idx_sl = tuple(
                        slice(0, 1) if (d > 1 and s == 0) else slice(None) for d, s in zip(shape_t, strides_t)
                    )
                    core_src = arr[idx_sl]
                    non_b = [(d, s) for d, s in zip(shape_t, strides_t) if d > 1 and s != 0]
                    non_ov = True
                    prev_sp = item_sz
                    for d_nb, s_nb in sorted(non_b, key=lambda pair: abs(pair[1])):
                        if abs(s_nb) < prev_sp:
                            non_ov = False
                            break
                        prev_sp = d_nb * abs(s_nb)
                    min_b = sum((d - 1) * s for d, s in non_b if s < 0)
                    max_b = sum((d - 1) * s for d, s in non_b if s > 0)
                    span_b = (max_b - min_b) + item_sz
                    if non_ov and span_b <= 64 * 1024 * 1024:
                        raw_buf = np_mod.zeros(span_b, dtype=np_mod.uint8)
                        rel_off = -min_b
                        core_st = tuple(0 if (d > 1 and s == 0) else s for d, s in zip(shape_t, strides_t))
                        dst_core = np_mod.ndarray(
                            shape=core_src.shape, dtype=arr.dtype, buffer=raw_buf, offset=rel_off, strides=core_st
                        )
                        if core_src.size > 0:
                            np_mod.copyto(dst_core, core_src)
                        out_b = np_mod.ndarray(
                            shape=shape_t, dtype=arr.dtype, buffer=raw_buf, offset=rel_off, strides=strides_t
                        )
                        if not arr.flags.writeable:
                            out_b.setflags(write=False)
                        return out_b
                    core = np_mod.array(core_src, copy=True, order="C")
                    b_strides = tuple(
                        0 if (d > 1 and s == 0) else cs for d, s, cs in zip(shape_t, strides_t, core.strides)
                    )
                    out_b = np_mod.ndarray(shape=shape_t, dtype=arr.dtype, buffer=core, offset=0, strides=b_strides)
                    if not arr.flags.writeable:
                        out_b.setflags(write=False)
                    return out_b
            except Exception:
                pass
            if arr.size > 16_777_216:
                raise ValueError("Unsupported huge 0-stride NumPy ndarray fallback clone.")
            return copy.deepcopy(arr)
        raise ValueError("Unsupported NumPy ndarray with 0-stride self-aliasing dimensions in example_input.")
    deferred_root_ro: Any = None
    if arr.base is None:
        if arr.flags.c_contiguous:
            out = np_mod.array(arr, copy=True, order="C")
        elif arr.flags.f_contiguous:
            out = np_mod.array(arr, copy=True, order="F")
        else:
            if allow_broadcast_fallback:
                return copy.deepcopy(arr)
            raise ValueError("Unsupported non-contiguous standalone NumPy ndarray without view base.")
    else:
        root = arr.base
        seen_bases: set[int] = set()
        while getattr(root, "base", None) is not None:
            rid_b = id(root)
            if rid_b in seen_bases:
                break
            seen_bases.add(rid_b)
            root = root.base
        if (
            type(root) is not np_mod.ndarray
            or root.dtype.hasobject
            or not (root.flags.c_contiguous or root.flags.f_contiguous)
            or int(root.nbytes) > 256 * 1024 * 1024
        ):
            if allow_broadcast_fallback:
                return copy.deepcopy(arr)
            raise ValueError(
                "Unsupported NumPy ndarray view base (non-ndarray, object-dtype, non-contiguous, or exceeds 256 MiB)."
            )
        arr_ptr = int(arr.__array_interface__["data"][0])
        root_ptr = int(root.__array_interface__["data"][0])
        rel_byte_off = arr_ptr - root_ptr
        if arr.size == 0:
            if not (0 <= rel_byte_off <= int(root.nbytes)):
                if allow_broadcast_fallback:
                    return copy.deepcopy(arr)
                raise ValueError("NumPy empty view points outside its root base buffer.")
            use_off = rel_byte_off
        else:
            min_rel = sum((d - 1) * st for d, st in zip(shape_t, strides_t) if d > 1 and st < 0)
            max_rel = sum((d - 1) * st for d, st in zip(shape_t, strides_t) if d > 1 and st > 0)
            if (rel_byte_off + min_rel) < 0 or (rel_byte_off + max_rel + item_sz) > int(root.nbytes):
                if allow_broadcast_fallback:
                    return copy.deepcopy(arr)
                raise ValueError("NumPy view stride span falls outside its root base buffer.")
            use_off = rel_byte_off
        root_id = id(root)
        root_clone = _base_memo.get(root_id) if _base_memo is not None else None
        if root_clone is None:
            r_order = "C" if root.flags.c_contiguous else "F"
            root_clone = np_mod.array(root, copy=True, order=r_order)
            if _base_memo is not None:
                _base_memo[root_id] = root_clone
            if not root.flags.writeable:
                if _ro_roots_out is not None:
                    _ro_roots_out.append(root_clone)
                else:
                    deferred_root_ro = root_clone
        out = np_mod.ndarray(
            shape=shape_t,
            dtype=arr.dtype,
            buffer=root_clone,
            offset=use_off,
            strides=strides_t,
        )
    if not arr.flags.writeable:
        out.setflags(write=False)
    if deferred_root_ro is not None and deferred_root_ro.flags.writeable:
        deferred_root_ro.setflags(write=False)
    base_mismatch = bool(out.base is not None) != bool(arr.base is not None)
    if (not base_mismatch) and isinstance(arr.base, np_mod.ndarray):
        base_mismatch = not (
            isinstance(out.base, np_mod.ndarray)
            and out.base.dtype == arr.base.dtype
            and tuple(out.base.shape) == tuple(arr.base.shape)
            and int(out.base.size) == int(arr.base.size)
            and tuple(int(s) for s in out.base.strides) == tuple(int(s) for s in arr.base.strides)
        )
    mismatch = (
        tuple(out.shape) != shape_t
        or out.dtype != arr.dtype
        or tuple(int(s) for s in out.strides) != strides_t
        or bool(out.flags.writeable) != bool(arr.flags.writeable)
        or bool(out.flags.aligned) != bool(arr.flags.aligned)
        or bool(out.flags.c_contiguous) != bool(arr.flags.c_contiguous)
        or bool(out.flags.f_contiguous) != bool(arr.flags.f_contiguous)
        or base_mismatch
    )
    if mismatch:
        if allow_broadcast_fallback:
            return copy.deepcopy(arr)
        raise ValueError(
            "Failed to preserve NumPy ndarray layout/flags/view topology across isolated clone "
            f"(strides={strides_t}, writeable={arr.flags.writeable}, aligned={arr.flags.aligned}, is_view={arr.base is not None})."
        )
    return out


_EXACT_STD_SEQ_CONTAINERS = (tuple, list, set, frozenset, collections.deque)


_EXACT_STD_DICT_CONTAINERS = (dict, collections.OrderedDict, collections.defaultdict)


_EXACT_SAFE_COPY_TYPES = _EXACT_STD_SEQ_CONTAINERS + _EXACT_STD_DICT_CONTAINERS


_COPY_PROTOCOL_HOOKS = (
    "__deepcopy__",
    "__getstate__",
    "__setstate__",
    "__reduce__",
    "__reduce_ex__",
    "__getnewargs__",
    "__getnewargs_ex__",
)


_BUILTIN_SAFE_COPY_HOOK_IMPLS: dict[str, tuple[Any, ...]] = {
    h: tuple(
        fn
        for fn in {getattr(base_cls, h, None) for base_cls in (object, *_EXACT_SAFE_COPY_TYPES)}
        if fn is not None
    )
    for h in _COPY_PROTOCOL_HOOKS
}


_EXACT_IMMUTABLE_SCALAR_TYPES = frozenset(
    {
        type(None),
        bool,
        int,
        float,
        complex,
        str,
        bytes,
        range,
        type(Ellipsis),
        type(NotImplemented),
        Fraction,
        Decimal,
        torch.dtype,
        torch.device,
        torch.layout,
        torch.memory_format,
    }
)


def _is_exact_immutable_scalar(val: Any) -> bool:
    """Exact-class scalar allowlist rejecting primitive subclasses like `StatefulInt(int)` via identity-only `is` checks."""
    t = type(val)
    return any(t is allowed for allowed in _EXACT_IMMUTABLE_SCALAR_TYPES)


_SAFE_COPY_PROTOCOL_MODULES = (
    "builtins",
    "math",
    "cmath",
    "operator",
    "itertools",
    "numbers",
    "collections",
    "torch",
    "numpy",
    "fractions",
    "decimal",
    "enum",
    "pathlib",
    "re",
    "dataclasses",
    "typing",
)


def _is_safe_std_module(mod_name: str) -> bool:
    """Exact or dot-separated submodule match (prevents `'re'` from matching `'research'`/`'registry'`)."""
    return any(mod_name == m or mod_name.startswith(m + ".") for m in _SAFE_COPY_PROTOCOL_MODULES)


def _is_trusted_module_obj(val: Any) -> bool:
    """Only genuine live stdlib/torch/numpy module objects are treated as trusted readonly namespaces."""
    if type(val) is not types.ModuleType:
        return False
    mname = str(getattr(val, "__name__", "") or "")
    if not _is_safe_std_module(mname):
        return False
    return sys.modules.get(mname) is val


def _is_trusted_immutable_type(val: Any) -> bool:
    """Only genuine trusted builtin/stdlib/torch/numpy types are immutable; rejects user classes like `Shared`."""
    if type(val) is not type:
        return False
    mname = str(getattr(val, "__module__", "") or "")
    if not _is_safe_std_module(mname):
        return False
    if mname == "builtins":
        return getattr(builtins, val.__name__, None) is val
    mod_obj = sys.modules.get(mname)
    if mod_obj is None:
        return False
    cur: Any = mod_obj
    for part in str(getattr(val, "__qualname__", "") or "").split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return False
    return cur is val


_HOOK_DICT_ATTRS = (
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
    "_state_dict_hooks",
    "_state_dict_pre_hooks",
    "_load_state_dict_pre_hooks",
    "_load_state_dict_post_hooks",
)


_GLOBAL_NN_HOOK_REGISTRIES = (
    "_global_forward_hooks",
    "_global_forward_pre_hooks",
    "_global_backward_hooks",
    "_global_backward_pre_hooks",
    "_global_state_dict_pre_hooks",
    "_global_state_dict_post_hooks",
)


def _has_global_nn_module_hooks() -> bool:
    """Detect active PyTorch global `nn.Module` hooks that execute even on isolated clones."""
    mod_mod = getattr(nn.modules, "module", None)
    if mod_mod is None:
        return False
    for reg_name in _GLOBAL_NN_HOOK_REGISTRIES:
        reg = getattr(mod_mod, reg_name, None)
        if isinstance(reg, dict) and len(reg) > 0:
            return True
    return False


_UNSAFE_BUILTIN_ESCAPE_OBJS: tuple[Any, ...] = (
    eval,
    exec,
    compile,
    __import__,
    open,
    input,
    breakpoint,
    setattr,
    delattr,
    vars,
    globals,
    locals,
    operator.setitem,
    operator.delitem,
    operator.attrgetter,
    operator.methodcaller,
)


_UNSAFE_BUILTIN_ESCAPE_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "setattr",
        "delattr",
        "vars",
        "globals",
        "locals",
        "setitem",
        "delitem",
        "attrgetter",
        "methodcaller",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__subclasses__",
    }
)


def _is_safe_unbound_builtin(val: Any) -> bool:
    """Only pure side-effect-free builtins unbound or bound to trusted stdlib/torch modules or trusted immutable types are immutable."""
    if not isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType)):
        return False
    for bad_b in _UNSAFE_BUILTIN_ESCAPE_OBJS:
        if val is bad_b:
            return False
    try:
        b_name = object.__getattribute__(val, "__name__")
    except Exception:
        b_name = None
    if isinstance(b_name, str) and (
        b_name in _UNSAFE_BUILTIN_ESCAPE_NAMES or b_name in _UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS
    ):
        return False
    b_self = getattr(val, "__self__", None)
    if b_self is None:
        return True
    if isinstance(b_self, types.ModuleType):
        return _is_trusted_module_obj(b_self)
    if isinstance(b_self, type):
        return _is_trusted_immutable_type(b_self)
    return False


_SAFE_ENUM_INTERNAL_ATTRS = frozenset(
    {
        "__module__",
        "__doc__",
        "__qualname__",
        "__firstlineno__",
        "__static_attributes__",
        "__annotations__",
        "__dict__",
        "__weakref__",
        "__new__",
        "__format__",
        "__members__",
        "_generate_next_value_",
        "_new_member_",
        "_use_args_",
        "_member_names_",
        "_member_map_",
        "_value2member_map_",
        "_unhashable_values_",
        "_unhashable_values_map_",
        "_member_type_",
        "_value_repr_",
        "_all_bits_",
        "_flag_mask_",
        "_singles_mask_",
        "_inverted_",
        "_boundary_",
    }
)


def _is_clean_immutable_enum_member(val: Any) -> bool:
    if not (isinstance(val, enum.Enum) and not callable(val)):
        return False
    cls_e = type(val)
    if type(cls_e) is not enum.EnumMeta:
        return False
    if not _is_exact_immutable_scalar(getattr(val, "_value_", None)):
        return False
    ed = getattr(val, "__dict__", None)
    if not isinstance(ed, dict):
        return False
    if not all(
        (ek == "__objclass__" and ev is cls_e) or (type(ek) is str and _is_exact_immutable_scalar(ev))
        for ek, ev in _static_dict_items(ed)
    ):
        return False
    for base in cls_e.__mro__:
        if (
            base in (object, enum.Enum, enum.IntEnum, enum.Flag, enum.IntFlag, int, str)
            or base.__module__ == "enum"
        ):
            continue
        for ck, cv in base.__dict__.items():
            if ck in _SAFE_ENUM_INTERNAL_ATTRS:
                continue
            # CPython 3.13 records hashable scalar values in a second enum index.
            if ck == "_hashable_values_" and ck in vars(enum.Enum):
                if type(cv) is not list or not all(_is_exact_immutable_scalar(x) for x in cv):
                    return False
                continue
            if isinstance(cv, cls_e):
                if not _is_exact_immutable_scalar(getattr(cv, "_value_", None)):
                    return False
                continue
            if not _is_exact_immutable_scalar(cv):
                return False
    return True


def _is_strictly_immutable(val: Any, _seen: set[int] | None = None) -> bool:
    """Strict transitive immutability check (rejects arbitrary user classes/modules, primitive subclasses, AND tuple/frozenset subclasses)."""
    seen = _seen if _seen is not None else set()
    oid = id(val)
    if oid in seen:
        return True
    seen.add(oid)
    if _is_exact_immutable_scalar(val):
        return True
    if _is_clean_immutable_enum_member(val):
        return True
    if isinstance(val, types.ModuleType):
        return _is_trusted_module_obj(val)
    if isinstance(val, type):
        return _is_trusted_immutable_type(val)
    if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType)):
        return _is_safe_unbound_builtin(val)
    # Only EXACT tuple/frozenset (subclasses can carry mutable __dict__ or writable __slots__)
    if type(val) is tuple or type(val) is frozenset:
        return all(_is_strictly_immutable(v, seen) for v in val)
    return False


def _np_dtype_has_unsafe_metadata(
    dt: Any,
    _seen: set[int] | None = None,
    _safe_memo: set[int] | None = None,
) -> bool:
    """Recursively reject NumPy dtypes carrying mutable `.metadata` in O(unique dtypes) across DAGs."""
    if dt is None:
        return False
    seen = _seen if _seen is not None else set()
    safe_memo = _safe_memo if _safe_memo is not None else set()
    did = id(dt)
    if did in safe_memo or did in seen:
        return False
    seen.add(did)
    try:
        meta = getattr(dt, "metadata", None)
        if meta is not None:
            if not isinstance(meta, (dict, types.MappingProxyType)):
                return True
            for mk, mv in meta.items():
                if not (_is_strictly_immutable(mk) and _is_strictly_immutable(mv)):
                    return True
        subdt = getattr(dt, "subdtype", None)
        if subdt is not None:
            base_sub = subdt[0] if isinstance(subdt, tuple) else subdt
            if _np_dtype_has_unsafe_metadata(base_sub, seen, safe_memo):
                return True
        fields = getattr(dt, "fields", None)
        if fields:
            for _fn, finfo in fields.items():
                fdt = finfo[0] if isinstance(finfo, tuple) else finfo
                if _np_dtype_has_unsafe_metadata(fdt, seen, safe_memo):
                    return True
        safe_memo.add(did)
        return False
    finally:
        seen.discard(did)


def _serialize_np_dtype_metadata_safe(
    dt: Any,
    _active: set[int] | None = None,
    _memo: dict[int, Any] | None = None,
) -> Any:
    """Return deterministic JSON-serializable metadata summary if a NumPy dtype has immutable metadata."""
    if dt is None:
        return None
    active = _active if _active is not None else set()
    memo = _memo if _memo is not None else {}
    did = id(dt)
    if did in active:
        return None
    if did in memo:
        return memo[did]
    active.add(did)
    try:
        out: dict[str, Any] = {}
        meta = getattr(dt, "metadata", None)
        if meta is not None:
            if not isinstance(meta, (dict, types.MappingProxyType)):
                res_bad = {"__unsafe__": type(meta).__qualname__}
                memo[did] = res_bad
                return res_bad
            m_items = []
            for mk, mv in sorted(meta.items(), key=lambda kv: repr(kv[0])):
                if _is_strictly_immutable(mk) and _is_strictly_immutable(mv):
                    m_items.append([repr(mk), repr(mv)])
                else:
                    m_items.append([repr(mk), f"__mutable__:{type(mv).__qualname__}"])
            if m_items:
                out["meta"] = m_items
        subdt = getattr(dt, "subdtype", None)
        if subdt is not None:
            base_sub = subdt[0] if isinstance(subdt, tuple) else subdt
            sm = _serialize_np_dtype_metadata_safe(base_sub, active, memo)
            if sm is not None:
                out["subdtype"] = sm
        fields = getattr(dt, "fields", None)
        if fields:
            f_out = {}
            for fn, finfo in sorted(fields.items(), key=lambda kv: str(kv[0])):
                fdt = finfo[0] if isinstance(finfo, tuple) else finfo
                fm = _serialize_np_dtype_metadata_safe(fdt, active, memo)
                if fm is not None:
                    f_out[str(fn)] = fm
            if f_out:
                out["fields"] = f_out
        res = out if out else None
        memo[did] = res
        return res
    finally:
        active.discard(did)


_UNSAFE_GLOBAL_STATE_MUTATOR_ATTRS = frozenset(
    {
        "set_default_dtype",
        "set_default_device",
        "set_default_tensor_type",
        "set_float32_matmul_precision",
        "set_num_threads",
        "set_num_interop_threads",
        "set_grad_enabled",
        "set_autocast_enabled",
        "set_autocast_gpu_dtype",
        "set_autocast_cpu_dtype",
        "set_autocast_cache_enabled",
        "use_deterministic_algorithms",
        "set_deterministic_debug_mode",
        "methodcaller",
        "attrgetter",
        "setitem",
        "delitem",
        "set_rng_state",
        "manual_seed",
        "manual_seed_all",
        "seed",
        "set_printoptions",
        "seterr",
        "set_flush_denormal",
        "set_anomaly_enabled",
        "set_detect_anomaly",
        "allow_tf32",
        "allow_fp16_reduced_precision_reduction",
        "allow_bf16_reduced_precision_reduction",
        "allow_fp16_accumulation",
        "set_device",
        "set_stream",
        "set_per_process_memory_fraction",
        "set_sync_debug_mode",
        "set_warn_always",
        "set_vital",
        "set_flags",
        "set_recursionlimit",
        "filterwarnings",
        "simplefilter",
        "resetwarnings",
        "_getframe",
        "_current_frames",
        "exc_info",
        "get_referrers",
        "get_referents",
        "get_objects",
    }
)
