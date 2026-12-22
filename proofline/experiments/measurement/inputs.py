"""Seed, validate and materialize an input graph while preserving storage topology."""

from __future__ import annotations

import collections
import copy
import functools
import sys
import types
from typing import Any

import torch
import torch.nn as nn

from proofline.experiments.measurement.code_inspection import (
    _class_has_unisolated_state,
    _has_any_unisolated_reachable_class_state,
)
from proofline.experiments.measurement.copy_policy import (
    _clone_ndarray_preserve_layout,
    _is_exact_immutable_scalar,
    _is_strictly_immutable,
    _np_dtype_has_unsafe_metadata,
)
from proofline.experiments.measurement.inspection import (
    _has_inspectable_python_state,
    _iter_instance_attr_items,
    _object_has_custom_instance_attrs_or_slots,
    _static_deque_maxlen,
    _static_dict_items,
    _static_instance_dict,
    _static_namedtuple_fields,
    _static_seq_iter,
)
from proofline.experiments.measurement.reachability import (
    _collect_all_reachable_ndarrays,
    _collect_all_reachable_tensors,
)
from proofline.experiments.measurement.storage import (
    _contains_tensor,
    _has_overlapping_distinct_storages,
    _meta_storage_identity_key,
    _storage_identity_key,
)
from proofline.experiments.measurement.type_inspection import (
    _collect_orig_mutable_ids,
    _has_custom_copy_protocol,
    _instance_has_custom_copy_hooks,
    _is_clean_namedtuple_class,
)


def _reapply_lazy_view_flags(v: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Preserve PyTorch lazy conjugate, lazy negative view bits, `requires_grad`, and exact `nn.Parameter` class on reconstructed storage views."""
    req_g = bool(src.requires_grad)
    is_param = type(src) is nn.Parameter
    out = v
    if (not is_param) and req_g and (not out.requires_grad) and (out.is_floating_point() or out.is_complex()):
        out.requires_grad_(True)
    if bool(out.is_conj()) != bool(src.is_conj()):
        out = out.conj()
    if bool(out.is_neg()) != bool(src.is_neg()):
        if hasattr(torch, "_neg_view"):
            out = torch._neg_view(out)
        else:
            out = out.neg()
    if is_param:
        return nn.Parameter(out, requires_grad=req_g)
    return out


def _derive_view_from_base(
    base_c: torch.Tensor,
    dt_use: torch.dtype,
    sizes: tuple[int, ...],
    strides: tuple[int, ...],
    offset: int,
) -> torch.Tensor:
    """Construct a storage view directly from cloned root `base_c` preserving `_base` and shared `_version`."""
    with torch.no_grad():
        if base_c.dtype == dt_use:
            return base_c.as_strided(sizes, strides, offset)
        n_st_b = int(base_c.untyped_storage().nbytes())
        eb_b = max(1, int(base_c.element_size()))
        eb_t = max(1, int(torch.empty(0, dtype=dt_use).element_size()))
        base_1d = base_c.as_strided((n_st_b // eb_b,), (1,), 0)
        if base_c.is_complex() and not dt_use.is_complex and dt_use.is_floating_point and eb_b == 2 * eb_t:
            return torch.view_as_real(base_1d).reshape(-1).as_strided(sizes, strides, offset)
        if (not base_c.is_complex()) and base_c.is_floating_point() and dt_use.is_complex and eb_t == 2 * eb_b:
            n_pairs = (n_st_b // eb_b) // 2
            return torch.view_as_complex(base_1d[: n_pairs * 2].reshape(n_pairs, 2)).as_strided(
                sizes, strides, offset
            )
        u8_v = base_1d.view(torch.uint8)
        typed_v = u8_v[: (n_st_b // eb_t) * eb_t].view(dt_use)
        return typed_v.as_strided(sizes, strides, offset)


def _clone_tensor_preserve_storage(
    t: torch.Tensor,
    dev: torch.device,
    dt_use: torch.dtype,
    storage_memo: dict[tuple[Any, ...], Any],
    storage_dtypes_seen: dict[tuple[Any, ...], set[torch.dtype]] | None = None,
    storage_view_counts: dict[tuple[Any, ...], int] | None = None,
    base_clone_memo: dict[int, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Clone a materialized tensor preserving overlapping views, exact `_base` root/view & `_version` topology, conj/neg bits, distinct 0-byte storages, and rejecting lossy mixed-dtype casts."""
    if base_clone_memo is not None and t._base is None and id(t) in base_clone_memo:
        return base_clone_memo[id(t)]
    st_k = _storage_identity_key(t) or ("fallback", id(t), str(t.device))
    if storage_dtypes_seen is not None:
        sd_set = storage_dtypes_seen.setdefault(st_k, set())
        sd_set.add(t.dtype)
        if t._base is not None:
            sd_set.add(t._base.dtype)
        if len(sd_set) > 1 and dt_use != t.dtype:
            raise ValueError(
                f"Input contains mixed-dtype reinterpretation views ({sorted(str(d) for d in sd_set)}) "
                f"sharing one underlying storage; casting to {dt_use} cannot preserve both value conversion and byte aliasing."
            )

    def _get_cloned_storage_carrier(src_t: torch.Tensor, tgt_dt: torch.dtype) -> torch.Tensor:
        r_st = src_t.untyped_storage()
        if tgt_dt == src_t.dtype:
            skey = ("raw", st_k, str(dev))
            c_u8 = storage_memo.get(skey)
            if c_u8 is None:
                raw_u8 = torch.empty(0, dtype=torch.uint8, device=src_t.device).set_(
                    r_st, 0, (r_st.nbytes(),), (1,)
                )
                c_u8 = raw_u8.detach().to(device=dev).clone()
                storage_memo[skey] = c_u8
            return c_u8
        ckey = ("cast", st_k, src_t.dtype, tgt_dt, str(dev))
        c_base = storage_memo.get(ckey)
        if c_base is None:
            elem_b = max(1, src_t.element_size())
            n_st_elems = r_st.nbytes() // elem_b
            base_1d = torch.empty(0, dtype=src_t.dtype, device=src_t.device).set_(r_st, 0, (n_st_elems,), (1,))
            c_base = base_1d.detach().to(device=dev, dtype=tgt_dt).clone()
            storage_memo[ckey] = c_base
        return c_base

    if t._base is not None:
        orig_base = t._base
        b_id = id(orig_base)
        base_c = base_clone_memo.get(b_id) if base_clone_memo is not None else None
        if base_c is None:
            base_dt = dt_use if (orig_base.dtype == t.dtype) else orig_base.dtype
            carrier_b = _get_cloned_storage_carrier(orig_base, base_dt)
            b_raw = torch.empty(0, dtype=base_dt, device=dev).set_(
                carrier_b.untyped_storage(), orig_base.storage_offset(), orig_base.size(), orig_base.stride()
            )
            base_c = _reapply_lazy_view_flags(b_raw, orig_base)
            if base_clone_memo is not None:
                base_clone_memo[b_id] = base_c
        v = _derive_view_from_base(base_c, dt_use, tuple(t.size()), tuple(t.stride()), int(t.storage_offset()))
        return _reapply_lazy_view_flags(v, t)

    carrier = _get_cloned_storage_carrier(t, dt_use)
    v = torch.empty(0, dtype=dt_use, device=dev).set_(
        carrier.untyped_storage(), t.storage_offset(), t.size(), t.stride()
    )
    out = _reapply_lazy_view_flags(v, t)
    if base_clone_memo is not None:
        base_clone_memo[id(t)] = out
    return out


def _verify_input_clone_disjoint(orig: Any, clone: Any) -> bool:
    """Verify cloned input graph shares ZERO mutable object IDs or tensor storages with `orig`."""
    orig_mut_ids: set[int] = set()
    orig_st_keys: set[tuple[Any, ...]] = set()
    _collect_orig_mutable_ids(orig, orig_mut_ids, orig_st_keys)
    clone_mut_ids: set[int] = set()
    clone_st_keys: set[tuple[Any, ...]] = set()
    _collect_orig_mutable_ids(clone, clone_mut_ids, clone_st_keys)
    return orig_mut_ids.isdisjoint(clone_mut_ids) and orig_st_keys.isdisjoint(clone_st_keys)


def _validate_supported_input_graph(
    val: Any,
    _active: set[int] | None = None,
    _tensors_out: list[torch.Tensor] | None = None,
    _done: set[int] | None = None,
    _ndarrays_out: list[Any] | None = None,
) -> None:
    """Unified O(nodes) pre-flight input graph validator (deeply rejects cycles, unsupported container subclasses, nested callables/types/modules/generators/nn.Module inside custom leaves, custom instance attrs on tensors/hidden `_base`/containers, detached `_base` views, object-dtype NumPy arrays, tensor subclasses, opaque identity-eq leaves, overlapping distinct tensor/NumPy buffers, multi-root shared storages, and custom copy hooks BEFORE fingerprint/execution)."""
    is_top = _active is None
    active = _active if _active is not None else set()
    tensors = _tensors_out if _tensors_out is not None else []
    done = _done if _done is not None else set()
    ndarrays = _ndarrays_out if _ndarrays_out is not None else []

    if torch.is_tensor(val):
        vid_t = id(val)
        if vid_t in done:
            return
        if type(val) not in (torch.Tensor, nn.Parameter):
            raise ValueError(
                f"Custom Tensor/Parameter subclass {type(val).__qualname__!r} is not supported in example_input."
            )
        if val.layout != torch.strided:
            raise ValueError(f"Unsupported non-strided tensor layout {val.layout} in example_input.")
        if val.grad is not None:
            raise ValueError(
                f"example_input {type(val).__qualname__} carries a non-None .grad tensor, "
                "which isolated cloning and torch.no_grad execution cannot preserve."
            )
        if _instance_has_custom_copy_hooks(val):
            raise ValueError("example_input tensor carries an instance-level copy/pickle hook.")
        if _object_has_custom_instance_attrs_or_slots(val):
            raise ValueError(
                f"example_input {type(val).__qualname__} carries custom Python instance attributes or slots, "
                "which cannot be preserved across isolated cloning."
            )
        if val._base is not None:
            base_t = val._base
            val_st_k = _storage_identity_key(val) if val.device.type != "meta" else _meta_storage_identity_key(val)
            base_st_k = (
                _storage_identity_key(base_t)
                if base_t.device.type != "meta"
                else _meta_storage_identity_key(base_t)
            )
            if val_st_k is None or base_st_k is None or val_st_k != base_st_k:
                raise ValueError(
                    "example_input tensor view has storage detached from its _base tensor (e.g. via set_()); "
                    "isolated cloning cannot preserve detached _base topology."
                )
            # Recursively validate hidden `_base` root (exact type, copy hooks, custom Python attrs/slots).
            if id(base_t) not in active:
                active.add(vid_t)
                try:
                    _validate_supported_input_graph(base_t, active, tensors, done, ndarrays)
                finally:
                    active.discard(vid_t)
        tensors.append(val)
        done.add(vid_t)
        return

    if _is_exact_immutable_scalar(val):
        return

    if isinstance(val, (tuple, list, dict)):
        vid = id(val)
        if vid in active:
            raise ValueError("Cyclic input containers are not supported in benchmark_pair.")
        if vid in done:
            return
        cls = type(val)
        if cls not in (tuple, list, dict, collections.OrderedDict, collections.defaultdict):
            is_clean_nt = (
                isinstance(val, tuple)
                and _is_clean_namedtuple_class(cls)
                and _static_instance_dict(val) is None
                and not _instance_has_custom_copy_hooks(val)
                and not _class_has_unisolated_state(cls)
            )
            if not is_clean_nt:
                raise ValueError(
                    f"Unsupported input container subclass {cls.__qualname__!r}: use plain tuple, list, dict, "
                    "OrderedDict, defaultdict, or standard slot-free NamedTuple without custom __new__."
                )
        else:
            if _object_has_custom_instance_attrs_or_slots(val):
                raise ValueError(
                    f"example_input container {cls.__qualname__!r} carries custom Python instance attributes or slots, "
                    "which cannot be preserved across isolated cloning."
                )
            if cls is collections.defaultdict:
                df = val.default_factory
                if df is not None and not _is_strictly_immutable(df):
                    raise ValueError(
                        "benchmark_pair cannot safely isolate input collections.defaultdict with a stateful or non-immutable default_factory."
                    )
        active.add(vid)
        try:
            if isinstance(val, dict):
                for k, v in _static_dict_items(val):
                    _validate_supported_input_graph(k, active, tensors, done, ndarrays)
                    _validate_supported_input_graph(v, active, tensors, done, ndarrays)
            else:
                for v in _static_seq_iter(val):
                    _validate_supported_input_graph(v, active, tensors, done, ndarrays)
        finally:
            active.discard(vid)
        done.add(vid)
    elif isinstance(val, (set, frozenset, collections.deque)):
        vid = id(val)
        if vid in active:
            raise ValueError("Cyclic input containers are not supported in benchmark_pair.")
        if vid in done:
            return
        cls = type(val)
        if cls not in (set, frozenset, collections.deque):
            raise ValueError(
                f"Unsupported input container subclass {cls.__qualname__!r}: use plain set, frozenset, or deque."
            )
        if _object_has_custom_instance_attrs_or_slots(val):
            raise ValueError(
                f"example_input container {cls.__qualname__!r} carries custom Python instance attributes or slots."
            )
        active.add(vid)
        try:
            elems_seq = list(_static_seq_iter(val))
            if cls in (set, frozenset) and any(_contains_tensor(v) for v in elems_seq):
                raise ValueError(
                    f"Input {cls.__name__} containing Tensor(s) is not supported (unordered tensor collections cannot preserve deterministic alias/comparison semantics); use tuple, list, or deque."
                )
            for v in elems_seq:
                _validate_supported_input_graph(v, active, tensors, done, ndarrays)
        finally:
            active.discard(vid)
        done.add(vid)
    else:
        # Reject ALL callables (including custom callable instances with `__call__`!), types, modules, generators, coroutines, frames, code objects, memoryviews, and nn.Module ANYWHERE in example_input
        if callable(val) or isinstance(
            val,
            (
                types.FunctionType,
                types.MethodType,
                types.BuiltinFunctionType,
                types.BuiltinMethodType,
                functools.partial,
                types.ModuleType,
                type,
                types.GeneratorType,
                types.CoroutineType,
                types.AsyncGeneratorType,
                types.CodeType,
                types.FrameType,
                types.TracebackType,
                memoryview,
                nn.Module,
            ),
        ):
            raise ValueError(
                f"Unsupported callable, type, module, or non-isolatable leaf {type(val).__qualname__!r} in example_input "
                "(deepcopy cannot isolate callable/type/module/runtime-object state)."
            )
        if type(val) is bytearray:
            pass
        else:
            np_mod = sys.modules.get("numpy")
            if np_mod is not None and isinstance(val, (np_mod.ndarray, np_mod.generic)):
                if (
                    (isinstance(val, np_mod.ndarray) and type(val) is not np_mod.ndarray)
                    or _has_custom_copy_protocol(val)
                    or _object_has_custom_instance_attrs_or_slots(val)
                ):
                    raise ValueError(f"Unsupported NumPy input subclass/hook on {type(val).__qualname__!r}.")
                if _np_dtype_has_unsafe_metadata(val.dtype):
                    raise ValueError(
                        f"Unsupported NumPy dtype metadata with mutable state on {type(val).__qualname__!r}."
                    )
                if val.dtype.hasobject:
                    # Reject object-dtype NumPy arrays/scalars (deepcopy bypasses tensor dtype/device materialization AND breaks internal alias mutation auditing).
                    raise ValueError(
                        f"Unsupported object-dtype NumPy {type(val).__qualname__!r} in example_input "
                        "(object arrays cannot guarantee unified tensor materialization or internal alias mutation auditing); "
                        "use standard Python containers (tuple/list/dict) or numeric NumPy arrays."
                    )
                if isinstance(val, np_mod.ndarray):
                    _clone_ndarray_preserve_layout(val)
                    ndarrays.append(val)
            else:
                vid = id(val)
                if vid in active:
                    raise ValueError("Cyclic custom input objects are not supported in benchmark_pair.")
                if vid in done:
                    return
                if _has_custom_copy_protocol(val):
                    raise ValueError(
                        f"Unsupported input leaf {type(val).__qualname__!r} with custom copy/pickle protocol."
                    )
                # Audit reachable class-level mutable state on custom input leaves with the same rigor as nn.Module
                if _has_any_unisolated_reachable_class_state(val):
                    raise ValueError(
                        f"Unsupported input leaf {type(val).__qualname__!r} with mutable or unisolated class-level state."
                    )
                if _collect_all_reachable_tensors(val):
                    raise ValueError(
                        f"Unsupported non-container object {type(val).__qualname__!r} holding tensors in example_input; "
                        "pass tensors via tuple, list, dict, deque, or NamedTuple."
                    )
                if type(val).__eq__ is object.__eq__ and not _has_inspectable_python_state(val):
                    raise ValueError(
                        f"Unsupported opaque custom input leaf {type(val).__qualname__!r} with identity-only __eq__."
                    )
                # Deeply validate ALL instance attributes & slots of custom input objects so nested functions/types/modules/cycles cannot slip past.
                active.add(vid)
                try:
                    for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                        _validate_supported_input_graph(av, active, tensors, done, ndarrays)
                finally:
                    active.discard(vid)
                done.add(vid)

    if is_top and (tensors or ndarrays):
        if _has_overlapping_distinct_storages(tensors, ndarrays_a=ndarrays):
            raise ValueError(
                "example_input contains distinct storages or NumPy arrays with overlapping physical memory ranges "
                "(e.g., overlapping NumPy slices or torch.from_numpy(a) paired with a); isolated cloning cannot preserve overlapping external buffers."
            )
        # Reject multiple distinct root tensors sharing one underlying storage (e.g. `(x, x.detach())` vs `(x, set_(x.storage))`),
        # because PyTorch does not expose C++ VariableVersion identity without mutating inputs.
        roots_by_st: dict[tuple[Any, ...], set[int]] = {}
        for t_chk in tensors:
            st_k_chk = (
                _storage_identity_key(t_chk) if t_chk.device.type != "meta" else _meta_storage_identity_key(t_chk)
            )
            if st_k_chk is None:
                continue
            b_root = t_chk._base if t_chk._base is not None else t_chk
            roots_by_st.setdefault(st_k_chk, set()).add(id(b_root))
        if any(len(rids) > 1 for rids in roots_by_st.values()):
            raise ValueError(
                "example_input contains multiple distinct root tensors (e.g. x and x.detach() or independent set_() roots) "
                "sharing one underlying storage; isolated cloning cannot provably distinguish shared vs independent C++ version counters without mutating inputs."
            )


def _check_no_cycles_and_collect_storage_dtypes(
    val: Any,
    _active: set[int] | None = None,
    _storage_dtypes: dict[tuple[Any, ...], set[torch.dtype]] | None = None,
    _done: set[int] | None = None,
) -> dict[tuple[Any, ...], set[torch.dtype]]:
    active = _active if _active is not None else set()
    st_dtypes = _storage_dtypes if _storage_dtypes is not None else {}
    done = _done if _done is not None else set()
    if torch.is_tensor(val):
        st_k = _storage_identity_key(val) if val.device.type != "meta" else _meta_storage_identity_key(val)
        if st_k is not None:
            sd = st_dtypes.setdefault(st_k, set())
            sd.add(val.dtype)
            if val._base is not None:
                sd.add(val._base.dtype)
        return st_dtypes
    if isinstance(val, (tuple, list, dict, collections.deque, set, frozenset)):
        vid = id(val)
        if vid in active:
            raise ValueError("Cyclic input containers are not supported in benchmark_pair.")
        if vid in done:
            return st_dtypes
        active.add(vid)
        try:
            if isinstance(val, dict):
                if isinstance(val, collections.defaultdict) and val.default_factory is not None:
                    _check_no_cycles_and_collect_storage_dtypes(val.default_factory, active, st_dtypes, done)
                for k, v in _static_dict_items(val):
                    _check_no_cycles_and_collect_storage_dtypes(k, active, st_dtypes, done)
                    _check_no_cycles_and_collect_storage_dtypes(v, active, st_dtypes, done)
            else:
                for v in _static_seq_iter(val):
                    _check_no_cycles_and_collect_storage_dtypes(v, active, st_dtypes, done)
        finally:
            active.discard(vid)
        done.add(vid)
    return st_dtypes


def _collect_storage_view_counts(val: Any) -> dict[tuple[Any, ...], int]:
    """Count distinct tensor objects referencing each underlying storage key so sibling views preserve shared `_version`/`_base`."""
    counts: dict[tuple[Any, ...], int] = {}
    seen_tids: set[int] = set()
    for t in _collect_all_reachable_tensors(val):
        tid = id(t)
        if tid in seen_tids:
            continue
        seen_tids.add(tid)
        st_k = _storage_identity_key(t) if t.device.type != "meta" else _meta_storage_identity_key(t)
        if st_k is not None:
            counts[st_k] = counts.get(st_k, 0) + 1
    return counts


def _new_empty_like_container(val: Any) -> Any:
    """Construct an isolated empty copy of a supported input container; NEVER falls back to shallow `copy.copy(val); clear()`."""
    cls = type(val)
    if cls is collections.defaultdict:
        df = val.default_factory
        if df is not None and not _is_strictly_immutable(df):
            raise ValueError(
                "benchmark_pair cannot safely isolate input collections.defaultdict with a stateful or non-immutable default_factory."
            )
        return collections.defaultdict(df)
    if cls is list:
        return []
    if cls is collections.deque:
        return collections.deque(maxlen=_static_deque_maxlen(val))
    if cls is dict:
        return {}
    if cls is collections.OrderedDict:
        return collections.OrderedDict()
    raise ValueError(
        f"Cannot safely construct isolated copy of unsupported input container subclass {cls.__qualname__!r}."
    )


def _materialize_meta_tensor_preserve_layout(
    val: torch.Tensor,
    dev: torch.device,
    tdt: torch.dtype,
    gen: torch.Generator,
    st_memo: dict[tuple[Any, ...], Any],
    storage_dtypes_seen: dict[tuple[Any, ...], set[torch.dtype]] | None = None,
    storage_view_counts: dict[tuple[Any, ...], int] | None = None,
    base_clone_memo: dict[int, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Materialize a meta tensor preserving stride, storage_offset, shared meta storage aliasing, exact `_base` & `_version` topology, and conj/neg flags."""
    if base_clone_memo is not None and val._base is None and id(val) in base_clone_memo:
        return base_clone_memo[id(val)]
    if val.is_complex():
        dt_use = torch.complex128 if tdt == torch.float64 else torch.complex64
    elif val.is_floating_point():
        dt_use = tdt
    else:
        dt_use = val.dtype

    meta_st_k = _meta_storage_identity_key(val) or ("meta_fallback", id(val))
    sd_set = storage_dtypes_seen.get(meta_st_k, set()) if storage_dtypes_seen is not None else set()
    if len(sd_set) > 1 and dt_use != val.dtype:
        raise ValueError(
            f"Meta input contains mixed-dtype views ({sorted(str(d) for d in sd_set)}) sharing one meta storage; "
            f"casting to {dt_use} cannot preserve byte aliasing."
        )

    strides = tuple(int(s) for s in val.stride())
    sizes = tuple(int(s) for s in val.size())
    offset = int(val.storage_offset())
    if offset < 0 or any(s < 0 for s in strides):
        raise ValueError(f"Unsupported negative offset/stride on meta input: offset={offset}, stride={strides}.")

    elem_b = max(1, int(val.element_size()))
    try:
        st_nbytes = int(val.untyped_storage().nbytes())
    except Exception:
        st_nbytes = 0
    if val.numel() == 0:
        min_elems = 0
    else:
        max_idx = offset + sum((sz - 1) * st for sz, st in zip(sizes, strides))
        min_elems = max_idx + 1
    n_st_elems = max(st_nbytes // elem_b, min_elems)
    n_st_bytes = max(st_nbytes, min_elems * elem_b)

    if len(sd_set) > 1 and dt_use == val.dtype:
        # Mixed-dtype meta storage with no cast: share ONE raw byte base tensor across all dtype views.
        # Fill 16-bit half-words in [0x3800, 0x3F00): EVERY 16-bit (fp16/bf16), 32-bit (fp32), AND 64-bit (fp64)
        # reinterpretation has a finite non-zero normal exponent (provably never NaN or Inf!).
        mkey: tuple[Any, ...] = ("meta_raw", meta_st_k, str(dev))
        base_u8 = st_memo.get(mkey)
        if base_u8 is None or int(base_u8.numel()) < n_st_bytes:
            if n_st_bytes == 0:
                base_u8 = torch.empty(0, device=dev, dtype=torch.uint8)
            else:
                n_h16 = (n_st_bytes + 1) // 2
                h16_cpu = torch.randint(0x3800, 0x3F00, (n_h16,), dtype=torch.int16, device="cpu", generator=gen)
                u8_cpu = h16_cpu.view(torch.uint8)[:n_st_bytes].clone()
                base_u8 = u8_cpu.to(device=dev)
            st_memo[mkey] = base_u8
        carrier_st = base_u8.untyped_storage()
    else:
        mkey = ("meta_base", meta_st_k, val.dtype, dt_use, str(dev))
        base_t = st_memo.get(mkey)
        if base_t is None or int(base_t.numel()) < n_st_elems:
            if n_st_elems == 0:
                base_t = torch.empty(0, device=dev, dtype=dt_use)
            elif val.is_complex():
                r_cpu = torch.randn((n_st_elems,), dtype=torch.float32, device="cpu", generator=gen)
                i_cpu = torch.randn((n_st_elems,), dtype=torch.float32, device="cpu", generator=gen)
                base_t = torch.complex(r_cpu, i_cpu).to(device=dev, dtype=dt_use)
            elif val.is_floating_point():
                t_cpu = torch.randn((n_st_elems,), dtype=torch.float32, device="cpu", generator=gen)
                base_t = t_cpu.to(device=dev, dtype=dt_use)
            elif val.dtype == torch.bool:
                t_cpu = torch.randint(0, 2, (n_st_elems,), dtype=torch.int64, device="cpu", generator=gen).to(
                    torch.bool
                )
                base_t = t_cpu.to(device=dev)
            elif val.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                t_cpu = torch.randint(0, 8, (n_st_elems,), dtype=torch.int64, device="cpu", generator=gen).to(
                    val.dtype
                )
                base_t = t_cpu.to(device=dev)
            else:
                base_t = torch.zeros((n_st_elems,), device=dev, dtype=val.dtype)
            st_memo[mkey] = base_t
        carrier_st = base_t.untyped_storage()

    if val._base is not None:
        orig_base = val._base
        b_id = id(orig_base)
        base_c = base_clone_memo.get(b_id) if base_clone_memo is not None else None
        if base_c is None:
            base_c = _materialize_meta_tensor_preserve_layout(
                orig_base, dev, tdt, gen, st_memo, storage_dtypes_seen, storage_view_counts, base_clone_memo
            )
            if base_clone_memo is not None:
                base_clone_memo[b_id] = base_c
        v = _derive_view_from_base(base_c, dt_use, sizes, strides, offset)
        out = _reapply_lazy_view_flags(v, val)
    else:
        v = torch.empty(0, dtype=dt_use, device=dev).set_(carrier_st, offset, sizes, strides)
        out = _reapply_lazy_view_flags(v, val)
        if base_clone_memo is not None:
            base_clone_memo[id(val)] = out

    if (
        tuple(out.shape) != sizes
        or tuple(out.stride()) != strides
        or int(out.storage_offset()) != offset
        or bool(out.is_conj()) != bool(val.is_conj())
        or bool(out.is_neg()) != bool(val.is_neg())
        or bool(out.requires_grad) != bool(val.requires_grad)
        or (type(out) is nn.Parameter) != (type(val) is nn.Parameter)
        or (out._base is not None) != (val._base is not None)
    ):
        raise ValueError("Failed to preserve meta tensor layout/offset/flags/_base during seeded materialization.")
    return out


def _materialize_seeded_graph(
    val: Any,
    dev: torch.device,
    tdt: torch.dtype,
    gen: torch.Generator,
    _obj_memo: dict[int, Any] | None = None,
    _storage_memo: dict[tuple[Any, ...], Any] | None = None,
    _storage_dtypes: dict[tuple[Any, ...], set[torch.dtype]] | None = None,
    _dc_memo: dict[int, Any] | None = None,
    _storage_counts: dict[tuple[Any, ...], int] | None = None,
    _base_memo: dict[int, torch.Tensor] | None = None,
    _ct_memo: dict[int, bool] | None = None,
) -> Any:
    """Materialize a unified `(pos, kw)` object graph preserving container subclasses, aliases, cross-leaf shared objects, meta layouts, exact `_base`/`_version` topology, and disjointness from `val`."""
    is_top = _obj_memo is None
    ct_memo = _ct_memo if _ct_memo is not None else {}
    if _storage_dtypes is None:
        _storage_dtypes = _check_no_cycles_and_collect_storage_dtypes(val)
    if _storage_counts is None:
        _storage_counts = _collect_storage_view_counts(val)
    obj_memo = _obj_memo if _obj_memo is not None else {}
    st_memo = _storage_memo if _storage_memo is not None else {}
    dc_memo = _dc_memo if _dc_memo is not None else {}
    base_memo = _base_memo if _base_memo is not None else {}
    if _is_top_root := (_obj_memo is None):
        np_mod_pre = sys.modules.get("numpy")
        if np_mod_pre is not None:
            nd_base_memo: dict[int, Any] = {}
            ro_roots: list[Any] = []
            for _nd in _collect_all_reachable_ndarrays(val):
                _nid = id(_nd)
                if type(_nd) is np_mod_pre.ndarray and (not _nd.dtype.hasobject) and _nid not in dc_memo:
                    _nd_c = _clone_ndarray_preserve_layout(_nd, _base_memo=nd_base_memo, _ro_roots_out=ro_roots)
                    obj_memo[_nid] = _nd_c
                    dc_memo[_nid] = _nd_c
            for _rr in ro_roots:
                if _rr.flags.writeable:
                    _rr.setflags(write=False)
    vid = id(val)
    if vid in obj_memo:
        return obj_memo[vid]

    if torch.is_tensor(val):
        if val.device.type == "meta":
            out = _materialize_meta_tensor_preserve_layout(
                val, dev, tdt, gen, st_memo, _storage_dtypes, _storage_counts, base_memo
            )
        else:
            if val.is_complex():
                dt_use = torch.complex128 if tdt == torch.float64 else torch.complex64
            elif val.is_floating_point():
                dt_use = tdt
            else:
                dt_use = val.dtype
            out = _clone_tensor_preserve_storage(
                val, dev, dt_use, st_memo, _storage_dtypes, _storage_counts, base_memo
            )
        obj_memo[vid] = out
        dc_memo[vid] = out
        return out

    if isinstance(val, tuple):
        if vid in dc_memo and not _contains_tensor(val, _memo=ct_memo):
            obj_memo[vid] = dc_memo[vid]
            return dc_memo[vid]
        items = [
            _materialize_seeded_graph(
                v, dev, tdt, gen, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo
            )
            for v in _static_seq_iter(val)
        ]
        nt_f = _static_namedtuple_fields(type(val))
        out = tuple.__new__(type(val), items) if nt_f is not None else type(val)(items)
        obj_memo[vid] = out
        if not _contains_tensor(val, _memo=ct_memo):
            dc_memo[vid] = out
        if is_top and not _verify_input_clone_disjoint(val, out):
            raise ValueError(
                "Isolated input materialization failed to separate mutable objects from original example_input."
            )
        return out
    if isinstance(val, list):
        if vid in dc_memo and not _contains_tensor(val, _memo=ct_memo):
            obj_memo[vid] = dc_memo[vid]
            return dc_memo[vid]
        out_l = _new_empty_like_container(val)
        obj_memo[vid] = out_l
        if not _contains_tensor(val, _memo=ct_memo):
            dc_memo[vid] = out_l
        for v in _static_seq_iter(val):
            out_l.append(
                _materialize_seeded_graph(
                    v,
                    dev,
                    tdt,
                    gen,
                    obj_memo,
                    st_memo,
                    _storage_dtypes,
                    dc_memo,
                    _storage_counts,
                    base_memo,
                    ct_memo,
                )
            )
        if is_top and not _verify_input_clone_disjoint(val, out_l):
            raise ValueError(
                "Isolated input materialization failed to separate mutable objects from original example_input."
            )
        return out_l
    if isinstance(val, collections.deque):
        if vid in dc_memo and not _contains_tensor(val, _memo=ct_memo):
            obj_memo[vid] = dc_memo[vid]
            return dc_memo[vid]
        out_dq = _new_empty_like_container(val)
        obj_memo[vid] = out_dq
        if not _contains_tensor(val, _memo=ct_memo):
            dc_memo[vid] = out_dq
        for v in _static_seq_iter(val):
            out_dq.append(
                _materialize_seeded_graph(
                    v,
                    dev,
                    tdt,
                    gen,
                    obj_memo,
                    st_memo,
                    _storage_dtypes,
                    dc_memo,
                    _storage_counts,
                    base_memo,
                    ct_memo,
                )
            )
        if is_top and not _verify_input_clone_disjoint(val, out_dq):
            raise ValueError(
                "Isolated input materialization failed to separate mutable objects from original example_input."
            )
        return out_dq
    if isinstance(val, (set, frozenset)):
        if vid in dc_memo and not _contains_tensor(val, _memo=ct_memo):
            obj_memo[vid] = dc_memo[vid]
            return dc_memo[vid]
        s_elems = [
            _materialize_seeded_graph(
                v, dev, tdt, gen, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo
            )
            for v in _static_seq_iter(val)
        ]
        out_s = type(val)(s_elems)
        obj_memo[vid] = out_s
        if not _contains_tensor(val, _memo=ct_memo):
            dc_memo[vid] = out_s
        if is_top and not _verify_input_clone_disjoint(val, out_s):
            raise ValueError(
                "Isolated input materialization failed to separate mutable objects from original example_input."
            )
        return out_s
    if isinstance(val, dict):
        if vid in dc_memo and not _contains_tensor(val, _memo=ct_memo):
            obj_memo[vid] = dc_memo[vid]
            return dc_memo[vid]
        out_d = _new_empty_like_container(val)
        obj_memo[vid] = out_d
        if not _contains_tensor(val, _memo=ct_memo):
            dc_memo[vid] = out_d
        for k, v in _static_dict_items(val):
            ck = (
                k
                if type(k) in (str, int, float, bool, bytes, complex, type(None))
                else _materialize_seeded_graph(
                    k,
                    dev,
                    tdt,
                    gen,
                    obj_memo,
                    st_memo,
                    _storage_dtypes,
                    dc_memo,
                    _storage_counts,
                    base_memo,
                    ct_memo,
                )
            )
            out_d[ck] = _materialize_seeded_graph(
                v, dev, tdt, gen, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo
            )
        if is_top and not _verify_input_clone_disjoint(val, out_d):
            raise ValueError(
                "Isolated input materialization failed to separate mutable objects from original example_input."
            )
        return out_d
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and type(val) is np_mod.ndarray:
        if vid in dc_memo:
            obj_memo[vid] = dc_memo[vid]
            return dc_memo[vid]
        out = _clone_ndarray_preserve_layout(val)
        obj_memo[vid] = out
        dc_memo[vid] = out
        if is_top and not _verify_input_clone_disjoint(val, out):
            raise ValueError(
                "Isolated input materialization failed to separate mutable objects from original example_input."
            )
        return out
    out = copy.deepcopy(val, dc_memo)
    obj_memo[vid] = out
    if is_top and not _verify_input_clone_disjoint(val, out):
        raise ValueError(
            "Isolated input materialization failed to separate mutable objects from original example_input."
        )
    return out


def _clone_graph(
    obj: Any,
    _obj_memo: dict[int, Any] | None = None,
    _storage_memo: dict[tuple[Any, ...], Any] | None = None,
    _storage_dtypes: dict[tuple[Any, ...], set[torch.dtype]] | None = None,
    _dc_memo: dict[int, Any] | None = None,
    _storage_counts: dict[tuple[Any, ...], int] | None = None,
    _base_memo: dict[int, torch.Tensor] | None = None,
    _ct_memo: dict[int, bool] | None = None,
) -> Any:
    """Clone unified `(pos, kw)` preserving container subclasses, aliases, cross-leaf shared objects, exact `_base`/`_version` topology, and disjointness from `obj`."""
    is_top = _obj_memo is None
    ct_memo = _ct_memo if _ct_memo is not None else {}
    if _storage_dtypes is None:
        _storage_dtypes = _check_no_cycles_and_collect_storage_dtypes(obj)
    if _storage_counts is None:
        _storage_counts = _collect_storage_view_counts(obj)
    obj_memo = _obj_memo if _obj_memo is not None else {}
    st_memo = _storage_memo if _storage_memo is not None else {}
    dc_memo = _dc_memo if _dc_memo is not None else {}
    base_memo = _base_memo if _base_memo is not None else {}
    if is_top:
        np_mod_pre = sys.modules.get("numpy")
        if np_mod_pre is not None:
            nd_base_memo: dict[int, Any] = {}
            ro_roots: list[Any] = []
            for _nd in _collect_all_reachable_ndarrays(obj):
                _nid = id(_nd)
                if type(_nd) is np_mod_pre.ndarray and (not _nd.dtype.hasobject) and _nid not in dc_memo:
                    _nd_c = _clone_ndarray_preserve_layout(_nd, _base_memo=nd_base_memo, _ro_roots_out=ro_roots)
                    obj_memo[_nid] = _nd_c
                    dc_memo[_nid] = _nd_c
            for _rr in ro_roots:
                if _rr.flags.writeable:
                    _rr.setflags(write=False)
    oid = id(obj)
    if oid in obj_memo:
        return obj_memo[oid]

    if torch.is_tensor(obj):
        out = _clone_tensor_preserve_storage(
            obj, obj.device, obj.dtype, st_memo, _storage_dtypes, _storage_counts, base_memo
        )
        obj_memo[oid] = out
        dc_memo[oid] = out
        return out
    if isinstance(obj, tuple):
        if oid in dc_memo and not _contains_tensor(obj, _memo=ct_memo):
            obj_memo[oid] = dc_memo[oid]
            return dc_memo[oid]
        items = [
            _clone_graph(v, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo)
            for v in _static_seq_iter(obj)
        ]
        nt_f = _static_namedtuple_fields(type(obj))
        out = tuple.__new__(type(obj), items) if nt_f is not None else type(obj)(items)
        obj_memo[oid] = out
        if not _contains_tensor(obj, _memo=ct_memo):
            dc_memo[oid] = out
        if is_top and not _verify_input_clone_disjoint(obj, out):
            raise ValueError("Isolated input cloning failed to separate mutable objects from original input.")
        return out
    if isinstance(obj, list):
        if oid in dc_memo and not _contains_tensor(obj, _memo=ct_memo):
            obj_memo[oid] = dc_memo[oid]
            return dc_memo[oid]
        out_l = _new_empty_like_container(obj)
        obj_memo[oid] = out_l
        if not _contains_tensor(obj, _memo=ct_memo):
            dc_memo[oid] = out_l
        for v in _static_seq_iter(obj):
            out_l.append(
                _clone_graph(v, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo)
            )
        if is_top and not _verify_input_clone_disjoint(obj, out_l):
            raise ValueError("Isolated input cloning failed to separate mutable objects from original input.")
        return out_l
    if isinstance(obj, collections.deque):
        if oid in dc_memo and not _contains_tensor(obj, _memo=ct_memo):
            obj_memo[oid] = dc_memo[oid]
            return dc_memo[oid]
        out_dq = _new_empty_like_container(obj)
        obj_memo[oid] = out_dq
        if not _contains_tensor(obj, _memo=ct_memo):
            dc_memo[oid] = out_dq
        for v in _static_seq_iter(obj):
            out_dq.append(
                _clone_graph(v, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo)
            )
        if is_top and not _verify_input_clone_disjoint(obj, out_dq):
            raise ValueError("Isolated input cloning failed to separate mutable objects from original input.")
        return out_dq
    if isinstance(obj, (set, frozenset)):
        if oid in dc_memo and not _contains_tensor(obj, _memo=ct_memo):
            obj_memo[oid] = dc_memo[oid]
            return dc_memo[oid]
        s_elems = [
            _clone_graph(v, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo)
            for v in _static_seq_iter(obj)
        ]
        out_s = type(obj)(s_elems)
        obj_memo[oid] = out_s
        if not _contains_tensor(obj, _memo=ct_memo):
            dc_memo[oid] = out_s
        if is_top and not _verify_input_clone_disjoint(obj, out_s):
            raise ValueError("Isolated input cloning failed to separate mutable objects from original input.")
        return out_s
    if isinstance(obj, dict):
        if oid in dc_memo and not _contains_tensor(obj, _memo=ct_memo):
            obj_memo[oid] = dc_memo[oid]
            return dc_memo[oid]
        out_d = _new_empty_like_container(obj)
        obj_memo[oid] = out_d
        if not _contains_tensor(obj, _memo=ct_memo):
            dc_memo[oid] = out_d
        for k, v in _static_dict_items(obj):
            ck = (
                k
                if type(k) in (str, int, float, bool, bytes, complex, type(None))
                else _clone_graph(
                    k, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo
                )
            )
            out_d[ck] = _clone_graph(
                v, obj_memo, st_memo, _storage_dtypes, dc_memo, _storage_counts, base_memo, ct_memo
            )
        if is_top and not _verify_input_clone_disjoint(obj, out_d):
            raise ValueError("Isolated input cloning failed to separate mutable objects from original input.")
        return out_d
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and type(obj) is np_mod.ndarray:
        if oid in dc_memo:
            obj_memo[oid] = dc_memo[oid]
            return dc_memo[oid]
        out = _clone_ndarray_preserve_layout(obj)
        obj_memo[oid] = out
        dc_memo[oid] = out
        if is_top and not _verify_input_clone_disjoint(obj, out):
            raise ValueError("Isolated input cloning failed to separate mutable objects from original input.")
        return out
    out = copy.deepcopy(obj, dc_memo)
    obj_memo[oid] = out
    if is_top and not _verify_input_clone_disjoint(obj, out):
        raise ValueError("Isolated input cloning failed to separate mutable objects from original input.")
    return out
