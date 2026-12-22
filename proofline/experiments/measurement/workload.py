"""Canonical workload, model and GPU identities for report replay."""

from __future__ import annotations

import collections
import functools
import hashlib
import json
import struct
import sys
import types
from typing import Any

import torch
import torch.nn as nn

from proofline.experiments.measurement.aliases import (
    _collect_module_alias_topology,
)
from proofline.experiments.measurement.contracts import (
    _require_bool,
)
from proofline.experiments.measurement.copy_policy import (
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
    _is_exact_immutable_scalar,
    _is_trusted_module_obj,
    _serialize_np_dtype_metadata_safe,
)
from proofline.experiments.measurement.freeze import (
    _numpy_storage_and_offset,
)
from proofline.experiments.measurement.inputs import (
    _validate_supported_input_graph,
)
from proofline.experiments.measurement.inspection import (
    _iter_instance_attr_items,
    _object_has_custom_instance_attrs_or_slots,
    _static_deque_maxlen,
    _static_dict_items,
    _static_len,
    _static_module_registry,
    _static_named_modules,
    _static_named_parameters,
    _static_namedtuple_fields,
    _static_seq_iter,
)
from proofline.experiments.measurement.reachability import (
    _collect_all_reachable_modules,
)
from proofline.experiments.measurement.snapshots import (
    _ndarray_content_sha256,
)
from proofline.experiments.measurement.storage import (
    _contains_tensor,
    _meta_storage_identity_key,
    _storage_identity_key,
)
from proofline.graph.meter import materialize_meta_inputs


def _factory_signature(factory: Any) -> Any:
    if factory is None:
        return None
    if isinstance(factory, type):
        return ["type", factory.__module__, factory.__qualname__]
    if isinstance(factory, (types.FunctionType, types.BuiltinFunctionType, types.BuiltinMethodType)):
        base_fn_sig: list[Any] = [
            "fn",
            getattr(factory, "__module__", None),
            getattr(factory, "__qualname__", getattr(factory, "__name__", repr(factory))),
        ]
        if isinstance(factory, types.FunctionType):
            fn_attrs = []
            for ak, av in sorted(
                _iter_instance_attr_items(factory, skip_nn_internal=False), key=lambda kv: str(kv[0])
            ):
                if _is_exact_immutable_scalar(av):
                    fn_attrs.append([str(ak), type(av).__name__, repr(av)])
                else:
                    fn_attrs.append([str(ak), type(av).__qualname__])
            if fn_attrs:
                base_fn_sig.append(fn_attrs)
        return base_fn_sig
    attrs_sig = []
    for ak, av in sorted(_iter_instance_attr_items(factory, skip_nn_internal=False), key=lambda kv: str(kv[0])):
        if _is_exact_immutable_scalar(av):
            attrs_sig.append([str(ak), type(av).__name__, repr(av)])
        else:
            attrs_sig.append([str(ak), type(av).__qualname__])
    return ["obj", type(factory).__module__, type(factory).__qualname__, attrs_sig]


def _canonical_elem_sort_key(
    v: Any,
    dtype_canon: str,
    include_layout: bool,
    active: set[int],
    sort_memo: dict[int, str],
) -> str:
    """Strictly O(nodes) memoized canonical sort key for unordered set/frozenset elements."""
    if _is_exact_immutable_scalar(v):
        if type(v) is float:
            return f"f:{struct.pack('!d', v).hex()}"
        if type(v) is complex:
            return f"c:{struct.pack('!dd', v.real, v.imag).hex()}"
        return f"s:{type(v).__name__}:{v!r}"
    if torch.is_tensor(v):
        dt_n = dtype_canon if v.is_floating_point() else str(v.dtype)
        return f"t:{tuple(v.shape)}:{dt_n}:{int(v.is_conj())}:{int(v.is_neg())}:{bool(v.requires_grad)}"
    oid = id(v)
    if oid in active:
        return f"cyc:{type(v).__qualname__}"
    if oid in sort_memo:
        return sort_memo[oid]
    active.add(oid)
    try:
        h = hashlib.sha256()
        h.update(f"{type(v).__module__}.{type(v).__qualname__}".encode("utf-8"))
        if isinstance(v, (set, frozenset)):
            h.update(b"\x01set\x00")
            for ch in sorted(
                _canonical_elem_sort_key(el, dtype_canon, include_layout, active, sort_memo)
                for el in _static_seq_iter(v)
            ):
                h.update(ch.encode("utf-8"))
                h.update(b"\x1f")
        elif isinstance(v, (tuple, list, collections.deque)):
            h.update(b"\x01seq\x00")
            for el in _static_seq_iter(v):
                h.update(
                    _canonical_elem_sort_key(el, dtype_canon, include_layout, active, sort_memo).encode("utf-8")
                )
                h.update(b"\x1f")
        elif isinstance(v, dict):
            h.update(b"\x01dict\x00")
            for dk_i, dv_i in _static_dict_items(v):
                h.update(
                    _canonical_elem_sort_key(dk_i, dtype_canon, include_layout, active, sort_memo).encode("utf-8")
                )
                h.update(b"=")
                h.update(
                    _canonical_elem_sort_key(dv_i, dtype_canon, include_layout, active, sort_memo).encode("utf-8")
                )
                h.update(b"\x1f")
        else:
            np_mod = sys.modules.get("numpy")
            if np_mod is not None and isinstance(v, np_mod.ndarray):
                h.update(f"nd:{list(v.shape)}:{v.dtype}".encode("utf-8"))
                if not v.dtype.hasobject:
                    h.update(hashlib.sha256(np_mod.ascontiguousarray(v).tobytes()).hexdigest().encode("utf-8"))
                else:
                    h.update(repr(v).encode("utf-8", errors="surrogatepass"))
            elif np_mod is not None and isinstance(v, np_mod.generic):
                h.update(f"ng:{type(v).__qualname__}:{v.dtype}:{v!r}".encode("utf-8", errors="surrogatepass"))
            elif _object_has_custom_instance_attrs_or_slots(v):
                for ak, av in sorted(
                    _iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    h.update(str(ak).encode("utf-8"))
                    h.update(b"=")
                    h.update(
                        _canonical_elem_sort_key(av, dtype_canon, include_layout, active, sort_memo).encode("utf-8")
                    )
                    h.update(b"\x1e")
            else:
                h.update(repr(v).encode("utf-8", errors="surrogatepass"))
        dig = h.hexdigest()
    finally:
        active.discard(oid)
    sort_memo[oid] = dig
    return dig


def _canonical_input_signature(
    obj: Any,
    dtype_canon: str,
    include_layout: bool,
    _seen_obj: dict[int, int] | None = None,
    _seen_st: dict[tuple[Any, ...], int] | None = None,
    _active: set[int] | None = None,
    _seen_base: dict[int, int] | None = None,
    _shape_hash_memo: dict[int, str] | None = None,
    _sort_memo: dict[int, str] | None = None,
) -> Any:
    seen_obj = _seen_obj if _seen_obj is not None else {}
    seen_st = _seen_st if _seen_st is not None else {}
    active = _active if _active is not None else set()
    seen_base = _seen_base if _seen_base is not None else {}
    shape_hash_memo = _shape_hash_memo if _shape_hash_memo is not None else {}
    sort_memo = _sort_memo if _sort_memo is not None else {}

    def _alias_id(x: Any) -> int:
        oid_x = id(x)
        if oid_x not in seen_obj:
            seen_obj[oid_x] = len(seen_obj)
        return seen_obj[oid_x]

    if torch.is_tensor(obj):
        dt_norm = dtype_canon if obj.is_floating_point() else str(obj.dtype)
        sig: dict[str, Any] = {
            "t": "tensor",
            "shape": list(obj.shape),
            "dtype": dt_norm,
            "is_parameter": bool(type(obj) is nn.Parameter),
            "requires_grad": bool(obj.requires_grad),
        }
        if include_layout:
            if obj.layout != torch.strided:
                raise ValueError(f"Unsupported non-strided tensor layout {obj.layout} in workload identity.")
            sig["stride"] = list(obj.stride())
            sig["offset"] = int(obj.storage_offset())
            sig["is_conj"] = bool(obj.is_conj())
            sig["is_neg"] = bool(obj.is_neg())
            sig["is_view"] = bool(obj._base is not None)
            base_root = obj._base if obj._base is not None else obj
            bid = id(base_root)
            if bid not in seen_base:
                seen_base[bid] = len(seen_base)
            sig["base_group_id"] = seen_base[bid]
            # Bind hidden `_base` root metadata & dtype-normalized storage element capacity so `zeros(8)[:4]` != `zeros(16)[:4]` while FP32/BF16 inputs for same `dtype_canon` match.
            try:
                eb_o = max(1, int(obj.element_size()))
                nb_o = int(obj.untyped_storage().nbytes())
                sig["storage_cap"] = (nb_o // eb_o) if obj.is_floating_point() else [nb_o // eb_o, nb_o % eb_o]
            except Exception:
                sig["storage_cap"] = None
            if obj._base is not None:
                ob = obj._base
                sig["base_shape"] = list(ob.shape)
                sig["base_stride"] = list(ob.stride())
                sig["base_offset"] = int(ob.storage_offset())
                sig["base_dtype"] = dtype_canon if ob.is_floating_point() else str(ob.dtype)
                sig["base_is_parameter"] = bool(type(ob) is nn.Parameter)
                sig["base_requires_grad"] = bool(ob.requires_grad)
                sig["base_is_conj"] = bool(ob.is_conj())
                sig["base_is_neg"] = bool(ob.is_neg())
                try:
                    eb_ob = max(1, int(ob.element_size()))
                    nb_ob = int(ob.untyped_storage().nbytes())
                    sig["base_storage_cap"] = (
                        (nb_ob // eb_ob) if ob.is_floating_point() else [nb_ob // eb_ob, nb_ob % eb_ob]
                    )
                except Exception:
                    sig["base_storage_cap"] = None
            sig["obj_alias_id"] = _alias_id(obj)
            st_k = _storage_identity_key(obj) if obj.device.type != "meta" else _meta_storage_identity_key(obj)
            if st_k is not None:
                if st_k not in seen_st:
                    seen_st[st_k] = len(seen_st)
                sig["storage_alias_id"] = seen_st[st_k]
            else:
                sig["storage_alias_id"] = sig["obj_alias_id"]
        return sig
    if isinstance(obj, (tuple, list, dict, set, frozenset, collections.deque)):
        oid = id(obj)
        if oid in active:
            raise ValueError("Cyclic input containers are not supported in benchmark_pair.")
        # O(nodes) DAG memoization preventing 2^20 blowup on diamond graphs
        if include_layout and oid in seen_obj:
            return {"t": "alias_ref", "obj_alias_id": seen_obj[oid]}
        if (not include_layout) and oid in shape_hash_memo:
            return {"t": "shape_node_sha256", "h": shape_hash_memo[oid]}
        active.add(oid)
        try:
            if isinstance(obj, tuple):
                nt_fields = _static_namedtuple_fields(type(obj))
                out_t: dict[str, Any] = {
                    "t": "namedtuple" if nt_fields is not None else "tuple",
                    "cls": type(obj).__qualname__,
                    "fields": list(nt_fields) if nt_fields is not None else [],
                }
                if include_layout:
                    out_t["obj_alias_id"] = _alias_id(obj)
                out_t["items"] = [
                    _canonical_input_signature(
                        v, dtype_canon, include_layout, seen_obj, seen_st, active, seen_base, shape_hash_memo
                    )
                    for v in _static_seq_iter(obj)
                ]
                res_c: Any = out_t
            elif isinstance(obj, list):
                out_l: dict[str, Any] = {"t": "list", "cls": type(obj).__qualname__}
                if include_layout:
                    out_l["obj_alias_id"] = _alias_id(obj)
                out_l["items"] = [
                    _canonical_input_signature(
                        v, dtype_canon, include_layout, seen_obj, seen_st, active, seen_base, shape_hash_memo
                    )
                    for v in _static_seq_iter(obj)
                ]
                res_c = out_l
            elif isinstance(obj, collections.deque):
                out_dq: dict[str, Any] = {
                    "t": "deque",
                    "cls": type(obj).__qualname__,
                    "maxlen": _static_deque_maxlen(obj),
                }
                if include_layout:
                    out_dq["obj_alias_id"] = _alias_id(obj)
                out_dq["items"] = [
                    _canonical_input_signature(
                        v, dtype_canon, include_layout, seen_obj, seen_st, active, seen_base, shape_hash_memo
                    )
                    for v in _static_seq_iter(obj)
                ]
                res_c = out_dq
            elif isinstance(obj, (set, frozenset)):
                out_s: dict[str, Any] = {"t": type(obj).__name__, "cls": type(obj).__qualname__}
                if include_layout:
                    out_s["obj_alias_id"] = _alias_id(obj)
                # Canonical pre-sort using O(N) memoized alias-free digest BEFORE assigning global alias IDs
                elems_s = list(_static_seq_iter(obj))
                elems_s.sort(
                    key=lambda v: _canonical_elem_sort_key(v, dtype_canon, include_layout, set(active), sort_memo)
                )
                out_s["items"] = [
                    _canonical_input_signature(
                        v,
                        dtype_canon,
                        include_layout,
                        seen_obj,
                        seen_st,
                        active,
                        seen_base,
                        shape_hash_memo,
                        sort_memo,
                    )
                    for v in elems_s
                ]
                res_c = out_s
            else:
                # Preserve dict insertion order, defaultdict factory, and full tensor key signatures
                out_d: dict[str, Any] = {
                    "t": "dict",
                    "cls": type(obj).__qualname__,
                }
                if isinstance(obj, collections.defaultdict):
                    out_d["default_factory"] = _factory_signature(obj.default_factory)
                if include_layout:
                    out_d["obj_alias_id"] = _alias_id(obj)
                out_d["items"] = [
                    [
                        _canonical_input_signature(
                            k, dtype_canon, include_layout, seen_obj, seen_st, active, seen_base, shape_hash_memo
                        ),
                        _canonical_input_signature(
                            v, dtype_canon, include_layout, seen_obj, seen_st, active, seen_base, shape_hash_memo
                        ),
                    ]
                    for k, v in _static_dict_items(obj)
                ]
                res_c = out_d
            if not include_layout:
                h_sh = hashlib.sha256(json.dumps(res_c, sort_keys=True).encode("utf-8")).hexdigest()[:32]
                shape_hash_memo[oid] = h_sh
                return {"t": "shape_node_sha256", "h": h_sh}
            return res_c
        finally:
            active.discard(oid)
    if type(obj) in (bool, int, str) or obj is None:
        return {"t": type(obj).__name__, "v": obj}
    if type(obj) is bytes:
        return {"t": "bytes", "v": obj.hex()}
    if type(obj) is bytearray:
        out_ba: dict[str, Any] = {
            "t": "bytearray",
            "len": _static_len(obj),
            "sha256": hashlib.sha256(bytes(obj)).hexdigest(),
        }
        if include_layout:
            out_ba["obj_alias_id"] = _alias_id(obj)
        return out_ba
    if type(obj) is float:
        return {"t": "float", "v": repr(obj)}
    if type(obj) is complex:
        return {"t": "complex", "v": [repr(obj.real), repr(obj.imag)]}
    if type(obj) in (torch.dtype, torch.device, torch.layout, torch.memory_format):
        # Serialize exact value of PyTorch immutable scalars so (x, torch.float32) != (x, torch.float64)
        return {"t": f"torch_{type(obj).__name__}", "v": str(obj)}
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(obj, np_mod.ndarray):
        out_np: dict[str, Any] = {"t": "ndarray", "shape": list(obj.shape), "dtype": str(obj.dtype)}
        if not obj.dtype.hasobject:
            out_np["sha256"] = _ndarray_content_sha256(obj, np_mod)
        else:
            out_np["repr"] = repr(obj)
        np_meta_sig = _serialize_np_dtype_metadata_safe(obj.dtype)
        if np_meta_sig is not None:
            out_np["dtype_meta"] = np_meta_sig
        if include_layout:
            out_np["strides"] = list(obj.strides)
            out_np["writeable"] = bool(obj.flags.writeable)
            out_np["aligned"] = bool(obj.flags.aligned)
            out_np["c_contiguous"] = bool(obj.flags.c_contiguous)
            out_np["f_contiguous"] = bool(obj.flags.f_contiguous)
            out_np["is_view"] = bool(obj.base is not None)
            if obj.base is not None:
                root_np_sig = obj.base
                seen_nb_sig: set[int] = {id(obj), id(root_np_sig)}
                while getattr(root_np_sig, "base", None) is not None:
                    nxt_sig = root_np_sig.base
                    if id(nxt_sig) in seen_nb_sig:
                        break
                    seen_nb_sig.add(id(nxt_sig))
                    root_np_sig = nxt_sig
                if isinstance(root_np_sig, np_mod.ndarray):
                    _, _, rel_off_sig, _ = _numpy_storage_and_offset(obj, id(obj))
                    out_np["root_shape"] = [int(d) for d in root_np_sig.shape]
                    out_np["root_nbytes"] = int(root_np_sig.nbytes)
                    out_np["root_dtype"] = str(root_np_sig.dtype)
                    out_np["root_rel_byte_offset"] = int(rel_off_sig)
            out_np["obj_alias_id"] = _alias_id(obj)
        return out_np
    if np_mod is not None and isinstance(obj, np_mod.generic):
        out_ng: dict[str, Any] = {
            "t": "np_generic",
            "cls": type(obj).__qualname__,
            "dtype": str(obj.dtype),
            "v": repr(obj),
        }
        np_meta_g = _serialize_np_dtype_metadata_safe(obj.dtype)
        if np_meta_g is not None:
            out_ng["dtype_meta"] = np_meta_g
        return out_ng
    # Non-container custom input leaf: include module, qualname, and recursive instance attrs/slots
    oid = id(obj)
    if oid in active:
        return {
            "t": "custom_leaf_cycle",
            "module": type(obj).__module__,
            "cls": type(obj).__qualname__,
            "obj_alias_id": _alias_id(obj),
        }
    if include_layout and oid in seen_obj:
        return {"t": "alias_ref", "obj_alias_id": seen_obj[oid]}
    if (not include_layout) and oid in shape_hash_memo:
        return {"t": "shape_node_sha256", "h": shape_hash_memo[oid]}
    active.add(oid)
    try:
        my_aid = _alias_id(obj) if include_layout else None
        attrs_list = [
            [
                str(ak),
                _canonical_input_signature(
                    av, dtype_canon, include_layout, seen_obj, seen_st, active, seen_base, shape_hash_memo
                ),
            ]
            for ak, av in sorted(_iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        ]
    finally:
        active.discard(oid)
    out_custom: dict[str, Any] = {
        "t": "custom_leaf",
        "module": type(obj).__module__,
        "cls": type(obj).__qualname__,
        "attrs": attrs_list,
    }
    if include_layout:
        out_custom["obj_alias_id"] = my_aid
        return out_custom
    h_cu = hashlib.sha256(json.dumps(out_custom, sort_keys=True).encode("utf-8")).hexdigest()[:32]
    shape_hash_memo[oid] = h_cu
    return {"t": "shape_node_sha256", "h": h_cu}


def _to_json_lists(v: Any) -> Any:
    if isinstance(v, tuple):
        return [_to_json_lists(x) for x in v]
    if isinstance(v, list):
        return [_to_json_lists(x) for x in v]
    return v


def _module_structure_fingerprint(mod: Any, dk: str) -> tuple[str | None, int | None, str]:
    """Build ordered, duplicate-, object/storage-alias-, non-registered-tensor-, and primitive-config-aware digest for `nn.Module`.

    Verifies module hierarchy, registration order, shared submodule/parameter/buffer/non-registered-tensor
    object & storage aliasing, primitive scalar attributes, and shapes/dtypes. Cannot prove arbitrary custom
    Python `forward()` semantic equivalence.
    """
    if not isinstance(mod, nn.Module):
        return None, None, "callable_unbound"

    # O(V + E) deterministic unique-module DAG discovery covering root `mod` AND all reachable unregistered submodules.
    seen_mods: dict[int, int] = {}
    ordered_unique_mods: list[nn.Module] = []

    def _reg_mod_id(m_obj: nn.Module) -> int:
        mid_o = id(m_obj)
        if mid_o not in seen_mods:
            seen_mods[mid_o] = len(seen_mods)
            ordered_unique_mods.append(m_obj)
        return seen_mods[mid_o]

    for _, subm in _static_named_modules(mod, remove_duplicate=True):
        _reg_mod_id(subm)
    n_reg_mods = len(ordered_unique_mods)
    for subm in _collect_all_reachable_modules(mod):
        _reg_mod_id(subm)

    # Streaming primitive & mixed-config serializer with GLOBAL object alias tracking + static C-descriptor access.
    _MAX_PRIM_NODES = 2_000_000
    _MAX_PRIM_DEPTH = 64
    prim_budget = [_MAX_PRIM_NODES]
    prim_degraded = [False]
    seen_obj_alias: dict[int, int] = {}
    prim_sort_memo: dict[int, str] = {}

    def _safe_primitive_sort_key(val_s: Any, act_s: set[int]) -> str:
        if _is_exact_immutable_scalar(val_s):
            return f"p:{type(val_s).__name__}:{val_s!r}"
        if torch.is_tensor(val_s):
            dt_n = dk if val_s.is_floating_point() else str(val_s.dtype)
            return f"t:{tuple(val_s.shape)}:{dt_n}"
        oid_s = id(val_s)
        if oid_s in act_s:
            return f"c:{type(val_s).__qualname__}"
        if oid_s in prim_sort_memo:
            return prim_sort_memo[oid_s]
        act_s.add(oid_s)
        try:
            h_s = hashlib.sha256()
            h_s.update(type(val_s).__qualname__.encode("utf-8"))
            if isinstance(val_s, (set, frozenset)):
                for ch_s in sorted(_safe_primitive_sort_key(el_s, act_s) for el_s in _static_seq_iter(val_s)):
                    h_s.update(ch_s.encode("utf-8"))
                    h_s.update(b"\x1f")
            elif isinstance(val_s, (tuple, list, collections.deque)):
                for el_s in _static_seq_iter(val_s):
                    h_s.update(_safe_primitive_sort_key(el_s, act_s).encode("utf-8"))
                    h_s.update(b"\x1f")
            elif isinstance(val_s, dict):
                for dk_s, dv_s in _static_dict_items(val_s):
                    h_s.update(_safe_primitive_sort_key(dk_s, act_s).encode("utf-8"))
                    h_s.update(b"=")
                    h_s.update(_safe_primitive_sort_key(dv_s, act_s).encode("utf-8"))
                    h_s.update(b"\x1f")
            else:
                h_s.update(repr(val_s).encode("utf-8", errors="surrogatepass"))
            dig_s = h_s.hexdigest()
        finally:
            act_s.discard(oid_s)
        prim_sort_memo[oid_s] = dig_s
        return dig_s

    def _safe_primitive_repr(
        av: Any,
        depth: int = 0,
        active: set[int] | None = None,
        alias_map: dict[int, int] | None = None,
    ) -> Any:
        amap = alias_map if alias_map is not None else seen_obj_alias
        if prim_budget[0] <= 0 or depth > _MAX_PRIM_DEPTH:
            prim_degraded[0] = True
            return ["truncated_budget", type(av).__qualname__]
        prim_budget[0] -= 1
        t_av = type(av)
        if t_av in (type(None), bool, int, float, complex, str, bytes):
            return ["prim", t_av.__name__, repr(av)]
        if t_av is range:
            return ["range", int(av.start), int(av.stop), int(av.step)]
        if t_av in (torch.dtype, torch.device, torch.layout, torch.memory_format):
            return ["torch_scalar", t_av.__name__, str(av)]
        if torch.is_tensor(av):
            dt_n = dk if av.is_floating_point() else str(av.dtype)
            return [
                "tensor_ref",
                list(av.shape),
                dt_n,
                list(av.stride()),
                int(av.storage_offset()),
                bool(av.is_conj()),
                bool(av.is_neg()),
            ]
        if isinstance(av, nn.Module):
            return ["module_ref", _reg_mod_id(av), t_av.__module__, t_av.__qualname__]
        np_mod = sys.modules.get("numpy")
        if np_mod is not None:
            if isinstance(av, np_mod.generic):
                if av.dtype.hasobject:
                    prim_degraded[0] = True
                    return ["np_object_generic_unverifiable", t_av.__qualname__, str(av.dtype)]
                return ["np_scalar", t_av.__qualname__, str(av.dtype), repr(av)]
            if isinstance(av, np_mod.ndarray):
                aid_np = id(av)
                if aid_np in amap:
                    return ["alias_ref", amap[aid_np]]
                amap[aid_np] = len(amap)
                if not av.dtype.hasobject and av.nbytes <= 64 * 1024 * 1024:
                    return [
                        "ndarray",
                        amap[aid_np],
                        list(av.shape),
                        str(av.dtype),
                        list(av.strides),
                        bool(av.flags.writeable),
                        bool(av.flags.aligned),
                        bool(av.flags.c_contiguous),
                        bool(av.flags.f_contiguous),
                        hashlib.sha256(np_mod.ascontiguousarray(av).tobytes()).hexdigest()[:32],
                    ]
                prim_degraded[0] = True
                return ["ndarray_unverifiable", amap[aid_np], list(av.shape), str(av.dtype)]
        if isinstance(
            av,
            (
                types.FunctionType,
                types.MethodType,
                types.BuiltinFunctionType,
                types.BuiltinMethodType,
                functools.partial,
                types.ModuleType,
                type,
            ),
        ):
            return ["non_prim", t_av.__module__, t_av.__qualname__, getattr(av, "__name__", None)]
        act = active if active is not None else set()
        aid = id(av)
        if aid in act:
            return ["cycle_ref", amap.get(aid, -1), t_av.__module__, t_av.__qualname__]
        if aid in amap:
            return ["alias_ref", amap[aid]]
        my_alias_i = len(amap)
        amap[aid] = my_alias_i
        if isinstance(av, bytearray):
            ba_bytes = memoryview(av).tobytes()
            ba_digest = hashlib.sha256(ba_bytes).hexdigest()[:32]
            if t_av is bytearray:
                return ["bytearray", my_alias_i, len(ba_bytes), ba_digest]
            act.add(aid)
            try:
                sub_a = [
                    [str(k_s), _safe_primitive_repr(v_s, depth + 1, act, amap)]
                    for k_s, v_s in sorted(
                        _iter_instance_attr_items(av, skip_nn_internal=False), key=lambda kv: str(kv[0])
                    )
                ]
                return [
                    "bytearray_sub",
                    my_alias_i,
                    t_av.__module__,
                    t_av.__qualname__,
                    len(ba_bytes),
                    ba_digest,
                    sub_a,
                ]
            finally:
                act.discard(aid)
        act.add(aid)
        try:
            if isinstance(av, (tuple, list, collections.deque)):
                tag = (
                    f"{t_av.__module__}.{t_av.__qualname__}"
                    if t_av not in (tuple, list, collections.deque)
                    else t_av.__name__
                )
                nt_flds = _static_namedtuple_fields(t_av) if isinstance(av, tuple) else None
                extra: list[Any] = (
                    [_static_deque_maxlen(av)]
                    if isinstance(av, collections.deque)
                    else (list(nt_flds) if nt_flds is not None else [])
                )
                n_av = _static_len(av)
                if n_av <= 64:
                    items_p = [_safe_primitive_repr(it, depth + 1, act, amap) for it in _static_seq_iter(av)]
                    out_seq: list[Any] = [tag, my_alias_i, n_av, *extra, items_p]
                else:
                    h = hashlib.sha256()
                    for it in _static_seq_iter(av):
                        rep_it = _safe_primitive_repr(it, depth + 1, act, amap)
                        if prim_degraded[0]:
                            return ["truncated_seq", my_alias_i, tag, n_av, *extra]
                        h.update(json.dumps(rep_it, sort_keys=True).encode("utf-8"))
                        h.update(b"\x00")
                    out_seq = [tag, my_alias_i, n_av, *extra, "sha256:" + h.hexdigest()[:32]]
                if t_av not in _EXACT_STD_SEQ_CONTAINERS:
                    sub_a = [
                        [str(k_s), _safe_primitive_repr(v_s, depth + 1, act, amap)]
                        for k_s, v_s in sorted(
                            _iter_instance_attr_items(av, skip_nn_internal=False), key=lambda kv: str(kv[0])
                        )
                    ]
                    if sub_a:
                        out_seq.append(["attrs", sub_a])
                return out_seq
            if isinstance(av, (set, frozenset)):
                tag = f"{t_av.__module__}.{t_av.__qualname__}" if t_av not in (set, frozenset) else t_av.__name__
                n_av = _static_len(av)
                # Canonical pre-sort with O(N) memoized alias-free digest BEFORE mutating global `amap`
                elems_av = list(_static_seq_iter(av))
                if len(elems_av) > 1:
                    elems_av.sort(key=lambda it: _safe_primitive_sort_key(it, set(act)))
                    if prim_degraded[0]:
                        return ["truncated_set", my_alias_i, tag, n_av]
                rep_items: list[Any] = []
                for it in elems_av:
                    rep_it = _safe_primitive_repr(it, depth + 1, act, amap)
                    if prim_degraded[0]:
                        return ["truncated_set", my_alias_i, tag, n_av]
                    rep_items.append(rep_it)
                if n_av <= 64:
                    out_set: list[Any] = [tag, my_alias_i, n_av, rep_items]
                else:
                    h = hashlib.sha256()
                    for it in elems_av:
                        h.update(_safe_primitive_sort_key(it, set(act)).encode("utf-8"))
                        h.update(b"\x00")
                    out_set = [tag, my_alias_i, n_av, "sha256:" + h.hexdigest()[:32]]
                if t_av not in _EXACT_STD_SEQ_CONTAINERS:
                    sub_a = [
                        [str(k_s), _safe_primitive_repr(v_s, depth + 1, act, amap)]
                        for k_s, v_s in sorted(
                            _iter_instance_attr_items(av, skip_nn_internal=False), key=lambda kv: str(kv[0])
                        )
                    ]
                    if sub_a:
                        out_set.append(["attrs", sub_a])
                return out_set
            if isinstance(av, dict):
                tag = (
                    f"{t_av.__module__}.{t_av.__qualname__}"
                    if t_av not in (dict, collections.OrderedDict, collections.defaultdict)
                    else t_av.__name__
                )
                extra_d: list[Any] = (
                    [_factory_signature(av.default_factory)] if isinstance(av, collections.defaultdict) else []
                )
                items_raw = list(_static_dict_items(av))
                n_av = len(items_raw)
                if n_av <= 64:
                    pairs_p = [
                        [
                            _safe_primitive_repr(dk_i, depth + 1, act, amap),
                            _safe_primitive_repr(dv_i, depth + 1, act, amap),
                        ]
                        for dk_i, dv_i in items_raw
                    ]
                    out_dict: list[Any] = [tag, my_alias_i, n_av, *extra_d, pairs_p]
                else:
                    h = hashlib.sha256()
                    for dk_i, dv_i in items_raw:
                        rep_k = _safe_primitive_repr(dk_i, depth + 1, act, amap)
                        rep_v = _safe_primitive_repr(dv_i, depth + 1, act, amap)
                        if prim_degraded[0]:
                            return ["truncated_dict", my_alias_i, tag, n_av, *extra_d]
                        h.update(json.dumps([rep_k, rep_v], sort_keys=True).encode("utf-8"))
                        h.update(b"\x00")
                    out_dict = [tag, my_alias_i, n_av, *extra_d, "sha256:" + h.hexdigest()[:32]]
                if t_av not in _EXACT_STD_DICT_CONTAINERS:
                    sub_a = [
                        [str(k_s), _safe_primitive_repr(v_s, depth + 1, act, amap)]
                        for k_s, v_s in sorted(
                            _iter_instance_attr_items(av, skip_nn_internal=False), key=lambda kv: str(kv[0])
                        )
                    ]
                    if sub_a:
                        out_dict.append(["attrs", sub_a])
                return out_dict
            # Custom helper object: serialize its class + global alias ID + recursively inspect instance attributes/slots.
            c_attrs = [
                [str(k_s), _safe_primitive_repr(v_s, depth + 1, act, amap)]
                for k_s, v_s in sorted(
                    _iter_instance_attr_items(av, skip_nn_internal=False), key=lambda kv: str(kv[0])
                )
            ]
            return ["custom_obj", my_alias_i, t_av.__module__, t_av.__qualname__, c_attrs]
        finally:
            act.discard(aid)

    def _safe_torch_extra_repr(subm: nn.Module) -> str:
        # Only invoke genuine `torch.nn.*` `extra_repr` bound to a real trusted `torch.nn.*` module globals dict (blocks spoofed `__module__`!)
        cls_s = type(subm)
        if cls_s.__getattribute__ is not object.__getattribute__ or cls_s.__getattr__ is not nn.Module.__getattr__:
            return ""
        erepr_fn = getattr(cls_s, "extra_repr", None)
        if isinstance(erepr_fn, types.FunctionType):
            emod = str(getattr(erepr_fn, "__module__", "") or "")
            emod_obj = sys.modules.get(emod) if emod.startswith("torch.nn.") else None
            if (
                emod_obj is not None
                and _is_trusted_module_obj(emod_obj)
                and getattr(erepr_fn, "__globals__", None) is vars(emod_obj)
            ):
                try:
                    return str(erepr_fn(subm))
                except Exception:
                    return ""
        return ""

    # Emit O(V + E) unique-module DAG rows with FULL ordered child `_modules` edges for BOTH registered AND unregistered submodules.
    dag_mod_rows = []
    mod_idx = 0
    while mod_idx < len(ordered_unique_mods):
        subm = ordered_unique_mods[mod_idx]
        mid_i = seen_mods[id(subm)]
        child_edges = [
            [str(cname), (_reg_mod_id(cmod) if isinstance(cmod, nn.Module) else None)]
            for cname, cmod in _static_dict_items(_static_module_registry(subm, "_modules"))
            if isinstance(cmod, nn.Module) or cmod is None
        ]
        erepr = _safe_torch_extra_repr(subm)
        prim_attrs = [
            [str(ak), _safe_primitive_repr(av)]
            for ak, av in sorted(_iter_instance_attr_items(subm, skip_nn_internal=True), key=lambda kv: str(kv[0]))
        ]
        dag_mod_rows.append(
            [
                mid_i,
                bool(mod_idx < n_reg_mods),
                type(subm).__module__,
                type(subm).__qualname__,
                erepr,
                child_edges,
                prim_attrs,
            ]
        )
        mod_idx += 1

    p_count = sum(int(p.numel()) for _, p in _static_named_parameters(mod, remove_duplicate=True))
    if prim_degraded[0]:
        return None, p_count, "nn_module_unverifiable_config_unbound"
    p_top, b_top, extra_top = _collect_module_alias_topology(mod, norm_float_dtype=dk)

    mod_payload = {
        "cls": type(mod).__qualname__,
        "module": type(mod).__module__,
        "dag_mods_ordered": dag_mod_rows,
        "params_ordered": _to_json_lists(p_top),
        "buffers_ordered": _to_json_lists(b_top),
        "extra_tensors_ordered": _to_json_lists(extra_top),
    }
    digest = hashlib.sha256(json.dumps(mod_payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    return digest, p_count, "nn_module_ordered_tree_with_storage_aliases_and_primitive_attrs"


def _parse_bench_dtype_strict(dtype: Any) -> tuple[torch.dtype, str]:
    """Canonical strict parser for benchmark float dtypes; rejects None and non-float dtypes cleanly."""
    if dtype is None:
        raise ValueError("Unsupported benchmark dtype=None; specify one of fp32, bf16, fp16, fp64.")
    _MAP: dict[Any, tuple[torch.dtype, str]] = {
        torch.float32: (torch.float32, "fp32"),
        torch.bfloat16: (torch.bfloat16, "bf16"),
        torch.float16: (torch.float16, "fp16"),
        torch.float64: (torch.float64, "fp64"),
    }
    if isinstance(dtype, torch.dtype):
        if dtype not in _MAP:
            raise ValueError(
                f"Unsupported torch.dtype={dtype!r} for benchmark; expected float32/bfloat16/float16/float64."
            )
        return _MAP[dtype]
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"Unsupported benchmark dtype={dtype!r}; expected fp32/bf16/fp16/fp64.")
    s = dtype.strip().lower().removeprefix("torch.")
    _STR_MAP: dict[str, tuple[torch.dtype, str]] = {
        "fp32": (torch.float32, "fp32"),
        "float32": (torch.float32, "fp32"),
        "float": (torch.float32, "fp32"),
        "bf16": (torch.bfloat16, "bf16"),
        "bfloat16": (torch.bfloat16, "bf16"),
        "fp16": (torch.float16, "fp16"),
        "float16": (torch.float16, "fp16"),
        "half": (torch.float16, "fp16"),
        "fp64": (torch.float64, "fp64"),
        "float64": (torch.float64, "fp64"),
        "double": (torch.float64, "fp64"),
    }
    if s not in _STR_MAP:
        raise ValueError(f"Unsupported benchmark dtype={dtype!r}; expected fp32/bf16/fp16/fp64.")
    return _STR_MAP[s]


def build_workload_identity(
    baseline: Any,
    example_input: Any,
    *,
    dtype: Any,
    eval_mode: bool,
    phase_scope: str = "fwd",
    candidate: Any | None = None,
    label_baseline: str | None = None,
    label_candidate: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic workload descriptor & SHA-256 fingerprints shared by `optimize_module` and `benchmark_pair`."""
    _validate_supported_input_graph(example_input)
    eval_mode_b = _require_bool(eval_mode, "eval_mode")
    tdt, dk = _parse_bench_dtype_strict(dtype)

    # Canonicalize layout against the unified `(pos, kw)` input representation so shape tuples `(4, 32)` match
    # contiguous tensors `torch.randn(4, 32)` while transposed/non-contiguous `x.T` (including meta tensors.)
    # retain their exact layout, shared storage aliases, and conj/neg flags.
    if isinstance(example_input, tuple) and _contains_tensor(example_input):
        shape_target: Any = (example_input, {})
        layout_target: Any = (example_input, {})
    elif isinstance(example_input, dict) and _contains_tensor(example_input):
        shape_target = ((), example_input)
        layout_target = ((), example_input)
    elif torch.is_tensor(example_input):
        shape_target = ((example_input,), {})
        layout_target = ((example_input,), {})
    else:
        pos_meta, kw_meta = materialize_meta_inputs(example_input, tdt)
        shape_target = (pos_meta, kw_meta)
        layout_target = (pos_meta, kw_meta)

    shape_sig = _canonical_input_signature(shape_target, dk, include_layout=False)
    layout_sig = _canonical_input_signature(layout_target, dk, include_layout=True)
    input_shape_digest = hashlib.sha256(json.dumps(shape_sig, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    input_layout_digest = hashlib.sha256(json.dumps(layout_sig, sort_keys=True).encode("utf-8")).hexdigest()[:24]

    param_digest, param_count, base_id_kind = _module_structure_fingerprint(baseline, dk)
    if candidate is not None:
        cand_digest, cand_pcount, cand_id_kind = _module_structure_fingerprint(candidate, dk)
    else:
        cand_digest, cand_pcount, cand_id_kind = None, None, "unspecified"

    return {
        "schema": "proofline.workload.v2",
        "workload_match_scope": "structural_primitive_attrs_and_input_schema_only",
        "baseline_class": type(baseline).__qualname__,
        "baseline_identity_kind": base_id_kind,
        "candidate_class": type(candidate).__qualname__ if candidate is not None else None,
        "candidate_identity_kind": cand_id_kind,
        "candidate_structure_digest": cand_digest,
        "candidate_param_count": cand_pcount,
        "weights_value_bound": False,
        "label_baseline": label_baseline,
        "label_candidate": label_candidate,
        "baseline_param_count": param_count,
        "baseline_param_digest": param_digest,
        "input_shape_digest": input_shape_digest,
        "input_layout_digest": input_layout_digest,
        "dtype_canonical": dk,
        "torch_dtype": str(tdt),
        "eval_mode": eval_mode_b,
        "phase_scope": str(phase_scope),
    }
