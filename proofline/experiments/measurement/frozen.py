"""Frozen CPU records for nested outputs and type-preserving mapping keys."""

from __future__ import annotations

import collections
import copy
import hashlib
import struct
import sys
from typing import Any, Literal, TypeAlias

import torch

from proofline.experiments.measurement.copy_policy import (
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
    _is_exact_immutable_scalar,
)
from proofline.experiments.measurement.inspection import (
    _iter_instance_attr_items,
    _iter_numpy_object_elements,
    _object_has_custom_instance_attrs_or_slots,
    _static_dict_items,
    _static_namedtuple_fields,
    _static_seq_iter,
)

# Object, storage and base identifiers occupy separate tensor/array/mutable
# namespaces. Older records used untagged integer identifiers.
_OriginId: TypeAlias = int | tuple[Literal["t", "n", "m"], int]


class _FrozenBytearray:
    """CPU-frozen snapshot of a `bytearray` or `bytearray` subclass preserving class, custom attrs, custom `__eq__`, and per-call input object alias identity."""

    __slots__ = (
        "data",
        "cls",
        "custom_attrs",
        "has_custom_eq",
        "val_copy",
        "unverified_custom_eq",
        "orig_input_obj_id",
        "post_input_alias",
    )

    def __init__(
        self,
        data: bytearray,
        orig_input_obj_id: _OriginId | None = None,
        *,
        cls: type = bytearray,
        custom_attrs: tuple[tuple[str, Any], ...] = (),
        has_custom_eq: bool = False,
        val_copy: Any = None,
        unverified_custom_eq: bool = False,
        post_input_alias: Any = None,
    ) -> None:
        self.data = bytearray(data)
        self.cls = cls
        self.custom_attrs = custom_attrs
        self.has_custom_eq = has_custom_eq
        self.val_copy = val_copy
        self.unverified_custom_eq = unverified_custom_eq
        self.orig_input_obj_id = orig_input_obj_id
        self.post_input_alias = post_input_alias


class _FrozenTensor:
    """CPU-frozen snapshot of a tensor retaining original device, storage/base alias IDs, layout, requires_grad, Parameter type, custom attrs, and per-call input origin IDs."""

    __slots__ = (
        "tensor",
        "orig_device",
        "custom_attrs",
        "orig_storage_alias_id",
        "orig_base_group_id",
        "orig_stride",
        "orig_offset",
        "orig_element_size",
        "orig_is_view",
        "orig_is_conj",
        "orig_is_neg",
        "orig_is_parameter",
        "orig_requires_grad",
        "orig_grad",
        "orig_input_obj_id",
        "orig_input_st_id",
        "orig_input_base_id",
        "orig_input_st_anchor_offset",
        "post_input_alias",
    )

    def __init__(
        self,
        tensor: torch.Tensor,
        orig_device: str,
        custom_attrs: tuple[tuple[str, Any], ...] = (),
        *,
        orig_storage_alias_id: Any = None,
        orig_base_group_id: Any = None,
        orig_stride: tuple[int, ...] | None = None,
        orig_offset: int | None = None,
        orig_element_size: int = 1,
        orig_is_view: bool = False,
        orig_is_conj: bool = False,
        orig_is_neg: bool = False,
        orig_is_parameter: bool = False,
        orig_requires_grad: bool = False,
        orig_grad: Any = None,
        orig_input_obj_id: _OriginId | None = None,
        orig_input_st_id: _OriginId | None = None,
        orig_input_base_id: _OriginId | None = None,
        orig_input_st_anchor_offset: int | None = None,
        post_input_alias: Any = None,
    ) -> None:
        self.tensor = tensor
        self.orig_device = orig_device
        self.custom_attrs = custom_attrs
        self.orig_storage_alias_id = orig_storage_alias_id
        self.orig_base_group_id = orig_base_group_id
        self.orig_stride = orig_stride if orig_stride is not None else tuple(tensor.stride())
        self.orig_offset = orig_offset if orig_offset is not None else int(tensor.storage_offset())
        self.orig_element_size = max(1, int(orig_element_size))
        self.orig_is_view = orig_is_view
        self.orig_is_conj = orig_is_conj
        self.orig_is_neg = orig_is_neg
        self.orig_is_parameter = orig_is_parameter
        self.orig_requires_grad = orig_requires_grad
        self.orig_grad = orig_grad
        self.orig_input_obj_id = orig_input_obj_id
        self.orig_input_st_id = orig_input_st_id
        self.orig_input_base_id = orig_input_base_id
        self.orig_input_st_anchor_offset = orig_input_st_anchor_offset
        self.post_input_alias = post_input_alias


class _FrozenCustomObj:
    """CPU-frozen structural snapshot of a custom Python object preserving class, recursive frozen attrs/slots, and fail-closed custom-__eq__ verification."""

    __slots__ = (
        "cls",
        "has_custom_eq",
        "attrs",
        "val_copy",
        "unverified_custom_eq",
        "orig_input_obj_id",
        "post_input_alias",
    )

    def __init__(
        self,
        cls: type,
        has_custom_eq: bool,
        attrs: tuple[tuple[str, Any], ...],
        val_copy: Any = None,
        unverified_custom_eq: bool = False,
        orig_input_obj_id: _OriginId | None = None,
        post_input_alias: Any = None,
    ) -> None:
        self.cls = cls
        self.has_custom_eq = has_custom_eq
        self.attrs = attrs
        self.val_copy = val_copy
        self.unverified_custom_eq = unverified_custom_eq
        self.orig_input_obj_id = orig_input_obj_id
        self.post_input_alias = post_input_alias


class _FrozenCycle:
    """CPU-frozen marker for a structural cycle in `_freeze_to_cpu` so cycle edges never count as tuple/int numeric leaves."""

    __slots__ = ("kind", "depth_idx")

    def __init__(self, kind: str, depth_idx: int) -> None:
        self.kind = kind
        self.depth_idx = depth_idx


class _FrozenContainer:
    """Preserves exact container class, NamedTuple fields, OrderedDict order, defaultdict factory, dict key types, input alias origin, AND non-exact subclass custom Python attrs on CPU freeze."""

    __slots__ = (
        "cls",
        "kind",
        "fields",
        "items",
        "default_factory",
        "custom_attrs",
        "orig_input_obj_id",
        "post_input_alias",
    )

    def __init__(
        self,
        cls: type,
        kind: str,
        items: Any,
        fields: tuple[Any, ...] | None = None,
        default_factory: Any = None,
        custom_attrs: tuple[tuple[str, Any], ...] = (),
        orig_input_obj_id: _OriginId | None = None,
        post_input_alias: Any = None,
    ) -> None:
        self.cls = cls
        self.kind = kind
        self.items = items
        self.fields = fields
        self.default_factory = default_factory
        self.custom_attrs = custom_attrs
        self.orig_input_obj_id = orig_input_obj_id
        self.post_input_alias = post_input_alias


class _FrozenScalarSubclass:
    """CPU-frozen snapshot of a Python/NumPy scalar subclass (e.g. `TaggedInt(int)`, `TaggedFloat(np.float64)`) preserving exact class, underlying primitive value, custom `__eq__`, and recursive instance attrs/slots."""

    __slots__ = (
        "cls",
        "base_kind",
        "base_val",
        "attrs",
        "has_custom_eq",
        "val_copy",
        "unverified_custom_eq",
        "post_input_alias",
    )

    def __init__(
        self,
        cls: type,
        base_kind: str,
        base_val: Any,
        attrs: tuple[tuple[str, Any], ...],
        has_custom_eq: bool = False,
        val_copy: Any = None,
        unverified_custom_eq: bool = False,
        post_input_alias: Any = None,
    ) -> None:
        self.cls = cls
        self.base_kind = base_kind
        self.base_val = base_val
        self.attrs = attrs
        self.has_custom_eq = has_custom_eq
        self.val_copy = val_copy
        self.unverified_custom_eq = unverified_custom_eq
        self.post_input_alias = post_input_alias


_MASKED_ARRAY_INTERNAL_ATTRS = frozenset(
    {
        "_data",
        "_mask",
        "_fill_value",
        "_sharedmask",
        "_hardmask",
        "_baseclass",
        "_optinfo",
        "_isfield",
        "_basedict",
    }
)


class _FrozenNdarraySubclass:
    """CPU-frozen snapshot of a NumPy `ndarray` subclass (including `np.ma.MaskedArray`) preserving exact class, mask/fill_value/hardmask semantics, custom `__eq__` guard, and frozen custom attrs."""

    __slots__ = (
        "cls",
        "is_masked",
        "data",
        "mask",
        "fill_value",
        "hardmask",
        "optinfo",
        "custom_attrs",
        "unverified_custom_eq",
        "orig_input_obj_id",
        "frozen_nd",
        "post_input_alias",
    )

    def __init__(
        self,
        cls: type,
        is_masked: bool,
        data: Any,
        mask: Any = None,
        fill_value: Any = None,
        hardmask: bool = False,
        optinfo: Any = None,
        custom_attrs: tuple[tuple[str, Any], ...] = (),
        unverified_custom_eq: bool = False,
        orig_input_obj_id: _OriginId | None = None,
        frozen_nd: Any = None,
        post_input_alias: Any = None,
    ) -> None:
        self.cls = cls
        self.is_masked = is_masked
        self.data = data
        self.mask = mask
        self.fill_value = fill_value
        self.hardmask = hardmask
        self.optinfo = optinfo
        self.custom_attrs = custom_attrs
        self.unverified_custom_eq = unverified_custom_eq
        self.orig_input_obj_id = orig_input_obj_id
        self.frozen_nd = frozen_nd
        self.post_input_alias = post_input_alias


class _FrozenNdarray:
    """CPU-frozen snapshot of an exact `numpy.ndarray` preserving layout, orig object/storage/base alias IDs, relative byte/element offsets, and per-call input origins."""

    __slots__ = (
        "array",
        "orig_storage_alias_id",
        "orig_base_group_id",
        "orig_strides",
        "orig_itemsize",
        "orig_rel_byte_offset",
        "orig_is_view",
        "orig_writeable",
        "orig_aligned",
        "orig_input_obj_id",
        "orig_input_st_id",
        "orig_input_base_id",
        "orig_input_st_anchor_offset",
        "post_input_alias",
    )

    def __init__(
        self,
        array: Any,
        *,
        orig_storage_alias_id: int,
        orig_base_group_id: int,
        orig_strides: tuple[int, ...],
        orig_itemsize: int,
        orig_rel_byte_offset: int,
        orig_is_view: bool,
        orig_writeable: bool,
        orig_aligned: bool,
        orig_input_obj_id: _OriginId | None = None,
        orig_input_st_id: _OriginId | None = None,
        orig_input_base_id: _OriginId | None = None,
        orig_input_st_anchor_offset: int | None = None,
        post_input_alias: Any = None,
    ) -> None:
        self.array = array
        self.orig_storage_alias_id = orig_storage_alias_id
        self.orig_base_group_id = orig_base_group_id
        self.orig_strides = orig_strides
        self.orig_itemsize = orig_itemsize
        self.orig_rel_byte_offset = orig_rel_byte_offset
        self.orig_is_view = orig_is_view
        self.orig_writeable = orig_writeable
        self.orig_aligned = orig_aligned
        self.orig_input_obj_id = orig_input_obj_id
        self.orig_input_st_id = orig_input_st_id
        self.orig_input_base_id = orig_input_base_id
        self.orig_input_st_anchor_offset = orig_input_st_anchor_offset
        self.post_input_alias = post_input_alias


def _extract_scalar_subclass_base(obj: Any) -> tuple[str, type, Any]:
    """Extract raw builtin C-slot payload from a Python scalar subclass bypassing overridden `__int__`/`__float__`/`__complex__`/`__str__`/`__bytes__`."""
    if isinstance(obj, int):
        return "int", int, int.__int__(obj)
    if isinstance(obj, float):
        return "float", float, float.__float__(obj)
    # Builtin unary plus and a full byte slice return base values without
    # dispatching subclass conversion hooks, including on Python 3.10.
    if isinstance(obj, complex):
        return "complex", complex, complex.__pos__(obj)
    if isinstance(obj, str):
        return "str", str, str.__str__(obj)
    return "bytes", bytes, bytes.__getitem__(obj, slice(None))


def _typed_key_merkle_digest(k: Any, memo: dict[int, str], active: set[int]) -> str:
    """Compute an O(nodes) collision-resistant SHA-256 structural digest for hashable key DAGs preserving exact types & scalar-subclass attrs."""
    cls = type(k)
    if cls is type(None):
        return "none"
    if cls is bool:
        return f"bool:{int(k)}"
    if cls is int:
        return f"int:{k}"
    if cls is str:
        return "str:" + hashlib.sha256(k.encode("utf-8", errors="surrogatepass")).hexdigest()
    if cls is bytes:
        return "bytes:" + hashlib.sha256(k).hexdigest()
    if cls is float:
        return "float:" + struct.pack("!d", k).hex()
    if cls is complex:
        return "complex:" + struct.pack("!dd", k.real, k.imag).hex()
    if cls in (torch.dtype, torch.device, torch.layout, torch.memory_format):
        return f"torch:{cls.__name__}:{k}"
    oid = id(k)
    if oid in memo:
        return memo[oid]
    if oid in active:
        return f"cycle:{cls.__module__}.{cls.__qualname__}"
    active.add(oid)
    try:
        h = hashlib.sha256()
        h.update(f"{cls.__module__}.{cls.__qualname__}".encode("utf-8"))
        if isinstance(k, tuple):
            flds = _static_namedtuple_fields(cls)
            h.update(b"\x01tuple\x00")
            h.update(repr(flds).encode("utf-8"))
            for x in _static_seq_iter(k):
                h.update(b"\x1f")
                h.update(_typed_key_merkle_digest(x, memo, active).encode("utf-8"))
            if cls is not tuple and _object_has_custom_instance_attrs_or_slots(k):
                h.update(b"\x02attrs")
                for ak, av in sorted(
                    _iter_instance_attr_items(k, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    h.update(b"\x1e")
                    h.update(str(ak).encode("utf-8"))
                    h.update(b"=")
                    h.update(_typed_key_merkle_digest(av, memo, active).encode("utf-8"))
        elif isinstance(k, frozenset):
            h.update(b"\x01frozenset\x00")
            child_hs = sorted(_typed_key_merkle_digest(x, memo, active) for x in _static_seq_iter(k))
            for ch in child_hs:
                h.update(b"\x1f")
                h.update(ch.encode("utf-8"))
            if cls is not frozenset and _object_has_custom_instance_attrs_or_slots(k):
                h.update(b"\x02attrs")
                for ak, av in sorted(
                    _iter_instance_attr_items(k, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    h.update(b"\x1e")
                    h.update(str(ak).encode("utf-8"))
                    h.update(b"=")
                    h.update(_typed_key_merkle_digest(av, memo, active).encode("utf-8"))
        elif isinstance(k, (int, float, complex, str, bytes)):
            # Non-exact scalar subclass: hash base C-slot payload (bypassing overridden `__int__` etc.) AND all custom instance attrs.
            _, _, base_v = _extract_scalar_subclass_base(k)
            h.update(b"\x01scalar_sub\x00")
            h.update(_typed_key_merkle_digest(base_v, memo, active).encode("utf-8"))
            for ak, av in sorted(_iter_instance_attr_items(k, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                h.update(b"\x1e")
                h.update(str(ak).encode("utf-8"))
                h.update(b"=")
                h.update(_typed_key_merkle_digest(av, memo, active).encode("utf-8"))
        elif (np_mod_md := sys.modules.get("numpy")) is not None and isinstance(k, np_mod_md.generic):
            h.update(b"\x01np_scalar\x00")
            h.update(str(k.dtype).encode("utf-8"))
            if k.dtype.hasobject:
                for el_np in _iter_numpy_object_elements(k):
                    h.update(b"\x1f")
                    h.update(_typed_key_merkle_digest(el_np, memo, active).encode("utf-8"))
            else:
                h.update(b"\x1f")
                h.update(k.tobytes())
            if _object_has_custom_instance_attrs_or_slots(k):
                h.update(b"\x02attrs")
                for ak, av in sorted(
                    _iter_instance_attr_items(k, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    h.update(b"\x1e")
                    h.update(str(ak).encode("utf-8"))
                    h.update(b"=")
                    h.update(_typed_key_merkle_digest(av, memo, active).encode("utf-8"))
        else:
            h.update(b"\x01other\x00")
            h.update(repr(k).encode("utf-8", errors="surrogatepass"))
            if _object_has_custom_instance_attrs_or_slots(k):
                for ak, av in sorted(
                    _iter_instance_attr_items(k, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    h.update(b"\x1e")
                    h.update(str(ak).encode("utf-8"))
                    h.update(b"=")
                    h.update(_typed_key_merkle_digest(av, memo, active).encode("utf-8"))
        dig = h.hexdigest()
    finally:
        active.discard(oid)
    memo[oid] = dig
    return dig


def _collect_np_dtype_witnesses(
    np_dt: Any,
    ps_out: set[tuple[Any, ...]],
    _seen: set[int] | None = None,
    _safe_memo: set[int] | None = None,
) -> None:
    """Recursively collect scalar NumPy dtype precision witnesses including structured fields and subdtypes with cycle/DAG guards."""
    dt_id = id(np_dt)
    safe_memo = _safe_memo if _safe_memo is not None else set()
    seen = _seen if _seen is not None else set()
    if dt_id in safe_memo or dt_id in seen:
        return
    seen.add(dt_id)
    try:
        subdt = getattr(np_dt, "subdtype", None)
        if subdt is not None:
            base_sub = subdt[0] if isinstance(subdt, tuple) else subdt
            _collect_np_dtype_witnesses(base_sub, ps_out, seen, safe_memo)
        fields = getattr(np_dt, "fields", None)
        if fields:
            for _fn, finfo in fields.items():
                fdt = finfo[0] if isinstance(finfo, tuple) else finfo
                _collect_np_dtype_witnesses(fdt, ps_out, seen, safe_memo)
            safe_memo.add(dt_id)
            return
        ps_out.add(("np", str(np_dt), str(getattr(np_dt, "kind", "")), int(getattr(np_dt, "itemsize", 0) or 0)))
        safe_memo.add(dt_id)
    finally:
        seen.discard(dt_id)


def _collect_key_leaf_witnesses(
    k: Any,
    memo: dict[int, tuple[tuple[tuple[Any, ...], ...], tuple[str, ...]]] | None = None,
    active: set[int] | None = None,
) -> tuple[tuple[tuple[Any, ...], ...], tuple[str, ...]]:
    """Collect O(nodes) canonical precision and device witnesses across hashable key DAGs including nested containers & structured NumPy dtypes."""
    m = memo if memo is not None else {}
    act = active if active is not None else set()
    if _is_exact_immutable_scalar(k):
        return (), ()
    oid = id(k)
    if oid in m:
        return m[oid]
    if oid in act:
        return (), ()
    act.add(oid)
    np_mod = sys.modules.get("numpy")
    ps_out: set[tuple[Any, ...]] = set()
    ds_out: set[str] = set()
    try:
        if torch.is_tensor(k):
            ps_out.add(("torch", str(k.dtype)))
            ds_out.add(str(k.device))
            if k.grad is not None:
                cg_p, cg_d = _collect_key_leaf_witnesses(k.grad, m, act)
                ps_out.update(cg_p)
                ds_out.update(cg_d)
            if _object_has_custom_instance_attrs_or_slots(k):
                for _, av in _iter_instance_attr_items(k, skip_nn_internal=False):
                    cp, cd = _collect_key_leaf_witnesses(av, m, act)
                    ps_out.update(cp)
                    ds_out.update(cd)
        elif np_mod is not None and isinstance(k, (np_mod.ndarray, np_mod.generic)):
            _collect_np_dtype_witnesses(k.dtype, ps_out)
            if k.dtype.hasobject:
                for el_np in _iter_numpy_object_elements(k):
                    cp_n, cd_n = _collect_key_leaf_witnesses(el_np, m, act)
                    ps_out.update(cp_n)
                    ds_out.update(cd_n)
            if _object_has_custom_instance_attrs_or_slots(k):
                for _, av in _iter_instance_attr_items(k, skip_nn_internal=False):
                    cp_a, cd_a = _collect_key_leaf_witnesses(av, m, act)
                    ps_out.update(cp_a)
                    ds_out.update(cd_a)
        elif isinstance(k, (tuple, list, collections.deque, set, frozenset)):
            for x in _static_seq_iter(k):
                cp, cd = _collect_key_leaf_witnesses(x, m, act)
                ps_out.update(cp)
                ds_out.update(cd)
            is_exact_seq = type(k) in _EXACT_STD_SEQ_CONTAINERS
            if (not is_exact_seq) and _object_has_custom_instance_attrs_or_slots(k):
                for _, av in _iter_instance_attr_items(k, skip_nn_internal=False):
                    cp, cd = _collect_key_leaf_witnesses(av, m, act)
                    ps_out.update(cp)
                    ds_out.update(cd)
        elif isinstance(k, dict):
            for dk_i, dv_i in _static_dict_items(k):
                cp_k, cd_k = _collect_key_leaf_witnesses(dk_i, m, act)
                cp_v, cd_v = _collect_key_leaf_witnesses(dv_i, m, act)
                ps_out.update(cp_k)
                ps_out.update(cp_v)
                ds_out.update(cd_k)
                ds_out.update(cd_v)
            if (type(k) not in _EXACT_STD_DICT_CONTAINERS) and _object_has_custom_instance_attrs_or_slots(k):
                for _, av in _iter_instance_attr_items(k, skip_nn_internal=False):
                    cp, cd = _collect_key_leaf_witnesses(av, m, act)
                    ps_out.update(cp)
                    ds_out.update(cd)
        elif _object_has_custom_instance_attrs_or_slots(k):
            for _, av in _iter_instance_attr_items(k, skip_nn_internal=False):
                cp, cd = _collect_key_leaf_witnesses(av, m, act)
                ps_out.update(cp)
                ds_out.update(cd)
    finally:
        act.discard(oid)
    res_w = (tuple(sorted(ps_out)), tuple(sorted(ds_out)))
    m[oid] = res_w
    return res_w


def _typed_key(k: Any, _memo: dict[int, Any] | None = None) -> Any:
    """Recursively tag hashable key components with exact types & precision/device witnesses in O(nodes)."""
    cls = type(k)
    if cls in (type(None), bool, int, str, bytes):
        return (cls, k)
    if cls is float:
        return (float, struct.pack("!d", k))
    if cls is complex:
        return (complex, struct.pack("!dd", k.real, k.imag))
    if cls in (torch.dtype, torch.device, torch.layout, torch.memory_format):
        return (cls, str(k))
    np_mod_tk = sys.modules.get("numpy")
    if np_mod_tk is not None and isinstance(k, np_mod_tk.generic):
        if k.dtype.hasobject:
            p_w_np, d_w_np = _collect_key_leaf_witnesses(k)
            return ("_tk_np_scalar", cls, str(k.dtype), _typed_key_merkle_digest(k, {}, set()), (), p_w_np, d_w_np)
        ca_np = ()
        if _object_has_custom_instance_attrs_or_slots(k):
            memo_d_np: dict[int, str] = {}
            ca_np = tuple(
                (str(ak), _typed_key_merkle_digest(av, memo_d_np, set()))
                for ak, av in sorted(
                    _iter_instance_attr_items(k, skip_nn_internal=False), key=lambda kv: str(kv[0])
                )
            )
        p_w_np, d_w_np = _collect_key_leaf_witnesses(k)
        return ("_tk_np_scalar", cls, str(k.dtype), k.tobytes(), ca_np, p_w_np, d_w_np)
    if isinstance(k, (tuple, frozenset)):
        # O(nodes) Merkle digest + precision/device witness preservation.
        memo_d: dict[int, str] = {}
        dig = _typed_key_merkle_digest(k, memo_d, set())
        p_w, d_w = _collect_key_leaf_witnesses(k)
        return ("_tk_merkle", cls, _static_namedtuple_fields(cls) if isinstance(k, tuple) else None, dig, p_w, d_w)
    if isinstance(k, (int, float, complex, str, bytes)):
        memo_d = {}
        dig = _typed_key_merkle_digest(k, memo_d, set())
        p_w, d_w = _collect_key_leaf_witnesses(k)
        return ("_tk_scalar_sub", cls, dig, p_w, d_w)
    if _object_has_custom_instance_attrs_or_slots(k):
        memo_d = {}
        attrs_dig = tuple(
            (str(ak), _typed_key_merkle_digest(av, memo_d, set()))
            for ak, av in sorted(_iter_instance_attr_items(k, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        )
        p_w, d_w = _collect_key_leaf_witnesses(k)
        return ("_tk_obj", cls, copy.deepcopy(k), attrs_dig, p_w, d_w)
    return (cls, copy.deepcopy(k))


def _typed_key_sort_key(tk: Any) -> str:
    return repr(tk)
