"""Capture immutable output evidence, preserving input/output alias relationships."""

from __future__ import annotations

import collections
import copy
import sys
import types
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import torch
import torch.nn as nn

from proofline.experiments.measurement.copy_policy import (
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
    _clone_ndarray_preserve_layout,
    _is_exact_immutable_scalar,
    _is_trusted_immutable_type,
)
from proofline.experiments.measurement.frozen import (
    _MASKED_ARRAY_INTERNAL_ATTRS,
    _extract_scalar_subclass_base,
    _FrozenBytearray,
    _FrozenContainer,
    _FrozenCustomObj,
    _FrozenCycle,
    _FrozenNdarray,
    _FrozenNdarraySubclass,
    _FrozenScalarSubclass,
    _FrozenTensor,
    _typed_key,
)
from proofline.experiments.measurement.inspection import (
    _has_inspectable_python_state,
    _iter_instance_attr_items,
    _object_has_custom_instance_attrs_or_slots,
    _static_deque_maxlen,
    _static_dict_items,
    _static_namedtuple_fields,
    _static_seq_iter,
)
from proofline.experiments.measurement.reachability import (
    _canonical_set_member_sort_key,
    _collect_all_reachable_tensors,
)
from proofline.experiments.measurement.storage import (
    _clone_tensor_preserve_storage_layout,
    _contains_tensor,
    _meta_storage_identity_key,
    _numpy_byte_intervals,
    _storage_byte_interval,
    _storage_identity_key,
)


def _numpy_storage_and_offset(arr: Any, oid: int) -> tuple[tuple[Any, ...], tuple[Any, ...], int, int]:
    """Return `(st_key, base_key, rel_byte_offset, itemsize)` for an exact `np.ndarray`."""
    np_mod = sys.modules.get("numpy")
    root_np = arr
    seen_nb: set[int] = {oid}
    while getattr(root_np, "base", None) is not None:
        nxt_b = root_np.base
        if id(nxt_b) in seen_nb:
            break
        seen_nb.add(id(nxt_b))
        root_np = nxt_b
    item_sz = max(1, int(arr.dtype.itemsize))
    arr_ptr = int(arr.__array_interface__["data"][0])
    if torch.is_tensor(root_np):
        st_k: tuple[Any, ...] = (
            _storage_identity_key(root_np) if root_np.device.type != "meta" else _meta_storage_identity_key(root_np)
        ) or ("torch_fallback", id(root_np))
        b_root = root_np._base if root_np._base is not None else root_np
        base_k: tuple[Any, ...] = ("tensor_base", id(b_root))
        try:
            root_ptr = int(root_np.untyped_storage().data_ptr())
            rel_off = arr_ptr - root_ptr if root_ptr else 0
        except Exception:
            rel_off = 0
        return st_k, base_k, rel_off, item_sz
    if np_mod is not None and isinstance(root_np, np_mod.ndarray):
        st_k = ("np_root", id(root_np))
        base_k = ("np_root", id(root_np))
        try:
            _bb_fn = getattr(np_mod, "byte_bounds", None)
            if _bb_fn is None:
                _bb_fn = getattr(getattr(getattr(np_mod, "lib", None), "array_utils", None), "byte_bounds", None)
            if _bb_fn is not None:
                root_lo = (
                    int(_bb_fn(root_np)[0]) if root_np.size > 0 else int(root_np.__array_interface__["data"][0])
                )
            else:
                root_lo = int(root_np.__array_interface__["data"][0])
                if root_np.size > 0 and any(s < 0 for s in root_np.strides):
                    root_lo += sum(
                        (d - 1) * st for d, st in zip(root_np.shape, root_np.strides) if d > 1 and st < 0
                    )
            rel_off = arr_ptr - root_lo
        except Exception:
            rel_off = 0
        return st_k, base_k, rel_off, item_sz
    st_k = ("np_buf", id(root_np))
    base_k = ("np_buf", id(root_np))
    rel_off = 0
    if np_mod is not None:
        try:
            root_ptr = int(np_mod.frombuffer(root_np, dtype=np_mod.uint8).__array_interface__["data"][0])
            if root_ptr:
                rel_off = arr_ptr - root_ptr
        except Exception:
            rel_off = 0
    return st_k, base_k, rel_off, item_sz


def _capture_input_origin_map(in_pair: Any) -> dict[str, Any]:
    """Capture canonical per-call object, storage, base, and byte-anchor origins BEFORE invocation."""
    t_obj: dict[int, int] = {}
    t_st: dict[tuple[Any, ...], tuple[int, int]] = {}
    t_base: dict[int, int] = {}
    n_obj: dict[int, int] = {}
    n_st: dict[tuple[Any, ...], tuple[int, int]] = {}
    n_base: dict[tuple[Any, ...], int] = {}
    mut_obj: dict[int, int] = {}
    seen: set[int] = set()
    np_mod = sys.modules.get("numpy")

    def _walk_in(v: Any, is_root: bool = False) -> None:
        if _is_exact_immutable_scalar(v) or isinstance(v, (type, types.ModuleType)):
            return
        oid = id(v)
        if oid in seen:
            return
        seen.add(oid)
        if torch.is_tensor(v):
            t_obj[oid] = len(t_obj)
            st_k = (_storage_identity_key(v) if v.device.type != "meta" else _meta_storage_identity_key(v)) or (
                "fallback",
                oid,
                str(v.device),
            )
            if st_k not in t_st:
                t_st[st_k] = (len(t_st), int(v.storage_offset()) * max(1, int(v.element_size())))
            br = v._base if v._base is not None else v
            bid = id(br)
            if bid not in t_base:
                t_base[bid] = len(t_base)
            if _object_has_custom_instance_attrs_or_slots(v):
                for _, av in sorted(
                    _iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    _walk_in(av)
            if v.grad is not None:
                _walk_in(v.grad)
            return
        if np_mod is not None and isinstance(v, np_mod.ndarray):
            if type(v) is np_mod.ndarray:
                n_obj[oid] = len(n_obj)
                st_k_n, base_k_n, rel_off_n, _ = _numpy_storage_and_offset(v, oid)
                if isinstance(base_k_n, tuple) and len(base_k_n) == 2 and base_k_n[0] == "tensor_base":
                    if st_k_n not in t_st:
                        t_st[st_k_n] = (len(t_st), rel_off_n)
                    if base_k_n[1] not in t_base:
                        t_base[base_k_n[1]] = len(t_base)
                else:
                    if st_k_n not in n_st:
                        n_st[st_k_n] = (len(n_st), rel_off_n)
                    if base_k_n not in n_base:
                        n_base[base_k_n] = len(n_base)
            else:
                mut_obj[oid] = len(mut_obj)
                st_k_n, base_k_n, rel_off_n, _ = _numpy_storage_and_offset(v, oid)
                if isinstance(base_k_n, tuple) and len(base_k_n) == 2 and base_k_n[0] == "tensor_base":
                    if st_k_n not in t_st:
                        t_st[st_k_n] = (len(t_st), rel_off_n)
                    if base_k_n[1] not in t_base:
                        t_base[base_k_n[1]] = len(t_base)
                else:
                    if st_k_n not in n_st:
                        n_st[st_k_n] = (len(n_st), rel_off_n)
                    if base_k_n not in n_base:
                        n_base[base_k_n] = len(n_base)
                if _object_has_custom_instance_attrs_or_slots(v):
                    for ak, av in sorted(
                        _iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])
                    ):
                        if str(ak) not in _MASKED_ARRAY_INTERNAL_ATTRS:
                            _walk_in(av)
            return
        if isinstance(v, bytearray):
            mut_obj[oid] = len(mut_obj)
            return
        if isinstance(v, (tuple, list, collections.deque)):
            if (not is_root) and (
                isinstance(v, (list, collections.deque))
                or (type(v) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(v))
            ):
                mut_obj[oid] = len(mut_obj)
            for it in _static_seq_iter(v):
                _walk_in(it)
            if type(v) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(v):
                for _, av in sorted(
                    _iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    _walk_in(av)
            return
        if isinstance(v, (set, frozenset)):
            if isinstance(v, set) or (
                type(v) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(v)
            ):
                mut_obj[oid] = len(mut_obj)
            elems = list(_static_seq_iter(v))
            if not any(_contains_tensor(el) for el in elems):
                elems.sort(key=lambda x: _canonical_set_member_sort_key(x))
                for el in elems:
                    _walk_in(el)
            if type(v) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(v):
                for _, av in sorted(
                    _iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    _walk_in(av)
            return
        if isinstance(v, dict):
            mut_obj[oid] = len(mut_obj)
            for dk_i, dv_i in _static_dict_items(v):
                _walk_in(dk_i)
                _walk_in(dv_i)
            if type(v) not in _EXACT_STD_DICT_CONTAINERS and _object_has_custom_instance_attrs_or_slots(v):
                for _, av in sorted(
                    _iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    _walk_in(av)
            return
        if _has_inspectable_python_state(v):
            mut_obj[oid] = len(mut_obj)
            for _, av in sorted(_iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])):
                _walk_in(av)

    _walk_in(in_pair, is_root=True)
    return {
        "tensor_obj": t_obj,
        "tensor_st": t_st,
        "tensor_base": t_base,
        "np_obj": n_obj,
        "np_st": n_st,
        "np_base": n_base,
        "mut_obj": mut_obj,
    }


def _is_exact_np_scalar(obj: Any, np_mod: Any) -> bool:
    cls = type(obj)
    if _object_has_custom_instance_attrs_or_slots(obj):
        return False
    return bool(getattr(cls, "__module__", "") == "numpy" or cls in set(getattr(np_mod, "sctypeDict", {}).values()))


def _unify_phys_recs(phys_recs: list[tuple[Any, str, int, int]]) -> None:
    if len(phys_recs) < 2:
        return
    by_dev_p: dict[str, list[tuple[int, int, Any]]] = {}
    for _nd_p, _dev_p, _s_p, _e_p in phys_recs:
        by_dev_p.setdefault(_dev_p, []).append((_s_p, _e_p, _nd_p))
    phys_cid = 0
    for _dev_list in by_dev_p.values():
        _dev_list.sort(key=lambda it: (it[0], it[1]))
        comp: list[Any] = []
        comp_end = -1
        for _s_p, _e_p, _nd_p in _dev_list:
            if not comp or _s_p < comp_end:
                comp.append(_nd_p)
                if _e_p > comp_end:
                    comp_end = _e_p
            else:
                if len({(type(x).__name__, x.orig_storage_alias_id) for x in comp}) >= 2:
                    c_st_k = ("phys", phys_cid)
                    c_bg_k = ("phys_bg", phys_cid)
                    phys_cid += 1
                    for _cx in comp:
                        _cx.orig_storage_alias_id = c_st_k
                        _cx.orig_base_group_id = c_bg_k
                comp = [_nd_p]
                comp_end = _e_p
        if len({(type(x).__name__, x.orig_storage_alias_id) for x in comp}) >= 2:
            c_st_k = ("phys", phys_cid)
            c_bg_k = ("phys_bg", phys_cid)
            phys_cid += 1
            for _cx in comp:
                _cx.orig_storage_alias_id = c_st_k
                _cx.orig_base_group_id = c_bg_k


# The legacy shared memo also carries physical alias records and CPU storage
# clones. Integer keys hold arbitrary output objects, including user metadata.
_FreezeMemo: TypeAlias = dict[int | Literal["_phys_recs", "_cpu_st_memo"], Any]


@dataclass(slots=True)
class _Capture:
    """Identity and allocation tables for a single CPU copy of an object graph."""

    active: dict[int, int]
    memo: _FreezeMemo
    storage_ids: dict[tuple[Any, ...], int]
    base_ids: dict[Any, int]
    before: dict[str, Any] | None
    after: dict[str, Any] | None
    array_bases: dict[int, Any]
    physical: list[tuple[Any, str, int, int]]

    def visit(self, obj: Any) -> Any:
        if isinstance(
            obj,
            (
                _FrozenTensor,
                _FrozenCustomObj,
                _FrozenContainer,
                _FrozenScalarSubclass,
                _FrozenNdarraySubclass,
                _FrozenNdarray,
                _FrozenBytearray,
            ),
        ):
            return obj
        if _is_exact_immutable_scalar(obj):
            return obj
        mut_map = (self.before.get("mut_obj") if self.before else None) or {}
        post_mut_map = (self.after.get("mut_obj") if self.after else None) or {}
        oid = id(obj)
        in_mut_oid = ("m", mut_map[oid]) if oid in mut_map else None
        post_mut_alias = (("m", post_mut_map[oid]), None, None, None) if oid in post_mut_map else None
        if oid in self.memo:
            return self.memo[oid]

        if torch.is_tensor(obj):
            result: Any = self._tensor(obj, oid)
        elif isinstance(obj, (tuple, list, collections.deque, set, frozenset, dict)):
            result = self._container(obj, oid, in_mut_oid, post_mut_alias)
        elif isinstance(obj, bytearray):
            result = self._bytearray(obj, oid, in_mut_oid, post_mut_alias)
        elif (np_mod := sys.modules.get("numpy")) is not None and isinstance(obj, (np_mod.ndarray, np_mod.generic)):
            result = self._numpy(obj, oid, in_mut_oid, post_mut_alias, np_mod)
        elif isinstance(obj, (int, float, complex, str, bytes)) and type(obj) not in (
            bool,
            int,
            float,
            complex,
            str,
            bytes,
        ):
            result = self._scalar(obj, oid, post_mut_alias)
        else:
            result = self._other(obj, oid, in_mut_oid, post_mut_alias)

        # A cycle marker describes one back-edge; only memoize the finished object.
        if not isinstance(result, _FrozenCycle):
            self.memo[oid] = result
        return result

    def _attributes(self, container: Any, is_dict: bool) -> tuple[tuple[str, Any], ...]:
        is_exact = (
            (type(container) in _EXACT_STD_DICT_CONTAINERS)
            if is_dict
            else (type(container) in _EXACT_STD_SEQ_CONTAINERS)
        )
        if is_exact or not _object_has_custom_instance_attrs_or_slots(container):
            return ()
        return tuple(
            (str(ak), self.visit(av))
            for ak, av in sorted(
                _iter_instance_attr_items(container, skip_nn_internal=False), key=lambda kv: str(kv[0])
            )
        )

    def _tensor(self, obj: torch.Tensor, oid: int) -> _FrozenTensor | _FrozenCycle:
        if oid in self.active:
            return _FrozenCycle("tensor", self.active[oid])
        c_attrs: tuple[tuple[str, Any], ...] = ()
        grad_f: Any = None
        if _object_has_custom_instance_attrs_or_slots(obj) or obj.grad is not None:
            self.active[oid] = len(self.active)
            try:
                if _object_has_custom_instance_attrs_or_slots(obj):
                    c_attrs = tuple(
                        (str(ak), self.visit(av))
                        for ak, av in sorted(
                            _iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0])
                        )
                    )
                if obj.grad is not None:
                    grad_f = self.visit(obj.grad)
            finally:
                self.active.pop(oid, None)
        st_k_o = (_storage_identity_key(obj) if obj.device.type != "meta" else _meta_storage_identity_key(obj)) or (
            "fallback",
            oid,
            str(obj.device),
        )
        if st_k_o not in self.storage_ids:
            self.storage_ids[st_k_o] = len(self.storage_ids)
        base_root_o = obj._base if obj._base is not None else obj
        bid_o = id(base_root_o)
        b_key_o: Any = ("tensor_base", bid_o)
        if b_key_o not in self.base_ids:
            self.base_ids[b_key_o] = len(self.base_ids)
        in_st_entry = self.before["tensor_st"].get(st_k_o) if self.before else None
        in_t_obj = self.before["tensor_obj"].get(oid) if self.before else None
        in_t_base = self.before["tensor_base"].get(bid_o) if self.before else None
        post_t_alias: Any = None
        if self.after:
            p_st_e = self.after["tensor_st"].get(st_k_o)
            p_t_o = self.after["tensor_obj"].get(oid)
            p_t_b = self.after["tensor_base"].get(bid_o)
            if p_t_o is not None or p_st_e is not None or p_t_b is not None:
                post_t_alias = (
                    ("t", p_t_o) if p_t_o is not None else None,
                    ("t", p_st_e[0]) if p_st_e is not None else None,
                    ("t", p_t_b) if p_t_b is not None else None,
                    p_st_e[1] if p_st_e is not None else None,
                )
        res_t = _FrozenTensor(
            _clone_tensor_preserve_storage_layout(obj, _cpu_storage_memo=self.memo.setdefault("_cpu_st_memo", {})),
            str(obj.device),
            c_attrs,
            orig_storage_alias_id=self.storage_ids[st_k_o],
            orig_base_group_id=self.base_ids[b_key_o],
            orig_stride=tuple(obj.stride()),
            orig_offset=int(obj.storage_offset()),
            orig_element_size=max(1, int(obj.element_size())),
            orig_is_view=bool(obj._base is not None),
            orig_is_conj=bool(obj.is_conj()),
            orig_is_neg=bool(obj.is_neg()),
            orig_is_parameter=bool(type(obj) is nn.Parameter),
            orig_requires_grad=bool(obj.requires_grad),
            orig_grad=grad_f,
            orig_input_obj_id=("t", in_t_obj) if in_t_obj is not None else None,
            orig_input_st_id=("t", in_st_entry[0]) if in_st_entry is not None else None,
            orig_input_base_id=("t", in_t_base) if in_t_base is not None else None,
            orig_input_st_anchor_offset=in_st_entry[1] if in_st_entry is not None else None,
            post_input_alias=post_t_alias,
        )
        iv_ft = _storage_byte_interval(obj)
        if iv_ft is not None:
            self.physical.append((res_t, iv_ft[0], iv_ft[1], iv_ft[2]))
        return res_t

    def _container(
        self, obj: Any, oid: int, in_mut_oid: Any, post_mut_alias: Any
    ) -> _FrozenContainer | _FrozenCycle:
        if isinstance(obj, tuple):
            kind: str = "tuple"
        elif isinstance(obj, list):
            kind = "list"
        elif isinstance(obj, collections.deque):
            kind = "deque"
        elif isinstance(obj, dict):
            kind = "dict"
        else:
            kind = "set"
        if oid in self.active:
            return _FrozenCycle(kind, self.active[oid])
        self.active[oid] = len(self.active)
        try:
            attributes: tuple[tuple[str, Any], ...] = self._attributes(obj, kind == "dict")
            fields: tuple[Any, ...] | None = None
            factory: Any = None
            items: Any
            if kind == "dict":
                pairs: list[tuple[Any, Any]] = list(_static_dict_items(obj))
                flags: tuple[bool, ...] = tuple(_contains_tensor(k) for k, _ in pairs)
                if any(flags):
                    kind, fields = "tensor_key_dict", flags
                elif isinstance(obj, collections.OrderedDict):
                    kind = "ordered_dict"
                items = [
                    (self.visit(k) if contains else _typed_key(k), self.visit(v))
                    for contains, (k, v) in zip(flags, pairs)
                ]
                if isinstance(obj, collections.defaultdict):
                    factory = obj.default_factory
            elif kind == "set":
                values: list[Any] = list(_static_seq_iter(obj))
                if not isinstance(obj, set):
                    kind = "frozenset"
                if any(_contains_tensor(v) for v in values):
                    kind = f"tensor_{kind}"
                    items = [self.visit(v) for v in values]
                else:
                    items = [_typed_key(v) for v in values]
            elif kind == "tuple":
                fields = _static_namedtuple_fields(type(obj))
                if fields is not None:
                    kind = "namedtuple"
                items = tuple(self.visit(v) for v in _static_seq_iter(obj))
            else:
                items = [self.visit(v) for v in _static_seq_iter(obj)]
                if kind == "deque":
                    fields = (_static_deque_maxlen(obj),)
            return _FrozenContainer(
                type(obj),
                kind,
                items,
                fields=fields,
                default_factory=factory,
                custom_attrs=attributes,
                orig_input_obj_id=in_mut_oid,
                post_input_alias=post_mut_alias,
            )
        finally:
            self.active.pop(oid, None)

    def _bytearray(
        self, obj: bytearray, oid: int, in_mut_oid: Any, post_mut_alias: Any
    ) -> _FrozenBytearray | _FrozenCycle:
        if type(obj) is bytearray:
            res_ba = _FrozenBytearray(obj, orig_input_obj_id=in_mut_oid, post_input_alias=post_mut_alias)
        else:
            if oid in self.active:
                return _FrozenCycle(type(obj).__qualname__, self.active[oid])
            extra_ba: tuple[tuple[str, Any], ...] = ()
            self.active[oid] = len(self.active)
            try:
                if _object_has_custom_instance_attrs_or_slots(obj):
                    extra_ba = tuple(
                        (str(ak), self.visit(av))
                        for ak, av in sorted(
                            _iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0])
                        )
                    )
            finally:
                self.active.pop(oid, None)
            has_ceq_ba = type(obj).__eq__ is not bytearray.__eq__
            has_t_ba = bool(_collect_all_reachable_tensors(obj))
            if has_ceq_ba and (not has_t_ba):
                try:
                    vc_ba = copy.deepcopy(obj)
                except Exception:
                    vc_ba = None
                res_ba = _FrozenBytearray(
                    obj,
                    orig_input_obj_id=in_mut_oid,
                    cls=type(obj),
                    custom_attrs=extra_ba,
                    has_custom_eq=True,
                    val_copy=vc_ba,
                    unverified_custom_eq=(vc_ba is None),
                    post_input_alias=post_mut_alias,
                )
            else:
                res_ba = _FrozenBytearray(
                    obj,
                    orig_input_obj_id=in_mut_oid,
                    cls=type(obj),
                    custom_attrs=extra_ba,
                    has_custom_eq=has_ceq_ba,
                    val_copy=None,
                    unverified_custom_eq=has_ceq_ba,
                    post_input_alias=post_mut_alias,
                )
        return res_ba

    def _numpy(self, obj: Any, oid: int, in_mut_oid: Any, post_mut_alias: Any, np_mod: Any) -> Any:
        if isinstance(obj, np_mod.ndarray) and type(obj) is not np_mod.ndarray:
            if oid in self.active:
                return _FrozenCycle(type(obj).__qualname__, self.active[oid])
            self.active[oid] = len(self.active)
            try:
                base_arr_view = np_mod.ndarray.view(obj, np_mod.ndarray)
                st_k_np, base_k_np, rel_off_np, item_sz_np = _numpy_storage_and_offset(obj, oid)
                if st_k_np not in self.storage_ids:
                    self.storage_ids[st_k_np] = len(self.storage_ids)
                if base_k_np not in self.base_ids:
                    self.base_ids[base_k_np] = len(self.base_ids)
                is_t_backed = isinstance(base_k_np, tuple) and len(base_k_np) == 2 and base_k_np[0] == "tensor_base"
                if self.before:
                    if is_t_backed:
                        in_np_st = self.before["tensor_st"].get(st_k_np)
                        in_np_base = self.before["tensor_base"].get(base_k_np[1])
                        in_st_id = ("t", in_np_st[0]) if in_np_st is not None else None
                        in_base_id = ("t", in_np_base) if in_np_base is not None else None
                    else:
                        in_np_st = self.before["np_st"].get(st_k_np)
                        in_np_base = self.before["np_base"].get(base_k_np)
                        in_st_id = ("n", in_np_st[0]) if in_np_st is not None else None
                        in_base_id = ("n", in_np_base) if in_np_base is not None else None
                else:
                    in_np_st = None
                    in_st_id = None
                    in_base_id = None
                post_sub_nd_alias: Any = None
                if self.after:
                    if is_t_backed:
                        p_np_st = self.after["tensor_st"].get(st_k_np)
                        p_np_b = self.after["tensor_base"].get(base_k_np[1])
                        p_st_i = ("t", p_np_st[0]) if p_np_st is not None else None
                        p_b_i = ("t", p_np_b) if p_np_b is not None else None
                    else:
                        p_np_st = self.after["np_st"].get(st_k_np)
                        p_np_b = self.after["np_base"].get(base_k_np)
                        p_st_i = ("n", p_np_st[0]) if p_np_st is not None else None
                        p_b_i = ("n", p_np_b) if p_np_b is not None else None
                    if p_st_i is not None or p_b_i is not None:
                        post_sub_nd_alias = (None, p_st_i, p_b_i, p_np_st[1] if p_np_st is not None else None)
                nd_clone = _clone_ndarray_preserve_layout(
                    base_arr_view, allow_broadcast_fallback=True, _base_memo=self.array_bases
                )
                frozen_sub_nd = _FrozenNdarray(
                    nd_clone,
                    orig_storage_alias_id=self.storage_ids[st_k_np],
                    orig_base_group_id=self.base_ids[base_k_np],
                    orig_strides=tuple(int(s) for s in obj.strides),
                    orig_itemsize=item_sz_np,
                    orig_rel_byte_offset=rel_off_np,
                    orig_is_view=bool(obj.base is not None),
                    orig_writeable=bool(obj.flags.writeable),
                    orig_aligned=bool(obj.flags.aligned),
                    orig_input_obj_id=None,
                    orig_input_st_id=in_st_id,
                    orig_input_base_id=in_base_id,
                    orig_input_st_anchor_offset=in_np_st[1] if in_np_st is not None else None,
                    post_input_alias=post_sub_nd_alias,
                )
                for _dev_n, _s_n, _e_n, _ in _numpy_byte_intervals(obj):
                    self.physical.append((frozen_sub_nd, _dev_n, _s_n, _e_n))
                is_ma = isinstance(obj, np_mod.ma.MaskedArray)
                if is_ma:
                    raw_d = np_mod.asarray(obj.data)
                    data_arr = (
                        _clone_ndarray_preserve_layout(
                            raw_d, allow_broadcast_fallback=True, _base_memo=self.array_bases
                        )
                        if (type(raw_d) is np_mod.ndarray and not raw_d.dtype.hasobject)
                        else raw_d.copy()
                    )
                    raw_m_direct = obj.mask
                    if raw_m_direct is np_mod.ma.nomask:
                        mask_arr = np_mod.broadcast_to(np_mod.array(False, dtype=bool), data_arr.shape)
                    elif type(raw_m_direct) is np_mod.ndarray and not raw_m_direct.dtype.hasobject:
                        mask_arr = _clone_ndarray_preserve_layout(
                            raw_m_direct, allow_broadcast_fallback=True, _base_memo=self.array_bases
                        )
                    else:
                        raw_mask = np_mod.ma.getmaskarray(obj)
                        mask_arr = np_mod.array(
                            raw_mask,
                            dtype=raw_mask.dtype if getattr(raw_mask.dtype, "names", None) else bool,
                            copy=True,
                        )
                    fv_frozen = self.visit(obj.fill_value)
                    hm_b = bool(getattr(obj, "hardmask", False))
                    oi_raw = getattr(obj, "_optinfo", None)
                    oi_frozen = self.visit(oi_raw)
                    extra_attrs = tuple(
                        (str(ak), self.visit(av))
                        for ak, av in sorted(
                            _iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0])
                        )
                        if str(ak) not in _MASKED_ARRAY_INTERNAL_ATTRS
                    )
                    unv_eq = type(obj).__eq__ is not np_mod.ma.MaskedArray.__eq__
                    res_nps = _FrozenNdarraySubclass(
                        type(obj),
                        True,
                        data_arr,
                        mask=mask_arr,
                        fill_value=fv_frozen,
                        hardmask=hm_b,
                        optinfo=oi_frozen,
                        custom_attrs=extra_attrs,
                        unverified_custom_eq=unv_eq,
                        orig_input_obj_id=in_mut_oid,
                        frozen_nd=frozen_sub_nd,
                        post_input_alias=post_mut_alias,
                    )
                else:
                    extra_attrs = tuple(
                        (str(ak), self.visit(av))
                        for ak, av in sorted(
                            _iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0])
                        )
                    )
                    unv_eq = type(obj).__eq__ is not np_mod.ndarray.__eq__
                    res_nps = _FrozenNdarraySubclass(
                        type(obj),
                        False,
                        nd_clone,
                        custom_attrs=extra_attrs,
                        unverified_custom_eq=unv_eq,
                        orig_input_obj_id=in_mut_oid,
                        frozen_nd=frozen_sub_nd,
                        post_input_alias=post_mut_alias,
                    )
            finally:
                self.active.pop(oid, None)
            return res_nps
        if type(obj) is np_mod.ndarray:
            st_k_np, base_k_np, rel_off_np, item_sz_np = _numpy_storage_and_offset(obj, oid)
            if st_k_np not in self.storage_ids:
                self.storage_ids[st_k_np] = len(self.storage_ids)
            if base_k_np not in self.base_ids:
                self.base_ids[base_k_np] = len(self.base_ids)
            is_t_backed = isinstance(base_k_np, tuple) and len(base_k_np) == 2 and base_k_np[0] == "tensor_base"
            if self.before:
                if is_t_backed:
                    in_np_st = self.before["tensor_st"].get(st_k_np)
                    in_np_base = self.before["tensor_base"].get(base_k_np[1])
                    in_st_id = ("t", in_np_st[0]) if in_np_st is not None else None
                    in_base_id = ("t", in_np_base) if in_np_base is not None else None
                else:
                    in_np_st = self.before["np_st"].get(st_k_np)
                    in_np_base = self.before["np_base"].get(base_k_np)
                    in_st_id = ("n", in_np_st[0]) if in_np_st is not None else None
                    in_base_id = ("n", in_np_base) if in_np_base is not None else None
                in_np_obj = self.before["np_obj"].get(oid)
                in_obj_id = ("n", in_np_obj) if in_np_obj is not None else None
            else:
                in_np_st = None
                in_st_id = None
                in_base_id = None
                in_obj_id = None
            post_nd_alias: Any = None
            if self.after:
                if is_t_backed:
                    p_np_st = self.after["tensor_st"].get(st_k_np)
                    p_np_b = self.after["tensor_base"].get(base_k_np[1])
                    p_st_i = ("t", p_np_st[0]) if p_np_st is not None else None
                    p_b_i = ("t", p_np_b) if p_np_b is not None else None
                else:
                    p_np_st = self.after["np_st"].get(st_k_np)
                    p_np_b = self.after["np_base"].get(base_k_np)
                    p_st_i = ("n", p_np_st[0]) if p_np_st is not None else None
                    p_b_i = ("n", p_np_b) if p_np_b is not None else None
                p_np_o = self.after["np_obj"].get(oid)
                p_o_i = ("n", p_np_o) if p_np_o is not None else None
                if p_o_i is not None or p_st_i is not None or p_b_i is not None:
                    post_nd_alias = (p_o_i, p_st_i, p_b_i, p_np_st[1] if p_np_st is not None else None)
            arr_copy = _clone_ndarray_preserve_layout(
                obj, allow_broadcast_fallback=True, _base_memo=self.array_bases
            )
            res_nd = _FrozenNdarray(
                arr_copy,
                orig_storage_alias_id=self.storage_ids[st_k_np],
                orig_base_group_id=self.base_ids[base_k_np],
                orig_strides=tuple(int(s) for s in obj.strides),
                orig_itemsize=item_sz_np,
                orig_rel_byte_offset=rel_off_np,
                orig_is_view=bool(obj.base is not None),
                orig_writeable=bool(obj.flags.writeable),
                orig_aligned=bool(obj.flags.aligned),
                orig_input_obj_id=in_obj_id,
                orig_input_st_id=in_st_id,
                orig_input_base_id=in_base_id,
                orig_input_st_anchor_offset=in_np_st[1] if in_np_st is not None else None,
                post_input_alias=post_nd_alias,
            )
            for _dev_n, _s_n, _e_n, _ in _numpy_byte_intervals(obj):
                self.physical.append((res_nd, _dev_n, _s_n, _e_n))
            return res_nd
        if not _is_exact_np_scalar(obj, np_mod):
            if oid in self.active:
                return _FrozenCycle(type(obj).__qualname__, self.active[oid])
            self.active[oid] = len(self.active)
            try:
                attrs_np_sc = tuple(
                    (str(ak), self.visit(av))
                    for ak, av in sorted(
                        _iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0])
                    )
                )
            finally:
                self.active.pop(oid, None)
            b_type_np = getattr(obj.dtype, "type", None) or np_mod.dtype(obj.dtype.str).type
            b_val_np = b_type_np(obj)
            has_ceq_np = type(obj).__eq__ is not b_type_np.__eq__
            has_t_np = bool(_collect_all_reachable_tensors(obj))
            if has_ceq_np and has_t_np:
                res_np = _FrozenScalarSubclass(
                    type(obj),
                    "np_scalar",
                    b_val_np,
                    attrs_np_sc,
                    True,
                    None,
                    unverified_custom_eq=True,
                    post_input_alias=post_mut_alias,
                )
            elif has_ceq_np:
                try:
                    vc_np = copy.deepcopy(obj)
                except Exception:
                    vc_np = None
                res_np = _FrozenScalarSubclass(
                    type(obj),
                    "np_scalar",
                    b_val_np,
                    attrs_np_sc,
                    True,
                    vc_np,
                    unverified_custom_eq=(vc_np is None),
                    post_input_alias=post_mut_alias,
                )
            else:
                res_np = _FrozenScalarSubclass(
                    type(obj),
                    "np_scalar",
                    b_val_np,
                    attrs_np_sc,
                    False,
                    None,
                    unverified_custom_eq=False,
                    post_input_alias=post_mut_alias,
                )
            return res_np
        res_np = copy.deepcopy(obj)
        return res_np

    def _scalar(self, obj: Any, oid: int, post_mut_alias: Any) -> _FrozenScalarSubclass | _FrozenCycle:
        if oid in self.active:
            return _FrozenCycle(type(obj).__qualname__, self.active[oid])
        self.active[oid] = len(self.active)
        try:
            attrs_sc = tuple(
                (str(ak), self.visit(av))
                for ak, av in sorted(
                    _iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0])
                )
            )
        finally:
            self.active.pop(oid, None)
        b_kind, b_type, b_val = _extract_scalar_subclass_base(obj)
        has_ceq_s = type(obj).__eq__ is not b_type.__eq__
        has_t_s = bool(_collect_all_reachable_tensors(obj))
        if has_ceq_s and has_t_s:
            res_sc = _FrozenScalarSubclass(
                type(obj),
                b_kind,
                b_val,
                attrs_sc,
                True,
                None,
                unverified_custom_eq=True,
                post_input_alias=post_mut_alias,
            )
        elif has_ceq_s:
            try:
                vc_s = copy.deepcopy(obj)
            except Exception:
                vc_s = None
            res_sc = _FrozenScalarSubclass(
                type(obj),
                b_kind,
                b_val,
                attrs_sc,
                True,
                vc_s,
                unverified_custom_eq=(vc_s is None),
                post_input_alias=post_mut_alias,
            )
        else:
            res_sc = _FrozenScalarSubclass(
                type(obj),
                b_kind,
                b_val,
                attrs_sc,
                False,
                None,
                unverified_custom_eq=False,
                post_input_alias=post_mut_alias,
            )
        return res_sc

    def _other(self, obj: Any, oid: int, in_mut_oid: Any, post_mut_alias: Any) -> Any:
        if _has_inspectable_python_state(obj):
            has_ceq = type(obj).__eq__ is not object.__eq__
            has_tensors = bool(_collect_all_reachable_tensors(obj))
            if (not has_ceq) or has_tensors or (not _is_trusted_immutable_type(type(obj))):
                if oid in self.active:
                    return _FrozenCycle(type(obj).__qualname__, self.active[oid])
                self.active[oid] = len(self.active)
                try:
                    attrs_f = tuple(
                        (str(ak), self.visit(av))
                        for ak, av in sorted(
                            _iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0])
                        )
                    )
                finally:
                    self.active.pop(oid, None)
                if has_ceq and has_tensors:
                    # Fail closed: custom `__eq__` with reachable tensors cannot be safely bypassed or evaluated against tolerance comparison.
                    res_co = _FrozenCustomObj(
                        type(obj),
                        True,
                        attrs_f,
                        None,
                        unverified_custom_eq=True,
                        orig_input_obj_id=in_mut_oid,
                        post_input_alias=post_mut_alias,
                    )
                elif has_ceq:
                    v_copy = None
                    try:
                        v_copy = copy.deepcopy(obj)
                    except Exception:
                        v_copy = None
                    res_co = _FrozenCustomObj(
                        type(obj),
                        True,
                        attrs_f,
                        v_copy,
                        unverified_custom_eq=(v_copy is None),
                        orig_input_obj_id=in_mut_oid,
                        post_input_alias=post_mut_alias,
                    )
                else:
                    res_co = _FrozenCustomObj(
                        type(obj),
                        False,
                        attrs_f,
                        None,
                        unverified_custom_eq=False,
                        orig_input_obj_id=in_mut_oid,
                        post_input_alias=post_mut_alias,
                    )
                return res_co
        res_other = copy.deepcopy(obj)
        return res_other


def _freeze_to_cpu(
    obj: Any,
    _active: dict[int, int] | None = None,
    _memo: _FreezeMemo | None = None,
    _st_ids: dict[tuple[Any, ...], int] | None = None,
    _base_ids: dict[Any, int] | None = None,
    _in_origins: dict[str, Any] | None = None,
    _np_base_memo: dict[int, Any] | None = None,
    _post_in_origins: dict[str, Any] | None = None,
) -> Any:
    """Immediately snapshot output/input-side-effect tree onto CPU in O(nodes) preserving per-leaf devices, storage/base alias IDs, pre/post input origins, ndarray/container/scalar subclasses, and recursive key types."""
    is_root_call = _active is None and _memo is None and _st_ids is None and _base_ids is None
    active = _active if _active is not None else {}
    memo = _memo if _memo is not None else {}
    st_ids = _st_ids if _st_ids is not None else {}
    base_ids = _base_ids if _base_ids is not None else {}
    np_base_memo = _np_base_memo if _np_base_memo is not None else {}
    phys_recs: list[tuple[Any, str, int, int]] = memo.setdefault("_phys_recs", [])
    capture: _Capture = _Capture(
        active, memo, st_ids, base_ids, _in_origins, _post_in_origins, np_base_memo, phys_recs
    )
    result: Any = capture.visit(obj)
    if is_root_call:
        _unify_phys_recs(phys_recs)
    return result
