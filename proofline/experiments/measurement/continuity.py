"""Match input object and storage identities before and after a call."""

from __future__ import annotations

import collections
import hashlib
import json
import sys
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from proofline.experiments.measurement.copy_policy import (
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
    _is_strictly_immutable,
)
from proofline.experiments.measurement.freeze import (
    _freeze_to_cpu,
    _FreezeMemo,
)
from proofline.experiments.measurement.inspection import (
    _iter_instance_attr_items,
    _object_has_custom_instance_attrs_or_slots,
    _static_deque_maxlen,
    _static_dict_items,
    _static_namedtuple_fields,
    _static_seq_iter,
)
from proofline.experiments.measurement.mutation import (
    _input_mutated,
    _tensor_snapshot_mutated,
)
from proofline.experiments.measurement.reachability import (
    _collect_all_reachable_ndarrays,
)
from proofline.experiments.measurement.snapshots import (
    _ndarray_content_sha256,
    _storage_raw_sha256,
)
from proofline.experiments.measurement.storage import (
    _storage_identity_key,
)
from proofline.experiments.measurement.workload import (
    _factory_signature,
)


def _collect_before_identity_maps(
    before_snap: dict[str, Any],
    *,
    _is_root: bool = True,
    _obj_map: dict[int, int] | None = None,
    _st_map: dict[tuple[Any, ...], int] | None = None,
    _orig_tensors: dict[int, tuple[dict[str, Any], torch.Tensor]] | None = None,
    _orig_mutables: dict[int, tuple[dict[str, Any], Any]] | None = None,
) -> tuple[
    dict[int, int],
    dict[tuple[Any, ...], int],
    dict[int, tuple[dict[str, Any], torch.Tensor]],
    dict[int, tuple[dict[str, Any], Any]],
]:
    """Extract before-call object/storage identity tables plus ALL live original tensor AND mutable container/leaf refs from a snapshot (supports deque/set/alias_ref & tensor/container custom_attrs)."""
    obj_map = _obj_map if _obj_map is not None else {}
    st_map = _st_map if _st_map is not None else {}
    orig_tensors = _orig_tensors if _orig_tensors is not None else {}
    orig_mutables = _orig_mutables if _orig_mutables is not None else {}
    kind = before_snap["_t"]
    if kind in ("alias_ref", "tensor_cycle"):
        return obj_map, st_map, orig_tensors, orig_mutables
    if not (_is_root and kind == "tuple"):
        obj_map.setdefault(before_snap["real_obj_id"], before_snap["alias_id"])
    if kind == "tensor":
        st_map.setdefault(before_snap["real_storage_key"], before_snap["storage_alias_id"])
        orig_tensors.setdefault(before_snap["alias_id"], (before_snap, before_snap["_obj_ref"]))
        for _, ca_s in before_snap.get("custom_attrs") or ():
            _collect_before_identity_maps(
                ca_s,
                _is_root=False,
                _obj_map=obj_map,
                _st_map=st_map,
                _orig_tensors=orig_tensors,
                _orig_mutables=orig_mutables,
            )
    elif kind in ("tuple", "frozenset"):
        if before_snap.get("custom_attrs"):
            orig_mutables.setdefault(before_snap["alias_id"], (before_snap, before_snap["_obj_ref"]))
        for it in before_snap["items"]:
            _collect_before_identity_maps(
                it,
                _is_root=False,
                _obj_map=obj_map,
                _st_map=st_map,
                _orig_tensors=orig_tensors,
                _orig_mutables=orig_mutables,
            )
        for _, ca_s in before_snap.get("custom_attrs") or ():
            _collect_before_identity_maps(
                ca_s,
                _is_root=False,
                _obj_map=obj_map,
                _st_map=st_map,
                _orig_tensors=orig_tensors,
                _orig_mutables=orig_mutables,
            )
    elif kind in ("list", "deque", "set"):
        orig_mutables.setdefault(before_snap["alias_id"], (before_snap, before_snap["_obj_ref"]))
        for it in before_snap["items"]:
            _collect_before_identity_maps(
                it,
                _is_root=False,
                _obj_map=obj_map,
                _st_map=st_map,
                _orig_tensors=orig_tensors,
                _orig_mutables=orig_mutables,
            )
        for _, ca_s in before_snap.get("custom_attrs") or ():
            _collect_before_identity_maps(
                ca_s,
                _is_root=False,
                _obj_map=obj_map,
                _st_map=st_map,
                _orig_tensors=orig_tensors,
                _orig_mutables=orig_mutables,
            )
    elif kind == "dict":
        orig_mutables.setdefault(before_snap["alias_id"], (before_snap, before_snap["_obj_ref"]))
        for ks, vs in before_snap["items"]:
            _collect_before_identity_maps(
                ks,
                _is_root=False,
                _obj_map=obj_map,
                _st_map=st_map,
                _orig_tensors=orig_tensors,
                _orig_mutables=orig_mutables,
            )
            _collect_before_identity_maps(
                vs,
                _is_root=False,
                _obj_map=obj_map,
                _st_map=st_map,
                _orig_tensors=orig_tensors,
                _orig_mutables=orig_mutables,
            )
        for _, ca_s in before_snap.get("custom_attrs") or ():
            _collect_before_identity_maps(
                ca_s,
                _is_root=False,
                _obj_map=obj_map,
                _st_map=st_map,
                _orig_tensors=orig_tensors,
                _orig_mutables=orig_mutables,
            )
    elif kind == "other":
        ref_o = before_snap.get("_obj_ref")
        if ref_o is not None and not _is_strictly_immutable(ref_o):
            orig_mutables.setdefault(before_snap["alias_id"], (before_snap, ref_o))
        for sub_snap in before_snap.get("sub_mut_snaps") or ():
            s_ref = sub_snap.get("_obj_ref")
            if s_ref is not None:
                orig_mutables.setdefault(sub_snap["alias_id"], (sub_snap, s_ref))
        for sa_row in before_snap.get("sub_aliases") or ():
            if len(sa_row) >= 2:
                obj_map.setdefault(sa_row[-1], sa_row[-2])
    return obj_map, st_map, orig_tensors, orig_mutables


@dataclass(slots=True)
class _StorageRecord:
    """One backing allocation with every observed dtype's size in bytes."""

    raw: torch.UntypedStorage
    key: tuple[Any, ...]
    element_bytes: dict[torch.dtype, int] = field(default_factory=dict)


def _post_call_input_continuity_bundle(
    before_snap: dict[str, Any],
    after_obj: Any,
    dtype_canon: str,
) -> tuple[dict[str, Any], Any]:
    """Build O(nodes) canonical before->after identity continuity signature AND frozen post-call tree + full post-call mutated storage views (including hidden storage slices, hidden `_base` live metadata, deque/set/frozenset, ALL caller-held original tensors AND popped mutable containers/leaves + tensor/container custom attrs)."""
    before_obj_map, before_st_map, orig_tensors, orig_mutables = _collect_before_identity_maps(before_snap)
    before_st_info: dict[tuple[Any, ...], tuple[int, str]] = {}
    before_st_recs: dict[int, _StorageRecord] = {}
    for b_snap_t, _ in orig_tensors.values():
        rk = b_snap_t.get("real_storage_key")
        if rk is not None and "storage_nbytes" in b_snap_t and "storage_sha256" in b_snap_t:
            before_st_info.setdefault(rk, (int(b_snap_t["storage_nbytes"]), str(b_snap_t["storage_sha256"])))
        if rk is not None and rk in before_st_map and b_snap_t.get("_storage_ref") is not None:
            sid_b = before_st_map[rk]
            srec_b = before_st_recs.get(sid_b)
            if srec_b is None:
                srec_b = _StorageRecord(b_snap_t["_storage_ref"], rk)
                before_st_recs[sid_b] = srec_b
            dt_b = b_snap_t.get("dtype")
            if isinstance(dt_b, torch.dtype):
                srec_b.element_bytes[dt_b] = max(1, int(torch.empty(0, dtype=dt_b).element_size()))
    new_obj_ids: dict[int, int] = {}
    new_st_ids: dict[tuple[Any, ...], int] = {}
    seen_storages: dict[tuple[Any, ...], _StorageRecord] = {}
    active: set[int] = set()
    walked: set[int] = set()

    def _obj_origin(x: Any, is_root: bool) -> list[Any]:
        if is_root and isinstance(x, tuple):
            return ["root", 0]
        oid = id(x)
        if oid in before_obj_map:
            return ["retained", before_obj_map[oid]]
        if oid not in new_obj_ids:
            new_obj_ids[oid] = len(new_obj_ids)
        return ["new", new_obj_ids[oid]]

    def _st_origin(t: torch.Tensor) -> list[Any]:
        st_k = _storage_identity_key(t)
        if st_k is None:
            return ["meta", id(t)]
        if st_k in before_st_map:
            so = ["retained", before_st_map[st_k]]
        else:
            if st_k not in new_st_ids:
                new_st_ids[st_k] = len(new_st_ids)
            so = ["new", new_st_ids[st_k]]
        so_key = tuple(so)
        srec = seen_storages.get(so_key)
        if srec is None:
            srec = _StorageRecord(t.untyped_storage(), st_k)
            seen_storages[so_key] = srec
        srec.element_bytes[t.dtype] = max(1, int(t.element_size()))
        return so

    def _tensor_custom_attrs_sig(t: torch.Tensor) -> list[list[Any]]:
        if not _object_has_custom_instance_attrs_or_slots(t):
            return []
        return [
            [str(ak), _walk(av, False)]
            for ak, av in sorted(_iter_instance_attr_items(t, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        ]

    def _hidden_base_cont_sig(t: torch.Tensor) -> dict[str, Any] | None:
        ob = t._base
        if ob is None:
            return None
        return {
            "shape": list(ob.shape),
            "dtype": dtype_canon if ob.is_floating_point() else str(ob.dtype),
            "stride": list(ob.stride()),
            "offset": int(ob.storage_offset()),
            "is_conj": bool(ob.is_conj()),
            "is_neg": bool(ob.is_neg()),
            "is_parameter": bool(type(ob) is nn.Parameter),
            "requires_grad": bool(ob.requires_grad),
            "has_grad": bool(ob.grad is not None),
            "grad": _walk(ob.grad, False) if ob.grad is not None else None,
            "storage_origin": _st_origin(ob),
            "custom_attrs": _tensor_custom_attrs_sig(ob),
        }

    def _container_custom_attrs_sig(c: Any) -> list[list[Any]]:
        is_exact = (
            (type(c) in _EXACT_STD_DICT_CONTAINERS)
            if isinstance(c, dict)
            else (type(c) in _EXACT_STD_SEQ_CONTAINERS)
        )
        if is_exact or not _object_has_custom_instance_attrs_or_slots(c):
            return []
        return [
            [str(ak), _walk(av, False)]
            for ak, av in sorted(_iter_instance_attr_items(c, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        ]

    def _walk(x: Any, is_root: bool) -> Any:
        if torch.is_tensor(x):
            oid = id(x)
            if oid in active:
                return {"t": "cycle_tensor", "obj_origin": _obj_origin(x, False)}
            if oid in walked:
                return {"t": "alias_ref", "obj_origin": _obj_origin(x, False)}
            active.add(oid)
            try:
                dt_norm = dtype_canon if x.is_floating_point() else str(x.dtype)
                eb_x = max(1, int(x.element_size()))
                nb_x = int(x.untyped_storage().nbytes())
                res_t = {
                    "t": "tensor",
                    "shape": list(x.shape),
                    "dtype": dt_norm,
                    "stride": list(x.stride()),
                    "offset": int(x.storage_offset()),
                    "storage_cap": (nb_x // eb_x) if x.is_floating_point() else [nb_x // eb_x, nb_x % eb_x],
                    "is_conj": bool(x.is_conj()),
                    "is_neg": bool(x.is_neg()),
                    "is_parameter": bool(type(x) is nn.Parameter),
                    "requires_grad": bool(x.requires_grad),
                    "has_grad": bool(x.grad is not None),
                    "grad": _walk(x.grad, False) if x.grad is not None else None,
                    "base_meta": _hidden_base_cont_sig(x),
                    "custom_attrs": _tensor_custom_attrs_sig(x),
                    "obj_origin": _obj_origin(x, False),
                    "storage_origin": _st_origin(x),
                }
            finally:
                active.discard(oid)
            walked.add(oid)
            return res_t
        if isinstance(x, (tuple, list, collections.deque, set, frozenset, dict)):
            oid = id(x)
            if oid in active:
                return {"t": "cycle", "obj_origin": _obj_origin(x, is_root)}
            if not is_root and oid in walked:
                return {"t": "alias_ref", "obj_origin": _obj_origin(x, False)}
            active.add(oid)
            try:
                if isinstance(x, tuple):
                    nt_f = _static_namedtuple_fields(type(x))
                    out_c: dict[str, Any] = {
                        "t": "namedtuple" if nt_f is not None else "tuple",
                        "cls": type(x).__qualname__,
                        "fields": list(nt_f) if nt_f is not None else [],
                        "obj_origin": _obj_origin(x, is_root),
                        "items": [_walk(v, False) for v in _static_seq_iter(x)],
                    }
                    ca = _container_custom_attrs_sig(x)
                    if ca:
                        out_c["custom_attrs"] = ca
                    if not is_root:
                        walked.add(oid)
                    return out_c
                if isinstance(x, list):
                    out_c = {
                        "t": "list",
                        "cls": type(x).__qualname__,
                        "obj_origin": _obj_origin(x, False),
                        "items": [_walk(v, False) for v in _static_seq_iter(x)],
                    }
                    ca = _container_custom_attrs_sig(x)
                    if ca:
                        out_c["custom_attrs"] = ca
                    walked.add(oid)
                    return out_c
                if isinstance(x, collections.deque):
                    out_c = {
                        "t": "deque",
                        "cls": type(x).__qualname__,
                        "maxlen": _static_deque_maxlen(x),
                        "obj_origin": _obj_origin(x, False),
                        "items": [_walk(v, False) for v in _static_seq_iter(x)],
                    }
                    ca = _container_custom_attrs_sig(x)
                    if ca:
                        out_c["custom_attrs"] = ca
                    walked.add(oid)
                    return out_c
                if isinstance(x, (set, frozenset)):
                    s_items = [_walk(v, False) for v in _static_seq_iter(x)]
                    s_items.sort(key=lambda it_s: json.dumps(it_s, sort_keys=True))
                    out_c = {
                        "t": "set" if isinstance(x, set) else "frozenset",
                        "cls": type(x).__qualname__,
                        "obj_origin": _obj_origin(x, False),
                        "items": s_items,
                    }
                    ca = _container_custom_attrs_sig(x)
                    if ca:
                        out_c["custom_attrs"] = ca
                    walked.add(oid)
                    return out_c
                out_d: dict[str, Any] = {
                    "t": "dict",
                    "cls": type(x).__qualname__,
                    "obj_origin": _obj_origin(x, False),
                }
                if isinstance(x, collections.defaultdict):
                    out_d["default_factory"] = _factory_signature(x.default_factory)
                out_d["items"] = [[_walk(k, False), _walk(v, False)] for k, v in _static_dict_items(x)]
                ca = _container_custom_attrs_sig(x)
                if ca:
                    out_d["custom_attrs"] = ca
                walked.add(oid)
                return out_d
            finally:
                active.discard(oid)
        if type(x) in (bool, int, str) or x is None:
            return {"t": type(x).__name__, "v": x}
        if type(x) is bytes:
            return {"t": "bytes", "v": x.hex()}
        if type(x) is bytearray:
            return {
                "t": "bytearray",
                "sha256": hashlib.sha256(bytes(x)).hexdigest(),
                "obj_origin": _obj_origin(x, False),
            }
        if type(x) is float:
            return {"t": "float", "v": repr(x)}
        if type(x) is complex:
            return {"t": "complex", "v": [repr(x.real), repr(x.imag)]}
        if type(x) in (torch.dtype, torch.device, torch.layout, torch.memory_format):
            return {"t": f"torch_{type(x).__name__}", "v": str(x)}
        np_mod_w = sys.modules.get("numpy")
        if np_mod_w is not None and type(x) is np_mod_w.ndarray:
            nd_base = None
            if x.base is not None and type(x.base) is np_mod_w.ndarray:
                oid_nd = id(x)
                active.add(oid_nd)
                try:
                    nd_base = _walk(x.base, False)
                finally:
                    active.discard(oid_nd)
            return {
                "t": "ndarray",
                "shape": list(x.shape),
                "dtype": str(x.dtype),
                "strides": [int(s) for s in x.strides],
                "writeable": bool(x.flags.writeable),
                "aligned": bool(x.flags.aligned),
                "c_contiguous": bool(x.flags.c_contiguous),
                "f_contiguous": bool(x.flags.f_contiguous),
                "is_view": bool(x.base is not None),
                "raw_sha256": (
                    None if x.dtype.hasobject else ("" if x.size == 0 else _ndarray_content_sha256(x, np_mod_w))
                ),
                "base_meta": nd_base,
                "obj_origin": _obj_origin(x, False),
            }
        if np_mod_w is not None and isinstance(x, np_mod_w.void) and getattr(x.dtype, "names", None):
            return {
                "t": "np_void",
                "dtype": str(x.dtype),
                "fields": [[str(fn_v), _walk(x[fn_v], False)] for fn_v in x.dtype.names],
                "attrs": [
                    [str(ak), _walk(av, False)]
                    for ak, av in sorted(
                        _iter_instance_attr_items(x, skip_nn_internal=False), key=lambda kv: str(kv[0])
                    )
                ],
                "obj_origin": _obj_origin(x, False),
            }
        oid = id(x)
        if oid in active:
            return {"t": "cycle_other", "cls": type(x).__qualname__, "obj_origin": _obj_origin(x, False)}
        if oid in walked:
            return {"t": "alias_ref", "obj_origin": _obj_origin(x, False)}
        active.add(oid)
        try:
            attrs_w = [
                [str(ak), _walk(av, False)]
                for ak, av in sorted(
                    _iter_instance_attr_items(x, skip_nn_internal=False), key=lambda kv: str(kv[0])
                )
            ]
        finally:
            active.discard(oid)
        walked.add(oid)
        return {"t": type(x).__qualname__, "attrs": attrs_w, "obj_origin": _obj_origin(x, False)}

    post_tree_sig = _walk(after_obj, True)
    # Capture post-call state AND frozen values of EVERY caller-held original input tensor with unified DAG memo (O(N))
    freeze_active: dict[int, int] = {}
    freeze_memo: _FreezeMemo = {}
    freeze_st_ids: dict[tuple[Any, ...], int] = {}
    freeze_base_ids: dict[int, int] = {}
    orig_tensor_sigs: list[dict[str, Any]] = []
    orig_tensor_frozen: list[Any] = []
    checked_st_hashes_cont: dict[tuple[Any, ...], tuple[int, str]] = {}
    for aid in sorted(orig_tensors.keys()):
        b_snap_t, orig_t = orig_tensors[aid]
        eb_ot = max(1, int(orig_t.element_size()))
        nb_ot = int(orig_t.untyped_storage().nbytes())
        orig_tensor_sigs.append(
            {
                "before_alias_id": aid,
                "shape": list(orig_t.shape),
                "dtype": dtype_canon if orig_t.is_floating_point() else str(orig_t.dtype),
                "stride": list(orig_t.stride()),
                "offset": int(orig_t.storage_offset()),
                "storage_cap": (nb_ot // eb_ot) if orig_t.is_floating_point() else [nb_ot // eb_ot, nb_ot % eb_ot],
                "is_conj": bool(orig_t.is_conj()),
                "is_neg": bool(orig_t.is_neg()),
                "is_parameter": bool(type(orig_t) is nn.Parameter),
                "requires_grad": bool(orig_t.requires_grad),
                "has_grad": bool(orig_t.grad is not None),
                "grad": _walk(orig_t.grad, False) if orig_t.grad is not None else None,
                "base_meta": _hidden_base_cont_sig(orig_t),
                "custom_attrs": _tensor_custom_attrs_sig(orig_t),
                "storage_origin": _st_origin(orig_t),
                "mutated_vs_before": _tensor_snapshot_mutated(
                    b_snap_t, orig_t, check_real_identity=True, _checked_st_hashes=checked_st_hashes_cont
                ),
            }
        )
        orig_tensor_frozen.append(
            _freeze_to_cpu(orig_t, freeze_active, freeze_memo, freeze_st_ids, freeze_base_ids)
        )
        if orig_t.grad is not None:
            orig_tensor_frozen.append(
                _freeze_to_cpu(orig_t.grad, freeze_active, freeze_memo, freeze_st_ids, freeze_base_ids)
            )
        if orig_t._base is not None and orig_t._base.grad is not None:
            orig_tensor_frozen.append(
                _freeze_to_cpu(orig_t._base.grad, freeze_active, freeze_memo, freeze_st_ids, freeze_base_ids)
            )

    # Also capture post-call state AND frozen values of EVERY caller-held original mutable container/leaf (catches popped-then-mutated containers in O(N).)
    orig_mutable_sigs: list[dict[str, Any]] = []
    orig_mutable_frozen: list[Any] = []
    mut_verified_clean: set[tuple[int, int]] = set()
    mut_subtree_memo: dict[tuple[int, int], bool] = {}
    _full_post_clean = not _input_mutated(
        before_snap,
        after_obj,
        check_real_identity=True,
        _checked_st_hashes=checked_st_hashes_cont,
        _verified_clean_subtrees=mut_verified_clean,
        _subtree_result_memo=mut_subtree_memo,
    )
    if _full_post_clean:
        for _chk_bs, _chk_m in orig_mutables.values():
            mut_verified_clean.add((id(_chk_bs), id(_chk_m)))
    for aid in sorted(orig_mutables.keys()):
        b_snap_m, orig_m = orig_mutables[aid]
        is_m_mut = (
            False
            if (id(b_snap_m), id(orig_m)) in mut_verified_clean
            else _input_mutated(
                b_snap_m,
                orig_m,
                check_real_identity=True,
                _is_root=False,
                _checked_st_hashes=checked_st_hashes_cont,
                _verified_clean_subtrees=mut_verified_clean,
                _subtree_result_memo=mut_subtree_memo,
            )
        )
        if not is_m_mut:
            mut_verified_clean.add((id(b_snap_m), id(orig_m)))
        orig_mutable_sigs.append(
            {
                "before_alias_id": aid,
                "post_state": _walk(orig_m, False),
                "mutated_vs_before": is_m_mut,
            }
        )
        orig_mutable_frozen.append(
            _freeze_to_cpu(orig_m, freeze_active, freeze_memo, freeze_st_ids, freeze_base_ids)
        )

    # Capture FULL post-call storage content per unique `storage_origin` (INCLUDING original storages detached from tensors post-call).
    all_storage_recs: dict[tuple[Any, ...], tuple[_StorageRecord, bool]] = {}
    for so_key in sorted(seen_storages.keys()):
        if so_key[0] == "meta":
            continue
        all_storage_recs[so_key] = (seen_storages[so_key], False)
    for b_sid, b_srec in before_st_recs.items():
        d_key = ("retained", b_sid)
        if d_key not in all_storage_recs:
            all_storage_recs[d_key] = (b_srec, True)

    storage_sigs: list[dict[str, Any]] = []
    storage_frozen: list[Any] = []
    keep_full_v: list[torch.Tensor] = []
    for so_key in sorted(all_storage_recs.keys()):
        srec, is_detached = all_storage_recs[so_key]
        raw_st = srec.raw
        st_k = srec.key
        st_pair = checked_st_hashes_cont.get(st_k)
        if st_pair is None:
            st_pair = (int(raw_st.nbytes()), _storage_raw_sha256(raw_st))
            checked_st_hashes_cont[st_k] = st_pair
        nb_s, sha_s = st_pair
        b_st_pair = before_st_info.get(st_k) if so_key[0] == "retained" else None
        st_mutated = (
            (so_key[0] == "new") or (b_st_pair is None) or (nb_s != b_st_pair[0]) or (sha_s != b_st_pair[1])
        )
        if len(srec.element_bytes) == 1:
            dt_s, eb_s = next(iter(srec.element_bytes.items()))
            if nb_s % eb_s == 0:
                n_el_s = nb_s // eb_s
                storage_sigs.append(
                    {
                        "storage_origin": list(so_key),
                        "attachment": "detached" if is_detached else "attached",
                        "storage_mutated": bool(st_mutated),
                        "mode": "typed_full_storage",
                        "n_elem": int(n_el_s),
                        "dtype": dtype_canon if dt_s.is_floating_point else str(dt_s),
                        "raw_sha256": sha_s,
                    }
                )
                if st_mutated:
                    full_v = (
                        torch.empty(0, dtype=dt_s, device=raw_st.device).set_(raw_st, 0, (n_el_s,), (1,)).detach()
                    )
                    keep_full_v.append(full_v)
                    storage_frozen.append(
                        _freeze_to_cpu(full_v, freeze_active, freeze_memo, freeze_st_ids, freeze_base_ids)
                    )
                continue
        if not st_mutated:
            storage_sigs.append(
                {
                    "storage_origin": list(so_key),
                    "attachment": "detached" if is_detached else "attached",
                    "storage_mutated": False,
                    "mode": "unmutated_raw",
                }
            )
        else:
            storage_sigs.append(
                {
                    "storage_origin": list(so_key),
                    "attachment": "detached" if is_detached else "attached",
                    "storage_mutated": True,
                    "mode": "raw_bytes",
                    "nbytes": int(nb_s),
                    "raw_sha256": sha_s,
                }
            )

    continuity_sig = {
        "post_tree": post_tree_sig,
        "orig_tensors": orig_tensor_sigs,
        "orig_mutables": orig_mutable_sigs,
        "storages": storage_sigs,
    }
    nd_base_frozen: list[Any] = []
    nd_base_seen_ids: set[int] = set()
    for x_nd in _collect_all_reachable_ndarrays(
        (after_obj, [ot for _, ot in orig_tensors.values()], [om for _, om in orig_mutables.values()])
    ):
        b_cur = getattr(x_nd, "base", None)
        b_cyc: set[int] = {id(x_nd)}
        while b_cur is not None and id(b_cur) not in b_cyc:
            b_cyc.add(id(b_cur))
            if (
                type(b_cur) is np_mod_cont.ndarray
                if (np_mod_cont := sys.modules.get("numpy")) is not None
                else False
            ):
                if id(b_cur) not in nd_base_seen_ids:
                    nd_base_seen_ids.add(id(b_cur))
                    nd_base_frozen.append(
                        _freeze_to_cpu(b_cur, freeze_active, freeze_memo, freeze_st_ids, freeze_base_ids)
                    )
            b_cur = getattr(b_cur, "base", None)

    frozen_bundle = (
        _freeze_to_cpu(after_obj, freeze_active, freeze_memo, freeze_st_ids, freeze_base_ids),
        tuple(orig_tensor_frozen),
        tuple(orig_mutable_frozen),
        tuple(storage_frozen),
        tuple(nd_base_frozen),
    )
    freeze_memo.clear()
    freeze_active.clear()
    freeze_st_ids.clear()
    freeze_base_ids.clear()
    keep_full_v.clear()
    # Break nested-closure reference cycles holding live `UntypedStorage` / `Tensor` / mutable refs so compact refcount/weakref auditing frees immediately without waiting for cyclic GC.
    seen_storages.clear()
    orig_tensors.clear()
    orig_mutables.clear()
    before_obj_map.clear()
    before_st_map.clear()
    return continuity_sig, frozen_bundle
