"""Compact snapshots for mutation detection beyond the retained history budget."""

from __future__ import annotations

import collections
import copy
import sys
import weakref
from typing import Any

import torch
import torch.nn as nn

from proofline.experiments.measurement.comparison import (
    _other_attrs_equal,
)
from proofline.experiments.measurement.copy_policy import (
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
    _clone_ndarray_preserve_layout,
    _is_exact_immutable_scalar,
)
from proofline.experiments.measurement.inspection import (
    _has_inspectable_python_state,
    _iter_instance_attr_items,
    _object_has_custom_instance_attrs_or_slots,
    _static_deque_maxlen,
    _static_dict_items,
    _static_len,
    _static_namedtuple_fields,
    _static_seq_iter,
)
from proofline.experiments.measurement.reachability import (
    _collect_all_reachable_ndarrays,
)
from proofline.experiments.measurement.snapshots import (
    _collect_other_internal_aliases,
    _grad_compact_sig,
    _hidden_base_mutated,
    _hidden_base_tensor_mutated,
    _np_ndarray_compact_sig,
    _other_internal_aliases_match,
    _safe_tensor_version,
    _snapshot_hidden_base_meta,
    _snapshot_input_state,
    _snapshot_tensor_custom_attrs_compact,
    _storage_raw_sha256,
    _tensor_content_sha256,
)
from proofline.experiments.measurement.storage import (
    _CloneMemo,
    _contains_tensor,
    _snapshot_clone,
    _storage_identity_key,
    _storage_key_from_raw,
)
from proofline.experiments.policy import history_budget_bytes


def _snapshot_single_tensor_post(
    t: torch.Tensor,
    *,
    compact: bool,
    _dc_memo: dict[int, Any] | None = None,
    _tensor_clone_memo: _CloneMemo | None = None,
    _storage_hash_memo: dict[tuple[Any, ...], tuple[int, str]] | None = None,
    _seen_obj: dict[int, int] | None = None,
    _seen_st: dict[tuple[Any, ...], int] | None = None,
    _seen_base: dict[int, int] | None = None,
    _snap_done: set[int] | None = None,
    _attr_budget_max: int | None = None,
    _attr_budget_acc: list[int] | None = None,
    _attr_seen_cost: set[int] | None = None,
) -> dict[str, Any]:
    oid = id(t)
    raw_st = t.untyped_storage()
    dev_s = str(t.device)
    st_k = _storage_key_from_raw(raw_st, dev_s)
    st_hash_memo = _storage_hash_memo if _storage_hash_memo is not None else {}
    st_pair = st_hash_memo.get(st_k)
    if st_pair is None:
        st_pair = (int(raw_st.nbytes()), _storage_raw_sha256(raw_st))
        st_hash_memo[st_k] = st_pair
    rec: dict[str, Any] = {
        "_t": "tensor",
        "compact": compact,
        "real_obj_id": oid,
        "real_storage_key": st_k,
        "storage_nbytes": st_pair[0],
        "storage_sha256": st_pair[1],
        "device": dev_s,
        "dtype": t.dtype,
        "shape": tuple(t.shape),
        "stride": tuple(t.stride()),
        "offset": int(t.storage_offset()),
        "is_conj": bool(t.is_conj()),
        "is_neg": bool(t.is_neg()),
        "is_view": bool(t._base is not None),
        "base_meta": _snapshot_hidden_base_meta(
            t,
            compact=compact,
            _storage_hash_memo=st_hash_memo,
            _attr_budget_max=_attr_budget_max,
            _attr_budget_acc=_attr_budget_acc,
            _attr_seen_cost=_attr_seen_cost,
        ),
        "is_parameter": bool(type(t) is nn.Parameter),
        "requires_grad": bool(t.requires_grad),
        "has_grad": bool(t.grad is not None),
        "grad_sha256": _tensor_content_sha256(t.grad) if t.grad is not None else None,
        "grad_compact_sig": _grad_compact_sig(t.grad),
        "version": _safe_tensor_version(t),
    }
    if compact:
        rec["sha256"] = _tensor_content_sha256(t)
        _ca_tr = [False]
        rec["custom_attrs_compact"] = _snapshot_tensor_custom_attrs_compact(
            t,
            max_bytes=_attr_budget_max,
            _budget_acc=_attr_budget_acc,
            _seen_cost=_attr_seen_cost,
            _truncated_out=_ca_tr,
        )
        if _ca_tr[0]:
            rec["_custom_attrs_truncated"] = True
        rec["weak_ref"] = weakref.ref(t)
        try:
            rec["storage_weak_ref"] = weakref.ref(raw_st)
            rec["storage_weakref_supported"] = True
        except TypeError:
            rec["storage_weak_ref"] = None
            rec["storage_weakref_supported"] = False
    else:
        rec["_obj_ref"] = t
        rec["_storage_ref"] = raw_st
        t_memo = _tensor_clone_memo if _tensor_clone_memo is not None else {}
        dc_m = _dc_memo if _dc_memo is not None else {}
        tc: torch.Tensor = _snapshot_clone(t, t_memo)
        dc_m[oid] = tc
        rec["data"] = tc
        seen_o_p = _seen_obj if _seen_obj is not None else {}
        seen_st_p = _seen_st if _seen_st is not None else {}
        seen_b_p = _seen_base if _seen_base is not None else {}
        snap_d_p = _snap_done if _snap_done is not None else set()
        if t.grad is not None:
            rec["grad_snap"] = _snapshot_input_state(
                t.grad,
                _seen_obj=seen_o_p,
                _seen_st=seen_st_p,
                _active={oid},
                _dc_memo=dc_m,
                _tensor_clone_memo=t_memo,
                _seen_base=seen_b_p,
                _storage_hash_memo=st_hash_memo,
                _snap_done=snap_d_p,
            )
        else:
            rec["grad_snap"] = None
        if _object_has_custom_instance_attrs_or_slots(t):
            rec["custom_attrs"] = [
                (
                    str(ak),
                    _snapshot_input_state(
                        av,
                        _seen_obj=seen_o_p,
                        _seen_st=seen_st_p,
                        _active={oid},
                        _dc_memo=dc_m,
                        _tensor_clone_memo=t_memo,
                        _seen_base=seen_b_p,
                        _storage_hash_memo=st_hash_memo,
                        _snap_done=snap_d_p,
                    ),
                )
                for ak, av in sorted(
                    _iter_instance_attr_items(t, skip_nn_internal=False), key=lambda kv: str(kv[0])
                )
            ]
        else:
            rec["custom_attrs"] = None
    return rec


def _compact_cattrs_changed(t_obj: torch.Tensor, snap_d: dict[str, Any]) -> bool:
    if snap_d.get("_custom_attrs_truncated"):
        return False
    _tr_c = [False]
    cur_ca = _snapshot_tensor_custom_attrs_compact(
        t_obj,
        max_bytes=max(history_budget_bytes(), 64 * 1024),
        _truncated_out=_tr_c,
    )
    return bool(_tr_c[0] or cur_ca != snap_d.get("custom_attrs_compact"))


def _compact_tensor_snapshot_status(c_snap: dict[str, Any]) -> str:
    """Tri-state compact tensor/storage audit (`'mutated'` / `'clean'` / `'unverified'`) tracking Tensor, relative post-call custom Python attrs, AND pinned/weakref UntypedStorage lifetime."""
    wref = c_snap.get("weak_ref")
    pinned_t = c_snap.get("_pinned_tensor")
    cur_t = pinned_t if pinned_t is not None else (wref() if callable(wref) else None)
    st_wref = c_snap.get("storage_weak_ref")
    st_supported = bool(c_snap.get("storage_weakref_supported", False))
    pinned_st = c_snap.get("_pinned_storage")
    cur_st = pinned_st if pinned_st is not None else (st_wref() if (st_supported and callable(st_wref)) else None)

    if cur_t is not None:
        oid = id(cur_t)
        if oid != c_snap["real_obj_id"]:
            return "mutated"
        st_k = _storage_identity_key(cur_t) or ("fallback", oid, str(cur_t.device))
        if st_k != c_snap["real_storage_key"]:
            return "mutated"
        if (
            cur_t.dtype != c_snap["dtype"]
            or tuple(cur_t.shape) != c_snap["shape"]
            or tuple(cur_t.stride()) != c_snap["stride"]
            or int(cur_t.storage_offset()) != c_snap["offset"]
            or bool(cur_t.is_conj()) != c_snap["is_conj"]
            or bool(cur_t.is_neg()) != c_snap["is_neg"]
            or bool(cur_t._base is not None) != c_snap.get("is_view", False)
            or _hidden_base_mutated(c_snap.get("base_meta"), cur_t, check_real_identity=True)
            or bool(type(cur_t) is nn.Parameter) != c_snap.get("is_parameter", False)
            or bool(cur_t.requires_grad) != c_snap.get("requires_grad", False)
            or bool(cur_t.grad is not None) != c_snap.get("has_grad", False)
            or (cur_t.grad is not None and _grad_compact_sig(cur_t.grad) != c_snap.get("grad_compact_sig"))
            or _compact_cattrs_changed(cur_t, c_snap)
            or _safe_tensor_version(cur_t) != c_snap["version"]
        ):
            return "mutated"
        if _tensor_content_sha256(cur_t) != c_snap["sha256"]:
            return "mutated"
        cur_st_chk = cur_st if cur_st is not None else cur_t.untyped_storage()
        if (
            int(cur_st_chk.nbytes()) != c_snap["storage_nbytes"]
            or _storage_key_from_raw(cur_st_chk, c_snap["device"]) != c_snap["real_storage_key"]
            or _storage_raw_sha256(cur_st_chk) != c_snap["storage_sha256"]
        ):
            return "mutated"
        bm_chk = c_snap.get("base_meta")
        if c_snap.get("_custom_attrs_truncated") or (
            isinstance(bm_chk, dict) and bm_chk.get("_custom_attrs_truncated")
        ):
            return "unverified"
        return "clean"

    bm_s = c_snap.get("base_meta")
    bm_pin = (bm_s or {}).get("_pinned_base")
    if bm_pin is not None and isinstance(bm_s, dict):
        if _hidden_base_tensor_mutated(bm_s, bm_pin, check_real_identity=True):
            return "mutated"

    # Original Tensor wrapper was GC'd: MUST verify underlying C++ StorageImpl lifetime (pinned if externally retained after call)!
    if pinned_st is None and not st_supported:
        return "unverified"
    if cur_st is not None:
        # Either still held by model OR pinned by compact audit because model retained it right after call.
        if (
            int(cur_st.nbytes()) != c_snap["storage_nbytes"]
            or _storage_key_from_raw(cur_st, c_snap["device"]) != c_snap["real_storage_key"]
            or _storage_raw_sha256(cur_st) != c_snap["storage_sha256"]
        ):
            return "mutated"
        return "clean"
    # BOTH the original Tensor AND its underlying StorageImpl were deallocated immediately after call -> unreachable.
    return "clean"


def _snapshot_container_structure_compact(
    obj: Any,
    _seen_obj: dict[int, int] | None = None,
    _seen_st: dict[tuple[Any, ...], int] | None = None,
    _active: set[int] | None = None,
    _dc_memo: dict[int, Any] | None = None,
    _snap_done: set[int] | None = None,
    _storage_hash_memo: dict[tuple[Any, ...], tuple[int, str]] | None = None,
    _np_base_memo: dict[int, Any] | None = None,
    _ro_roots_out: list[Any] | None = None,
    _attr_budget_max: int | None = None,
    _attr_budget_acc: list[int] | None = None,
    _attr_seen_cost: set[int] | None = None,
    _truncated_out: list[bool] | None = None,
) -> Any:
    """Capture lightweight O(nodes) container structure & identity metadata WITHOUT cloning tensor buffers or allocating dicts per immutable scalar."""
    if _is_exact_immutable_scalar(obj):
        return ("_imm", obj)
    is_top = _seen_obj is None
    seen_obj = _seen_obj if _seen_obj is not None else {}
    seen_st = _seen_st if _seen_st is not None else {}
    active = _active if _active is not None else set()
    dc_memo = _dc_memo if _dc_memo is not None else {}
    snap_done = _snap_done if _snap_done is not None else set()
    st_hash_memo = _storage_hash_memo if _storage_hash_memo is not None else {}
    np_base_memo = _np_base_memo if _np_base_memo is not None else {}
    ro_roots = _ro_roots_out if _ro_roots_out is not None else []
    attr_b_max = (
        _attr_budget_max
        if _attr_budget_max is not None
        else (max(history_budget_bytes(), 64 * 1024) if is_top else None)
    )
    attr_b_acc = _attr_budget_acc if _attr_budget_acc is not None else [0]
    attr_s_cost = _attr_seen_cost if _attr_seen_cost is not None else set()
    attr_trunc = _truncated_out if _truncated_out is not None else [False]
    oid = id(obj)
    if oid not in seen_obj:
        seen_obj[oid] = len(seen_obj)
    alias_id = seen_obj[oid]

    if torch.is_tensor(obj):
        if oid in snap_done:
            return {"_t": "alias_ref", "alias_id": alias_id, "real_obj_id": oid}
        st_k = _storage_identity_key(obj) or ("fallback", oid, str(obj.device))
        if st_k not in seen_st:
            seen_st[st_k] = len(seen_st)
        st_pair = st_hash_memo.get(st_k)
        if st_pair is None:
            raw_st = obj.untyped_storage()
            st_pair = (int(raw_st.nbytes()), _storage_raw_sha256(raw_st))
            st_hash_memo[st_k] = st_pair
        _ca_rc_tr = [False]
        _ca_rc_val = _snapshot_tensor_custom_attrs_compact(
            obj,
            max_bytes=attr_b_max,
            _budget_acc=attr_b_acc,
            _seen_cost=attr_s_cost,
            _truncated_out=_ca_rc_tr,
        )
        if _ca_rc_tr[0]:
            attr_trunc[0] = True
        bm_rc = _snapshot_hidden_base_meta(
            obj,
            compact=True,
            _storage_hash_memo=st_hash_memo,
            _attr_budget_max=attr_b_max,
            _attr_budget_acc=attr_b_acc,
            _attr_seen_cost=attr_s_cost,
        )
        if isinstance(bm_rc, dict) and bm_rc.get("_custom_attrs_truncated"):
            attr_trunc[0] = True
        snap_done.add(oid)
        t_ref_out = {
            "_t": "tensor_ref",
            "alias_id": alias_id,
            "real_obj_id": oid,
            "storage_alias_id": seen_st[st_k],
            "real_storage_key": st_k,
            "storage_nbytes": st_pair[0],
            "storage_sha256": st_pair[1],
            "dtype": obj.dtype,
            "shape": tuple(obj.shape),
            "stride": tuple(obj.stride()),
            "offset": int(obj.storage_offset()),
            "is_conj": bool(obj.is_conj()),
            "is_neg": bool(obj.is_neg()),
            "is_view": bool(obj._base is not None),
            "base_meta": bm_rc,
            "is_parameter": bool(type(obj) is nn.Parameter),
            "requires_grad": bool(obj.requires_grad),
            "has_grad": bool(obj.grad is not None),
            "grad_compact_sig": _grad_compact_sig(obj.grad),
            "custom_attrs_compact": _ca_rc_val,
            "version": _safe_tensor_version(obj),
        }
        if _ca_rc_tr[0]:
            t_ref_out["_custom_attrs_truncated"] = True
        return t_ref_out
    if isinstance(obj, (tuple, list, collections.deque, set, frozenset, dict)):
        if oid in active:
            return {"_t": "cycle", "alias_id": alias_id, "real_obj_id": oid}
        if oid in snap_done:
            return {"_t": "alias_ref", "alias_id": alias_id, "real_obj_id": oid}
        active.add(oid)
        try:

            def _rec_c(v_sub: Any) -> Any:
                return _snapshot_container_structure_compact(
                    v_sub,
                    seen_obj,
                    seen_st,
                    active,
                    dc_memo,
                    snap_done,
                    st_hash_memo,
                    np_base_memo,
                    ro_roots,
                    attr_b_max,
                    attr_b_acc,
                    attr_s_cost,
                    attr_trunc,
                )

            def _sub_cattrs_c() -> list[tuple[str, Any]] | None:
                is_exact = (
                    (type(obj) in _EXACT_STD_DICT_CONTAINERS)
                    if isinstance(obj, dict)
                    else (type(obj) in _EXACT_STD_SEQ_CONTAINERS)
                )
                if is_exact or not _object_has_custom_instance_attrs_or_slots(obj):
                    return None
                return [
                    (str(ak), _rec_c(av))
                    for ak, av in sorted(
                        _iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0])
                    )
                ]

            if isinstance(obj, tuple):
                out_c: dict[str, Any] = {
                    "_t": "tuple",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "cls": type(obj),
                    "fields": _static_namedtuple_fields(type(obj)),
                    "items": tuple(_rec_c(v) for v in _static_seq_iter(obj)),
                }
            elif isinstance(obj, list):
                out_c = {
                    "_t": "list",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "cls": type(obj),
                    "items": [_rec_c(v) for v in _static_seq_iter(obj)],
                }
            elif isinstance(obj, collections.deque):
                out_c = {
                    "_t": "deque",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "cls": type(obj),
                    "maxlen": _static_deque_maxlen(obj),
                    "items": [_rec_c(v) for v in _static_seq_iter(obj)],
                }
            elif isinstance(obj, (set, frozenset)):
                out_c = {
                    "_t": "set" if isinstance(obj, set) else "frozenset",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "cls": type(obj),
                    "items": [_rec_c(v) for v in _static_seq_iter(obj)],
                }
            else:
                out_c = {
                    "_t": "dict",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "cls": type(obj),
                    "default_factory": obj.default_factory if isinstance(obj, collections.defaultdict) else None,
                    "items": [(_rec_c(k), _rec_c(v)) for k, v in _static_dict_items(obj)],
                }
            ca = _sub_cattrs_c()
            if ca is not None:
                out_c["custom_attrs"] = ca
            snap_done.add(oid)
            return out_c
        finally:
            active.discard(oid)
            if is_top and _ro_roots_out is None:
                for _rr in ro_roots:
                    if _rr.flags.writeable:
                        _rr.setflags(write=False)
    if oid in active:
        return {"_t": "cycle", "alias_id": alias_id, "real_obj_id": oid}
    if oid in snap_done:
        return {"_t": "alias_ref", "alias_id": alias_id, "real_obj_id": oid}
    if _has_inspectable_python_state(obj) and (_contains_tensor(obj) or bool(_collect_all_reachable_ndarrays(obj))):
        active.add(oid)
        try:
            c_items = [
                (
                    str(ak),
                    _snapshot_container_structure_compact(
                        av,
                        seen_obj,
                        seen_st,
                        active,
                        dc_memo,
                        snap_done,
                        st_hash_memo,
                        np_base_memo,
                        ro_roots,
                        attr_b_max,
                        attr_b_acc,
                        attr_s_cost,
                        attr_trunc,
                    ),
                )
                for ak, av in sorted(
                    _iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0])
                )
            ]
        finally:
            active.discard(oid)
        snap_done.add(oid)
        return {
            "_t": "custom_obj_compact",
            "alias_id": alias_id,
            "real_obj_id": oid,
            "cls": type(obj),
            "attrs": c_items,
        }
    snap_done.add(oid)
    np_snap_c = sys.modules.get("numpy")
    is_plain_np = bool(np_snap_c is not None and type(obj) is np_snap_c.ndarray)
    val_snap_c = (
        _clone_ndarray_preserve_layout(
            obj, allow_broadcast_fallback=True, _base_memo=np_base_memo, _ro_roots_out=ro_roots
        )
        if (is_plain_np and not obj.dtype.hasobject)
        else copy.deepcopy(obj, dc_memo)
    )
    if is_top and _ro_roots_out is None:
        for _rr in ro_roots:
            if _rr.flags.writeable:
                _rr.setflags(write=False)
    out_other: dict[str, Any] = {
        "_t": "other",
        "alias_id": alias_id,
        "real_obj_id": oid,
        "cls": type(obj),
        "val": val_snap_c,
        "sub_aliases": _collect_other_internal_aliases(obj, seen_obj),
    }
    if is_plain_np:
        out_other["np_sig"] = _np_ndarray_compact_sig(obj, np_snap_c)
    return out_other


def _compact_container_structure_mutated(
    snap: Any,
    cur: Any,
    _seen_obj: dict[int, int] | None = None,
    _seen_st: dict[tuple[Any, ...], int] | None = None,
    _seen_b_aid: dict[int, int] | None = None,
    _seen_b_st_aid: dict[int, int] | None = None,
    _checked_st_hashes: dict[tuple[Any, ...], tuple[int, str]] | None = None,
) -> bool:
    if isinstance(snap, tuple) and snap and snap[0] == "_imm":
        sv = snap[1]
        return (type(cur) is not type(sv)) or (not _other_attrs_equal(sv, cur))
    seen_obj = _seen_obj if _seen_obj is not None else {}
    seen_st = _seen_st if _seen_st is not None else {}
    seen_b_aid = _seen_b_aid if _seen_b_aid is not None else {}
    seen_b_st_aid = _seen_b_st_aid if _seen_b_st_aid is not None else {}
    checked_st_hashes = _checked_st_hashes if _checked_st_hashes is not None else {}
    oid = id(cur)
    if oid not in seen_obj:
        seen_obj[oid] = len(seen_obj)
    b_aid = snap["alias_id"]
    if b_aid not in seen_b_aid:
        seen_b_aid[b_aid] = len(seen_b_aid)
    if seen_obj[oid] != seen_b_aid[b_aid] or oid != snap["real_obj_id"]:
        return True
    kind = snap["_t"]
    if kind in ("cycle", "alias_ref"):
        return False

    def _check_sub_cattrs_c() -> bool:
        b_ca = snap.get("custom_attrs")
        is_exact = (
            (type(cur) in _EXACT_STD_DICT_CONTAINERS)
            if isinstance(cur, dict)
            else (type(cur) in _EXACT_STD_SEQ_CONTAINERS)
        )
        has_cur_ca = (not is_exact) and _object_has_custom_instance_attrs_or_slots(cur)
        if b_ca is None:
            return has_cur_ca
        if not has_cur_ca:
            return True
        cur_items_ca = sorted(_iter_instance_attr_items(cur, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        if len(cur_items_ca) != len(b_ca):
            return True
        for (bk, b_av), (ck, c_av) in zip(b_ca, cur_items_ca):
            if str(ck) != bk:
                return True
            if _compact_container_structure_mutated(
                b_av, c_av, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes
            ):
                return True
        return False

    if kind == "tensor_ref":
        if not torch.is_tensor(cur):
            return True
        st_k = _storage_identity_key(cur) or ("fallback", oid, str(cur.device))
        if st_k not in seen_st:
            seen_st[st_k] = len(seen_st)
        b_st_aid = snap["storage_alias_id"]
        if b_st_aid not in seen_b_st_aid:
            seen_b_st_aid[b_st_aid] = len(seen_b_st_aid)
        if seen_st[st_k] != seen_b_st_aid[b_st_aid] or st_k != snap["real_storage_key"]:
            return True
        if "storage_nbytes" in snap or "storage_sha256" in snap:
            st_pair = checked_st_hashes.get(st_k)
            if st_pair is None:
                raw_st = cur.untyped_storage()
                st_pair = (int(raw_st.nbytes()), _storage_raw_sha256(raw_st))
                checked_st_hashes[st_k] = st_pair
            if "storage_nbytes" in snap and st_pair[0] != snap["storage_nbytes"]:
                return True
            if "storage_sha256" in snap and st_pair[1] != snap["storage_sha256"]:
                return True
        return (
            cur.dtype != snap["dtype"]
            or tuple(cur.shape) != snap["shape"]
            or tuple(cur.stride()) != snap["stride"]
            or int(cur.storage_offset()) != snap["offset"]
            or bool(cur.is_conj()) != snap["is_conj"]
            or bool(cur.is_neg()) != snap["is_neg"]
            or bool(cur._base is not None) != snap.get("is_view", False)
            or _hidden_base_mutated(snap.get("base_meta"), cur, check_real_identity=True)
            or bool(type(cur) is nn.Parameter) != snap["is_parameter"]
            or bool(cur.requires_grad) != snap["requires_grad"]
            or bool(cur.grad is not None) != snap.get("has_grad", False)
            or (cur.grad is not None and _grad_compact_sig(cur.grad) != snap.get("grad_compact_sig"))
            or _compact_cattrs_changed(cur, snap)
            or _safe_tensor_version(cur) != snap["version"]
        )
    if kind == "tuple":
        if (
            type(cur) is not snap["cls"]
            or _static_namedtuple_fields(type(cur)) != snap["fields"]
            or _static_len(cur) != len(snap["items"])
        ):
            return True
        if any(
            _compact_container_structure_mutated(
                bs, av, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes
            )
            for bs, av in zip(snap["items"], _static_seq_iter(cur))
        ):
            return True
        return _check_sub_cattrs_c()
    if kind == "list":
        if type(cur) is not snap["cls"] or _static_len(cur) != len(snap["items"]):
            return True
        if any(
            _compact_container_structure_mutated(
                bs, av, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes
            )
            for bs, av in zip(snap["items"], _static_seq_iter(cur))
        ):
            return True
        return _check_sub_cattrs_c()
    if kind == "deque":
        if (
            type(cur) is not snap["cls"]
            or _static_deque_maxlen(cur) != snap.get("maxlen")
            or _static_len(cur) != len(snap["items"])
        ):
            return True
        if any(
            _compact_container_structure_mutated(
                bs, av, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes
            )
            for bs, av in zip(snap["items"], _static_seq_iter(cur))
        ):
            return True
        return _check_sub_cattrs_c()
    if kind in ("set", "frozenset"):
        if type(cur) is not snap["cls"] or _static_len(cur) != len(snap["items"]):
            return True
        if any(
            _compact_container_structure_mutated(
                bs, av, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes
            )
            for bs, av in zip(snap["items"], _static_seq_iter(cur))
        ):
            return True
        return _check_sub_cattrs_c()
    if kind == "dict":
        if type(cur) is not snap["cls"] or _static_len(cur) != len(snap["items"]):
            return True
        if isinstance(cur, collections.defaultdict) and cur.default_factory != snap.get("default_factory"):
            return True
        cur_items = list(_static_dict_items(cur))
        if any(
            _compact_container_structure_mutated(
                bks, ak, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes
            )
            or _compact_container_structure_mutated(
                bvs, av, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes
            )
            for (bks, bvs), (ak, av) in zip(snap["items"], cur_items)
        ):
            return True
        return _check_sub_cattrs_c()
    if kind == "custom_obj_compact":
        if type(cur) is not snap["cls"]:
            return True
        cur_attrs = sorted(_iter_instance_attr_items(cur, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        b_attrs = snap.get("attrs", [])
        if len(cur_attrs) != len(b_attrs):
            return True
        for (bk, b_av), (ck, c_av) in zip(b_attrs, cur_attrs):
            if str(ck) != bk:
                return True
            if _compact_container_structure_mutated(
                b_av, c_av, seen_obj, seen_st, seen_b_aid, seen_b_st_aid, checked_st_hashes
            ):
                return True
        return False
    if type(cur) is not snap["cls"]:
        return True
    if "np_sig" in snap:
        np_chk_c = sys.modules.get("numpy")
        if np_chk_c is None or _np_ndarray_compact_sig(cur, np_chk_c) != snap["np_sig"]:
            return True
    elif not _other_attrs_equal(snap["val"], cur):
        return True
    return not _other_internal_aliases_match(
        snap.get("sub_aliases", []), cur, seen_b_aid, seen_obj, check_real_identity=True
    )
