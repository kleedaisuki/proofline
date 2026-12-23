"""Retained input audit: memory budgeting, weak references and post-call mutation."""

from __future__ import annotations

import collections
import sys
import types
from itertools import chain
from typing import Any

import torch

from proofline.experiments.measurement.compact import (
    _compact_container_structure_mutated,
    _compact_tensor_snapshot_status,
    _snapshot_container_structure_compact,
    _snapshot_single_tensor_post,
)
from proofline.experiments.measurement.continuity import (
    _collect_before_identity_maps,
)
from proofline.experiments.measurement.copy_policy import (
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
    _is_exact_immutable_scalar,
    _is_strictly_immutable,
)
from proofline.experiments.measurement.inspection import (
    _iter_instance_attr_items,
    _iter_numpy_object_elements,
    _object_has_custom_instance_attrs_or_slots,
    _static_dict_items,
    _static_seq_iter,
)
from proofline.experiments.measurement.mutation import (
    _input_mutated,
    _tensor_snapshot_mutated,
)
from proofline.experiments.measurement.reachability import (
    _collect_all_reachable_ndarrays,
    _collect_all_reachable_tensors,
)
from proofline.experiments.measurement.snapshots import (
    _snapshot_input_state,
)
from proofline.experiments.measurement.storage import (
    _CloneMemo,
    _storage_identity_key,
    _tensor_will_clone_storage,
)
from proofline.experiments.policy import history_budget_bytes


def _estimate_non_tensor_bytes(
    obj: Any,
    _seen: set[int] | None = None,
    _edge_stats: dict[str, int] | None = None,
) -> int:
    """Estimate unique non-tensor payload/container byte footprint plus unique container edge slots."""
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    if torch.is_tensor(obj) or obj is None or isinstance(obj, (type, types.ModuleType)):
        return 0
    if isinstance(obj, (bytearray, bytes)):
        return len(obj)
    if isinstance(obj, memoryview):
        try:
            return int(obj.nbytes)
        except Exception:
            return 0
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(obj, np_mod.ndarray):
        root_np = obj
        seen_nb_e: set[int] = {oid}
        while getattr(root_np, "base", None) is not None:
            nxt_e = root_np.base
            if id(nxt_e) in seen_nb_e:
                break
            seen_nb_e.add(id(nxt_e))
            root_np = nxt_e
        total_np = 0
        try:
            total_np += int(sys.getsizeof(obj))
        except Exception:
            pass
        if isinstance(root_np, np_mod.ndarray):
            rid_np = id(root_np)
            if (rid_np == oid) or (rid_np not in seen):
                seen.add(rid_np)
                try:
                    total_np += int(root_np.nbytes)
                except Exception:
                    pass
        return total_np
    if hasattr(obj, "buffer_info") and hasattr(obj, "itemsize"):
        try:
            return len(obj) * int(obj.itemsize)
        except Exception:
            pass
    if _is_exact_immutable_scalar(obj):
        try:
            return int(sys.getsizeof(obj))
        except Exception:
            return 0
    total = 0
    try:
        total += int(sys.getsizeof(obj))
    except Exception:
        pass
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        items = list(_static_seq_iter(obj))
        if _edge_stats is not None:
            _edge_stats["edges"] = _edge_stats.get("edges", 0) + len(items)
        for it in items:
            total += _estimate_non_tensor_bytes(it, seen, _edge_stats)
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS:
            cattrs = list(_iter_instance_attr_items(obj, skip_nn_internal=False))
            if _edge_stats is not None:
                _edge_stats["edges"] = _edge_stats.get("edges", 0) + len(cattrs)
            for _, av in cattrs:
                total += _estimate_non_tensor_bytes(av, seen, _edge_stats)
        return total
    if isinstance(obj, dict):
        ditems = list(_static_dict_items(obj))
        if _edge_stats is not None:
            _edge_stats["edges"] = _edge_stats.get("edges", 0) + 2 * len(ditems)
        for k, v in ditems:
            total += _estimate_non_tensor_bytes(k, seen, _edge_stats)
            total += _estimate_non_tensor_bytes(v, seen, _edge_stats)
        if type(obj) not in _EXACT_STD_DICT_CONTAINERS:
            cattrs = list(_iter_instance_attr_items(obj, skip_nn_internal=False))
            if _edge_stats is not None:
                _edge_stats["edges"] = _edge_stats.get("edges", 0) + len(cattrs)
            for _, av in cattrs:
                total += _estimate_non_tensor_bytes(av, seen, _edge_stats)
        return total
    cattrs = list(_iter_instance_attr_items(obj, skip_nn_internal=False))
    if _edge_stats is not None:
        _edge_stats["edges"] = _edge_stats.get("edges", 0) + len(cattrs)
    for _, av in cattrs:
        total += _estimate_non_tensor_bytes(av, seen, _edge_stats)
    return total


def _estimate_compact_snap_payload_bytes(
    snap: Any,
    seen_non_t: set[int],
    st_bytes: dict[tuple[Any, ...], int] | None = None,
) -> int:
    """Estimate memory occupied by deepcopy non-tensor payloads, compact imm tuples, custom_attrs_compact, AND fallback tensor storage inside a compact snapshot."""
    if isinstance(snap, tuple):
        oid_t = id(snap)
        if oid_t in seen_non_t:
            return 0
        seen_non_t.add(oid_t)
        total_t = 0
        try:
            total_t += int(sys.getsizeof(snap))
        except Exception:
            total_t += 64
        if len(snap) == 2 and snap[0] == "_imm":
            return total_t + _estimate_non_tensor_bytes(snap[1], seen_non_t)
        return total_t + sum(_estimate_compact_snap_payload_bytes(el, seen_non_t, st_bytes) for el in snap)
    if not isinstance(snap, dict):
        return _estimate_non_tensor_bytes(snap, seen_non_t)
    oid_s = id(snap)
    if oid_s in seen_non_t:
        return 0
    seen_non_t.add(oid_s)
    total = 0
    try:
        total += int(sys.getsizeof(snap))
    except Exception:
        total += 64
    kind = snap.get("_t")
    if kind == "tensor_ref":
        ca_c = snap.get("custom_attrs_compact")
        if ca_c is not None:
            total += _estimate_non_tensor_bytes(ca_c, seen_non_t)
        bm_c = snap.get("base_meta")
        if isinstance(bm_c, dict) and bm_c.get("custom_attrs_compact") is not None:
            total += _estimate_non_tensor_bytes(bm_c["custom_attrs_compact"], seen_non_t)
        return total
    if kind == "other":
        val = snap.get("val")
        total += _estimate_non_tensor_bytes(val, seen_non_t)
        if st_bytes is not None:
            for t in _collect_all_reachable_tensors(val):
                st_k = _storage_identity_key(t)
                if st_k is not None and st_k not in st_bytes:
                    try:
                        st_bytes[st_k] = int(t.untyped_storage().nbytes())
                    except Exception:
                        st_bytes[st_k] = int(t.numel()) * max(1, int(t.element_size()))
    elif kind in ("tuple", "list", "deque", "set", "frozenset"):
        its = snap.get("items", ())
        try:
            total += int(sys.getsizeof(its))
        except Exception:
            pass
        for it in its:
            total += _estimate_compact_snap_payload_bytes(it, seen_non_t, st_bytes)
    elif kind == "dict":
        its = snap.get("items", ())
        try:
            total += int(sys.getsizeof(its))
        except Exception:
            pass
        for ks, vs in its:
            total += _estimate_compact_snap_payload_bytes(ks, seen_non_t, st_bytes)
            total += _estimate_compact_snap_payload_bytes(vs, seen_non_t, st_bytes)
    elif kind == "custom_obj_compact":
        ats = snap.get("attrs", ())
        try:
            total += int(sys.getsizeof(ats))
        except Exception:
            pass
        for _, vs in ats:
            total += _estimate_compact_snap_payload_bytes(vs, seen_non_t, st_bytes)
    for _, cas in snap.get("custom_attrs") or ():
        total += _estimate_compact_snap_payload_bytes(cas, seen_non_t, st_bytes)
    return total


def _budget_pinned_tensor_delta(
    pt: Any,
    st_bytes: dict[tuple[Any, ...], int],
    seen_non_t: set[int],
    pinned_t_seen: set[int],
) -> tuple[dict[tuple[Any, ...], int], set[int], int, set[int]]:
    new_st: dict[tuple[Any, ...], int] = {}
    new_non_t: set[int] = set()
    new_pt_ids: set[int] = set()
    added_non_t = 0
    q = [pt]
    while q:
        cur = q.pop()
        cid = id(cur)
        if cid in pinned_t_seen or cid in new_pt_ids:
            continue
        new_pt_ids.add(cid)
        stk_p = _storage_identity_key(cur)
        if stk_p is not None and stk_p not in st_bytes and stk_p not in new_st:
            try:
                new_st[stk_p] = int(cur.untyped_storage().nbytes())
            except Exception:
                pass
        if cur.grad is not None:
            q.append(cur.grad)
        if _object_has_custom_instance_attrs_or_slots(cur):
            for _, av_p in _iter_instance_attr_items(cur, skip_nn_internal=False):
                for sub_pt in _collect_all_reachable_tensors(av_p):
                    q.append(sub_pt)
                local_seen = set(seen_non_t) | new_non_t
                prev_cnt = len(local_seen)
                added_non_t += _estimate_non_tensor_bytes(av_p, local_seen)
                if len(local_seen) > prev_cnt:
                    new_non_t.update(local_seen - seen_non_t)
    return new_st, new_non_t, added_non_t, new_pt_ids


def _budget_retained_delta(
    robj: Any,
    c_snap: Any,
    st_bytes: dict[tuple[Any, ...], int],
    seen_non_t: set[int],
) -> tuple[dict[tuple[Any, ...], int], set[int], int]:
    local_st = dict(st_bytes)
    local_seen = set(seen_non_t)
    added_non_t = 0
    for t in _collect_all_reachable_tensors(robj):
        st_k = _storage_identity_key(t)
        if st_k is not None and st_k not in local_st:
            try:
                local_st[st_k] = int(t.untyped_storage().nbytes())
            except Exception:
                local_st[st_k] = int(t.numel()) * max(1, int(t.element_size()))
    added_non_t += _estimate_non_tensor_bytes(robj, local_seen)
    added_non_t += _estimate_compact_snap_payload_bytes(c_snap, local_seen, local_st)
    new_st = {k: v for k, v in local_st.items() if k not in st_bytes}
    new_non_t = local_seen - seen_non_t
    return new_st, new_non_t, added_non_t


def _compute_history_budget_bytes(budget_state: dict[str, Any] | None) -> int:
    """Compute exact deduplicated total history bytes in O(1) when incremental tracking is active."""
    if budget_state is None:
        return 0
    if budget_state.get("inc_initialized"):
        return (
            int(budget_state.get("strong_bytes", 0))
            + int(budget_state.get("compact_meta_bytes", 0))
            + int(budget_state.get("inc_st_sum", 0))
            + int(budget_state.get("inc_non_t_sum", 0))
        )
    st_bytes: dict[tuple[Any, ...], int] = {}
    seen_non_t: set[int] = set()
    non_t_total = 0
    for robj in budget_state.get("retained_refs", ()):
        for t in _collect_all_reachable_tensors(robj):
            st_k = _storage_identity_key(t)
            if st_k is not None and st_k not in st_bytes:
                try:
                    st_bytes[st_k] = int(t.untyped_storage().nbytes())
                except Exception:
                    st_bytes[st_k] = int(t.numel()) * max(1, int(t.element_size()))
        non_t_total += _estimate_non_tensor_bytes(robj, seen_non_t)
    for c_snap in budget_state.get("retained_snaps", ()):
        non_t_total += _estimate_compact_snap_payload_bytes(c_snap, seen_non_t, st_bytes)
    for stk, raw_st in budget_state.get("pinned_storages", {}).items():
        if stk not in st_bytes:
            try:
                st_bytes[stk] = int(raw_st.nbytes())
            except Exception:
                pass
    pinned_t_queue = list(budget_state.get("pinned_tensors", {}).values())
    pinned_t_seen: set[int] = set()
    while pinned_t_queue:
        pt = pinned_t_queue.pop()
        ptid = id(pt)
        if ptid in pinned_t_seen:
            continue
        pinned_t_seen.add(ptid)
        stk_p = _storage_identity_key(pt)
        if stk_p is not None and stk_p not in st_bytes:
            try:
                st_bytes[stk_p] = int(pt.untyped_storage().nbytes())
            except Exception:
                pass
        if pt.grad is not None:
            pinned_t_queue.append(pt.grad)
        if _object_has_custom_instance_attrs_or_slots(pt):
            for _, av_p in _iter_instance_attr_items(pt, skip_nn_internal=False):
                for sub_pt in _collect_all_reachable_tensors(av_p):
                    pinned_t_queue.append(sub_pt)
                non_t_total += _estimate_non_tensor_bytes(av_p, seen_non_t)
    return (
        int(budget_state.get("strong_bytes", 0))
        + int(budget_state.get("compact_meta_bytes", 0))
        + sum(st_bytes.values())
        + non_t_total
    )


def _estimate_strong_history_entry_bytes(
    obj: Any,
    extra_orig_tensors: list[torch.Tensor] | None = None,
    extra_orig_mutables: list[Any] | None = None,
) -> int:
    """Estimate actual strong-snapshot memory footprint with unified entry memo: unique storages + 1x deduplicated tensor clones + 2x deduplicated non-tensor payloads (including popped original tensors AND popped original mutables)."""
    combined = (obj, tuple(extra_orig_mutables or ()))
    tensors = list(_collect_all_reachable_tensors(combined))
    if extra_orig_tensors:
        tensors.extend(extra_orig_tensors)
    # Also include any tensors attached via post-call custom attributes on tensors
    t_queue = list(tensors)
    t_attr_seen: set[int] = set()
    while t_queue:
        tq = t_queue.pop()
        tqid = id(tq)
        if tqid in t_attr_seen:
            continue
        t_attr_seen.add(tqid)
        if tq.grad is not None:
            tensors.append(tq.grad)
            t_queue.append(tq.grad)
        if _object_has_custom_instance_attrs_or_slots(tq):
            for _, av in _iter_instance_attr_items(tq, skip_nn_internal=False):
                sub_ts = _collect_all_reachable_tensors(av)
                tensors.extend(sub_ts)
                t_queue.extend(sub_ts)
    st_bytes: dict[tuple[Any, ...], int] = {}
    st_clone_bytes: dict[tuple[Any, ...], int] = {}
    t_seen: set[int] = set()
    clone_bytes = 0
    for t in tensors:
        tid = id(t)
        st_k = _storage_identity_key(t)
        if st_k is not None and st_k not in st_bytes:
            try:
                st_bytes[st_k] = int(t.untyped_storage().nbytes())
            except Exception:
                st_bytes[st_k] = int(t.numel()) * max(1, int(t.element_size()))
        if tid not in t_seen:
            t_seen.add(tid)
            if _tensor_will_clone_storage(t):
                if st_k is not None and st_k not in st_clone_bytes:
                    st_clone_bytes[st_k] = st_bytes.get(st_k, int(t.numel()) * max(1, int(t.element_size())))
                elif st_k is None:
                    clone_bytes += int(t.numel()) * max(1, int(t.element_size()))
            else:
                clone_bytes += int(t.numel()) * max(1, int(t.element_size()))
    seen_nt: set[int] = set()
    edge_stats: dict[str, int] = {"edges": 0}
    non_t_bytes = _estimate_non_tensor_bytes(combined, seen_nt, edge_stats)
    np_mod_est = sys.modules.get("numpy")
    if np_mod_est is not None and np_mod_est.ndarray is not None:
        # Also account for layout-preserving root buffer copies for any reachable NumPy ndarray view in strong history.
        for _nd_s in _collect_all_reachable_ndarrays(combined):
            if getattr(_nd_s, "base", None) is not None and type(_nd_s) is np_mod_est.ndarray:
                non_t_bytes += _estimate_non_tensor_bytes(_nd_s, seen_nt, edge_stats)
    for t in tensors:
        if _object_has_custom_instance_attrs_or_slots(t):
            for _, av in _iter_instance_attr_items(t, skip_nn_internal=False):
                edge_stats["edges"] += 1
                non_t_bytes += _estimate_non_tensor_bytes(av, seen_nt, edge_stats)
    # Account for linear O(N) snapshot dict metadata (~384 B/node) AND O(E) alias-ref slot edges (~768 B/edge.)
    snap_struct_overhead = 384 * (len(seen_nt) + len(t_seen)) + 768 * edge_stats["edges"]
    return (
        sum(st_bytes.values()) + sum(st_clone_bytes.values()) + clone_bytes + 2 * non_t_bytes + snap_struct_overhead
    )


def _subtree_has_mutable_non_tensor(obj: Any, _seen: set[int] | None = None) -> bool:
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if oid in seen:
        return False
    seen.add(oid)
    if torch.is_tensor(obj):
        if _object_has_custom_instance_attrs_or_slots(obj):
            return any(
                _subtree_has_mutable_non_tensor(av, seen)
                for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False)
            )
        return False
    if _is_strictly_immutable(obj):
        return False
    if isinstance(obj, (list, dict, collections.deque, set)):
        return True
    if isinstance(obj, (tuple, frozenset)):
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(obj):
            if any(
                _subtree_has_mutable_non_tensor(av, seen)
                for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False)
            ):
                return True
        return any(_subtree_has_mutable_non_tensor(v, seen) for v in _static_seq_iter(obj))
    return True


def _detect_externally_retained_mutable_roots(root_pair: tuple[Any, ...]) -> tuple[bool, list[Any]]:
    """Detect whether ANY mutable container or custom object inside `root_pair` (including inside `deque`, container-subclass attrs, AND `Tensor` custom Python attrs.) has live external references beyond `root_pair`.

    Caller MUST have dropped `before_snap` and separate `(p, k)` locals so `root_pair` is the sole local reference.
    Returns `(can_verify_refcounts, retained_objects)`.
    """
    if not hasattr(sys, "getrefcount"):
        return False, []
    rc: dict[int, int] = {}
    objs: dict[int, Any] = {}
    visited: set[int] = set()
    # Iterative traversal (no recursive nested closure) so `objs` never forms a GC reference cycle holding `root_pair` alive.
    stack: list[tuple[Any, bool]] = [(root_pair, True)]
    np_mod_rc = sys.modules.get("numpy")
    while stack:
        x, is_root = stack.pop()
        xid = id(x)
        if not is_root:
            rc[xid] = rc.get(xid, 0) + 1
            objs[xid] = x
        if xid in visited:
            continue
        visited.add(xid)
        if _is_exact_immutable_scalar(x) or isinstance(x, (type, types.ModuleType)):
            continue
        if torch.is_tensor(x):
            if _object_has_custom_instance_attrs_or_slots(x):
                for _, av in _iter_instance_attr_items(x, skip_nn_internal=False):
                    stack.append((av, False))
            continue
        if np_mod_rc is not None and isinstance(x, np_mod_rc.ndarray):
            nb_base = getattr(x, "base", None)
            if nb_base is not None:
                stack.append((nb_base, False))
            if x.dtype.hasobject:
                for el_o in _iter_numpy_object_elements(x):
                    stack.append((el_o, False))
            continue
        if isinstance(x, (tuple, list, collections.deque, set, frozenset)):
            for it in _static_seq_iter(x):
                stack.append((it, False))
            if type(x) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(x):
                for _, av in _iter_instance_attr_items(x, skip_nn_internal=False):
                    stack.append((av, False))
            continue
        if isinstance(x, dict):
            for k, v in _static_dict_items(x):
                stack.append((k, False))
                stack.append((v, False))
            if type(x) not in _EXACT_STD_DICT_CONTAINERS and _object_has_custom_instance_attrs_or_slots(x):
                for _, av in _iter_instance_attr_items(x, skip_nn_internal=False):
                    stack.append((av, False))
            continue
        for _, av in _iter_instance_attr_items(x, skip_nn_internal=False):
            stack.append((av, False))
    x = it = k = v = av = nb_base = el_o = None
    del stack, visited

    retained: list[Any] = []
    for oid in list(objs):
        if torch.is_tensor(objs[oid]) or _is_strictly_immutable(objs[oid]):
            continue
        if type(objs[oid]) is tuple and len(objs[oid]) == 0:
            continue
        if not _subtree_has_mutable_non_tensor(objs[oid]):
            continue
        actual = sys.getrefcount(objs[oid])
        expected = rc[oid] + 2
        if actual > expected:
            retained.append(objs[oid])
    objs.clear()
    return True, retained


def _extract_orig_snaps_for_history(
    before_snap: dict[str, Any],
    *,
    compact: bool,
    budget_state: dict[str, Any] | None = None,
    _dc_memo: dict[int, Any] | None = None,
    _tensor_clone_memo: _CloneMemo | None = None,
) -> tuple[
    list[tuple[int, dict[str, Any], Any]],
    set[int],
    list[tuple[int, dict[str, Any] | None, Any]],
    list[torch.Tensor],
]:
    """Extract post-call history audit entries for ALL original tensors AND original mutable containers/leaves sharing ONE entry-wide clone/deepcopy/storage-hash/subgraph memo."""
    _, _, orig_tensors, orig_mutables = _collect_before_identity_maps(before_snap)
    dc_memo = _dc_memo if _dc_memo is not None else {}
    t_clone_memo = _tensor_clone_memo if _tensor_clone_memo is not None else {}
    st_hash_memo: dict[tuple[Any, ...], tuple[int, str]] = {}
    seen_obj_post: dict[int, int] = {}
    seen_st_post: dict[tuple[Any, ...], int] = {}
    seen_base_post: dict[int, int] = {}
    snap_done_post: set[int] = set()
    orig_snaps: list[tuple[int, dict[str, Any], Any]] = []
    seen_orig_ids: set[int] = set()
    orig_t_objs: list[torch.Tensor] = []
    eff_compact_budget = max(history_budget_bytes(), 64 * 1024)
    cur_b_proj = _compute_history_budget_bytes(budget_state) if (compact and budget_state is not None) else 0
    rem_attr_b = max(0, eff_compact_budget - cur_b_proj) if (compact and budget_state is not None) else None
    attr_b_acc = [0]
    attr_seen_c: set[int] = set()
    for aid in sorted(orig_tensors.keys()):
        _, orig_t = orig_tensors[aid]
        seen_orig_ids.add(id(orig_t))
        orig_t_objs.append(orig_t)
        if compact and budget_state is not None:
            min_rec_b = 1024 + (512 if orig_t._base is not None else 0) + (256 if orig_t.grad is not None else 0)
            if cur_b_proj + min_rec_b > eff_compact_budget:
                budget_state["orig_snaps_truncated"] = True
                break
            cur_b_proj += min_rec_b
            rem_attr_b = max(0, eff_compact_budget - cur_b_proj)
        ts = _snapshot_single_tensor_post(
            orig_t,
            compact=compact,
            _dc_memo=None if compact else dc_memo,
            _tensor_clone_memo=None if compact else t_clone_memo,
            _storage_hash_memo=st_hash_memo,
            _seen_obj=None if compact else seen_obj_post,
            _seen_st=None if compact else seen_st_post,
            _seen_base=None if compact else seen_base_post,
            _snap_done=None if compact else snap_done_post,
            _attr_budget_max=rem_attr_b,
            _attr_budget_acc=attr_b_acc,
            _attr_seen_cost=attr_seen_c,
        )
        if (
            compact
            and budget_state is not None
            and (
                ts.get("_custom_attrs_truncated")
                or (isinstance(ts.get("base_meta"), dict) and ts["base_meta"].get("_custom_attrs_truncated"))
            )
        ):
            budget_state["compact_attr_truncated"] = True
        orig_snaps.append((aid, ts, None if compact else orig_t))
    orig_mut_snaps: list[tuple[int, dict[str, Any] | None, Any]] = []
    for aid in sorted(orig_mutables.keys()):
        _, orig_m = orig_mutables[aid]
        # Defer strong snapshot of original mutables into ONE unified O(N) `_snapshot_input_state` call in `_finalize_history_audit_entry` (eliminates O(N^2) nested-chain blowup).
        orig_mut_snaps.append((aid, None, orig_m))
    return orig_snaps, seen_orig_ids, orig_mut_snaps, orig_t_objs


def _finalize_history_audit_entry(
    orig_snaps: list[tuple[int, dict[str, Any], Any]],
    seen_orig_ids: set[int],
    after_box: list[Any],
    *,
    compact: bool,
    budget_state: dict[str, Any] | None = None,
    orig_mut_snaps: list[tuple[int, dict[str, Any] | None, Any]] | None = None,
    orig_t_objs: list[torch.Tensor] | None = None,
    _dc_memo: dict[int, Any] | None = None,
    _tensor_clone_memo: _CloneMemo | None = None,
) -> dict[str, Any]:
    """Finalize post-call historical audit state AFTER caller dropped `before_snap` & `(p, k)` locals; pins externally retained storages & popped containers/tensor-attr containers in compact mode with exact deduplicated budget accounting."""
    after_pair = after_box.pop()
    st_hash_memo: dict[tuple[Any, ...], tuple[int, str]] = {}
    if compact:
        if budget_state is not None and not budget_state.get("inc_initialized"):
            budget_state["inc_initialized"] = True
            budget_state.setdefault("inc_st_bytes", {})
            budget_state.setdefault("inc_st_sum", 0)
            budget_state.setdefault("inc_seen_non_t", set())
            budget_state.setdefault("inc_non_t_sum", 0)
            budget_state.setdefault("inc_pinned_t_seen", set())
        audit_complete = not (
            bool(budget_state and budget_state.pop("orig_snaps_truncated", False))
            or bool(budget_state and budget_state.pop("compact_attr_truncated", False))
        )
        extra_compact: list[dict[str, Any]] = []
        # Collect tensors reachable from `after_pair` AND from any post-call tensor custom attributes (budget-bounded per record!)
        t_scan_q = list(_collect_all_reachable_tensors(after_pair))
        if orig_t_objs:
            t_scan_q.extend(orig_t_objs)
        t_scan_seen: set[int] = set()
        proj_extra_b = _compute_history_budget_bytes(budget_state) + sum(
            1024
            + (512 if isinstance(t_s.get("base_meta"), dict) else 0)
            + (256 if t_s.get("grad_compact_sig") is not None else 0)
            for _, t_s, _ in orig_snaps
        )
        extra_attr_b_acc = [0]
        extra_attr_seen_c: set[int] = set()
        while t_scan_q:
            t_after = t_scan_q.pop()
            tid_a = id(t_after)
            if tid_a in t_scan_seen:
                continue
            t_scan_seen.add(tid_a)
            if tid_a not in seen_orig_ids:
                eff_ex_budget = max(history_budget_bytes(), 64 * 1024)
                if budget_state is not None:
                    min_ex_b = (
                        1024 + (512 if t_after._base is not None else 0) + (256 if t_after.grad is not None else 0)
                    )
                    if proj_extra_b + min_ex_b > eff_ex_budget:
                        audit_complete = False
                        break
                    proj_extra_b += min_ex_b
                seen_orig_ids.add(tid_a)
                rem_ex_b = max(0, eff_ex_budget - proj_extra_b) if budget_state is not None else None
                extra_compact.append(
                    _snapshot_single_tensor_post(
                        t_after,
                        compact=True,
                        _storage_hash_memo=st_hash_memo,
                        _attr_budget_max=rem_ex_b,
                        _attr_budget_acc=extra_attr_b_acc,
                        _attr_seen_cost=extra_attr_seen_c,
                    )
                )
            if _object_has_custom_instance_attrs_or_slots(t_after):
                for _, av in _iter_instance_attr_items(t_after, skip_nn_internal=False):
                    t_scan_q.extend(_collect_all_reachable_tensors(av))
        t_after = av = None  # drop loop-var tensor refs BEFORE refcount & weakref liveness checks.
        t_scan_q.clear()
        del t_scan_q, t_scan_seen
        retained_containers: list[tuple[dict[str, Any], Any]] = []
        retained_obj_ids: set[int] = set()

        def _current_budget_bytes() -> int:
            return _compute_history_budget_bytes(budget_state)

        def _strong_pinned_budget_bytes() -> int:
            if budget_state is None:
                return 0
            return int(budget_state.get("inc_st_sum", 0)) + int(budget_state.get("inc_non_t_sum", 0))

        seen_ca_b: set[int] = set()
        kept_orig_snaps: list[tuple[int, dict[str, Any], Any]] = []
        kept_extra_compact: list[dict[str, Any]] = []
        for item in chain(orig_snaps, extra_compact):
            ts_m = item[1] if isinstance(item, tuple) else item
            ca_m = ts_m.get("custom_attrs_compact")
            bm_m = ts_m.get("base_meta")
            bm_ca_m = bm_m.get("custom_attrs_compact") if isinstance(bm_m, dict) else None
            if ts_m.get("_custom_attrs_truncated") or (
                isinstance(bm_m, dict) and bm_m.get("_custom_attrs_truncated")
            ):
                audit_complete = False
            rec_base_b = (
                1024
                + (512 if isinstance(bm_m, dict) else 0)
                + (256 if ts_m.get("grad_compact_sig") is not None else 0)
            )
            eff_meta_budget = max(history_budget_bytes(), 64 * 1024)
            if budget_state is not None:
                if _current_budget_bytes() + rec_base_b > eff_meta_budget:
                    audit_complete = False
                    continue
                budget_state["compact_meta_bytes"] = int(budget_state.get("compact_meta_bytes", 0)) + rec_base_b
            ts_meta_b = _estimate_non_tensor_bytes(ca_m, seen_ca_b) + _estimate_non_tensor_bytes(bm_ca_m, seen_ca_b)
            if ts_meta_b > 0 and budget_state is not None:
                if _current_budget_bytes() + ts_meta_b > eff_meta_budget:
                    audit_complete = False
                    if ca_m is not None:
                        ts_m["custom_attrs_compact"] = None
                        ts_m["_custom_attrs_truncated"] = True
                    if isinstance(bm_m, dict) and bm_ca_m is not None:
                        bm_m["custom_attrs_compact"] = None
                        bm_m["_custom_attrs_truncated"] = True
                else:
                    budget_state["compact_meta_bytes"] = int(budget_state.get("compact_meta_bytes", 0)) + ts_meta_b
            if isinstance(item, tuple):
                kept_orig_snaps.append(item)
            else:
                kept_extra_compact.append(item)

        # Combine `after_pair`, ALL original mutable containers, AND ALL original tensors (for popped tensor custom-attr containers!) into ONE unified root
        # BEFORE refcount auditing so intra-root references never trigger false external-retention hits.
        orig_mut_list: list[Any] = [om for _, _, om in (orig_mut_snaps or ())]
        orig_t_local: list[torch.Tensor] = list(orig_t_objs or ())
        if orig_mut_snaps is not None:
            orig_mut_snaps.clear()
        if orig_t_objs is not None:
            orig_t_objs.clear()
        audit_root: tuple[Any, ...] = (after_pair, tuple(orig_mut_list), tuple(orig_t_local))
        del after_pair, orig_mut_list, orig_t_local
        if _subtree_has_mutable_non_tensor(audit_root):
            can_rc, retained_objs = _detect_externally_retained_mutable_roots(audit_root)
            if not can_rc:
                audit_complete = False
            else:
                ret_np_base_memo: dict[int, Any] = {}
                ret_ro_roots: list[Any] = []
                for robj in retained_objs:
                    if id(robj) in retained_obj_ids:
                        continue
                    # Fast pre-check including compact imm tuple & edge allocations BEFORE allocating compact snapshots.
                    edge_st: dict[str, int] = {}
                    pre_non_t = _estimate_non_tensor_bytes(robj, _edge_stats=edge_st)
                    pre_edges_b = int(edge_st.get("edges", 0)) * 120
                    eff_ret_budget = max(history_budget_bytes(), 64 * 1024)
                    if _current_budget_bytes() + pre_non_t + pre_edges_b > eff_ret_budget:
                        audit_complete = False
                        break
                    ret_ca_tr = [False]
                    c_snap = _snapshot_container_structure_compact(
                        robj,
                        _storage_hash_memo=st_hash_memo,
                        _np_base_memo=ret_np_base_memo,
                        _ro_roots_out=ret_ro_roots,
                        _attr_budget_max=max(0, eff_ret_budget - _current_budget_bytes()),
                        _truncated_out=ret_ca_tr,
                    )
                    if ret_ca_tr[0]:
                        audit_complete = False
                    if budget_state is not None:
                        inc_st = budget_state["inc_st_bytes"]
                        inc_nt = budget_state["inc_seen_non_t"]
                        d_st, d_nt_ids, d_nt_sum = _budget_retained_delta(robj, c_snap, inc_st, inc_nt)
                        d_bytes = sum(d_st.values()) + d_nt_sum
                        if _current_budget_bytes() + d_bytes > eff_ret_budget:
                            audit_complete = False
                            break
                        budget_state.setdefault("retained_refs", []).append(robj)
                        budget_state.setdefault("retained_snaps", []).append(c_snap)
                        inc_st.update(d_st)
                        budget_state["inc_st_sum"] += sum(d_st.values())
                        inc_nt.update(d_nt_ids)
                        budget_state["inc_non_t_sum"] += d_nt_sum
                    retained_obj_ids.add(id(robj))
                    retained_containers.append((c_snap, robj))
                for _rr in ret_ro_roots:
                    if _rr.flags.writeable:
                        _rr.setflags(write=False)
                robj = c_snap = None
                del retained_objs
        # Drop `audit_root` completely BEFORE checking live UntypedStorage weakrefs so clean calls release immediately.
        del audit_root

        # Pin any externally retained Tensor/base wrappers AND UntypedStorage STILL ALIVE right after dropping `audit_root` (catches delayed metadata/grad/release mutation.)
        pinned_map = budget_state.setdefault("pinned_storages", {}) if budget_state is not None else {}
        pinned_t_map = budget_state.setdefault("pinned_tensors", {}) if budget_state is not None else {}
        for ts in [t_s for _, t_s, _ in kept_orig_snaps] + kept_extra_compact:
            tw_r = ts.get("weak_ref")
            live_tw = tw_r() if callable(tw_r) else None
            if live_tw is not None:
                tid_w = id(live_tw)
                if tid_w in pinned_t_map:
                    ts["_pinned_tensor"] = pinned_t_map[tid_w]
                elif budget_state is not None:
                    inc_st = budget_state["inc_st_bytes"]
                    inc_nt = budget_state["inc_seen_non_t"]
                    inc_pt = budget_state["inc_pinned_t_seen"]
                    d_st, d_nt_ids, d_nt_sum, d_pt_ids = _budget_pinned_tensor_delta(
                        live_tw, inc_st, inc_nt, inc_pt
                    )
                    d_bytes = sum(d_st.values()) + d_nt_sum
                    if _strong_pinned_budget_bytes() + d_bytes > history_budget_bytes():
                        audit_complete = False
                    else:
                        pinned_t_map[tid_w] = live_tw
                        inc_st.update(d_st)
                        budget_state["inc_st_sum"] += sum(d_st.values())
                        inc_nt.update(d_nt_ids)
                        budget_state["inc_non_t_sum"] += d_nt_sum
                        inc_pt.update(d_pt_ids)
                        ts["_pinned_tensor"] = live_tw
                else:
                    pinned_t_map[tid_w] = live_tw
                    ts["_pinned_tensor"] = live_tw
                del live_tw
            bm_s = ts.get("base_meta")
            if isinstance(bm_s, dict) and callable(bm_s.get("weak_ref")):
                live_bm = bm_s["weak_ref"]()
                if live_bm is not None:
                    bid_w = id(live_bm)
                    if bid_w in pinned_t_map:
                        bm_s["_pinned_base"] = pinned_t_map[bid_w]
                    elif budget_state is not None:
                        inc_st = budget_state["inc_st_bytes"]
                        inc_nt = budget_state["inc_seen_non_t"]
                        inc_pt = budget_state["inc_pinned_t_seen"]
                        d_st, d_nt_ids, d_nt_sum, d_pt_ids = _budget_pinned_tensor_delta(
                            live_bm, inc_st, inc_nt, inc_pt
                        )
                        d_bytes = sum(d_st.values()) + d_nt_sum
                        if _strong_pinned_budget_bytes() + d_bytes > history_budget_bytes():
                            audit_complete = False
                        else:
                            pinned_t_map[bid_w] = live_bm
                            inc_st.update(d_st)
                            budget_state["inc_st_sum"] += sum(d_st.values())
                            inc_nt.update(d_nt_ids)
                            budget_state["inc_non_t_sum"] += d_nt_sum
                            inc_pt.update(d_pt_ids)
                            bm_s["_pinned_base"] = live_bm
                    else:
                        pinned_t_map[bid_w] = live_bm
                        bm_s["_pinned_base"] = live_bm
                    del live_bm
            if not ts.get("storage_weakref_supported", False):
                audit_complete = False
                continue
            st_wref = ts.get("storage_weak_ref")
            live_st = st_wref() if callable(st_wref) else None
            if live_st is not None:
                stk = ts["real_storage_key"]
                if stk in pinned_map:
                    ts["_pinned_storage"] = pinned_map[stk]
                elif budget_state is not None:
                    inc_st = budget_state["inc_st_bytes"]
                    add_st_b = 0 if stk in inc_st else int(live_st.nbytes())
                    if _strong_pinned_budget_bytes() + add_st_b > history_budget_bytes():
                        audit_complete = False
                    else:
                        pinned_map[stk] = live_st
                        if stk not in inc_st:
                            inc_st[stk] = add_st_b
                            budget_state["inc_st_sum"] += add_st_b
                        ts["_pinned_storage"] = live_st
                else:
                    pinned_map[stk] = live_st
                    ts["_pinned_storage"] = live_st
                del live_st

        return {
            "compact": True,
            "audit_complete": audit_complete,
            "orig_tensor_snaps": kept_orig_snaps,
            "extra_tensor_snaps": kept_extra_compact,
            "retained_containers": retained_containers,
        }

    orig_m_objs = [om for _, _, om in (orig_mut_snaps or ())]
    if budget_state is not None:
        budget_state["strong_bytes"] = int(
            budget_state.get("strong_bytes", 0)
        ) + _estimate_strong_history_entry_bytes(
            after_pair, extra_orig_tensors=orig_t_objs, extra_orig_mutables=orig_m_objs
        )
    dc_memo = _dc_memo if _dc_memo is not None else {}
    t_clone_memo = _tensor_clone_memo if _tensor_clone_memo is not None else {}
    # Snapshot `after_pair` AND all original mutable objects (including popped containers/chains!) in ONE unified O(N) DAG pass so deep chains never suffer O(N^2) structural duplication.
    combined_strong_obj = (after_pair, tuple(orig_m_objs)) if orig_m_objs else after_pair
    return {
        "compact": False,
        "audit_complete": True,
        "tree_snap": _snapshot_input_state(
            combined_strong_obj,
            _dc_memo=dc_memo,
            _tensor_clone_memo=t_clone_memo,
            _storage_hash_memo=st_hash_memo,
            _allow_cycles=True,
        ),
        "tree_obj": combined_strong_obj,
        "orig_tensor_snaps": orig_snaps,
        "orig_mutable_snaps": list(orig_mut_snaps or []),
    }


def _history_entry_status(entry: dict[str, Any]) -> str:
    """Tri-state historical audit status: `'mutated'`, `'unverified'`, or `'clean'` (never treats unverified compact lifecycle as clean)."""
    if entry.get("compact"):
        saw_unverified = not bool(entry.get("audit_complete", True))
        for _, ts, _ in entry["orig_tensor_snaps"]:
            st = _compact_tensor_snapshot_status(ts)
            if st == "mutated":
                return "mutated"
            if st == "unverified":
                saw_unverified = True
        for ts in entry["extra_tensor_snaps"]:
            st = _compact_tensor_snapshot_status(ts)
            if st == "mutated":
                return "mutated"
            if st == "unverified":
                saw_unverified = True
        for c_snap, c_obj in entry.get("retained_containers", []):
            if _compact_container_structure_mutated(c_snap, c_obj):
                return "mutated"
        return "unverified" if saw_unverified else "clean"
    if _input_mutated(entry["tree_snap"], entry["tree_obj"]):
        return "mutated"
    for _, ts, orig_t in entry["orig_tensor_snaps"]:
        if _tensor_snapshot_mutated(ts, orig_t, check_real_identity=True):
            return "mutated"
    for _, ms, orig_m in entry.get("orig_mutable_snaps", []):
        if ms is not None and _input_mutated(ms, orig_m, check_real_identity=True, _is_root=False):
            return "mutated"
    return "clean"


def _history_entry_mutated(entry: dict[str, Any]) -> bool:
    return _history_entry_status(entry) == "mutated"
