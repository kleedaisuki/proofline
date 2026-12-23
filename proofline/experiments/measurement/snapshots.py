"""Retain input values, hidden tensor bases and contents for post-call verification."""

from __future__ import annotations

import collections
import copy
import hashlib
import struct
import sys
import types
import weakref
from typing import Any

import torch
import torch.nn as nn

from proofline.experiments.measurement.copy_policy import (
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
    _clone_ndarray_preserve_layout,
    _is_exact_immutable_scalar,
    _is_strictly_immutable,
    _serialize_np_dtype_metadata_safe,
)
from proofline.experiments.measurement.frozen import (
    _typed_key,
)
from proofline.experiments.measurement.inspection import (
    _iter_instance_attr_items,
    _object_has_custom_instance_attrs_or_slots,
    _static_deque_maxlen,
    _static_dict_items,
    _static_namedtuple_fields,
    _static_seq_iter,
)
from proofline.experiments.measurement.reachability import (
    _collect_all_reachable_ndarrays,
)
from proofline.experiments.measurement.storage import (
    _CloneMemo,
    _snapshot_clone,
    _storage_identity_key,
)
from proofline.experiments.policy import history_budget_bytes, parity_chunk_elements


def _safe_tensor_version(t: torch.Tensor) -> int | None:
    try:
        return int(t._version)
    except RuntimeError:
        return None


def _collect_other_internal_aliases(
    obj: Any,
    seen_obj: dict[int, int],
    *,
    _active: set[int] | None = None,
    _expanded: set[int] | None = None,
    collect_refs: list[Any] | None = None,
) -> list[tuple[Any, ...]]:
    """Capture full recursive internal object alias topology AND real object IDs inside non-container custom input leaves in O(nodes)."""
    expanded = _expanded if _expanded is not None else set()
    rows: list[tuple[Any, ...]] = []
    if _is_exact_immutable_scalar(obj) or isinstance(obj, (type, types.ModuleType)):
        return rows

    def _visit_child(prefix: tuple[Any, ...], val: Any) -> None:
        if _is_exact_immutable_scalar(val) or isinstance(val, (type, types.ModuleType)):
            return
        vid = id(val)
        if vid not in seen_obj:
            seen_obj[vid] = len(seen_obj)
        rows.append((*prefix, type(val).__qualname__, seen_obj[vid], vid))
        if collect_refs is not None:
            collect_refs.append(val)
        if vid in expanded:
            return
        expanded.add(vid)
        _expand_node(prefix, val)

    def _expand_node(prefix: tuple[Any, ...], cur: Any) -> None:
        if torch.is_tensor(cur):
            if _object_has_custom_instance_attrs_or_slots(cur):
                for ak, av in sorted(
                    _iter_instance_attr_items(cur, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    _visit_child((*prefix, "t_attr", str(ak)), av)
            return
        if isinstance(cur, (list, tuple, collections.deque)):
            for idx, it in enumerate(_static_seq_iter(cur)):
                _visit_child((*prefix, "seq", idx), it)
            if type(cur) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(cur):
                for ak, av in sorted(
                    _iter_instance_attr_items(cur, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    _visit_child((*prefix, "c_attr", str(ak)), av)
            return
        if isinstance(cur, (set, frozenset)):
            for idx, it in enumerate(_static_seq_iter(cur)):
                _visit_child((*prefix, "set", idx), it)
            if type(cur) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(cur):
                for ak, av in sorted(
                    _iter_instance_attr_items(cur, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    _visit_child((*prefix, "c_attr", str(ak)), av)
            return
        if isinstance(cur, dict):
            for idx, (dk_i, dv_i) in enumerate(_static_dict_items(cur)):
                if not _is_exact_immutable_scalar(dk_i):
                    _visit_child((*prefix, "dk", idx), dk_i)
                dk_tag = (type(dk_i).__qualname__, repr(dk_i)) if _is_exact_immutable_scalar(dk_i) else ("obj", idx)
                _visit_child((*prefix, "dv", idx, dk_tag), dv_i)
            if type(cur) not in _EXACT_STD_DICT_CONTAINERS and _object_has_custom_instance_attrs_or_slots(cur):
                for ak, av in sorted(
                    _iter_instance_attr_items(cur, skip_nn_internal=False), key=lambda kv: str(kv[0])
                ):
                    _visit_child((*prefix, "c_attr", str(ak)), av)
            return
        for ak, av in sorted(_iter_instance_attr_items(cur, skip_nn_internal=False), key=lambda kv: str(kv[0])):
            _visit_child((*prefix, "attr", str(ak)), av)

    oid = id(obj)
    if oid in expanded:
        return rows
    expanded.add(oid)
    _expand_node((), obj)
    return rows


def _other_internal_aliases_match(
    before_rows: list[tuple[Any, ...]],
    after_obj: Any,
    seen_b_aid: dict[int, int],
    seen_obj: dict[int, int],
    *,
    check_real_identity: bool = True,
) -> bool:
    """Verify internal object alias topology AND (when `check_real_identity=True`) real sub-object identity inside a custom leaf."""
    after_rows = _collect_other_internal_aliases(after_obj, seen_obj)
    if len(before_rows) != len(after_rows):
        return False
    for b_row, a_row in zip(before_rows, after_rows):
        if len(b_row) != len(a_row) or len(b_row) < 2 or b_row[:-2] != a_row[:-2]:
            return False
        b_sub_aid, b_real_id = b_row[-2], b_row[-1]
        a_sub_aid, a_real_id = a_row[-2], a_row[-1]
        if check_real_identity and b_real_id != a_real_id:
            return False
        if b_sub_aid not in seen_b_aid:
            seen_b_aid[b_sub_aid] = len(seen_b_aid)
        if seen_b_aid[b_sub_aid] != a_sub_aid:
            return False
    return True


class _CompactAttrBudgetExceeded(Exception):
    pass


def _snapshot_tensor_custom_attrs_compact(
    t: torch.Tensor,
    *,
    max_bytes: int | None = None,
    _budget_acc: list[int] | None = None,
    _seen_cost: set[int] | None = None,
    _truncated_out: list[bool] | None = None,
) -> list[tuple[str, Any]] | None:
    """Capture a lightweight O(nodes) DAG-memoized, clone-free, weakref-safe post-call signature of custom Python attrs/slots on `t`."""
    if not _object_has_custom_instance_attrs_or_slots(t):
        return None
    active: set[int] = {id(t)}
    done_memo: set[int] = set()
    b_acc = _budget_acc if _budget_acc is not None else [0]
    s_cost = _seen_cost if _seen_cost is not None else set()

    def _charge(n_b: int) -> None:
        if max_bytes is not None:
            cur = b_acc[0] + n_b
            b_acc[0] = cur
            if cur > max_bytes:
                raise _CompactAttrBudgetExceeded()

    def _sig(v: Any) -> Any:
        if torch.is_tensor(v):
            vid = id(v)
            if vid in active:
                _charge(64)
                return ("tensor_cycle", vid)
            if vid in done_memo:
                _charge(64)
                return ("tensor_dag_ref", vid)
            if vid not in s_cost:
                s_cost.add(vid)
                _charge(1024)
            else:
                _charge(64)
            st_k = _storage_identity_key(v) or ("fallback", vid, str(v.device))
            raw_st = v.untyped_storage()
            sub_a = None
            grad_sig = None
            active.add(vid)
            try:
                if v.grad is not None:
                    grad_sig = _sig(v.grad)
                if _object_has_custom_instance_attrs_or_slots(v):
                    sub_a = [
                        (str(k_s), _sig(v_s))
                        for k_s, v_s in sorted(
                            _iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])
                        )
                    ]
            finally:
                active.discard(vid)
            done_memo.add(vid)
            return (
                "tensor",
                vid,
                st_k,
                v.dtype,
                tuple(v.shape),
                tuple(v.stride()),
                int(v.storage_offset()),
                bool(v.is_conj()),
                bool(v.is_neg()),
                bool(type(v) is nn.Parameter),
                bool(v.requires_grad),
                bool(v._base is not None),
                _safe_tensor_version(v),
                _tensor_content_sha256(v),
                int(raw_st.nbytes()),
                _storage_raw_sha256(raw_st),
                grad_sig,
                sub_a,
            )
        if _is_exact_immutable_scalar(v):
            if type(v) is float:
                _charge(128)
                return ("float", struct.pack("!d", v))
            if type(v) is complex:
                _charge(128)
                return ("complex", struct.pack("!d", v.real), struct.pack("!d", v.imag))
            _charge(128 + (len(v) if isinstance(v, (bytes, str)) else 0))
            return ("scalar", type(v), v)
        vid = id(v)
        if vid in active:
            _charge(64)
            return ("cycle", type(v), vid)
        if vid in done_memo:
            _charge(64)
            return ("dag_ref", type(v), vid)
        if vid not in s_cost:
            s_cost.add(vid)
            _charge(256)
        else:
            _charge(64)

        def _container_cattrs_sig(obj_c: Any) -> Any:
            if type(obj_c) in (tuple, list, collections.deque, set, frozenset, dict, bytearray):
                return None
            if not _object_has_custom_instance_attrs_or_slots(obj_c):
                return None
            return tuple(
                (str(k_s), _sig(v_s))
                for k_s, v_s in sorted(
                    _iter_instance_attr_items(obj_c, skip_nn_internal=False), key=lambda kv: str(kv[0])
                )
            )

        active.add(vid)
        try:
            if isinstance(v, (tuple, list, collections.deque)):
                res_s: Any = (
                    "seq",
                    type(v),
                    getattr(v, "_fields", None),
                    getattr(v, "maxlen", None) if isinstance(v, collections.deque) else None,
                    vid,
                    tuple(_sig(x) for x in _static_seq_iter(v)),
                    _container_cattrs_sig(v),
                )
            elif isinstance(v, (set, frozenset)):
                res_s = (
                    "set",
                    type(v),
                    vid,
                    tuple(sorted(repr(_sig(x)) for x in _static_seq_iter(v))),
                    _container_cattrs_sig(v),
                )
            elif isinstance(v, dict):
                res_s = (
                    "dict",
                    type(v),
                    v.default_factory if isinstance(v, collections.defaultdict) else None,
                    vid,
                    tuple((_sig(k), _sig(val_d)) for k, val_d in _static_dict_items(v)),
                    _container_cattrs_sig(v),
                )
            elif isinstance(v, bytearray):
                res_s = (
                    "bytearray",
                    type(v),
                    vid,
                    len(v),
                    hashlib.sha256(bytes(v)).hexdigest(),
                    _container_cattrs_sig(v),
                )
            else:
                np_mod = sys.modules.get("numpy")
                if np_mod is not None and isinstance(v, np_mod.ndarray):
                    res_s = ("ndarray", vid, _np_ndarray_compact_sig(v, np_mod))
                else:
                    sub_items = tuple(
                        (str(k_s), _sig(v_s))
                        for k_s, v_s in sorted(
                            _iter_instance_attr_items(v, skip_nn_internal=False), key=lambda kv: str(kv[0])
                        )
                    )
                    res_s = ("obj", type(v), vid, sub_items)
        finally:
            active.discard(vid)
        done_memo.add(vid)
        return res_s

    try:
        return [
            (str(ak), _sig(av))
            for ak, av in sorted(_iter_instance_attr_items(t, skip_nn_internal=False), key=lambda kv: str(kv[0]))
        ]
    except _CompactAttrBudgetExceeded:
        if _truncated_out is not None:
            _truncated_out[0] = True
        return None


def _ndarray_content_sha256(arr: Any, np_mod: Any) -> str:
    """Compute SHA-256 of ndarray raw logical bytes without materializing huge 0-stride broadcasts."""
    if arr.dtype.hasobject:
        return repr(arr)
    if arr.size == 0:
        return hashlib.sha256().hexdigest()
    h = hashlib.sha256()
    if getattr(arr.dtype, "names", None):
        dt_fields = arr.dtype.fields or {}
        st_sig = tuple(
            (fn_s, int(dt_fields[fn_s][1]), str(dt_fields[fn_s][0].str))
            for fn_s in arr.dtype.names
            if fn_s in dt_fields
        )
        h.update(
            f"npstruct:{tuple(int(d) for d in arr.shape)}:{int(arr.dtype.itemsize)}:{st_sig!r}:".encode("utf-8")
        )
        for fn_s in arr.dtype.names:
            h.update(
                fn_s.encode("utf-8")
                + b"\x00"
                + _ndarray_content_sha256(arr[fn_s], np_mod).encode("ascii")
                + b"\x00"
            )
        return h.hexdigest()
    sub = arr
    if sub.size > 1 and any(d > 1 and s == 0 for d, s in zip(sub.shape, sub.strides)):
        h.update(
            f"npzstride:{tuple(int(d) for d in sub.shape)}:{tuple(int(s) for s in sub.strides)}:".encode("ascii")
        )
        idx_sl = tuple(slice(0, 1) if (d > 1 and s == 0) else slice(None) for d, s in zip(sub.shape, sub.strides))
        sub = sub[idx_sl]
    _CHUNK_ELEMS: int = parity_chunk_elements()

    def _feed_np(cur: Any) -> None:
        if cur.size > 2 * _CHUNK_ELEMS:
            for ax, d_sz in enumerate(cur.shape):
                if d_sz > 1:
                    sub_stride = max(1, cur.size // d_sz)
                    step = max(1, _CHUNK_ELEMS // sub_stride)
                    if step < d_sz:
                        base_sl = [slice(None)] * cur.ndim
                        for off in range(0, d_sz, step):
                            base_sl[ax] = slice(off, min(d_sz, off + step))
                            _feed_np(cur[tuple(base_sl)])
                        return
        h.update(memoryview(np_mod.ascontiguousarray(cur).view(np_mod.uint8).reshape(-1)))

    _feed_np(sub)
    return h.hexdigest()


def _np_ndarray_compact_sig(arr: Any, np_mod: Any) -> tuple[Any, ...]:
    """Compact signature covering ndarray layout, writeable/aligned/contiguous flags, visible payload, and root `.base` bytes/storage."""
    vis_digest = _ndarray_content_sha256(arr, np_mod)
    root_np = arr
    seen_nb: set[int] = {id(arr)}
    while getattr(root_np, "base", None) is not None:
        nxt_b = root_np.base
        if id(nxt_b) in seen_nb:
            break
        seen_nb.add(id(nxt_b))
        root_np = nxt_b
    root_sig: Any = None
    if root_np is not arr:
        if torch.is_tensor(root_np):
            try:
                raw_rs = root_np.untyped_storage()
                root_sig = (
                    "tensor_root",
                    int(raw_rs.nbytes()),
                    _storage_raw_sha256(raw_rs),
                    bool(root_np.requires_grad),
                )
            except Exception:
                root_sig = ("tensor_root_id", id(root_np))
        elif isinstance(root_np, np_mod.ndarray):
            r_dig = _ndarray_content_sha256(root_np, np_mod)
            root_sig = (
                "np_root",
                tuple(root_np.shape),
                str(root_np.dtype),
                tuple(int(s) for s in root_np.strides),
                bool(root_np.flags.writeable),
                bool(root_np.flags.aligned),
                r_dig,
            )
        elif isinstance(root_np, (bytes, bytearray, memoryview)):
            try:
                root_sig = ("buf_root", hashlib.sha256(bytes(root_np)).hexdigest())
            except Exception:
                root_sig = ("buf_root_id", id(root_np))
    return (
        type(arr),
        tuple(arr.shape),
        str(arr.dtype),
        arr.dtype.byteorder,
        _serialize_np_dtype_metadata_safe(arr.dtype),
        tuple(int(s) for s in arr.strides),
        bool(arr.flags.writeable),
        bool(arr.flags.aligned),
        bool(arr.flags.c_contiguous),
        bool(arr.flags.f_contiguous),
        bool(arr.base is not None),
        vis_digest,
        root_sig,
    )


def _grad_compact_sig(g: torch.Tensor | None) -> tuple[Any, ...] | None:
    """Identity, layout, storage, flags, version, and content signature for `.grad` compact audit."""
    if g is None:
        return None
    return (
        id(g),
        _storage_identity_key(g) or ("fallback", id(g), str(g.device)),
        g.dtype,
        tuple(g.shape),
        tuple(g.stride()),
        int(g.storage_offset()),
        bool(g.is_conj()),
        bool(g.is_neg()),
        bool(g.requires_grad),
        _tensor_content_sha256(g),
        _safe_tensor_version(g),
    )


def _snapshot_hidden_base_meta(
    t: torch.Tensor,
    *,
    compact: bool,
    _storage_hash_memo: dict[tuple[Any, ...], tuple[int, str]] | None = None,
    _attr_budget_max: int | None = None,
    _attr_budget_acc: list[int] | None = None,
    _attr_seen_cost: set[int] | None = None,
) -> dict[str, Any] | None:
    """Capture live metadata, storage identity/hash, & custom Python attrs of a tensor's hidden `_base` root."""
    ob = t._base
    if ob is None:
        return None
    ob_raw_st = ob.untyped_storage()
    ob_st_k = _storage_identity_key(ob) or ("fallback", id(ob), str(ob.device))
    st_memo = _storage_hash_memo if _storage_hash_memo is not None else {}
    ob_st_pair = st_memo.get(ob_st_k)
    if ob_st_pair is None:
        ob_st_pair = (int(ob_raw_st.nbytes()), _storage_raw_sha256(ob_raw_st))
        st_memo[ob_st_k] = ob_st_pair
    meta: dict[str, Any] = {
        "real_obj_id": id(ob),
        "real_storage_key": ob_st_k,
        "storage_nbytes": ob_st_pair[0],
        "storage_sha256": ob_st_pair[1],
        "dtype": ob.dtype,
        "shape": tuple(ob.shape),
        "stride": tuple(ob.stride()),
        "offset": int(ob.storage_offset()),
        "is_conj": bool(ob.is_conj()),
        "is_neg": bool(ob.is_neg()),
        "is_parameter": bool(type(ob) is nn.Parameter),
        "requires_grad": bool(ob.requires_grad),
        "has_grad": bool(ob.grad is not None),
        "grad_sha256": _tensor_content_sha256(ob.grad) if ob.grad is not None else None,
        "grad_compact_sig": _grad_compact_sig(ob.grad),
        "version": _safe_tensor_version(ob),
        "custom_attrs_compact": None,
    }
    _bm_tr = [False]
    meta["custom_attrs_compact"] = _snapshot_tensor_custom_attrs_compact(
        ob,
        max_bytes=_attr_budget_max,
        _budget_acc=_attr_budget_acc,
        _seen_cost=_attr_seen_cost,
        _truncated_out=_bm_tr,
    )
    if _bm_tr[0]:
        meta["_custom_attrs_truncated"] = True
    if not compact:
        meta["_obj_ref"] = ob
        meta["_storage_ref"] = ob_raw_st
    else:
        meta["weak_ref"] = weakref.ref(ob)
    return meta


def _hidden_base_tensor_mutated(
    b_base_meta: dict[str, Any],
    ob: torch.Tensor,
    *,
    check_real_identity: bool,
    _checked_st_hashes: dict[tuple[Any, ...], tuple[int, str]] | None = None,
) -> bool:
    """Verify a live hidden `_base` tensor against its captured metadata, storage identity/SHA-256, & custom attrs (shared across live views and pinned bases)."""
    if check_real_identity and id(ob) != b_base_meta["real_obj_id"]:
        return True
    ob_st_k = _storage_identity_key(ob) or ("fallback", id(ob), str(ob.device))
    if check_real_identity and "real_storage_key" in b_base_meta and ob_st_k != b_base_meta["real_storage_key"]:
        return True
    if "storage_nbytes" in b_base_meta or "storage_sha256" in b_base_meta:
        hm = _checked_st_hashes if _checked_st_hashes is not None else {}
        ob_pair = hm.get(ob_st_k)
        if ob_pair is None:
            ob_raw_st = ob.untyped_storage()
            ob_pair = (int(ob_raw_st.nbytes()), _storage_raw_sha256(ob_raw_st))
            hm[ob_st_k] = ob_pair
        if "storage_nbytes" in b_base_meta and ob_pair[0] != b_base_meta["storage_nbytes"]:
            return True
        if "storage_sha256" in b_base_meta and ob_pair[1] != b_base_meta["storage_sha256"]:
            return True
    if (
        ob.dtype != b_base_meta["dtype"]
        or tuple(ob.shape) != b_base_meta["shape"]
        or tuple(ob.stride()) != b_base_meta["stride"]
        or int(ob.storage_offset()) != b_base_meta["offset"]
        or bool(ob.is_conj()) != b_base_meta["is_conj"]
        or bool(ob.is_neg()) != b_base_meta["is_neg"]
        or bool(type(ob) is nn.Parameter) != b_base_meta["is_parameter"]
        or bool(ob.requires_grad) != b_base_meta["requires_grad"]
        or bool(ob.grad is not None) != b_base_meta.get("has_grad", False)
        or (ob.grad is not None and _grad_compact_sig(ob.grad) != b_base_meta.get("grad_compact_sig"))
        or (check_real_identity and _safe_tensor_version(ob) != b_base_meta["version"])
    ):
        return True
    if b_base_meta.get("_custom_attrs_truncated"):
        return False
    _ca_tr_b = [False]
    cur_ca = _snapshot_tensor_custom_attrs_compact(
        ob, max_bytes=max(history_budget_bytes(), 64 * 1024), _truncated_out=_ca_tr_b
    )
    if _ca_tr_b[0]:
        return True
    b_ca = b_base_meta.get("custom_attrs_compact")
    if not check_real_identity:
        return (cur_ca is None) != (b_ca is None)
    return cur_ca != b_ca


def _hidden_base_mutated(
    b_base_meta: dict[str, Any] | None,
    after_t: torch.Tensor,
    *,
    check_real_identity: bool,
    _checked_st_hashes: dict[tuple[Any, ...], tuple[int, str]] | None = None,
) -> bool:
    """Compare live hidden `_base` metadata, storage identity/SHA-256, & custom Python attrs against snapshot."""
    ob = after_t._base
    if b_base_meta is None:
        return ob is not None
    if ob is None:
        return True
    return _hidden_base_tensor_mutated(
        b_base_meta,
        ob,
        check_real_identity=check_real_identity,
        _checked_st_hashes=_checked_st_hashes,
    )


def _snapshot_input_state(
    obj: Any,
    _seen_obj: dict[int, int] | None = None,
    _seen_st: dict[tuple[Any, ...], int] | None = None,
    _active: set[int] | None = None,
    _dc_memo: dict[int, Any] | None = None,
    _tensor_clone_memo: _CloneMemo | None = None,
    _seen_base: dict[int, int] | None = None,
    _storage_hash_memo: dict[tuple[Any, ...], tuple[int, str]] | None = None,
    _snap_done: set[int] | None = None,
    _allow_cycles: bool = False,
) -> Any:
    """Capture exact tensor bits + full storage capacity/SHA-256 (memoized per storage/object to stay O(nodes) on deep DAGs.), layout, `_base` group, requires_grad, Parameter class, custom attrs, version, dict keys, deque/set/container structure, object/storage/subobject alias classes, AND live object/storage refs."""
    seen_obj = _seen_obj if _seen_obj is not None else {}
    seen_st = _seen_st if _seen_st is not None else {}
    active = _active if _active is not None else set()
    dc_memo = _dc_memo if _dc_memo is not None else {}
    t_clone_memo = _tensor_clone_memo if _tensor_clone_memo is not None else {}
    seen_base = _seen_base if _seen_base is not None else {}
    st_hash_memo = _storage_hash_memo if _storage_hash_memo is not None else {}
    snap_done = _snap_done if _snap_done is not None else set()
    if _seen_obj is None:
        np_mod_pre = sys.modules.get("numpy")
        if np_mod_pre is not None:
            nd_base_memo_s: dict[int, Any] = {}
            ro_roots_s: list[Any] = []
            for _nd_s in _collect_all_reachable_ndarrays(obj):
                _nid_s = id(_nd_s)
                if type(_nd_s) is np_mod_pre.ndarray and (not _nd_s.dtype.hasobject) and _nid_s not in dc_memo:
                    dc_memo[_nid_s] = _clone_ndarray_preserve_layout(
                        _nd_s,
                        allow_broadcast_fallback=True,
                        _base_memo=nd_base_memo_s,
                        _ro_roots_out=ro_roots_s,
                    )
            for _rr_s in ro_roots_s:
                if _rr_s.flags.writeable:
                    _rr_s.setflags(write=False)
    oid = id(obj)
    if oid not in seen_obj:
        seen_obj[oid] = len(seen_obj)
    alias_id = seen_obj[oid]

    if torch.is_tensor(obj):
        if oid in active:
            return {"_t": "tensor_cycle", "alias_id": alias_id, "real_obj_id": oid}
        if oid in snap_done:
            return {"_t": "alias_ref", "alias_id": alias_id, "real_obj_id": oid}
        tc: torch.Tensor = _snapshot_clone(obj, t_clone_memo)
        dc_memo[oid] = tc
        raw_st = obj.untyped_storage()
        st_k = _storage_identity_key(obj) or ("fallback", oid, str(obj.device))
        if st_k not in seen_st:
            seen_st[st_k] = len(seen_st)
        st_pair = st_hash_memo.get(st_k)
        if st_pair is None:
            st_pair = (int(raw_st.nbytes()), _storage_raw_sha256(raw_st))
            st_hash_memo[st_k] = st_pair
        base_root = obj._base if obj._base is not None else obj
        bid = id(base_root)
        if bid not in seen_base:
            seen_base[bid] = len(seen_base)
        custom_attrs_snap: list[tuple[str, Any]] | None = None
        if _object_has_custom_instance_attrs_or_slots(obj):
            active.add(oid)
            try:
                custom_attrs_snap = [
                    (
                        str(ak),
                        _snapshot_input_state(
                            av,
                            seen_obj,
                            seen_st,
                            active,
                            dc_memo,
                            t_clone_memo,
                            seen_base,
                            st_hash_memo,
                            snap_done,
                            _allow_cycles=_allow_cycles,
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
            "_t": "tensor",
            "alias_id": alias_id,
            "real_obj_id": oid,
            "_obj_ref": obj,
            "storage_alias_id": seen_st[st_k],
            "real_storage_key": st_k,
            # Hold storage & object references until snapshot disposal to prevent allocator/object-id ABA reuse.
            "_storage_ref": raw_st,
            "storage_nbytes": st_pair[0],
            "storage_sha256": st_pair[1],
            "dtype": obj.dtype,
            "shape": tuple(obj.shape),
            "stride": tuple(obj.stride()),
            "offset": int(obj.storage_offset()),
            "is_conj": bool(obj.is_conj()),
            "is_neg": bool(obj.is_neg()),
            "is_view": bool(obj._base is not None),
            "base_group_id": seen_base[bid],
            "base_meta": _snapshot_hidden_base_meta(obj, compact=False, _storage_hash_memo=st_hash_memo),
            "is_parameter": bool(type(obj) is nn.Parameter),
            "requires_grad": bool(obj.requires_grad),
            "has_grad": bool(obj.grad is not None),
            "grad_snap": (
                _snapshot_input_state(
                    obj.grad,
                    seen_obj,
                    seen_st,
                    active,
                    dc_memo,
                    t_clone_memo,
                    seen_base,
                    st_hash_memo,
                    snap_done,
                    _allow_cycles=_allow_cycles,
                )
                if obj.grad is not None
                else None
            ),
            "version": _safe_tensor_version(obj),
            "custom_attrs": custom_attrs_snap,
            "data": tc,
        }
    if isinstance(obj, (tuple, list, collections.deque, set, frozenset, dict)):
        if oid in active:
            if _allow_cycles:
                return {"_t": "cycle", "alias_id": alias_id, "real_obj_id": oid}
            raise ValueError("Cyclic input containers are not supported in benchmark_pair.")
        if oid in snap_done:
            return {"_t": "alias_ref", "alias_id": alias_id, "real_obj_id": oid}
        active.add(oid)
        try:

            def _sub_cattrs() -> list[tuple[str, Any]] | None:
                is_exact = (
                    (type(obj) in _EXACT_STD_DICT_CONTAINERS)
                    if isinstance(obj, dict)
                    else (type(obj) in _EXACT_STD_SEQ_CONTAINERS)
                )
                if is_exact or not _object_has_custom_instance_attrs_or_slots(obj):
                    return None
                return [
                    (
                        str(ak),
                        _snapshot_input_state(
                            av,
                            seen_obj,
                            seen_st,
                            active,
                            dc_memo,
                            t_clone_memo,
                            seen_base,
                            st_hash_memo,
                            snap_done,
                            _allow_cycles=_allow_cycles,
                        ),
                    )
                    for ak, av in sorted(
                        _iter_instance_attr_items(obj, skip_nn_internal=False), key=lambda kv: str(kv[0])
                    )
                ]

            if isinstance(obj, tuple):
                out_s: dict[str, Any] = {
                    "_t": "tuple",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "_obj_ref": obj,
                    "cls": type(obj),
                    "fields": _static_namedtuple_fields(type(obj)),
                    "items": tuple(
                        _snapshot_input_state(
                            v,
                            seen_obj,
                            seen_st,
                            active,
                            dc_memo,
                            t_clone_memo,
                            seen_base,
                            st_hash_memo,
                            snap_done,
                            _allow_cycles=_allow_cycles,
                        )
                        for v in _static_seq_iter(obj)
                    ),
                }
                ca = _sub_cattrs()
                if ca is not None:
                    out_s["custom_attrs"] = ca
                snap_done.add(oid)
                return out_s
            if isinstance(obj, list):
                out_s = {
                    "_t": "list",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "_obj_ref": obj,
                    "cls": type(obj),
                    "items": [
                        _snapshot_input_state(
                            v,
                            seen_obj,
                            seen_st,
                            active,
                            dc_memo,
                            t_clone_memo,
                            seen_base,
                            st_hash_memo,
                            snap_done,
                            _allow_cycles=_allow_cycles,
                        )
                        for v in _static_seq_iter(obj)
                    ],
                }
                ca = _sub_cattrs()
                if ca is not None:
                    out_s["custom_attrs"] = ca
                snap_done.add(oid)
                return out_s
            if isinstance(obj, collections.deque):
                out_s = {
                    "_t": "deque",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "_obj_ref": obj,
                    "cls": type(obj),
                    "maxlen": _static_deque_maxlen(obj),
                    "items": [
                        _snapshot_input_state(
                            v,
                            seen_obj,
                            seen_st,
                            active,
                            dc_memo,
                            t_clone_memo,
                            seen_base,
                            st_hash_memo,
                            snap_done,
                            _allow_cycles=_allow_cycles,
                        )
                        for v in _static_seq_iter(obj)
                    ],
                }
                ca = _sub_cattrs()
                if ca is not None:
                    out_s["custom_attrs"] = ca
                snap_done.add(oid)
                return out_s
            if isinstance(obj, (set, frozenset)):
                elems = list(_static_seq_iter(obj))
                out_s = {
                    "_t": "set" if isinstance(obj, set) else "frozenset",
                    "alias_id": alias_id,
                    "real_obj_id": oid,
                    "_obj_ref": obj,
                    "cls": type(obj),
                    "items": [
                        _snapshot_input_state(
                            v,
                            seen_obj,
                            seen_st,
                            active,
                            dc_memo,
                            t_clone_memo,
                            seen_base,
                            st_hash_memo,
                            snap_done,
                            _allow_cycles=_allow_cycles,
                        )
                        for v in elems
                    ],
                    "typed_keys": [_typed_key(v) for v in elems],
                }
                ca = _sub_cattrs()
                if ca is not None:
                    out_s["custom_attrs"] = ca
                snap_done.add(oid)
                return out_s
            out_s = {
                "_t": "dict",
                "alias_id": alias_id,
                "real_obj_id": oid,
                "_obj_ref": obj,
                "cls": type(obj),
                "default_factory": obj.default_factory if isinstance(obj, collections.defaultdict) else None,
                "items": [
                    (
                        _snapshot_input_state(
                            k,
                            seen_obj,
                            seen_st,
                            active,
                            dc_memo,
                            t_clone_memo,
                            seen_base,
                            st_hash_memo,
                            snap_done,
                            _allow_cycles=_allow_cycles,
                        ),
                        _snapshot_input_state(
                            v,
                            seen_obj,
                            seen_st,
                            active,
                            dc_memo,
                            t_clone_memo,
                            seen_base,
                            st_hash_memo,
                            snap_done,
                            _allow_cycles=_allow_cycles,
                        ),
                    )
                    for k, v in _static_dict_items(obj)
                ],
            }
            ca = _sub_cattrs()
            if ca is not None:
                out_s["custom_attrs"] = ca
            snap_done.add(oid)
            return out_s
        finally:
            active.discard(oid)
    if not _is_exact_immutable_scalar(obj):
        if _allow_cycles and oid in active:
            return {"_t": "cycle", "alias_id": alias_id, "real_obj_id": oid}
        if oid in snap_done:
            return {"_t": "alias_ref", "alias_id": alias_id, "real_obj_id": oid}
        snap_done.add(oid)
    sub_refs_o: list[Any] = []
    sub_aliases_o = _collect_other_internal_aliases(obj, seen_obj, collect_refs=sub_refs_o)
    np_snap = sys.modules.get("numpy")
    val_snap = (
        (dc_memo[oid] if oid in dc_memo else _clone_ndarray_preserve_layout(obj, allow_broadcast_fallback=True))
        if (np_snap is not None and type(obj) is np_snap.ndarray)
        else copy.deepcopy(obj, dc_memo)
    )
    sub_mut_snaps: list[dict[str, Any]] = []
    seen_sub_m: set[int] = {oid}
    for s_row, s_ref in zip(sub_aliases_o, sub_refs_o):
        sr_id = id(s_ref)
        if (
            sr_id in seen_sub_m
            or torch.is_tensor(s_ref)
            or _is_strictly_immutable(s_ref)
            or s_ref is None
            or isinstance(s_ref, (type, types.ModuleType))
        ):
            continue
        seen_sub_m.add(sr_id)
        if sr_id in dc_memo:
            sr_val_snap = dc_memo[sr_id]
        elif np_snap is not None and type(s_ref) is np_snap.ndarray:
            sr_val_snap = _clone_ndarray_preserve_layout(s_ref, allow_broadcast_fallback=True)
        else:
            try:
                sr_val_snap = copy.deepcopy(s_ref, dc_memo)
            except Exception:
                sr_val_snap = s_ref
        sub_mut_entry: dict[str, Any] = {
            "_t": "other",
            "alias_id": s_row[-2],
            "real_obj_id": sr_id,
            "_obj_ref": s_ref,
            "cls": type(s_ref),
            "val": sr_val_snap,
        }
        if np_snap is not None and type(s_ref) is np_snap.ndarray:
            sub_mut_entry["np_sig"] = _np_ndarray_compact_sig(s_ref, np_snap)
        sub_mut_snaps.append(sub_mut_entry)
    out_other_s: dict[str, Any] = {
        "_t": "other",
        "alias_id": alias_id,
        "real_obj_id": oid,
        "_obj_ref": obj,
        "cls": type(obj),
        "val": val_snap,
        "sub_aliases": sub_aliases_o,
        "_sub_refs": sub_refs_o,
        "sub_mut_snaps": sub_mut_snaps,
    }
    if np_snap is not None and type(obj) is np_snap.ndarray:
        out_other_s["np_sig"] = _np_ndarray_compact_sig(obj, np_snap)
    return out_other_s


def _hash_u8_chunks(u8: torch.Tensor) -> str:
    h = hashlib.sha256()
    chunk = 4 * 1024 * 1024
    n_b = int(u8.numel())
    on_cpu = u8.device.type == "cpu"
    for off in range(0, n_b, chunk):
        # Copy each <=4 MiB chunk before `.numpy()` so CPU UntypedStorage.resizable() is NEVER cleared by NumPy buffer sharing.
        sl = u8[off : off + chunk].clone() if on_cpu else u8[off : off + chunk].cpu()
        try:
            chunk_b = sl.numpy().tobytes()
        except Exception:
            chunk_b = bytes(sl.tolist())
        h.update(chunk_b)
    return h.hexdigest()


def _tensor_content_sha256(t: torch.Tensor) -> str:
    """Compute a 32-byte SHA-256 digest of logical raw tensor bits (distinguishes +0.0/-0.0, NaN payloads, non-unit-stride singletons, & large 0-stride views)."""
    if t.numel() == 0:
        return hashlib.sha256().hexdigest()
    h = hashlib.sha256()
    t_sub = t
    if t_sub.numel() > 1 and t_sub.layout == torch.strided:
        sh_t, st_t = t_sub.shape, t_sub.stride()
        if any(s == 0 for d, s in zip(sh_t, st_t) if d > 1):
            h.update(f"zstride:{tuple(sh_t)}:{tuple(st_t)}:".encode("ascii"))
            for ax, (d, s) in enumerate(zip(sh_t, st_t)):
                if d > 1 and s == 0:
                    t_sub = t_sub.narrow(ax, 0, 1)

    _CHUNK_ELEMS: int = parity_chunk_elements()

    def _feed(cur_t: torch.Tensor) -> None:
        if cur_t.numel() > 2 * _CHUNK_ELEMS:
            for ax, d_sz in enumerate(cur_t.shape):
                if d_sz > 1:
                    sub_stride_elems = max(1, cur_t.numel() // d_sz)
                    step = max(1, _CHUNK_ELEMS // sub_stride_elems)
                    if step < d_sz:
                        for off in range(0, d_sz, step):
                            ln = min(step, d_sz - off)
                            _feed(cur_t.narrow(ax, off, ln))
                        return
        tc = cur_t.detach().resolve_conj().resolve_neg().contiguous()
        if tc.dtype == torch.bool:
            u8 = tc.to(torch.uint8).reshape(-1)
        else:
            tc_flat = tc.reshape(-1)
            if tc_flat.stride(0) != 1:
                tc_flat = tc_flat.clone(memory_format=torch.contiguous_format)
            u8 = tc_flat.view(torch.uint8)
        if u8.device.type == "cpu":
            # Clone 1D uint8 chunk before `.numpy()` so CPU UntypedStorage.resizable() is NEVER cleared by NumPy buffer sharing.
            u8_cpu = u8.clone(memory_format=torch.contiguous_format)
        else:
            u8_cpu = u8.cpu()
        n = int(u8_cpu.numel())
        if n > 0:
            if u8_cpu.stride(0) != 1:
                u8_cpu = u8_cpu.clone(memory_format=torch.contiguous_format)
            try:
                h.update(memoryview(u8_cpu.numpy()))
            except Exception:
                h.update(bytes(u8_cpu.tolist()))

    _feed(t_sub)
    return h.hexdigest()


def _storage_raw_sha256(raw_st: Any) -> str:
    """Compute a 32-byte SHA-256 digest of raw UntypedStorage bytes without mutating storage resizability."""
    n_b = int(raw_st.nbytes())
    if n_b <= 0:
        return hashlib.sha256().hexdigest()
    u8 = torch.empty(0, dtype=torch.uint8, device=raw_st.device).set_(raw_st, 0, (n_b,), (1,)).detach()
    return _hash_u8_chunks(u8)
