"""Distinguish mutated contents from changed storage and attribute topology."""

from __future__ import annotations

import collections
import sys
from typing import Any

import torch
import torch.nn as nn

from proofline.experiments.measurement.comparison import (
    _other_attrs_equal,
    _tensors_bit_identical,
)
from proofline.experiments.measurement.copy_policy import (
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
)
from proofline.experiments.measurement.frozen import (
    _typed_key,
)
from proofline.experiments.measurement.inspection import (
    _iter_instance_attr_items,
    _object_has_custom_instance_attrs_or_slots,
    _static_deque_maxlen,
    _static_dict_items,
    _static_len,
    _static_namedtuple_fields,
    _static_seq_iter,
)
from proofline.experiments.measurement.snapshots import (
    _hidden_base_mutated,
    _np_ndarray_compact_sig,
    _other_internal_aliases_match,
    _safe_tensor_version,
    _storage_raw_sha256,
    _tensor_content_sha256,
)
from proofline.experiments.measurement.storage import (
    _storage_identity_key,
)


def _tensor_custom_attrs_mutated_strong(
    b_attrs: list[tuple[str, Any]] | None,
    after_t: Any,
    *,
    check_real_identity: bool,
    seen_obj: dict[int, int] | None = None,
    seen_st: dict[tuple[Any, ...], int] | None = None,
    seen_b_aid: dict[int, int] | None = None,
    seen_b_st_aid: dict[int, int] | None = None,
    seen_base: dict[int, int] | None = None,
    seen_b_base: dict[int, int] | None = None,
    checked_st_hashes: dict[tuple[Any, ...], tuple[int, str]] | None = None,
    subtree_result_memo: dict[tuple[int, int], bool] | None = None,
) -> bool:
    """Compare live custom Python attrs/slots on `after_t` relative to `b_attrs` captured at snapshot time."""
    has_cur = _object_has_custom_instance_attrs_or_slots(after_t)
    if b_attrs is None:
        return has_cur
    if not has_cur:
        return True
    cur_items = sorted(_iter_instance_attr_items(after_t, skip_nn_internal=False), key=lambda kv: str(kv[0]))
    if len(cur_items) != len(b_attrs):
        return True
    for (bk, b_av_snap), (ck, cur_av) in zip(b_attrs, cur_items):
        if str(ck) != bk:
            return True
        if _input_mutated(
            b_av_snap,
            cur_av,
            seen_obj,
            seen_st,
            check_real_identity=check_real_identity,
            _is_root=False,
            _seen_b_aid=seen_b_aid,
            _seen_b_st_aid=seen_b_st_aid,
            _seen_base=seen_base,
            _seen_b_base=seen_b_base,
            _checked_st_hashes=checked_st_hashes,
            _subtree_result_memo=subtree_result_memo,
        ):
            return True
    return False


def _tensor_snapshot_mutated(
    b_snap_t: dict[str, Any],
    after_t: Any,
    *,
    check_real_identity: bool = True,
    _checked_st_hashes: dict[tuple[Any, ...], tuple[int, str]] | None = None,
) -> bool:
    """Compare a single live tensor against its own snapshot WITHOUT graph-global alias_id ordering (verifies full storage capacity/SHA-256 + custom Python attrs)."""
    if not torch.is_tensor(after_t):
        return True
    oid = id(after_t)
    if check_real_identity and oid != b_snap_t["real_obj_id"]:
        return True
    st_k = _storage_identity_key(after_t) or ("fallback", oid, str(after_t.device))
    if check_real_identity and st_k != b_snap_t["real_storage_key"]:
        return True
    if (
        after_t.dtype != b_snap_t["dtype"]
        or tuple(after_t.shape) != b_snap_t["shape"]
        or tuple(after_t.stride()) != b_snap_t["stride"]
        or int(after_t.storage_offset()) != b_snap_t["offset"]
        or bool(after_t.is_conj()) != b_snap_t["is_conj"]
        or bool(after_t.is_neg()) != b_snap_t["is_neg"]
        or bool(after_t._base is not None) != b_snap_t.get("is_view", False)
        or bool(type(after_t) is nn.Parameter) != b_snap_t.get("is_parameter", False)
        or bool(after_t.requires_grad) != b_snap_t.get("requires_grad", False)
        or bool(after_t.grad is not None) != b_snap_t.get("has_grad", False)
        or (check_real_identity and _safe_tensor_version(after_t) != b_snap_t["version"])
    ):
        return True
    if after_t.grad is not None:
        if b_snap_t.get("grad_snap") is not None:
            if _input_mutated(
                b_snap_t["grad_snap"],
                after_t.grad,
                check_real_identity=check_real_identity,
                _is_root=False,
                _checked_st_hashes=_checked_st_hashes,
            ):
                return True
        elif b_snap_t.get("grad_sha256") is not None:
            if _tensor_content_sha256(after_t.grad) != b_snap_t["grad_sha256"]:
                return True
    if "storage_nbytes" in b_snap_t or "storage_sha256" in b_snap_t:
        st_cache = _checked_st_hashes if _checked_st_hashes is not None else {}
        st_pair = st_cache.get(st_k)
        if st_pair is None:
            raw_st = after_t.untyped_storage()
            st_pair = (int(raw_st.nbytes()), _storage_raw_sha256(raw_st))
            st_cache[st_k] = st_pair
        if "storage_nbytes" in b_snap_t and st_pair[0] != b_snap_t["storage_nbytes"]:
            return True
        if "storage_sha256" in b_snap_t and st_pair[1] != b_snap_t["storage_sha256"]:
            return True
    if _hidden_base_mutated(
        b_snap_t.get("base_meta"),
        after_t,
        check_real_identity=check_real_identity,
        _checked_st_hashes=_checked_st_hashes,
    ):
        return True
    if _tensor_custom_attrs_mutated_strong(
        b_snap_t.get("custom_attrs"),
        after_t,
        check_real_identity=check_real_identity,
        checked_st_hashes=_checked_st_hashes,
    ):
        return True
    return not _tensors_bit_identical(b_snap_t["data"], after_t.detach())


def _input_mutated(
    before_snap: Any,
    after_obj: Any,
    _seen_obj: dict[int, int] | None = None,
    _seen_st: dict[tuple[Any, ...], int] | None = None,
    *,
    check_real_identity: bool = True,
    _is_root: bool = True,
    _seen_b_aid: dict[int, int] | None = None,
    _seen_b_st_aid: dict[int, int] | None = None,
    _seen_base: dict[int, int] | None = None,
    _seen_b_base: dict[int, int] | None = None,
    _checked_st_hashes: dict[tuple[Any, ...], tuple[int, str]] | None = None,
    _verified_clean_subtrees: set[tuple[int, int]] | None = None,
    _subtree_result_memo: dict[tuple[int, int], bool] | None = None,
) -> bool:
    seen_obj = _seen_obj if _seen_obj is not None else {}
    seen_st = _seen_st if _seen_st is not None else {}
    seen_b_aid = _seen_b_aid if _seen_b_aid is not None else {}
    seen_b_st_aid = _seen_b_st_aid if _seen_b_st_aid is not None else {}
    seen_base = _seen_base if _seen_base is not None else {}
    seen_b_base = _seen_b_base if _seen_b_base is not None else {}
    checked_st_hashes = _checked_st_hashes if _checked_st_hashes is not None else {}
    verified_clean = _verified_clean_subtrees
    sub_memo = (
        _subtree_result_memo
        if _subtree_result_memo is not None
        else ({} if (check_real_identity and _is_root) else None)
    )
    if check_real_identity and verified_clean is not None:
        if (id(before_snap), id(after_obj)) in verified_clean:
            return False
    oid = id(after_obj)
    if oid not in seen_obj:
        seen_obj[oid] = len(seen_obj)
    b_aid = before_snap["alias_id"]
    if b_aid not in seen_b_aid:
        seen_b_aid[b_aid] = len(seen_b_aid)
    if seen_obj[oid] != seen_b_aid[b_aid]:
        return True
    kind = before_snap["_t"]
    if kind in ("tensor_cycle", "cycle", "alias_ref"):
        return check_real_identity and oid != before_snap["real_obj_id"]
    # Exempt only a synthetic top-level `(pos, kw)` wrapper tuple from `real_obj_id`; check real object & storage IDs on ALL arguments/contents.
    if check_real_identity and not (_is_root and kind == "tuple") and oid != before_snap["real_obj_id"]:
        return True

    memo_k: tuple[int, int] | None = None
    if check_real_identity and sub_memo is not None and not (_is_root and kind == "tuple"):
        memo_k = (id(before_snap), oid)
        if memo_k in sub_memo:
            return sub_memo[memo_k]

    def _ret_memo(res_m: bool) -> bool:
        if memo_k is not None and sub_memo is not None:
            sub_memo[memo_k] = res_m
        if (
            (not res_m)
            and check_real_identity
            and verified_clean is not None
            and not (_is_root and kind == "tuple")
        ):
            verified_clean.add((id(before_snap), oid))
        return res_m

    def _check_sub_cattrs() -> bool:
        b_ca = before_snap.get("custom_attrs")
        is_exact = (
            (type(after_obj) in _EXACT_STD_DICT_CONTAINERS)
            if isinstance(after_obj, dict)
            else (type(after_obj) in _EXACT_STD_SEQ_CONTAINERS)
        )
        if b_ca is None and is_exact:
            return False
        return _tensor_custom_attrs_mutated_strong(
            b_ca,
            after_obj,
            check_real_identity=check_real_identity,
            seen_obj=seen_obj,
            seen_st=seen_st,
            seen_b_aid=seen_b_aid,
            seen_b_st_aid=seen_b_st_aid,
            seen_base=seen_base,
            seen_b_base=seen_b_base,
            checked_st_hashes=checked_st_hashes,
            subtree_result_memo=sub_memo,
        )

    if kind == "tensor":
        if not torch.is_tensor(after_obj):
            return _ret_memo(True)
        st_k = _storage_identity_key(after_obj) or ("fallback", oid, str(after_obj.device))
        if st_k not in seen_st:
            seen_st[st_k] = len(seen_st)
        b_st_aid = before_snap["storage_alias_id"]
        if b_st_aid not in seen_b_st_aid:
            seen_b_st_aid[b_st_aid] = len(seen_b_st_aid)
        if seen_st[st_k] != seen_b_st_aid[b_st_aid]:
            return _ret_memo(True)
        if check_real_identity and st_k != before_snap["real_storage_key"]:
            return _ret_memo(True)
        if "base_group_id" in before_snap:
            base_root = after_obj._base if after_obj._base is not None else after_obj
            bid = id(base_root)
            if bid not in seen_base:
                seen_base[bid] = len(seen_base)
            b_bg = before_snap["base_group_id"]
            if b_bg not in seen_b_base:
                seen_b_base[b_bg] = len(seen_b_base)
            if seen_base[bid] != seen_b_base[b_bg]:
                return _ret_memo(True)
        if (
            after_obj.dtype != before_snap["dtype"]
            or tuple(after_obj.shape) != before_snap["shape"]
            or tuple(after_obj.stride()) != before_snap["stride"]
            or int(after_obj.storage_offset()) != before_snap["offset"]
            or bool(after_obj.is_conj()) != before_snap["is_conj"]
            or bool(after_obj.is_neg()) != before_snap["is_neg"]
            or bool(after_obj._base is not None) != before_snap.get("is_view", False)
            or bool(type(after_obj) is nn.Parameter) != before_snap.get("is_parameter", False)
            or bool(after_obj.requires_grad) != before_snap.get("requires_grad", False)
            or bool(after_obj.grad is not None) != before_snap.get("has_grad", False)
            or (
                after_obj.grad is not None
                and (
                    (
                        before_snap.get("grad_snap") is not None
                        and _input_mutated(
                            before_snap["grad_snap"],
                            after_obj.grad,
                            check_real_identity=check_real_identity,
                            _is_root=False,
                            _checked_st_hashes=checked_st_hashes,
                            _verified_clean_subtrees=verified_clean,
                            _subtree_result_memo=sub_memo,
                        )
                    )
                    or (
                        before_snap.get("grad_snap") is None
                        and before_snap.get("grad_sha256") is not None
                        and _tensor_content_sha256(after_obj.grad) != before_snap["grad_sha256"]
                    )
                )
            )
            or (check_real_identity and _safe_tensor_version(after_obj) != before_snap["version"])
        ):
            return _ret_memo(True)
        if "storage_nbytes" in before_snap or "storage_sha256" in before_snap:
            st_pair = checked_st_hashes.get(st_k)
            if st_pair is None:
                raw_st = after_obj.untyped_storage()
                st_pair = (int(raw_st.nbytes()), _storage_raw_sha256(raw_st))
                checked_st_hashes[st_k] = st_pair
            if "storage_nbytes" in before_snap and st_pair[0] != before_snap["storage_nbytes"]:
                return _ret_memo(True)
            if "storage_sha256" in before_snap and st_pair[1] != before_snap["storage_sha256"]:
                return _ret_memo(True)
        if _hidden_base_mutated(
            before_snap.get("base_meta"),
            after_obj,
            check_real_identity=check_real_identity,
            _checked_st_hashes=checked_st_hashes,
        ):
            return _ret_memo(True)
        if _tensor_custom_attrs_mutated_strong(
            before_snap.get("custom_attrs"),
            after_obj,
            check_real_identity=check_real_identity,
            seen_obj=seen_obj,
            seen_st=seen_st,
            seen_b_aid=seen_b_aid,
            seen_b_st_aid=seen_b_st_aid,
            seen_base=seen_base,
            seen_b_base=seen_b_base,
            checked_st_hashes=checked_st_hashes,
            subtree_result_memo=sub_memo,
        ):
            return _ret_memo(True)
        return _ret_memo(not _tensors_bit_identical(before_snap["data"], after_obj.detach()))

    def _rec_mut(bs: Any, av: Any, cri: bool = check_real_identity) -> bool:
        return _input_mutated(
            bs,
            av,
            seen_obj,
            seen_st,
            check_real_identity=cri,
            _is_root=False,
            _seen_b_aid=seen_b_aid,
            _seen_b_st_aid=seen_b_st_aid,
            _seen_base=seen_base,
            _seen_b_base=seen_b_base,
            _checked_st_hashes=checked_st_hashes,
            _verified_clean_subtrees=verified_clean,
            _subtree_result_memo=sub_memo,
        )

    if kind == "tuple":
        if (
            type(after_obj) is not before_snap["cls"]
            or _static_namedtuple_fields(type(after_obj)) != before_snap["fields"]
        ):
            return _ret_memo(True)
        if _static_len(after_obj) != len(before_snap["items"]):
            return _ret_memo(True)
        if any(_rec_mut(bs, av) for bs, av in zip(before_snap["items"], _static_seq_iter(after_obj))):
            return _ret_memo(True)
        return _ret_memo(_check_sub_cattrs())
    if kind == "list":
        if type(after_obj) is not before_snap["cls"] or _static_len(after_obj) != len(before_snap["items"]):
            return _ret_memo(True)
        if any(_rec_mut(bs, av) for bs, av in zip(before_snap["items"], _static_seq_iter(after_obj))):
            return _ret_memo(True)
        return _ret_memo(_check_sub_cattrs())
    if kind == "deque":
        if (
            type(after_obj) is not before_snap["cls"]
            or _static_deque_maxlen(after_obj) != before_snap.get("maxlen")
            or _static_len(after_obj) != len(before_snap["items"])
        ):
            return _ret_memo(True)
        if any(_rec_mut(bs, av) for bs, av in zip(before_snap["items"], _static_seq_iter(after_obj))):
            return _ret_memo(True)
        return _ret_memo(_check_sub_cattrs())
    if kind in ("set", "frozenset"):
        if type(after_obj) is not before_snap["cls"] or _static_len(after_obj) != len(before_snap["items"]):
            return _ret_memo(True)
        after_elems = list(_static_seq_iter(after_obj))
        if check_real_identity:
            if any(_rec_mut(bs, av, True) for bs, av in zip(before_snap["items"], after_elems)):
                return _ret_memo(True)
        else:
            b_tks = before_snap.get("typed_keys")
            try:
                if b_tks is None or set(b_tks) != {_typed_key(av) for av in after_elems}:
                    return _ret_memo(True)
            except Exception:
                if any(_rec_mut(bs, av, False) for bs, av in zip(before_snap["items"], after_elems)):
                    return _ret_memo(True)
        return _ret_memo(_check_sub_cattrs())
    if kind == "dict":
        if type(after_obj) is not before_snap["cls"] or _static_len(after_obj) != len(before_snap["items"]):
            return _ret_memo(True)
        if isinstance(after_obj, collections.defaultdict) and after_obj.default_factory != before_snap.get(
            "default_factory"
        ):
            return _ret_memo(True)
        after_items = list(_static_dict_items(after_obj))
        if any(
            _rec_mut(bks, ak) or _rec_mut(bvs, av)
            for (bks, bvs), (ak, av) in zip(before_snap["items"], after_items)
        ):
            return _ret_memo(True)
        return _ret_memo(_check_sub_cattrs())
    if type(after_obj) is not before_snap["cls"]:
        return _ret_memo(True)
    if "np_sig" in before_snap:
        np_chk_m = sys.modules.get("numpy")
        if np_chk_m is None or _np_ndarray_compact_sig(after_obj, np_chk_m) != before_snap["np_sig"]:
            return _ret_memo(True)
    elif not _other_attrs_equal(before_snap["val"], after_obj):
        return _ret_memo(True)
    if "sub_aliases" in before_snap and not _other_internal_aliases_match(
        before_snap["sub_aliases"], after_obj, seen_b_aid, seen_obj, check_real_identity=check_real_identity
    ):
        return _ret_memo(True)
    return _ret_memo(False)
