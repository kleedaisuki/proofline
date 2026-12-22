"""Align observed invocations and identify divergent layers."""

from __future__ import annotations

import collections
import dataclasses
import math
import sys
import types
from typing import Any, Mapping, Sequence

import torch

from proofline.experiments.errors.arrays import (
    _numpy_storage_key_and_offset,
)
from proofline.experiments.errors.capture import (
    _NO_REF_ACT,
)
from proofline.experiments.errors.equality import (
    _trees_bit_exact_equal,
)
from proofline.experiments.errors.inspection import (
    _is_custom_attr_obj,
    _is_plain_record_obj,
    _safe_cls_dict,
    _safe_dc_field,
    _safe_mro,
    _type_is_any,
)
from proofline.experiments.errors.trees import (
    _aggregate_witnesses,
    _collect_tree_witnesses,
)
from proofline.experiments.measurement.storage import _storage_identity_key


def _rec_is_root(rec: Mapping[str, Any]) -> bool:
    if "is_root" in rec:
        return bool(rec["is_root"])
    return str(rec["path"]) == "<root>"


def _is_raw_ak_dict(d: Any) -> bool:
    return (
        isinstance(d, dict)
        and set(d.keys()) == {"args", "kwargs"}
        and isinstance(d["args"], tuple)
        and isinstance(d["kwargs"], dict)
    )


def _align_raw_with_canon(raw_ak: dict[str, Any], canon_d: dict[str, Any]) -> tuple[Any, Any]:
    pos_args = tuple(raw_ak["args"])
    kw_d = dict(raw_ak["kwargs"])
    if len(pos_args) + len(kw_d) != len(canon_d):
        return raw_ak, canon_d
    shared_keys = [k for k in canon_d.keys() if k in kw_d]
    unmatched_canon_keys = [k for k in canon_d.keys() if k not in kw_d]
    unmatched_kw_keys = [k for k in kw_d.keys() if k not in canon_d]
    if shared_keys and not unmatched_kw_keys and len(pos_args) == len(unmatched_canon_keys):
        raw_aligned: dict[str, Any] = {}
        for k, pv in zip(unmatched_canon_keys, pos_args):
            raw_aligned[k] = pv
        for k in shared_keys:
            raw_aligned[k] = kw_d[k]
        return raw_aligned, canon_d
    if shared_keys:
        raw_ordered = [kw_d[k] for k in shared_keys] + list(pos_args) + [kw_d[k] for k in unmatched_kw_keys]
        canon_ordered = [canon_d[k] for k in shared_keys] + [canon_d[k] for k in unmatched_canon_keys]
        return raw_ordered, canon_ordered
    return list(pos_args) + list(kw_d.values()), list(canon_d.values())


def _raw_call_shapes_match(r_rp: Any, c_rp: Any) -> bool:
    return bool(
        isinstance(r_rp, tuple)
        and len(r_rp) == 2
        and isinstance(c_rp, tuple)
        and len(c_rp) == 2
        and isinstance(r_rp[0], tuple)
        and isinstance(c_rp[0], tuple)
        and isinstance(r_rp[1], dict)
        and isinstance(c_rp[1], dict)
        and len(r_rp[0]) == len(c_rp[0])
        and set(r_rp[1].keys()) == set(c_rp[1].keys())
    )


def _same_alias_topology(tree_a: Any, tree_b: Any) -> bool:
    """Verify identical object/storage sharing bijection across two bit-exact input trees (catches `layer(t, t)` vs `layer(t, t.clone())` and `layer(t, y=t)` vs `layer(t, y=t.clone())`)."""
    id_a_to_b: dict[int, int] = {}
    id_b_to_a: dict[int, int] = {}
    st_a_to_b: dict[Any, Any] = {}
    st_b_to_a: dict[Any, Any] = {}
    visited_at: set[tuple[int, int]] = set()

    def _bind_id(ida: int, idb: int) -> bool:
        prev_b = id_a_to_b.get(ida)
        if prev_b is not None and prev_b != idb:
            return False
        prev_a = id_b_to_a.get(idb)
        if prev_a is not None and prev_a != ida:
            return False
        id_a_to_b[ida] = idb
        id_b_to_a[idb] = ida
        return True

    def _walk_at(a: Any, b: Any) -> bool:
        if torch.is_tensor(a) and torch.is_tensor(b):
            if not _bind_id(id(a), id(b)):
                return False
            if a.layout != b.layout:
                return False
            if a.layout == torch.strided:
                if (
                    tuple(a.stride()) != tuple(b.stride())
                    or int(a.storage_offset()) != int(b.storage_offset())
                    or bool(a.is_conj()) != bool(b.is_conj())
                    or bool(a.is_neg()) != bool(b.is_neg())
                ):
                    return False
                if not getattr(a, "is_quantized", False) and not getattr(b, "is_quantized", False):
                    sa = _storage_identity_key(a)
                    sb = _storage_identity_key(b)
                    if sa is not None and sb is not None:
                        pb = st_a_to_b.get(sa)
                        if pb is not None and pb != sb:
                            return False
                        pa = st_b_to_a.get(sb)
                        if pa is not None and pa != sa:
                            return False
                        st_a_to_b[sa] = sb
                        st_b_to_a[sb] = sa
            return True
        if type(a) is not type(b):
            return False
        if a is None or _type_is_any(a, (bool, int, float, complex, str, bytes)):
            return True
        np_m_at = sys.modules.get("numpy")
        if np_m_at is not None and isinstance(a, np_m_at.ndarray):
            if not _bind_id(id(a), id(b)):
                return False
            if (
                a.shape != b.shape
                or a.dtype != b.dtype
                or a.strides != b.strides
                or bool(a.flags.writeable) != bool(b.flags.writeable)
            ):
                return False
            if not a.dtype.hasobject:
                nsa, off_a = _numpy_storage_key_and_offset(a, np_m_at)
                nsb, off_b = _numpy_storage_key_and_offset(b, np_m_at)
                if off_a != off_b:
                    return False
                if nsa is not None and nsb is not None:
                    pb = st_a_to_b.get(nsa)
                    if pb is not None and pb != nsb:
                        return False
                    pa = st_b_to_a.get(nsb)
                    if pa is not None and pa != nsa:
                        return False
                    st_a_to_b[nsa] = nsb
                    st_b_to_a[nsb] = nsa
            pk_np = (id(a), id(b))
            if pk_np in visited_at:
                return True
            visited_at.add(pk_np)
            if a.dtype.hasobject:
                return all(_walk_at(x, y) for x, y in zip(a.flat, b.flat))
            return True
        if np_m_at is not None and isinstance(a, np_m_at.void):
            if not _bind_id(id(a), id(b)):
                return False
            if a.dtype != b.dtype:
                return False
            pk_vd = (id(a), id(b))
            if pk_vd in visited_at:
                return True
            visited_at.add(pk_vd)
            if a.dtype.names:
                return all(_walk_at(a[fn], b[fn]) for fn in a.dtype.names)
            return True
        if isinstance(a, (tuple, list, dict, set, frozenset, collections.deque, bytearray)):
            if not _bind_id(id(a), id(b)):
                return False
        pk = (id(a), id(b))
        if pk in visited_at:
            return True
        visited_at.add(pk)
        def _walk_extra_at(oa: Any, ob: Any, skip_names: frozenset[str] = frozenset()) -> bool:
            try:
                da = object.__getattribute__(oa, "__dict__")
                db = object.__getattribute__(ob, "__dict__")
            except AttributeError:
                da, db = None, None
            if isinstance(da, dict) and isinstance(db, dict):
                ea_k = {k for k in da if k not in skip_names}
                eb_k = {k for k in db if k not in skip_names}
                if ea_k != eb_k:
                    return False
                if not all(_walk_at(da[k], db[k]) for k in ea_k):
                    return False
            _m_sl = object()
            seen_sl_descs: set[int] = set()
            for cls_mro in _safe_mro(oa):
                mro_d = _safe_cls_dict(cls_mro)
                slots = mro_d.get("__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for sname in slots:
                    if sname in ("__dict__", "__weakref__") or sname in skip_names:
                        continue
                    desc = mro_d.get(sname)
                    if isinstance(desc, types.MemberDescriptorType) and id(desc) not in seen_sl_descs:
                        seen_sl_descs.add(id(desc))
                        try:
                            sa_v = desc.__get__(oa, type(oa))
                        except AttributeError:
                            sa_v = _m_sl
                        try:
                            sb_v = desc.__get__(ob, type(ob))
                        except AttributeError:
                            sb_v = _m_sl
                        if (sa_v is _m_sl) != (sb_v is _m_sl):
                            return False
                        if sa_v is not _m_sl and not _walk_at(sa_v, sb_v):
                            return False
            return True

        if isinstance(a, (tuple, list, collections.deque)):
            if len(a) != len(b) or not all(_walk_at(x, y) for x, y in zip(a, b)):
                return False
            return True if _type_is_any(a, (tuple, list, collections.deque)) else _walk_extra_at(a, b)
        if isinstance(a, (set, frozenset)):
            if len(a) != len(b):
                return False
            b_el_list = list(b)
            used_s = [False] * len(b_el_list)
            for ea in a:
                hit_s = False
                for si, eb in enumerate(b_el_list):
                    if not used_s[si] and _trees_bit_exact_equal(ea, eb, ignore_float_dtype=True):
                        snap_ab = dict(id_a_to_b)
                        snap_ba = dict(id_b_to_a)
                        snap_sab = dict(st_a_to_b)
                        snap_sba = dict(st_b_to_a)
                        snap_vis = set(visited_at)
                        if _walk_at(ea, eb):
                            used_s[si] = True
                            hit_s = True
                            break
                        id_a_to_b.clear()
                        id_a_to_b.update(snap_ab)
                        id_b_to_a.clear()
                        id_b_to_a.update(snap_ba)
                        st_a_to_b.clear()
                        st_a_to_b.update(snap_sab)
                        st_b_to_a.clear()
                        st_b_to_a.update(snap_sba)
                        visited_at.clear()
                        visited_at.update(snap_vis)
                if not hit_s:
                    return False
            return True if _type_is_any(a, (set, frozenset)) else _walk_extra_at(a, b)
        if isinstance(a, dict):
            if len(a) != len(b):
                return False
            extra_ok_d = True if type(a) is dict else _walk_extra_at(a, b)
            if not extra_ok_d:
                return False
            if isinstance(a, collections.OrderedDict):
                return all(_walk_at(ka, kb) and _walk_at(va, vb) for (ka, va), (kb, vb) in zip(a.items(), b.items()))
            try:
                if set(a.keys()) == set(b.keys()):
                    b_kmap_at = {kb: kb for kb in b.keys()}
                    return all(_walk_at(k, b_kmap_at[k]) and _walk_at(a[k], b[k]) for k in a)
            except Exception:
                pass
            b_items_at = list(b.items())
            used_at = [False] * len(b_items_at)
            for ka, va in a.items():
                hit_at = False
                for bi_at, (kb, vb) in enumerate(b_items_at):
                    if not used_at[bi_at] and _trees_bit_exact_equal(ka, kb, ignore_float_dtype=True):
                        snap_ab = dict(id_a_to_b)
                        snap_ba = dict(id_b_to_a)
                        snap_sab = dict(st_a_to_b)
                        snap_sba = dict(st_b_to_a)
                        snap_vis = set(visited_at)
                        if _walk_at(ka, kb) and _walk_at(va, vb):
                            used_at[bi_at] = True
                            hit_at = True
                            break
                        id_a_to_b.clear()
                        id_a_to_b.update(snap_ab)
                        id_b_to_a.clear()
                        id_b_to_a.update(snap_ba)
                        st_a_to_b.clear()
                        st_a_to_b.update(snap_sab)
                        st_b_to_a.clear()
                        st_b_to_a.update(snap_sba)
                        visited_at.clear()
                        visited_at.update(snap_vis)
                if not hit_at:
                    return False
            return True
        if dataclasses.is_dataclass(a) and not isinstance(a, type):
            if not _bind_id(id(a), id(b)):
                return False
            _m_at = object()
            dc_fnames_at: set[str] = set()
            for f_at in dataclasses.fields(type(a)):
                dc_fnames_at.add(f_at.name)
                fa_v = _safe_dc_field(a, f_at.name, _m_at)
                fb_v = _safe_dc_field(b, f_at.name, _m_at)
                if (fa_v is _m_at) != (fb_v is _m_at):
                    return False
                if fa_v is not _m_at and not _walk_at(fa_v, fb_v):
                    return False
            return _walk_extra_at(a, b, frozenset(dc_fnames_at))
        if _is_plain_record_obj(a) or _is_custom_attr_obj(a):
            if not _bind_id(id(a), id(b)):
                return False
            return _walk_extra_at(a, b)
        return True

    return _walk_at(tree_a, tree_b)


def _compare_layer_traces(
    ref_recs: Sequence[Mapping[str, Any]],
    cand_recs: Sequence[Mapping[str, Any]],
    *,
    rtol: float,
    atol: float,
) -> tuple[list[dict[str, Any]], str]:
    ref_by_path: dict[tuple[bool, str], list[Mapping[str, Any]]] = {}
    cand_by_path: dict[tuple[bool, str], list[Mapping[str, Any]]] = {}
    for r in ref_recs:
        ref_by_path.setdefault((_rec_is_root(r), str(r["path"])), []).append(r)
    for c in cand_recs:
        cand_by_path.setdefault((_rec_is_root(c), str(c["path"])), []).append(c)

    non_root_ref = {pk for pk in ref_by_path if not pk[0]}
    non_root_cand = {pk for pk in cand_by_path if not pk[0]}
    shared_non_root = [
        pk
        for c in cand_recs
        for pk in [(_rec_is_root(c), str(c["path"]))]
        if (not pk[0]) and pk in ref_by_path
    ]
    both_root_only = (
        (not non_root_ref)
        and (not non_root_cand)
        and ((True, "<root>") in ref_by_path)
        and ((True, "<root>") in cand_by_path)
    )
    seen_pairs: dict[tuple[bool, str], int] = {}
    pairs: list[tuple[Mapping[str, Any] | None, Mapping[str, Any] | None, str, int, str, float]] = []

    if shared_non_root or both_root_only:
        mode = "matched_module_path"
        for c in cand_recs:
            pk = (_rec_is_root(c), str(c["path"]))
            p = pk[1]
            occ = seen_pairs.get(pk, 0)
            seen_pairs[pk] = occ + 1
            if pk not in ref_by_path:
                n_cand_p = len(cand_by_path[pk])
                label = p if n_cand_p == 1 else f"{p}#{occ}"
                pairs.append((None, c, label, occ, "cand_only_module", float(c["order"])))
                continue
            n_ref_p = len(ref_by_path[pk])
            n_cand_p = len(cand_by_path[pk])
            label = p if (n_ref_p == 1 and n_cand_p == 1) else f"{p}#{occ}"
            if occ < n_ref_p:
                pairs.append((ref_by_path[pk][occ], c, label, occ, "paired", float(c["order"])))
            else:
                pairs.append((None, c, label, occ, "extra_cand_call", float(c["order"])))
        for pk, r_list in ref_by_path.items():
            p = pk[1]
            if pk not in cand_by_path:
                for occ, r_item in enumerate(r_list):
                    label = p if len(r_list) == 1 else f"{p}#{occ}"
                    pairs.append((r_item, None, label, occ, "ref_only_module", float(r_item["order"]) + 0.5))
                continue
            n_seen = seen_pairs.get(pk, 0)
            if n_seen < len(r_list):
                for occ in range(n_seen, len(r_list)):
                    label = f"{p}#{occ}"
                    pairs.append((r_list[occ], None, label, occ, "missing_cand_call", float(r_list[occ]["order"]) + 0.5))
        pairs.sort(key=lambda item: item[5])
    elif (
        len(ref_recs) == len(cand_recs)
        and len(ref_recs) > 0
        and all(_rec_is_root(r) == _rec_is_root(c) for r, c in zip(ref_recs, cand_recs))
    ):
        mode = "ordered_structural_alignment"
        for idx_o, (r, c) in enumerate(zip(ref_recs, cand_recs)):
            label = f"{c['path']}~{r['path']}" if c["path"] != r["path"] else str(c["path"])
            pairs.append((r, c, label, 0, "paired", float(c["order"])))
    else:
        return [], "unaligned_refactored_architecture"

    rows: list[dict[str, Any]] = []
    for r_rec, c_rec, label, occ_idx, pair_kind, _sort_ord in pairs:
        if pair_kind != "paired" or r_rec is None or c_rec is None:
            src_rec = c_rec if c_rec is not None else r_rec
            assert src_rec is not None
            rows.append(
                {
                    "order": int(src_rec["order"]),
                    "occ_idx": occ_idx,
                    "path": str(src_rec["path"]),
                    "is_root": _rec_is_root(src_rec),
                    "label": label,
                    "call_count_mismatch": True,
                    "mismatch_kind": pair_kind,
                    "module_type_ref": str(r_rec["module_type"]) if r_rec is not None else None,
                    "module_type_cand": str(c_rec["module_type"]) if c_rec is not None else None,
                    "incoming_passed": True,
                    "incoming_max_abs_diff": 0.0,
                    "incoming_norm_violation": 0.0,
                    "output_passed": False,
                    "output_max_abs_diff": None,
                    "output_max_rel_diff": None,
                    "output_norm_violation": float("inf"),
                    "delta_norm_violation": None,
                    "amplification_ratio": None,
                    "nan_count": 0,
                    "inf_count": 0,
                    "worst_index": None,
                    "ref_value": None,
                    "cand_value": None,
                    "_ref_out_cpu": r_rec["out_cpu"] if r_rec is not None else _NO_REF_ACT,
                }
            )
            continue

        r_in_cmp = r_rec["in_cpu"]
        c_in_cmp = c_rec["in_cpu"]

        def _align_renamed_param_lists(r_rem_l: list[Any], c_rem_l: list[Any]) -> tuple[list[Any], list[Any]]:
            m_p = len(r_rem_l)
            if m_p != len(c_rem_l) or m_p <= 1 or m_p > 32:
                return r_rem_l, c_rem_l
            pos_agg = _aggregate_witnesses(_collect_tree_witnesses(r_rem_l, c_rem_l, path="in", rtol=rtol, atol=atol))
            if pos_agg["passed"]:
                return r_rem_l, c_rem_l
            adj_p: list[list[int]] = [[] for _ in range(m_p)]
            for i_p in range(m_p):
                cand_edges: list[tuple[int, float, int]] = []
                for j_p in range(m_p):
                    agg_ij = _aggregate_witnesses(
                        _collect_tree_witnesses(r_rem_l[i_p], c_rem_l[j_p], path="in", rtol=rtol, atol=atol)
                    )
                    if agg_ij["passed"]:
                        ex_ij = 0 if _trees_bit_exact_equal(r_rem_l[i_p], c_rem_l[j_p], ignore_float_dtype=True) else 1
                        nv_ij = float(agg_ij["max_norm_violation"]) if agg_ij["max_norm_violation"] is not None else 0.0
                        cand_edges.append((ex_ij, nv_ij, j_p))
                cand_edges.sort()
                adj_p[i_p] = [j_p for _, _, j_p in cand_edges]
                if not adj_p[i_p]:
                    return r_rem_l, c_rem_l
            m_u2v = [-1] * m_p
            m_v2u = [-1] * m_p
            for u0 in range(m_p):
                par_p: dict[int, tuple[int, int]] = {}
                q_p: collections.deque[int] = collections.deque([u0])
                vis_p: set[int] = {u0}
                fu = -1
                fv = -1
                while q_p and fv == -1:
                    cu_p = q_p.popleft()
                    for v_p in adj_p[cu_p]:
                        nu_p = m_v2u[v_p]
                        if nu_p == -1:
                            fu, fv = cu_p, v_p
                            break
                        if nu_p not in vis_p:
                            vis_p.add(nu_p)
                            par_p[nu_p] = (cu_p, v_p)
                            q_p.append(nu_p)
                if fv == -1:
                    return r_rem_l, c_rem_l
                cu_p, cv_p = fu, fv
                while True:
                    m_u2v[cu_p] = cv_p
                    m_v2u[cv_p] = cu_p
                    if cu_p == u0:
                        break
                    cu_p, cv_p = par_p[cu_p]
            return r_rem_l, [c_rem_l[m_u2v[i_p]] for i_p in range(m_p)]

        r_raw_pair_in = r_rec.get("raw_in_cpu")
        c_raw_pair_in = c_rec.get("raw_in_cpu")
        r_is_raw = bool(r_rec.get("in_is_raw", False)) and _is_raw_ak_dict(r_in_cmp)
        c_is_raw = bool(c_rec.get("in_is_raw", False)) and _is_raw_ak_dict(c_in_cmp)
        renamed_in_aligned = False
        if r_is_raw and c_is_raw:
            if len(r_in_cmp["args"]) != len(c_in_cmp["args"]) or set(r_in_cmp["kwargs"].keys()) != set(c_in_cmp["kwargs"].keys()):
                r_kw = r_in_cmp["kwargs"]
                c_kw = c_in_cmp["kwargs"]
                shared_k = sorted(set(r_kw.keys()) & set(c_kw.keys()), key=str)
                r_rem = list(r_in_cmp["args"]) + [r_kw[k] for k in r_kw if k not in shared_k]
                c_rem = list(c_in_cmp["args"]) + [c_kw[k] for k in c_kw if k not in shared_k]
                if len(r_rem) == len(c_rem):
                    r_rem, c_rem = _align_renamed_param_lists(r_rem, c_rem)
                    r_in_cmp = [r_kw[k] for k in shared_k] + r_rem
                    c_in_cmp = [c_kw[k] for k in shared_k] + c_rem
                    renamed_in_aligned = True
        elif r_is_raw and isinstance(c_in_cmp, dict):
            if len(r_in_cmp["args"]) + len(r_in_cmp["kwargs"]) != len(c_in_cmp) and _raw_call_shapes_match(r_raw_pair_in, c_raw_pair_in):
                r_in_cmp = r_raw_pair_in
                c_in_cmp = c_raw_pair_in
            else:
                r_in_cmp, c_in_cmp = _align_raw_with_canon(r_in_cmp, c_in_cmp)
        elif isinstance(r_in_cmp, dict) and c_is_raw:
            if len(c_in_cmp["args"]) + len(c_in_cmp["kwargs"]) != len(r_in_cmp) and _raw_call_shapes_match(r_raw_pair_in, c_raw_pair_in):
                r_in_cmp = r_raw_pair_in
                c_in_cmp = c_raw_pair_in
            else:
                c_in_cmp, r_in_cmp = _align_raw_with_canon(c_in_cmp, r_in_cmp)
        elif (
            isinstance(r_in_cmp, dict)
            and isinstance(c_in_cmp, dict)
            and (not r_is_raw)
            and (not c_is_raw)
            and list(r_in_cmp.keys()) != list(c_in_cmp.keys())
        ):
            # When canonical signatures differ in arity (e.g. extra default parameter `forward(x, y=1)` vs `forward(x)`),
            # parameter naming, or parameter order, prefer comparing raw call `(args, kwargs)` whenever call shapes match
            # so identical upstream calls never trigger a false incoming-activation mismatch.
            if _raw_call_shapes_match(r_raw_pair_in, c_raw_pair_in):
                r_in_cmp = r_raw_pair_in
                c_in_cmp = c_raw_pair_in
            elif len(r_in_cmp) == len(c_in_cmp) and set(r_in_cmp.keys()) != set(c_in_cmp.keys()):
                shared_k = [k for k in r_in_cmp.keys() if k in c_in_cmp]
                r_rem_d = [v for k, v in r_in_cmp.items() if k not in shared_k]
                c_rem_d = [v for k, v in c_in_cmp.items() if k not in shared_k]
                r_rem_d, c_rem_d = _align_renamed_param_lists(r_rem_d, c_rem_d)
                r_in_cmp = [r_in_cmp[k] for k in shared_k] + r_rem_d
                c_in_cmp = [c_in_cmp[k] for k in shared_k] + c_rem_d
                renamed_in_aligned = True
        in_agg = _aggregate_witnesses(_collect_tree_witnesses(r_in_cmp, c_in_cmp, path="in", rtol=rtol, atol=atol))
        out_agg = _aggregate_witnesses(_collect_tree_witnesses(r_rec["out_cpu"], c_rec["out_cpu"], path="out", rtol=rtol, atol=atol))
        in_inf = in_agg["max_norm_violation"] == float("inf")
        out_inf = out_agg["max_norm_violation"] == float("inf")
        if in_inf:
            delta_nv: float | None = None
            amp_ratio: float | None = None
        elif out_inf:
            delta_nv = float("inf")
            amp_ratio = float("inf")
        else:
            in_nv = float(in_agg["max_norm_violation"])
            out_nv = float(out_agg["max_norm_violation"])
            delta_nv = out_nv - in_nv
            if in_nv > 0.0:
                amp_ratio = out_nv / in_nv
                if not math.isfinite(amp_ratio):
                    amp_ratio = float("inf")
            elif out_nv > 0.0:
                amp_ratio = float("inf")
            else:
                amp_ratio = 1.0
        w_out = out_agg.get("worst_witness") or {}

        kwargs_cap = bool(r_rec.get("kwargs_captured", True) and c_rec.get("kwargs_captured", True))
        if not kwargs_cap:
            delta_nv = None
            amp_ratio = None
        in_exact_cmp_a = r_in_cmp if renamed_in_aligned else r_rec["raw_in_cpu"]
        in_exact_cmp_b = c_in_cmp if renamed_in_aligned else c_rec["raw_in_cpu"]
        in_exact_match = bool(
            kwargs_cap
            and in_agg["passed"]
            and in_agg["max_norm_violation"] == 0.0
            and in_agg["max_abs_diff"] == 0.0
            and int(in_agg["nonfinite_mismatch_count"]) == 0
            and _trees_bit_exact_equal(in_exact_cmp_a, in_exact_cmp_b, ignore_float_dtype=True)
            and _same_alias_topology(in_exact_cmp_a, in_exact_cmp_b)
        )
        out_exact_match = bool(
            out_agg["passed"]
            and out_agg["max_norm_violation"] == 0.0
            and out_agg["max_abs_diff"] == 0.0
            and int(out_agg["nonfinite_mismatch_count"]) == 0
            and _trees_bit_exact_equal(r_rec["out_cpu"], c_rec["out_cpu"], ignore_float_dtype=True)
            and _same_alias_topology(r_rec["out_cpu"], c_rec["out_cpu"])
        )
        rows.append(
            {
                "order": int(c_rec["order"]),
                "occ_idx": occ_idx,
                "pre_occ_idx": int(c_rec.get("pre_occ_idx", occ_idx)),
                "ref_pre_occ_idx": int(r_rec.get("pre_occ_idx", occ_idx)),
                "path": str(c_rec["path"]),
                "is_root": _rec_is_root(c_rec),
                "label": label,
                "call_count_mismatch": False,
                "module_type_ref": str(r_rec["module_type"]),
                "module_type_cand": str(c_rec["module_type"]),
                "kwargs_captured": kwargs_cap,
                "incoming_passed": bool(kwargs_cap and in_agg["passed"]),
                "incoming_exact_match": in_exact_match,
                "output_exact_match": out_exact_match,
                "incoming_max_abs_diff": in_agg["max_abs_diff"],
                "incoming_norm_violation": in_agg["max_norm_violation"],
                "output_passed": bool(out_agg["passed"]),
                "output_max_abs_diff": out_agg["max_abs_diff"],
                "output_max_rel_diff": out_agg["max_rel_diff"],
                "output_norm_violation": out_agg["max_norm_violation"],
                "delta_norm_violation": delta_nv,
                "amplification_ratio": amp_ratio,
                "nan_count": int(out_agg["nan_count"]),
                "inf_count": int(out_agg["inf_count"]),
                "worst_index": w_out.get("worst_index"),
                "ref_value": w_out.get("ref_value"),
                "cand_value": w_out.get("cand_value"),
                "_ref_out_cpu": r_rec["out_cpu"],
                "_ref_raw_in_cpu": r_rec.get("raw_in_cpu", _NO_REF_ACT),
            }
        )
    return rows, mode
