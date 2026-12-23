"""Parity accounting and alias topology of live and snapshotted output trees."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from typing import Any

import torch

from proofline.experiments.measurement.freeze import (
    _numpy_storage_and_offset,
)
from proofline.experiments.measurement.frozen import (
    _FrozenNdarray,
    _FrozenTensor,
)
from proofline.experiments.measurement.reachability import (
    _collect_all_reachable_ndarrays,
    _collect_all_reachable_tensors,
)
from proofline.experiments.measurement.storage import (
    _numpy_byte_intervals,
    _storage_byte_interval,
    _storage_identity_key,
)


@dataclass(slots=True)
class ParityStats:
    """One result per traversal. Keep the first failure and aggregate subsequent witnesses."""

    passed: bool = True
    reason: str = "ok"
    n_tensors: int = 0
    unique_tensor_pairs_compared: int = 0
    n_elements_compared: int = 0
    n_numeric_non_tensor_leaves: int = 0
    n_metadata_leaves: int = 0
    output_alias_consistent: bool = True
    output_storage_alias_consistent: bool = True
    max_abs_diff: float = 0.0
    max_rel_diff: float = 0.0
    max_norm_violation: float = 0.0
    norm_violation_inf: bool = False
    has_nan_or_inf: bool = False
    diff_overflow: bool = False

    def fail(self, msg: str) -> None:
        if self.passed:
            self.reason = msg
        self.passed = False

    def record_normalized(self, err_v: float, tol_v: float) -> None:
        if err_v <= 0.0:
            return
        if tol_v <= 0.0 or not math.isfinite(tol_v):
            self.norm_violation_inf = True
            return
        nv = err_v / tol_v
        if math.isfinite(nv):
            self.max_norm_violation = max(self.max_norm_violation, nv)
        else:
            self.norm_violation_inf = True

    def counts(self) -> tuple[int, int, int, int]:
        return (
            self.n_tensors,
            self.n_elements_compared,
            self.n_numeric_non_tensor_leaves,
            self.n_metadata_leaves,
        )

    def repeat(self, counts: tuple[int, int, int, int]) -> None:
        tensors, elements, scalars, metadata = counts
        self.n_tensors += tensors
        self.n_elements_compared += elements
        self.n_numeric_non_tensor_leaves += scalars
        self.n_metadata_leaves += metadata

    def report(self) -> dict[str, Any]:
        if (not self.output_alias_consistent) or (not self.output_storage_alias_consistent):
            self.fail(
                "output aliasing mismatch between reference and candidate "
                f"(object_alias_consistent={self.output_alias_consistent}, "
                f"storage_alias_consistent={self.output_storage_alias_consistent})"
            )
        if self.passed and self.diff_overflow:
            self.fail("difference overflow prevents verified numerical parity")
        if self.passed and self.n_elements_compared == 0 and self.n_numeric_non_tensor_leaves == 0:
            self.passed = False
            self.reason = "unverifiable: 0 numerical tensor elements or verifiable numeric scalar leaves compared"

        return {
            "passed": bool(self.passed),
            "reason": self.reason,
            "n_tensors": self.n_tensors,
            "unique_tensor_pairs_compared": self.unique_tensor_pairs_compared,
            "n_elements_compared": self.n_elements_compared,
            "n_numeric_non_tensor_leaves": self.n_numeric_non_tensor_leaves,
            "n_metadata_leaves": self.n_metadata_leaves,
            "n_non_tensor_leaves": self.n_numeric_non_tensor_leaves,
            "output_alias_consistent": bool(self.output_alias_consistent),
            "output_storage_alias_consistent": bool(self.output_storage_alias_consistent),
            "max_abs_diff": self.max_abs_diff if not (self.has_nan_or_inf or self.diff_overflow) else None,
            "max_rel_diff": self.max_rel_diff if not (self.has_nan_or_inf or self.diff_overflow) else None,
            "max_norm_violation": (
                self.max_norm_violation
                if not (self.has_nan_or_inf or self.diff_overflow or self.norm_violation_inf)
                else None
            ),
            "has_nan_or_inf": self.has_nan_or_inf,
            "diff_overflow": self.diff_overflow,
        }


_PhysicalMap = dict[int, tuple[tuple[Any, ...], tuple[Any, ...]]]


def _build_unfrozen_phys_map(root_o: Any) -> _PhysicalMap:
    """Identify physically overlapping but logically separate storage records."""
    _np_phys_mod: Any = sys.modules.get("numpy")
    iv_recs: list[tuple[int, str, Any, str, int, int]] = []
    for _t in _collect_all_reachable_tensors(root_o):
        _iv = _storage_byte_interval(_t)
        if _iv is not None:
            iv_recs.append((id(_t), "t", _iv[3], _iv[0], _iv[1], _iv[2]))
    if _np_phys_mod is not None:
        for _nd in _collect_all_reachable_ndarrays(root_o):
            _stk, _bgk, _, _ = _numpy_storage_and_offset(_nd, id(_nd))
            _nd_sk = (
                _stk
                if (isinstance(_bgk, tuple) and len(_bgk) == 2 and _bgk[0] == "tensor_base")
                else ("raw_np", _stk)
            )
            for _dev_n, _s_n, _e_n, _ in _numpy_byte_intervals(_nd):
                iv_recs.append((id(_nd), "nd", _nd_sk, _dev_n, _s_n, _e_n))
    if len(iv_recs) < 2:
        return {}
    by_dev: dict[str, list[tuple[int, int, int, str, Any]]] = {}
    for _oid, _kind, _sk, _dev, _s, _e in iv_recs:
        by_dev.setdefault(_dev, []).append((_s, _e, _oid, _kind, _sk))
    parent_oid: dict[int, int] = {}

    def _find_oid(x: int) -> int:
        while parent_oid.get(x, x) != x:
            parent_oid[x] = parent_oid.get(parent_oid[x], parent_oid[x])
            x = parent_oid[x]
        return x

    def _union_oid(a: int, b: int) -> None:
        ra, rb = _find_oid(a), _find_oid(b)
        if ra != rb:
            parent_oid[rb] = ra

    kind_sk_by_oid: dict[int, tuple[str, Any]] = {}
    for _dev_list in by_dev.values():
        _dev_list.sort(key=lambda it: (it[0], it[1]))
        comp: list[tuple[int, str, Any]] = []
        comp_end = -1
        for _s, _e, _oid, _kind, _sk in _dev_list:
            kind_sk_by_oid[_oid] = (_kind, _sk)
            if not comp or _s < comp_end:
                comp.append((_oid, _kind, _sk))
                if _e > comp_end:
                    comp_end = _e
            else:
                if len({(_k, _s_k) for _, _k, _s_k in comp}) >= 2:
                    anchor = comp[0][0]
                    for _c_oid, _, _ in comp[1:]:
                        _union_oid(anchor, _c_oid)
                comp = [(_oid, _kind, _sk)]
                comp_end = _e
        if len({(_k, _s_k) for _, _k, _s_k in comp}) >= 2:
            anchor = comp[0][0]
            for _c_oid, _, _ in comp[1:]:
                _union_oid(anchor, _c_oid)
    if not parent_oid:
        return {}
    comps: dict[int, list[int]] = {}
    for _oid in kind_sk_by_oid:
        _r = _find_oid(_oid)
        comps.setdefault(_r, []).append(_oid)
    phys_map: dict[int, tuple[tuple[Any, ...], tuple[Any, ...]]] = {}
    cid = 0
    for _members in comps.values():
        if len({kind_sk_by_oid[m] for m in _members}) >= 2:
            c_st_k = ("unfrozen_phys", cid)
            c_bg_k = ("unfrozen_phys_bg", cid)
            cid += 1
            for _m_oid in _members:
                phys_map[_m_oid] = (c_st_k, c_bg_k)
    return phys_map


@dataclass(slots=True)
class _IdentityPairs:
    """A repeated identity on either side must map to exactly its first partner."""

    forward: dict[Any, Any] = field(default_factory=dict)
    reverse: dict[Any, Any] = field(default_factory=dict)

    def bind(self, ref: Any, cand: Any) -> bool:
        first_candidate: Any = self.forward.setdefault(ref, cand)
        first_reference: Any = self.reverse.setdefault(cand, ref)
        return first_candidate == cand and first_reference == ref


@dataclass(slots=True)
class _StorageView:
    """Tensor and ndarray views use byte units here, regardless of origin."""

    storage: Any
    base: Any
    is_view: bool
    offset: int
    strides: tuple[int, ...]
    itemsize: int
    input_object: Any = None
    input_storage: Any = None
    input_base: Any = None
    input_anchor: int | None = None
    post: tuple[Any, ...] = (None, None, None, None)

    @classmethod
    def read(cls, obj: Any, physical: _PhysicalMap) -> _StorageView:
        if isinstance(obj, (_FrozenTensor, _FrozenNdarray)):
            size: int
            offset: int
            strides: tuple[int, ...]
            if isinstance(obj, _FrozenTensor):
                size = obj.orig_element_size
                offset = obj.orig_offset * size
                strides = tuple(s * size for s in obj.orig_stride)
            else:
                size = obj.orig_itemsize
                offset = obj.orig_rel_byte_offset
                strides = obj.orig_strides
            return cls(
                obj.orig_storage_alias_id,
                obj.orig_base_group_id,
                obj.orig_is_view,
                offset,
                strides,
                size,
                obj.orig_input_obj_id,
                obj.orig_input_st_id,
                obj.orig_input_base_id,
                obj.orig_input_st_anchor_offset,
                obj.post_input_alias if isinstance(obj.post_input_alias, tuple) else (None, None, None, None),
            )
        key: int = id(obj)
        shared: tuple[Any, Any] | None = physical.get(key)
        storage: Any
        base: Any
        if torch.is_tensor(obj):
            if shared is None:
                storage = _storage_identity_key(obj) or ("obj", key)
                base = ("tensor_base", id(obj._base if obj._base is not None else obj))
            else:
                storage, base = shared
            size = max(1, int(obj.element_size()))
            return cls(
                storage,
                base,
                obj._base is not None,
                int(obj.storage_offset()) * size,
                tuple(s * size for s in obj.stride()),
                size,
            )
        storage, base, offset, size = _numpy_storage_and_offset(obj, key)
        if shared is not None:
            storage, base = shared
        elif not (isinstance(base, tuple) and len(base) == 2 and base[0] == "tensor_base"):
            storage, base = ("raw_np", storage), ("raw_np_bg", base)
        return cls(storage, base, obj.base is not None, offset, tuple(int(s) for s in obj.strides), size)


@dataclass(slots=True)
class _Layout:
    ref_anchor: int
    cand_anchor: int
    first_matches: bool


@dataclass(slots=True)
class AliasTracker:
    """Track object, storage and base-view identities separately across recursive calls."""

    stats: ParityStats
    require_dtype_match: bool
    ref_physical: _PhysicalMap
    cand_physical: _PhysicalMap
    objects: _IdentityPairs = field(default_factory=_IdentityPairs)
    storages: _IdentityPairs = field(default_factory=_IdentityPairs)
    bases: _IdentityPairs = field(default_factory=_IdentityPairs)
    layouts: dict[Any, _Layout] = field(default_factory=dict)

    def record_object(self, r_o: Any, c_o: Any) -> None:
        if not self.objects.bind(id(r_o), id(c_o)):
            self.stats.output_alias_consistent = False
        r_in_m = getattr(r_o, "orig_input_obj_id", None)
        c_in_m = getattr(c_o, "orig_input_obj_id", None)
        if r_in_m != c_in_m:
            self.stats.output_alias_consistent = False
        r_post_a = getattr(r_o, "post_input_alias", None)
        c_post_a = getattr(c_o, "post_input_alias", None)
        r_post_obj = r_post_a[0] if isinstance(r_post_a, tuple) else None
        c_post_obj = c_post_a[0] if isinstance(c_post_a, tuple) else None
        if r_post_obj != c_post_obj:
            self.stats.output_alias_consistent = False

    def record_storage(self, ref: Any, cand: Any) -> None:
        r: _StorageView = _StorageView.read(ref, self.ref_physical)
        c: _StorageView = _StorageView.read(cand, self.cand_physical)
        if not self.storages.bind(r.storage, c.storage) or not self.bases.bind(r.base, c.base):
            self.stats.output_storage_alias_consistent = False
        if r.input_object != c.input_object or r.post[0] != c.post[0]:
            self.stats.output_alias_consistent = False
        if (
            r.is_view != c.is_view
            or r.input_storage != c.input_storage
            or r.input_base != c.input_base
            or r.post[1:3] != c.post[1:3]
        ):
            self.stats.output_storage_alias_consistent = False

        # A standalone allocation may have a different layout. Its layout becomes
        # observable when a second output or an input shares the same storage.
        layout: _Layout | None = self.layouts.get(r.storage)
        if layout is None:
            anchored: bool = r.input_storage is not None or r.post[1] is not None
            a: int | None = r.input_anchor if r.input_storage is not None else r.post[3]
            b: int | None = c.input_anchor if r.input_storage is not None else c.post[3]
            if not anchored or a is None or b is None:
                a, b = r.offset, c.offset
            matches: bool = self._layout_matches(r, c, a, b)
            self.layouts[r.storage] = _Layout(a, b, matches)
            if anchored and not matches:
                self.stats.output_storage_alias_consistent = False
        elif not layout.first_matches or not self._layout_matches(r, c, layout.ref_anchor, layout.cand_anchor):
            self.stats.output_storage_alias_consistent = False

    def _layout_matches(self, r: _StorageView, c: _StorageView, a: int, b: int) -> bool:
        ro: int = r.offset - a
        co: int = c.offset - b
        if self.require_dtype_match:
            return ro == co and r.strides == c.strides
        # Cross-dtype comparisons preserve relative distances in elements.
        er: int = max(1, r.itemsize)
        ec: int = max(1, c.itemsize)
        return (
            ro * ec == co * er
            and len(r.strides) == len(c.strides)
            and all(x * ec == y * er for x, y in zip(r.strides, c.strides))
        )
