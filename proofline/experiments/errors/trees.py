"""Walk corresponding output structures and aggregate element witnesses."""

from __future__ import annotations

import collections
import dataclasses
import enum
import heapq
import math
import sys
import types
from decimal import Decimal
from fractions import Fraction
from typing import Any, Mapping, Sequence

import torch

from proofline._native import witness
from proofline.experiments.errors.equality import (
    _structured_direct_padding_indices,
    _structured_padding_equal,
    _trees_bit_exact_equal,
)
from proofline.experiments.errors.inspection import (
    _is_custom_attr_obj,
    _is_plain_record_obj,
    _raw_complex,
    _raw_float,
    _raw_int,
    _safe_cls_dict,
    _safe_dc_field,
    _safe_mro,
    _safe_type_name,
    _type_is_any,
)
from proofline.experiments.errors.numpy_witness import (
    _numpy_numeric_array_witness,
)
from proofline.experiments.errors.scalars import (
    _safe_float_inf,
    _safe_scalar_val,
)
from proofline.experiments.errors.snapshot import (
    _OpaqueDetachedSnapshot,
)
from proofline.experiments.errors.tensor import (
    _tensor_leaf_witness,
)
from proofline.experiments.measurement.inspection import (
    _static_dict_items,
    _static_len,
    _static_seq_iter,
)
from proofline.experiments.measurement.storage import _contains_tensor

CycleState = tuple[dict[int, str], dict[int, str], set[tuple[int, int]]]


def _struct_mm(p_str: str, rv: Any, cv: Any, *, kind: str = "structural_mismatch", **extra: Any) -> dict[str, Any]:
    return {
        "path": p_str, "kind": kind, **extra, "passed": False,
        "max_abs_diff": None, "worst_abs_diff": None, "max_rel_diff": None,
        "max_norm_violation": float("inf"), "worst_index": None, "max_abs_index": None,
        "ref_value": rv, "cand_value": cv,
        "nan_count": 0, "inf_count": 0, "nonfinite_mismatch_count": 0, "fraction_failing": 1.0,
    }

def _collect_tree_witnesses(
    ref_out: Any,
    cand_out: Any,
    *,
    path: str = "out",
    rtol: float,
    atol: float,
    _cyc_state: CycleState | None = None,
) -> list[dict[str, Any]]:
    if torch.is_tensor(ref_out) and torch.is_tensor(cand_out):
        return [_tensor_leaf_witness(ref_out, cand_out, path=path, rtol=rtol, atol=atol)]
    node: _ComparisonNode = _ComparisonNode(path, rtol, atol, _cyc_state)
    return node.visit(ref_out, cand_out)


class _ComparisonNode:
    """One path in a pair of graphs. Descendants share cycle bookkeeping only."""

    def __init__(self, path: str, rtol: float, atol: float, state: CycleState | None) -> None:
        self.path: str = path
        self.rtol: float = rtol
        self.atol: float = atol
        self.cyc_state: CycleState = state if state is not None else ({}, {}, set())
        self.active_ref, self.active_cand, self.visited_pairs = self.cyc_state
        self.np_mod: Any = sys.modules.get("numpy")
        self.out: list[dict[str, Any]] = []

    def visit(self, ref_out: Any, cand_out: Any) -> list[dict[str, Any]]:
        if isinstance(ref_out, _OpaqueDetachedSnapshot) or isinstance(cand_out, _OpaqueDetachedSnapshot):
            self.out.append(
                _struct_mm(
                    self.path,
                    f"<uncopyable:{ref_out.type_name}:{ref_out.copy_error}>" if isinstance(ref_out, _OpaqueDetachedSnapshot) else _safe_scalar_val(ref_out),
                    f"<uncopyable:{cand_out.type_name}:{cand_out.copy_error}>" if isinstance(cand_out, _OpaqueDetachedSnapshot) else _safe_scalar_val(cand_out),
                )
            )
            return self.out
        if self.np_mod is not None and isinstance(ref_out, self.np_mod.ndarray) and isinstance(cand_out, self.np_mod.ndarray):
            return self._array(ref_out, cand_out)
        if self.np_mod is not None and isinstance(ref_out, self.np_mod.generic) and isinstance(cand_out, self.np_mod.generic):
            result = self._numpy_scalar(ref_out, cand_out)
            if result is not None:
                return result
        is_plain_rec_pair = type(ref_out) is type(cand_out) and _is_plain_record_obj(ref_out)
        is_custom_attr_pair = (not is_plain_rec_pair) and type(ref_out) is type(cand_out) and _is_custom_attr_obj(ref_out)
        self.is_num_sub_pair: bool = (
            type(ref_out) is type(cand_out)
            and isinstance(ref_out, (int, float, complex))
            and not isinstance(ref_out, (bool, enum.Enum))
            and not _type_is_any(ref_out, (int, float, complex))
        )
        is_compound = (
            isinstance(ref_out, (tuple, list, collections.deque, dict, set, frozenset))
            or (dataclasses.is_dataclass(ref_out) and not isinstance(ref_out, type))
            or (self.np_mod is not None and isinstance(ref_out, self.np_mod.ndarray) and ref_out.dtype.hasobject)
            or isinstance(cand_out, (tuple, list, collections.deque, dict, set, frozenset))
            or (dataclasses.is_dataclass(cand_out) and not isinstance(cand_out, type))
            or (self.np_mod is not None and isinstance(cand_out, self.np_mod.ndarray) and cand_out.dtype.hasobject)
            or is_plain_rec_pair
            or is_custom_attr_pair
            or self.is_num_sub_pair
        )
        if is_compound:
            rid_c = id(ref_out)
            cid_c = id(cand_out)
            r_cyc = self.active_ref.get(rid_c)
            c_cyc = self.active_cand.get(cid_c)
            if r_cyc is not None or c_cyc is not None:
                if r_cyc == c_cyc and type(ref_out) is type(cand_out):
                    return self.out
                self.out.append(_struct_mm(self.path, f"<cycle->{r_cyc}>" if r_cyc is not None else "<non-cycle>", f"<cycle->{c_cyc}>" if c_cyc is not None else "<non-cycle>"))
                return self.out
            if (rid_c, cid_c) in self.visited_pairs:
                return self.out
            self.visited_pairs.add((rid_c, cid_c))
        if (
            type(ref_out) is type(cand_out)
            and isinstance(ref_out, tuple)
            and isinstance(getattr(ref_out, "_fields", None), tuple)
            and _static_len(ref_out) == _static_len(cand_out)
            and len(ref_out._fields) == _static_len(ref_out)
        ):
            return self._namedtuple(ref_out, cand_out)
        if (
            type(ref_out) is type(cand_out)
            and isinstance(ref_out, (tuple, list, collections.deque))
            and _static_len(ref_out) == _static_len(cand_out)
            and (not isinstance(ref_out, collections.deque) or ref_out.maxlen == cand_out.maxlen)
        ):
            return self._sequence(ref_out, cand_out)
        if (
            type(ref_out) is type(cand_out)
            and isinstance(ref_out, dict)
            and _static_len(ref_out) == _static_len(cand_out)
            and (
                not isinstance(ref_out, collections.defaultdict)
                or ref_out.default_factory is cand_out.default_factory
            )
        ):
            result = self._mapping(ref_out, cand_out)
            if result is not None:
                return result
        if type(ref_out) is type(cand_out) and isinstance(ref_out, (set, frozenset)) and _static_len(ref_out) == _static_len(cand_out):
            return self._set(ref_out, cand_out)
        if (
            type(ref_out) is type(cand_out)
            and dataclasses.is_dataclass(ref_out)
            and not isinstance(ref_out, type)
        ):
            return self._record(ref_out, cand_out)
        if is_plain_rec_pair:
            return self._plain(ref_out, cand_out)
        if type(ref_out) is bool and type(cand_out) is bool:
            return self._bool(ref_out, cand_out)
        _num_types_compat = (
            type(ref_out) is type(cand_out)
            or (
                _type_is_any(ref_out, (int, float, complex))
                and _type_is_any(cand_out, (int, float, complex))
            )
        )
        if (
            _num_types_compat
            and isinstance(ref_out, int)
            and isinstance(cand_out, int)
            and not isinstance(ref_out, bool)
            and not isinstance(cand_out, bool)
        ):
            return self._integer(ref_out, cand_out)
        if (
            _num_types_compat
            and isinstance(ref_out, (int, float))
            and isinstance(cand_out, (int, float))
            and not isinstance(ref_out, bool)
            and not isinstance(cand_out, bool)
        ):
            return self._real(ref_out, cand_out)
        if (
            _num_types_compat
            and isinstance(ref_out, (int, float, complex))
            and isinstance(cand_out, (int, float, complex))
            and not isinstance(ref_out, bool)
            and not isinstance(cand_out, bool)
            and (isinstance(ref_out, complex) or isinstance(cand_out, complex))
        ):
            return self._complex(ref_out, cand_out)
        if type(ref_out) is type(cand_out) and isinstance(ref_out, Decimal):
            return self._decimal(ref_out, cand_out)
        if type(ref_out) is not type(cand_out):
            same_obj = False
        elif isinstance(ref_out, (tuple, list, collections.deque, dict, set, frozenset)):
            # Any structurally matching container pair (same type, length, keys/elements, maxlen, default_factory)
            # has already been handled and returned above; reaching this fallback means a structural mismatch
            # (never let a permissive container subclass `__eq__` mask differing lengths/keys/elements).
            same_obj = False
        elif isinstance(ref_out, bytearray):
            same_obj = bool(bytearray.__eq__(ref_out, cand_out))
        elif isinstance(ref_out, bytes):
            same_obj = bool(bytes.__eq__(ref_out, cand_out))
        elif isinstance(ref_out, str):
            same_obj = bool(str.__eq__(ref_out, cand_out))
        else:
            try:
                eq_res = ref_out == cand_out
                same_obj = bool(eq_res.numel() == 1 and eq_res.item()) if torch.is_tensor(eq_res) else bool(eq_res)
            except Exception:
                same_obj = False
        if not same_obj:
            self.out.append(_struct_mm(self.path, _safe_scalar_val(ref_out), _safe_scalar_val(cand_out)))
        elif is_custom_attr_pair or (
            isinstance(ref_out, (bytearray, bytes, str)) and not _type_is_any(ref_out, (bytearray, bytes, str))
        ):
            # Never let a permissive custom `__eq__` (e.g. comparing only a tag) mask differing tensor/numeric fields.
            self.active_ref[id(ref_out)] = self.path
            self.active_cand[id(cand_out)] = self.path
            try:
                self._collect_extra_attr_witnesses(ref_out, cand_out)
            finally:
                self.active_ref.pop(id(ref_out), None)
                self.active_cand.pop(id(cand_out), None)
        return self.out

    def _collect_extra_attr_witnesses(
        self,
        r_obj: Any,
        c_obj: Any,
        *,
        skip_names: frozenset[str] = frozenset(),
    ) -> None:
        ref_extra: dict[str, Any] = {}
        cand_extra: dict[str, Any] = {}
        try:
            r_dict = object.__getattribute__(r_obj, "__dict__")
            if isinstance(r_dict, dict):
                for ek, ev in r_dict.items():
                    if ek not in skip_names:
                        ref_extra[ek] = ev
        except AttributeError:
            pass
        try:
            c_dict = object.__getattribute__(c_obj, "__dict__")
            if isinstance(c_dict, dict):
                for ek, ev in c_dict.items():
                    if ek not in skip_names:
                        cand_extra[ek] = ev
        except AttributeError:
            pass
        for cls_mro in _safe_mro(r_obj):
            mro_d = _safe_cls_dict(cls_mro)
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__") or sname in skip_names:
                    continue
                desc = mro_d.get(sname)
                if isinstance(desc, types.MemberDescriptorType):
                    try:
                        ref_extra[sname] = desc.__get__(r_obj, type(r_obj))
                    except AttributeError:
                        pass
                    try:
                        cand_extra[sname] = desc.__get__(c_obj, type(c_obj))
                    except AttributeError:
                        pass
        def _safe_extra_key_sort(k_ex: Any) -> tuple[str, str]:
            try:
                return (_safe_type_name(k_ex), str(k_ex))
            except Exception:
                return (_safe_type_name(k_ex), f"<{id(k_ex)}>")

        for ek in sorted(set(ref_extra.keys()) | set(cand_extra.keys()), key=_safe_extra_key_sort):
            in_r = ek in ref_extra
            in_c = ek in cand_extra
            if in_r != in_c:
                self.out.append(_struct_mm(f"{self.path}.{ek}", "<unset>" if not in_r else _safe_scalar_val(ref_extra[ek]), "<unset>" if not in_c else _safe_scalar_val(cand_extra[ek])))
            else:
                self.out.extend(_collect_tree_witnesses(ref_extra[ek], cand_extra[ek], path=f"{self.path}.{ek}", rtol=self.rtol, atol=self.atol, _cyc_state=self.cyc_state))

    def _maybe_collect_numeric_subclass_attrs(self,ref_out: Any,cand_out: Any) -> None:
        if self.is_num_sub_pair:
            self.active_ref[id(ref_out)] = self.path
            self.active_cand[id(cand_out)] = self.path
            try:
                self._collect_extra_attr_witnesses(ref_out, cand_out)
            finally:
                self.active_ref.pop(id(ref_out), None)
                self.active_cand.pop(id(cand_out), None)


    def _array(self, ref_out: Any, cand_out: Any) -> list[dict[str, Any]]:
        if tuple(ref_out.shape) != tuple(cand_out.shape):
            self.out.append(_struct_mm(self.path, str(ref_out.shape), str(cand_out.shape), kind="shape_mismatch", shape_ref=list(ref_out.shape), shape_cand=list(cand_out.shape)))
            return self.out
        if ref_out.dtype.kind in ("b", "i", "u", "f", "c") and cand_out.dtype.kind in ("b", "i", "u", "f", "c"):
            try:
                rt_np = torch.from_numpy(self.np_mod.ascontiguousarray(ref_out))
                ct_np = torch.from_numpy(self.np_mod.ascontiguousarray(cand_out))
                w_np = _tensor_leaf_witness(rt_np, ct_np, path=self.path, rtol=self.rtol, atol=self.atol)
                if w_np.get("kind") in ("tensor", "bool_tensor", "int_tensor"):
                    w_np["kind"] = "ndarray"
                self.out.append(w_np)
                return self.out
            except Exception:
                if (ref_out.dtype.kind == "b") == (cand_out.dtype.kind == "b") and ref_out.dtype.kind != "b":
                    self.out.append(
                        _numpy_numeric_array_witness(
                            self.np_mod, ref_out, cand_out, path=self.path, rtol=self.rtol, atol=self.atol, kind="ndarray"
                        )
                    )
                    return self.out
        if ref_out.dtype.kind == "O" and cand_out.dtype.kind == "O":
            rid_o = id(ref_out)
            cid_o = id(cand_out)
            r_cyc_o = self.active_ref.get(rid_o)
            c_cyc_o = self.active_cand.get(cid_o)
            if r_cyc_o is not None or c_cyc_o is not None:
                if (
                    r_cyc_o == c_cyc_o
                    and type(ref_out) is type(cand_out)
                    and ref_out.shape == cand_out.shape
                    and ref_out.dtype == cand_out.dtype
                ):
                    return self.out
                self.out.append(_struct_mm(self.path, f"<cycle->{r_cyc_o}>" if r_cyc_o is not None else "<non-cycle>", f"<cycle->{c_cyc_o}>" if c_cyc_o is not None else "<non-cycle>"))
                return self.out
            if (rid_o, cid_o) in self.visited_pairs:
                return self.out
            self.visited_pairs.add((rid_o, cid_o))
            self.active_ref[rid_o] = self.path
            self.active_cand[cid_o] = self.path
            try:
                for idx_n in self.np_mod.ndindex(ref_out.shape):
                    self.out.extend(
                        _collect_tree_witnesses(
                            ref_out[idx_n],
                            cand_out[idx_n],
                            path=f"{self.path}[{','.join(str(i) for i in idx_n)}]",
                            rtol=self.rtol,
                            atol=self.atol,
                            _cyc_state=self.cyc_state,
                        )
                    )
            finally:
                self.active_ref.pop(rid_o, None)
                self.active_cand.pop(cid_o, None)
            return self.out
        if ref_out.dtype.names and ref_out.dtype == cand_out.dtype:
            rid_sv = id(ref_out)
            cid_sv = id(cand_out)
            r_cyc_sv = self.active_ref.get(rid_sv)
            c_cyc_sv = self.active_cand.get(cid_sv)
            if r_cyc_sv is not None or c_cyc_sv is not None:
                if r_cyc_sv == c_cyc_sv and type(ref_out) is type(cand_out) and ref_out.shape == cand_out.shape and ref_out.dtype == cand_out.dtype:
                    return self.out
                self.out.append(_struct_mm(self.path, f"<cycle->{r_cyc_sv}>" if r_cyc_sv is not None else "<non-cycle>", f"<cycle->{c_cyc_sv}>" if c_cyc_sv is not None else "<non-cycle>"))
                return self.out
            if (rid_sv, cid_sv) in self.visited_pairs:
                return self.out
            self.visited_pairs.add((rid_sv, cid_sv))
            self.active_ref[rid_sv] = self.path
            self.active_cand[cid_sv] = self.path
            try:
                for fn_s in ref_out.dtype.names:
                    self.out.extend(
                        _collect_tree_witnesses(
                            ref_out[fn_s],
                            cand_out[fn_s],
                            path=f"{self.path}.{fn_s}",
                            rtol=self.rtol,
                            atol=self.atol,
                            _cyc_state=self.cyc_state,
                        )
                    )
                pad_s = _structured_direct_padding_indices(ref_out.dtype)
                if pad_s and not _structured_padding_equal(ref_out, cand_out, pad_s, self.np_mod):
                    self.out.append(_struct_mm(f"{self.path}.__padding__", f"structured_padding(dtype={ref_out.dtype}, offsets={list(pad_s)})", "padding_bytes_differ"))
            finally:
                self.active_ref.pop(rid_sv, None)
                self.active_cand.pop(cid_sv, None)
            return self.out
        eq_arr = bool(ref_out.dtype == cand_out.dtype and self.np_mod.array_equal(ref_out, cand_out))
        if not eq_arr:
            self.out.append(_struct_mm(self.path, f"ndarray(shape={ref_out.shape}, dtype={ref_out.dtype})", f"ndarray(shape={cand_out.shape}, dtype={cand_out.dtype})"))
        return self.out

    def _numpy_scalar(self, ref_out: Any, cand_out: Any) -> list[dict[str, Any]] | None:
        if isinstance(ref_out, self.np_mod.void) and isinstance(cand_out, self.np_mod.void):
            if ref_out.dtype == cand_out.dtype and ref_out.dtype.names:
                rid_vd = id(ref_out)
                cid_vd = id(cand_out)
                r_cyc_vd = self.active_ref.get(rid_vd)
                c_cyc_vd = self.active_cand.get(cid_vd)
                if r_cyc_vd is not None or c_cyc_vd is not None:
                    if r_cyc_vd == c_cyc_vd and ref_out.dtype == cand_out.dtype:
                        return self.out
                    self.out.append(_struct_mm(self.path, f"<cycle->{r_cyc_vd}>" if r_cyc_vd is not None else "<non-cycle>", f"<cycle->{c_cyc_vd}>" if c_cyc_vd is not None else "<non-cycle>"))
                    return self.out
                if (rid_vd, cid_vd) in self.visited_pairs:
                    return self.out
                self.visited_pairs.add((rid_vd, cid_vd))
                self.active_ref[rid_vd] = self.path
                self.active_cand[cid_vd] = self.path
                try:
                    for fn_vd in ref_out.dtype.names:
                        self.out.extend(
                            _collect_tree_witnesses(
                                ref_out[fn_vd],
                                cand_out[fn_vd],
                                path=f"{self.path}.{fn_vd}",
                                rtol=self.rtol,
                                atol=self.atol,
                                _cyc_state=self.cyc_state,
                            )
                        )
                    pad_vd_w = _structured_direct_padding_indices(ref_out.dtype)
                    if pad_vd_w and not _structured_padding_equal(ref_out, cand_out, pad_vd_w, self.np_mod):
                        self.out.append(_struct_mm(f"{self.path}.__padding__", f"structured_padding(dtype={ref_out.dtype}, offsets={list(pad_vd_w)})", "padding_bytes_differ"))
                finally:
                    self.active_ref.pop(rid_vd, None)
                    self.active_cand.pop(cid_vd, None)
                return self.out
            if ref_out.dtype != cand_out.dtype or bytes(ref_out) != bytes(cand_out):
                self.out.append(_struct_mm(self.path, f"void(dtype={ref_out.dtype})", f"void(dtype={cand_out.dtype})"))
            return self.out
        rk_np = ref_out.dtype.kind
        ck_np = cand_out.dtype.kind
        if rk_np == "b" and ck_np == "b":
            rb_v, cb_v = bool(ref_out), bool(cand_out)
            if rb_v != cb_v:
                self.out.append(
                    {
                        "path": self.path,
                        "kind": "bool_scalar",
                        "passed": False,
                        "max_abs_diff": 1.0,
                        "worst_abs_diff": 1.0,
                        "max_rel_diff": float("inf") if not rb_v else 1.0,
                        "max_norm_violation": float("inf"),
                        "median_abs_diff": 1.0,
                        "p99_abs_diff": 1.0,
                        "worst_index": [],
                        "max_abs_index": [],
                        "ref_value": rb_v,
                        "cand_value": cb_v,
                        "nan_count": 0,
                        "inf_count": 0,
                        "nonfinite_mismatch_count": 0,
                        "underflow_flush_count": 0,
                        "fraction_failing": 1.0,
                        "sign_flipped": False,
                    }
                )
            return self.out
        if rk_np in ("i", "u", "f", "c") and ck_np in ("i", "u", "f", "c"):
            try:
                rt_ns = torch.from_numpy(self.np_mod.ascontiguousarray(self.np_mod.asarray(ref_out)))
                ct_ns = torch.from_numpy(self.np_mod.ascontiguousarray(self.np_mod.asarray(cand_out)))
                w_ns = _tensor_leaf_witness(rt_ns, ct_ns, path=self.path, rtol=self.rtol, atol=self.atol)
                if w_ns.get("kind") in ("tensor", "bool_tensor", "int_tensor"):
                    w_ns["kind"] = "numpy_scalar"
                w_ns["worst_index"] = []
                w_ns["max_abs_index"] = []
                self.out.append(w_ns)
                return self.out
            except Exception:
                self.out.append(
                    _numpy_numeric_array_witness(
                        self.np_mod,
                        self.np_mod.asarray(ref_out),
                        self.np_mod.asarray(cand_out),
                        path=self.path,
                        rtol=self.rtol,
                        atol=self.atol,
                        kind="numpy_scalar",
                    )
                )
                return self.out
        return None

    def _namedtuple(self, ref_out: Any, cand_out: Any) -> list[dict[str, Any]]:
        self.active_ref[id(ref_out)] = self.path
        self.active_cand[id(cand_out)] = self.path
        try:
            for fname, ra, ca in zip(ref_out._fields, _static_seq_iter(ref_out), _static_seq_iter(cand_out)):
                self.out.extend(_collect_tree_witnesses(ra, ca, path=f"{self.path}.{fname}", rtol=self.rtol, atol=self.atol, _cyc_state=self.cyc_state))
            self._collect_extra_attr_witnesses(ref_out, cand_out, skip_names=frozenset(ref_out._fields))
        finally:
            self.active_ref.pop(id(ref_out), None)
            self.active_cand.pop(id(cand_out), None)
        return self.out

    def _sequence(self, ref_out: Any, cand_out: Any) -> list[dict[str, Any]]:
        self.active_ref[id(ref_out)] = self.path
        self.active_cand[id(cand_out)] = self.path
        try:
            for i, (ra, ca) in enumerate(zip(_static_seq_iter(ref_out), _static_seq_iter(cand_out))):
                self.out.extend(_collect_tree_witnesses(ra, ca, path=f"{self.path}[{i}]", rtol=self.rtol, atol=self.atol, _cyc_state=self.cyc_state))
            if not _type_is_any(ref_out, (tuple, list, collections.deque)):
                self._collect_extra_attr_witnesses(ref_out, cand_out)
        finally:
            self.active_ref.pop(id(ref_out), None)
            self.active_cand.pop(id(cand_out), None)
        return self.out

    def _mapping(self, ref_out: Any, cand_out: Any) -> list[dict[str, Any]] | None:
        r_dict_items = _static_dict_items(ref_out)
        c_dict_items = _static_dict_items(cand_out)
        r_dict_keys = [rk for rk, _ in r_dict_items]
        c_dict_keys = [ck for ck, _ in c_dict_items]
        _same_dict_keys = False
        _c_kmap: dict[Any, tuple[Any, Any]] = {}
        try:
            _same_dict_keys = set(r_dict_keys) == set(c_dict_keys)
            if _same_dict_keys:
                _c_kmap = {ck: (ck, cv) for ck, cv in c_dict_items}
                _same_dict_keys = all(type(rk) is type(_c_kmap[rk][0]) for rk in r_dict_keys)
        except Exception:
            _same_dict_keys = False
        _ord_ok = (not isinstance(ref_out, collections.OrderedDict)) or (
            _same_dict_keys and r_dict_keys == c_dict_keys
        )
        if _same_dict_keys and _ord_ok:
            self.active_ref[id(ref_out)] = self.path
            self.active_cand[id(cand_out)] = self.path
            try:
                def _safe_key_sort(x: Any) -> str:
                    try:
                        return str(x)
                    except Exception:
                        return f"<{_safe_type_name(x)}:{id(x)}>"

                for k, rv_d in sorted(r_dict_items, key=lambda kv_s: _safe_key_sort(kv_s[0])):
                    ck_m, cv_d = _c_kmap[k]
                    if not _type_is_any(k, (str, bytes, int, bool, type(None))):
                        self.out.extend(
                            _collect_tree_witnesses(
                                k, ck_m, path=f"{self.path}.key[{_safe_key_sort(k)}]", rtol=0.0, atol=0.0, _cyc_state=self.cyc_state
                            )
                        )
                    self.out.extend(
                        _collect_tree_witnesses(
                            rv_d, cv_d, path=f"{self.path}[{_safe_key_sort(k)!r}]", rtol=self.rtol, atol=self.atol, _cyc_state=self.cyc_state
                        )
                    )
                if type(ref_out) is not dict:
                    self._collect_extra_attr_witnesses(ref_out, cand_out)
            finally:
                self.active_ref.pop(id(ref_out), None)
                self.active_cand.pop(id(cand_out), None)
            return self.out
        # Handle dicts with non-reflexive / identity-hashed keys (tensor-bearing keys or NaN scalar/tuple keys
        # such as `float("nan")`, `complex(nan, 0)`, `Decimal("NaN")`, `np.nan`).
        def _key_needs_structural_match(k_obj: Any, _seen_k: set[int] | None = None) -> bool:
            if _contains_tensor(k_obj):
                return True
            if isinstance(k_obj, float):
                return math.isnan(k_obj)
            if isinstance(k_obj, complex):
                return math.isnan(k_obj.real) or math.isnan(k_obj.imag)
            if isinstance(k_obj, Decimal):
                return bool(k_obj.is_nan())
            if self.np_mod is not None and isinstance(k_obj, self.np_mod.generic):
                if isinstance(k_obj, self.np_mod.void) and k_obj.dtype.names:
                    return any(_key_needs_structural_match(k_obj[fn_k], _seen_k) for fn_k in k_obj.dtype.names)
                if self.np_mod.issubdtype(k_obj.dtype, self.np_mod.floating):
                    return bool(self.np_mod.isnan(k_obj))
                if self.np_mod.issubdtype(k_obj.dtype, self.np_mod.complexfloating):
                    return bool(self.np_mod.isnan(k_obj.real) or self.np_mod.isnan(k_obj.imag))
                return False
            if isinstance(k_obj, (tuple, frozenset)):
                sk = _seen_k if _seen_k is not None else set()
                kid = id(k_obj)
                if kid in sk:
                    return False
                sk = sk | {kid}
                return any(_key_needs_structural_match(e_k, sk) for e_k in k_obj)
            try:
                return bool(k_obj != k_obj)
            except Exception:
                return True

        if any(_key_needs_structural_match(k) for k in r_dict_keys) and any(_key_needs_structural_match(k) for k in c_dict_keys):
            self.active_ref[id(ref_out)] = self.path
            self.active_cand[id(cand_out)] = self.path
            try:
                matched_kv_pairs: list[tuple[str, Any, Any]] | None = None
                matched_key_pairs: list[tuple[str, Any, Any]] = []
                if isinstance(ref_out, collections.OrderedDict):
                    cand_od_ok = True
                    od_pairs: list[tuple[str, Any, Any]] = []
                    od_key_pairs: list[tuple[str, Any, Any]] = []
                    for idx_od, ((rk, rv), (ck, cv)) in enumerate(zip(r_dict_items, c_dict_items)):
                        probe_cyc = (dict(self.active_ref), dict(self.active_cand), set(self.visited_pairs))
                        kws = _collect_tree_witnesses(
                            rk, ck, path=f"{self.path}.key[{idx_od}]", rtol=0.0, atol=0.0, _cyc_state=probe_cyc
                        )
                        if not _aggregate_witnesses(kws)["passed"]:
                            cand_od_ok = False
                            break
                        if not _type_is_any(rk, (str, bytes, int, bool, type(None))):
                            od_key_pairs.append((f"{self.path}.key[{idx_od}]", rk, ck))
                        od_pairs.append((f"{self.path}[{idx_od}]", rv, cv))
                    if cand_od_ok:
                        matched_kv_pairs = od_pairs
                        matched_key_pairs = od_key_pairs
                else:
                    exact_pairs: list[tuple[str, Any, Any]] = []
                    exact_key_pairs: list[tuple[str, Any, Any]] = []
                    rem_r_kv: list[tuple[Any, Any]] = []
                    used_exact_ck: set[Any] = set()
                    _c_non_t_kmap = {ck: (ck, cv) for ck, cv in c_dict_items if not _key_needs_structural_match(ck)}
                    for rk, rv in r_dict_items:
                        if (not _key_needs_structural_match(rk)) and rk in _c_non_t_kmap and type(rk) is type(_c_non_t_kmap[rk][0]):
                            ck_e, cv_e = _c_non_t_kmap[rk]
                            key_ok = _type_is_any(rk, (str, bytes, int, bool, type(None))) or bool(
                                _aggregate_witnesses(
                                    _collect_tree_witnesses(
                                        rk,
                                        ck_e,
                                        path=f"{self.path}.key[{rk!r}]",
                                        rtol=0.0,
                                        atol=0.0,
                                        _cyc_state=(dict(self.active_ref), dict(self.active_cand), set(self.visited_pairs)),
                                    )
                                )["passed"]
                            )
                            if key_ok:
                                if not _type_is_any(rk, (str, bytes, int, bool, type(None))):
                                    exact_key_pairs.append((f"{self.path}.key[{rk!r}]", rk, ck_e))
                                exact_pairs.append((f"{self.path}[{rk!r}]", rv, cv_e))
                                used_exact_ck.add(rk)
                                continue
                        rem_r_kv.append((rk, rv))
                    rem_c_kv = [(ck, cv) for ck, cv in c_dict_items if (_key_needs_structural_match(ck) or ck not in used_exact_ck)]
                    if len(rem_r_kv) == len(rem_c_kv):
                        m_tk = len(rem_r_kv)
                        adj_pass: list[list[int]] = [[] for _ in range(m_tk)]
                        adj_all: list[list[int]] = [[] for _ in range(m_tk)]
                        for ri_k, (rk, rv) in enumerate(rem_r_kv):
                            pref_ci: list[tuple[int, int]] = []
                            for ci_k, (ck, cv) in enumerate(rem_c_kv):
                                probe_cyc = (dict(self.active_ref), dict(self.active_cand), set(self.visited_pairs))
                                kws = _collect_tree_witnesses(
                                    rk, ck, path=f"{self.path}.key[{ri_k}]", rtol=0.0, atol=0.0, _cyc_state=probe_cyc
                                )
                                if _aggregate_witnesses(kws)["passed"]:
                                    v_probe_cyc = (dict(self.active_ref), dict(self.active_cand), set(self.visited_pairs))
                                    vws = _collect_tree_witnesses(
                                        rv, cv, path=f"{self.path}[tensor_key#{ri_k}]", rtol=self.rtol, atol=self.atol, _cyc_state=v_probe_cyc
                                    )
                                    v_ok = bool(_aggregate_witnesses(vws)["passed"])
                                    if v_ok:
                                        adj_pass[ri_k].append(ci_k)
                                    pref_ci.append((0 if v_ok else 1, ci_k))
                            pref_ci.sort()
                            adj_all[ri_k] = [ci_k for _, ci_k in pref_ci]

                        match_rk, _ = witness.match(adj_pass, adj_all)
                        if all(mc != -1 for mc in match_rk):
                            matched_kv_pairs = list(exact_pairs)
                            matched_key_pairs = list(exact_key_pairs)
                            for ri_k in range(m_tk):
                                rk_m, rv = rem_r_kv[ri_k]
                                ck_m, cv = rem_c_kv[match_rk[ri_k]]
                                if not _type_is_any(rk_m, (str, bytes, int, bool, type(None))):
                                    matched_key_pairs.append((f"{self.path}.key[{ri_k}]", rk_m, ck_m))
                                matched_kv_pairs.append((f"{self.path}[key#{ri_k}]", rv, cv))
                if matched_kv_pairs is not None:
                    for k_sub_p, rk_m, ck_m in matched_key_pairs:
                        self.out.extend(_collect_tree_witnesses(rk_m, ck_m, path=k_sub_p, rtol=0.0, atol=0.0, _cyc_state=self.cyc_state))
                    for sub_p, rv, cv in matched_kv_pairs:
                        self.out.extend(_collect_tree_witnesses(rv, cv, path=sub_p, rtol=self.rtol, atol=self.atol, _cyc_state=self.cyc_state))
                    if type(ref_out) is not dict:
                        self._collect_extra_attr_witnesses(ref_out, cand_out)
                    return self.out
            finally:
                self.active_ref.pop(id(ref_out), None)
                self.active_cand.pop(id(cand_out), None)
        return None

    def _set(self, ref_out: Any, cand_out: Any) -> list[dict[str, Any]]:
        n_set = _static_len(ref_out)
        if n_set == 0:
            if not _type_is_any(ref_out, (set, frozenset)):
                self.active_ref[id(ref_out)] = self.path
                self.active_cand[id(cand_out)] = self.path
                try:
                    self._collect_extra_attr_witnesses(ref_out, cand_out)
                finally:
                    self.active_ref.pop(id(ref_out), None)
                    self.active_cand.pop(id(cand_out), None)
            return self.out
        ref_elems = list(_static_seq_iter(ref_out))
        cand_elems = list(_static_seq_iter(cand_out))

        def _fast_scalar_cannot_pass(a: Any, b: Any) -> bool:
            if isinstance(a, bool) or isinstance(b, bool):
                return False
            if not (isinstance(a, (int, float, complex)) and isinstance(b, (int, float, complex))):
                return False
            try:
                za = _raw_complex(a) if isinstance(a, complex) else complex(_raw_int(a) if isinstance(a, int) else _raw_float(a))
                zb = _raw_complex(b) if isinstance(b, complex) else complex(_raw_int(b) if isinstance(b, int) else _raw_float(b))
                if not (math.isfinite(za.real) and math.isfinite(za.imag) and math.isfinite(zb.real) and math.isfinite(zb.imag)):
                    return False
                ma = abs(za)
                mb = abs(zb)
                if ma > 1e150 or mb > 1e150:
                    return False
                bound = (float(self.atol) + float(self.rtol) * ma) * 1.001 + 1e-12
                return bool(abs(zb - za) > bound)
            except Exception:
                return False

        def _is_finite_real_scalar(x: Any) -> bool:
            # IEEE float64 represents integers losslessly only up to 2**53; larger ints must use exact Hopcroft-Karp.
            if type(x) is int:
                return abs(x) <= (1 << 53)
            if type(x) is float:
                return bool(math.isfinite(x) and abs(x) < 1e150)
            return False

        def _match_bipartite_exact(r_list: list[Any], c_list: list[Any]) -> list[dict[str, Any]]:
            m_n = len(r_list)
            if m_n == 0:
                return []
            # Exact O(n log n) EDF interval matching (O(n) memory, zero recursion) for 1D exact-float64 real scalar sets
            if (
                float(self.rtol) < 1e100
                and float(self.atol) < 1e150
                and all(_is_finite_real_scalar(x) for x in r_list)
                and all(_is_finite_real_scalar(x) for x in c_list)
            ):
                intervals: list[tuple[float, float, int]] = []
                for ri, rv in enumerate(r_list):
                    rv_f = float(rv)
                    tol_pad = (float(self.atol) + float(self.rtol) * abs(rv_f)) * (1.0 + 1e-12) + 1e-14
                    intervals.append((rv_f - tol_pad, rv_f + tol_pad, ri))
                intervals.sort(key=lambda it: (it[0], it[1], it[2]))
                c_sorted = sorted((float(cv), ci) for ci, cv in enumerate(c_list))
                match_r_real = [-1] * m_n
                used_c_real = [False] * m_n
                matched_ws_real: dict[int, list[dict[str, Any]]] = {}
                heap_active: list[tuple[float, int]] = []
                ptr_iv = 0
                for c_val, ci in c_sorted:
                    while ptr_iv < m_n and intervals[ptr_iv][0] <= c_val:
                        heapq.heappush(heap_active, (intervals[ptr_iv][1], intervals[ptr_iv][2]))
                        ptr_iv += 1
                    deferred_repush: list[tuple[float, int]] = []
                    while heap_active:
                        hi_v, ri = heapq.heappop(heap_active)
                        if hi_v < c_val:
                            continue
                        ws_try = _collect_tree_witnesses(
                            r_list[ri],
                            c_list[ci],
                            path=f"{self.path}{{{ri}}}",
                            rtol=self.rtol,
                            atol=self.atol,
                            _cyc_state=(dict(self.active_ref), dict(self.active_cand), set(self.visited_pairs)),
                        )
                        if _aggregate_witnesses(ws_try)["passed"]:
                            match_r_real[ri] = ci
                            used_c_real[ci] = True
                            matched_ws_real[ri] = ws_try
                            break
                        if c_val < float(r_list[ri]):
                            deferred_repush.append((hi_v, ri))
                    for item_dp in deferred_repush:
                        heapq.heappush(heap_active, item_dp)
                rem_r_real = sorted((float(r_list[ri]), ri) for ri in range(m_n) if match_r_real[ri] == -1)
                rem_c_real = sorted((float(c_list[ci]), ci) for ci in range(m_n) if not used_c_real[ci])
                for (_, ri), (_, ci) in zip(rem_r_real, rem_c_real):
                    match_r_real[ri] = ci
                    matched_ws_real[ri] = _collect_tree_witnesses(
                        r_list[ri], c_list[ci], path=f"{self.path}{{{ri}}}", rtol=self.rtol, atol=self.atol, _cyc_state=self.cyc_state
                    )
                res_real: list[dict[str, Any]] = []
                for ri in range(m_n):
                    res_real.extend(matched_ws_real[ri])
                return res_real

            # General iterative Hopcroft-Karp (ZERO recursion, O(n) witness memory — no O(n^2) witness cache!)
            adj_pass: list[list[int]] = [[] for _ in range(m_n)]
            for ri, re_el in enumerate(r_list):
                pass_cands: list[tuple[float, float, int]] = []
                for ci, ce_el in enumerate(c_list):
                    if _fast_scalar_cannot_pass(re_el, ce_el):
                        continue
                    ws_p = _collect_tree_witnesses(
                        re_el,
                        ce_el,
                        path=f"{self.path}{{{ri}}}",
                        rtol=self.rtol,
                        atol=self.atol,
                        _cyc_state=(dict(self.active_ref), dict(self.active_cand), set(self.visited_pairs)),
                    )
                    agg_p = _aggregate_witnesses(ws_p)
                    if agg_p["passed"]:
                        nv = agg_p["max_norm_violation"]
                        ad = agg_p["max_abs_diff"]
                        nv_f = float("inf") if nv == float("inf") else float(nv or 0.0)
                        ad_f = float("inf") if ad is None or ad == float("inf") else float(ad)
                        pass_cands.append((nv_f, ad_f, ci))
                pass_cands.sort()
                adj_pass[ri] = [ci for _, _, ci in pass_cands]

            match_r, match_c = witness.match(adj_pass)
            rem_r = [ri for ri in range(m_n) if match_r[ri] == -1]
            rem_c = [ci for ci in range(m_n) if match_c[ci] == -1]
            if rem_r:
                if len(rem_r) <= 128:
                    rem_edges: list[tuple[tuple[int, float, float], int, int]] = []
                    for ri in rem_r:
                        for ci in rem_c:
                            ws_rem = _collect_tree_witnesses(
                                r_list[ri],
                                c_list[ci],
                                path=f"{self.path}{{{ri}}}",
                                rtol=self.rtol,
                                atol=self.atol,
                                _cyc_state=(dict(self.active_ref), dict(self.active_cand), set(self.visited_pairs)),
                            )
                            agg_rem = _aggregate_witnesses(ws_rem)
                            nv = agg_rem["max_norm_violation"]
                            ad = agg_rem["max_abs_diff"]
                            ck = (
                                0 if agg_rem["passed"] else 1,
                                float("inf") if nv == float("inf") else float(nv or 0.0),
                                float("inf") if ad is None or ad == float("inf") else float(ad),
                            )
                            rem_edges.append((ck, ri, ci))
                    rem_edges.sort()
                    rem_r_done: set[int] = set()
                    rem_c_done: set[int] = set()
                    for _ck, ri, ci in rem_edges:
                        if ri not in rem_r_done and ci not in rem_c_done:
                            match_r[ri] = ci
                            rem_r_done.add(ri)
                            rem_c_done.add(ci)
                            if len(rem_r_done) == len(rem_r):
                                break
                else:
                    def _large_set_elem_sort_key(el_s: Any) -> tuple[Any, ...]:
                        if torch.is_tensor(el_s):
                            try:
                                t_s = el_s.detach().cpu()
                                shp = tuple(int(d) for d in t_s.shape)
                                if t_s.numel() == 0:
                                    return (0, shp, str(t_s.dtype), 0, 0, 0.0, 0.0, 0.0)
                                if t_s.is_complex():
                                    re_s = t_s.real.to(torch.float64)
                                    im_s = t_s.imag.to(torch.float64)
                                    fin_s = torch.isfinite(re_s) & torch.isfinite(im_s)
                                    nan_s = int((torch.isnan(re_s) | torch.isnan(im_s)).sum().item())
                                    inf_s = int((torch.isinf(re_s) | torch.isinf(im_s)).sum().item())
                                    if bool(fin_s.any().item()):
                                        rf = re_s[fin_s]
                                        imf = im_s[fin_s]
                                        return (0, shp, str(t_s.dtype), nan_s, inf_s, float(rf.mean().item()), float(imf.mean().item()), float(rf.max().item()))
                                    return (0, shp, str(t_s.dtype), nan_s, inf_s, 0.0, 0.0, 0.0)
                                f_s = t_s.to(torch.float64)
                                fin_s = torch.isfinite(f_s)
                                nan_s = int(torch.isnan(f_s).sum().item())
                                inf_s = int(torch.isinf(f_s).sum().item())
                                if bool(fin_s.any().item()):
                                    fv = f_s[fin_s]
                                    return (0, shp, str(t_s.dtype), nan_s, inf_s, float(fv.mean().item()), float(fv.min().item()), float(fv.max().item()))
                                return (0, shp, str(t_s.dtype), nan_s, inf_s, 0.0, 0.0, 0.0)
                            except Exception:
                                return (0, (), str(type(el_s)), 0, 0, 0.0, 0.0, 0.0)
                        if isinstance(el_s, (int, float)) and not isinstance(el_s, bool):
                            fv_p = float(el_s)
                            return (1, 1 if math.isnan(fv_p) else 0, 0.0 if math.isnan(fv_p) else fv_p)
                        return (2, _safe_type_name(el_s))

                    rem_r_ord = sorted(rem_r, key=lambda idx_r: _large_set_elem_sort_key(r_list[idx_r]))
                    rem_c_ord = sorted(rem_c, key=lambda idx_c: _large_set_elem_sort_key(c_list[idx_c]))
                    for ri, ci in zip(rem_r_ord, rem_c_ord):
                        match_r[ri] = ci

            res_ws: list[dict[str, Any]] = []
            for ri in range(m_n):
                res_ws.extend(
                    _collect_tree_witnesses(
                        r_list[ri], c_list[match_r[ri]], path=f"{self.path}{{{ri}}}", rtol=self.rtol, atol=self.atol, _cyc_state=self.cyc_state
                    )
                )
            return res_ws

        self.active_ref[id(ref_out)] = self.path
        self.active_cand[id(cand_out)] = self.path
        try:
            if float(self.rtol) == 0.0 and float(self.atol) == 0.0:
                # With exact zero tolerance, equal elements can be peeled safely before bipartite matching
                unmatched_ref: list[Any] = []
                cand_used = [False] * len(cand_elems)
                for re_el in ref_elems:
                    matched_idx = None
                    if not torch.is_tensor(re_el):
                        for ci, ce_el in enumerate(cand_elems):
                            if not cand_used[ci] and not torch.is_tensor(ce_el):
                                try:
                                    if _trees_bit_exact_equal(re_el, ce_el, allow_matching_nan=False):
                                        matched_idx = ci
                                        break
                                except Exception:
                                    pass
                    if matched_idx is not None:
                        cand_used[matched_idx] = True
                        self.out.extend(
                            _collect_tree_witnesses(
                                re_el,
                                cand_elems[matched_idx],
                                path=f"{self.path}{{matched}}",
                                rtol=self.rtol,
                                atol=self.atol,
                                _cyc_state=self.cyc_state,
                            )
                        )
                    else:
                        unmatched_ref.append(re_el)
                rem_cand = [ce for ci, ce in enumerate(cand_elems) if not cand_used[ci]]
                self.out.extend(_match_bipartite_exact(unmatched_ref, rem_cand))
            else:
                self.out.extend(_match_bipartite_exact(ref_elems, cand_elems))
            if not _type_is_any(ref_out, (set, frozenset)):
                self._collect_extra_attr_witnesses(ref_out, cand_out)
        finally:
            self.active_ref.pop(id(ref_out), None)
            self.active_cand.pop(id(cand_out), None)
        return self.out

    def _record(self, ref_out: Any, cand_out: Any) -> list[dict[str, Any]]:
        self.active_ref[id(ref_out)] = self.path
        self.active_cand[id(cand_out)] = self.path
        try:
            _dc_missing = object()
            dc_field_names: set[str] = set()
            for f in dataclasses.fields(type(ref_out)):
                dc_field_names.add(f.name)
                rv_f = _safe_dc_field(ref_out, f.name, _dc_missing)
                cv_f = _safe_dc_field(cand_out, f.name, _dc_missing)
                if rv_f is _dc_missing and cv_f is _dc_missing:
                    continue
                if rv_f is _dc_missing or cv_f is _dc_missing:
                    self.out.append(_struct_mm(f"{self.path}.{f.name}", "<unset>" if rv_f is _dc_missing else _safe_scalar_val(rv_f), "<unset>" if cv_f is _dc_missing else _safe_scalar_val(cv_f)))
                    continue
                self.out.extend(_collect_tree_witnesses(rv_f, cv_f, path=f"{self.path}.{f.name}", rtol=self.rtol, atol=self.atol, _cyc_state=self.cyc_state))
            # Also compare non-field instance attributes (__dict__ and extra __slots__) copied by _to_cpu_detached_tree
            self._collect_extra_attr_witnesses(ref_out, cand_out, skip_names=frozenset(dc_field_names))
        finally:
            self.active_ref.pop(id(ref_out), None)
            self.active_cand.pop(id(cand_out), None)
        return self.out

    def _plain(self, ref_out: Any, cand_out: Any) -> list[dict[str, Any]]:
        self.active_ref[id(ref_out)] = self.path
        self.active_cand[id(cand_out)] = self.path
        try:
            self._collect_extra_attr_witnesses(ref_out, cand_out)
        finally:
            self.active_ref.pop(id(ref_out), None)
            self.active_cand.pop(id(cand_out), None)
        return self.out

    def _bool(self, ref_out: Any, cand_out: Any) -> list[dict[str, Any]]:
        rb_v, cb_v = bool(ref_out), bool(cand_out)
        if rb_v == cb_v:
            self.out.append(
                {
                    "path": self.path,
                    "kind": "bool_scalar",
                    "passed": True,
                    "max_abs_diff": 0.0,
                    "worst_abs_diff": 0.0,
                    "max_rel_diff": 0.0,
                    "max_norm_violation": 0.0,
                    "median_abs_diff": 0.0,
                    "p99_abs_diff": 0.0,
                    "worst_index": [],
                    "max_abs_index": [],
                    "ref_value": rb_v,
                    "cand_value": cb_v,
                    "nan_count": 0,
                    "inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "underflow_flush_count": 0,
                    "fraction_failing": 0.0,
                    "sign_flipped": False,
                }
            )
        else:
            self.out.append(
                {
                    "path": self.path,
                    "kind": "bool_scalar",
                    "passed": False,
                    "max_abs_diff": 1.0,
                    "worst_abs_diff": 1.0,
                    "max_rel_diff": float("inf") if not rb_v else 1.0,
                    "max_norm_violation": float("inf"),
                    "median_abs_diff": 1.0,
                    "p99_abs_diff": 1.0,
                    "worst_index": [],
                    "max_abs_index": [],
                    "ref_value": rb_v,
                    "cand_value": cb_v,
                    "nan_count": 0,
                    "inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "underflow_flush_count": 0,
                    "fraction_failing": 1.0,
                    "sign_flipped": False,
                }
            )
        return self.out

    def _integer(self, ref_out: Any, cand_out: Any) -> list[dict[str, Any]]:
        ri_v = _raw_int(ref_out)
        ci_v = _raw_int(cand_out)
        if ri_v == ci_v:
            self.out.append(
                {
                    "path": self.path,
                    "kind": "int_scalar",
                    "passed": True,
                    "max_abs_diff": 0.0,
                    "worst_abs_diff": 0.0,
                    "max_rel_diff": 0.0,
                    "max_norm_violation": 0.0,
                    "median_abs_diff": 0.0,
                    "p99_abs_diff": 0.0,
                    "worst_index": [],
                    "max_abs_index": [],
                    "ref_value": _safe_scalar_val(ri_v) if abs(ri_v) > 2**53 else ri_v,
                    "cand_value": _safe_scalar_val(ci_v) if abs(ci_v) > 2**53 else ci_v,
                    "nan_count": 0,
                    "inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "underflow_flush_count": 0,
                    "fraction_failing": 0.0,
                    "sign_flipped": False,
                }
            )
            self._maybe_collect_numeric_subclass_attrs(ref_out,cand_out)
            return self.out
        ad_int = abs(ci_v - ri_v)
        tol_frac = Fraction(float(self.atol)) + Fraction(float(self.rtol)) * Fraction(abs(ri_v))
        passes_s = Fraction(ad_int) <= tol_frac
        ad_f = _safe_float_inf(ad_int)
        if passes_s:
            nv = 0.0 if tol_frac <= 0 else _safe_float_inf(Fraction(ad_int) / tol_frac)
        elif tol_frac <= 0:
            nv = float("inf")
        else:
            nv = max(_safe_float_inf(Fraction(ad_int) / tol_frac), math.nextafter(1.0, float("inf")))
        rel_v = _safe_float_inf(Fraction(ad_int, abs(ri_v))) if ri_v != 0 else float("inf")
        self.out.append(
            {
                "path": self.path,
                "kind": "int_scalar",
                "passed": passes_s,
                "max_abs_diff": ad_f,
                "worst_abs_diff": ad_f,
                "max_rel_diff": rel_v,
                "max_norm_violation": nv,
                "median_abs_diff": ad_f,
                "p99_abs_diff": ad_f,
                "worst_index": [],
                "max_abs_index": [],
                "ref_value": _safe_scalar_val(ri_v) if abs(ri_v) > 2**53 else ri_v,
                "cand_value": _safe_scalar_val(ci_v) if abs(ci_v) > 2**53 else ci_v,
                "nan_count": 0,
                "inf_count": 0,
                "nonfinite_mismatch_count": 0,
                "underflow_flush_count": 0,
                "fraction_failing": 1.0 if not passes_s else 0.0,
                "sign_flipped": bool((ri_v > 0 and ci_v < 0) or (ri_v < 0 and ci_v > 0)),
            }
        )
        self._maybe_collect_numeric_subclass_attrs(ref_out,cand_out)
        return self.out

    def _real(self, ref_out: Any, cand_out: Any) -> list[dict[str, Any]]:
        if isinstance(ref_out, int) or isinstance(cand_out, int):
            if isinstance(ref_out, float) and not math.isfinite(_raw_float(ref_out)):
                nf_bad = True
            elif isinstance(cand_out, float) and not math.isfinite(_raw_float(cand_out)):
                nf_bad = True
            else:
                nf_bad = False
            if nf_bad:
                ref_nan = 1 if (isinstance(ref_out, float) and math.isnan(_raw_float(ref_out))) else 0
                ref_inf = 1 if (isinstance(ref_out, float) and math.isinf(_raw_float(ref_out))) else 0
                cand_nan = 1 if (isinstance(cand_out, float) and math.isnan(_raw_float(cand_out))) else 0
                cand_inf = 1 if (isinstance(cand_out, float) and math.isinf(_raw_float(cand_out))) else 0
                self.out.append(
                    {
                        "path": self.path,
                        "kind": "scalar",
                        "passed": False,
                        "max_abs_diff": float("inf"),
                        "worst_abs_diff": float("inf"),
                        "max_rel_diff": float("inf"),
                        "max_norm_violation": float("inf"),
                        "median_abs_diff": float("inf"),
                        "p99_abs_diff": float("inf"),
                        "worst_index": [],
                        "max_abs_index": [],
                        "ref_value": _safe_scalar_val(_raw_int(ref_out) if isinstance(ref_out, int) else _raw_float(ref_out)),
                        "cand_value": _safe_scalar_val(_raw_int(cand_out) if isinstance(cand_out, int) else _raw_float(cand_out)),
                        "nan_count": cand_nan,
                        "inf_count": cand_inf,
                        "ref_nan_count": ref_nan,
                        "ref_inf_count": ref_inf,
                        "nonfinite_mismatch_count": 1,
                        "underflow_flush_count": 0,
                        "fraction_failing": 1.0,
                        "sign_flipped": False,
                    }
                )
                self._maybe_collect_numeric_subclass_attrs(ref_out,cand_out)
                return self.out
            rf = Fraction(_raw_int(ref_out) if isinstance(ref_out, int) else _raw_float(ref_out))
            cf = Fraction(_raw_int(cand_out) if isinstance(cand_out, int) else _raw_float(cand_out))
            ad_fr = abs(cf - rf)
            tol_fr = Fraction(float(self.atol)) + Fraction(float(self.rtol)) * abs(rf)
            passes_m = ad_fr <= tol_fr
            ad_f = _safe_float_inf(ad_fr)
            if passes_m:
                nv = 0.0 if tol_fr <= 0 else _safe_float_inf(ad_fr / tol_fr)
            elif tol_fr <= 0:
                nv = float("inf")
            else:
                nv = max(_safe_float_inf(ad_fr / tol_fr), math.nextafter(1.0, float("inf")))
            rel_m = _safe_float_inf(ad_fr / abs(rf)) if rf != 0 else (0.0 if ad_fr == 0 else float("inf"))
            self.out.append(
                {
                    "path": self.path,
                    "kind": "scalar",
                    "passed": passes_m,
                    "max_abs_diff": ad_f,
                    "worst_abs_diff": ad_f,
                    "max_rel_diff": rel_m,
                    "max_norm_violation": nv,
                    "median_abs_diff": ad_f,
                    "p99_abs_diff": ad_f,
                    "worst_index": [],
                    "max_abs_index": [],
                    "ref_value": _safe_scalar_val(ref_out),
                    "cand_value": _safe_scalar_val(cand_out),
                    "nan_count": 0,
                    "inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "underflow_flush_count": 0,
                    "fraction_failing": 1.0 if not passes_m else 0.0,
                    "sign_flipped": bool((rf > 0 and cf < 0) or (rf < 0 and cf > 0)),
                }
            )
            self._maybe_collect_numeric_subclass_attrs(ref_out,cand_out)
            return self.out
        rt = torch.tensor(_raw_float(ref_out), dtype=torch.float64)
        ct = torch.tensor(_raw_float(cand_out), dtype=torch.float64)
        w_fl = _tensor_leaf_witness(rt, ct, path=self.path, rtol=self.rtol, atol=self.atol)
        w_fl["kind"] = "scalar"
        self.out.append(w_fl)
        self._maybe_collect_numeric_subclass_attrs(ref_out,cand_out)
        return self.out

    def _complex(self, ref_out: Any, cand_out: Any) -> list[dict[str, Any]]:
        r_big_int = isinstance(ref_out, int) and abs(_raw_int(ref_out)) > 2**52
        c_big_int = isinstance(cand_out, int) and abs(_raw_int(cand_out)) > 2**52
        if r_big_int or c_big_int:
            r_cx_r = _raw_complex(ref_out) if isinstance(ref_out, complex) else None
            c_cx_c = _raw_complex(cand_out) if isinstance(cand_out, complex) else None
            rv_re: int | float = r_cx_r.real if r_cx_r is not None else (_raw_int(ref_out) if isinstance(ref_out, int) else _raw_float(ref_out))
            rv_im = r_cx_r.imag if r_cx_r is not None else 0.0
            cv_re: int | float = c_cx_c.real if c_cx_c is not None else (_raw_int(cand_out) if isinstance(cand_out, int) else _raw_float(cand_out))
            cv_im = c_cx_c.imag if c_cx_c is not None else 0.0
            r_fin = (isinstance(rv_re, int) or math.isfinite(rv_re)) and math.isfinite(rv_im)
            c_fin = (isinstance(cv_re, int) or math.isfinite(cv_re)) and math.isfinite(cv_im)
            cand_nan = int((isinstance(cv_re, float) and math.isnan(cv_re)) or math.isnan(cv_im))
            cand_inf = int((isinstance(cv_re, float) and math.isinf(cv_re)) or math.isinf(cv_im))
            ref_nan = int((isinstance(rv_re, float) and math.isnan(rv_re)) or math.isnan(rv_im))
            ref_inf = int((isinstance(rv_re, float) and math.isinf(rv_re)) or math.isinf(rv_im))
            if not (r_fin and c_fin):
                same_re = (rv_re == cv_re) or (isinstance(rv_re, float) and isinstance(cv_re, float) and math.isnan(rv_re) and math.isnan(cv_re))
                same_im = (rv_im == cv_im) or (math.isnan(rv_im) and math.isnan(cv_im))
                ok_nf = bool(same_re and same_im)
                self.out.append(
                    {
                        "path": self.path,
                        "kind": "complex_scalar",
                        "passed": ok_nf,
                        "max_abs_diff": 0.0 if ok_nf else float("inf"),
                        "worst_abs_diff": 0.0 if ok_nf else float("inf"),
                        "max_rel_diff": 0.0 if ok_nf else float("inf"),
                        "max_norm_violation": 0.0 if ok_nf else float("inf"),
                        "median_abs_diff": 0.0 if ok_nf else float("inf"),
                        "p99_abs_diff": 0.0 if ok_nf else float("inf"),
                        "worst_index": [],
                        "max_abs_index": [],
                        "ref_value": _safe_scalar_val(ref_out),
                        "cand_value": _safe_scalar_val(cand_out),
                        "nan_count": cand_nan,
                        "inf_count": cand_inf,
                        "ref_nan_count": ref_nan,
                        "ref_inf_count": ref_inf,
                        "nonfinite_mismatch_count": 0 if ok_nf else 1,
                        "underflow_flush_count": 0,
                        "fraction_failing": 0.0 if ok_nf else 1.0,
                        "sign_flipped": False,
                    }
                )
                self._maybe_collect_numeric_subclass_attrs(ref_out,cand_out)
                return self.out
            atol_fr = Fraction(float(self.atol))
            rtol_fr = Fraction(float(self.rtol))
            dr = Fraction(cv_re) - Fraction(rv_re)
            di = Fraction(cv_im) - Fraction(rv_im)
            ad_sq = dr * dr + di * di
            rv_re_fr = Fraction(rv_re)
            rv_im_fr = Fraction(rv_im)
            r_sq = rv_re_fr * rv_re_fr + rv_im_fr * rv_im_fr
            a2 = atol_fr * atol_fr
            rt2_r = (rtol_fr * rtol_fr) * r_sq
            if atol_fr == 0:
                ok_el = ad_sq <= rt2_r
            elif rtol_fr == 0:
                ok_el = ad_sq <= a2
            else:
                d_expr = ad_sq - a2 - rt2_r
                ok_el = True if d_expr <= 0 else ((d_expr * d_expr) <= (Fraction(4) * a2 * rt2_r))
            def _scaled_sqrt_pair(fr_sq: Fraction) -> tuple[float, int]:
                if fr_sq <= 0:
                    return 0.0, 0
                num_s = fr_sq.numerator
                den_s = fr_sq.denominator
                sn = max(0, num_s.bit_length() - 128)
                sd = max(0, den_s.bit_length() - 128)
                q = (num_s >> sn) / (den_s >> sd)
                m, e = math.frexp(q)
                tot_e = e + sn - sd
                if tot_e & 1:
                    m *= 2.0
                    tot_e -= 1
                sm, se = math.frexp(math.sqrt(m))
                return sm, (tot_e // 2) + se

            def _ldexp_safe_inf(m: float, e: int) -> float:
                if m == 0.0:
                    return 0.0
                if e > 1024:
                    return float("inf")
                if e < -1075:
                    return 0.0
                try:
                    v = math.ldexp(m, e)
                    return v if math.isfinite(v) else float("inf")
                except OverflowError:
                    return float("inf")

            def _add_scaled(p1: tuple[float, int], p2: tuple[float, int]) -> tuple[float, int]:
                m1, e1 = p1
                m2, e2 = p2
                if m1 == 0.0:
                    return p2
                if m2 == 0.0:
                    return p1
                if e1 < e2:
                    m1, e1, m2, e2 = m2, e2, m1, e1
                de = e1 - e2
                if de > 64:
                    return m1, e1
                sm, se = math.frexp(m1 + math.ldexp(m2, -de))
                return sm, e1 + se

            ad_m, ad_e = _scaled_sqrt_pair(ad_sq)
            rm_m, rm_e = _scaled_sqrt_pair(r_sq)
            ad_f = _ldexp_safe_inf(ad_m, ad_e)
            if r_sq == 0:
                rel_f = 0.0 if ad_sq == 0 else float("inf")
            else:
                rel_f = _ldexp_safe_inf(ad_m / rm_m, ad_e - rm_e)
            at_pair = math.frexp(float(self.atol)) if float(self.atol) > 0.0 else (0.0, 0)
            if float(self.rtol) > 0.0 and rm_m > 0.0:
                rt_m, rt_e = math.frexp(float(self.rtol))
                pm, pe = math.frexp(rt_m * rm_m)
                rt_rm_pair = (pm, rt_e + rm_e + pe)
            else:
                rt_rm_pair = (0.0, 0)
            tol_m, tol_e = _add_scaled(at_pair, rt_rm_pair)
            if ok_el:
                nv_f = 0.0 if tol_m <= 0.0 else _ldexp_safe_inf(ad_m / tol_m, ad_e - tol_e)
            elif tol_m <= 0.0:
                nv_f = float("inf")
            else:
                nv_f = _ldexp_safe_inf(ad_m / tol_m, ad_e - tol_e)
                if nv_f <= 1.0:
                    nv_f = math.nextafter(1.0, float("inf"))
            self.out.append(
                {
                    "path": self.path,
                    "kind": "complex_scalar",
                    "passed": ok_el,
                    "max_abs_diff": ad_f,
                    "worst_abs_diff": ad_f,
                    "max_rel_diff": rel_f,
                    "max_norm_violation": nv_f,
                    "median_abs_diff": ad_f,
                    "p99_abs_diff": ad_f,
                    "worst_index": [],
                    "max_abs_index": [],
                    "ref_value": _safe_scalar_val(ref_out),
                    "cand_value": _safe_scalar_val(cand_out),
                    "nan_count": 0,
                    "inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "underflow_flush_count": 0,
                    "fraction_failing": 0.0 if ok_el else 1.0,
                    "sign_flipped": False,
                }
            )
            self._maybe_collect_numeric_subclass_attrs(ref_out,cand_out)
            return self.out
        rt_cx_v = _raw_complex(ref_out) if isinstance(ref_out, complex) else complex(_raw_int(ref_out) if isinstance(ref_out, int) else _raw_float(ref_out))
        ct_cx_v = _raw_complex(cand_out) if isinstance(cand_out, complex) else complex(_raw_int(cand_out) if isinstance(cand_out, int) else _raw_float(cand_out))
        rt_cx = torch.tensor(rt_cx_v, dtype=torch.complex128)
        ct_cx = torch.tensor(ct_cx_v, dtype=torch.complex128)
        w_cx = _tensor_leaf_witness(rt_cx, ct_cx, path=self.path, rtol=self.rtol, atol=self.atol)
        w_cx["kind"] = "complex_scalar"
        w_cx["worst_index"] = []
        w_cx["max_abs_index"] = []
        self.out.append(w_cx)
        self._maybe_collect_numeric_subclass_attrs(ref_out,cand_out)
        return self.out

    def _decimal(self, ref_out: Any, cand_out: Any) -> list[dict[str, Any]]:
        r_nan_d = 1 if ref_out.is_nan() else 0
        c_nan_d = 1 if cand_out.is_nan() else 0
        r_inf_d = 1 if ref_out.is_infinite() else 0
        c_inf_d = 1 if cand_out.is_infinite() else 0
        if r_nan_d or c_nan_d or r_inf_d or c_inf_d:
            both_nan_d = bool(
                r_nan_d
                and c_nan_d
                and ref_out.is_snan() == cand_out.is_snan()
                and ref_out.is_signed() == cand_out.is_signed()
            )
            both_inf_d = bool(r_inf_d and c_inf_d and ref_out.is_signed() == cand_out.is_signed())
            nf_ok_d = bool(both_nan_d or both_inf_d)
            self.out.append(
                {
                    "path": self.path,
                    "kind": "decimal_scalar",
                    "passed": nf_ok_d,
                    "max_abs_diff": 0.0 if nf_ok_d else float("inf"),
                    "worst_abs_diff": 0.0 if nf_ok_d else float("inf"),
                    "max_rel_diff": 0.0 if nf_ok_d else float("inf"),
                    "max_norm_violation": 0.0 if nf_ok_d else float("inf"),
                    "median_abs_diff": 0.0 if nf_ok_d else float("inf"),
                    "p99_abs_diff": 0.0 if nf_ok_d else float("inf"),
                    "worst_index": [],
                    "max_abs_index": [],
                    "ref_value": _safe_scalar_val(ref_out),
                    "cand_value": _safe_scalar_val(cand_out),
                    "nan_count": c_nan_d,
                    "inf_count": c_inf_d,
                    "ref_nan_count": r_nan_d,
                    "ref_inf_count": r_inf_d,
                    "nonfinite_mismatch_count": 0 if nf_ok_d else 1,
                    "underflow_flush_count": 0,
                    "fraction_failing": 0.0 if nf_ok_d else 1.0,
                    "sign_flipped": False,
                }
            )
        else:
            rf_d = Fraction(ref_out)
            cf_d = Fraction(cand_out)
            ad_d = abs(cf_d - rf_d)
            tol_d = Fraction(float(self.atol)) + Fraction(float(self.rtol)) * abs(rf_d)
            pass_d = ad_d <= tol_d
            ad_df = _safe_float_inf(ad_d)
            if pass_d:
                nv_d = 0.0 if tol_d <= 0 else _safe_float_inf(ad_d / tol_d)
            elif tol_d <= 0:
                nv_d = float("inf")
            else:
                nv_d = max(_safe_float_inf(ad_d / tol_d), math.nextafter(1.0, float("inf")))
            rel_d = _safe_float_inf(ad_d / abs(rf_d)) if rf_d != 0 else (0.0 if ad_d == 0 else float("inf"))
            self.out.append(
                {
                    "path": self.path,
                    "kind": "decimal_scalar",
                    "passed": pass_d,
                    "max_abs_diff": ad_df,
                    "worst_abs_diff": ad_df,
                    "max_rel_diff": rel_d,
                    "max_norm_violation": nv_d,
                    "median_abs_diff": ad_df,
                    "p99_abs_diff": ad_df,
                    "worst_index": [],
                    "max_abs_index": [],
                    "ref_value": _safe_scalar_val(ref_out),
                    "cand_value": _safe_scalar_val(cand_out),
                    "nan_count": 0,
                    "inf_count": 0,
                    "ref_nan_count": 0,
                    "ref_inf_count": 0,
                    "nonfinite_mismatch_count": 0,
                    "underflow_flush_count": 0,
                    "fraction_failing": 0.0 if pass_d else 1.0,
                    "sign_flipped": bool((rf_d > 0 and cf_d < 0) or (rf_d < 0 and cf_d > 0)),
                }
            )
        if type(ref_out) is not Decimal:
            self.active_ref[id(ref_out)] = self.path
            self.active_cand[id(cand_out)] = self.path
            try:
                self._collect_extra_attr_witnesses(ref_out, cand_out)
            finally:
                self.active_ref.pop(id(ref_out), None)
                self.active_cand.pop(id(cand_out), None)
        return self.out


def _aggregate_witnesses(witnesses: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not witnesses:
        return {
            "passed": True,
            "max_abs_diff": 0.0,
            "max_rel_diff": 0.0,
            "max_norm_violation": 0.0,
            "nan_count": 0,
            "inf_count": 0,
            "ref_nan_count": 0,
            "ref_inf_count": 0,
            "nonfinite_mismatch_count": 0,
            "n_fail_finite": 0,
            "underflow_flush_count": 0,
            "worst_witness": None,
        }
    passed = all(bool(w.get("passed")) for w in witnesses)
    nan_sum = sum(int(w.get("nan_count") or 0) for w in witnesses)
    inf_sum = sum(int(w.get("inf_count") or 0) for w in witnesses)
    ref_nan_sum = sum(int(w.get("ref_nan_count") or 0) for w in witnesses)
    ref_inf_sum = sum(int(w.get("ref_inf_count") or 0) for w in witnesses)
    nf_mismatch_sum = sum(int(w.get("nonfinite_mismatch_count") or 0) for w in witnesses)
    n_fail_fin_sum = 0
    for w in witnesses:
        if "n_fail_finite" in w and w["n_fail_finite"] is not None:
            n_fail_fin_sum += int(w["n_fail_finite"])
        elif (not bool(w.get("passed"))) and int(w.get("nonfinite_mismatch_count") or 0) == 0:
            n_fail_fin_sum += max(
                1,
                int(round(float(w.get("fraction_failing") or 1.0) * float(w.get("numel") or 1))),
            )
    uf_sum = sum(int(w.get("underflow_flush_count") or 0) for w in witnesses)

    def _score_w(w: Mapping[str, Any]) -> tuple[int, float, float]:
        nv = w.get("max_norm_violation")
        ad = w.get("max_abs_diff")
        nf_fail = 1 if (nv == float("inf") or not w.get("passed")) else 0
        return (
            nf_fail,
            float("inf") if nv == float("inf") else float(nv or 0.0),
            float("inf") if ad is None or ad == float("inf") else float(ad),
        )

    worst = max(witnesses, key=_score_w)
    has_unquantified_abs_fail = any((not w.get("passed")) and w.get("max_abs_diff") is None for w in witnesses)
    if has_unquantified_abs_fail:
        max_abs: float | None = None
    elif any(w.get("max_abs_diff") == float("inf") for w in witnesses):
        max_abs = float("inf")
    else:
        fin_abs = [float(w["max_abs_diff"]) for w in witnesses if w.get("max_abs_diff") is not None]
        if fin_abs:
            max_abs = max(fin_abs)
        else:
            max_abs = None if not passed else 0.0

    has_unquantified_rel_fail = any((not w.get("passed")) and w.get("max_rel_diff") is None for w in witnesses)
    if has_unquantified_rel_fail:
        max_rel: float | None = None
    elif any(w.get("max_rel_diff") == float("inf") for w in witnesses):
        max_rel = float("inf")
    else:
        fin_rel = [float(w["max_rel_diff"]) for w in witnesses if w.get("max_rel_diff") is not None]
        if fin_rel:
            max_rel = max(fin_rel)
        else:
            max_rel = None if not passed else 0.0

    if any(w.get("max_norm_violation") == float("inf") for w in witnesses):
        max_norm = float("inf")
    else:
        max_norm = max((float(w.get("max_norm_violation") or 0.0) for w in witnesses), default=0.0)
    return {
        "passed": passed,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "max_norm_violation": max_norm,
        "nan_count": nan_sum,
        "inf_count": inf_sum,
        "ref_nan_count": ref_nan_sum,
        "ref_inf_count": ref_inf_sum,
        "nonfinite_mismatch_count": nf_mismatch_sum,
        "n_fail_finite": n_fail_fin_sum,
        "underflow_flush_count": uf_sum,
        "worst_witness": dict(worst),
    }
