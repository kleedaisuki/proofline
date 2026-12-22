"""Verify expected execution dtype and target device of live and frozen leaves."""

from __future__ import annotations

import collections
import sys
import types
from typing import Any

import torch

from proofline.experiments.measurement.continuity import (
    _collect_before_identity_maps,
)
from proofline.experiments.measurement.copy_policy import (
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
    _is_exact_immutable_scalar,
)
from proofline.experiments.measurement.freeze import (
    _freeze_to_cpu,
)
from proofline.experiments.measurement.frozen import (
    _FrozenBytearray,
    _FrozenContainer,
    _FrozenCustomObj,
    _FrozenCycle,
    _FrozenNdarray,
    _FrozenNdarraySubclass,
    _FrozenScalarSubclass,
    _FrozenTensor,
)
from proofline.experiments.measurement.inspection import (
    _iter_instance_attr_items,
    _iter_numpy_object_elements,
    _object_has_custom_instance_attrs_or_slots,
    _static_dict_items,
    _static_seq_iter,
)
from proofline.experiments.measurement.reachability import (
    _collect_all_reachable_tensors,
)


def _numpy_dtype_meets_precision(
    np_dt: Any,
    *,
    allowed_float_dtypes: frozenset[torch.dtype],
    allowed_complex_dtypes: frozenset[torch.dtype],
    _seen: set[int] | None = None,
    _safe_memo: set[int] | None = None,
) -> bool:
    dt_oid = id(np_dt)
    if _safe_memo is not None and dt_oid in _safe_memo:
        return True
    if _seen is not None and dt_oid in _seen:
        return True
    seen = _seen if _seen is not None else set()
    safe_memo = _safe_memo if _safe_memo is not None else set()
    seen.add(dt_oid)
    try:
        subdt = getattr(np_dt, "subdtype", None)
        if subdt is not None:
            base_sub = subdt[0] if isinstance(subdt, tuple) else subdt
            ok_sub = _numpy_dtype_meets_precision(
                base_sub,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
                _seen=seen,
                _safe_memo=safe_memo,
            )
            if ok_sub:
                safe_memo.add(dt_oid)
            return ok_sub
        fields = getattr(np_dt, "fields", None)
        if fields:
            for _fn, finfo in fields.items():
                fdt = finfo[0] if isinstance(finfo, tuple) else finfo
                if not _numpy_dtype_meets_precision(
                    fdt,
                    allowed_float_dtypes=allowed_float_dtypes,
                    allowed_complex_dtypes=allowed_complex_dtypes,
                    _seen=seen,
                    _safe_memo=safe_memo,
                ):
                    return False
            safe_memo.add(dt_oid)
            return True
    finally:
        seen.discard(dt_oid)
    kind = getattr(np_dt, "kind", "")
    itemsize = int(getattr(np_dt, "itemsize", 0) or 0)
    if kind == "f":
        if itemsize == 2:
            return torch.float16 in allowed_float_dtypes
        if itemsize == 4:
            return torch.float32 in allowed_float_dtypes
        if itemsize >= 8:
            return torch.float64 in allowed_float_dtypes
        return False
    if kind == "c":
        if itemsize == 8:
            return torch.complex64 in allowed_complex_dtypes
        if itemsize >= 16:
            return torch.complex128 in allowed_complex_dtypes
        return False
    # Check extension float dtypes (e.g. ml_dtypes bfloat16/float8) conservatively by name
    dt_name = str(np_dt).lower()
    if any(tok in dt_name for tok in ("float", "bfloat", "fp8", "fp4")):
        return False
    if "complex" in dt_name:
        return False
    return True


def _all_float_and_complex_leaves_at_least(
    obj: Any,
    *,
    allowed_float_dtypes: frozenset[torch.dtype],
    allowed_complex_dtypes: frozenset[torch.dtype],
    _seen: set[int] | None = None,
) -> bool:
    """Verify every floating-point and complex tensor or NumPy array/scalar leaf meets expected precision bounds (O(nodes) on DAGs + inspects container-subclass custom attrs)."""
    seen = _seen if _seen is not None else set()
    if not _is_exact_immutable_scalar(obj):
        oid = id(obj)
        if oid in seen:
            return True
        seen.add(oid)
    if isinstance(obj, _FrozenCycle):
        return True
    if isinstance(obj, _FrozenTensor):
        if obj.orig_grad is not None:
            if not _all_float_and_complex_leaves_at_least(
                obj.orig_grad,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
                _seen=seen,
            ):
                return False
        if obj.custom_attrs:
            if not all(
                _all_float_and_complex_leaves_at_least(
                    av,
                    allowed_float_dtypes=allowed_float_dtypes,
                    allowed_complex_dtypes=allowed_complex_dtypes,
                    _seen=seen,
                )
                for _, av in obj.custom_attrs
            ):
                return False
        obj = obj.tensor
    if isinstance(obj, _FrozenBytearray):
        return all(
            _all_float_and_complex_leaves_at_least(
                av,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
                _seen=seen,
            )
            for _, av in obj.custom_attrs
        )
    if isinstance(obj, (_FrozenCustomObj, _FrozenScalarSubclass)):
        if isinstance(obj, _FrozenScalarSubclass) and not _all_float_and_complex_leaves_at_least(
            obj.base_val,
            allowed_float_dtypes=allowed_float_dtypes,
            allowed_complex_dtypes=allowed_complex_dtypes,
            _seen=seen,
        ):
            return False
        return all(
            _all_float_and_complex_leaves_at_least(
                av,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
                _seen=seen,
            )
            for _, av in obj.attrs
        )
    if (
        isinstance(obj, tuple)
        and obj
        and obj[0] in ("_tk_merkle", "_tk_scalar_sub", "_tk_obj", "_tk_np_scalar")
        and len(obj) >= 2
    ):
        prec_w = obj[-2]
        if isinstance(prec_w, tuple):
            np_mod_w = sys.modules.get("numpy")
            for p_tag in prec_w:
                if not isinstance(p_tag, tuple) or len(p_tag) < 2:
                    continue
                if p_tag[0] == "torch":
                    dt_name_w = str(p_tag[1]).split(".", 1)[-1]
                    t_dt_w = getattr(torch, dt_name_w, None)
                    if isinstance(t_dt_w, torch.dtype):
                        if t_dt_w.is_floating_point and t_dt_w not in allowed_float_dtypes:
                            return False
                        if t_dt_w.is_complex and t_dt_w not in allowed_complex_dtypes:
                            return False
                elif p_tag[0] == "np":
                    if len(p_tag) >= 4:
                        dt_s_w, kind_w, item_w = str(p_tag[1]), str(p_tag[2]), int(p_tag[3])
                        if np_mod_w is not None:
                            try:
                                np_dt_w = np_mod_w.dtype(dt_s_w)
                                if not _numpy_dtype_meets_precision(
                                    np_dt_w,
                                    allowed_float_dtypes=allowed_float_dtypes,
                                    allowed_complex_dtypes=allowed_complex_dtypes,
                                ):
                                    return False
                                continue
                            except Exception:
                                pass
                        if kind_w == "f":
                            if not (
                                (item_w == 4 and torch.float32 in allowed_float_dtypes)
                                or (item_w >= 8 and torch.float64 in allowed_float_dtypes)
                            ):
                                return False
                        elif kind_w == "c":
                            if not (
                                (item_w == 8 and torch.complex64 in allowed_complex_dtypes)
                                or (item_w >= 16 and torch.complex128 in allowed_complex_dtypes)
                            ):
                                return False
                        elif any(tok in dt_s_w.lower() for tok in ("float", "bfloat", "fp8", "fp4", "complex")):
                            return False
        return True
    if isinstance(obj, _FrozenNdarray):
        if not _numpy_dtype_meets_precision(
            obj.array.dtype,
            allowed_float_dtypes=allowed_float_dtypes,
            allowed_complex_dtypes=allowed_complex_dtypes,
        ):
            return False
        if obj.array.dtype.hasobject:
            return all(
                _all_float_and_complex_leaves_at_least(
                    el_np,
                    allowed_float_dtypes=allowed_float_dtypes,
                    allowed_complex_dtypes=allowed_complex_dtypes,
                    _seen=seen,
                )
                for el_np in _iter_numpy_object_elements(obj.array)
            )
        return True
    if isinstance(obj, _FrozenNdarraySubclass):
        if not _numpy_dtype_meets_precision(
            obj.data.dtype,
            allowed_float_dtypes=allowed_float_dtypes,
            allowed_complex_dtypes=allowed_complex_dtypes,
        ):
            return False
        if obj.data.dtype.hasobject:
            if not all(
                _all_float_and_complex_leaves_at_least(
                    el_np,
                    allowed_float_dtypes=allowed_float_dtypes,
                    allowed_complex_dtypes=allowed_complex_dtypes,
                    _seen=seen,
                )
                for el_np in _iter_numpy_object_elements(obj.data)
            ):
                return False
        if obj.is_masked:
            if not _all_float_and_complex_leaves_at_least(
                obj.fill_value,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
                _seen=seen,
            ):
                return False
            if not _all_float_and_complex_leaves_at_least(
                obj.optinfo,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
                _seen=seen,
            ):
                return False
        return all(
            _all_float_and_complex_leaves_at_least(
                av,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
                _seen=seen,
            )
            for _, av in obj.custom_attrs
        )
    if torch.is_tensor(obj):
        if obj.grad is not None:
            if not _all_float_and_complex_leaves_at_least(
                obj.grad,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
                _seen=seen,
            ):
                return False
        if _object_has_custom_instance_attrs_or_slots(obj):
            if not all(
                _all_float_and_complex_leaves_at_least(
                    av,
                    allowed_float_dtypes=allowed_float_dtypes,
                    allowed_complex_dtypes=allowed_complex_dtypes,
                    _seen=seen,
                )
                for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False)
            ):
                return False
        if obj.is_floating_point():
            return obj.dtype in allowed_float_dtypes
        if obj.is_complex():
            return obj.dtype in allowed_complex_dtypes
        return True
    np_mod = sys.modules.get("numpy")
    if np_mod is not None:
        if isinstance(obj, (np_mod.ndarray, np_mod.generic)):
            if not _numpy_dtype_meets_precision(
                obj.dtype,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
            ):
                return False
            if obj.dtype.hasobject:
                return all(
                    _all_float_and_complex_leaves_at_least(
                        el_np,
                        allowed_float_dtypes=allowed_float_dtypes,
                        allowed_complex_dtypes=allowed_complex_dtypes,
                        _seen=seen,
                    )
                    for el_np in _iter_numpy_object_elements(obj)
                )
            return True
    if isinstance(obj, _FrozenContainer):
        if obj.custom_attrs:
            if not all(
                _all_float_and_complex_leaves_at_least(
                    av,
                    allowed_float_dtypes=allowed_float_dtypes,
                    allowed_complex_dtypes=allowed_complex_dtypes,
                    _seen=seen,
                )
                for _, av in obj.custom_attrs
            ):
                return False
        if obj.kind == "tensor_key_dict":
            return all(
                _all_float_and_complex_leaves_at_least(
                    k,
                    allowed_float_dtypes=allowed_float_dtypes,
                    allowed_complex_dtypes=allowed_complex_dtypes,
                    _seen=seen,
                )
                and _all_float_and_complex_leaves_at_least(
                    v,
                    allowed_float_dtypes=allowed_float_dtypes,
                    allowed_complex_dtypes=allowed_complex_dtypes,
                    _seen=seen,
                )
                for k, v in obj.items
            )
        if obj.kind in ("dict", "ordered_dict"):
            return all(
                _all_float_and_complex_leaves_at_least(
                    tk,
                    allowed_float_dtypes=allowed_float_dtypes,
                    allowed_complex_dtypes=allowed_complex_dtypes,
                    _seen=seen,
                )
                and _all_float_and_complex_leaves_at_least(
                    v,
                    allowed_float_dtypes=allowed_float_dtypes,
                    allowed_complex_dtypes=allowed_complex_dtypes,
                    _seen=seen,
                )
                for tk, v in obj.items
            )
        return all(
            _all_float_and_complex_leaves_at_least(
                v,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
                _seen=seen,
            )
            for v in obj.items
        )
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(obj):
            if not all(
                _all_float_and_complex_leaves_at_least(
                    av,
                    allowed_float_dtypes=allowed_float_dtypes,
                    allowed_complex_dtypes=allowed_complex_dtypes,
                    _seen=seen,
                )
                for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False)
            ):
                return False
        return all(
            _all_float_and_complex_leaves_at_least(
                v,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
                _seen=seen,
            )
            for v in _static_seq_iter(obj)
        )
    if isinstance(obj, dict):
        if type(obj) not in _EXACT_STD_DICT_CONTAINERS and _object_has_custom_instance_attrs_or_slots(obj):
            if not all(
                _all_float_and_complex_leaves_at_least(
                    av,
                    allowed_float_dtypes=allowed_float_dtypes,
                    allowed_complex_dtypes=allowed_complex_dtypes,
                    _seen=seen,
                )
                for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False)
            ):
                return False
        return all(
            _all_float_and_complex_leaves_at_least(
                k,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
                _seen=seen,
            )
            and _all_float_and_complex_leaves_at_least(
                v,
                allowed_float_dtypes=allowed_float_dtypes,
                allowed_complex_dtypes=allowed_complex_dtypes,
                _seen=seen,
            )
            for k, v in _static_dict_items(obj)
        )
    return True


_FP32_ALLOWED_FLOATS = frozenset({torch.float32, torch.float64})


_FP32_ALLOWED_COMPLEX = frozenset({torch.complex64, torch.complex128})


def _all_float_leaves_are_fp32(obj: Any) -> bool:
    """Verify every float leaf is `float32` (or `float64`) and every complex leaf is `complex64`/`complex128`."""
    return _all_float_and_complex_leaves_at_least(
        obj,
        allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
        allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
    )


def _check_live_inputs_precision(
    before_snap: dict[str, Any] | None,
    after_obj: Any,
    *,
    allowed_float_dtypes: frozenset[torch.dtype],
    allowed_complex_dtypes: frozenset[torch.dtype],
) -> bool:
    """Verify precision across current live objects AND popped original tensors/containers, `.grad`, and hidden `_base` roots."""
    roots: list[Any] = [after_obj]
    t_extras: list[Any] = []
    if isinstance(before_snap, dict):
        _, _, orig_t_map, orig_m_map = _collect_before_identity_maps(before_snap)
        for _, ot in orig_t_map.values():
            roots.append(ot)
        for _, om in orig_m_map.values():
            roots.append(om)
    for rt in _collect_all_reachable_tensors(roots):
        if rt.grad is not None:
            t_extras.append(rt.grad)
        if rt._base is not None:
            t_extras.append(rt._base)
            if rt._base.grad is not None:
                t_extras.append(rt._base.grad)
    frozen = _freeze_to_cpu((roots, t_extras))
    return _all_float_and_complex_leaves_at_least(
        frozen,
        allowed_float_dtypes=allowed_float_dtypes,
        allowed_complex_dtypes=allowed_complex_dtypes,
    )


def _all_float_leaves_are_fp64(obj: Any) -> bool:
    """Verify every float leaf is `float64` and every complex leaf is `complex128`."""
    return _all_float_and_complex_leaves_at_least(
        obj,
        allowed_float_dtypes=frozenset({torch.float64}),
        allowed_complex_dtypes=frozenset({torch.complex128}),
    )


def _collect_tensor_devices(obj: Any, _out: set[str] | None = None, _seen: set[int] | None = None) -> set[str]:
    out = _out if _out is not None else set()
    seen = _seen if _seen is not None else set()
    if not _is_exact_immutable_scalar(obj):
        oid = id(obj)
        if oid in seen:
            return out
        seen.add(oid)
    if isinstance(obj, _FrozenTensor):
        out.add(obj.orig_device)
        if obj.orig_grad is not None:
            _collect_tensor_devices(obj.orig_grad, out, seen)
        for _, av in obj.custom_attrs:
            _collect_tensor_devices(av, out, seen)
        return out
    if isinstance(obj, _FrozenBytearray):
        for _, av in obj.custom_attrs:
            _collect_tensor_devices(av, out, seen)
        return out
    if isinstance(obj, (_FrozenCustomObj, _FrozenScalarSubclass)):
        for _, av in obj.attrs:
            _collect_tensor_devices(av, out, seen)
        return out
    if (
        isinstance(obj, tuple)
        and obj
        and obj[0] in ("_tk_merkle", "_tk_scalar_sub", "_tk_obj", "_tk_np_scalar")
        and len(obj) >= 2
    ):
        dev_w = obj[-1]
        if isinstance(dev_w, tuple):
            for d_s in dev_w:
                if isinstance(d_s, str):
                    out.add(d_s)
        return out
    if isinstance(obj, _FrozenNdarray):
        return out
    if isinstance(obj, _FrozenNdarraySubclass):
        if obj.is_masked:
            _collect_tensor_devices(obj.fill_value, out, seen)
            _collect_tensor_devices(obj.optinfo, out, seen)
        for _, av in obj.custom_attrs:
            _collect_tensor_devices(av, out, seen)
        return out
    if torch.is_tensor(obj):
        out.add(str(obj.device))
        if obj.grad is not None:
            _collect_tensor_devices(obj.grad, out, seen)
        if _object_has_custom_instance_attrs_or_slots(obj):
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_tensor_devices(av, out, seen)
        return out
    if isinstance(obj, _FrozenContainer):
        for _, av in obj.custom_attrs:
            _collect_tensor_devices(av, out, seen)
        if obj.kind == "tensor_key_dict":
            for k, v in obj.items:
                _collect_tensor_devices(k, out, seen)
                _collect_tensor_devices(v, out, seen)
        elif obj.kind in ("dict", "ordered_dict"):
            for tk, v in obj.items:
                _collect_tensor_devices(tk, out, seen)
                _collect_tensor_devices(v, out, seen)
        else:
            for v in obj.items:
                _collect_tensor_devices(v, out, seen)
        return out
    if isinstance(obj, (tuple, list, set, frozenset, collections.deque)):
        for v in _static_seq_iter(obj):
            _collect_tensor_devices(v, out, seen)
        if type(obj) not in _EXACT_STD_SEQ_CONTAINERS and _object_has_custom_instance_attrs_or_slots(obj):
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_tensor_devices(av, out, seen)
    elif isinstance(obj, dict):
        for k, v in _static_dict_items(obj):
            _collect_tensor_devices(k, out, seen)
            _collect_tensor_devices(v, out, seen)
        if type(obj) not in _EXACT_STD_DICT_CONTAINERS and _object_has_custom_instance_attrs_or_slots(obj):
            for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
                _collect_tensor_devices(av, out, seen)
    elif not isinstance(obj, (type, types.ModuleType)) and _object_has_custom_instance_attrs_or_slots(obj):
        for _, av in _iter_instance_attr_items(obj, skip_nn_internal=False):
            _collect_tensor_devices(av, out, seen)
    return out
