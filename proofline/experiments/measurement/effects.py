"""Compare input side effects, preserving exact signed zeros and alias topology."""

from __future__ import annotations

import math
import sys
from typing import Any

import torch
import torch.nn

from proofline.experiments.measurement.continuity import (
    _post_call_input_continuity_bundle,
)
from proofline.experiments.measurement.copy_policy import (
    _is_exact_immutable_scalar,
)
from proofline.experiments.measurement.frozen import (
    _FrozenContainer,
    _FrozenCustomObj,
    _FrozenNdarray,
    _FrozenNdarraySubclass,
    _FrozenScalarSubclass,
    _FrozenTensor,
)
from proofline.experiments.measurement.parity import (
    _compare_output_trees,
)
from proofline.experiments.policy import parity_chunk_elements

from .trial import Trial


def _trees_zero_signbits_match(rb: Any, cb: Any, _seen_z: set[tuple[int, int]] | None = None) -> bool:
    seen_z = _seen_z if _seen_z is not None else set()
    if not (_is_exact_immutable_scalar(rb) and _is_exact_immutable_scalar(cb)):
        pk_z = (id(rb), id(cb))
        if pk_z in seen_z:
            return True
        seen_z.add(pk_z)
    if isinstance(rb, _FrozenTensor) and isinstance(cb, _FrozenTensor):
        if rb.custom_attrs and cb.custom_attrs:
            for (_, av_r), (_, av_c) in zip(rb.custom_attrs, cb.custom_attrs):
                if not _trees_zero_signbits_match(av_r, av_c, seen_z):
                    return False
        rb, cb = rb.tensor, cb.tensor

    def _tensor_zero_signbits_match(rt_z: torch.Tensor, ct_z: torch.Tensor) -> bool:
        if rt_z.numel() == 0:
            return True
        rc_s, cc_s = rt_z, ct_z
        if rc_s.numel() > 1 and rc_s.layout == torch.strided and cc_s.layout == torch.strided:
            for ax_z in range(len(rc_s.shape)):
                if rc_s.shape[ax_z] > 1 and rc_s.stride(ax_z) == 0 and cc_s.stride(ax_z) == 0:
                    rc_s = rc_s.narrow(ax_z, 0, 1)
                    cc_s = cc_s.narrow(ax_z, 0, 1)
        _Z_CHUNK: int = parity_chunk_elements()
        if rc_s.numel() > 2 * _Z_CHUNK:
            for ax_z, d_z in enumerate(rc_s.shape):
                if d_z > 1:
                    step_z = max(1, _Z_CHUNK // max(1, rc_s.numel() // d_z))
                    if step_z < d_z:
                        for off_z in range(0, d_z, step_z):
                            if not _tensor_zero_signbits_match(
                                rc_s.narrow(ax_z, off_z, min(step_z, d_z - off_z)),
                                cc_s.narrow(ax_z, off_z, min(step_z, d_z - off_z)),
                            ):
                                return False
                        return True
        rc_cpu = rc_s.detach().cpu() if rc_s.device.type != "cpu" else rc_s.detach()
        cc_cpu = cc_s.detach().cpu() if cc_s.device.type != "cpu" else cc_s.detach()
        both_z = (rc_cpu == 0) & (cc_cpu == 0)
        if bool(both_z.any()):
            return bool(torch.equal(torch.signbit(rc_cpu)[both_z], torch.signbit(cc_cpu)[both_z]))
        return True

    def _ndarray_zero_signbits_match(rn_z: Any, cn_z: Any, np_z_mod: Any) -> bool:
        if rn_z.size == 0:
            return True
        rn_s, cn_s = rn_z, cn_z
        if rn_s.size > 1 and any(
            d > 1 and sr == 0 and sc == 0 for d, sr, sc in zip(rn_s.shape, rn_s.strides, cn_s.strides)
        ):
            idx_z = tuple(
                slice(0, 1) if (d > 1 and sr == 0 and sc == 0) else slice(None)
                for d, sr, sc in zip(rn_s.shape, rn_s.strides, cn_s.strides)
            )
            rn_s, cn_s = rn_s[idx_z], cn_s[idx_z]
        _Z_CHUNK: int = parity_chunk_elements()
        if rn_s.size > 2 * _Z_CHUNK:
            for ax_z, d_z in enumerate(rn_s.shape):
                if d_z > 1:
                    step_z = max(1, _Z_CHUNK // max(1, rn_s.size // d_z))
                    if step_z < d_z:
                        sl_z = [slice(None)] * rn_s.ndim
                        for off_z in range(0, d_z, step_z):
                            sl_z[ax_z] = slice(off_z, min(d_z, off_z + step_z))
                            t_z = tuple(sl_z)
                            if not _ndarray_zero_signbits_match(rn_s[t_z], cn_s[t_z], np_z_mod):
                                return False
                        return True
        bz = (rn_s == 0) & (cn_s == 0)
        if bool(bz.any()):
            return bool(np_z_mod.array_equal(np_z_mod.signbit(rn_s)[bz], np_z_mod.signbit(cn_s)[bz]))
        return True

    if torch.is_tensor(rb) and torch.is_tensor(cb):
        if rb.shape != cb.shape or rb.numel() == 0:
            return True
        if rb.is_complex() and cb.is_complex():
            return _tensor_zero_signbits_match(rb.real, cb.real) and _tensor_zero_signbits_match(rb.imag, cb.imag)
        if rb.is_floating_point() and cb.is_floating_point():
            return _tensor_zero_signbits_match(rb, cb)
        return True
    if type(rb) is float and type(cb) is float:
        return True if not (rb == 0.0 and cb == 0.0) else (math.copysign(1.0, rb) == math.copysign(1.0, cb))
    if type(rb) is complex and type(cb) is complex:
        ok_re = (
            True
            if not (rb.real == 0.0 and cb.real == 0.0)
            else (math.copysign(1.0, rb.real) == math.copysign(1.0, cb.real))
        )
        ok_im = (
            True
            if not (rb.imag == 0.0 and cb.imag == 0.0)
            else (math.copysign(1.0, rb.imag) == math.copysign(1.0, cb.imag))
        )
        return ok_re and ok_im
    np_z = sys.modules.get("numpy")
    if np_z is not None:
        if isinstance(rb, np_z.ndarray) and isinstance(cb, np_z.ndarray):
            if rb.shape != cb.shape or rb.size == 0 or rb.dtype.hasobject or cb.dtype.hasobject:
                return True
            if rb.dtype.kind == "V" and cb.dtype.kind == "V":
                rb_fn = getattr(rb.dtype, "names", None)
                cb_fn = getattr(cb.dtype, "names", None)
                if rb_fn and cb_fn == rb_fn:
                    return all(_trees_zero_signbits_match(rb[fn_s], cb[fn_s], seen_z) for fn_s in rb_fn)
                return True
            if rb.dtype.kind == "c" and cb.dtype.kind == "c":
                return _ndarray_zero_signbits_match(rb.real, cb.real, np_z) and _ndarray_zero_signbits_match(
                    rb.imag, cb.imag, np_z
                )
            if rb.dtype.kind == "f" and cb.dtype.kind == "f":
                return _ndarray_zero_signbits_match(rb, cb, np_z)
            return True
        if isinstance(rb, np_z.generic) and isinstance(cb, np_z.generic):
            if isinstance(rb, np_z.void) and isinstance(cb, np_z.void):
                rb_fn = getattr(rb.dtype, "names", None)
                cb_fn = getattr(cb.dtype, "names", None)
                if rb_fn and cb_fn == rb_fn:
                    return all(_trees_zero_signbits_match(rb[fn_s], cb[fn_s], seen_z) for fn_s in rb_fn)
                return True
            if isinstance(rb, np_z.complexfloating) and isinstance(cb, np_z.complexfloating):
                r_neg_re = bool(np_z.signbit(rb.real)) if rb.real == 0 else False
                c_neg_re = bool(np_z.signbit(cb.real)) if cb.real == 0 else False
                r_neg_im = bool(np_z.signbit(rb.imag)) if rb.imag == 0 else False
                c_neg_im = bool(np_z.signbit(cb.imag)) if cb.imag == 0 else False
                ok_z_re = (r_neg_re == c_neg_re) if (rb.real == 0 and cb.real == 0) else True
                ok_z_im = (r_neg_im == c_neg_im) if (rb.imag == 0 and cb.imag == 0) else True
                return ok_z_re and ok_z_im
            if isinstance(rb, np_z.floating) and isinstance(cb, np_z.floating):
                if rb == 0 and cb == 0:
                    return bool(np_z.signbit(rb) == np_z.signbit(cb))
            return True
    if isinstance(rb, _FrozenNdarray) and isinstance(cb, _FrozenNdarray):
        if not _trees_zero_signbits_match(rb.array, cb.array, seen_z):
            return False
        return True
    if isinstance(rb, _FrozenNdarraySubclass) and isinstance(cb, _FrozenNdarraySubclass):
        if not _trees_zero_signbits_match(rb.data, cb.data, seen_z):
            return False
        if rb.is_masked and cb.is_masked:
            if not _trees_zero_signbits_match(rb.fill_value, cb.fill_value, seen_z):
                return False
            if not _trees_zero_signbits_match(rb.optinfo, cb.optinfo, seen_z):
                return False
        return all(
            _trees_zero_signbits_match(ar, ac, seen_z) for (_, ar), (_, ac) in zip(rb.custom_attrs, cb.custom_attrs)
        )
    if isinstance(rb, _FrozenScalarSubclass) and isinstance(cb, _FrozenScalarSubclass):
        if not _trees_zero_signbits_match(rb.base_val, cb.base_val, seen_z):
            return False
        return all(_trees_zero_signbits_match(ar, ac, seen_z) for (_, ar), (_, ac) in zip(rb.attrs, cb.attrs))
    if isinstance(rb, _FrozenCustomObj) and isinstance(cb, _FrozenCustomObj):
        return all(_trees_zero_signbits_match(ar, ac, seen_z) for (_, ar), (_, ac) in zip(rb.attrs, cb.attrs))
    if isinstance(rb, _FrozenContainer) and isinstance(cb, _FrozenContainer):
        if any(
            not _trees_zero_signbits_match(ar, ac, seen_z)
            for (_, ar), (_, ac) in zip(rb.custom_attrs, cb.custom_attrs)
        ):
            return False
        if rb.kind in ("tuple", "namedtuple", "list", "deque") and len(rb.items) == len(cb.items):
            return all(_trees_zero_signbits_match(x_r, x_c, seen_z) for x_r, x_c in zip(rb.items, cb.items))
        if rb.kind == "tensor_key_dict" and len(rb.items) == len(cb.items):
            return all(
                _trees_zero_signbits_match(kr, kc, seen_z) and _trees_zero_signbits_match(vr, vc, seen_z)
                for (kr, vr), (kc, vc) in zip(rb.items, cb.items)
            )
        if rb.kind in ("dict", "ordered_dict") and len(rb.items) == len(cb.items):
            if rb.kind == "ordered_dict":
                return all(
                    _trees_zero_signbits_match(vr, vc, seen_z) for (_, vr), (_, vc) in zip(rb.items, cb.items)
                )
            rm_z, cm_z = dict(rb.items), dict(cb.items)
            return all(
                (tk_z in cm_z and _trees_zero_signbits_match(vr, cm_z[tk_z], seen_z)) for tk_z, vr in rm_z.items()
            )
    if isinstance(rb, (tuple, list)) and isinstance(cb, type(rb)) and len(rb) == len(cb):
        return all(_trees_zero_signbits_match(x_r, x_c, seen_z) for x_r, x_c in zip(rb, cb))
    return True


def compare_effects(
    trial: Trial,
    b_mut: bool,
    c_mut: bool,
    snap_b: dict[str, Any],
    b_in_pair: tuple[Any, Any],
    snap_c: dict[str, Any],
    c_in_pair: tuple[Any, Any],
    *,
    require_dt_match: bool = True,
) -> dict[str, Any]:
    if not b_mut and not c_mut:
        return {
            "passed": True,
            "baseline_mutates_input": False,
            "candidate_mutates_input": False,
            "reason": "ok_neither_mutated",
        }
    if b_mut != c_mut:
        return {
            "passed": False,
            "baseline_mutates_input": b_mut,
            "candidate_mutates_input": c_mut,
            "reason": f"asymmetric_input_mutation(baseline={b_mut}, candidate={c_mut})",
        }
    cont_b, frozen_b = _post_call_input_continuity_bundle(snap_b, b_in_pair, trial.dtype_key)
    cont_c, frozen_c = _post_call_input_continuity_bundle(snap_c, c_in_pair, trial.dtype_key)
    if (not require_dt_match) and any(
        s.get("mode") == "raw_bytes" for s in (cont_b.get("storages") or []) + (cont_c.get("storages") or [])
    ):
        return {
            "passed": False,
            "baseline_mutates_input": True,
            "candidate_mutates_input": True,
            "reason": "unverifiable_cross_precision_raw_storage_mutation",
        }

    def _cont_eq_for_cmp(cb: dict[str, Any], cc: dict[str, Any]) -> bool:
        if require_dt_match:
            return cb == cc

        def _strip_raw_sha_node(node: Any) -> Any:
            if isinstance(node, list):
                return [_strip_raw_sha_node(el) for el in node]
            if isinstance(node, dict):
                if node.get("t") == "ndarray":
                    return {
                        k_n: (_strip_raw_sha_node(v_n) if k_n == "base_meta" else v_n)
                        for k_n, v_n in node.items()
                        if k_n != "raw_sha256"
                    }
                return {k_n: _strip_raw_sha_node(v_n) for k_n, v_n in node.items()}
            return node

        def _strip_typed_sha(sig: dict[str, Any]) -> dict[str, Any]:
            sts_out = [
                {k_s: v_s for k_s, v_s in s.items() if k_s != "raw_sha256"}
                if s.get("mode") == "typed_full_storage"
                else s
                for s in (sig.get("storages") or [])
            ]
            return {
                **sig,
                "post_tree": _strip_raw_sha_node(sig.get("post_tree")),
                "orig_tensors": _strip_raw_sha_node(sig.get("orig_tensors")),
                "orig_mutables": _strip_raw_sha_node(sig.get("orig_mutables")),
                "storages": sts_out,
            }

        return _strip_typed_sha(cb) == _strip_typed_sha(cc)

    if not _cont_eq_for_cmp(cont_b, cont_c):
        return {
            "passed": False,
            "baseline_mutates_input": True,
            "candidate_mutates_input": True,
            "reason": "divergent_post_call_input_continuity_or_alias",
        }
    if not _trees_zero_signbits_match(frozen_b, frozen_c):
        return {
            "passed": False,
            "baseline_mutates_input": True,
            "candidate_mutates_input": True,
            "reason": "divergent_signed_zero_signbit_in_input_mutation",
        }
    cmp_in = _compare_output_trees(
        frozen_b,
        frozen_c,
        rtol=trial.rtol,
        atol=trial.atol,
        require_dtype_match=require_dt_match,
        require_device_match=True,
        expected_device=trial.device.target,
    )
    return {
        "passed": bool(cmp_in["passed"]),
        "baseline_mutates_input": True,
        "candidate_mutates_input": True,
        "reason": "ok_equivalent_input_mutation"
        if cmp_in["passed"]
        else f"divergent_input_mutation: {cmp_in['reason']}",
    }
