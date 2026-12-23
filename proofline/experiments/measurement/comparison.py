"""Bit-level comparisons of tensors and Python attributes."""

from __future__ import annotations

import collections
import math
import struct
import sys
from typing import Any

import torch

from proofline.experiments.measurement.copy_policy import (
    _is_exact_immutable_scalar,
)
from proofline.experiments.measurement.frozen import (
    _typed_key,
)
from proofline.experiments.measurement.inspection import (
    _has_inspectable_python_state,
    _iter_instance_attr_items,
)
from proofline.experiments.measurement.snapshots import (
    _ndarray_content_sha256,
)
from proofline.experiments.policy import parity_chunk_elements


def _tensors_bit_identical(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bit-level tensor equality preserving exact NaN payloads AND +0.0 vs -0.0 without OOMing on CUDA 0-stride views."""
    if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
        return False
    if a.numel() == 0:
        return True
    ac_in, bc_in = a, b
    if ac_in.numel() > 1 and ac_in.layout == torch.strided and bc_in.layout == torch.strided:
        ash, ast_t = ac_in.shape, ac_in.stride()
        bst_t = bc_in.stride()
        for ax in range(len(ash)):
            if ash[ax] > 1 and ast_t[ax] == 0 and bst_t[ax] == 0:
                ac_in = ac_in.narrow(ax, 0, 1)
                bc_in = bc_in.narrow(ax, 0, 1)
    _CHUNK_ELEMS: int = parity_chunk_elements()
    if ac_in.numel() > 2 * _CHUNK_ELEMS:
        for ax, d_sz in enumerate(ac_in.shape):
            if d_sz > 1:
                sub_stride_elems = max(1, ac_in.numel() // d_sz)
                step = max(1, _CHUNK_ELEMS // sub_stride_elems)
                if step < d_sz:
                    for off in range(0, d_sz, step):
                        ln = min(step, d_sz - off)
                        if not _tensors_bit_identical(ac_in.narrow(ax, off, ln), bc_in.narrow(ax, off, ln)):
                            return False
                    return True
    ac_cpu = ac_in.detach().cpu() if ac_in.device.type != "cpu" else ac_in.detach()
    bc_cpu = bc_in.detach().cpu() if bc_in.device.type != "cpu" else bc_in.detach()
    if ac_cpu.dtype == torch.bool:
        return bool(torch.equal(ac_cpu, bc_cpu))
    # Materialize contiguous logical elements (resolving any lazy conj/neg views) and compare raw bytes (supports 0-D & strided-singleton `(1,)` tensors!)
    ac = ac_cpu.resolve_conj().resolve_neg().contiguous()
    bc = bc_cpu.resolve_conj().resolve_neg().contiguous()
    try:
        af = ac.reshape(-1)
        bf = bc.reshape(-1)
        if af.numel() > 0 and af.stride(0) != 1:
            af = af.clone(memory_format=torch.contiguous_format)
        if bf.numel() > 0 and bf.stride(0) != 1:
            bf = bf.clone(memory_format=torch.contiguous_format)
        return bool(torch.equal(af.view(torch.uint8), bf.view(torch.uint8)))
    except Exception:
        if not bool(torch.equal(ac, bc)):
            return False
        if ac.is_floating_point():
            return bool(torch.equal(torch.signbit(ac), torch.signbit(bc)))
        return True


def _float_bit_eq(a: float, b: float) -> bool:
    """Bit-exact IEEE-754 float comparison distinguishing +0.0 vs -0.0 and preserving NaN payloads."""
    if math.isnan(a) and math.isnan(b):
        return struct.pack("!d", a) == struct.pack("!d", b)
    if a == 0.0 and b == 0.0:
        return math.copysign(1.0, a) == math.copysign(1.0, b)
    return a == b


def _safe_eq(a: Any, b: Any) -> bool:
    try:
        if type(a) is float and type(b) is float:
            return _float_bit_eq(a, b)
        if type(a) is complex and type(b) is complex:
            return _float_bit_eq(a.real, b.real) and _float_bit_eq(a.imag, b.imag)
        np_mod = sys.modules.get("numpy")
        if np_mod is not None:
            if isinstance(a, np_mod.ndarray) and isinstance(b, np_mod.ndarray):
                if a.shape != b.shape or a.dtype != b.dtype:
                    return False
                if (
                    tuple(int(s) for s in a.strides) != tuple(int(s) for s in b.strides)
                    or bool(a.flags.writeable) != bool(b.flags.writeable)
                    or bool(a.flags.aligned) != bool(b.flags.aligned)
                    or bool(a.flags.c_contiguous) != bool(b.flags.c_contiguous)
                    or bool(a.flags.f_contiguous) != bool(b.flags.f_contiguous)
                    or bool(a.base is not None) != bool(b.base is not None)
                ):
                    return False
                has_z_np = any(d > 1 and sa == 0 and sb == 0 for d, sa, sb in zip(a.shape, a.strides, b.strides))
                if a.base is not None:
                    a_synth = (
                        isinstance(a.base, np_mod.ndarray)
                        and a.base.dtype == np_mod.uint8
                        and a.base.ndim == 1
                        and a.dtype != np_mod.uint8
                    )
                    b_synth = (
                        isinstance(b.base, np_mod.ndarray)
                        and b.base.dtype == np_mod.uint8
                        and b.base.ndim == 1
                        and b.dtype != np_mod.uint8
                    )
                    if not (has_z_np and (a_synth or b_synth)):
                        if type(a.base) is not type(b.base):
                            return False
                        if isinstance(a.base, np_mod.ndarray) and not _safe_eq(a.base, b.base):
                            return False
                if a.size == 0:
                    return True
                if not a.dtype.hasobject:
                    return _ndarray_content_sha256(a, np_mod) == _ndarray_content_sha256(b, np_mod)
            if isinstance(a, np_mod.generic) and isinstance(b, np_mod.generic):
                if type(a) is not type(b) or a.dtype != b.dtype:
                    return False
                if not a.dtype.hasobject:
                    return bool(a.tobytes() == b.tobytes())
        # Reject NumPy broadcasting across different shapes (e.g. (2,) vs (1, 2))!
        if hasattr(a, "shape") or hasattr(b, "shape"):
            if getattr(a, "shape", None) != getattr(b, "shape", None):
                return False
        if hasattr(a, "dtype") or hasattr(b, "dtype"):
            if getattr(a, "dtype", None) != getattr(b, "dtype", None):
                return False
        res = a == b
        if isinstance(res, bool):
            return res
        if hasattr(res, "all"):
            return bool(res.all())
        return bool(res)
    except Exception:
        return False


def _other_attrs_equal(a: Any, b: Any, _seen: set[tuple[int, int]] | None = None) -> bool:
    """Recursively verify value + instance attribute & slot equality on custom non-container leaves (supports structural comparison for default `object.__eq__` classes while still enforcing custom `__eq__` + attrs)."""
    if type(a) is not type(b):
        return False
    if _is_exact_immutable_scalar(a):
        return _safe_eq(a, b)
    if torch.is_tensor(a):
        if (
            a.dtype != b.dtype
            or tuple(a.shape) != tuple(b.shape)
            or tuple(a.stride()) != tuple(b.stride())
            or int(a.storage_offset()) != int(b.storage_offset())
            or bool(a.is_conj()) != bool(b.is_conj())
            or bool(a.is_neg()) != bool(b.is_neg())
            or bool(a.requires_grad) != bool(b.requires_grad)
            or not _tensors_bit_identical(a.detach(), b.detach())
        ):
            return False
    seen = _seen if _seen is not None else set()
    pair = (id(a), id(b))
    if pair in seen:
        return True
    seen.add(pair)
    if isinstance(a, (list, tuple, collections.deque)):
        if isinstance(a, collections.deque) and a.maxlen != b.maxlen:
            return False
        if len(a) != len(b):
            return False
        if not all(_other_attrs_equal(x, y, seen) for x, y in zip(a, b)):
            return False
    elif isinstance(a, (set, frozenset)):
        if len(a) != len(b):
            return False
        # Typed-key set comparison so {True} != {1} and {1} != {1.0}
        try:
            if {_typed_key(x) for x in a} != {_typed_key(y) for y in b}:
                return False
        except Exception:
            if not _safe_eq(a, b):
                return False
    elif isinstance(a, dict):
        if len(a) != len(b):
            return False
        for (ka, va), (kb, vb) in zip(a.items(), b.items()):
            if not (_other_attrs_equal(ka, kb, seen) and _other_attrs_equal(va, vb, seen)):
                return False
    elif isinstance(a, (bytearray, bytes, memoryview)):
        if bytes(a) != bytes(b):
            return False
    elif not torch.is_tensor(a):
        np_mod_o = sys.modules.get("numpy")
        if np_mod_o is not None and isinstance(a, np_mod_o.ndarray):
            if (
                a.dtype != b.dtype
                or tuple(a.shape) != tuple(b.shape)
                or tuple(int(s) for s in a.strides) != tuple(int(s) for s in b.strides)
                or bool(a.flags.writeable) != bool(b.flags.writeable)
                or bool(a.flags.aligned) != bool(b.flags.aligned)
            ):
                return False
            if not _safe_eq(a, b):
                return False
        elif type(a).__eq__ is object.__eq__:
            if not _has_inspectable_python_state(a):
                return False
        else:
            if not _safe_eq(a, b):
                return False
    ia = sorted(_iter_instance_attr_items(a, skip_nn_internal=False), key=lambda kv: str(kv[0]))
    ib = sorted(_iter_instance_attr_items(b, skip_nn_internal=False), key=lambda kv: str(kv[0]))
    if len(ia) != len(ib):
        return False
    for (ka, va), (kb, vb) in zip(ia, ib):
        if ka != kb or not _other_attrs_equal(va, vb, seen):
            return False
    return True
