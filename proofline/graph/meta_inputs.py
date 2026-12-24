"""Build tensor and module proxies for shape-only execution."""

from __future__ import annotations

import copy
import functools
import numbers
from collections.abc import Callable, Mapping
from types import MemberDescriptorType
from typing import Any, TypeAlias

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map_only

from proofline.host.models import Control

Argument: TypeAlias = torch.Tensor | Control
TensorInputs: TypeAlias = (
    tuple[int, ...]
    | torch.Tensor
    | tuple[Argument, ...]
    | Mapping[str, Argument]
    | tuple[tuple[Argument, ...], Mapping[str, Argument]]
)


def execution_dtype(tensor: torch.Tensor, target: torch.dtype) -> torch.dtype:
    if tensor.is_complex():
        return torch.complex128 if target == torch.float64 else torch.complex64
    return target if tensor.is_floating_point() else tensor.dtype


def _proxy(
    source: torch.Tensor, dtype: torch.dtype, *, requires_grad: bool = False
) -> torch.Tensor:
    """Preserve the layout that drives copy insertion, alignment and view branches."""
    if source.layout != torch.strided:
        return torch.empty(source.shape, device="meta", dtype=dtype, requires_grad=requires_grad)
    offset: int = int(source.storage_offset())
    if not offset:
        return torch.empty_strided(
            source.shape, source.stride(), device="meta", dtype=dtype, requires_grad=requires_grad
        )
    # Storage extent is expressed in elements: arithmetic dtype may change while
    # shape, strides and the initial offset retain the source's logical layout.
    extent: int = source.untyped_storage().nbytes() // source.element_size()
    base: torch.Tensor = torch.empty(extent, device="meta", dtype=dtype)
    return base.as_strided(source.shape, source.stride(), offset).requires_grad_(requires_grad)


def _is_int_shape(obj: Any) -> bool:
    return (
        isinstance(obj, (tuple, list))
        and len(obj) > 0
        and all(isinstance(x, numbers.Integral) and not isinstance(x, bool) for x in obj)
    )


def _materialize_one_meta(
    item: Any,
    target_dtype: torch.dtype,
    complex_target: torch.dtype,
    *,
    preserve_requires_grad: bool = False,
) -> Any:
    if torch.is_tensor(item):
        if item.is_complex():
            dt = complex_target
        elif item.is_floating_point():
            dt = target_dtype
        else:
            dt = item.dtype
        rg = bool(
            preserve_requires_grad
            and item.requires_grad
            and (dt.is_floating_point or dt.is_complex)
        )
        return _proxy(item, dt, requires_grad=rg)
    if _is_int_shape(item):
        return torch.empty(*(int(d) for d in item), device="meta", dtype=target_dtype)
    if isinstance(item, tuple):
        return tuple(
            _materialize_one_meta(
                v, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad
            )
            for v in item
        )
    if isinstance(item, list):
        return [
            _materialize_one_meta(
                v, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad
            )
            for v in item
        ]
    if isinstance(item, Mapping):
        return {
            k: _materialize_one_meta(
                v, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad
            )
            for k, v in item.items()
        }
    return item


def materialize_meta_inputs(
    input_spec: Any,
    target_dtype: torch.dtype,
    *,
    preserve_requires_grad: bool = False,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Convert flexible `input_spec` (shape tuple, Tensor, multi-arg tuple/list, kwargs dict, or (args, kwargs)) onto meta."""
    complex_target = torch.complex128 if target_dtype == torch.float64 else torch.complex64
    if torch.is_tensor(input_spec) or _is_int_shape(input_spec):
        return (
            _materialize_one_meta(
                input_spec,
                target_dtype,
                complex_target,
                preserve_requires_grad=preserve_requires_grad,
            ),
        ), {}
    if isinstance(input_spec, Mapping):
        return (), {
            str(k): _materialize_one_meta(
                v, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad
            )
            for k, v in input_spec.items()
        }
    if isinstance(input_spec, (tuple, list)):
        if (
            len(input_spec) == 2
            and isinstance(input_spec[0], (tuple, list))
            and not _is_int_shape(input_spec[0])
            and isinstance(input_spec[1], Mapping)
        ):
            pos = tuple(
                _materialize_one_meta(
                    v, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad
                )
                for v in input_spec[0]
            )
            kw = {
                str(k): _materialize_one_meta(
                    v, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad
                )
                for k, v in input_spec[1].items()
            }
            return pos, kw
        return tuple(
            _materialize_one_meta(
                v, target_dtype, complex_target, preserve_requires_grad=preserve_requires_grad
            )
            for v in input_spec
        ), {}
    return (input_spec,), {}


def cast_module_for_meta(
    model: nn.Module,
    target_dtype: torch.dtype,
    *,
    training: bool = False,
) -> nn.Module:
    """Zero-copy deep-copy of a module onto `meta` while preserving weight tying, complex, and integer dtypes.

    Pre-populates `deepcopy`'s memo table with zero-byte `meta` clones of every parameter,
    buffer, and direct tensor attribute BEFORE copying the module tree, so:
    - Real CPU/GPU weights are NEVER duplicated in RAM (0-byte clone even for 70B+ models);
    - Weight tying (`lm_head.weight is embed.weight`) is preserved identically;
    - Real floating-point tensors convert to `target_dtype`, complex stays `complex64`/`complex128`,
      and integer/boolean index tensors stay untouched;
    - Sets module mode via `.train(bool(training))` (`training=False` preserves legacy `.eval()` behavior).
    """
    m_src = getattr(model, "_orig_mod", model)
    want_train = bool(training)
    memo: dict[int, Any] = {}
    seen: set[int] = set()
    slots: list[tuple[nn.Module, MemberDescriptorType, Any]] = []

    def _prime_meta(obj: Any) -> None:
        tid: int = id(obj)
        if tid in seen:
            return
        if torch.is_tensor(obj):
            seen.add(tid)
            meta_t: torch.Tensor = _proxy(obj, execution_dtype(obj, target_dtype))
            memo[tid] = (
                nn.Parameter(meta_t, requires_grad=obj.requires_grad)
                if isinstance(obj, nn.Parameter)
                else meta_t
            )
        elif isinstance(obj, (tuple, list, dict)):
            seen.add(tid)
            for item in obj.values() if isinstance(obj, dict) else obj:
                _prime_meta(item)
        elif isinstance(obj, functools.partial):
            seen.add(tid)
            _prime_meta(obj.args)
            _prime_meta(obj.keywords)

    for mod in m_src.modules():
        _prime_meta(mod.__dict__)
        # nn.Module.__getstate__ serializes __dict__ only. Read actual slot
        # descriptors (including private inherited slots), not properties.
        for cls in type(mod).__mro__:
            if "__slots__" not in vars(cls):
                continue
            for slot in vars(cls).values():
                if isinstance(slot, MemberDescriptorType):
                    try:
                        value: Any = slot.__get__(mod, type(mod))
                    except AttributeError:
                        continue
                    _prime_meta(value)
                    slots.append((mod, slot, value))

    def clone(source: nn.Module) -> nn.Module:
        # A failed deepcopy can leave partially initialized objects in its memo.
        copies: dict[int, Any] = memo.copy()
        result: nn.Module = copy.deepcopy(source, copies)
        for original, descriptor, saved in slots:
            cloned: nn.Module | None = copies.get(id(original))
            if cloned is not None and cloned is not original:
                descriptor.__set__(cloned, copy.deepcopy(saved, copies))
        return result.train(want_train)

    try:
        m_copy = clone(m_src)
    except Exception:
        try:
            m_copy = clone(model)
        except Exception:
            m_copy = copy.deepcopy(model).train(want_train)

    try:
        for mod in m_copy.modules():
            for k, p in list(mod._parameters.items()):
                if p is None:
                    continue
                dt = execution_dtype(p, target_dtype)
                if p.device.type != "meta" or p.dtype != dt:
                    mod._parameters[k] = nn.Parameter(_proxy(p, dt), requires_grad=p.requires_grad)
            for k, b in list(mod._buffers.items()):
                if b is None:
                    continue
                dt = execution_dtype(b, target_dtype)
                if b.device.type != "meta" or b.dtype != dt:
                    mod._buffers[k] = _proxy(b, dt)
            w_param = mod._parameters.get("weight")
            if w_param is not None and w_param.is_floating_point():

                def _align_in_dtype(
                    m: nn.Module, inputs: tuple[Any, ...]
                ) -> tuple[Any, ...] | None:
                    w = m._parameters.get("weight")
                    if (
                        w is not None
                        and inputs
                        and torch.is_tensor(inputs[0])
                        and inputs[0].is_floating_point()
                        and inputs[0].dtype != w.dtype
                    ):
                        in_dt = inputs[0].dtype
                        # Preserve explicit higher-precision upcasts (e.g., `.float()` for
                        # FP32 LayerNorm/RMSNorm inside a BF16/FP16 model) rather than
                        # silently downcasting the input to `w.dtype`.
                        if in_dt.itemsize > w.dtype.itemsize:
                            from proofline.graph.custom_ops import (
                                get_active_tracer,
                                pause_active_tracer,
                            )

                            tracer = get_active_tracer()
                            saved_params: dict[str, nn.Parameter] = {}
                            saved_buffers: dict[str, torch.Tensor] = {}
                            with pause_active_tracer(), torch.no_grad():
                                for pk, pv in list(m._parameters.items()):
                                    if pv is not None and pv.is_floating_point() and pv.dtype != in_dt:
                                        saved_params[pk] = pv
                                        prom = nn.Parameter(
                                            pv.detach().to(dtype=in_dt),
                                            requires_grad=pv.requires_grad,
                                        )
                                        if tracer is not None:
                                            tinfo = getattr(tracer, "_tinfo", None)
                                            if isinstance(tinfo, dict) and id(pv) in tinfo:
                                                rid, _, is_p, is_min = tinfo[id(pv)]
                                                nb_p = int(prom.numel()) * int(prom.element_size())
                                                tinfo[id(prom)] = (rid, nb_p, is_p, is_min)
                                                tracer._live_tensors.append(prom)
                                                tracer._tensor_carries_grad[id(prom)] = (
                                                    tracer._tensor_carries_grad.get(id(pv), False)
                                                )
                                                tracer._tensor_trainable_param[id(prom)] = (
                                                    tracer._tensor_trainable_param.get(id(pv), False)
                                                )
                                            vinfo = getattr(tracer, "_vinfo", None)
                                            if isinstance(vinfo, dict) and id(pv) in vinfo:
                                                orig_v = vinfo[id(pv)]
                                                nb_p = int(prom.numel()) * int(prom.element_size())
                                                tracer._bind_tensor(
                                                    prom,
                                                    type(orig_v)(
                                                        vn=orig_v.vn,
                                                        base_vn=orig_v.base_vn,
                                                        base_shape=orig_v.base_shape,
                                                        base_dtype=in_dt,
                                                        is_pure_reshape=orig_v.is_pure_reshape,
                                                        const_kind=orig_v.const_kind,
                                                        producer_nid=orig_v.producer_nid,
                                                        nbytes=nb_p,
                                                        is_param=orig_v.is_param,
                                                        is_model_input=orig_v.is_model_input,
                                                    ),
                                                )
                                        m._parameters[pk] = prom
                                for bk, bv in list(m._buffers.items()):
                                    if bv is not None and bv.is_floating_point() and bv.dtype != in_dt:
                                        saved_buffers[bk] = bv
                                        prom_b = bv.detach().to(dtype=in_dt)
                                        if tracer is not None:
                                            tinfo = getattr(tracer, "_tinfo", None)
                                            if isinstance(tinfo, dict) and id(bv) in tinfo:
                                                rid, _, is_p, is_min = tinfo[id(bv)]
                                                nb_b = int(prom_b.numel()) * int(prom_b.element_size())
                                                tinfo[id(prom_b)] = (rid, nb_b, is_p, is_min)
                                                tracer._live_tensors.append(prom_b)
                                        m._buffers[bk] = prom_b
                            if saved_params or saved_buffers:
                                m._proofline_promoted_restore = (saved_params, saved_buffers)
                            return None
                        return (inputs[0].to(w.dtype), *inputs[1:])
                    return None

                def _restore_promoted_dtype(
                    m: nn.Module, _inputs: tuple[Any, ...], _output: Any
                ) -> None:
                    saved = getattr(m, "_proofline_promoted_restore", None)
                    if saved is not None:
                        saved_params, saved_buffers = saved
                        for pk, pv in saved_params.items():
                            m._parameters[pk] = pv
                        for bk, bv in saved_buffers.items():
                            m._buffers[bk] = bv
                        delattr(m, "_proofline_promoted_restore")

                mod.register_forward_pre_hook(_align_in_dtype)
                mod.register_forward_hook(_restore_promoted_dtype)
        return m_copy
    except Exception:
        try:
            return clone(m_src).to(device="meta", dtype=target_dtype)
        except Exception:
            return copy.deepcopy(model).train(want_train)


class CapturedOperands(TorchDispatchMode):
    """Lift imported constants and closure/hook tensors without rebinding globals.

    The first pass is ordinary FakeTensor dispatch. On a retry this mode sits
    above the graph meter: the meter sees the same placeholder for each use,
    and no allocation node is charged for its construction.
    """

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self._dtype: torch.dtype = dtype
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _lift(self, source: torch.Tensor) -> torch.Tensor:
        if source.device.type == "meta":
            return source
        key: int = id(source)
        if key not in self._cache:
            from proofline.graph.custom_ops import pause_active_tracer

            with pause_active_tracer():
                proxy: torch.Tensor = _proxy(
                    source,
                    execution_dtype(source, self._dtype),
                    requires_grad=source.requires_grad,
                )
            # Retain the source while its id is an operand key.
            self._cache[key] = (source, proxy)
        return self._cache[key][1]

    def __torch_dispatch__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        lifted_args: tuple[Any, ...]
        lifted_kwargs: dict[str, Any]
        lifted_args, lifted_kwargs = tree_map_only(torch.Tensor, self._lift, (args, kwargs or {}))
        return func(*lifted_args, **lifted_kwargs)
