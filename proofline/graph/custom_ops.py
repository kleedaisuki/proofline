"""
Analytical registry and meta-trace guards for custom CUDA/Triton extensions and black-box modules.

Allows FakeTensorMode / DAG tracing to seamlessly cross custom C++/CUDA/Triton boundaries
(such as Mamba/VMamba `selective_scan_fn`, `cross_scan_fn`, `cross_merge_fn`, Mamba-2 chunk scan,
and external `flash_attn_func`) without requiring a GPU or falling back to slow/unfused Python loops,
while preserving exact tensor lineage, fused HBM traffic, and stage/DAG dependencies.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import sys
from collections.abc import KeysView
from dataclasses import dataclass
from typing import Any, Callable, Generator, Mapping, Sequence

import torch
import torch.nn as nn

from proofline._compat import publish_records
from proofline.graph.meta_inputs import _is_int_shape as _is_int_shape
from proofline.graph.meta_inputs import _materialize_one_meta as _materialize_one_meta
from proofline.graph.meta_inputs import cast_module_for_meta as cast_module_for_meta
from proofline.graph.meta_inputs import execution_dtype as execution_dtype
from proofline.graph.meta_inputs import (
    materialize_meta_inputs as materialize_meta_inputs,
)
from proofline.graph.trace_policy import DynamicTracePolicy as DynamicTracePolicy
from proofline.graph.trace_policy import dynamic_trace_context as dynamic_trace_context
from proofline.graph.trace_policy import (
    get_dynamic_trace_policy as get_dynamic_trace_policy,
)

from .aten import _iter_tensors
from .aten import _tensor_nbytes as _tensor_nbytes
from .handlers.attention import _causal_valid_pairs as _causal_valid_pairs
from .handlers.attention import _flash_attn_cost as _flash_attn_cost
from .handlers.attention import _flash_attn_meta as _flash_attn_meta
from .handlers.attention import _sdpa_cost as _sdpa_cost
from .handlers.attention import _sdpa_meta as _sdpa_meta
from .handlers.attention import (
    _sdpa_validate_and_broadcast_shape as _sdpa_validate_and_broadcast_shape,
)
from .handlers.attention import _windowed_valid_pairs as _windowed_valid_pairs
from .handlers.base import CustomOpCost as CustomOpCost
from .handlers.base import CustomOpSpec as CustomOpSpec
from .handlers.base import _dedup_tensor_bytes as _dedup_tensor_bytes
from .handlers.deform import _dcn_output_hw as _dcn_output_hw
from .handlers.deform import _dcnv3_cost as _dcnv3_cost
from .handlers.deform import _dcnv3_meta as _dcnv3_meta
from .handlers.deform import _dcnv4_cost as _dcnv4_cost
from .handlers.deform import _dcnv4_meta as _dcnv4_meta
from .handlers.deform import _ms_deform_attn_cost as _ms_deform_attn_cost
from .handlers.deform import _ms_deform_attn_meta as _ms_deform_attn_meta
from .handlers.registry import builtin_registry
from .handlers.scan import _cross_merge_cost as _cross_merge_cost
from .handlers.scan import _cross_merge_meta as _cross_merge_meta
from .handlers.scan import _cross_scan_cost as _cross_scan_cost
from .handlers.scan import _cross_scan_meta as _cross_scan_meta
from .handlers.scan import _selective_scan_chunk_cost as _selective_scan_chunk_cost
from .handlers.scan import _selective_scan_chunk_meta as _selective_scan_chunk_meta
from .handlers.scan import _selective_scan_cost as _selective_scan_cost
from .handlers.scan import _selective_scan_meta as _selective_scan_meta

_ACTIVE_TRACER: contextvars.ContextVar[Any] = contextvars.ContextVar("proofline_active_tracer", default=None)
_TRACER_PAUSED: contextvars.ContextVar[bool] = contextvars.ContextVar("proofline_tracer_paused", default=False)


@contextlib.contextmanager
def bind_active_tracer(tracer: Any) -> Generator[Any, None, None]:
    tok = _ACTIVE_TRACER.set(tracer)
    ptok = _TRACER_PAUSED.set(False)
    try:
        yield tracer
    finally:
        _TRACER_PAUSED.reset(ptok)
        _ACTIVE_TRACER.reset(tok)


@contextlib.contextmanager
def pause_active_tracer() -> Generator[None, None, None]:
    tok = _TRACER_PAUSED.set(True)
    try:
        yield
    finally:
        _TRACER_PAUSED.reset(tok)


def get_active_tracer() -> Any | None:
    if _TRACER_PAUSED.get():
        return None
    return _ACTIVE_TRACER.get()


def is_tracer_paused() -> bool:
    return bool(_TRACER_PAUSED.get())


_CANONICAL_DECOMPOSE_REFS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "proofline_canonical_decompose_refs", default=False
)


@contextlib.contextmanager
def decompose_custom_refs_context(enabled: bool = True) -> Generator[None, None, None]:
    tok = _CANONICAL_DECOMPOSE_REFS.set(bool(enabled))
    try:
        yield
    finally:
        _CANONICAL_DECOMPOSE_REFS.reset(tok)


def should_decompose_custom_refs() -> bool:
    return bool(_CANONICAL_DECOMPOSE_REFS.get())


@dataclass(frozen=True)
class CustomModuleSpec:
    """Specification for intercepting an entire opaque nn.Module class during meta tracing."""

    name: str
    meta_fn: Callable[[nn.Module, tuple[Any, ...], dict[str, Any]], Any]
    cost_fn: Callable[[nn.Module, tuple[Any, ...], dict[str, Any], Any], CustomOpCost]
    match_types: tuple[type, ...] = ()
    match_class_names: tuple[str, ...] = ()


_GLOBAL_CUSTOM_OPS: dict[str, CustomOpSpec] = {}
_DISABLED_BUILTINS: set[str] = set()
_GLOBAL_CUSTOM_MODULES: dict[str, CustomModuleSpec] = {}


def register_custom_op(
    spec_or_name: CustomOpSpec | str,
    meta_fn: Callable[..., Any] | None = None,
    cost_fn: Callable[..., CustomOpCost] | None = None,
    *,
    match_names: Sequence[str] = (),
    ref_fn: Callable[..., Any] | None = None,
) -> CustomOpSpec:
    """Register a custom operator analytical handler globally."""
    if isinstance(spec_or_name, CustomOpSpec):
        spec = spec_or_name
    else:
        if meta_fn is None or cost_fn is None:
            raise ValueError("meta_fn and cost_fn are required when registering by name")
        names = tuple(dict.fromkeys([spec_or_name, *match_names]))
        spec = CustomOpSpec(name=spec_or_name, meta_fn=meta_fn, cost_fn=cost_fn, match_names=names, ref_fn=ref_fn)
    if not spec.match_names:
        spec = CustomOpSpec(
            name=spec.name,
            meta_fn=spec.meta_fn,
            cost_fn=spec.cost_fn,
            match_names=(spec.name,),
            ref_fn=spec.ref_fn,
        )
    _GLOBAL_CUSTOM_OPS[spec.name] = spec
    return spec


def unregister_custom_op(name: str) -> None:
    """Remove a previously registered custom operator by name."""
    _GLOBAL_CUSTOM_OPS.pop(name, None)
    if name in builtin_registry().canonical:
        _DISABLED_BUILTINS.add(name)


def list_custom_ops() -> list[str]:
    """Return sorted names of registered custom operator handlers."""
    return sorted((builtin_registry().canonical.keys() - _DISABLED_BUILTINS) | _GLOBAL_CUSTOM_OPS.keys())


def register_custom_module(
    spec_or_cls: CustomModuleSpec | type | str,
    meta_fn: Callable[[nn.Module, tuple[Any, ...], dict[str, Any]], Any] | None = None,
    cost_fn: Callable[[nn.Module, tuple[Any, ...], dict[str, Any], Any], CustomOpCost] | None = None,
) -> CustomModuleSpec:
    """Register an opaque nn.Module analytical handler globally."""
    if isinstance(spec_or_cls, CustomModuleSpec):
        spec = spec_or_cls
    elif isinstance(spec_or_cls, type):
        if meta_fn is None or cost_fn is None:
            raise ValueError("meta_fn and cost_fn are required when registering a module class")
        spec = CustomModuleSpec(
            name=spec_or_cls.__name__,
            meta_fn=meta_fn,
            cost_fn=cost_fn,
            match_types=(spec_or_cls,),
            match_class_names=(spec_or_cls.__name__,),
        )
    else:
        if meta_fn is None or cost_fn is None:
            raise ValueError("meta_fn and cost_fn are required when registering a module name")
        spec = CustomModuleSpec(
            name=str(spec_or_cls),
            meta_fn=meta_fn,
            cost_fn=cost_fn,
            match_class_names=(str(spec_or_cls),),
        )
    _GLOBAL_CUSTOM_MODULES[spec.name] = spec
    return spec


def unregister_custom_module(name: str) -> None:
    _GLOBAL_CUSTOM_MODULES.pop(name, None)


@contextlib.contextmanager
def meta_trace_guards(target_dtype: torch.dtype = torch.float32) -> Generator[None, None, None]:
    """Guard common PyTorch device/autocast idioms that otherwise fail on `meta` tensors.

    1. `torch.autocast(x.device.type, ...)` raises `RuntimeError('unsupported scalarType')`
       when `x.device.type == 'meta'` because `torch.get_autocast_dtype('meta')` is undefined.
    2. `with torch.cuda.device(x.device):` raises `ValueError('Expected a cuda device, but got: meta')`
       inside custom Triton/CUDA wrappers (e.g., 2D cross-scan wrappers).
    """
    orig_autocast_cls = torch.amp.autocast_mode.autocast
    orig_autocast_init = orig_autocast_cls.__init__
    orig_cuda_device = torch.cuda.device

    safe_amp_dtype = target_dtype if target_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16

    def _patched_autocast_init(
        self: Any,
        device_type: str,
        dtype: torch.dtype | None = None,
        enabled: bool = True,
        cache_enabled: bool | None = None,
    ) -> None:
        if device_type == "meta" or not isinstance(device_type, str):
            device_type = "cuda"
            if dtype is None:
                dtype = safe_amp_dtype
        orig_autocast_init(self, device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)

    class _SafeCudaDeviceCtx:
        def __init__(self, device: Any) -> None:
            is_meta = False
            if isinstance(device, torch.device) and device.type == "meta":
                is_meta = True
            elif isinstance(device, str) and device.startswith("meta"):
                is_meta = True
            elif torch.is_tensor(device) and device.device.type == "meta":
                is_meta = True
            self._inner = contextlib.nullcontext() if is_meta else orig_cuda_device(device)

        def __enter__(self) -> Any:
            return self._inner.__enter__()

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
            return self._inner.__exit__(exc_type, exc_val, exc_tb)

    orig_sdpa = torch.nn.functional.scaled_dot_product_attention
    sdpa_name: str = "scaled_dot_product_attention"
    sdpa_spec: CustomOpSpec | None = _GLOBAL_CUSTOM_OPS.get(sdpa_name)
    if sdpa_spec is None and sdpa_name not in _DISABLED_BUILTINS:
        sdpa_spec = builtin_registry().canonical.get(sdpa_name)
    from proofline.graph.auto_custom import triton_meta_guard

    # These dynamic hooks adapt PyTorch's CUDA-only entry points to meta tensors.
    # Resolve the current catalog before installing hooks so a malformed entry
    # cannot leave the process patched after a failed trace.
    try:
        setattr(orig_autocast_cls, "__init__", _patched_autocast_init)
        setattr(torch.cuda, "device", _SafeCudaDeviceCtx)
        if sdpa_spec is not None:
            setattr(torch.nn.functional, sdpa_name, _make_op_wrapper(sdpa_spec, orig_sdpa))
        with triton_meta_guard():
            yield
    finally:
        setattr(torch.nn.functional, sdpa_name, orig_sdpa)
        setattr(orig_autocast_cls, "__init__", orig_autocast_init)
        setattr(torch.cuda, "device", orig_cuda_device)


def _make_op_wrapper(spec: CustomOpSpec, orig_callable: Any = None) -> Callable[..., Any]:
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        tracer = get_active_tracer()
        if tracer is None:
            if orig_callable is not None:
                return orig_callable(*args, **kwargs)
            with pause_active_tracer():
                return spec.meta_fn(*args, **kwargs)

        if should_decompose_custom_refs() and spec.ref_fn is not None:
            return spec.ref_fn(*args, **kwargs)

        in_tensors = list(_iter_tensors((args, kwargs)))
        any_meta = any(t.device.type == "meta" for t in in_tensors)
        if not any_meta and in_tensors and orig_callable is not None:
            # Not on meta/FakeTensor; still allow custom recording if tracer active on meta
            pass

        with pause_active_tracer():
            out = spec.meta_fn(*args, **kwargs)
            cost = spec.cost_fn(*args, out=out, **kwargs)

        tracer.record_custom_op(cost, in_tensors, out)
        return out

    setattr(_wrapped, "__proofline_wrapped__", True)
    _wrapped.__name__ = spec.name
    return _wrapped


def _make_module_forward_wrapper(spec: CustomModuleSpec, mod: nn.Module, orig_forward: Callable[..., Any]) -> Callable[..., Any]:
    def _wrapped_forward(*args: Any, **kwargs: Any) -> Any:
        tracer = get_active_tracer()
        if tracer is None:
            return orig_forward(*args, **kwargs)
        in_tensors = list(_iter_tensors((args, kwargs)))
        param_tensors = [p for p in mod.parameters() if p is not None]
        with pause_active_tracer():
            out = spec.meta_fn(mod, args, kwargs)
            cost = spec.cost_fn(mod, args, kwargs, out)
        tracer.record_custom_op(cost, [*in_tensors, *param_tensors], out)
        return out

    setattr(_wrapped_forward, "__proofline_wrapped__", True)
    return _wrapped_forward


def _normalize_extra_ops(
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None,
) -> tuple[dict[str, CustomOpSpec], dict[int, CustomOpSpec]]:
    by_name: dict[str, CustomOpSpec] = builtin_registry().aliases.copy()
    if _DISABLED_BUILTINS or _GLOBAL_CUSTOM_OPS:
        by_name = {key: op for key, op in by_name.items() if op.name not in _DISABLED_BUILTINS and op.name not in _GLOBAL_CUSTOM_OPS}
    by_obj_id: dict[int, CustomOpSpec] = {}
    for spec in _GLOBAL_CUSTOM_OPS.values():
        for nm in spec.match_names or (spec.name,):
            by_name[nm] = spec

    if custom_ops is None:
        return by_name, by_obj_id

    if isinstance(custom_ops, Mapping):
        for key, spec in custom_ops.items():
            if not isinstance(spec, CustomOpSpec):
                raise TypeError(f"Expected CustomOpSpec, got {type(spec)!r}")
            if isinstance(key, str):
                by_name[key] = spec
                for nm in spec.match_names:
                    by_name[nm] = spec
            else:
                by_obj_id[id(key)] = spec
                for nm in spec.match_names:
                    by_name[nm] = spec
    else:
        for spec in custom_ops:
            for nm in spec.match_names or (spec.name,):
                by_name[nm] = spec
    return by_name, by_obj_id


def _normalize_extra_modules(
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None,
) -> list[CustomModuleSpec]:
    specs = list(_GLOBAL_CUSTOM_MODULES.values())
    if custom_modules is None:
        return specs
    if isinstance(custom_modules, Mapping):
        for key, spec in custom_modules.items():
            if isinstance(key, type) and key not in spec.match_types:
                spec = CustomModuleSpec(
                    name=spec.name,
                    meta_fn=spec.meta_fn,
                    cost_fn=spec.cost_fn,
                    match_types=(*spec.match_types, key),
                    match_class_names=(*spec.match_class_names, key.__name__),
                )
            elif isinstance(key, str) and key not in spec.match_class_names:
                spec = CustomModuleSpec(
                    name=spec.name,
                    meta_fn=spec.meta_fn,
                    cost_fn=spec.cost_fn,
                    match_types=spec.match_types,
                    match_class_names=(*spec.match_class_names, key),
                )
            specs.append(spec)
    else:
        specs.extend(custom_modules)
    return specs


def _is_torch_or_stdlib_dict(gdict: dict[str, Any]) -> bool:
    mod_name = str(gdict.get("__name__", ""))
    if not mod_name:
        return False
    return mod_name == "builtins" or mod_name.startswith(("torch.", "torch._", "_")) and mod_name.startswith("torch")


@contextlib.contextmanager
def intercept_custom_ops(
    model: nn.Module | None = None,
    *,
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None = None,
    enabled: bool = True,
) -> Generator[None, None, None]:
    """Temporarily intercept registered custom CUDA/Triton callables and opaque modules.

    Scans the target `model`'s method `__globals__`, instance callable attributes (including
    `functools.partial` bindings), `torch.autograd.Function` subclasses, and relevant
    non-PyTorch loaded modules, restoring all bindings deterministically upon exit.
    """
    if not enabled:
        yield
        return

    by_name, by_obj_id = _normalize_extra_ops(custom_ops)
    mod_specs = _normalize_extra_modules(custom_modules)
    if not by_name and not by_obj_id and not mod_specs:
        yield
        return

    dict_patches: list[tuple[dict[str, Any], str, Any]] = []
    attr_patches: list[tuple[Any, str, Any]] = []
    seen_dicts: set[int] = set()
    seen_cells: set[int] = set()
    candidate_globals: list[dict[str, Any]] = []
    candidate_cells: list[Any] = []

    def _collect_globals(gdict: Any) -> None:
        if isinstance(gdict, dict) and id(gdict) not in seen_dicts and not _is_torch_or_stdlib_dict(gdict):
            seen_dicts.add(id(gdict))
            candidate_globals.append(gdict)

    def _collect_fn(fn: Any) -> None:
        if not inspect.isfunction(fn):
            return
        _collect_globals(fn.__globals__)
        for cell in fn.__closure__ or ():
            if id(cell) not in seen_cells:
                seen_cells.add(id(cell))
                candidate_cells.append(cell)

    if model is not None:
        # 1. Intercept opaque nn.Module classes on the traced model copy
        for submod in model.modules():
            mcls = type(submod)
            matched_mspec: CustomModuleSpec | None = None
            for mspec in mod_specs:
                if (mspec.match_types and isinstance(submod, mspec.match_types)) or (
                    mcls.__name__ in mspec.match_class_names
                ):
                    matched_mspec = mspec
                    break
            if matched_mspec is not None and not getattr(submod.forward, "__proofline_wrapped__", False):
                orig_fwd = submod.forward
                attr_patches.append((submod, "forward", orig_fwd))
                submod.forward = _make_module_forward_wrapper(matched_mspec, submod, orig_fwd)  # type: ignore[method-assign]
                continue

            # Collect globals & closures from all methods defined on the submodule's MRO
            for cls in mcls.__mro__:
                if cls is nn.Module or cls is object:
                    continue
                for val in vars(cls).values():
                    fn = val.__func__ if isinstance(val, (staticmethod, classmethod)) else val
                    _collect_fn(fn)

            # Check callable attributes stored directly on submodule instances (including functools.partial)
            for attr_k, attr_v in list(vars(submod).items()):
                if attr_k.startswith("_") or getattr(attr_v, "__proofline_wrapped__", False):
                    continue
                if isinstance(attr_v, functools.partial):
                    inner = attr_v.func
                    _collect_fn(inner)
                    spec = by_obj_id.get(id(inner)) or by_name.get(getattr(inner, "__name__", ""))
                    if spec is not None:
                        wrapped_inner = _make_op_wrapper(spec, inner)
                        new_partial = functools.partial(wrapped_inner, *attr_v.args, **attr_v.keywords)
                        attr_patches.append((submod, attr_k, attr_v))
                        setattr(submod, attr_k, new_partial)
                elif callable(attr_v) and not isinstance(attr_v, nn.Module):
                    _collect_fn(attr_v)
                    spec = by_obj_id.get(id(attr_v)) or by_name.get(attr_k) or by_name.get(getattr(attr_v, "__name__", ""))
                    if spec is not None:
                        attr_patches.append((submod, attr_k, attr_v))
                        setattr(submod, attr_k, _make_op_wrapper(spec, attr_v))

    # Also scan loaded user/third-party modules that define matching custom op names
    names: KeysView[str] = by_name.keys()
    for sys_mod in list(sys.modules.values()):
        mod_dict = getattr(sys_mod, "__dict__", None)
        if not isinstance(mod_dict, dict):
            continue
        mname = str(mod_dict.get("__name__", ""))
        if mname.startswith(("torch", "builtins", "sys", "os", "typing", "proofline")):
            continue
        if not names.isdisjoint(mod_dict.keys()) or (by_obj_id and any(id(v) in by_obj_id for v in mod_dict.values())):
            _collect_globals(mod_dict)

    from proofline.graph.auto_custom import (
        make_auto_autograd_wrapper,
        make_auto_callable_wrapper,
    )

    _SKIP_AUTO_FN_MODULES = (
        "torch",
        "builtins",
        "typing",
        "collections",
        "math",
        "functools",
        "itertools",
        "operator",
        "copy",
        "warnings",
        "logging",
        "os",
        "sys",
        "pathlib",
        "dataclasses",
        "enum",
        "abc",
        "re",
        "json",
        "time",
        "contextlib",
        "inspect",
        "proofline",
        "pytest",
        "_pytest",
        "z3",
        "sympy",
        "triton",
    )

    patched_autograd_cls: set[type] = set()
    for gdict in candidate_globals:
        for key, val in list(gdict.items()):
            if getattr(val, "__proofline_wrapped__", False):
                continue
            # Direct function / callable match
            spec = by_obj_id.get(id(val)) or by_name.get(key)
            if spec is None and callable(val) and not isinstance(val, type):
                fn_name = getattr(val, "__name__", "")
                if fn_name:
                    spec = by_name.get(fn_name)
            if spec is not None and not isinstance(val, type):
                dict_patches.append((gdict, key, val))
                gdict[key] = _make_op_wrapper(spec, val)
                continue

            # torch.autograd.Function subclass match (explicit spec OR zero-config auto-synthesis!)
            if isinstance(val, type) and issubclass(val, torch.autograd.Function) and val is not torch.autograd.Function:
                aspec = by_obj_id.get(id(val)) or by_name.get(key) or by_name.get(val.__name__)
                if val not in patched_autograd_cls:
                    if aspec is not None:
                        patched_autograd_cls.add(val)
                        orig_apply = val.apply
                        attr_patches.append((val, "apply", orig_apply))
                        val.apply = _make_op_wrapper(aspec, orig_apply)  # type: ignore[method-assign]
                    elif not str(getattr(val, "__module__", "")).startswith("torch."):
                        patched_autograd_cls.add(val)
                        orig_apply = val.apply
                        attr_patches.append((val, "apply", orig_apply))
                        val.apply = make_auto_autograd_wrapper(val, orig_apply)  # type: ignore[method-assign]
                continue

            # Zero-config leaf Python wrapper around foreign CUDA/C++/pybind11 extension
            if (
                inspect.isfunction(val)
                and not key.startswith("_")
                and not str(getattr(val, "__module__", "")).startswith(_SKIP_AUTO_FN_MODULES)
            ):
                dict_patches.append((gdict, key, val))
                gdict[key] = make_auto_callable_wrapper(val)

    for cell in candidate_cells:
        try:
            cval = cell.cell_contents
        except ValueError:
            continue
        if getattr(cval, "__proofline_wrapped__", False):
            continue
        cspec = by_obj_id.get(id(cval))
        if cspec is None and callable(cval) and not isinstance(cval, type):
            fn_name = getattr(cval, "__name__", "")
            if fn_name:
                cspec = by_name.get(fn_name)
        if cspec is not None and not isinstance(cval, type):
            attr_patches.append((cell, "cell_contents", cval))
            cell.cell_contents = _make_op_wrapper(cspec, cval)
        elif isinstance(cval, type) and issubclass(cval, torch.autograd.Function) and cval is not torch.autograd.Function:
            aspec = by_obj_id.get(id(cval)) or by_name.get(cval.__name__)
            if cval not in patched_autograd_cls:
                if aspec is not None:
                    patched_autograd_cls.add(cval)
                    orig_apply = cval.apply
                    attr_patches.append((cval, "apply", orig_apply))
                    cval.apply = _make_op_wrapper(aspec, orig_apply)  # type: ignore[method-assign]
                elif not str(getattr(cval, "__module__", "")).startswith("torch."):
                    patched_autograd_cls.add(cval)
                    orig_apply = cval.apply
                    attr_patches.append((cval, "apply", orig_apply))
                    cval.apply = make_auto_autograd_wrapper(cval, orig_apply)  # type: ignore[method-assign]
        elif inspect.isfunction(cval) and not str(getattr(cval, "__module__", "")).startswith(_SKIP_AUTO_FN_MODULES):
            attr_patches.append((cell, "cell_contents", cval))
            cell.cell_contents = make_auto_callable_wrapper(cval)

    try:
        yield
    finally:
        for obj, attr_k, old_val in reversed(attr_patches):
            try:
                setattr(obj, attr_k, old_val)
            except Exception:
                pass
        for gdict, key, old_val in reversed(dict_patches):
            gdict[key] = old_val


publish_records("proofline.custom_ops", CustomModuleSpec)
