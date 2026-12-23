"""Forward-hook capture and module occurrence bookkeeping."""

from __future__ import annotations

import functools
import inspect
import sys
import types
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn

from proofline.experiments.errors.snapshot import (
    _to_cpu_detached_tree,
)
from proofline.experiments.measurement.inspection import _static_dict_items


def _sync_device(dev_obj: torch.device) -> None:
    if dev_obj.type == "cuda":
        torch.cuda.synchronize(dev_obj)
    elif dev_obj.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _call_model_with_example(mod_or_fn: Any, inp_pair: tuple[tuple[Any, ...] | Sequence[Any], dict[str, Any]]) -> Any:
    pos, kw = inp_pair
    return mod_or_fn(*pos, **kw)


def _binding_target(target: Callable[..., object]) -> Callable[..., object]:
    """Retain argument-binding semantics without evaluating PEP 649 annotations.

    Even inspect.signature(..., annotation_format=STRING) can invoke a custom
    resolver. Only a function's code, defaults and bound receiver are needed
    to bind a call. The ephemeral shell is inspected, never invoked.
    """
    if sys.version_info < (3, 14) or inspect.isbuiltin(target):
        return target
    if isinstance(target, types.MethodType):
        return types.MethodType(_binding_target(target.__func__), target.__self__)
    if isinstance(inspect.getattr_static(target, "__signature__", None), inspect.Signature):
        return target
    if isinstance(target, functools.partial):
        return functools.partial(_binding_target(target.func), *target.args, **target.keywords)
    if not isinstance(target, types.FunctionType):
        method: object = getattr(target, "__call__", None)
        if isinstance(method, types.MethodType):
            return _binding_target(method)
        raise TypeError("callable exposes no static binding signature")
    if "__wrapped__" in vars(target):
        wrapped: object = inspect.unwrap(target, stop=lambda fn: hasattr(fn, "__signature__"))
        if callable(wrapped) and wrapped is not target:
            return _binding_target(wrapped)
    if getattr(target, "__annotate__", None) is None:
        return target
    shell: types.FunctionType = types.FunctionType(
        target.__code__, target.__globals__, target.__name__, target.__defaults__, target.__closure__
    )
    shell.__kwdefaults__ = target.__kwdefaults__
    return shell


def _canonicalize_module_inputs(m: nn.Module, args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> tuple[Any, bool]:
    try:
        sig: inspect.Signature = inspect.signature(_binding_target(m.forward))
        var_pos_names = {p.name for p in sig.parameters.values() if p.kind == inspect.Parameter.VAR_POSITIONAL}
        var_kw_names = {p.name for p in sig.parameters.values() if p.kind == inspect.Parameter.VAR_KEYWORD}
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        if all(not bound.arguments.get(vn) for vn in var_pos_names) and all(
            not bound.arguments.get(vk) for vk in var_kw_names
        ):
            cleaned = {
                k: v for k, v in bound.arguments.items() if k not in var_pos_names and k not in var_kw_names
            }
            return _to_cpu_detached_tree(cleaned), False
    except Exception:
        pass
    return _to_cpu_detached_tree({"args": args, "kwargs": dict(kwargs)}), True


def _iter_named_modules_static(root: nn.Module) -> list[tuple[str, nn.Module]]:
    """Traverse module hierarchy statically via raw `__dict__['_modules']` (immune to overridden `named_modules()`)."""
    out: list[tuple[str, nn.Module]] = []
    seen_mods: set[int] = set()

    def _walk(cur: nn.Module, prefix: str) -> None:
        cid = id(cur)
        if cid in seen_mods:
            return
        seen_mods.add(cid)
        out.append((prefix, cur))
        try:
            cd = object.__getattribute__(cur, "__dict__")
            sub_map = cd.get("_modules") if isinstance(cd, dict) else None
        except Exception:
            sub_map = None
        if isinstance(sub_map, dict):
            for name, sub in _static_dict_items(sub_map):
                if isinstance(sub, nn.Module):
                    sub_prefix = f"{prefix}.{name}" if prefix else str(name)
                    _walk(sub, sub_prefix)

    _walk(root, "")
    return out


def _run_hooked_capture(
    mod: nn.Module,
    inp: Any,
    *,
    dev_obj: torch.device,
    max_modules: int,
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    handles: list[Any] = []
    idx_box = [0]
    pending_in: dict[tuple[int, bool, str], list[Any]] = {}
    pre_occ_counts: dict[tuple[bool, str], int] = {}

    named_mods = _iter_named_modules_static(mod)
    child_mods = [(nm, sub) for nm, sub in named_mods if nm]
    root_mods = [(nm, sub) for nm, sub in named_mods if not nm]
    if max_modules <= 0:
        ordered_mods: list[tuple[str, nn.Module]] = []
    elif len(child_mods) + len(root_mods) <= max_modules:
        ordered_mods = child_mods + root_mods
    elif max_modules == 1:
        ordered_mods = root_mods[:1] if root_mods else child_mods[:1]
    else:
        root_take = root_mods[:1]
        ordered_mods = child_mods[: max_modules - len(root_take)] + root_take
    hooked_child_count = sum(1 for nm, _ in ordered_mods if nm)
    capture_meta: dict[str, Any] = {
        "total_modules": len(child_mods) + len(root_mods),
        "total_child_modules": len(child_mods),
        "hooked_modules": len(ordered_mods),
        "hooked_child_modules": hooked_child_count,
        "omitted_child_modules": max(0, len(child_mods) - hooked_child_count),
        "truncated": bool((len(child_mods) + len(root_mods)) > len(ordered_mods)),
    }
    try:
        for name, sub in ordered_mods:
            is_root_m = (name == "")
            m_label = "<root>" if is_root_m else name

            def _make_hooks(m_name: str, m_cls: str, m_is_root: bool):
                occ_key = (m_is_root, m_name)

                def _pre_kw(m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    p_occ = pre_occ_counts.get(occ_key, 0)
                    pre_occ_counts[occ_key] = p_occ + 1
                    in_s, in_raw = _canonicalize_module_inputs(m, args, kwargs)
                    pending_in.setdefault((id(m), m_is_root, m_name), []).append(
                        (
                            p_occ,
                            in_s,
                            in_raw,
                            _to_cpu_detached_tree((args, dict(kwargs))),
                            True,
                        )
                    )

                def _pre_legacy(m: nn.Module, args: tuple[Any, ...]) -> None:
                    p_occ = pre_occ_counts.get(occ_key, 0)
                    pre_occ_counts[occ_key] = p_occ + 1
                    in_s, in_raw = _canonicalize_module_inputs(m, args, {})
                    pending_in.setdefault((id(m), m_is_root, m_name), []).append(
                        (
                            p_occ,
                            in_s,
                            in_raw,
                            _to_cpu_detached_tree((args, {})),
                            False,
                        )
                    )

                def _post_kw(m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
                    q = pending_in.get((id(m), m_is_root, m_name))
                    if q:
                        p_occ, in_snap, in_is_raw, raw_in_snap, kw_cap = q.pop()
                    else:
                        p_occ = -1
                        in_snap, in_is_raw = _canonicalize_module_inputs(m, args, kwargs)
                        raw_in_snap = _to_cpu_detached_tree((args, dict(kwargs)))
                        kw_cap = True
                    records.append(
                        {
                            "order": idx_box[0],
                            "pre_occ_idx": p_occ,
                            "path": m_name,
                            "is_root": m_is_root,
                            "module_type": m_cls,
                            "kwargs_captured": bool(kw_cap),
                            "in_is_raw": bool(in_is_raw),
                            "in_cpu": in_snap,
                            "raw_in_cpu": raw_in_snap,
                            "out_cpu": _to_cpu_detached_tree(output),
                        }
                    )
                    idx_box[0] += 1

                def _post_legacy(m: nn.Module, args: tuple[Any, ...], output: Any) -> None:
                    q = pending_in.get((id(m), m_is_root, m_name))
                    if q:
                        p_occ, in_snap, in_is_raw, raw_in_snap, _ = q.pop()
                    else:
                        p_occ = -1
                        in_snap, in_is_raw = _canonicalize_module_inputs(m, args, {})
                        raw_in_snap = (_to_cpu_detached_tree(args), {})
                    records.append(
                        {
                            "order": idx_box[0],
                            "pre_occ_idx": p_occ,
                            "path": m_name,
                            "is_root": m_is_root,
                            "module_type": m_cls,
                            "kwargs_captured": False,
                            "in_is_raw": bool(in_is_raw),
                            "in_cpu": in_snap,
                            "raw_in_cpu": raw_in_snap,
                            "out_cpu": _to_cpu_detached_tree(output),
                        }
                    )
                    idx_box[0] += 1

                return _pre_kw, _pre_legacy, _post_kw, _post_legacy

            pre_kw, pre_leg, post_kw, post_leg = _make_hooks(m_label, type(sub).__name__, is_root_m)
            try:
                h_pre = sub.register_forward_pre_hook(pre_kw, with_kwargs=True)
                try:
                    h_post = sub.register_forward_hook(post_kw, with_kwargs=True)
                except TypeError:
                    h_pre.remove()
                    raise
                handles.append(h_pre)
                handles.append(h_post)
            except TypeError:
                handles.append(sub.register_forward_pre_hook(pre_leg))
                handles.append(sub.register_forward_hook(post_leg))

        with torch.no_grad():
            out = _call_model_with_example(mod, inp)
        _sync_device(dev_obj)
        return _to_cpu_detached_tree(out), records, capture_meta
    finally:
        for h in handles:
            h.remove()


_NO_REF_ACT = object()
