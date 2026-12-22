"""Clone and cast modules without crossing target or caller state boundaries."""

from __future__ import annotations

import collections
import copy
import functools
import sys
import types
from typing import Any

import torch
import torch.nn as nn

from proofline.experiments.measurement.aliases import (
    _collect_module_alias_topology,
    _has_dangling_tensor_alias,
)
from proofline.experiments.measurement.code_inspection import (
    _class_has_unisolated_state,
    _has_any_unisolated_reachable_class_state,
)
from proofline.experiments.measurement.copy_policy import (
    _EXACT_SAFE_COPY_TYPES,
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
    _HOOK_DICT_ATTRS,
    _clone_ndarray_preserve_layout,
    _has_global_nn_module_hooks,
    _is_exact_immutable_scalar,
    _is_safe_unbound_builtin,
    _is_strictly_immutable,
    _is_trusted_immutable_type,
    _is_trusted_module_obj,
    _np_dtype_has_unsafe_metadata,
)
from proofline.experiments.measurement.inputs import (
    _check_no_cycles_and_collect_storage_dtypes,
    _clone_tensor_preserve_storage,
    _collect_storage_view_counts,
)
from proofline.experiments.measurement.inspection import (
    _NN_INTERNAL_DICT_KEYS,
    _iter_instance_attr_items,
    _static_dict_items,
    _static_instance_dict,
    _static_module_registry,
    _static_named_modules,
    _static_seq_iter,
)
from proofline.experiments.measurement.reachability import (
    _collect_all_reachable_modules,
    _collect_all_reachable_ndarrays,
    _collect_all_reachable_tensors,
)
from proofline.experiments.measurement.storage import (
    _device_matches_target,
    _has_overlapping_distinct_storages,
    _storage_identity_key,
    _tensor_or_base_has_grad,
)
from proofline.experiments.measurement.type_inspection import (
    _class_has_custom_copy_hooks,
    _collect_module_slot_state,
    _collect_orig_mutable_ids,
    _has_custom_copy_protocol,
    _has_custom_metaclass_getattribute,
    _safe_type_mro,
)


def _cast_module_preserve_complex(
    mod: nn.Module, dev: torch.device, target_dt: torch.dtype
) -> tuple[nn.Module, bool]:
    """Move module to `dev` preserving shared parameter/buffer/non-registered-attr object & storage aliases, casting direct tensor attrs, and rejecting any uncastable or dangling reachable tensor."""
    c_dt = torch.complex128 if target_dt == torch.float64 else torch.complex64
    pre_topology = _collect_module_alias_topology(mod)

    # Collect storage dtype & view-count maps across ALL reachable tensors so multi-dtype & sibling views preserve shared `_version`/`_base`
    all_reachable = _collect_all_reachable_tensors(mod)
    if any(_tensor_or_base_has_grad(t_r) for t_r in all_reachable):
        return mod, False
    st_dtypes = _check_no_cycles_and_collect_storage_dtypes(all_reachable)
    st_counts = _collect_storage_view_counts(all_reachable)
    replaced_ids: set[int] = set()
    replaced_st_keys: set[tuple[Any, ...]] = set()

    def _mark_replaced(t_old: torch.Tensor) -> None:
        replaced_ids.add(id(t_old))
        st_k = _storage_identity_key(t_old)
        if st_k is not None:
            replaced_st_keys.add(st_k)

    param_memo: dict[int, nn.Parameter] = {}
    buf_memo: dict[int, torch.Tensor] = {}
    extra_memo: dict[int, torch.Tensor] = {}
    st_memo: dict[tuple[Any, ...], Any] = {}
    base_clone_memo: dict[int, torch.Tensor] = {}

    def _target_dt_for(t: torch.Tensor) -> torch.dtype:
        if t.is_complex():
            return c_dt
        if t.is_floating_point():
            return target_dt
        return t.dtype

    all_mods_for_cast = _collect_all_reachable_modules(mod)
    seen_mods: set[int] = set()
    for subm in all_mods_for_cast:
        if id(subm) in seen_mods:
            continue
        seen_mods.add(id(subm))
        p_reg = _static_module_registry(subm, "_parameters")
        for k, p in list(_static_dict_items(p_reg)):
            if p is None:
                continue
            _mark_replaced(p)
            pid = id(p)
            if pid in param_memo:
                p_reg[k] = param_memo[pid]
                continue
            new_p = _clone_tensor_preserve_storage(
                p, dev, _target_dt_for(p), st_memo, st_dtypes, st_counts, base_clone_memo
            )
            if type(new_p) is not nn.Parameter:
                new_p = nn.Parameter(new_p, requires_grad=p.requires_grad)
            param_memo[pid] = new_p
            p_reg[k] = new_p
        b_reg = _static_module_registry(subm, "_buffers")
        for k, b in list(_static_dict_items(b_reg)):
            if b is None:
                continue
            _mark_replaced(b)
            bid = id(b)
            if bid in buf_memo:
                b_reg[k] = buf_memo[bid]
                continue
            t_cast = _clone_tensor_preserve_storage(
                b, dev, _target_dt_for(b), st_memo, st_dtypes, st_counts, base_clone_memo
            )
            buf_memo[bid] = t_cast
            b_reg[k] = t_cast

    # Also cast direct non-registered tensor attributes in `__dict__` and writable `MemberDescriptorType` slots
    seen_mods_extra: set[int] = set()
    for subm in all_mods_for_cast:
        if id(subm) in seen_mods_extra:
            continue
        seen_mods_extra.add(id(subm))
        d = _static_instance_dict(subm)
        if isinstance(d, dict):
            for k, av in list(_static_dict_items(d)):
                if k in _NN_INTERNAL_DICT_KEYS or not torch.is_tensor(av):
                    continue
                aid = id(av)
                if aid in param_memo:
                    d[k] = param_memo[aid]
                elif aid in buf_memo:
                    d[k] = buf_memo[aid]
                elif aid in extra_memo:
                    d[k] = extra_memo[aid]
                else:
                    _mark_replaced(av)
                    t_cast = _clone_tensor_preserve_storage(
                        av, dev, _target_dt_for(av), st_memo, st_dtypes, st_counts, base_clone_memo
                    )
                    extra_memo[aid] = t_cast
                    d[k] = t_cast
        seen_slot_descs: set[int] = set()
        for cls in type(subm).__mro__:
            if cls is object:
                continue
            for attr_name, desc in cls.__dict__.items():
                if not isinstance(desc, types.MemberDescriptorType) or id(desc) in seen_slot_descs:
                    continue
                seen_slot_descs.add(id(desc))
                if attr_name in ("__dict__", "__weakref__") or attr_name in _NN_INTERNAL_DICT_KEYS:
                    continue
                try:
                    av = desc.__get__(subm, type(subm))
                except AttributeError:
                    continue
                if not torch.is_tensor(av):
                    continue
                aid = id(av)
                if aid in param_memo:
                    new_t: torch.Tensor = param_memo[aid]
                elif aid in buf_memo:
                    new_t = buf_memo[aid]
                elif aid in extra_memo:
                    new_t = extra_memo[aid]
                else:
                    _mark_replaced(av)
                    new_t = _clone_tensor_preserve_storage(
                        av, dev, _target_dt_for(av), st_memo, st_dtypes, st_counts, base_clone_memo
                    )
                    extra_memo[aid] = new_t
                try:
                    desc.__set__(subm, new_t)
                except Exception:
                    return mod, False

    post_topology = _collect_module_alias_topology(mod)
    if pre_topology != post_topology:
        return mod, False
    # Reject dangling non-registered attribute aliases (e.g., `self.cache = [self.weight]`) left pointing at pre-cast tensors.
    for subm in all_mods_for_cast:
        for _, av in _iter_instance_attr_items(subm, skip_nn_internal=True):
            if _has_dangling_tensor_alias(av, replaced_ids, replaced_st_keys):
                return mod, False
    # Verify EVERY reachable tensor (registered + arbitrarily nested non-registered) matches target device & precision.
    for t_post in _collect_all_reachable_tensors(mod):
        if not _device_matches_target(str(t_post.device), dev):
            return mod, False
        if t_post.is_floating_point() and t_post.dtype != target_dt:
            return mod, False
        if t_post.is_complex() and t_post.dtype != c_dt:
            return mod, False
    return mod, True


def _attr_has_unisolated_state(
    val: Any,
    orig_mutable_ids: set[int],
    orig_st_keys: set[tuple[Any, ...]] | None = None,
    _seen: set[int] | None = None,
) -> bool:
    seen = _seen if _seen is not None else set()
    oid = id(val)
    if oid in seen:
        return False
    seen.add(oid)
    if _is_exact_immutable_scalar(val):
        return False
    if isinstance(val, types.ModuleType):
        return not _is_trusted_module_obj(val)
    if isinstance(val, type):
        return not _is_trusted_immutable_type(val)
    if isinstance(val, (types.BuiltinFunctionType, types.BuiltinMethodType)):
        if _is_safe_unbound_builtin(val):
            return False
        b_self = getattr(val, "__self__", None)
        if b_self is None:
            return False
        if id(b_self) in orig_mutable_ids or not _is_strictly_immutable(b_self):
            return True
        return _attr_has_unisolated_state(b_self, orig_mutable_ids, orig_st_keys, seen)
    if isinstance(val, types.FunctionType):
        if val.__closure__ is not None:
            return True
        if not str(getattr(val, "__module__", "")).startswith("torch."):
            return True
        return False
    if isinstance(val, (types.MethodType, functools.partial)):
        return True
    np_mod_a = sys.modules.get("numpy")
    if np_mod_a is not None and isinstance(val, (np_mod_a.ndarray, np_mod_a.generic)):
        if _np_dtype_has_unsafe_metadata(val.dtype):
            return True
        if isinstance(val, np_mod_a.ndarray):
            cur_nb = getattr(val, "base", None)
            seen_nb_a: set[int] = {oid}
            while cur_nb is not None and id(cur_nb) not in seen_nb_a:
                if id(cur_nb) in orig_mutable_ids:
                    return True
                seen_nb_a.add(id(cur_nb))
                cur_nb = getattr(cur_nb, "base", None)
    if torch.is_tensor(val):
        if type(val) not in (torch.Tensor, nn.Parameter):
            return True
        if oid in orig_mutable_ids:
            return True
        if orig_st_keys:
            st_k = _storage_identity_key(val)
            if st_k is not None and st_k in orig_st_keys:
                return True
        return False
    if isinstance(val, (tuple, frozenset)):
        if any(_attr_has_unisolated_state(v, orig_mutable_ids, orig_st_keys, seen) for v in _static_seq_iter(val)):
            return True
        if type(val) not in (tuple, frozenset):
            if oid in orig_mutable_ids:
                return True
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                if _attr_has_unisolated_state(av, orig_mutable_ids, orig_st_keys, seen):
                    return True
        return False
    if oid in orig_mutable_ids:
        return True
    if isinstance(val, (list, set, collections.deque)):
        if any(_attr_has_unisolated_state(v, orig_mutable_ids, orig_st_keys, seen) for v in _static_seq_iter(val)):
            return True
        if type(val) not in _EXACT_STD_SEQ_CONTAINERS:
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                if _attr_has_unisolated_state(av, orig_mutable_ids, orig_st_keys, seen):
                    return True
        return False
    if isinstance(val, dict):
        if isinstance(val, collections.defaultdict) and val.default_factory is not None:
            if _attr_has_unisolated_state(val.default_factory, orig_mutable_ids, orig_st_keys, seen):
                return True
        if any(
            _attr_has_unisolated_state(k, orig_mutable_ids, orig_st_keys, seen)
            or _attr_has_unisolated_state(v, orig_mutable_ids, orig_st_keys, seen)
            for k, v in _static_dict_items(val)
        ):
            return True
        if type(val) not in _EXACT_STD_DICT_CONTAINERS:
            for _, av in _iter_instance_attr_items(val, skip_nn_internal=False):
                if _attr_has_unisolated_state(av, orig_mutable_ids, orig_st_keys, seen):
                    return True
        return False
    if isinstance(val, nn.Module):
        if _class_has_unisolated_state(type(val)):
            return True
        for h_attr in _HOOK_DICT_ATTRS:
            h_map = _static_module_registry(val, h_attr)
            if isinstance(h_map, dict) and len(h_map) > 0:
                return True
    else:
        val_cls = type(val)
        if not _is_trusted_immutable_type(val_cls) and val_cls not in _EXACT_SAFE_COPY_TYPES:
            if _class_has_unisolated_state(val_cls):
                return True
    # Recursively audit custom objects (`__dict__` + all `__slots__` including private/shadowed) so wrappers cannot hide shared internals.
    for _, av in _iter_instance_attr_items(val, skip_nn_internal=isinstance(val, nn.Module)):
        if _attr_has_unisolated_state(av, orig_mutable_ids, orig_st_keys, seen):
            return True
    return False


def _collect_live_tensor_identities(
    obj: Any, _seen: set[int] | None = None
) -> tuple[set[int], set[tuple[Any, ...]]]:
    """Collect `(tensor_ids, storage_keys)` reachable from a module, callable (including defaults & bound self), or input graph."""
    t_ids: set[int] = set()
    st_keys: set[tuple[Any, ...]] = set()
    for t in _collect_all_reachable_tensors(obj, _seen):
        t_ids.add(id(t))
        st_k = _storage_identity_key(t)
        if st_k is not None:
            st_keys.add(st_k)
    return t_ids, st_keys


def _verify_module_clone_disjoint(orig: nn.Module, clone: nn.Module) -> bool:
    """Phase A pre-mutation gate: strictly verify deepcopy produced disjoint submodules (registered + unregistered), reachable tensors, storages, and NumPy ndarrays/roots."""
    if clone is orig:
        return False
    orig_subs = _collect_all_reachable_modules(orig)
    clone_subs = _collect_all_reachable_modules(clone)
    if len(orig_subs) != len(clone_subs):
        return False
    orig_sub_ids = {id(s) for s in orig_subs}
    clone_sub_ids = {id(s) for s in clone_subs}
    if not orig_sub_ids.isdisjoint(clone_sub_ids):
        return False
    orig_t_ids, orig_st_keys = _collect_live_tensor_identities(orig)
    clone_t_ids, clone_st_keys = _collect_live_tensor_identities(clone)
    if not orig_t_ids.isdisjoint(clone_t_ids):
        return False
    if not orig_st_keys.isdisjoint(clone_st_keys):
        return False
    orig_nds = _collect_all_reachable_ndarrays(orig)
    clone_nds = _collect_all_reachable_ndarrays(clone)
    if len(orig_nds) != len(clone_nds):
        return False
    if orig_nds:

        def _np_ids_and_roots(nds: list[Any]) -> set[int]:
            r_ids: set[int] = set()
            for nd_i in nds:
                r_ids.add(id(nd_i))
                cur = getattr(nd_i, "base", None)
                seen_c: set[int] = {id(nd_i)}
                while cur is not None and id(cur) not in seen_c:
                    seen_c.add(id(cur))
                    r_ids.add(id(cur))
                    cur = getattr(cur, "base", None)
            return r_ids

        if not _np_ids_and_roots(orig_nds).isdisjoint(_np_ids_and_roots(clone_nds)):
            return False
        if _has_overlapping_distinct_storages([], [], ndarrays_a=orig_nds, ndarrays_b=clone_nds):
            return False
    return True


def _verify_module_clone_isolation(orig: nn.Module, clone: nn.Module) -> bool:
    """Mechanically verify deepcopy/post-transition module clone is strongly isolated across ALL reachable modules."""
    if _has_global_nn_module_hooks():
        return False
    if not _verify_module_clone_disjoint(orig, clone):
        return False
    orig_subs = _collect_all_reachable_modules(orig)
    clone_subs = _collect_all_reachable_modules(clone)
    for s in orig_subs:
        if _class_has_custom_copy_hooks(type(s), is_nn_module=True):
            return False
        if _class_has_unisolated_state(type(s), is_root_module=(s is orig)):
            return False
    for s in clone_subs:
        if _class_has_custom_copy_hooks(type(s), is_nn_module=True):
            return False
        if _class_has_unisolated_state(type(s), is_root_module=(s is clone)):
            return False
        for h_attr in _HOOK_DICT_ATTRS:
            h_map = _static_module_registry(s, h_attr)
            if isinstance(h_map, dict) and len(h_map) > 0:
                return False
    orig_mut_ids: set[int] = set()
    orig_st_keys: set[tuple[Any, ...]] = set()
    for s in orig_subs:
        for _, v in _iter_instance_attr_items(s, skip_nn_internal=True):
            _collect_orig_mutable_ids(v, orig_mut_ids, orig_st_keys)
    for s in clone_subs:
        for _, v in _iter_instance_attr_items(s, skip_nn_internal=True):
            if _attr_has_unisolated_state(v, orig_mut_ids, orig_st_keys):
                return False
    return True


def _prepare_isolated_target(
    obj: Any,
    dev: torch.device,
    target_dt: torch.dtype,
    eval_mode: bool,
    *,
    allow_unisolated_module: bool = False,
) -> tuple[Any, str]:
    """Return `(prepared_target, isolation_status)`. Refuses BEFORE mutating original `nn.Module` AND re-verifies full isolation AFTER custom `train()` and `_cast_module_preserve_complex`."""
    if any(b is nn.Module for b in _safe_type_mro(type(obj))):
        # Refuse custom metaclass __getattribute__ statically BEFORE any attribute/MRO/copy-protocol traversal.
        if _has_custom_metaclass_getattribute(type(obj)):
            return None, "UNISOLATED_REFUSED_MUTATION"
        # Pre-deepcopy checks: custom copy protocols, global hooks, overlapping external storages, and mutable class/closure state across ALL reachable modules.
        if _has_custom_copy_protocol(obj):
            return None, "UNISOLATED_REFUSED_MUTATION"
        if _has_overlapping_distinct_storages(
            _collect_all_reachable_tensors(obj),
            ndarrays_a=_collect_all_reachable_ndarrays(obj),
        ):
            return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
        orig_all_mods = _collect_all_reachable_modules(obj)
        if not allow_unisolated_module:
            if _has_global_nn_module_hooks():
                return None, "UNISOLATED_REFUSED_MUTATION"
            if any(
                _class_has_unisolated_state(type(s), is_root_module=(s is obj)) for s in orig_all_mods
            ) or _has_any_unisolated_reachable_class_state(obj, is_root_module=True):
                return None, "UNISOLATED_REFUSED_MUTATION"
            # Refuse strong isolation when a user module stores a live Python module object (e.g. `self.t = torch`) in instance state (writable namespace bypass).
            for s in orig_all_mods:
                if not str(getattr(type(s), "__module__", "") or "").startswith("torch.nn."):
                    for _, av_s in _iter_instance_attr_items(s, skip_nn_internal=True):
                        if isinstance(av_s, types.ModuleType):
                            return None, "UNISOLATED_REFUSED_MUTATION"
            for s in orig_all_mods:
                for h_attr in _HOOK_DICT_ATTRS:
                    h_map = _static_module_registry(s, h_attr)
                    if isinstance(h_map, dict) and len(h_map) > 0:
                        return None, "UNISOLATED_REFUSED_MUTATION"
        if any(_tensor_or_base_has_grad(t_r) for t_r in _collect_all_reachable_tensors(obj)):
            return None, "UNISOLATED_REFUSED_MUTATION"
        orig_topology = _collect_module_alias_topology(obj)
        orig_slot_state = _collect_module_slot_state(obj)
        dc_memo_mod: dict[int, Any] = {}
        np_mod_pre = sys.modules.get("numpy")
        if np_mod_pre is not None:
            nd_base_memo_m: dict[int, Any] = {}
            ro_roots_m: list[Any] = []
            try:
                for _nd in _collect_all_reachable_ndarrays(obj):
                    _nid = id(_nd)
                    if _np_dtype_has_unsafe_metadata(_nd.dtype):
                        return None, "UNISOLATED_REFUSED_MUTATION"
                    if type(_nd) is np_mod_pre.ndarray and (not _nd.dtype.hasobject) and _nid not in dc_memo_mod:
                        dc_memo_mod[_nid] = _clone_ndarray_preserve_layout(
                            _nd, _base_memo=nd_base_memo_m, _ro_roots_out=ro_roots_m
                        )
                for _rr in ro_roots_m:
                    if _rr.flags.writeable:
                        _rr.setflags(write=False)
            except ValueError:
                return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
        try:
            m = copy.deepcopy(obj, memo=dc_memo_mod)
        except Exception:
            return None, "UNISOLATED_REFUSED_MUTATION"
        if not _verify_module_clone_disjoint(obj, m):
            return None, "UNISOLATED_REFUSED_MUTATION"
        # Verify deepcopy preserved full tensor alias topology AND primitive/non-internal `__slots__`
        if _collect_module_alias_topology(m) != orig_topology or _collect_module_slot_state(m) != orig_slot_state:
            return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
        strong_iso_pre = _verify_module_clone_isolation(obj, m)
        if not strong_iso_pre and not allow_unisolated_module:
            return None, "UNISOLATED_REFUSED_MUTATION"
        # Deduplicated DAG mode switching: set `.training` directly on standard `nn.Module.train` containers and call overridden `.train()` AT MOST ONCE per shared module across ALL overriding parents.
        target_train_mode = not eval_mode
        all_m_clone = _collect_all_reachable_modules(m)
        overriding_mods = [sub_m for sub_m in all_m_clone if type(sub_m).train is not nn.Module.train]
        # Order maximal overriding ancestors first so `Root(s=Shared, a=A(Shared))` runs `A.train()` once without false collision,
        # while multi-parent sharing `Root(a=A(Shared), b=B(Shared))` is caught BEFORE invoking `B.train()`, AND overriding ancestors observe intact descendant `.training` flags.
        strict_overriding_descs: set[int] = set()
        for ov_m in overriding_mods:
            ov_id = id(ov_m)
            for _, d_m in _static_named_modules(ov_m, remove_duplicate=True):
                if id(d_m) != ov_id:
                    strict_overriding_descs.add(id(d_m))
        ordered_overriding = [ov_m for ov_m in overriding_mods if id(ov_m) not in strict_overriding_descs] + [
            ov_m for ov_m in overriding_mods if id(ov_m) in strict_overriding_descs
        ]
        covered_train_ids: set[int] = set()
        for sub_m in ordered_overriding:
            if id(sub_m) in covered_train_ids:
                continue
            # Exact O(V + E) multi-walk check: refuse diamond DAG / cycle reaching ANY overriding descendant OR overlap with already-covered overriding submodule.
            sub_nodes: dict[int, nn.Module] = {
                id(d_m): d_m for _, d_m in _static_named_modules(sub_m, remove_duplicate=True)
            }
            indeg_sub: dict[int, int] = {nid: 0 for nid in sub_nodes}
            adj_sub: dict[int, list[int]] = {}
            for nid, d_m in sub_nodes.items():
                if type(d_m).train is not nn.Module.train and nid in covered_train_ids:
                    return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
                ch_ids: list[int] = []
                for _, c_m in _static_dict_items(_static_module_registry(d_m, "_modules")):
                    if isinstance(c_m, nn.Module):
                        cid = id(c_m)
                        if cid in sub_nodes:
                            ch_ids.append(cid)
                            indeg_sub[cid] += 1
                adj_sub[nid] = ch_ids
            root_sid = id(sub_m)
            multi_stack = [nid for nid, deg in indeg_sub.items() if deg >= 2 or (nid == root_sid and deg >= 1)]
            multi_seen: set[int] = set(multi_stack)
            while multi_stack:
                cur_id = multi_stack.pop()
                if type(sub_nodes[cur_id]).train is not nn.Module.train:
                    return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
                for nxt_id in adj_sub.get(cur_id, ()):
                    if nxt_id not in multi_seen:
                        multi_seen.add(nxt_id)
                        multi_stack.append(nxt_id)
            sub_m.train(target_train_mode)
            for nid in sub_nodes:
                covered_train_ids.add(nid)
        for sub_m in all_m_clone:
            if type(sub_m).train is nn.Module.train and id(sub_m) not in covered_train_ids:
                sub_m.training = target_train_mode
        if any(bool(getattr(sub_m, "training", None)) is not target_train_mode for sub_m in all_m_clone):
            return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
        if _collect_module_alias_topology(m) != orig_topology:
            return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
        m, cast_ok = _cast_module_preserve_complex(m, dev, target_dt)
        if (not cast_ok) or (_collect_module_alias_topology(m) != orig_topology):
            return None, "UNISOLATED_CAST_ALIAS_BROKEN"
        if _has_overlapping_distinct_storages(
            _collect_all_reachable_tensors(m),
            ndarrays_a=_collect_all_reachable_ndarrays(m),
        ):
            return None, "UNISOLATED_CLONE_TOPOLOGY_BROKEN"
        # Re-verify FULL isolation AFTER custom `train()` AND cast so dynamically registered hooks, shared state, or callables NEVER inherit stale `ISOLATED_CLONE`!
        strong_iso_post = (
            _verify_module_clone_isolation(obj, m)
            and (not _has_custom_copy_protocol(m))
            and (not _has_any_unisolated_reachable_class_state(m, is_root_module=True))
        )
        strong_iso = bool(strong_iso_pre and strong_iso_post)
        if not strong_iso and not allow_unisolated_module:
            return None, "UNISOLATED_REFUSED_MUTATION"
        return m, ("ISOLATED_CLONE" if strong_iso else "UNISOLATED_CALLABLE")
    return obj, "UNISOLATED_CALLABLE"
