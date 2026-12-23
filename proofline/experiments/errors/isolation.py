"""Isolated invocation targets preserving nested callables and aliases."""

from __future__ import annotations

import collections
import copy
import functools
import math
import operator
import sys
import types
from typing import Any, Callable, Protocol, cast

import torch
import torch.nn as nn

from proofline.experiments.errors.arrays import (
    _CAST_FAILED,
    _clone_ndarray_preserve_storage,
    _np_byte_bounds,
    _numpy_root_base,
)
from proofline.experiments.errors.callables import (
    _UNSAFE_DYNAMIC_ESCAPE_OBJS,
    _collect_stateful_ids,
    _fn_bytecode_unisolated,
    _has_custom_getattribute,
    _is_safe_immutable_identity,
    _is_safe_type_hint_annotation,
)
from proofline.experiments.errors.inspection import (
    _PRIMITIVE_IMM_TYPES,
    _is_module_target,
    _is_obj_in,
    _iter_slot_values,
    _module_tree_has_custom_metaclass_getattribute,
    _safe_cls_dict,
    _safe_mro,
    _safe_type_name,
    _type_is_any,
)
from proofline.experiments.measurement.annotations import function_annotations
from proofline.experiments.measurement.code_inspection import (
    _class_has_unisolated_state,
    _has_any_unisolated_reachable_class_state,
)
from proofline.experiments.measurement.copy_policy import _is_strictly_immutable
from proofline.experiments.measurement.inputs import _clone_tensor_preserve_storage
from proofline.experiments.measurement.inspection import (
    _static_dict_items,
    _static_len,
    _static_seq_iter,
)
from proofline.experiments.measurement.isolate import _prepare_isolated_target
from proofline.experiments.measurement.reachability import (
    _collect_all_reachable_tensors,
)
from proofline.experiments.measurement.storage import _storage_identity_key
from proofline.experiments.measurement.type_inspection import _has_custom_copy_protocol


class _PartialRestorer(Protocol):
    # functools.partial implements this pickle hook on CPython, but the
    # public type stubs only describe construction and invocation.
    def __setstate__(
        self,
        state: tuple[Callable[..., object], tuple[object, ...], dict[str, object], dict[str, object] | None],
        /,
    ) -> None: ...


class _CycleRef:
    __slots__ = ("target_id",)

    def __init__(self, target_id: int) -> None:
        self.target_id = target_id

_NN_SKIP_ATTRS = frozenset(
    {
        "_parameters",
        "_buffers",
        "_modules",
        "_backward_hooks",
        "_backward_pre_hooks",
        "_forward_hooks",
        "_forward_pre_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_non_persistent_buffers_set",
    }
)


def _clone_callable_isolated(
    fn: nn.Module | Callable[..., Any],
    dev: torch.device,
    target_dt: torch.dtype,
    *,
    eval_mode: bool,
    allow_unisolated_callable: bool = False,
) -> tuple[nn.Module | Callable[..., Any], str]:
    # Delegate nn.Module isolation to bench.py's audited _prepare_isolated_target (handles class state,
    # hooks, properties, overridden train/_apply, plain tensor attrs, alias topology, and disjointness).
    if _is_module_target(fn):
        if _module_tree_has_custom_metaclass_getattribute(fn):
            if not allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate module {_safe_type_name(fn)!r}: "
                    "custom __getattribute__ or custom metaclass __getattribute__"
                )
            return fn, "nn_module_unisolated_shared"
        prep_mod, prep_iso = _prepare_isolated_target(
            fn, dev, target_dt, eval_mode, allow_unisolated_module=allow_unisolated_callable
        )
        if prep_mod is None:
            if not allow_unisolated_callable:
                raise ValueError(f"Cannot safely isolate module {_safe_type_name(fn)!r}: {prep_iso}")
            return fn, "nn_module_unisolated_shared"
        return prep_mod, ("nn_module_isolated_clone" if prep_iso == "ISOLATED_CLONE" else "nn_module_unisolated_shared")

    if not callable(fn):
        raise TypeError(f"Expected nn.Module or callable, got {type(fn).__name__}")
    transaction: _CallableClone = _CallableClone(fn, dev, target_dt, eval_mode, allow_unisolated_callable)
    return transaction.run()


class _CallableClone:
    """One invocation owns all copies and alias relationships, including closure cells.

    Prepare reachable modules first so a reference to a parameter outside its module
    resolves to the same storage. Immutable cycles are patched after all identities
    are known. Patches capture this transaction, so release them on every exit.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        dev: torch.device,
        target_dt: torch.dtype,
        eval_mode: bool,
        allow_unisolated_callable: bool,
    ) -> None:
        self.fn: Callable[..., Any] = fn
        self.dev: torch.device = dev
        self.target_dt: torch.dtype = target_dt
        self.eval_mode: bool = eval_mode
        self.allow_unisolated_callable: bool = allow_unisolated_callable
        self.memo: dict[int, Any] = {}
        self.tensor_cache: dict[int, torch.Tensor] = {}
        self.storage_memo: dict[tuple[Any, ...], Any] = {}
        self.storage_dtypes_seen: dict[tuple[Any, ...], set[torch.dtype]] = {}
        self.base_clone_memo: dict[int, torch.Tensor] = {}
        self.obj_nd_roots: dict[int, int] = {}
        self.adapt_memo: dict[int, Any] = {}
        self.adapt_seen: set[int] = set()
        self.prepared_module_ids: set[int] = set()
        self.ambiguous_set_orig_ids: set[int] = set()
        self.keepalive: list[Any] = []
        self.shared_unisolated: bool = False
        self.active_immutable: set[int] = set()
        self.deferred_patches: list[Callable[[], None]] = []
        self.adapt_active_imm: set[int] = set()
        self.adapt_deferred: list[Callable[[], None]] = []
        self.caller_shared_ids: set[int] = set()
        self.audited_fn_ctx: set[tuple[int, int | None]] = set()

    def run(self) -> tuple[Callable[..., Any], str]:
        fn: Callable[..., Any] = self.fn
        if isinstance(fn, types.FunctionType) and _fn_bytecode_unisolated(fn):
            if not self.allow_unisolated_callable:
                raise ValueError(f"Cannot safely isolate callable {fn!r}: unsafe global/import/attribute mutation")
            return fn, "callable_unisolated_direct"
        try:
            self._preclone_reachable_modules(fn)
            cloned: Callable[..., Any] = self._clone_val(fn)
            for patch in self.deferred_patches:
                patch()
        except Exception as exc:
            if not self.allow_unisolated_callable:
                raise ValueError(f"Cannot safely isolate callable {fn!r}: {exc}") from exc
            return fn, "callable_unisolated_direct"
        finally:
            self.deferred_patches.clear()
            self.adapt_deferred.clear()

        if cloned is not fn:
            return cloned, ("callable_unisolated_direct" if self.shared_unisolated else "callable_isolated_clone")
        if isinstance(fn, types.FunctionType):
            return fn, ("callable_unisolated_direct" if self.shared_unisolated else "callable_direct")
        if isinstance(fn, types.BuiltinFunctionType):
            b_self = getattr(fn, "__self__", None)
            if b_self is None or isinstance(b_self, (types.ModuleType, type)):
                return fn, ("callable_unisolated_direct" if self.shared_unisolated else "callable_direct")
            if not self.allow_unisolated_callable:
                raise ValueError(f"Cannot safely isolate bound builtin method {fn!r} on stateful {type(b_self).__name__}")
            return fn, "callable_unisolated_direct"
        if not self.allow_unisolated_callable:
            raise ValueError(f"Callable {fn!r} returned shared identity after deepcopy; cannot guarantee state isolation")
        return fn, "callable_direct_shared"

    def _register_prepared_module_tensors(self, orig_mod: nn.Module, prep_mod: nn.Module) -> None:
        """Map original module parameters/buffers/attributes (including nested module-owned objects) to their isolated clones so closure-captured aliases stay intact."""
        def _bind_tensor_pair(orig_t: torch.Tensor, cloned_t: torch.Tensor) -> None:
            if not (torch.is_tensor(orig_t) and torch.is_tensor(cloned_t)):
                return
            oid_t = id(orig_t)
            cid_t = id(cloned_t)
            self.keepalive.append(orig_t)
            self.keepalive.append(cloned_t)
            self.tensor_cache[oid_t] = cloned_t
            self.tensor_cache[cid_t] = cloned_t
            self.memo[oid_t] = cloned_t
            self.memo[cid_t] = cloned_t
            if orig_t._base is None:
                self.base_clone_memo[oid_t] = cloned_t
                self.base_clone_memo[cid_t] = cloned_t
            try:
                st_k = _storage_identity_key(orig_t) or ("fallback", oid_t, str(orig_t.device))
                dt_use = self.target_dt if orig_t.is_floating_point() else orig_t.dtype
                c_st = cloned_t.untyped_storage()
                if dt_use == orig_t.dtype:
                    skey = ("raw", st_k, str(self.dev))
                    if skey not in self.storage_memo:
                        self.storage_memo[skey] = torch.empty(0, dtype=torch.uint8, device=cloned_t.device).set_(
                            c_st, 0, (c_st.nbytes(),), (1,)
                        )
                else:
                    ckey = ("cast", st_k, orig_t.dtype, dt_use, str(self.dev))
                    if ckey not in self.storage_memo:
                        eb = max(1, cloned_t.element_size())
                        self.storage_memo[ckey] = torch.empty(0, dtype=dt_use, device=cloned_t.device).set_(
                            c_st, 0, (c_st.nbytes() // eb,), (1,)
                        )
            except Exception:
                pass

        seen_obj_pairs: set[tuple[int, int]] = set()
        seen_mod_pairs: set[tuple[int, int]] = set()
        deferred_set_pairs: list[tuple[Any, Any]] = []

        def _safe_elem_sig(el: Any, depth: int = 0, seen_s: set[int] | None = None) -> Any:
            if depth >= 4:
                return ("<depth>", _safe_type_name(el))
            if el is None or _type_is_any(el, (bool, int, str, bytes)):
                return (type(el).__qualname__, el)
            if type(el) is float:
                return ("float", "nan") if math.isnan(el) else ("float", el, math.copysign(1.0, el))
            if type(el) is complex:
                re_k = "nan" if math.isnan(el.real) else (el.real, math.copysign(1.0, el.real))
                im_k = "nan" if math.isnan(el.imag) else (el.imag, math.copysign(1.0, el.imag))
                return ("complex", re_k, im_k)
            if type(el) is bytearray:
                return ("bytearray", bytes(el[:64]), len(el))
            if torch.is_tensor(el):
                return (
                    "tensor",
                    tuple(el.shape),
                    bool(el.is_floating_point()),
                    str(el.dtype) if not el.is_floating_point() else "fp",
                    str(el.layout),
                )
            if _has_custom_getattribute(el):
                return ("<custom_ga>", _safe_type_name(el))
            ss = seen_s if seen_s is not None else set()
            eid = id(el)
            if eid in ss:
                return ("<cycle>", _safe_type_name(el))
            ss = ss | {eid}
            if isinstance(el, (tuple, list, collections.deque)):
                seq_items = list(_static_seq_iter(el))[:16]
                return (type(el).__qualname__, _static_len(el), tuple(_safe_elem_sig(x, depth + 1, ss) for x in seq_items))
            if isinstance(el, dict):
                dict_items = list(_static_dict_items(el))[:16]
                items_s = sorted(
                    ((_safe_elem_sig(k, depth + 1, ss), _safe_elem_sig(v, depth + 1, ss)) for k, v in dict_items),
                    key=lambda kv: repr(kv[0]),
                )
                return (type(el).__qualname__, _static_len(el), tuple(items_s))
            if isinstance(el, (set, frozenset)):
                return (type(el).__qualname__, _static_len(el))
            parts_s: list[tuple[str, Any]] = []
            try:
                ed = object.__getattribute__(el, "__dict__")
            except AttributeError:
                ed = None
            if isinstance(ed, dict):
                for ek, ev in sorted(
                    _static_dict_items(ed),
                    key=lambda kv: kv[0] if type(kv[0]) is str else f"<key:{_safe_type_name(kv[0])}>",
                ):
                    ek_s = ek if type(ek) is str else f"<key:{_safe_type_name(ek)}>"
                    parts_s.append((ek_s, _safe_elem_sig(ev, depth + 1, ss)))
            for sname, sv in _iter_slot_values(el):
                parts_s.append((str(sname), _safe_elem_sig(sv, depth + 1, ss)))
            return (_safe_type_name(el), tuple(parts_s))

        def _bind_object_pair(o_obj: Any, p_obj: Any) -> None:
            if o_obj is None or p_obj is None:
                return
            if torch.is_tensor(o_obj) and torch.is_tensor(p_obj):
                _bind_tensor_pair(o_obj, p_obj)
                return
            if o_obj is p_obj or type(o_obj) is not type(p_obj):
                return
            if issubclass(type(o_obj), nn.Module):
                _bind_module_tree(o_obj, p_obj)
                return
            if (
                isinstance(
                    o_obj,
                    (
                        bool,
                        int,
                        float,
                        complex,
                        str,
                        bytes,
                        types.ModuleType,
                        type,
                        types.FunctionType,
                        types.BuiltinFunctionType,
                        types.BuiltinMethodType,
                    ),
                )
                or _is_safe_immutable_identity(o_obj)
                or _has_custom_getattribute(o_obj)
                or _has_custom_getattribute(p_obj)
            ):
                return
            pk = (id(o_obj), id(p_obj))
            if pk in seen_obj_pairs:
                return
            seen_obj_pairs.add(pk)
            self.keepalive.append(o_obj)
            self.keepalive.append(p_obj)
            if id(o_obj) not in self.memo:
                self.memo[id(o_obj)] = p_obj
            if type(o_obj) is bytearray:
                return
            np_mod_bp = sys.modules.get("numpy")
            if np_mod_bp is not None and isinstance(o_obj, np_mod_bp.ndarray):
                if type(o_obj) is np_mod_bp.ndarray and (not o_obj.dtype.hasobject):
                    try:
                        root_bp = _numpy_root_base(o_obj, np_mod_bp)
                        p_root_bp = _numpy_root_base(p_obj, np_mod_bp)
                        if root_bp is o_obj and p_root_bp is p_obj:
                            r_lo_bp, r_hi_bp = _np_byte_bounds(np_mod_bp, o_obj)
                            nb_bp = max(0, r_hi_bp - r_lo_bp)
                            if (
                                (o_obj.flags.c_contiguous or o_obj.flags.f_contiguous)
                                and (p_obj.flags.c_contiguous or p_obj.flags.f_contiguous)
                                and int(o_obj.nbytes) == nb_bp
                                and int(p_obj.nbytes) == nb_bp
                            ):
                                bkey_bp = ("np_root", id(o_obj), r_lo_bp, r_hi_bp)
                                if bkey_bp not in self.storage_memo:
                                    p_u8_bp = (
                                        p_obj.reshape(-1).view(np_mod_bp.uint8)
                                        if p_obj.flags.c_contiguous
                                        else p_obj.T.reshape(-1).view(np_mod_bp.uint8)
                                    )
                                    self.storage_memo[bkey_bp] = p_u8_bp
                    except Exception:
                        pass
                return
            if isinstance(o_obj, (list, tuple, collections.deque)):
                if _static_len(o_obj) == _static_len(p_obj):
                    for oc, pc in zip(_static_seq_iter(o_obj), _static_seq_iter(p_obj)):
                        _bind_object_pair(oc, pc)
                if _type_is_any(o_obj, (list, tuple, collections.deque)):
                    return
            if isinstance(o_obj, dict):
                if _static_len(o_obj) == _static_len(p_obj):
                    for (ok_d, ov_d), (pk_d, pv_d) in zip(_static_dict_items(o_obj), _static_dict_items(p_obj)):
                        # Never invoke caller-owned key `__hash__`/`__eq__` via `dict.__contains__(p_obj, ok_d)`;
                        # only hash-lookup strictly immutable keys and bind non-immutable keys positionally in deepcopy order.
                        if _is_strictly_immutable(ok_d) and dict.__contains__(p_obj, ok_d):
                            p_val_hit = dict.__getitem__(p_obj, ok_d)
                            if p_val_hit is pv_d:
                                _bind_object_pair(ok_d, pk_d)
                                _bind_object_pair(ov_d, pv_d)
                            else:
                                _bind_object_pair(ov_d, p_val_hit)
                        else:
                            _bind_object_pair(ok_d, pk_d)
                            _bind_object_pair(ov_d, pv_d)
                if type(o_obj) is dict:
                    return
            if isinstance(o_obj, (set, frozenset)):
                deferred_set_pairs.append((o_obj, p_obj))
                if _type_is_any(o_obj, (set, frozenset)):
                    return
            try:
                od = object.__getattribute__(o_obj, "__dict__")
                pd = object.__getattribute__(p_obj, "__dict__")
            except AttributeError:
                od, pd = None, None
            if isinstance(od, dict) and isinstance(pd, dict):
                if _static_len(od) == _static_len(pd):
                    for (ak, av), (pk_a, pv_a) in zip(_static_dict_items(od), _static_dict_items(pd)):
                        if _is_strictly_immutable(ak) and dict.__contains__(pd, ak):
                            _bind_object_pair(av, dict.__getitem__(pd, ak))
                        elif not _is_strictly_immutable(ak):
                            _bind_object_pair(ak, pk_a)
                            _bind_object_pair(av, pv_a)
                else:
                    for ak, av in _static_dict_items(od):
                        if _is_strictly_immutable(ak) and dict.__contains__(pd, ak):
                            _bind_object_pair(av, dict.__getitem__(pd, ak))
            for cls_mro in _safe_mro(o_obj):
                mro_d = _safe_cls_dict(cls_mro)
                slots = mro_d.get("__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for sname in slots:
                    if sname in ("__dict__", "__weakref__"):
                        continue
                    desc = mro_d.get(sname)
                    if isinstance(desc, types.MemberDescriptorType):
                        try:
                            ov = desc.__get__(o_obj, type(o_obj))
                            pv = desc.__get__(p_obj, type(p_obj))
                        except AttributeError:
                            continue
                        _bind_object_pair(ov, pv)

        def _bind_module_tree(o_root: nn.Module, p_root: nn.Module) -> None:
            # Walk module registries statically via object.__getattribute__(..., "__dict__") so overridable
            # methods (modules()/named_parameters()/named_buffers()) are NEVER invoked on caller-owned modules.
            m_stack: list[tuple[nn.Module, nn.Module]] = [(o_root, p_root)]
            while m_stack:
                om, pm = m_stack.pop()
                mpk = (id(om), id(pm))
                if mpk in seen_mod_pairs:
                    continue
                seen_mod_pairs.add(mpk)
                self.keepalive.append(om)
                self.keepalive.append(pm)
                self.memo[id(om)] = pm
                self.prepared_module_ids.add(id(pm))
                try:
                    om_d = object.__getattribute__(om, "__dict__")
                    pm_d = object.__getattribute__(pm, "__dict__")
                except AttributeError:
                    om_d, pm_d = None, None
                if isinstance(om_d, dict) and isinstance(pm_d, dict):
                    op_reg = dict.get(om_d, "_parameters")
                    pp_reg = dict.get(pm_d, "_parameters")
                    if isinstance(op_reg, dict) and isinstance(pp_reg, dict):
                        for pk, op in _static_dict_items(op_reg):
                            if _is_strictly_immutable(pk) and dict.__contains__(pp_reg, pk):
                                pp_v = dict.__getitem__(pp_reg, pk)
                                if op is not None and pp_v is not None:
                                    _bind_tensor_pair(op, pp_v)
                    ob_reg = dict.get(om_d, "_buffers")
                    pb_reg = dict.get(pm_d, "_buffers")
                    if isinstance(ob_reg, dict) and isinstance(pb_reg, dict):
                        for bk, ob in _static_dict_items(ob_reg):
                            if _is_strictly_immutable(bk) and dict.__contains__(pb_reg, bk):
                                pb_v = dict.__getitem__(pb_reg, bk)
                                if ob is not None and pb_v is not None:
                                    _bind_tensor_pair(ob, pb_v)
                    os_reg = dict.get(om_d, "_modules")
                    ps_reg = dict.get(pm_d, "_modules")
                    if isinstance(os_reg, dict) and isinstance(ps_reg, dict):
                        for mk, osub in _static_dict_items(os_reg):
                            if _is_strictly_immutable(mk) and dict.__contains__(ps_reg, mk):
                                psub = dict.__getitem__(ps_reg, mk)
                                if issubclass(type(osub), nn.Module) and issubclass(type(psub), nn.Module):
                                    m_stack.append((osub, psub))
                    if _static_len(om_d) == _static_len(pm_d):
                        for (ak, av), (pk_m, pv_m) in zip(_static_dict_items(om_d), _static_dict_items(pm_d)):
                            if _is_strictly_immutable(ak):
                                if ak in _NN_SKIP_ATTRS or not dict.__contains__(pm_d, ak):
                                    continue
                                _bind_object_pair(av, dict.__getitem__(pm_d, ak))
                            else:
                                _bind_object_pair(ak, pk_m)
                                _bind_object_pair(av, pv_m)
                    else:
                        for ak, av in _static_dict_items(om_d):
                            if (not _is_strictly_immutable(ak)) or ak in _NN_SKIP_ATTRS or not dict.__contains__(pm_d, ak):
                                continue
                            _bind_object_pair(av, dict.__getitem__(pm_d, ak))
                for cls_mro in _safe_mro(om):
                    mro_d = _safe_cls_dict(cls_mro)
                    slots = mro_d.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for sname in slots:
                        if sname in ("__dict__", "__weakref__") or sname in _NN_SKIP_ATTRS:
                            continue
                        desc = mro_d.get(sname)
                        if isinstance(desc, types.MemberDescriptorType):
                            try:
                                ov = desc.__get__(om, type(om))
                                pv = desc.__get__(pm, type(pm))
                            except AttributeError:
                                continue
                            _bind_object_pair(ov, pv)

        def _mark_ambiguous_subgraph(root_amb: Any) -> None:
            amb_seen: set[int] = set()
            amb_q: list[Any] = [root_amb]
            while amb_q:
                cur_a = amb_q.pop()
                aid = id(cur_a)
                if aid in amb_seen or aid in self.memo:
                    continue
                if _is_strictly_immutable(cur_a):
                    continue
                amb_seen.add(aid)
                self.ambiguous_set_orig_ids.add(aid)
                if torch.is_tensor(cur_a) or isinstance(cur_a, (types.ModuleType, type, types.BuiltinFunctionType)):
                    continue
                if isinstance(cur_a, (tuple, list, set, frozenset, collections.deque)):
                    amb_q.extend(_static_seq_iter(cur_a))
                    if _type_is_any(cur_a, (tuple, list, set, frozenset, collections.deque)):
                        continue
                elif isinstance(cur_a, dict):
                    for ak_a, av_a in _static_dict_items(cur_a):
                        amb_q.append(ak_a)
                        amb_q.append(av_a)
                    if _type_is_any(cur_a, (dict, collections.defaultdict, collections.OrderedDict)):
                        continue
                try:
                    ad_a = object.__getattribute__(cur_a, "__dict__")
                except AttributeError:
                    ad_a = None
                if isinstance(ad_a, dict):
                    amb_q.extend(v_a for _, v_a in _static_dict_items(ad_a))
                amb_q.extend(v for _, v in _iter_slot_values(cur_a))

        _bind_module_tree(orig_mod, prep_mod)
        pending_sets: list[tuple[Any, Any]] = list(deferred_set_pairs)
        deferred_set_pairs.clear()
        while pending_sets:
            progressed = False
            next_pending: list[tuple[Any, Any]] = []
            while pending_sets:
                o_set, p_set = pending_sets.pop(0)
                o_elems = list(_static_seq_iter(o_set))
                p_elems = list(_static_seq_iter(p_set))
                used_p_ids = {id(self.memo[id(oe)]) for oe in o_elems if id(oe) in self.memo}
                rem_o = [oe for oe in o_elems if id(oe) not in self.memo and not _is_strictly_immutable(oe)]
                rem_p = [pe for pe in p_elems if id(pe) not in used_p_ids and not _is_strictly_immutable(pe)]
                if not rem_o:
                    continue
                if not rem_p:
                    next_pending.append((o_set, p_set))
                    continue
                buckets_o: dict[tuple[type, Any], list[Any]] = collections.defaultdict(list)
                buckets_p: dict[tuple[type, Any], list[Any]] = collections.defaultdict(list)
                for oe in rem_o:
                    buckets_o[(type(oe), _safe_elem_sig(oe))].append(oe)
                for pe in rem_p:
                    buckets_p[(type(pe), _safe_elem_sig(pe))].append(pe)
                bound_any = False
                unmatched_o: list[Any] = []
                unmatched_p: list[Any] = []
                for bk, bo in buckets_o.items():
                    bp = buckets_p.get(bk)
                    # Only bind provably unique 1-to-1 buckets; multi-element equal-signature buckets are ambiguous.
                    if bp is not None and len(bo) == 1 and len(bp) == 1:
                        _bind_object_pair(bo[0], bp[0])
                        bound_any = True
                    else:
                        unmatched_o.extend(bo)
                for bk, bp in buckets_p.items():
                    bo = buckets_o.get(bk)
                    if bo is None or not (len(bo) == 1 and len(bp) == 1):
                        unmatched_p.extend(bp)
                if unmatched_o and unmatched_p:
                    by_type_o: dict[type, list[Any]] = collections.defaultdict(list)
                    by_type_p: dict[type, list[Any]] = collections.defaultdict(list)
                    for oe in unmatched_o:
                        by_type_o[type(oe)].append(oe)
                    for pe in unmatched_p:
                        by_type_p[type(pe)].append(pe)
                    for tk, bo in by_type_o.items():
                        bp = by_type_p.get(tk)
                        if bp is not None and len(bo) == 1 and len(bp) == 1:
                            _bind_object_pair(bo[0], bp[0])
                            bound_any = True
                if deferred_set_pairs:
                    pending_sets.extend(deferred_set_pairs)
                    deferred_set_pairs.clear()
                    bound_any = True
                if bound_any:
                    progressed = True
                    if any(id(oe) not in self.memo and not _is_strictly_immutable(oe) for oe in o_elems):
                        next_pending.append((o_set, p_set))
                else:
                    next_pending.append((o_set, p_set))
            if not progressed:
                for o_set, _p_set in next_pending:
                    for oe in _static_seq_iter(o_set):
                        if id(oe) not in self.memo and not _is_strictly_immutable(oe):
                            _mark_ambiguous_subgraph(oe)
                break
            pending_sets = next_pending

    def _preclone_reachable_modules(self, root: Any) -> None:
        """Pre-clone ALL reachable nn.Modules together so cross-module shared Parameters/tensors & closure `(layer, layer.weight)` stay aliased."""
        seen_scan: set[int] = set()
        found_mods: list[nn.Module] = []
        found_mod_ids: set[int] = set()
        q: list[Any] = [root]
        while q:
            cur = q.pop()
            cid = id(cur)
            if cid in seen_scan:
                continue
            seen_scan.add(cid)
            if _has_custom_getattribute(cur):
                continue
            if isinstance(cur, types.ModuleType) or issubclass(type(cur), type):
                continue
            if issubclass(type(cur), nn.Module):
                if cid not in self.memo and cid not in found_mod_ids:
                    found_mod_ids.add(cid)
                    found_mods.append(cur)
                continue
            if isinstance(cur, types.FunctionType):
                for cell in cur.__closure__ or ():
                    try:
                        q.append(cell.cell_contents)
                    except ValueError:
                        pass
                if cur.__defaults__:
                    q.extend(_static_seq_iter(cur.__defaults__))
                if cur.__kwdefaults__:
                    q.extend(v_k for _, v_k in _static_dict_items(cur.__kwdefaults__))
                fn_d = getattr(cur, "__dict__", None)
                if isinstance(fn_d, dict) and fn_d:
                    q.extend(v_f for _, v_f in _static_dict_items(fn_d))
                continue
            if isinstance(cur, types.MethodType):
                q.append(cur.__func__)
                b_s = getattr(cur, "__self__", None)
                if b_s is not None and not issubclass(type(b_s), type):
                    q.append(b_s)
                continue
            if isinstance(cur, functools.partial):
                q.append(cur.func)
                q.extend(_static_seq_iter(cur.args))
                if cur.keywords:
                    q.extend(v_kw for _, v_kw in _static_dict_items(cur.keywords))
                try:
                    p_d = object.__getattribute__(cur, "__dict__")
                except AttributeError:
                    p_d = None
                if isinstance(p_d, dict) and p_d:
                    q.extend(v_p for _, v_p in _static_dict_items(p_d))
                q.extend(v for _, v in _iter_slot_values(cur))
                continue
            if isinstance(cur, (tuple, list, set, frozenset, collections.deque)):
                q.extend(_static_seq_iter(cur))
                if _type_is_any(cur, (tuple, list, set, frozenset, collections.deque)):
                    continue
            elif isinstance(cur, dict):
                if isinstance(cur, collections.defaultdict):
                    try:
                        df_p = object.__getattribute__(cur, "default_factory")
                    except Exception:
                        df_p = None
                    if df_p is not None:
                        q.append(df_p)
                for dk_p, dv_p in _static_dict_items(cur):
                    q.append(dk_p)
                    q.append(dv_p)
                if _type_is_any(cur, (dict, collections.defaultdict, collections.OrderedDict)):
                    continue
            try:
                cd = object.__getattribute__(cur, "__dict__")
            except AttributeError:
                cd = None
            if isinstance(cd, dict):
                q.extend(v_cd for _, v_cd in _static_dict_items(cd))
            q.extend(v for _, v in _iter_slot_values(cur))
        if not found_mods:
            return
        strict_desc: set[int] = set()
        for fm in found_mods:
            fmid = id(fm)
            m_stack = [fm]
            m_seen = {fmid}
            while m_stack:
                mc = m_stack.pop()
                try:
                    mc_d = object.__getattribute__(mc, "__dict__")
                except AttributeError:
                    mc_d = None
                sub_reg = dict.get(mc_d, "_modules") if isinstance(mc_d, dict) else None
                if isinstance(sub_reg, dict):
                    for _, sm in _static_dict_items(sub_reg):
                        if isinstance(sm, nn.Module):
                            smid = id(sm)
                            if smid != fmid:
                                strict_desc.add(smid)
                            if smid not in m_seen:
                                m_seen.add(smid)
                                m_stack.append(sm)
        root_mods = [fm for fm in found_mods if id(fm) not in strict_desc]
        if not root_mods:
            root_mods = [found_mods[0]]
        if len(root_mods) == 1:
            rm = root_mods[0]
            prep_m, prep_iso = _prepare_isolated_target(
                rm, self.dev, self.target_dt, self.eval_mode, allow_unisolated_module=self.allow_unisolated_callable
            )
            if prep_m is None:
                raise ValueError(f"Cannot safely isolate nested module {_safe_type_name(rm)!r}: {prep_iso}")
            if prep_iso != "ISOLATED_CLONE":
                self.shared_unisolated = True
            self._register_prepared_module_tensors(rm, prep_m)
        else:
            bundle = nn.ModuleList(root_mods)
            prep_bundle, prep_iso = _prepare_isolated_target(
                bundle, self.dev, self.target_dt, self.eval_mode, allow_unisolated_module=self.allow_unisolated_callable
            )
            if prep_bundle is None:
                names = [_safe_type_name(rm) for rm in root_mods]
                raise ValueError(f"Cannot safely isolate nested modules {names!r}: {prep_iso}")
            if prep_iso != "ISOLATED_CLONE":
                self.shared_unisolated = True
            for orig_m, prep_m in zip(root_mods, prep_bundle):
                self._register_prepared_module_tensors(orig_m, prep_m)

    def _adapt_tensor(self, t: torch.Tensor) -> torch.Tensor:
        tid = id(t)
        if tid in self.tensor_cache:
            return self.tensor_cache[tid]
        if _has_custom_copy_protocol(t):
            raise ValueError(
                f"Cannot safely isolate tensor of type {_safe_type_name(t)!r}: "
                "custom tensor subclass, custom tensor attributes/slots, or non-None .grad"
            )
        self.keepalive.append(t)
        was_req = bool(t.requires_grad)
        dt_use = self.target_dt if t.is_floating_point() else t.dtype
        st_k_at: tuple[Any, ...] | None = None
        st_ptr_at = 0
        st_nb_at = 0
        cpu_same_dt = (
            self.dev.type == "cpu"
            and dt_use == t.dtype
            and t.device.type == "cpu"
            and t.layout == torch.strided
            and not t.is_quantized
        )
        if cpu_same_dt:
            try:
                st_k_at = _storage_identity_key(t)
                raw_st_at = t.untyped_storage()
                st_ptr_at = int(raw_st_at.data_ptr())
                st_nb_at = int(raw_st_at.nbytes())
                if st_k_at is not None and st_nb_at > 0 and st_ptr_at != 0:
                    c_span_at = self.storage_memo.get(("cpu_span", st_ptr_at, st_nb_at))
                    if c_span_at is not None:
                        self.storage_memo.setdefault(("raw", st_k_at, "cpu"), c_span_at)
            except Exception:
                st_k_at = None
        out = _clone_tensor_preserve_storage(
            t,
            self.dev,
            dt_use,
            self.storage_memo,
            storage_dtypes_seen=self.storage_dtypes_seen,
            base_clone_memo=self.base_clone_memo,
        )
        if cpu_same_dt and st_k_at is not None and st_nb_at > 0 and st_ptr_at != 0:
            c_raw_at = self.storage_memo.get(("raw", st_k_at, "cpu"))
            if c_raw_at is not None:
                self.storage_memo.setdefault(("cpu_span", st_ptr_at, st_nb_at), c_raw_at)
        if (not self.eval_mode) and was_req and out.is_floating_point():
            out.requires_grad_(True)
        self.tensor_cache[tid] = out
        self.tensor_cache[id(out)] = out
        self.memo[tid] = out
        self.memo[id(out)] = out
        return out

    def _adapt_ndarray(self, arr: Any) -> Any:
        np_mod_an = sys.modules.get("numpy")
        aid = id(arr)
        if aid in self.memo:
            return self.memo[aid]
        self.keepalive.append(arr)
        has_unsafe_nd = _has_custom_copy_protocol(arr) or _has_any_unisolated_reachable_class_state(arr)
        is_exact_nd = np_mod_an is not None and type(arr) is np_mod_an.ndarray
        if has_unsafe_nd or not is_exact_nd:
            if not self.allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate NumPy array of type {_safe_type_name(arr)!r}: "
                    "custom ndarray subclass, unsafe dtype metadata, or custom copy protocol"
                )
            self.shared_unisolated = True
            if has_unsafe_nd or not is_exact_nd:
                self.memo[aid] = arr
                return arr
        assert np_mod_an is not None
        if arr.dtype.hasobject:
            root_o = _numpy_root_base(arr, np_mod_an)
            rid_o = id(root_o)
            if rid_o in self.obj_nd_roots and self.obj_nd_roots[rid_o] != aid:
                if not self.allow_unisolated_callable:
                    raise ValueError(
                        "Cannot safely isolate aliased object-dtype NumPy views while preserving shared storage"
                    )
                self.shared_unisolated = True
            else:
                self.obj_nd_roots.setdefault(rid_o, aid)
            out_o = np_mod_an.empty(arr.shape, dtype=arr.dtype)
            self.memo[aid] = out_o
            self.memo[id(out_o)] = out_o
            self.keepalive.append(out_o)
            for ix_o in np_mod_an.ndindex(arr.shape):
                cv_o = self._clone_val(arr[ix_o])
                out_o[ix_o] = cv_o
                if isinstance(cv_o, _CycleRef):
                    self.deferred_patches.append(
                        lambda tgt=out_o, pos=ix_o, tid=cv_o.target_id: tgt.__setitem__(pos, self.memo[tid])
                    )
            if not arr.flags.writeable:
                out_o.flags.writeable = False
            return out_o
        out_nd = _clone_ndarray_preserve_storage(
            arr,
            np_mod_an,
            self.storage_memo,
            keepalive=self.keepalive,
            fail_on_unpreservable=not self.allow_unisolated_callable,
        )
        if out_nd is _CAST_FAILED:
            if not self.allow_unisolated_callable:
                raise ValueError(
                    "Cannot safely isolate NumPy array view while preserving shared storage topology"
                )
            self.shared_unisolated = True
            out_nd = arr.copy()
            if not arr.flags.writeable:
                out_nd.flags.writeable = False
        self.memo[aid] = out_nd
        self.memo[id(out_nd)] = out_nd
        self.keepalive.append(out_nd)
        return out_nd

    def _adapt_np_void(self, nv: Any) -> Any:
        np_mod_nv = sys.modules.get("numpy")
        nid = id(nv)
        if nid in self.memo:
            return self.memo[nid]
        self.keepalive.append(nv)
        has_unsafe_nv = _has_custom_copy_protocol(nv) or _has_any_unisolated_reachable_class_state(nv)
        if has_unsafe_nv or np_mod_nv is None or type(nv) is not np_mod_nv.void:
            if not self.allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate NumPy void scalar of type {_safe_type_name(nv)!r}: "
                    "custom void subclass, unsafe dtype metadata, or custom copy protocol"
                )
            self.shared_unisolated = True
            self.memo[nid] = nv
            return nv
        if nv.dtype.names and nv.dtype.hasobject:
            arr0_nv = np_mod_nv.empty((), dtype=nv.dtype)
            out_nv = arr0_nv[()]
            self.memo[nid] = out_nv
            self.memo[id(out_nv)] = out_nv
            self.keepalive.append(out_nv)
            for fn_nv in nv.dtype.names:
                cv_nv = self._clone_val(nv[fn_nv])
                if isinstance(cv_nv, _CycleRef):
                    self.deferred_patches.append(
                        lambda tgt=out_nv, fk=fn_nv, tid=cv_nv.target_id: tgt.__setitem__(fk, self.memo[tid])
                    )
                else:
                    out_nv[fn_nv] = cv_nv
            return out_nv
        if int(nv.dtype.itemsize) > 0:
            out_nv = np_mod_nv.frombuffer(bytes(nv), dtype=np_mod_nv.uint8).copy().view(nv.dtype)[0]
        else:
            out_nv = nv.copy()
        self.memo[nid] = out_nv
        self.memo[id(out_nv)] = out_nv
        self.keepalive.append(out_nv)
        return out_nv

    def _preclone_reachable_ndarrays_and_tensors(self, root_obj: Any) -> None:
        """Pre-clone reachable NumPy ndarrays and plain torch.Tensors into `memo` before `copy.deepcopy(v, memo)` so shared-storage views inside custom objects/container subclasses stay aliased."""
        np_mod_pr = sys.modules.get("numpy")
        seen_pr: set[int] = set()
        stack_pr: list[Any] = [root_obj]
        while stack_pr:
            cur_p = stack_pr.pop()
            cid_p = id(cur_p)
            if cid_p in seen_pr or cid_p in self.memo:
                continue
            seen_pr.add(cid_p)
            if _has_custom_getattribute(cur_p):
                continue
            if _type_is_any(cur_p, _PRIMITIVE_IMM_TYPES) or isinstance(
                cur_p, (types.ModuleType, type, types.BuiltinFunctionType, nn.Module)
            ):
                continue
            if torch.is_tensor(cur_p):
                if (type(cur_p) is torch.Tensor or type(cur_p) is nn.Parameter) and not _has_custom_copy_protocol(cur_p):
                    self._adapt_tensor(cur_p)
                continue
            if np_mod_pr is not None and isinstance(cur_p, np_mod_pr.ndarray):
                self._adapt_ndarray(cur_p)
                continue
            if np_mod_pr is not None and isinstance(cur_p, np_mod_pr.void):
                self._adapt_np_void(cur_p)
                continue
            if isinstance(cur_p, (list, tuple, set, frozenset, collections.deque)):
                stack_pr.extend(_static_seq_iter(cur_p))
                if _type_is_any(cur_p, (list, tuple, set, frozenset, collections.deque)):
                    continue
            elif isinstance(cur_p, dict):
                if isinstance(cur_p, collections.defaultdict) and cur_p.default_factory is not None:
                    stack_pr.append(cur_p.default_factory)
                for dk_pr, dv_pr in _static_dict_items(cur_p):
                    stack_pr.append(dk_pr)
                    stack_pr.append(dv_pr)
                if _type_is_any(cur_p, (dict, collections.defaultdict, collections.OrderedDict)):
                    continue
            elif isinstance(cur_p, types.FunctionType):
                for cell_pr in cur_p.__closure__ or ():
                    try:
                        stack_pr.append(cell_pr.cell_contents)
                    except ValueError:
                        pass
                if cur_p.__defaults__:
                    stack_pr.extend(_static_seq_iter(cur_p.__defaults__))
                if cur_p.__kwdefaults__:
                    stack_pr.extend(v_kw for _, v_kw in _static_dict_items(cur_p.__kwdefaults__))
                continue
            elif isinstance(cur_p, types.MethodType):
                stack_pr.append(cur_p.__func__)
                bs_pr = getattr(cur_p, "__self__", None)
                if bs_pr is not None and not issubclass(type(bs_pr), type):
                    stack_pr.append(bs_pr)
                continue
            elif isinstance(cur_p, functools.partial):
                stack_pr.append(cur_p.func)
                stack_pr.extend(_static_seq_iter(cur_p.args))
                if cur_p.keywords:
                    stack_pr.extend(v_kp for _, v_kp in _static_dict_items(cur_p.keywords))
            try:
                d_pr = object.__getattribute__(cur_p, "__dict__")
            except AttributeError:
                d_pr = None
            if isinstance(d_pr, dict):
                stack_pr.extend(v_dp for _, v_dp in _static_dict_items(d_pr))
            stack_pr.extend(v for _, v in _iter_slot_values(cur_p))

    def _adapt_cloned_in_place(self, obj: Any, *, _is_root: bool = False) -> Any:
        def _finish(res: Any) -> Any:
            if _is_root and self.adapt_deferred:
                pending = list(self.adapt_deferred)
                self.adapt_deferred.clear()
                for patch_fn in pending:
                    patch_fn()
            return res

        if (
            _type_is_any(obj, _PRIMITIVE_IMM_TYPES)
            or isinstance(obj, _CycleRef)
        ):
            return _finish(obj)
        if isinstance(obj, types.ModuleType):
            if not _is_strictly_immutable(obj):
                if not self.allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate untrusted module reference {obj!r}")
                self.shared_unisolated = True
            return _finish(obj)
        if isinstance(obj, type):
            if _class_has_unisolated_state(obj):
                if not self.allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate class reference {_safe_type_name(obj)!r} with unisolated class/method state")
                self.shared_unisolated = True
            return _finish(obj)
        oid = id(obj)
        if oid in self.caller_shared_ids:
            return _finish(obj)
        if isinstance(obj, types.BuiltinFunctionType):
            return _finish(self._clone_val(obj))
        if torch.is_tensor(obj):
            return _finish(self._adapt_tensor(obj))
        if oid in self.adapt_memo:
            return _finish(self.adapt_memo[oid])
        if oid in self.adapt_active_imm:
            return _CycleRef(oid)
        if isinstance(obj, tuple):
            if oid in self.memo and self.memo[oid] is not obj:
                return _finish(self.memo[oid])
            self.adapt_active_imm.add(oid)
            try:
                new_elems = [self._adapt_cloned_in_place(x) for x in obj]
            finally:
                self.adapt_active_imm.discard(oid)
            if all(ne is oe for ne, oe in zip(new_elems, obj)):
                res_t: Any = obj
            elif type(obj) is tuple:
                res_t = tuple(new_elems)
            elif hasattr(obj, "_fields"):
                res_t = type(obj)(*new_elems)
            else:
                try:
                    res_t = type(obj)(new_elems)
                except Exception:
                    res_t = tuple.__new__(type(obj), new_elems)
            self.adapt_memo[oid] = res_t
            self.adapt_seen.add(oid)
            self.keepalive.append(obj)
            self.keepalive.append(res_t)
            if type(obj) is not tuple:
                try:
                    t_dict = object.__getattribute__(obj, "__dict__")
                except AttributeError:
                    t_dict = None
                if isinstance(t_dict, dict) and t_dict:
                    res_td = object.__getattribute__(res_t, "__dict__")
                    for tk, tv in list(t_dict.items()):
                        nv = self._adapt_cloned_in_place(tv)
                        res_td[tk] = nv
                        if isinstance(nv, _CycleRef):
                            self.adapt_deferred.append(
                                lambda tgt=res_td, key=tk, tid=nv.target_id: tgt.__setitem__(key, self.adapt_memo[tid])
                            )
                for cls_mro in _safe_mro(obj):
                    mro_d = _safe_cls_dict(cls_mro)
                    slots = mro_d.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for sname in slots:
                        if sname in ("__dict__", "__weakref__"):
                            continue
                        desc = mro_d.get(sname)
                        if isinstance(desc, types.MemberDescriptorType):
                            try:
                                sval = desc.__get__(obj, type(obj))
                            except AttributeError:
                                continue
                            try:
                                nv = self._adapt_cloned_in_place(sval)
                                desc.__set__(res_t, nv)
                                if isinstance(nv, _CycleRef):
                                    self.adapt_deferred.append(
                                        lambda tgt=res_t, d=desc, tid=nv.target_id: d.__set__(tgt, self.adapt_memo[tid])
                                    )
                            except Exception:
                                pass
            return _finish(res_t)
        if oid in self.adapt_seen:
            return _finish(obj)
        self.adapt_seen.add(oid)
        self.keepalive.append(obj)
        if isinstance(obj, nn.Module):
            if oid in self.prepared_module_ids:
                return _finish(obj)
            prep_m, prep_iso = _prepare_isolated_target(
                obj, self.dev, self.target_dt, self.eval_mode, allow_unisolated_module=self.allow_unisolated_callable
            )
            if prep_m is None:
                raise ValueError(f"Cannot safely isolate nested module {_safe_type_name(obj)!r}: {prep_iso}")
            if prep_iso != "ISOLATED_CLONE":
                self.shared_unisolated = True
            self._register_prepared_module_tensors(obj, prep_m)
            self.adapt_memo[oid] = prep_m
            return _finish(prep_m)
        if isinstance(obj, list):
            for i in range(len(obj)):
                nv = self._adapt_cloned_in_place(obj[i])
                obj[i] = nv
                if isinstance(nv, _CycleRef):
                    self.adapt_deferred.append(lambda tgt=obj, idx=i, tid=nv.target_id: tgt.__setitem__(idx, self.adapt_memo[tid]))
            return _finish(obj)
        if isinstance(obj, collections.deque):
            dq_elems = [self._adapt_cloned_in_place(x) for x in obj]
            obj.clear()
            for idx_dq, ne in enumerate(dq_elems):
                obj.append(ne)
                if isinstance(ne, _CycleRef):
                    self.adapt_deferred.append(lambda tgt=obj, idx=idx_dq, tid=ne.target_id: tgt.__setitem__(idx, self.adapt_memo[tid]))
            return _finish(obj)
        if isinstance(obj, set):
            new_elems = [self._adapt_cloned_in_place(x) for x in obj]
            obj.clear()
            for ne in new_elems:
                if isinstance(ne, _CycleRef):
                    self.adapt_deferred.append(lambda tgt=obj, tid=ne.target_id: tgt.add(self.adapt_memo[tid]))
                else:
                    obj.add(ne)
            return _finish(obj)
        if isinstance(obj, frozenset):
            self.adapt_active_imm.add(oid)
            try:
                new_fs = [self._adapt_cloned_in_place(x) for x in obj]
            finally:
                self.adapt_active_imm.discard(oid)
            if all(ne is oe for ne, oe in zip(new_fs, obj)):
                res_fs: Any = obj
            elif type(obj) is frozenset:
                res_fs = frozenset(new_fs)
            else:
                try:
                    res_fs = type(obj)(new_fs)
                except Exception:
                    res_fs = frozenset.__new__(type(obj), new_fs)
            self.adapt_memo[oid] = res_fs
            self.adapt_seen.add(oid)
            self.keepalive.append(obj)
            self.keepalive.append(res_fs)
            if type(obj) is not frozenset:
                try:
                    fs_dict = object.__getattribute__(obj, "__dict__")
                except AttributeError:
                    fs_dict = None
                if isinstance(fs_dict, dict) and fs_dict:
                    res_fsd = object.__getattribute__(res_fs, "__dict__")
                    for fk, fv in list(fs_dict.items()):
                        nv = self._adapt_cloned_in_place(fv)
                        res_fsd[fk] = nv
                        if isinstance(nv, _CycleRef):
                            self.adapt_deferred.append(
                                lambda tgt=res_fsd, key=fk, tid=nv.target_id: tgt.__setitem__(key, self.adapt_memo[tid])
                            )
                for cls_mro in _safe_mro(obj):
                    mro_d = _safe_cls_dict(cls_mro)
                    slots = mro_d.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for sname in slots:
                        if sname in ("__dict__", "__weakref__"):
                            continue
                        desc = mro_d.get(sname)
                        if isinstance(desc, types.MemberDescriptorType):
                            try:
                                sval = desc.__get__(obj, type(obj))
                            except AttributeError:
                                continue
                            try:
                                nv = self._adapt_cloned_in_place(sval)
                                desc.__set__(res_fs, nv)
                                if isinstance(nv, _CycleRef):
                                    self.adapt_deferred.append(
                                        lambda tgt=res_fs, d=desc, tid=nv.target_id: d.__set__(tgt, self.adapt_memo[tid])
                                    )
                            except Exception:
                                pass
            return _finish(res_fs)
        if isinstance(obj, dict):
            if isinstance(obj, collections.defaultdict) and obj.default_factory is not None:
                ndf = self._adapt_cloned_in_place(obj.default_factory)
                obj.default_factory = ndf
                if isinstance(ndf, _CycleRef):
                    self.adapt_deferred.append(
                        lambda tgt=obj, tid=ndf.target_id: setattr(tgt, "default_factory", self.adapt_memo[tid])
                    )
            new_items = [(self._adapt_cloned_in_place(k), self._adapt_cloned_in_place(v)) for k, v in list(obj.items())]
            obj.clear()
            for nk, nv in new_items:
                if isinstance(nk, _CycleRef) or isinstance(nv, _CycleRef):
                    self.adapt_deferred.append(
                        lambda tgt=obj, kk=nk, vv=nv: tgt.__setitem__(
                            self.adapt_memo[kk.target_id] if isinstance(kk, _CycleRef) else kk,
                            self.adapt_memo[vv.target_id] if isinstance(vv, _CycleRef) else vv,
                        )
                    )
                else:
                    obj[nk] = nv
            return _finish(obj)
        if isinstance(obj, functools.partial):
            self.adapt_active_imm.add(oid)
            try:
                nfunc = self._adapt_cloned_in_place(obj.func)
                nargs = tuple(self._adapt_cloned_in_place(a) for a in obj.args)
                nkw = {k: self._adapt_cloned_in_place(v) for k, v in obj.keywords.items()} if obj.keywords else {}
            finally:
                self.adapt_active_imm.discard(oid)
            np_obj = functools.partial.__new__(type(obj), nfunc, *nargs, **nkw)
            self.adapt_memo[oid] = np_obj
            try:
                p_dict = object.__getattribute__(obj, "__dict__")
            except AttributeError:
                p_dict = None
            if isinstance(p_dict, dict) and p_dict:
                ad_pd = self._adapt_cloned_in_place(dict(p_dict))
                np_obj.__dict__.update(ad_pd)
                for pk, pv in list(ad_pd.items()):
                    if isinstance(pv, _CycleRef):
                        self.adapt_deferred.append(
                            lambda tgt=np_obj.__dict__, key=pk, tid=pv.target_id: tgt.__setitem__(key, self.adapt_memo[tid])
                        )
            if type(obj) is not functools.partial:
                seen_pa_slots: set[int] = set()
                for cls_mro in _safe_mro(obj):
                    if cls_mro in (object, functools.partial):
                        continue
                    mro_d = _safe_cls_dict(cls_mro)
                    slots = mro_d.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for sname in slots:
                        if sname in ("__dict__", "__weakref__"):
                            continue
                        desc = mro_d.get(sname)
                        if isinstance(desc, types.MemberDescriptorType) and id(desc) not in seen_pa_slots:
                            seen_pa_slots.add(id(desc))
                            try:
                                sval = desc.__get__(obj, type(obj))
                            except AttributeError:
                                continue
                            nv = self._adapt_cloned_in_place(sval)
                            try:
                                desc.__set__(np_obj, nv)
                                if isinstance(nv, _CycleRef):
                                    self.adapt_deferred.append(
                                        lambda tgt=np_obj, d=desc, tid=nv.target_id: d.__set__(tgt, self.adapt_memo[tid])
                                    )
                            except Exception:
                                pass
            return _finish(np_obj)
        if isinstance(obj, types.FunctionType):
            return _finish(self._clone_val(obj))
        try:
            obj_dict = object.__getattribute__(obj, "__dict__")
        except AttributeError:
            obj_dict = None
        if isinstance(obj_dict, dict):
            for k in list(obj_dict.keys()):
                nv = self._adapt_cloned_in_place(obj_dict[k])
                obj_dict[k] = nv
                if isinstance(nv, _CycleRef):
                    self.adapt_deferred.append(lambda tgt=obj_dict, key=k, tid=nv.target_id: tgt.__setitem__(key, self.adapt_memo[tid]))
        for cls_mro in _safe_mro(obj):
            mro_d = _safe_cls_dict(cls_mro)
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for sname in slots:
                if sname in ("__dict__", "__weakref__"):
                    continue
                desc = mro_d.get(sname)
                if isinstance(desc, types.MemberDescriptorType):
                    try:
                        sval = desc.__get__(obj, type(obj))
                    except AttributeError:
                        continue
                    try:
                        nv = self._adapt_cloned_in_place(sval)
                        desc.__set__(obj, nv)
                        if isinstance(nv, _CycleRef):
                            self.adapt_deferred.append(
                                lambda tgt=obj, d=desc, tid=nv.target_id: d.__set__(tgt, self.adapt_memo[tid])
                            )
                    except Exception:
                        pass
        return _finish(obj)

    def _clone_val(self, v: Any) -> Any:
        if _has_custom_getattribute(v):
            if not self.allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate object of type {_safe_type_name(v)!r}: "
                    "custom __getattribute__ may mutate state during inspection/cloning"
                )
            self.shared_unisolated = True
        if _type_is_any(v, _PRIMITIVE_IMM_TYPES):
            return v
        if isinstance(v, types.ModuleType):
            if not _is_strictly_immutable(v):
                if not self.allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate untrusted module reference {v!r}")
                self.shared_unisolated = True
            return v
        if isinstance(v, type):
            if _class_has_unisolated_state(v):
                if not self.allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate class reference {_safe_type_name(v)!r} with unisolated class/method state")
                self.shared_unisolated = True
            return v
        if any(v is bad_o for bad_o in _UNSAFE_DYNAMIC_ESCAPE_OBJS) or isinstance(v, (operator.attrgetter, operator.methodcaller)):
            if not self.allow_unisolated_callable:
                raise ValueError(f"Cannot safely isolate unsafe dynamic escape callable {v!r}")
            self.shared_unisolated = True
            return v
        if isinstance(v, types.BuiltinFunctionType):
            b_self = getattr(v, "__self__", None)
            if b_self is None or isinstance(b_self, (types.ModuleType, type)):
                if not _is_strictly_immutable(v):
                    if not self.allow_unisolated_callable:
                        raise ValueError(f"Cannot safely isolate builtin {v!r}")
                    self.shared_unisolated = True
                return v
            if not self.allow_unisolated_callable:
                raise ValueError(f"Cannot safely isolate bound builtin method {v!r} on stateful {type(b_self).__name__}")
            self.shared_unisolated = True
            return v
        vid = id(v)
        if vid not in self.memo and vid in self.ambiguous_set_orig_ids:
            if not self.allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate callable: captured object of type {_safe_type_name(v)!r} "
                    "belongs to an ambiguous module set with multiple indistinguishable elements"
                )
            self.shared_unisolated = True
        if isinstance(v, types.FunctionType):
            return self._clone_function_obj(v, owner_cls=None)
        if vid in self.memo:
            return self.memo[vid]
        if vid in self.active_immutable:
            return _CycleRef(vid)
        self.keepalive.append(v)
        if torch.is_tensor(v):
            return self._adapt_tensor(v)
        np_mod_cv = sys.modules.get("numpy")
        if np_mod_cv is not None and isinstance(v, np_mod_cv.ndarray):
            return self._adapt_ndarray(v)
        if np_mod_cv is not None and isinstance(v, np_mod_cv.void):
            return self._adapt_np_void(v)
        if isinstance(v, nn.Module):
            prep_m, prep_iso = _prepare_isolated_target(
                v, self.dev, self.target_dt, self.eval_mode, allow_unisolated_module=self.allow_unisolated_callable
            )
            if prep_m is None:
                if not self.allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate nested module {_safe_type_name(v)!r}: {prep_iso}")
                self.shared_unisolated = True
                self.memo[vid] = v
                return v
            if prep_iso != "ISOLATED_CLONE":
                self.shared_unisolated = True
            self._register_prepared_module_tensors(v, prep_m)
            return prep_m
        if isinstance(v, types.MethodType):
            if _has_any_unisolated_reachable_class_state(v):
                if not self.allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate bound method {v!r}: unisolated class/method state")
                self.shared_unisolated = True
            b_self = getattr(v, "__self__", None)
            raw_func = v.__func__
            if b_self is None or issubclass(type(b_self), type):
                c_func = self._clone_function_obj(raw_func, owner_cls=None) if isinstance(raw_func, types.FunctionType) else raw_func
                out_m = v if c_func is raw_func else types.MethodType(c_func, b_self)
                self.memo[vid] = out_m
                return out_m
            self.active_immutable.add(vid)
            try:
                c_self = self._clone_val(b_self)
            finally:
                self.active_immutable.discard(vid)
            # Only grant owner_cls `self.*` write allowance when `b_self` was genuinely isolated (never a module/shared ref).
            m_owner_cls = None if (isinstance(b_self, types.ModuleType) or c_self is b_self) else type(b_self)
            c_func = self._clone_function_obj(raw_func, owner_cls=m_owner_cls) if isinstance(raw_func, types.FunctionType) else raw_func
            out_m = types.MethodType(c_func, c_self)
            self.memo[vid] = out_m
            return out_m
        if type(v) is list:
            out_l: list[Any] = []
            self.memo[vid] = out_l
            for idx_el, x in enumerate(v):
                cv = self._clone_val(x)
                out_l.append(cv)
                if isinstance(cv, _CycleRef):
                    self.deferred_patches.append(lambda lst=out_l, pos=idx_el, tid=cv.target_id: lst.__setitem__(pos, self.memo[tid]))
            return out_l
        if type(v) is tuple:
            self.active_immutable.add(vid)
            try:
                elems = [self._clone_val(x) for x in v]
            finally:
                self.active_immutable.discard(vid)
            if vid in self.memo:
                existing_t = self.adapt_memo.get(id(self.memo[vid]), self.memo[vid])
                self.memo[vid] = existing_t
                return existing_t
            out_t = v if all(c is o for c, o in zip(elems, v)) else tuple(elems)
            self.memo[vid] = out_t
            return out_t
        if type(v) is dict:
            out_d: dict[Any, Any] = {}
            self.memo[vid] = out_d
            for dk, dv in v.items():
                ck = self._clone_val(dk)
                cv = self._clone_val(dv)
                out_d[ck] = cv
                if isinstance(cv, _CycleRef):
                    self.deferred_patches.append(lambda dct=out_d, key=ck, tid=cv.target_id: dct.__setitem__(key, self.memo[tid]))
            return out_d
        if type(v) is collections.defaultdict:
            c_df = self._clone_val(v.default_factory) if v.default_factory is not None else None
            out_dd: collections.defaultdict[Any, Any] = collections.defaultdict(c_df)
            self.memo[vid] = out_dd
            if isinstance(c_df, _CycleRef):
                self.deferred_patches.append(lambda tgt=out_dd, tid=c_df.target_id: setattr(tgt, "default_factory", self.memo[tid]))
            for dk, dv in v.items():
                ck = self._clone_val(dk)
                cv = self._clone_val(dv)
                out_dd[ck] = cv
                if isinstance(cv, _CycleRef):
                    self.deferred_patches.append(lambda dct=out_dd, key=ck, tid=cv.target_id: dct.__setitem__(key, self.memo[tid]))
            return out_dd
        if type(v) is collections.deque:
            out_dq: collections.deque[Any] = collections.deque(maxlen=v.maxlen)
            self.memo[vid] = out_dq
            for i_dq, sx in enumerate(v):
                cx = self._clone_val(sx)
                out_dq.append(cx)
                if isinstance(cx, _CycleRef):
                    self.deferred_patches.append(lambda dq=out_dq, idx=i_dq, tid=cx.target_id: dq.__setitem__(idx, self.memo[tid]))
            return out_dq
        if type(v) is set:
            out_s: set[Any] = set()
            self.memo[vid] = out_s
            for sx in v:
                out_s.add(self._clone_val(sx))
            return out_s
        if type(v) is frozenset:
            self.active_immutable.add(vid)
            try:
                orig_fs_elems = list(v)
                elems_fs = [self._clone_val(sx) for sx in orig_fs_elems]
            finally:
                self.active_immutable.discard(vid)
            if vid in self.memo:
                existing_fs = self.adapt_memo.get(id(self.memo[vid]), self.memo[vid])
                self.memo[vid] = existing_fs
                return existing_fs
            out_fs = v if all(c is o for c, o in zip(elems_fs, orig_fs_elems)) else frozenset(elems_fs)
            self.memo[vid] = out_fs
            return out_fs
        if type(v) is slice:
            cs, ce, ct = self._clone_val(v.start), self._clone_val(v.stop), self._clone_val(v.step)
            out_sl = v if (cs is v.start and ce is v.stop and ct is v.step) else slice(cs, ce, ct)
            self.memo[vid] = out_sl
            return out_sl
        if isinstance(v, functools.partial):
            if type(v) is not functools.partial:
                if _class_has_unisolated_state(type(v)):
                    if not self.allow_unisolated_callable:
                        raise ValueError(
                            f"Cannot safely isolate partial subclass {_safe_type_name(v)!r}: "
                            "unisolated class/method state"
                        )
                    self.shared_unisolated = True
            # Pre-allocate shell & memoize BEFORE cloning args/keywords so direct self-cycles (`p.keywords['self'] = p`) resolve without _CycleRef!
            out_p = functools.partial.__new__(type(v), v.func)
            self.memo[vid] = out_p
            p_func = self._clone_val(v.func)
            p_args_list = [self._clone_val(a) for a in v.args]
            p_kw: dict[str, Any] = {}
            if v.keywords:
                for k_p, val_p in v.keywords.items():
                    cv_p = self._clone_val(val_p)
                    p_kw[k_p] = cv_p
                    if isinstance(cv_p, _CycleRef):
                        self.deferred_patches.append(lambda kw_d=p_kw, key_k=k_p, tid=cv_p.target_id: kw_d.__setitem__(key_k, self.memo[tid]))
            try:
                p_dict_orig = object.__getattribute__(v, "__dict__")
            except AttributeError:
                p_dict_orig = None
            p_dict_cloned = self._clone_val(p_dict_orig) if (isinstance(p_dict_orig, dict) and p_dict_orig) else None
            has_imm_cyc = isinstance(p_func, _CycleRef) or any(isinstance(a, _CycleRef) for a in p_args_list)
            if has_imm_cyc:
                def _patch_partial_state(
                    tgt: functools.partial = out_p,
                    fn_r: Any = p_func,
                    args_r: list[Any] = p_args_list,
                    kw_r: dict[str, Any] = p_kw,
                    d_r: Any = p_dict_cloned,
                ) -> None:
                    rf = self.memo[fn_r.target_id] if isinstance(fn_r, _CycleRef) else fn_r
                    ra = tuple(self.memo[a.target_id] if isinstance(a, _CycleRef) else a for a in args_r)
                    rd = self.memo[d_r.target_id] if isinstance(d_r, _CycleRef) else d_r
                    cast(_PartialRestorer, tgt).__setstate__((rf, ra, kw_r, rd))

                self.deferred_patches.append(_patch_partial_state)
            else:
                cast(_PartialRestorer, out_p).__setstate__((p_func, tuple(p_args_list), p_kw, p_dict_cloned))
            if type(v) is not functools.partial:
                seen_p_slots: set[int] = set()
                for cls_mro in _safe_mro(v):
                    if cls_mro in (object, functools.partial):
                        continue
                    mro_d = _safe_cls_dict(cls_mro)
                    slots = mro_d.get("__slots__", ())
                    if isinstance(slots, str):
                        slots = (slots,)
                    for sname in slots:
                        if sname in ("__dict__", "__weakref__"):
                            continue
                        desc = mro_d.get(sname)
                        if isinstance(desc, types.MemberDescriptorType) and id(desc) not in seen_p_slots:
                            seen_p_slots.add(id(desc))
                            try:
                                sval = desc.__get__(v, type(v))
                            except AttributeError:
                                continue
                            c_sval = self._clone_val(sval)
                            if isinstance(c_sval, _CycleRef):
                                self.deferred_patches.append(
                                    lambda tgt=out_p, d_s=desc, tid=c_sval.target_id: d_s.__set__(tgt, self.memo[tid])
                                )
                            else:
                                desc.__set__(out_p, c_sval)
            return out_p
        def _has_custom_container_iter_hooks(obj_c: Any) -> bool:
            seen_c: set[int] = set()
            stack_c: list[Any] = [obj_c]
            while stack_c:
                cur_c = stack_c.pop()
                cid_c = id(cur_c)
                if cid_c in seen_c:
                    continue
                seen_c.add(cid_c)
                cls_c = type(cur_c)
                if (
                    _is_obj_in(cls_c, (int, float, complex, str, bytes, bool, type(None), types.ModuleType, type, types.FunctionType, types.BuiltinFunctionType))
                    or torch.is_tensor(cur_c)
                ):
                    continue
                if isinstance(cur_c, (list, tuple, dict, set, frozenset, collections.deque)):
                    if not _is_obj_in(cls_c, (list, tuple, dict, set, frozenset, collections.deque, collections.defaultdict, collections.OrderedDict)):
                        c_mod = str(getattr(cls_c, "__module__", "") or "")
                        if c_mod not in ("builtins", "collections", "_collections"):
                            for base_c in _safe_mro(cur_c):
                                if _is_obj_in(base_c, (object, list, tuple, dict, set, frozenset, collections.deque, collections.defaultdict, collections.OrderedDict)):
                                    break
                                bd_c = _safe_cls_dict(base_c)
                                if any(hk in bd_c for hk in ("__iter__", "items", "keys", "values", "__getitem__", "__len__")):
                                    return True
                    if isinstance(cur_c, dict):
                        for dk_c, dv_c in _static_dict_items(cur_c):
                            stack_c.append(dk_c)
                            stack_c.append(dv_c)
                    else:
                        stack_c.extend(_static_seq_iter(cur_c))
                    if _is_obj_in(cls_c, (list, tuple, dict, set, frozenset, collections.deque, collections.defaultdict, collections.OrderedDict)):
                        continue
                try:
                    d_c = object.__getattribute__(cur_c, "__dict__")
                except AttributeError:
                    d_c = None
                if isinstance(d_c, dict):
                    stack_c.extend(v_c for _, v_c in _static_dict_items(d_c))
                for base_c in _safe_mro(cur_c):
                    md_c = _safe_cls_dict(base_c)
                    sl_c = md_c.get("__slots__", ())
                    if isinstance(sl_c, str):
                        sl_c = (sl_c,)
                    for sn_c in sl_c:
                        if sn_c in ("__dict__", "__weakref__"):
                            continue
                        desc_c = md_c.get(sn_c)
                        if isinstance(desc_c, types.MemberDescriptorType):
                            try:
                                stack_c.append(desc_c.__get__(cur_c, cls_c))
                            except AttributeError:
                                pass
            return False

        orig_stateful_ids, has_custom_ga = _collect_stateful_ids(v)
        if has_custom_ga:
            if not self.allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate object of type {_safe_type_name(v)!r}: "
                    "custom __getattribute__ may mutate state during inspection/cloning"
                )
            self.shared_unisolated = True
            self.memo[vid] = v
            return v
        if self.ambiguous_set_orig_ids and (
            (orig_stateful_ids & self.ambiguous_set_orig_ids)
            or any(id(t) in self.ambiguous_set_orig_ids and id(t) not in self.memo for t in _collect_all_reachable_tensors(v))
        ):
            if not self.allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate object of type {_safe_type_name(v)!r}: "
                    "references an ambiguous module set element"
                )
            self.shared_unisolated = True
        has_custom_cp = _has_custom_copy_protocol(v) or _has_custom_container_iter_hooks(v)
        if has_custom_cp or _has_any_unisolated_reachable_class_state(v):
            if not self.allow_unisolated_callable:
                raise ValueError(
                    f"Cannot safely isolate object of type {_safe_type_name(v)!r}: "
                    "custom copy protocol or unisolated class/method state"
                )
            self.shared_unisolated = True
        if has_custom_cp:
            # Even with allow_unisolated_callable=True, never invoke caller-defined __deepcopy__/__copy__/__reduce__ hooks during cloning.
            self.memo[vid] = v
            return v
        self._preclone_reachable_ndarrays_and_tensors(v)
        cloned_obj = copy.deepcopy(v, self.memo)
        if cloned_obj is v:
            if not _is_safe_immutable_identity(v):
                if not self.allow_unisolated_callable:
                    raise ValueError(
                        f"Cannot safely isolate object of type {_safe_type_name(v)!r}: "
                        "deepcopy returned shared identity"
                    )
                self.shared_unisolated = True
            self.memo[vid] = v
            return v
        if orig_stateful_ids:
            self.caller_shared_ids.update(orig_stateful_ids)
            cloned_stateful_ids, _ = _collect_stateful_ids(cloned_obj)
            if orig_stateful_ids & cloned_stateful_ids:
                if not self.allow_unisolated_callable:
                    raise ValueError(
                        f"Cannot safely isolate nested stateful object inside {_safe_type_name(v)!r}: "
                        "deepcopy retained shared identity"
                    )
                self.shared_unisolated = True
        adapted_obj = self._adapt_cloned_in_place(cloned_obj, _is_root=True)
        self.memo[vid] = adapted_obj
        return adapted_obj

    def _clone_function_obj(self, v: types.FunctionType, *, owner_cls: type | None = None) -> types.FunctionType:
        vid_f = id(v)
        ctx_key = (vid_f, id(owner_cls) if owner_cls is not None else None)
        if ctx_key not in self.audited_fn_ctx:
            self.audited_fn_ctx.add(ctx_key)
            if _fn_bytecode_unisolated(v, owner_cls=owner_cls):
                if not self.allow_unisolated_callable:
                    raise ValueError(f"Cannot safely isolate callable {v!r}: unsafe global/import/attribute mutation")
                self.shared_unisolated = True
        if vid_f in self.memo:
            return self.memo[vid_f]
        self.keepalive.append(v)
        annotations: dict[str, object] | None = function_annotations(v)
        has_mutable_ann: bool = annotations is None or any(
            type(key) is not str or not _is_safe_type_hint_annotation(value)
            for key, value in _static_dict_items(annotations)
        )
        has_state = bool(
            v is not self.fn
            or v.__closure__
            or v.__defaults__ is not None
            or v.__kwdefaults__ is not None
            or getattr(v, "__dict__", None)
            or has_mutable_ann
        )
        if not has_state:
            self.memo[vid_f] = v
            return v
        old_cells = v.__closure__ or ()
        new_cells_list: list[types.CellType] = []
        for old_c in old_cells:
            cid = id(old_c)
            if cid in self.memo:
                new_cells_list.append(self.memo[cid])
            else:
                nc = types.CellType()
                self.memo[cid] = nc
                self.keepalive.append(old_c)
                new_cells_list.append(nc)
        new_cells = tuple(new_cells_list) if old_cells else None
        cloned_fn = types.FunctionType(
            v.__code__,
            v.__globals__,
            v.__name__,
            None,
            new_cells,
        )
        cloned_fn.__qualname__ = v.__qualname__
        cloned_fn.__doc__ = v.__doc__
        cloned_fn.__module__ = v.__module__
        self.memo[vid_f] = cloned_fn
        if annotations is None:
            # Clone the resolver, including its closure cells, so annotation
            # access during replay populates only the clone's cache.
            resolver: object = getattr(v, "__annotate__")
            setattr(cloned_fn, "__annotate__", self._clone_val(resolver))
        elif annotations:
            c_ann: dict[Any, Any] = {}
            for ak, av in _static_dict_items(annotations):
                ck = ak if type(ak) is str else self._clone_val(ak)
                cv_a = av if _is_safe_type_hint_annotation(av) else self._clone_val(av)
                c_ann[ck] = cv_a
                if isinstance(cv_a, _CycleRef):
                    self.deferred_patches.append(
                        lambda d_a=c_ann, k_a=ck, tid=cv_a.target_id: d_a.__setitem__(k_a, self.memo[tid])
                    )
            cloned_fn.__annotations__ = c_ann
        for old_c, new_c in zip(old_cells, new_cells_list):
            try:
                c_content = old_c.cell_contents
            except ValueError:
                continue
            cv = self._clone_val(c_content)
            if isinstance(cv, _CycleRef):
                self.deferred_patches.append(lambda cell=new_c, tid=cv.target_id: setattr(cell, "cell_contents", self.memo[tid]))
            else:
                new_c.cell_contents = cv
        if v.__defaults__ is not None:
            defs_val = self._clone_val(v.__defaults__)
            if isinstance(defs_val, _CycleRef):
                self.deferred_patches.append(lambda f=cloned_fn, tid=defs_val.target_id: setattr(f, "__defaults__", self.memo[tid]))
            else:
                cloned_fn.__defaults__ = defs_val
        if v.__kwdefaults__ is not None:
            kwd_val = self._clone_val(v.__kwdefaults__)
            if isinstance(kwd_val, _CycleRef):
                self.deferred_patches.append(lambda f=cloned_fn, tid=kwd_val.target_id: setattr(f, "__kwdefaults__", self.memo[tid]))
            else:
                cloned_fn.__kwdefaults__ = kwd_val
        if getattr(v, "__dict__", None):
            d_val = self._clone_val(v.__dict__)
            cloned_fn.__dict__.update(d_val)
        return cloned_fn
