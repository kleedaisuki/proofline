"""Structural comparison of frozen snapshots and live Python containers."""

from __future__ import annotations

import collections
from typing import TYPE_CHECKING, Any

from proofline.experiments.measurement.comparison import (
    _safe_eq,
)
from proofline.experiments.measurement.copy_policy import (
    _EXACT_STD_DICT_CONTAINERS,
    _EXACT_STD_SEQ_CONTAINERS,
)
from proofline.experiments.measurement.frozen import (
    _FrozenBytearray,
    _FrozenContainer,
    _FrozenCustomObj,
    _FrozenCycle,
    _FrozenScalarSubclass,
    _typed_key,
    _typed_key_sort_key,
)
from proofline.experiments.measurement.inspection import (
    _iter_instance_attr_items,
    _object_has_custom_instance_attrs_or_slots,
    _static_deque_maxlen,
    _static_dict_items,
    _static_len,
    _static_namedtuple_fields,
    _static_seq_iter,
)
from proofline.experiments.measurement.storage import (
    _contains_tensor,
)

if TYPE_CHECKING:
    from .parity import TreeComparison


def _compare_raw_sub_cattrs(
    ctx: TreeComparison, r_obj: Any, c_obj: Any, path: str, is_dict: bool, exact_scalar_keys: bool = False
) -> None:
    is_exact = (
        (type(r_obj) in _EXACT_STD_DICT_CONTAINERS) if is_dict else (type(r_obj) in _EXACT_STD_SEQ_CONTAINERS)
    )
    if is_exact:
        return
    r_ca = (
        tuple(
            (str(ak), av)
            for ak, av in sorted(
                _iter_instance_attr_items(r_obj, skip_nn_internal=False), key=lambda kv: str(kv[0])
            )
        )
        if _object_has_custom_instance_attrs_or_slots(r_obj)
        else ()
    )
    c_ca = (
        tuple(
            (str(ak), av)
            for ak, av in sorted(
                _iter_instance_attr_items(c_obj, skip_nn_internal=False), key=lambda kv: str(kv[0])
            )
        )
        if _object_has_custom_instance_attrs_or_slots(c_obj)
        else ()
    )
    if r_ca or c_ca:
        if [k for k, _ in r_ca] != [k for k, _ in c_ca]:
            ctx.stats.fail(
                f"container custom_attrs keys mismatch at {path}: {[k for k, _ in r_ca]} vs {[k for k, _ in c_ca]}"
            )
            return
        for (ak, rv_a), (_, cv_a) in zip(r_ca, c_ca):
            ctx.walk(rv_a, cv_a, f"{path}.<attr:{ak}>", exact_scalar_keys=exact_scalar_keys)


def compare_cycle(ctx: TreeComparison, r: Any, c: Any, path: str) -> None:
    if not (isinstance(r, _FrozenCycle) and isinstance(c, _FrozenCycle)):
        ctx.stats.fail(f"cycle structure mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
        return
    if r.kind != c.kind or r.depth_idx != c.depth_idx:
        ctx.stats.fail(f"cycle topology mismatch at {path}: ({r.kind}, {r.depth_idx}) vs ({c.kind}, {c.depth_idx})")
        return
    ctx.stats.n_metadata_leaves += 1
    return


def compare_frozen_container(ctx: TreeComparison, r: Any, c: Any, path: str, exact_scalar_keys: bool) -> None:
    if not (isinstance(r, _FrozenContainer) and isinstance(c, _FrozenContainer)):
        ctx.stats.fail(f"container mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
        return
    if r.cls is not c.cls or r.kind != c.kind or r.fields != c.fields or r.default_factory != c.default_factory:
        ctx.stats.fail(
            f"container type/fields/factory mismatch at {path}: "
            f"{r.cls.__qualname__}({r.fields}, factory={r.default_factory!r}) vs "
            f"{c.cls.__qualname__}({c.fields}, factory={c.default_factory!r})"
        )
        return
    # Recursively compare non-exact container subclass Python attributes
    if r.custom_attrs or c.custom_attrs:
        if [k for k, _ in r.custom_attrs] != [k for k, _ in c.custom_attrs]:
            ctx.stats.fail(
                f"container custom_attrs keys mismatch at {path}: "
                f"{[k for k, _ in r.custom_attrs]} vs {[k for k, _ in c.custom_attrs]}"
            )
            return
        for (ak, rv_a), (_, cv_a) in zip(r.custom_attrs, c.custom_attrs):
            ctx.walk(rv_a, cv_a, f"{path}.<attr:{ak}>", exact_scalar_keys=exact_scalar_keys)
    if r.kind in ("tuple", "namedtuple", "list", "deque"):
        if len(r.items) != len(c.items):
            ctx.stats.fail(f"{r.kind} length mismatch at {path}: {len(r.items)} vs {len(c.items)}")
            return
        for idx, (rv, cv) in enumerate(zip(r.items, c.items)):
            label = f".{r.fields[idx]}" if (r.kind == "namedtuple" and r.fields) else f"[{idx}]"
            ctx.walk(rv, cv, f"{path}{label}", exact_scalar_keys=exact_scalar_keys)
        return
    if r.kind in ("tensor_set", "tensor_frozenset"):
        ctx.stats.fail(
            f"unordered {r.kind} containing tensors at {path} cannot be deterministically compared for parity"
        )
        return
    if r.kind in ("set", "frozenset"):
        r_set = set(r.items)
        c_set = set(c.items)
        if len(r_set) != len(r.items) or len(c_set) != len(c.items):
            ctx.stats.fail(
                f"{r.kind} contains colliding/indistinguishable keys (e.g. multiple NaN elements) at {path}"
            )
            return
        if len(r.items) != len(c.items) or r_set != c_set:
            ctx.stats.fail(f"{r.kind} typed-member mismatch at {path}")
            return
        ctx.stats.n_metadata_leaves += 1
        return
    if r.kind == "tensor_key_dict":
        if len(r.items) != len(c.items):
            ctx.stats.fail(f"tensor-key dict length mismatch at {path}: {len(r.items)} vs {len(c.items)}")
            return
        seen_r_nt_keys: set[Any] = set()
        seen_c_nt_keys: set[Any] = set()
        tk_flags_r = (
            r.fields
            if isinstance(r.fields, tuple) and len(r.fields) == len(r.items)
            else tuple(True for _ in r.items)
        )
        for idx, (is_tk_idx, (rk, rv), (ck, cv)) in enumerate(zip(tk_flags_r, r.items, c.items)):
            if not is_tk_idx:
                if rk in seen_r_nt_keys or ck in seen_c_nt_keys:
                    ctx.stats.fail(f"tensor-key dict contains colliding ordinary keys at {path}")
                    return
                seen_r_nt_keys.add(rk)
                seen_c_nt_keys.add(ck)
                if rk != ck:
                    ctx.stats.fail(f"tensor-key dict ordinary key mismatch at {path}.key[{idx}]: {rk!r} vs {ck!r}")
                    return
            else:
                ctx.walk(rk, ck, f"{path}.key[{idx}]", exact_scalar_keys=True)
            ctx.walk(rv, cv, f"{path}.val[{idx}]", exact_scalar_keys=exact_scalar_keys)
        return
    # dict / OrderedDict with recursive typed-key identity so {(True,): x} != {(1,): x}!
    if len(r.items) != len(c.items):
        ctx.stats.fail(f"dict length mismatch at {path}: {len(r.items)} vs {len(c.items)}")
        return
    if r.kind == "ordered_dict":
        r_od_keys = [rk for rk, _ in r.items]
        c_od_keys = [ck for ck, _ in c.items]
        if len(set(r_od_keys)) != len(r_od_keys) or len(set(c_od_keys)) != len(c_od_keys):
            ctx.stats.fail(
                f"OrderedDict contains colliding/indistinguishable keys (e.g. multiple NaN keys) at {path}"
            )
            return
        for (rk, rv), (ck, cv) in zip(r.items, c.items):
            if rk != ck:
                ctx.stats.fail(f"OrderedDict key/order mismatch at {path}: {rk!r} vs {ck!r}")
                return
            ctx.walk(rv, cv, f"{path}[{rk!r}]", exact_scalar_keys=exact_scalar_keys)
        return
    r_map = dict(r.items)
    c_map = dict(c.items)
    if len(r_map) != len(r.items) or len(c_map) != len(c.items):
        ctx.stats.fail(f"dict contains colliding/indistinguishable keys (e.g. multiple NaN keys) at {path}")
        return
    if set(r_map.keys()) != set(c_map.keys()):
        ctx.stats.fail(f"dict typed-keys mismatch at {path}")
        return
    for tk in sorted(r_map.keys(), key=_typed_key_sort_key):
        ctx.walk(r_map[tk], c_map[tk], f"{path}[{tk!r}]", exact_scalar_keys=exact_scalar_keys)
    return


def compare_frozen_scalar(ctx: TreeComparison, r: Any, c: Any, path: str, exact_scalar_keys: bool) -> None:
    if not (isinstance(r, _FrozenScalarSubclass) and isinstance(c, _FrozenScalarSubclass)):
        ctx.stats.fail(f"scalar subclass mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
        return
    if r.cls is not c.cls or r.base_kind != c.base_kind or r.has_custom_eq != c.has_custom_eq:
        ctx.stats.fail(f"scalar subclass type mismatch at {path}: {r.cls.__qualname__} vs {c.cls.__qualname__}")
        return
    if (
        r.unverified_custom_eq
        or c.unverified_custom_eq
        or (r.has_custom_eq and (r.val_copy is None or c.val_copy is None))
    ):
        ctx.stats.fail(f"scalar subclass {r.cls.__qualname__} defines unverified custom __eq__ at {path}")
        return
    if r.has_custom_eq and not _safe_eq(r.val_copy, c.val_copy):
        ctx.stats.fail(f"scalar subclass __eq__ mismatch at {path}: {r.cls.__qualname__}")
        return
    if [k for k, _ in r.attrs] != [k for k, _ in c.attrs]:
        ctx.stats.fail(f"scalar subclass attr keys mismatch at {path}: {r.cls.__qualname__}")
        return
    ctx.walk(r.base_val, c.base_val, f"{path}.<value>", skip_device_check=True, exact_scalar_keys=exact_scalar_keys)
    for (ak, rv), (_, cv) in zip(r.attrs, c.attrs):
        ctx.walk(rv, cv, f"{path}.{ak}", exact_scalar_keys=exact_scalar_keys)
    return


def compare_frozen_object(ctx: TreeComparison, r: Any, c: Any, path: str, exact_scalar_keys: bool) -> None:
    if not (isinstance(r, _FrozenCustomObj) and isinstance(c, _FrozenCustomObj)):
        ctx.stats.fail(f"custom object mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
        return
    if r.cls is not c.cls or r.has_custom_eq != c.has_custom_eq:
        ctx.stats.fail(f"custom object class mismatch at {path}: {r.cls.__qualname__} vs {c.cls.__qualname__}")
        return
    if (
        r.unverified_custom_eq
        or c.unverified_custom_eq
        or (r.has_custom_eq and (r.val_copy is None or c.val_copy is None))
    ):
        ctx.stats.fail(
            f"custom object {r.cls.__qualname__} defines custom __eq__ with reachable tensors or uncopyable state at {path}; cannot verify equality"
        )
        return
    if r.has_custom_eq:
        if not _safe_eq(r.val_copy, c.val_copy):
            ctx.stats.fail(f"custom object __eq__ mismatch at {path}: {r.cls.__qualname__}")
            return
    if [k for k, _ in r.attrs] != [k for k, _ in c.attrs]:
        ctx.stats.fail(f"custom object attr keys mismatch at {path}: {r.cls.__qualname__}")
        return
    ctx.stats.n_metadata_leaves += 1
    for (ak, rv), (_, cv) in zip(r.attrs, c.attrs):
        ctx.walk(rv, cv, f"{path}.{ak}", exact_scalar_keys=exact_scalar_keys)
    return


def compare_frozen_bytes(ctx: TreeComparison, r: Any, c: Any, path: str, exact_scalar_keys: bool) -> None:
    if not (isinstance(r, _FrozenBytearray) and isinstance(c, _FrozenBytearray)):
        ctx.stats.fail(f"bytearray mismatch at {path}: {type(r).__name__} vs {type(c).__name__}")
        return
    if r.cls is not c.cls or r.has_custom_eq != c.has_custom_eq:
        ctx.stats.fail(f"bytearray subclass mismatch at {path}: {r.cls.__qualname__} vs {c.cls.__qualname__}")
        return
    if (
        r.unverified_custom_eq
        or c.unverified_custom_eq
        or (r.has_custom_eq and (r.val_copy is None or c.val_copy is None))
    ):
        ctx.stats.fail(f"bytearray subclass {r.cls.__qualname__} defines unverified custom __eq__ at {path}")
        return
    if r.has_custom_eq and not _safe_eq(r.val_copy, c.val_copy):
        ctx.stats.fail(f"bytearray subclass __eq__ mismatch at {path}: {r.cls.__qualname__}")
        return
    if [k for k, _ in r.custom_attrs] != [k for k, _ in c.custom_attrs]:
        ctx.stats.fail(f"bytearray subclass attr keys mismatch at {path}: {r.cls.__qualname__}")
        return
    for (ak, rv_a), (_, cv_a) in zip(r.custom_attrs, c.custom_attrs):
        ctx.walk(rv_a, cv_a, f"{path}.<attr:{ak}>", exact_scalar_keys=exact_scalar_keys)
    if r.data != c.data:
        ctx.stats.fail(f"bytearray value mismatch at {path}")
        return
    ctx.stats.n_metadata_leaves += 1
    return


def compare_set(ctx: TreeComparison, r: Any, c: Any, path: str, exact_scalar_keys: bool) -> None:
    if type(r) is not type(c):
        ctx.stats.fail(f"set type mismatch at {path}")
        return
    _compare_raw_sub_cattrs(ctx, r, c, path, False, exact_scalar_keys=exact_scalar_keys)
    r_el = list(_static_seq_iter(r))
    c_el = list(_static_seq_iter(c))
    if any(_contains_tensor(v) for v in r_el) or any(_contains_tensor(v) for v in c_el):
        ctx.stats.fail(
            f"unordered {type(r).__name__} containing tensors at {path} cannot be deterministically compared for parity"
        )
        return
    r_s = {_typed_key(v) for v in r_el}
    c_s = {_typed_key(v) for v in c_el}
    if len(r_s) != len(r_el) or len(c_s) != len(c_el):
        ctx.stats.fail(
            f"{type(r).__name__} contains colliding/indistinguishable keys (e.g. multiple NaN elements) at {path}"
        )
        return
    if len(r_el) != len(c_el) or r_s != c_s:
        ctx.stats.fail(f"{type(r).__name__} typed-member mismatch at {path}")
        return
    ctx.stats.n_metadata_leaves += 1
    return


def compare_dict(ctx: TreeComparison, r: Any, c: Any, path: str, exact_scalar_keys: bool) -> None:
    if type(r) is not type(c):
        ctx.stats.fail(f"dict type mismatch at {path}")
        return
    if isinstance(r, collections.defaultdict) and r.default_factory != c.default_factory:
        ctx.stats.fail(f"defaultdict factory mismatch at {path}: {r.default_factory!r} vs {c.default_factory!r}")
        return
    _compare_raw_sub_cattrs(ctx, r, c, path, True, exact_scalar_keys=exact_scalar_keys)
    r_items_raw = list(_static_dict_items(r))
    c_items_raw = list(_static_dict_items(c))
    if any(_contains_tensor(k) for k, _ in r_items_raw) or any(_contains_tensor(k) for k, _ in c_items_raw):
        if len(r_items_raw) != len(c_items_raw):
            ctx.stats.fail(f"tensor-key dict length mismatch at {path}: {len(r_items_raw)} vs {len(c_items_raw)}")
            return
        seen_rr_nt: set[Any] = set()
        seen_cc_nt: set[Any] = set()
        for idx, ((rk, rv), (ck, cv)) in enumerate(zip(r_items_raw, c_items_raw)):
            r_ht = _contains_tensor(rk)
            c_ht = _contains_tensor(ck)
            if r_ht != c_ht:
                ctx.stats.fail(f"tensor-key dict key category mismatch at {path}.key[{idx}]")
                return
            if not r_ht:
                tk_r, tk_c = _typed_key(rk), _typed_key(ck)
                if tk_r in seen_rr_nt or tk_c in seen_cc_nt:
                    ctx.stats.fail(f"tensor-key dict contains colliding ordinary keys at {path}")
                    return
                seen_rr_nt.add(tk_r)
                seen_cc_nt.add(tk_c)
                if tk_r != tk_c:
                    ctx.stats.fail(
                        f"tensor-key dict ordinary key mismatch at {path}.key[{idx}]: {tk_r!r} vs {tk_c!r}"
                    )
                    return
            else:
                ctx.walk(rk, ck, f"{path}.key[{idx}]", exact_scalar_keys=True)
            ctx.walk(rv, cv, f"{path}.val[{idx}]", exact_scalar_keys=exact_scalar_keys)
        return
    if isinstance(r, collections.OrderedDict):
        r_seq = [(_typed_key(k), v) for k, v in r_items_raw]
        c_seq = [(_typed_key(k), v) for k, v in c_items_raw]
        if len(r_seq) != len(c_seq):
            ctx.stats.fail(f"OrderedDict length mismatch at {path}")
            return
        r_od_keys_raw = [rk for rk, _ in r_seq]
        c_od_keys_raw = [ck for ck, _ in c_seq]
        if len(set(r_od_keys_raw)) != len(r_od_keys_raw) or len(set(c_od_keys_raw)) != len(c_od_keys_raw):
            ctx.stats.fail(
                f"OrderedDict contains colliding/indistinguishable keys (e.g. multiple NaN keys) at {path}"
            )
            return
        for (rk, rv), (ck, cv) in zip(r_seq, c_seq):
            if rk != ck:
                ctx.stats.fail(f"OrderedDict key/order mismatch at {path}: {rk!r} vs {ck!r}")
                return
            ctx.walk(rv, cv, f"{path}[{rk!r}]", exact_scalar_keys=exact_scalar_keys)
        return
    r_tk = {_typed_key(k): v for k, v in r_items_raw}
    c_tk = {_typed_key(k): v for k, v in c_items_raw}
    if len(r_tk) != len(r_items_raw) or len(c_tk) != len(c_items_raw):
        ctx.stats.fail(f"dict contains colliding/indistinguishable keys (e.g. multiple NaN keys) at {path}")
        return
    if set(r_tk.keys()) != set(c_tk.keys()):
        ctx.stats.fail(f"dict typed-keys mismatch at {path}")
        return
    for tk in sorted(r_tk.keys(), key=_typed_key_sort_key):
        ctx.walk(r_tk[tk], c_tk[tk], f"{path}[{tk!r}]", exact_scalar_keys=exact_scalar_keys)
    return


def compare_sequence(ctx: TreeComparison, r: Any, c: Any, path: str, exact_scalar_keys: bool, kind: type) -> None:
    if (
        type(r) is not type(c)
        or (kind is tuple and _static_namedtuple_fields(type(r)) != _static_namedtuple_fields(type(c)))
        or (kind is collections.deque and _static_deque_maxlen(r) != _static_deque_maxlen(c))
        or _static_len(r) != _static_len(c)
    ):
        ctx.stats.fail(f"{kind.__name__} mismatch at {path}")
        return
    _compare_raw_sub_cattrs(ctx, r, c, path, False, exact_scalar_keys=exact_scalar_keys)
    for idx, (rv, cv) in enumerate(zip(_static_seq_iter(r), _static_seq_iter(c))):
        ctx.walk(rv, cv, f"{path}[{idx}]", exact_scalar_keys=exact_scalar_keys)
