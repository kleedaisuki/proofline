"""Static inspection of record, slot and scalar representations."""

from __future__ import annotations

import collections
import dataclasses
import enum
import sys
import types
from decimal import Decimal
from fractions import Fraction
from typing import Any, Mapping, TypeGuard

import torch
import torch.nn as nn

from proofline.experiments.measurement.inspection import _static_dict_items
from proofline.experiments.measurement.type_inspection import _static_cls_attr


def _raw_int(v: int) -> int:
    return v if type(v) is int else int.__int__(v)


def _raw_float(v: object) -> float:
    # float annotations also admit integers; unbound descriptors require
    # actual float instances and must bypass subclass conversion hooks.
    if not isinstance(v, float):
        raise TypeError("expected a float instance")
    return v if type(v) is float else float.__float__(v)


def _raw_complex(v: object) -> complex:
    if not isinstance(v, complex):
        raise TypeError("expected a complex instance")
    return v if type(v) is complex else complex(complex.real.__get__(v, complex), complex.imag.__get__(v, complex))


def _raw_str(v: str) -> str:
    return v if type(v) is str else str.__str__(v)


def _raw_bytes(v: bytes) -> bytes:
    return v if type(v) is bytes else bytes.__getitem__(v, slice(None))


def _raw_bytearray_copy(v: bytearray) -> bytearray:
    return bytearray(v) if type(v) is bytearray else bytearray.__getitem__(v, slice(None))


def _safe_mro(obj: Any) -> tuple[type, ...]:
    """Return `type(obj).__mro__` without invoking custom metaclass or instance `__getattribute__`."""
    t_obj = type(obj)
    try:
        return tuple(type.__getattribute__(t_obj, "__mro__"))
    except Exception:
        return ()


def _is_module_target(target: object) -> TypeGuard[nn.Module]:
    """Use actual bases instead of a potentially user-defined __class__ property."""
    return _is_obj_in(nn.Module, _safe_mro(target))


def _safe_cls_dict(cls_obj: type) -> dict[str, Any]:
    try:
        d = object.__getattribute__(cls_obj, "__dict__")
        return d if isinstance(d, Mapping) else {}
    except Exception:
        return {}



def _iter_slot_descriptors(obj: Any, *, skip: Any = ()) -> list[tuple[str, types.MemberDescriptorType]]:
    out: list[tuple[str, types.MemberDescriptorType]] = []
    for cls_mro in _safe_mro(obj):
        mro_d = _safe_cls_dict(cls_mro)
        slots = mro_d.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for sname in slots:
            if sname in ("__dict__", "__weakref__") or (skip and sname in skip):
                continue
            desc = mro_d.get(sname)
            if isinstance(desc, types.MemberDescriptorType):
                out.append((sname, desc))
    return out


def _iter_slot_values(obj: Any, *, skip: Any = ()) -> list[tuple[str, Any]]:
    t_obj = type(obj)
    out: list[tuple[str, Any]] = []
    for sname, desc in _iter_slot_descriptors(obj, skip=skip):
        try:
            out.append((sname, desc.__get__(obj, t_obj)))
        except AttributeError:
            pass
    return out

def _safe_type_name(obj_or_cls: Any) -> str:
    t_obj = type(obj_or_cls)
    c = obj_or_cls if issubclass(t_obj, type) else t_obj
    try:
        return str(type.__getattribute__(c, "__qualname__"))
    except Exception:
        return "<unknown>"


_PRIMITIVE_IMM_TYPES: tuple[type, ...] = (int, float, complex, str, bytes, bool, type(None))


def _type_is_any(obj: Any, allowed: tuple[type, ...]) -> bool:
    """Identity-only type check (`is`, NEVER `==`/`in`) so custom metaclass `__eq__` cannot spoof built-in types."""
    t = type(obj)
    return any(t is a for a in allowed)


def _is_obj_in(val: Any, items: tuple[Any, ...]) -> bool:
    """Identity-only membership check (`is`, NEVER `==`/`in`) for classes, methods, or descriptors."""
    return any(val is it for it in items)


def _safe_dc_field(obj: Any, name: str, default: Any) -> Any:
    """Read a stored dataclass field via `object.__getattribute__` without invoking overridden `__getattribute__`."""
    try:
        return object.__getattribute__(obj, name)
    except AttributeError:
        return default


def _obj_or_meta_has_custom_getattribute(obj: Any) -> bool:
    """Static check for custom instance OR custom metaclass `__getattribute__` without invoking any user hook."""
    cls = type(obj)
    meta = type(cls)

    def _cls_mro_direct(c_obj: type) -> tuple[type, ...]:
        try:
            return tuple(type.__getattribute__(c_obj, "__mro__"))
        except Exception:
            return ()

    if meta is not type:
        if type(meta) is not type:
            return True
        meta_mro = _cls_mro_direct(meta)
        for mm in meta_mro:
            md = _safe_cls_dict(mm)
            if "__getattr__" in md:
                return True
        for mm in meta_mro:
            md = _safe_cls_dict(mm)
            if "__getattribute__" in md:
                if not _is_obj_in(md["__getattribute__"], (type.__getattribute__, object.__getattribute__)):
                    return True
                break
    for mb in _cls_mro_direct(cls):
        mb_meta = type(mb)
        if mb_meta is not type:
            if type(mb_meta) is not type:
                return True
            mb_meta_mro = _cls_mro_direct(mb_meta)
            for mm in mb_meta_mro:
                md = _safe_cls_dict(mm)
                if "__getattr__" in md:
                    return True
            for mm in mb_meta_mro:
                md = _safe_cls_dict(mm)
                if "__getattribute__" in md:
                    if not _is_obj_in(md["__getattribute__"], (type.__getattribute__, object.__getattribute__)):
                        return True
                    break
        bd = _safe_cls_dict(mb)
        if "__getattribute__" in bd:
            return not _is_obj_in(bd["__getattribute__"], (object.__getattribute__, type.__getattribute__))
    return False


def _module_tree_has_custom_metaclass_getattribute(root_mod: nn.Module) -> bool:
    seen_m: set[int] = set()
    stack_m: list[Any] = [root_mod]
    while stack_m:
        cur = stack_m.pop()
        cid = id(cur)
        if cid in seen_m:
            continue
        seen_m.add(cid)
        if _obj_or_meta_has_custom_getattribute(cur):
            return True
        try:
            d = object.__getattribute__(cur, "__dict__")
        except Exception:
            d = None
        if isinstance(d, dict):
            sub_reg = dict.get(d, "_modules")
            if isinstance(sub_reg, dict):
                for _, sm in _static_dict_items(sub_reg):
                    if sm is not None:
                        stack_m.append(sm)
    return False


def _is_genuine_trusted_class(cls_t: type) -> bool:
    """Verify `cls_t` is genuinely bound inside its claimed stdlib/torch/numpy module (defeats `__module__ = 'torch'` spoofing)."""
    try:
        mod_name = type.__getattribute__(cls_t, "__module__")
        qual_name = type.__getattribute__(cls_t, "__qualname__")
    except Exception:
        return False
    if not isinstance(mod_name, str) or not isinstance(qual_name, str) or "<locals>" in qual_name:
        return False
    mod_top = mod_name.split(".", 1)[0]
    if mod_top not in (
        "builtins",
        "torch",
        "numpy",
        "datetime",
        "uuid",
        "decimal",
        "fractions",
        "pathlib",
        "enum",
        "re",
        "ipaddress",
        "collections",
        "zoneinfo",
    ):
        return False
    mod_obj = sys.modules.get(mod_name)
    if not isinstance(mod_obj, types.ModuleType):
        return False
    cur: Any = mod_obj
    for part in qual_name.split("."):
        try:
            cur_d = object.__getattribute__(cur, "__dict__")
            if not isinstance(cur_d, (dict, types.MappingProxyType)) or part not in cur_d:
                return False
            cur = cur_d[part]
        except Exception:
            return False
    return cur is cls_t


def _is_custom_attr_obj(obj: Any) -> bool:
    """True for custom user instances (even with custom `__eq__` or spoofed `__module__`) carrying `__dict__` or slotted attributes."""
    t_o = type(obj)
    np_m = sys.modules.get("numpy")
    if (
        _type_is_any(obj, (int, float, complex, bool, str, bytes, type(None), tuple, list, dict, set, frozenset, collections.deque, Fraction, Decimal))
        or isinstance(
            obj,
            (
                types.FunctionType,
                types.MethodType,
                types.BuiltinFunctionType,
                types.BuiltinMethodType,
                types.ModuleType,
                type,
                enum.Enum,
            ),
        )
        or torch.is_tensor(obj)
        or (np_m is not None and isinstance(obj, (np_m.ndarray, np_m.generic)))
        or dataclasses.is_dataclass(obj)
    ):
        return False
    if _is_genuine_trusted_class(t_o):
        return False
    try:
        od = object.__getattribute__(obj, "__dict__")
        if isinstance(od, dict):
            return True
    except AttributeError:
        pass
    for cls_mro in _safe_mro(obj):
        mro_d = _safe_cls_dict(cls_mro)
        if "__slots__" in mro_d:
            slots = mro_d.get("__slots__", ())
            if isinstance(slots, (str, tuple, list)):
                return True
    return False


def _is_plain_record_obj(obj: Any) -> bool:
    t_o = type(obj)
    np_m = sys.modules.get("numpy")
    if (
        _type_is_any(obj, (int, float, complex, bool, str, bytes, type(None), tuple, list, dict, set, frozenset))
        or isinstance(
            obj,
            (
                types.FunctionType,
                types.MethodType,
                types.BuiltinFunctionType,
                types.BuiltinMethodType,
                types.ModuleType,
                type,
            ),
        )
        or torch.is_tensor(obj)
        or (np_m is not None and isinstance(obj, (np_m.ndarray, np_m.generic)))
        or dataclasses.is_dataclass(obj)
    ):
        return False
    if _static_cls_attr(t_o, "__eq__", None) is not object.__eq__:
        return False
    try:
        od = object.__getattribute__(obj, "__dict__")
        if isinstance(od, dict):
            return True
    except AttributeError:
        pass
    for cls_mro in _safe_mro(obj):
        mro_d = _safe_cls_dict(cls_mro)
        slots = mro_d.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for sname in slots:
            if sname not in ("__dict__", "__weakref__") and isinstance(mro_d.get(sname), types.MemberDescriptorType):
                return True
    return False
