"""Strict decoding for JSON-RPC arguments. Missing and explicit null are distinct."""

from __future__ import annotations

import math
import os
from typing import Any


def _req_nonempty_str(args: dict[str, Any], key: str, default: str | None = None) -> str:
    val: Any = args.get(key, default)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"'{key}' must be a non-empty string, got {val!r}")
    return val.strip()


def _req_strict_bool(args: dict[str, Any], key: str, default: bool) -> bool:
    val: Any = args.get(key, default)
    if not isinstance(val, bool):
        raise ValueError(f"'{key}' must be a boolean, got {type(val).__name__}: {val!r}")
    return val


def _opt_strict_bool(args: dict[str, Any], key: str) -> bool | None:
    """Only omission inherits the solver's active policy; JSON null is an error."""
    return _req_strict_bool(args, key, False) if key in args else None


def _req_strict_int(
    args: dict[str, Any], key: str, default: int, *, min_val: int | None = None, max_val: int | None = None
) -> int:
    val: Any = args.get(key, default)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"'{key}' must be an integer, got {type(val).__name__}: {val!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"'{key}' must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"'{key}' must be <= {max_val}, got {val}")
    return val


def _req_strict_float(
    args: dict[str, Any],
    key: str,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    exclusive_min: bool = False,
) -> float:
    val: Any = args.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"'{key}' must be a finite number, got {type(val).__name__}: {val!r}")
    try:
        fv: float = float(val)
    except OverflowError as exc:
        raise ValueError(f"'{key}' must be finite, got overflowing integer") from exc
    if not math.isfinite(fv):
        raise ValueError(f"'{key}' must be finite, got {val!r}")
    if min_val is not None and ((fv <= min_val) if exclusive_min else (fv < min_val)):
        op: str = ">" if exclusive_min else ">="
        raise ValueError(f"'{key}' must be {op} {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"'{key}' must be <= {max_val}, got {fv}")
    return fv


def _opt_nonempty_str(args: dict[str, Any], key: str) -> str | None:
    return _req_nonempty_str(args, key) if key in args else None


def _opt_raw_str(args: dict[str, Any], key: str) -> str | None:
    if key not in args:
        return None
    v = args[key]
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{key} must be a non-empty string if provided")
    v_strip = v.strip()
    return v_strip if ("\n" not in v and "\r" not in v and os.path.isfile(v_strip)) else v


def _opt_str_or_map(args: dict[str, Any], key: str, *, raw_text: bool = False) -> str | dict[str, Any] | None:
    if key not in args:
        return None
    v = args[key]
    if isinstance(v, dict):
        if not v:
            raise ValueError(f"{key} must be a non-empty string or non-empty object if provided")
        return v
    if isinstance(v, str) and v.strip():
        v_strip = v.strip()
        if raw_text and ("\n" in v or "\r" in v or not os.path.isfile(v_strip)):
            return v
        return v_strip
    raise ValueError(f"{key} must be a non-empty string or non-empty object if provided")


def _opt_backend(args: dict[str, Any]) -> str | None:
    if "backend" not in args:
        return None
    bv = args["backend"]
    if isinstance(bv, str):
        bs = bv.strip().lower()
        if bs in ("cuda", "cpu", "mps"):
            return bs
        if bs.startswith("cuda:") and bs.split(":", 1)[1].isdigit():
            return f"cuda:{int(bs.split(':', 1)[1])}"
    raise ValueError(f"backend must be 'cuda', 'cpu', 'mps', or 'cuda:<idx>', got {bv!r}")


def _materialize_fx_inputs(raw_in: str) -> Any:
    from proofline.commands.verbs.arguments import _materialize_fx_cli_inputs

    return _materialize_fx_cli_inputs(raw_in, flag="'input_shape'")


def _opt_pos_float_list(args: dict[str, Any], key: str) -> list[float] | None:
    if key not in args:
        return None
    raw_l = args[key]
    if not isinstance(raw_l, list) or not raw_l:
        raise ValueError(f"'{key}' must be a non-empty list of finite positive numbers")
    out_l: list[float] = []
    for idx, item in enumerate(raw_l):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"'{key}[{idx}]' must be a finite positive number, got {item!r}")
        try:
            fv = float(item)
        except OverflowError as exc:
            raise ValueError(f"'{key}[{idx}]' must be finite, got overflowing integer") from exc
        if not math.isfinite(fv) or fv <= 0.0:
            raise ValueError(f"'{key}[{idx}]' must be finite and > 0, got {item!r}")
        out_l.append(fv)
    return out_l


def _reject_unknown_keys(args: dict[str, Any], allowed: set[str] | frozenset[str], tool_name: str) -> None:
    extra = sorted(k for k in args if k not in allowed)
    if extra:
        raise ValueError(f"{tool_name} received unsupported argument(s): {extra}")
