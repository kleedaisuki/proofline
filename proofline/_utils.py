"""Shared lightweight validation, device resolution, and JSON-hygiene helpers (zero heavy deps)."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from typing import Any

from proofline.hardware.devices import GPU, GPU_PRESETS, parse_device_spec


def ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


def require_pos_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return int(val)


def strict_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
    allow_integral: bool = True,
) -> int:
    iv: int
    if type(val) is int:
        iv = val
    else:
        if isinstance(val, bool) or not isinstance(
            val, numbers.Integral if allow_integral else int
        ):
            raise ValueError(
                f"{name} must be an integer, got {type(val).__name__}: {val!r}"
            )
        iv = int(val)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {iv}")
    return iv


def strict_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    exclusive_min: bool | float | None = None,
) -> float:
    if type(val) not in (int, float) and (
        isinstance(val, bool) or not isinstance(val, numbers.Real)
    ):
        raise ValueError(
            f"{name} must be a finite number, got {type(val).__name__}: {val!r}"
        )
    fv: float = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if isinstance(exclusive_min, bool):
        if min_val is not None and (
            (fv <= min_val) if exclusive_min else (fv < min_val)
        ):
            op = ">" if exclusive_min else ">="
            raise ValueError(f"{name} must be {op} {min_val}, got {fv}")
    else:
        if min_val is not None and fv < min_val:
            raise ValueError(f"{name} must be >= {min_val}, got {fv}")
        if exclusive_min is not None and fv <= exclusive_min:
            raise ValueError(f"{name} must be > {exclusive_min}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {fv}")
    return fv


def strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a boolean, got {type(val).__name__}: {val!r}")
    return val


def opt_finite_nonneg(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        fv = float(val)
    except OverflowError:
        return None
    if not math.isfinite(fv) or fv < 0.0:
        return None
    return fv


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return str(obj)


def resolve_gpu(
    gpu: GPU | str | None,
    *,
    default: str | None = None,
    single_only: bool = False,
    caller: str = "device",
    type_error_on_other: bool = False,
) -> GPU:
    if gpu is None and default is not None:
        return GPU_PRESETS[default]
    if isinstance(gpu, GPU):
        return gpu
    if isinstance(gpu, str):
        if not gpu.strip():
            raise ValueError(
                f"gpu must be a non-empty preset string or GPU instance, got {gpu!r}"
            )
        dev, n_gpu = parse_device_spec(gpu.strip())
        if single_only and n_gpu != 1:
            raise ValueError(
                f"{caller} expects a single-GPU preset, got multi-GPU spec {gpu!r} (n_gpu={n_gpu})"
            )
        return dev
    if type_error_on_other and not isinstance(gpu, bool):
        raise TypeError(
            f"{caller} must be a GPU instance, preset string, or None, got {type(gpu).__name__}"
        )
    raise ValueError(f"{caller} must be a GPU instance or preset string, got {gpu!r}")
