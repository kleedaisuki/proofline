"""Shared domain validation, exact count conversions and admission."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Hashable, Mapping
from functools import lru_cache, wraps
from typing import Any, Callable, ParamSpec, Protocol, Sequence, TypeGuard

from proofline._native import nongemm, occupancy
from proofline._utils import ceil_div as _ceil_div
from proofline.config import current_config
from proofline.hardware.devices import (
    GPU,
)
from proofline.scheduling.defaults import ScheduleDefaults


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {val!r}")
    return val


def _require_str(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string, got {val!r}")
    return val.strip()


def _safe_float(val: int | float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite real number (not bool), got {val!r}")
    try:
        out: float = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds IEEE-754 float64 representable range") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} produced non-finite float value {out!r}")
    return out


def _safe_fsum(vals: Sequence[float], name: str) -> float:
    """Sum floats with `math.fsum`, converting float64 overflow/non-finite results to ValueError."""
    try:
        out: float = math.fsum(vals)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds IEEE-754 float64 representable range") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} produced non-finite float value {out!r}")
    return out


def _safe_int_ratio(num: int, den: int, name: str) -> float:
    """Exact Python int/int division converted cleanly to finite float64 (avoids intermediate float(int) overflow)."""
    if den <= 0:
        raise ValueError(f"{name} denominator must be positive, got {den!r}")
    try:
        out: float = num / den
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds IEEE-754 float64 representable range") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} produced non-finite float value {out!r}")
    return out


def _assert_finite_json(report: dict[str, Any]) -> dict[str, Any]:
    try:
        json.dumps(report, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Non-finite or non-JSON-serializable solver output: {exc}") from exc
    return report


def _resolve_gpu(device: GPU | str | None) -> GPU:
    return ScheduleDefaults().device(device)


def _validate_device_numbers(
    dev: GPU, dk: str
) -> tuple[int, float, float, float, float, float, float]:
    """Validate finite, physically valid device constants (never clamping NaN or negatives silently)."""
    raw_sm: Any = getattr(dev, "sm_count", None)
    if isinstance(raw_sm, bool) or not isinstance(raw_sm, int) or raw_sm <= 0:
        raise ValueError(f"device.sm_count must be a positive integer, got {raw_sm!r}")
    f_tc: float = _safe_float(dev.peak_flops(dk), "device.peak_flops")
    raw_fp32: Any = getattr(dev, "F_fp32", None)
    f_fp32: float = _safe_float(
        raw_fp32 if raw_fp32 is not None else dev.peak_flops("fp32"), "device.fp32_flops"
    )
    f_sfu: float = _safe_float(dev.sfu_flops(), "device.sfu_flops")
    bw: float = _safe_float(dev.BW, "device.BW")
    tau_g: float = _safe_float(dev.tau_graph, "device.tau_graph")
    l2_b: float = _safe_float(dev.l2_bytes, "device.l2_bytes")
    for nm, v in (
        ("peak_flops", f_tc),
        ("fp32_flops", f_fp32),
        ("sfu_flops", f_sfu),
        ("BW", bw),
    ):
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"device.{nm} must be finite and > 0, got {v!r}")
    # Zero cache capacity is the generic device contract: every second
    # pass goes back to memory. Bandwidth remains a positive divisor.
    if l2_b < 0.0:
        raise ValueError(f"device.l2_bytes must be nonnegative, got {l2_b!r}")
    if tau_g < 0.0:
        raise ValueError(f"device.tau_graph must be finite and >= 0, got {tau_g!r}")
    return int(raw_sm), f_tc, f_fp32, f_sfu, bw, tau_g, l2_b


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _sm_load_balance_eff(cta_count: int, n_sm: int) -> tuple[int, float]:
    """Return `(sm_waves, sm_wave_eff)` without artificially penalizing high-occupancy kernels."""
    if cta_count <= 0:
        return 0, 1.0
    waves: int = _ceil_div(cta_count, n_sm)
    return waves, float(cta_count) / float(waves * n_sm)


def _admit(
    limits: occupancy.Limits,
    supported: bool,
    registers: int,
    threads: int,
    size: int,
) -> tuple[bool, int | None, float | None, str, int | None]:
    valid, ctas, pct, limiter, cliff = nongemm.admit(limits, registers, threads, size)
    return (
        valid,
        ctas if supported else None,
        round(pct, 1) if supported else None,
        limiter,
        cliff or None,
    )


_Args = ParamSpec("_Args")
_Report = dict[str, Any]


class _PlanLookup(Protocol):
    def __call__(self, *args: Hashable, **kwargs: Hashable) -> _Report: ...


def _cacheable_options(options: Mapping[str, object]) -> TypeGuard[Mapping[str, Hashable]]:
    try:
        if options:
            hash(tuple(options.items()))
        return True
    except TypeError:
        return False


def _cached_plan(solve: Callable[_Args, _Report]) -> Callable[_Args, _Report]:
    """Scope cached plans to the policy, layout, precision and hardware snapshot."""

    def factory() -> _PlanLookup:
        return lru_cache(maxsize=256, typed=True)(solve)

    @wraps(solve)
    def run(*args: _Args.args, **kwargs: _Args.kwargs) -> _Report:
        # Legacy callers may supply a GPU subclass with mutable metadata.
        # Only skip caching on unhashable input; never retry failed kernels.
        try:
            hash(args)
        except TypeError:
            return solve(*args, **kwargs)
        if not _cacheable_options(kwargs):
            return solve(*args, **kwargs)
        cached: _PlanLookup = current_config().memoize(factory)
        return copy.deepcopy(cached(*args, **kwargs))

    return run
