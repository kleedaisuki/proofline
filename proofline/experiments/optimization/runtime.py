"""Normalization, device resolution and durable session writes."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

from proofline._utils import strict_int as _strict_int_shared
from proofline.hardware.calibrate import load_profile
from proofline.hardware.devices import GPU, parse_device_spec


def evidence_source(
    value: str | Path | Mapping[str, Any] | None,
) -> str | Path | dict[str, Any] | None:
    """The evidence reader distinguishes decoded reports from paths by concrete dict type."""
    if isinstance(value, dict):
        return value
    return dict(value) if isinstance(value, Mapping) else value


def as_mapping(value: object) -> Mapping[str, object]:
    """Treat missing report fields and legacy non-table settings as an empty mapping."""
    return value if isinstance(value, Mapping) else {}


@runtime_checkable
class _Indexed(Protocol):
    """Python also accepts sequences implementing just the integer indexing protocol."""

    def __getitem__(self, index: int, /) -> object: ...


def option_values(value: object, key: str) -> tuple[object, ...]:
    if isinstance(value, Iterable) or isinstance(value, _Indexed):
        return tuple(iter(value))
    raise ValueError(f"{key} must be a sequence, got {value!r}")


def _finite_pos(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number > 0, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0, got {val!r}")
    return fv


def _finite_nonneg(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0, got {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or fv < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0, got {val!r}")
    return fv


def _strict_int(
    val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None
) -> int:
    return _strict_int_shared(val, name, min_val=min_val, max_val=max_val, allow_integral=False)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(_sanitize_json(dict(payload)), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, str(path))
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _resolve_gpu_device(gpu: GPU | str | Path) -> GPU:
    if isinstance(gpu, GPU):
        return gpu
    if isinstance(gpu, Path):
        loaded, _a0, _costs = load_profile(str(gpu))
        return loaded
    if isinstance(gpu, str):
        s = gpu.strip()
        if not s:
            raise ValueError("gpu specification must be a non-empty string, Path, or GPU instance")
        if s.lower().endswith(".json") and Path(s).is_file():
            loaded, _a0, _costs = load_profile(s)
            return loaded
        dev, n_gpu = parse_device_spec(s)
        if n_gpu != 1:
            raise ValueError(f"autoloop targets a single device (got {n_gpu}x in {gpu!r})")
        return dev
    raise TypeError(f"gpu must be GPU, preset name, or profile JSON path, got {type(gpu).__name__}")


def _serialize_gpu_profile(gpu_obj: GPU) -> dict[str, Any]:
    return _sanitize_json(dataclasses.asdict(gpu_obj))


def _gpu_from_serialized_dict(raw: Mapping[str, Any]) -> GPU | None:
    try:
        valid_fields = {f.name for f in dataclasses.fields(GPU)}
        kwargs = {k: v for k, v in raw.items() if k in valid_fields}
        if not kwargs.get("name"):
            return None
        return GPU(**kwargs)
    except Exception:
        return None


def _normalize_bound_label(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if not s:
        return "unknown"
    s_norm = re.sub(r"[-_]+", " ", s)
    if "mem" in s_norm or "hbm" in s_norm or "bw" in s_norm or "band" in s_norm or "l2" in s_norm:
        return "memory"
    if "compute" in s_norm or "flop" in s_norm or "tensor core" in s_norm or s_norm == "tensor":
        return "compute"
    if "sfu" in s_norm:
        return "sfu"
    if "launch" in s_norm or "serial" in s_norm or "eager" in s_norm or "latency" in s_norm:
        return "launch"
    return s
