"""Hardware input boundary shared by device catalogs, calibration files and submission."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

from proofline.config import Catalog, catalog, settings

if TYPE_CHECKING:
    from proofline.hardware.devices import GPU


def _number(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a number, got {value!r}")
    try:
        converted: float = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{label} must be a number, got {value!r}") from exc
    if not math.isfinite(converted) or converted < 0 or (positive and converted == 0):
        sign: str = "positive" if positive else "nonnegative"
        raise ValueError(f"{label} must be finite and {sign}, got {value!r}")
    return converted


def _integer(value: Any, label: str, *, positive: bool = True) -> int:
    parsed: float = _number(value, label, positive=positive)
    number: int = int(parsed)
    if number != parsed:
        raise ValueError(f"{label} must be an integer, got {value!r}")
    return number


def _boolean(value: Any, label: str) -> bool:
    if value in (True, False):
        return bool(value)
    if isinstance(value, str) and value.lower() in ("true", "false", "0", "1"):
        return value.lower() in ("true", "1")
    raise ValueError(f"{label} must be a boolean, got {value!r}")


@dataclass(frozen=True)
class Calibration:
    warmup_iterations: int
    repetitions: int
    bandwidth_repetitions: int
    launch_elements: int
    max_gemm_iterations: int
    sfu_elements: int
    gemm_size: int
    vector_elements: int
    launch_iterations: int
    gemm_iterations: int
    bandwidth_iterations: int
    smem_per_sm_kb: float
    min_window_s: float
    chain_length: int
    eager_ratio: float
    min_graph_seconds: float
    # Backend-specific probes have no sample budget on other devices.
    register_elements: int = 0
    register_repetitions: int = 0
    graph_iterations: int = 0
    graph_repetitions: int = 0
    transfer_elements: int = 0
    transfer_iterations: int = 0
    transfer_repetitions: int = 0
    triton_warmup_ms: int = 0
    triton_min_repeat_ms: int = 0


def _calibration(key: str, row: Mapping[str, Any]) -> Calibration:
    values: dict[str, Any] = dict(row)
    for field, value in row.items():
        if field in ("smem_per_sm_kb", "min_window_s", "eager_ratio", "min_graph_seconds"):
            values[field] = _number(value, f"{key}.{field}")
        else:
            values[field] = _integer(
                value,
                f"{key}.{field}",
                positive=field not in ("warmup_iterations", "triton_warmup_ms"),
            )
    return Calibration(**values)


def _patterns(key: str, row: Mapping[str, Any]) -> tuple[str, ...]:
    tokens: Any = row.get("patterns")
    if key == "elem":
        raise ValueError("elem is reserved for unmatched operators")
    if (
        set(row) != {"patterns"}
        or not isinstance(tokens, (tuple, list))
        or not all(isinstance(t, str) and t for t in tokens)
    ):
        raise ValueError(f"{key}.patterns must be a list of operator names")
    return tuple(tokens)


@dataclass(frozen=True)
class AppleTopology:
    min_cores: int
    cores: int
    sram_bytes: float
    smem_per_sm_kb: float


def _apple(key: str, row: Mapping[str, Any]) -> AppleTopology:
    unknown: set[str] = set(row) - {f.name for f in fields(AppleTopology)}
    if unknown:
        raise ValueError(f"{key}: unknown Apple topology fields: {sorted(unknown)}")
    return AppleTopology(
        _integer(row["min_cores"], "min_cores", positive=False),
        _integer(row["cores"], "cores"),
        _number(row["sram_bytes"], "sram_bytes"),
        _number(row["smem_per_sm_kb"], "smem_per_sm_kb"),
    )


CALIBRATION: Catalog[Calibration] = Catalog("calibration", _calibration)
CALIBRATION_RULES: Catalog[tuple[str, ...]] = Catalog("calibration_rules", _patterns)
APPLE_TOPOLOGY: Catalog[AppleTopology] = Catalog("apple_topology", _apple)


def apple_topology(name: str, cores: int = 0) -> AppleTopology:
    """Prefer a reported SKU, using GPU core thresholds when measuring an unnamed SoC."""
    low: str = name.lower()
    return max(
        (v for k, v in APPLE_TOPOLOGY.items() if k in low or cores >= v.min_cores),
        key=lambda entry: entry.min_cores,
        default=APPLE_TOPOLOGY["base"],
    )


def apple_architecture(name: str) -> str:
    chip: re.Match[str] | None = re.search(r"\bm\d+\b", name.lower())
    return f"apple_{chip.group()}" if chip else "apple_mps"


def _infer_vendor(name: str, backend: str) -> str:
    if backend.startswith("mps") or "apple" in name:
        return "apple"
    if any(k in name for k in ("mi3", "mi2", "radeon", "amd", "instinct")):
        return "amd"
    if backend == "cpu" or "cpu" in name:
        return "cpu"
    return settings("hardware")["vendor"]


def _infer_apple_topology_defaults(low_name: str) -> tuple[int, float, float]:
    topology: AppleTopology = apple_topology(low_name)
    match: re.Match[str] | None = re.search(r"(\d+)-core\s+gpu", low_name)
    cores: int = int(match.group(1)) if match else topology.cores
    return cores or topology.cores, topology.sram_bytes, topology.smem_per_sm_kb


def _apply_isa_defaults(values: dict[str, Any], row: Mapping[str, Any]) -> None:
    """Derive capabilities from an explicit ISA when the input only lists rates.

    The architecture catalog owns instruction support. A specific SKU or
    backend may expose fewer capabilities, so supplied flags always win.
    """
    arch: str = values.get("arch", "").lower()
    if not arch or arch == "generic":
        return
    from proofline.hardware.arch_specs import ARCHITECTURES, ArchCapability

    cap: ArchCapability | None = ARCHITECTURES.get(arch)
    if cap is None:
        return
    if cap.vendor not in ("unknown", "generic"):
        values.setdefault("vendor", cap.vendor)
    if "sm_sram_bytes" not in values:
        values.setdefault("smem_per_sm_kb", cap.physical_smem_per_sm_kb)
    if cap.mma_atoms:
        if not row.get("tensor_gemm_dtype"):
            values.setdefault("supports_bf16", "bf16" in cap.mma_atoms)
        values.setdefault("supports_fp8", "fp8" in cap.mma_atoms)
        values.setdefault("supports_fp4", "fp4" in cap.mma_atoms)


def format_rates(
    values: Mapping[str, float] | Sequence[tuple[str, float]],
) -> tuple[tuple[str, float], ...]:
    """Accept an editable table or a JSON array from a previously saved session."""
    rates: dict[str, float] = {}
    for name, value in values.items() if isinstance(values, Mapping) else values:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("format_rates keys must be format names")
        key: str = name.strip().lower()
        if key in rates:
            raise ValueError(f"duplicate format_rates key: {key!r}")
        rates[key] = _number(value, f"format_rates.{key}", positive=True)
    return tuple(sorted(rates.items()))


_REQUIRED = frozenset({"F", "BW", "t", "tau_eager", "tau_graph"})
_BOOLEAN = frozenset({"unified_memory", "supports_bf16", "supports_fp8", "supports_fp4"})
_INTEGER = frozenset({"sm_count", "cluster_max_sms", "mxu_dim"})
_META = frozenset(
    {
        "device_name",
        "device",
        "backend",
        "tensor_gemm_dtype",
        "vram_unit",
        "vram_detected",
        "mps_recommended_max_gb",
    }
)


def _decode(key: str, row: Mapping[str, Any], *, measured: bool) -> GPU:
    from proofline.hardware.devices import GPU

    fields_by_name: set[str] = {field.name for field in fields(GPU)}
    # Standalone measurements carry extra telemetry (timing method, spreads,
    # software versions). A named device is declarative and catches typos.
    if not measured:
        unknown: set[str] = set(row) - fields_by_name - _META
        if unknown:
            raise ValueError(f"unknown device field(s): {sorted(unknown)}")
    if not ("t" in row or "tau_eager" in row):
        raise ValueError("missing required timing field 't' or 'tau_eager'")
    for required in ("F", "BW"):
        if required not in row:
            raise ValueError(f"missing required field {required!r}")
    values: dict[str, Any] = {}
    for field in fields_by_name.intersection(row):
        value: Any = row[field]
        if value is None and field not in _REQUIRED:
            continue
        if field in ("arch", "vendor", "name"):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a nonempty string")
            values[field] = value.strip()
        elif field == "format_rates":
            values[field] = value
        elif field in _BOOLEAN:
            values[field] = _boolean(value, field)
        elif field in _INTEGER:
            if field == "sm_count" and measured and value == 0:
                continue  # Older probes emitted zero when topology was unavailable.
            values[field] = _integer(value, field, positive=field != "mxu_dim")
        else:
            if measured and field in ("vram_gb", "usable_vram_gb") and value == 0:
                continue
            values[field] = _number(
                value, field, positive=field == "BW" or field == "F" or field.startswith("F_")
            )

    if (
        not {"vendor", "smem_per_sm_kb", "supports_bf16", "supports_fp8", "supports_fp4"}
        <= values.keys()
    ):
        _apply_isa_defaults(values, row)
    name: str = values.setdefault("name", str(row.get("device_name") or row.get("device") or key))
    backend: str = str(row.get("backend", "")).lower()
    vendor: str = values.setdefault("vendor", _infer_vendor(name.lower(), backend))
    if vendor == "apple":
        values.setdefault("arch", apple_architecture(name))
        cores: int
        sram: float
        shared: float
        cores, sram, shared = _infer_apple_topology_defaults(name.lower())
        values.setdefault("sm_count", cores)
        values.setdefault("sram_bytes", sram)
        if "sm_sram_bytes" not in values:
            values.setdefault("smem_per_sm_kb", shared)
        if "usable_vram_gb" not in values and row.get("mps_recommended_max_gb"):
            values["usable_vram_gb"] = _number(
                row["mps_recommended_max_gb"], "mps_recommended_max_gb"
            )
    if "sm_sram_bytes" in values:
        values.setdefault("smem_per_sm_kb", values["sm_sram_bytes"] / 1024.0)
    elif "smem_per_sm_kb" in values:
        values["sm_sram_bytes"] = values["smem_per_sm_kb"] * 1024.0
    if "t" not in values:
        values["t"] = values["tau_eager"]
    values.setdefault("tau_eager", values["t"])
    if "tau_graph" not in values:
        backend_key: str = backend.partition(":")[0]
        policy: Calibration = CALIBRATION[backend_key if backend_key in CALIBRATION else "cuda"]
        values["tau_graph"] = max(
            policy.min_graph_seconds, values["tau_eager"] * policy.eager_ratio
        )
    if values.setdefault("unified_memory", vendor == "apple"):
        values.setdefault("host_bw_gbs", values["BW"] / 1e9)
        values.setdefault("interconnect_bw_gbs", values["host_bw_gbs"])
    if row.get("tensor_gemm_dtype"):
        values.setdefault("supports_bf16", str(row["tensor_gemm_dtype"]).lower() == "bf16")
    if vendor != settings("hardware")["vendor"]:
        # A foreign backend needs its own explicit or ISA-derived capabilities.
        values.setdefault("supports_fp8", vendor == "nvidia")
    # Before v1.4.1 a detected capacity without a unit was decimal GB.
    unit: str = str(row.get("vram_unit") or "").lower()
    if "vram_gb" in values and (
        unit in ("decimal_gb", "gb_1e9") or (not unit and row.get("vram_detected") is True)
    ):
        values["vram_gb"] = round(values["vram_gb"] * 1e9 / 1024**3, 2)
    device: GPU = GPU(**values)
    # This provenance describes the enclosing declaration. A replaced dataclass
    # is a user-supplied scenario and intentionally starts with a fresh origin.
    object.__setattr__(device, "_resource_source", "profile" if measured else f"catalog:{key}")
    return device


def decode_device(key: str, row: Mapping[str, Any]) -> GPU:
    return _decode(key, row, measured=False)


def decode_profile(
    raw: Mapping[str, Any], *, source: str = "<profile>"
) -> tuple[GPU, float, dict[str, Any] | None]:
    """Load a measurement or overlay it on a named device without mutating its catalog."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"profile {source!r}: expected a JSON object")
    try:
        parent: Any = raw.get("extends")
        parameters: Mapping[str, Any] = raw
        if parent is not None:
            parameters = {**catalog("devices")[parent], **raw}
        gpu: GPU = _decode("Custom-Device", parameters, measured=True)
        offset: Any = raw.get("a0", 0.0)
        if isinstance(offset, bool) or not math.isfinite(float(offset)):
            raise ValueError("a0 must be finite")
        return gpu, float(offset), raw.get("costs")
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise ValueError(f"profile {source!r}: {exc}") from exc
