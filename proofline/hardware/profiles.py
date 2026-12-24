"""Hardware input boundary shared by device catalogs, calibration files and submission."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

from proofline.config import Catalog, catalog, settings
from proofline.hardware.memory_tier import MemoryTier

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


_TIER_CLASSES = frozenset({"on_chip_local", "shared_cache", "main_memory", "host_interconnect"})
_MEMORY_TIER_FIELDS = frozenset(
    {
        "level_name",
        "capacity_per_domain_bytes",
        "bandwidth_bps",
        "num_domains",
        "inclusive_with_inner",
        "peer_group_size",
        "persists_across_launches",
        "non_inclusive_storage",
        "tier_class",
        "latency_s",
        "q_half_bytes",
        "sub_ports_per_domain",
    }
)


def decode_memory_tiers(
    raw: Any, *, label: str = "memory_tiers"
) -> tuple[MemoryTier, ...]:
    """Validate and decode a sequence of K-tier MemoryTier entries from JSON or objects."""
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError(f"{label} must be a sequence of MemoryTier mappings")
    tiers: list[MemoryTier] = []
    for idx, entry in enumerate(raw):
        if isinstance(entry, MemoryTier):
            tiers.append(entry)
            continue
        if not isinstance(entry, Mapping):
            raise ValueError(f"{label}[{idx}] must be a mapping")
        unknown = set(entry) - _MEMORY_TIER_FIELDS
        if unknown:
            raise ValueError(f"{label}[{idx}]: unknown field(s): {sorted(unknown)}")
        level_name = entry.get("level_name")
        if not isinstance(level_name, str) or not level_name.strip():
            raise ValueError(f"{label}[{idx}].level_name must be a nonempty string")
        cap_raw = entry.get("capacity_per_domain_bytes")
        if cap_raw is None or (isinstance(cap_raw, str) and cap_raw.lower() in ("inf", "infinity")):
            cap = math.inf
        elif isinstance(cap_raw, float) and math.isinf(cap_raw) and cap_raw > 0:
            cap = math.inf
        else:
            cap = _number(cap_raw, f"{label}[{idx}].capacity_per_domain_bytes", positive=False)
        bw = _number(entry.get("bandwidth_bps", 0.0), f"{label}[{idx}].bandwidth_bps", positive=False)
        tier_class = str(entry.get("tier_class", "main_memory"))
        if tier_class not in _TIER_CLASSES:
            raise ValueError(
                f"{label}[{idx}].tier_class must be one of {sorted(_TIER_CLASSES)}, got {tier_class!r}"
            )
        tiers.append(
            MemoryTier(
                level_name=level_name.strip(),
                capacity_per_domain_bytes=cap,
                bandwidth_bps=bw,
                num_domains=_integer(entry.get("num_domains", 1), f"{label}[{idx}].num_domains"),
                inclusive_with_inner=_boolean(
                    entry.get("inclusive_with_inner", False),
                    f"{label}[{idx}].inclusive_with_inner",
                ),
                peer_group_size=_number(
                    entry.get("peer_group_size", 1.0),
                    f"{label}[{idx}].peer_group_size",
                    positive=True,
                ),
                persists_across_launches=_boolean(
                    entry.get("persists_across_launches", True),
                    f"{label}[{idx}].persists_across_launches",
                ),
                non_inclusive_storage=_boolean(
                    entry.get("non_inclusive_storage", False),
                    f"{label}[{idx}].non_inclusive_storage",
                ),
                tier_class=tier_class,  # type: ignore[arg-type]
                latency_s=_number(entry.get("latency_s", 0.0), f"{label}[{idx}].latency_s"),
                q_half_bytes=_number(entry.get("q_half_bytes", 0.0), f"{label}[{idx}].q_half_bytes"),
                sub_ports_per_domain=_integer(
                    entry.get("sub_ports_per_domain", 1), f"{label}[{idx}].sub_ports_per_domain"
                ),
            )
        )
    return tuple(tiers)


def encode_memory_tiers(tiers: Sequence[MemoryTier | Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Serialize K-tier MemoryTier entries to strict JSON-safe dicts (`inf` -> `None`)."""
    decoded = decode_memory_tiers(tiers)
    out: list[dict[str, Any]] = []
    for t in decoded:
        cap: float | None = (
            None if math.isinf(t.capacity_per_domain_bytes) else float(t.capacity_per_domain_bytes)
        )
        out.append(
            {
                "level_name": t.level_name,
                "capacity_per_domain_bytes": cap,
                "bandwidth_bps": float(t.bandwidth_bps),
                "num_domains": int(t.num_domains),
                "inclusive_with_inner": bool(t.inclusive_with_inner),
                "peer_group_size": float(t.peer_group_size),
                "persists_across_launches": bool(t.persists_across_launches),
                "non_inclusive_storage": bool(t.non_inclusive_storage),
                "tier_class": t.tier_class,
                "latency_s": float(t.latency_s),
                "q_half_bytes": float(t.q_half_bytes),
                "sub_ports_per_domain": int(t.sub_ports_per_domain),
            }
        )
    return out


def decode_l2_calibration(raw: Any, *, label: str = "l2_calibration") -> dict[str, Any] | None:
    """Validate an optional 5-DOF Log-MAP L2 calibration block in a hardware profile."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} must be a JSON object")
    theta_raw = raw.get("theta")
    if (
        not isinstance(theta_raw, Sequence)
        or isinstance(theta_raw, (str, bytes))
        or len(theta_raw) != 5
    ):
        raise ValueError(f"{label}.theta must be a 5-element numeric list")
    theta: list[float] = []
    for i, v in enumerate(theta_raw):
        if isinstance(v, bool):
            raise ValueError(f"{label}.theta[{i}] must be a number, got {v!r}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"{label}.theta[{i}] must be finite, got {v!r}")
        theta.append(fv)

    cov_raw = raw.get("cov")
    if cov_raw is None:
        cov = [0.0] * 25
    else:
        if (
            not isinstance(cov_raw, Sequence)
            or isinstance(cov_raw, (str, bytes))
            or len(cov_raw) != 25
        ):
            raise ValueError(f"{label}.cov must be a 25-element numeric list")
        cov = []
        for i, v in enumerate(cov_raw):
            if isinstance(v, bool):
                raise ValueError(f"{label}.cov[{i}] must be a number, got {v!r}")
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"{label}.cov[{i}] must be finite, got {v!r}")
            cov.append(fv)

    p_cm = _number(raw.get("p_cm", 2.0), f"{label}.p_cm", positive=True)
    p_mem = _number(raw.get("p_mem", 8.0), f"{label}.p_mem", positive=True)
    if p_cm < 1.0 or p_mem < 1.0:
        raise ValueError(f"{label}.p_cm and p_mem must be >= 1.0")
    sigma_res = _number(raw.get("sigma_res", 0.1533), f"{label}.sigma_res", positive=False)
    paired_corr_scale = _number(
        raw.get("paired_corr_scale", 1.1), f"{label}.paired_corr_scale", positive=True
    )
    reg_lambda = _number(raw.get("reg_lambda", 0.03), f"{label}.reg_lambda", positive=False)
    out: dict[str, Any] = {
        "schema_version": _integer(raw.get("schema_version", 1), f"{label}.schema_version"),
        "theta": theta,
        "cov": cov,
        "p_cm": p_cm,
        "p_mem": p_mem,
        "reg_lambda": reg_lambda,
        "sigma_res": sigma_res,
        "paired_corr_scale": paired_corr_scale,
    }
    for opt_float in ("theta_min", "theta_max", "span_min", "span_max", "train_mape_pct", "group_loo_mape_pct"):
        if opt_float in raw and raw[opt_float] is not None:
            fv = float(raw[opt_float])
            if isinstance(raw[opt_float], bool) or not math.isfinite(fv):
                raise ValueError(f"{label}.{opt_float} must be finite")
            out[opt_float] = fv
    for opt_int in ("n_samples", "n_groups", "iterations"):
        if opt_int in raw and raw[opt_int] is not None:
            out[opt_int] = _integer(raw[opt_int], f"{label}.{opt_int}", positive=False)
    if "converged" in raw and raw["converged"] is not None:
        out["converged"] = _boolean(raw["converged"], f"{label}.converged")
    return out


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
        elif field == "memory_tiers":
            values[field] = decode_memory_tiers(value)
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


def decode_profile_extended(
    raw: Mapping[str, Any], *, source: str = "<profile>"
) -> tuple[
    GPU,
    float,
    dict[str, Any] | None,
    dict[str, Any] | None,
    tuple[MemoryTier, ...] | None,
]:
    """Load a measurement profile along with optional L2 calibration and K-tier memory hierarchy."""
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
        l2_cal = (
            decode_l2_calibration(raw["l2_calibration"])
            if "l2_calibration" in raw and raw["l2_calibration"] is not None
            else None
        )
        tiers = (
            decode_memory_tiers(raw["memory_tiers"])
            if "memory_tiers" in raw and raw["memory_tiers"] is not None
            else None
        )
        return gpu, float(offset), raw.get("costs"), l2_cal, tiers
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise ValueError(f"profile {source!r}: {exc}") from exc


def decode_profile(
    raw: Mapping[str, Any], *, source: str = "<profile>"
) -> tuple[GPU, float, dict[str, Any] | None]:
    """Load a measurement or overlay it on a named device without mutating its catalog."""
    gpu, offset, costs, _, _ = decode_profile_extended(raw, source=source)
    return gpu, offset, costs
