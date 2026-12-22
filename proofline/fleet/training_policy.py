"""Scoped training assumptions. Optimizer state is expressed per trainable parameter."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, TypeVar, cast

from proofline._utils import strict_bool, strict_float, strict_int
from proofline.config import Catalog, effective_settings, settings
from proofline.hardware.devices import GPU, parse_device_spec


@dataclass(frozen=True)
class Optimizer:
    state_bytes: float
    flops: float
    update: bool = True

    def costs(self, element: float, master_fp32: bool) -> tuple[float, float, float]:
        if not self.update:
            return 0.0, 0.0, 0.0
        master: float = 4.0 if master_fp32 and element < 4 else 0.0
        state: float = self.state_bytes + master
        # The master copy is updated in place; only write the downcast compute parameter.
        traffic: float = 2 * state + max(2.0, element) + (element if master else 2 * element)
        return state, traffic, self.flops


@dataclass(frozen=True)
class Concurrency:
    fallback_host_gbs: float
    unified_spill_gbs: float
    context_mib: float
    unified_context_mib: float
    packing_min_gain: float
    serial_tolerance: float
    gemm_tile: int
    activation_fraction: float
    unfused_update_factor: float
    clip_flops: float
    llm_unit_fractions: tuple[float, float, float]
    llm_eager_factor: float
    decode_small_batch: int
    small_occupancy: float
    full_occupancy: float
    min_residual_fraction: float
    min_residual_gib: float
    l2_contention_ratio: float


@dataclass(frozen=True)
class Saturation:
    default_optimizer: str
    eager_update_launches: int
    fused_update_launches: int
    candidate_batches: tuple[int, ...]
    target_fraction: float
    reference_ratio: float
    probe_ratio: float
    remat_min_keep: float
    remat_max_keep: float
    remat_work_ratio: float
    remat_extra_traffic: float
    remat_min_gain: float
    packing_max_jobs: int
    sync_us: float
    clip_traffic_ratio: float
    optimizer_traffic_ratio: float
    pageable_bandwidth_fraction: float
    pageable_overhead_us: float
    compile_threshold_us: float
    optimizer_threshold_us: float
    packing_threshold_pct: float


@dataclass(frozen=True)
class Adapter:
    grpo_gpu: str | None
    base_bytes: Mapping[str, float]
    quantized_threshold: float
    fallback_adapter_fraction: float
    remat_activation_fraction: float
    remat_streams_per_layer: float
    scratch_streams: float
    saved_streams_per_layer: float
    full_update_ratio: float
    rollout_threshold_pct: float


_Row = TypeVar("_Row", Optimizer, Concurrency, Saturation, Adapter)
_Policy = Concurrency | Saturation | Adapter


def _decode(cls: type[_Row], name: str, values: Mapping[str, Any]) -> _Row:
    try:
        row: _Row = cls(**values)
    except TypeError as cause:
        raise ValueError(f"{name}: {cause}") from cause
    for field in fields(row):
        key: str = field.name
        path: str = f"{name}.{key}"
        value: Any = getattr(row, key)
        if field.type == "str" and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{path} must be a nonempty string")
        if field.type == "float":
            cap: float | None = None
            if key.endswith(("_fraction", "_occupancy", "_keep")):
                cap = 1.0
            elif key.endswith("_pct"):
                cap = 100.0
            strict_float(value, path, min_val=0.0, max_val=cap)
        elif field.type == "int":
            strict_int(value, path, min_val=1)
    if isinstance(row, Optimizer):
        strict_bool(row.update, f"{name}.update")
    elif isinstance(row, Concurrency):
        shares: tuple[float, ...] = row.llm_unit_fractions
        if (
            not isinstance(shares, tuple)
            or len(shares) != 3
            or not math.isclose(
                sum(strict_float(v, f"{name}.llm_unit_fractions", min_val=0.0) for v in shares),
                1.0,
            )
        ):
            raise ValueError(f"{name}.llm_unit_fractions must contain three shares summing to one")
    elif isinstance(row, Saturation):
        if row.default_optimizer not in optimizers:
            raise ValueError(f"{name}.default_optimizer references unknown optimizer {row.default_optimizer!r}")
        batches: tuple[int, ...] = row.candidate_batches
        if (
            not isinstance(batches, tuple)
            or not batches
            or tuple(sorted({strict_int(v, f"{name}.candidate_batches", min_val=1) for v in batches}))
            != batches
        ):
            raise ValueError(f"{name}.candidate_batches must be strictly increasing")
        if row.remat_min_keep > row.remat_max_keep:
            raise ValueError(f"{name}.remat_min_keep exceeds remat_max_keep")
        strict_float(
            row.pageable_bandwidth_fraction,
            f"{name}.pageable_bandwidth_fraction",
            exclusive_min=0.0,
        )
    elif isinstance(row, Adapter):
        if row.grpo_gpu is not None and (not isinstance(row.grpo_gpu, str) or not row.grpo_gpu.strip()):
            raise ValueError(f"{name}.grpo_gpu must name a GPU or be null")
        if not isinstance(row.base_bytes, Mapping) or "bf16" not in row.base_bytes:
            raise ValueError(f"{name}.base_bytes must define bf16")
        for fmt, size in row.base_bytes.items():
            strict_float(size, f"{name}.base_bytes.{fmt}", exclusive_min=0.0)
    return row


def _policy(name: str, values: Mapping[str, Any]) -> _Policy:
    if name == "concurrency":
        return _decode(Concurrency, name, values)
    if name == "saturation":
        return _decode(Saturation, name, values)
    if name == "lora":
        return _decode(Adapter, name, values)
    raise ValueError(f"Unknown training domain {name!r}")


optimizers: Catalog[Optimizer] = Catalog("optimizers", lambda name, row: _decode(Optimizer, name, row))
policies: Catalog[_Policy] = Catalog("training", _policy)


def concurrency() -> Concurrency:
    return cast(Concurrency, policies["concurrency"])


def saturation() -> Saturation:
    return cast(Saturation, policies["saturation"])


def adapter() -> Adapter:
    return cast(Adapter, policies["lora"])


def plan_devices(gpu: GPU | str | None, *, fallback: str | None = None) -> tuple[GPU, int]:
    """Keep the plan's rank count until the workload has decided how to use it."""
    if gpu is None:
        gpu = settings("plan")["gpu"]
    if gpu is None:
        gpu = fallback if fallback is not None else settings("analysis")["gpu"]
    return parse_device_spec(gpu)


def plan_dtype() -> str:
    return effective_settings("plan")["dtype"]


def default_packing_mode() -> str:
    mode: str = settings("fleet_api")["packing_mode"]
    if mode not in ("multiprocess", "shared_process_packed"):
        raise ValueError("defaults.fleet_api.packing_mode must be multiprocess or shared_process_packed")
    return mode


def validate_catalogs() -> None:
    from proofline.config.validation import validate_device_reference

    default_packing_mode()
    fallback: str | None = adapter().grpo_gpu
    if fallback is not None:
        try:
            validate_device_reference(fallback)
        except (ValueError, OSError) as exc:
            raise ValueError(f"catalogs.training.lora.grpo_gpu: {exc}") from exc
