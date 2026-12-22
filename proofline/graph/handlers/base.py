"""Contracts shared between custom dispatch and semantic shape handlers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from proofline._compat import publish_records

from ..aten import _tensor_nbytes
from ..operator_policy import CustomPolicy


@dataclass(frozen=True)
class CustomOpCost:
    """Analytical hardware work and memory traffic for a single fused custom operator."""

    name: str
    kind: str = "custom"
    flops_fwd: float = 0.0
    bytes_read: int | None = None
    bytes_write: int | None = None
    kernels: int = 1
    serial_steps: float = 1.0
    bwd_dx_ratio: float = 2.0
    bwd_dw_ratio: float = 0.5
    sram_hk_bytes_fwd: float | None = None
    unit_flops: dict[str, float] | None = None
    is_builtin_aten: bool = False
    extra_attrs: dict[str, Any] | None = None


@dataclass(frozen=True)
class CustomOpSpec:
    """Specification for intercepting a custom Python/CUDA/Triton callable during meta tracing."""

    name: str
    meta_fn: Callable[..., Any]
    cost_fn: Callable[..., CustomOpCost]
    match_names: tuple[str, ...] = ()
    ref_fn: Callable[..., Any] | None = None


def _dedup_tensor_bytes(tensors: Sequence[torch.Tensor]) -> int:
    seen: dict[int, int] = {}
    for t in tensors:
        try:
            key: int = (
                int(t.untyped_storage()._cdata) if t.device.type != "meta" else id(t)
            )
        except (RuntimeError, AttributeError, NotImplementedError):
            key = id(t)
        nb: int = _tensor_nbytes(t)
        seen[key] = max(seen.get(key, 0), nb)
    return sum(seen.values())


def modeled_cost(
    policy: CustomPolicy,
    *,
    kind: str,
    flops_fwd: float,
    bytes_read: int,
    bytes_write: int,
    unit_flops: dict[str, float] | None = None,
    is_builtin_aten: bool = False,
    extra_attrs: dict[str, Any] | None = None,
) -> CustomOpCost:
    return CustomOpCost(
        name=policy.name,
        kind=kind,
        flops_fwd=flops_fwd,
        bytes_read=bytes_read,
        bytes_write=bytes_write,
        kernels=policy.kernels,
        serial_steps=policy.serial_steps,
        bwd_dx_ratio=policy.bwd_dx_ratio,
        bwd_dw_ratio=policy.bwd_dw_ratio,
        unit_flops=unit_flops,
        is_builtin_aten=is_builtin_aten,
        extra_attrs=extra_attrs,
    )


publish_records("proofline.custom_ops", CustomOpCost, CustomOpSpec)
