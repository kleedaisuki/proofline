"""Normalize tri-state schedule claims, retaining the scope of each prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .values import _fmt_val_safe, _valid_pct_domain, _valid_regs_domain


@dataclass(frozen=True)
class Predictions:
    """Missing and explicitly false claims are distinct throughout reconciliation."""

    occ_pct: float | None
    regs: int | None
    zero_spills: bool | None
    vec_128: bool | None
    tma_loads: bool | None
    async_gmem_loads: bool | None
    gmem_coalesced: bool | None
    binding: str | None
    smem_cf_kernel: bool | None
    smem_swizzle_only: bool | None


def _flag(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def predictions(best: dict[str, Any] | None, rejection_warnings: list[str]) -> Predictions:
    schedule: dict[str, Any] = best if best is not None else {}
    vectorized: bool | None = _flag(schedule.get("predicted_gmem_vector_128_plus"))
    width: Any = schedule.get("vector_load_bytes")
    if width is not None:
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            rejection_warnings.append(
                f"invalid plan prediction vector_load_bytes={_fmt_val_safe(width)} "
                "(must be positive int); ignoring width prediction."
            )
        elif vectorized is not None and vectorized != (width >= 16):
            rejection_warnings.append(
                f"contradictory plan predictions: predicted_gmem_vector_128_plus={vectorized} "
                f"vs vector_load_bytes={_fmt_val_safe(width)}; vectorization verdict withheld."
            )
            vectorized = None
        else:
            vectorized = width >= 16

    conflict_free: bool | None = _flag(schedule.get("predicted_kernel_wide_smem_conflict_free"))
    legacy: bool | None = _flag(schedule.get("smem_bank_conflict_free"))
    if conflict_free is None:
        conflict_free = legacy
    elif legacy is not None and legacy != conflict_free:
        rejection_warnings.append(
            f"contradictory plan predictions: predicted_kernel_wide_smem_conflict_free={conflict_free} "
            f"vs smem_bank_conflict_free={legacy}; SMEM conflict verdict withheld."
        )
        conflict_free = None
    # A local swizzle is evidence about one tile, not a kernel-wide promise.
    bank_audit: Any = schedule.get("smem_bank_audit")
    swizzle: bool | None = (
        _flag(bank_audit.get("xor_swizzle_conflict_free")) if isinstance(bank_audit, dict) else None
    )
    binding: Any = schedule.get("binding")
    return Predictions(
        occ_pct=_valid_pct_domain(schedule.get("occupancy_pct")),
        regs=_valid_regs_domain(schedule.get("est_regs_per_thread")),
        zero_spills=_flag(schedule.get("predicted_zero_spills")),
        vec_128=vectorized,
        tma_loads=_flag(schedule.get("predicted_tma_loads")),
        async_gmem_loads=_flag(schedule.get("predicted_async_gmem_loads")),
        gmem_coalesced=_flag(schedule.get("predicted_gmem_coalesced")),
        binding=binding.strip() if isinstance(binding, str) and binding.strip() else None,
        smem_cf_kernel=conflict_free,
        smem_swizzle_only=swizzle,
    )
