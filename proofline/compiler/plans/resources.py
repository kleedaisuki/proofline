"""Combine validated kernel contracts with per-stage resource estimates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from proofline._native import resource_wall
from proofline.compiler.plans.policy import Footprint, Launch, Pipeline, current_policy
from proofline.compiler.plans.quantities import (
    _fr_to_float,
    _opt_exact_nonneg,
)
from proofline.compiler.plans.stages import Stages
from proofline.hardware.arch_specs import ArchCapability, _occupancy_limits
from proofline.hardware.devices import GPU


def estimate_footprint(
    family: str, capacity: float, policy: Pipeline | None = None
) -> tuple[float, int]:
    if policy is None:
        policy = current_policy()
    spec: Footprint = policy.footprints.get(family, policy.footprints["default"])
    limit: float = capacity if capacity > 0 else policy.launch.fallback_smem_kib
    return min(spec.cap_kib, limit * spec.share), spec.registers


def _exact_bytes(kib: Fraction) -> int | Fraction:
    # Preserve fractional bytes for the final ceiling, while integer footprints
    # compare as exact unbounded words instead of invoking rational arithmetic.
    if kib.denominator == 1:
        return kib.numerator * 1024
    return kib * 1024


@dataclass(frozen=True)
class Resources:
    smem_feasible: bool
    regs_feasible: bool
    resident_ctas: int
    est_occ_pct: float
    unified_smem_kb: float
    same_cta_concurrent_smem_kb: float | None
    same_cta_concurrent_feasible: bool | None
    dual_smem_source: str
    unified_regs_per_thread: int
    heur_max_stage_regs: int
    bp_kernel_regs: list[int]
    regs_source: str
    warp_spec_opt_regs: int | None
    reg_budget: int
    infeasibility_reasons: list[str]
    megakernel_feasible: bool


def assess_resources(
    stages: Stages,
    ordered_parents_by_stage: list[list[int]],
    blueprint: dict[str, Any] | None,
    dev_obj: GPU,
    cap: ArchCapability,
    smem_limit_kb: float,
    smem_limit_bytes: int,
    max_regs_per_thread: int,
    backend_supported: bool,
    signed_gain_sign: int,
    signed_net_gain_us: float,
    launch: Launch,
) -> Resources:

    policy: Pipeline = current_policy()
    distinct_families: list[str] = stages.distinct_families
    sizes: dict[str, tuple[Fraction | int, int]] = {}
    family: str
    for family in distinct_families:
        kib, registers = estimate_footprint(family, smem_limit_kb, policy)
        sizes[family] = (_exact_bytes(Fraction(kib)), registers)
    stage_sizes: list[tuple[Fraction | int, int]] = [
        sizes[record["family"]] for record in stages.stage_records
    ]
    heur_max_stage_regs: int = max((regs for _, regs in stage_sizes), default=0)

    # Legacy report parsing stops here. The kernel owns coverage, cycle
    # detection, substitution, distinct-pair selection and exact capacity.
    bp: dict[str, Any] = blueprint if isinstance(blueprint, dict) else {}
    status: str | None = bp.get("status")
    declared_infeasible: bool = any(
        bp.get(key) is False
        for key in ("feasible", "certified_feasible", "bounds_consistent")
    )
    allow_substitution: bool = (
        status in ("ok", "optimal", "feasible")
        and bp.get("partial_opportunities_only") is not True
        and all(
            bp.get(key, True) is True
            for key in ("is_complete_dag", "blueprint_complete", "manifest_complete")
        )
    )
    raw_claims: Any = bp.get("kernels")
    claims: list[tuple[Fraction | int | None, int | None, list[int], bool, bool]] = []
    bp_kernel_regs: list[int] = []
    if (
        isinstance(raw_claims, list)
        and not bp.get("trace_error")
        and status in ("ok", "optimal", "feasible", "partial")
    ):
        for raw in raw_claims:
            kernel: dict[str, Any] = raw if isinstance(raw, dict) else {}
            amount: Any = kernel.get("est_smem_kb")
            exact: Fraction | None = _opt_exact_nonneg(amount)
            reg: Any = kernel.get("est_regs_per_thread")
            if isinstance(reg, int) and not isinstance(reg, bool) and reg > 0:
                bp_kernel_regs.append(int(reg))
            else:
                reg = None
            ids: Any = kernel.get("op_ids")
            coverage: list[int] = []
            if isinstance(ids, list) and all(
                isinstance(oid, int)
                and not isinstance(oid, bool)
                and oid in stages.stage_idx_by_node_id
                for oid in ids
            ):
                coverage = [stages.stage_idx_by_node_id[oid] for oid in ids]
            claims.append(
                (
                    _exact_bytes(exact) if exact is not None else None,
                    reg,
                    coverage,
                    kernel.get("infeasible") is True,
                    amount is not None and exact is None,
                )
            )

    scheduler: Fraction = Fraction(str(launch.scheduler_base_kib)) + min(
        len(stage_sizes), launch.scheduler_stage_cap
    ) * Fraction(str(launch.scheduler_stage_kib))
    raw_union_reg_tax: int = (
        launch.fixed_registers
        + launch.extra_family_registers * max(0, len(distinct_families) - 1)
    )
    reg_budget: int = min(max_regs_per_thread, cap.max_regs_per_thread_hw)
    wall: resource_wall.Wall = resource_wall.assess(
        ordered_parents_by_stage,
        stage_sizes,
        claims,
        allow_substitution,
        declared_infeasible,
        backend_supported,
        scheduler * 1024,
        raw_union_reg_tax,
        smem_limit_bytes,
        reg_budget,
    )
    unified_smem_kb: float = _fr_to_float(wall.bytes / 1024, "unified_smem_kb")
    same_cta_concurrent_smem_kb: float | None = (
        _fr_to_float(wall.dual_bytes / 1024, "same_cta_concurrent_smem_kb")
        if wall.dual_bytes is not None
        else None
    )
    dual_smem_source: str = wall.basis
    same_cta_concurrent_feasible: bool | None = wall.dual_fits
    smem_feasible: bool = wall.memory_fits
    regs_feasible: bool = wall.registers_fit
    unified_regs_per_thread: int = wall.registers
    if wall.verified:
        regs_source: str = (
            wall.basis
            if wall.basis == "blueprint_plus_uncovered_heuristic"
            else "blueprint_verified_complete"
        )
    else:
        regs_source = (
            "conservative_max_blueprint_and_heuristic"
            if bp_kernel_regs
            else "heuristic_stages"
        )
    warp_spec_opt_regs: int | None = (
        wall.stage_registers
        + math.ceil(raw_union_reg_tax * launch.specialization_factor)
        if cap.has_setmaxnreg
        else None
    )

    resident_ctas, occupancy_pct, megakernel_feasible = wall.admit(
        _occupancy_limits(dev_obj), launch.threads_per_block, signed_gain_sign
    )
    est_occ_pct: float = round(occupancy_pct, 1)

    infeasibility_reasons: list[str] = []
    if not backend_supported:
        infeasibility_reasons.append(
            f"backend_does_not_support_persistent_gpu_megakernel (vendor={cap.vendor}, arch={cap.arch})"
        )
    if backend_supported and not smem_feasible:
        infeasibility_reasons.append(
            f"unified_smem_exceeds_cta_limit ({unified_smem_kb:.1f} KiB > {smem_limit_kb:.1f} KiB on {cap.arch})"
        )
    if wall.infeasible_claim:
        infeasibility_reasons.append(
            "blueprint_declares_infeasible_or_inconsistent_kernel"
        )
    if not regs_feasible:
        infeasibility_reasons.append(
            f"unified_register_pressure_exceeds_budget ({unified_regs_per_thread} regs/thr > {reg_budget} budget; "
            f"{len(distinct_families)} op families; static union without unverified setmaxnreg discount)"
        )
    if backend_supported and smem_feasible and regs_feasible and resident_ctas < 1:
        infeasibility_reasons.append(
            "zero_resident_ctas_per_sm_under_unified_footprint"
        )
    if signed_gain_sign < 0:
        infeasibility_reasons.append(
            f"negative_net_gain_sync_exceeds_savings ({signed_net_gain_us:.3f} us)"
        )
    elif signed_gain_sign == 0:
        infeasibility_reasons.append("no_net_latency_recovery_above_roofline_floor")

    return Resources(
        smem_feasible=smem_feasible,
        regs_feasible=regs_feasible,
        resident_ctas=resident_ctas,
        est_occ_pct=est_occ_pct,
        unified_smem_kb=unified_smem_kb,
        same_cta_concurrent_smem_kb=same_cta_concurrent_smem_kb,
        same_cta_concurrent_feasible=same_cta_concurrent_feasible,
        dual_smem_source=dual_smem_source,
        unified_regs_per_thread=unified_regs_per_thread,
        heur_max_stage_regs=heur_max_stage_regs,
        bp_kernel_regs=bp_kernel_regs,
        regs_source=regs_source,
        warp_spec_opt_regs=warp_spec_opt_regs,
        reg_budget=reg_budget,
        infeasibility_reasons=infeasibility_reasons,
        megakernel_feasible=megakernel_feasible,
    )
