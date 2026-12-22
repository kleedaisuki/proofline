"""Interpret the selected schedules at warp and instruction depth."""

from __future__ import annotations

from typing import Any

from proofline.compiler.plans.schedules import _DEPTH_RANK, Schedules
from proofline.hardware.arch_specs import ArchCapability, recommend_async_pipeline_note
from proofline.hardware.devices import GPU
from proofline.scheduling.schedule_solver import prove_schedule_z3


def schedule_diagnostics(
    schedules: Schedules,
    layout_rep: dict[str, Any],
    external_evidence: dict[str, Any],
    device: GPU,
    cap: ArchCapability,
    dtype: str,
    d_rank: int,
    max_regs_per_thread: int,
    use_z3: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    # 4. Warp & SMEM layer: coalescing, swizzle, verified register cliffs, Little's Law & bound Z3 certificate
    warp_summary: dict[str, Any] | None = None
    z3_schedule_cert: dict[str, Any] | None = None
    if d_rank >= _DEPTH_RANK["warp"]:
        reg_cliffs: list[dict[str, Any]] = []
        hiding_alerts: list[dict[str, Any]] = []
        swizzle_contracts: list[dict[str, Any]] = []
        for ks in schedules.kernel_schedules:
            best = ks.get("best_schedule")
            if not best:
                continue
            swizzle_contracts.append(
                {
                    "target": ks["target"],
                    "tile": [best["BLOCK_M"], best["BLOCK_N"], best["BLOCK_K"]],
                    "smem_swizzle": best["smem_swizzle"],
                    "staged_smem_kb": best["staged_smem_kb"],
                    "smem_limit_per_cta_kb": best["smem_limit_per_cta_kb"],
                    "xor_swizzle_conflict_free": best["smem_bank_audit"]["xor_swizzle_conflict_free"],
                }
            )
            if best.get("next_reg_cliff_down") is not None and best.get("occupancy_limiter") == "registers":
                reg_cliffs.append(
                    {
                        "target": ks["target"],
                        "est_regs": best["est_regs_per_thread"],
                        "drop_to_regs": best["next_reg_cliff_down"],
                        "current_occupancy_pct": best["occupancy_pct"],
                        "action": (
                            f"If compiled regs match estimate (~{best['est_regs_per_thread']}) and SMEM/warp caps stay unchanged, "
                            f"cutting to <= {best['next_reg_cliff_down']} regs/thread unlocks +1 resident CTA/SM on {cap.arch}."
                        ),
                    }
                )
            if best.get("meets_estimated_inflight_requirement") is False:
                hiding_alerts.append(
                    {
                        "target": ks["target"],
                        "hiding_ratio": best["littles_law_hiding_ratio"],
                        "action": "Consider increasing `num_stages` or active CTAs/SM if SMEM budget allows (re-check occupancy).",
                    }
                )
        if use_z3 and schedules.kernel_schedules:
            ks0 = next(
                (ks for ks in schedules.kernel_schedules if ks.get("best_schedule") is not None),
                schedules.kernel_schedules[0],
            )
            p0 = ks0["problem"]
            best0 = ks0.get("best_schedule")
            z3_raw = prove_schedule_z3(
                p0["M"],
                p0["N"],
                p0["K"],
                device,
                batch=p0["batch"],
                dtype=p0["dtype"],
                max_regs_per_thread=max_regs_per_thread,
            )
            z3_schedule_cert = {
                **z3_raw,
                "bound_target": ks0["target"],
                "bound_node_id": ks0.get("node_id"),
                "scope": "discrete_candidate_space_feasibility",
                "matches_best_schedule": bool(
                    best0 is not None
                    and z3_raw.get("witness_schedule") is not None
                    and best0.get("triton_config") is not None
                    and z3_raw.get("witness_schedule") == best0.get("triton_config")
                ),
            }
        warp_summary = {
            "warp_size": cap.warp_size,
            "max_warps_per_sm": cap.max_warps_per_sm,
            "smem_limit_per_cta_kb": cap.max_smem_per_cta_kb,
            "smem_limit_per_sm_kb": float(device.smem_per_sm_kb),
            "coalescing_hotspots": layout_rep["coalescing_hotspots"],
            "alignment_issues": layout_rep["alignment_issues"],
            "smem_swizzle_contracts": swizzle_contracts,
            "register_cliff_opportunities": reg_cliffs,
            "latency_hiding_alerts": hiding_alerts,
            "z3_schedule_certificate": z3_schedule_cert,
        }

    # 5. Instruction layer
    instruction_summary: dict[str, Any] | None = None
    if d_rank >= _DEPTH_RANK["instruction"]:
        mma_isa, am, an, ak = cap.mma_atom(dtype)
        instruction_summary = {
            "arch": cap.arch,
            "native_mma_instruction": mma_isa,
            "native_mma_atom": [am, an, ak],
            "has_tma": cap.has_tma,
            "has_wgmma": cap.has_wgmma,
            "has_tcgen05": cap.has_tcgen05,
            "has_tmem": cap.has_tmem,
            "has_setmaxnreg": cap.has_setmaxnreg,
            "fp16_accum_peak_mult": cap.fp16_accum_peak_mult,
            "pipeline_isa_note": recommend_async_pipeline_note(device, 3 if (cap.has_cp_async or cap.has_tma) else 2),
            "numerical_contracts": [
                {"target": ks["target"], **ks["numerical_contract"]} for ks in schedules.kernel_schedules[:4]
            ],
            **external_evidence,
        }

    return warp_summary, instruction_summary
