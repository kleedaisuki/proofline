"""Combine validated kernel contracts with per-stage resource estimates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from proofline.compiler.plans.policy import Footprint, Launch, Pipeline, current_policy
from proofline.compiler.plans.quantities import (
    _ceil_frac_int,
    _fr_to_float,
    _opt_exact_nonneg,
)
from proofline.compiler.plans.stages import StageRecord, Stages
from proofline.hardware.arch_specs import ArchCapability, compute_sm_occupancy
from proofline.hardware.devices import GPU


def estimate_footprint(family: str, capacity: float, policy: Pipeline | None = None) -> tuple[float, int]:
    if policy is None:
        policy = current_policy()
    spec: Footprint = policy.footprints.get(family, policy.footprints["default"])
    limit: float = capacity if capacity > 0 else policy.launch.fallback_smem_kib
    return min(spec.cap_kib, limit * spec.share), spec.registers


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
    stage_idx_by_node_id: dict[int, int] = stages.stage_idx_by_node_id
    stage_records: list[StageRecord] = stages.stage_records
    distinct_families: list[str] = stages.distinct_families
    n_stages: int = len(stage_records)
    # Price uncovered stages using estimates, and charge each covered stage only once.
    heur_stage_smem: list[Fraction] = []
    heur_stage_regs: list[int] = []
    policy: Pipeline = current_policy()
    for st in stage_records:
        s_kb, r_pt = estimate_footprint(st["family"], smem_limit_kb, policy)
        heur_stage_smem.append(Fraction(s_kb))
        heur_stage_regs.append(r_pt)
    heur_max_stage_regs = max(heur_stage_regs) if heur_stage_regs else 0

    bp_kernel_smem: list[Fraction] = []
    bp_kernel_regs: list[int] = []
    bp_kernel_records: list[tuple[Fraction, set[int] | None]] = []
    bp_covered_stage_idxs: set[int] = set()
    bp_all_kernels_have_valid_op_ids = True
    bp_all_kernels_have_valid_smem = True
    bp_all_kernels_have_valid_regs = True
    bp_has_infeasible_kernel = False
    bp_has_overflow_smem = False
    bp_status = blueprint.get("status") if isinstance(blueprint, dict) else None
    bp_explicit_infeasible = bool(
        isinstance(blueprint, dict)
        and (
            blueprint.get("feasible") is False
            or blueprint.get("certified_feasible") is False
            or blueprint.get("bounds_consistent") is False
        )
    )
    bp_explicit_incomplete = bool(
        isinstance(blueprint, dict)
        and (
            ("is_complete_dag" in blueprint and blueprint.get("is_complete_dag") is not True)
            or ("blueprint_complete" in blueprint and blueprint.get("blueprint_complete") is not True)
            or ("manifest_complete" in blueprint and blueprint.get("manifest_complete") is not True)
            or blueprint.get("partial_opportunities_only") is True
            or blueprint.get("feasible") is False
            or blueprint.get("certified_feasible") is False
            or blueprint.get("bounds_consistent") is False
        )
    )
    bp_usable = bool(
        isinstance(blueprint, dict)
        and not blueprint.get("trace_error")
        and bp_status in ("ok", "optimal", "feasible", "partial")
        and isinstance(blueprint.get("kernels"), list)
        and len(blueprint["kernels"]) > 0
    )
    bp_stage_to_group: dict[int, int] = {}
    if bp_usable:
        for k_idx, kc in enumerate(blueprint["kernels"]):
            if not isinstance(kc, dict):
                bp_all_kernels_have_valid_op_ids = False
                bp_all_kernels_have_valid_smem = False
                bp_all_kernels_have_valid_regs = False
                continue
            if kc.get("infeasible") is True:
                bp_has_infeasible_kernel = True
            raw_k_smem = kc.get("est_smem_kb")
            k_smem = _opt_exact_nonneg(raw_k_smem)
            if k_smem is not None:
                bp_kernel_smem.append(k_smem)
            else:
                bp_all_kernels_have_valid_smem = False
                if raw_k_smem is not None:
                    bp_has_overflow_smem = True
                    bp_has_infeasible_kernel = True
            raw_oids = kc.get("op_ids")
            k_cov_idxs: set[int] | None = None
            if (
                isinstance(raw_oids, list)
                and len(raw_oids) > 0
                and all(
                    isinstance(oid, int) and not isinstance(oid, bool) and oid in stage_idx_by_node_id
                    for oid in raw_oids
                )
            ):
                k_cov_idxs = {stage_idx_by_node_id[oid] for oid in raw_oids}
                # Reject intra-kernel duplicate op_ids or cross-kernel overlapping op_ids for verified-complete coverage
                if len(k_cov_idxs) != len(raw_oids) or not bp_covered_stage_idxs.isdisjoint(k_cov_idxs):
                    bp_all_kernels_have_valid_op_ids = False
                else:
                    for s_i in k_cov_idxs:
                        bp_stage_to_group[s_i] = k_idx
                if k_smem is not None:
                    bp_covered_stage_idxs |= k_cov_idxs
            else:
                bp_all_kernels_have_valid_op_ids = False
            if k_smem is not None:
                bp_kernel_records.append((k_smem, k_cov_idxs))
            # Require explicit positive integer `est_regs_per_thread` on every kernel (missing/None cannot claim verified-complete)
            k_regs = kc.get("est_regs_per_thread")
            if isinstance(k_regs, int) and not isinstance(k_regs, bool) and k_regs > 0:
                bp_kernel_regs.append(int(k_regs))
            else:
                bp_all_kernels_have_valid_regs = False

    bp_partition_acyclic = True
    if bp_usable and bp_all_kernels_have_valid_op_ids and len(bp_covered_stage_idxs) > 0:
        next_grp = len(blueprint["kernels"])
        s_to_grp = dict(bp_stage_to_group)
        for s_i in range(n_stages):
            if s_i not in s_to_grp:
                s_to_grp[s_i] = next_grp
                next_grp += 1
        grp_adj: dict[int, set[int]] = {}
        grp_indeg: dict[int, int] = {g: 0 for g in range(next_grp)}
        for c_idx in range(n_stages):
            cg = s_to_grp[c_idx]
            for p_idx in ordered_parents_by_stage[c_idx]:
                pg = s_to_grp[p_idx]
                if pg != cg:
                    nbrs = grp_adj.setdefault(pg, set())
                    if cg not in nbrs:
                        nbrs.add(cg)
                        grp_indeg[cg] += 1
        q_acyc = [g for g, deg in grp_indeg.items() if deg == 0]
        visited_cnt = 0
        while q_acyc:
            g_cur = q_acyc.pop()
            visited_cnt += 1
            for g_nxt in grp_adj.get(g_cur, ()):
                grp_indeg[g_nxt] -= 1
                if grp_indeg[g_nxt] == 0:
                    q_acyc.append(g_nxt)
        bp_partition_acyclic = visited_cnt == next_grp

    heur_sorted = sorted(heur_stage_smem, reverse=True)
    heur_top1 = heur_sorted[0] if heur_sorted else Fraction(0)
    heur_top2_sum = (heur_sorted[0] + heur_sorted[1]) if len(heur_sorted) >= 2 else (Fraction(2) * heur_top1)

    bp_is_verified_complete = bool(
        bp_usable
        and not bp_explicit_incomplete
        and not bp_has_infeasible_kernel
        and bp_status in ("ok", "optimal", "feasible")
        and bp_all_kernels_have_valid_smem
        and bp_all_kernels_have_valid_op_ids
        and bp_partition_acyclic
        and bp_all_kernels_have_valid_regs
        and len(bp_covered_stage_idxs) == n_stages
        and len(bp_kernel_smem) >= 1
    )

    dual_stage_smem_sum_fr: Fraction | None
    dual_smem_source: str
    verified_disjoint_dual_sum_fr: Fraction | None = None
    dual_smem_has_unknown_cov = False
    if bp_is_verified_complete and len(bp_kernel_smem) >= 2:
        bp_sorted = sorted(bp_kernel_smem, reverse=True)
        max_stage_smem_kb_fr = bp_sorted[0]
        dual_stage_smem_sum_fr = bp_sorted[0] + bp_sorted[1]
        verified_disjoint_dual_sum_fr = dual_stage_smem_sum_fr
        dual_smem_source = "blueprint_top2_kernels"
        max_stage_regs = max(bp_kernel_regs)
        regs_source = "blueprint_verified_complete"
    elif bp_is_verified_complete and len(bp_kernel_smem) == 1:
        # Single verified-complete fused blueprint kernel already covers ALL stages; do NOT splice discarded heuristic stages!
        max_stage_smem_kb_fr = bp_kernel_smem[0]
        dual_stage_smem_sum_fr = None
        verified_disjoint_dual_sum_fr = None
        dual_smem_source = "unavailable_single_fused_blueprint_kernel"
        max_stage_regs = max(bp_kernel_regs)
        regs_source = "blueprint_verified_complete"
    elif (
        bp_usable
        and not bp_explicit_incomplete
        and not bp_has_infeasible_kernel
        and bp_status in ("ok", "optimal", "feasible")
        and bp_all_kernels_have_valid_smem
        and bp_all_kernels_have_valid_op_ids
        and bp_partition_acyclic
        and bp_all_kernels_have_valid_regs
        and len(bp_covered_stage_idxs) > 0
    ):
        uncovered_heur = [heur_stage_smem[idx] for idx in range(n_stages) if idx not in bp_covered_stage_idxs]
        combined_pool = bp_kernel_smem + uncovered_heur
        comb_sorted = sorted(combined_pool, reverse=True)
        max_stage_smem_kb_fr = comb_sorted[0] if comb_sorted else heur_top1
        dual_stage_smem_sum_fr = (comb_sorted[0] + comb_sorted[1]) if len(comb_sorted) >= 2 else None
        verified_disjoint_dual_sum_fr = dual_stage_smem_sum_fr
        dual_smem_source = "blueprint_plus_uncovered_heuristic"
        uncovered_heur_regs = [heur_stage_regs[idx] for idx in range(n_stages) if idx not in bp_covered_stage_idxs]
        max_stage_regs = (
            max(bp_kernel_regs + uncovered_heur_regs)
            if (bp_kernel_regs or uncovered_heur_regs)
            else heur_max_stage_regs
        )
        regs_source = "blueprint_plus_uncovered_heuristic"
    else:
        # Partial or op_ids-unverified blueprint: handle single full-coverage kernel without bogus smaller heuristic peak
        bp_sorted = sorted(bp_kernel_smem, reverse=True)
        bp_top1 = bp_sorted[0] if bp_sorted else Fraction(0)
        max_stage_smem_kb_fr = max(heur_top1, bp_top1)
        if len(bp_kernel_records) == 1 and len(bp_covered_stage_idxs) == n_stages and bp_all_kernels_have_valid_op_ids:
            dual_stage_smem_sum_fr = None
            verified_disjoint_dual_sum_fr = None
            dual_smem_source = "unavailable_single_fused_blueprint_kernel"
        else:
            verified_dual_cands: list[Fraction] = [heur_top2_sum]
            unknown_cov_dual_cands: list[Fraction] = []
            bp_recs_sorted = sorted(bp_kernel_records, key=lambda kv: -kv[0])
            best_verified_bp_pair = Fraction(-1)
            best_unknown_bp_pair = Fraction(-1)
            u_idx_first = next((idx for idx, (_, cov_u) in enumerate(bp_recs_sorted) if cov_u is None), -1)
            if u_idx_first >= 0:
                dual_smem_has_unknown_cov = True
                if len(bp_recs_sorted) >= 2:
                    other_u_idx = 1 if u_idx_first == 0 else 0
                    best_unknown_bp_pair = bp_recs_sorted[u_idx_first][0] + bp_recs_sorted[other_u_idx][0]

            # Deduplicate identical non-empty verified coverage sets (keep highest SMEM) & solve exact disjoint max pair via bitmask!
            best_by_cov: dict[frozenset[int], Fraction] = {}
            empty_cov_sms: list[Fraction] = []
            for sm_v, cov_v in bp_recs_sorted:
                if cov_v is None:
                    continue
                if not cov_v:
                    if len(empty_cov_sms) < 2:
                        empty_cov_sms.append(sm_v)
                else:
                    cov_fs = frozenset(cov_v)
                    if cov_fs not in best_by_cov:
                        best_by_cov[cov_fs] = sm_v
            if len(empty_cov_sms) == 2:
                best_verified_bp_pair = empty_cov_sms[0] + empty_cov_sms[1]
            verified_bp: list[tuple[Fraction, frozenset[int]]] = sorted(
                [(sm_v, frozenset()) for sm_v in empty_cov_sms]
                + [(sm_v, cov_v) for cov_v, sm_v in best_by_cov.items()],
                key=lambda kv: -kv[0],
            )
            n_vb = len(verified_bp)
            if n_vb >= 2:
                _blk_w = 512
                n_blks = (n_vb + _blk_w - 1) // _blk_w
                blk_masks_cache: dict[int, tuple[int, dict[int, int]]] = {}

                def _get_blk_masks(bb: int) -> tuple[int, dict[int, int]]:
                    cached_bm = blk_masks_cache.get(bb)
                    if cached_bm is not None:
                        return cached_bm
                    b_start = bb * _blk_w
                    b_end = min(n_vb, b_start + _blk_w)
                    b_len = b_end - b_start
                    m_map: dict[int, int] = {}
                    for off_k in range(b_len):
                        _, cov_k = verified_bp[b_start + off_k]
                        bit_k = 1 << off_k
                        for st_k in cov_k:
                            m_map[st_k] = m_map.get(st_k, 0) | bit_k
                    res_bm = ((1 << b_len) - 1, m_map)
                    blk_masks_cache[bb] = res_bm
                    return res_bm

                for idx_a in range(n_vb - 1):
                    sm_a, cov_a = verified_bp[idx_a]
                    if sm_a + verified_bp[idx_a + 1][0] <= best_verified_bp_pair:
                        break
                    start_bb = (idx_a + 1) // _blk_w
                    ba = idx_a // _blk_w
                    off_a = idx_a % _blk_w
                    for bb in range(start_bb, n_blks):
                        b_start = bb * _blk_w
                        first_b = (idx_a + 1) if bb == ba else b_start
                        if sm_a + verified_bp[first_b][0] <= best_verified_bp_pair:
                            break
                        full_b_mask, b_map = _get_blk_masks(bb)
                        rem_cand = (full_b_mask & ~((1 << (off_a + 1)) - 1)) if bb == ba else full_b_mask
                        for st_a in cov_a:
                            st_mask = b_map.get(st_a)
                            if st_mask:
                                rem_cand &= ~st_mask
                                if not rem_cand:
                                    break
                        if rem_cand:
                            off_b = (rem_cand & -rem_cand).bit_length() - 1
                            pair_sum = sm_a + verified_bp[b_start + off_b][0]
                            if pair_sum > best_verified_bp_pair:
                                best_verified_bp_pair = pair_sum
                            break
            if best_verified_bp_pair >= 0:
                verified_dual_cands.append(best_verified_bp_pair)
            if best_unknown_bp_pair >= 0:
                unknown_cov_dual_cands.append(best_unknown_bp_pair)
            heur_indexed = sorted(enumerate(heur_stage_smem), key=lambda kv: -kv[1])
            for k_sm, k_cov in bp_kernel_records:
                if k_cov is not None:
                    for h_idx, h_val in heur_indexed:
                        if h_idx not in k_cov:
                            verified_dual_cands.append(k_sm + h_val)
                            break
                else:
                    dual_smem_has_unknown_cov = True
                    unknown_cov_dual_cands.append(k_sm + heur_top1)
            verified_disjoint_dual_sum_fr = max(max_stage_smem_kb_fr, max(verified_dual_cands))
            dual_stage_smem_sum_fr = max(
                verified_disjoint_dual_sum_fr, max(verified_dual_cands + unknown_cov_dual_cands)
            )
            dual_smem_source = (
                "conservative_partial_blueprint_upper_bound" if bp_kernel_records else "heuristic_top2_stages"
            )
        max_stage_regs = max([heur_max_stage_regs] + bp_kernel_regs)
        regs_source = "conservative_max_blueprint_and_heuristic" if bp_kernel_regs else "heuristic_stages"

    scheduler_smem_kb_fr = Fraction(str(launch.scheduler_base_kib)) + min(
        n_stages, launch.scheduler_stage_cap
    ) * Fraction(str(launch.scheduler_stage_kib))
    _fr_to_float(scheduler_smem_kb_fr, "scheduler_smem_kb")
    _fr_to_float(max_stage_smem_kb_fr, "max_stage_smem_kb")
    # Cross-CTA sequential reuse model (each CTA runs one stage tile at a time, overlapping via L2 pages)
    unified_smem_kb_fr = max_stage_smem_kb_fr + scheduler_smem_kb_fr
    unified_smem_kb = _fr_to_float(unified_smem_kb_fr, "unified_smem_kb")
    unified_smem_bytes = _ceil_frac_int(unified_smem_kb_fr * Fraction(1024))
    # Explicit same-CTA concurrent dual-buffer peak across two distinct stages/kernels (None when 1 fused kernel covers all stages)
    same_cta_concurrent_smem_kb_fr: Fraction | None = (
        (dual_stage_smem_sum_fr + scheduler_smem_kb_fr) if dual_stage_smem_sum_fr is not None else None
    )
    same_cta_concurrent_smem_kb: float | None = (
        _fr_to_float(same_cta_concurrent_smem_kb_fr, "same_cta_concurrent_smem_kb")
        if same_cta_concurrent_smem_kb_fr is not None
        else None
    )

    # Primary register feasibility uses FULL static union register tax (NO unconditional `setmaxnreg` discount!)
    raw_union_reg_tax = launch.fixed_registers + launch.extra_family_registers * max(0, len(distinct_families) - 1)
    unified_regs_per_thread = int(max_stage_regs + raw_union_reg_tax)
    warp_spec_opt_regs = (
        int(max_stage_regs + int(math.ceil(raw_union_reg_tax * launch.specialization_factor)))
        if cap.has_setmaxnreg
        else None
    )
    reg_budget = min(int(max_regs_per_thread), int(cap.max_regs_per_thread_hw))

    smem_feasible = bool(backend_supported and (not bp_has_overflow_smem) and unified_smem_bytes <= smem_limit_bytes)
    if same_cta_concurrent_smem_kb_fr is None:
        same_cta_concurrent_feasible: bool | None = None
    elif not backend_supported:
        same_cta_concurrent_feasible = False
    elif _ceil_frac_int(same_cta_concurrent_smem_kb_fr * Fraction(1024)) <= smem_limit_bytes:
        same_cta_concurrent_feasible = True
    elif (
        dual_smem_has_unknown_cov
        and verified_disjoint_dual_sum_fr is not None
        and _ceil_frac_int((verified_disjoint_dual_sum_fr + scheduler_smem_kb_fr) * Fraction(1024)) <= smem_limit_bytes
    ):
        # Upper bound with unverified kernel coverage exceeds limit, while all verified disjoint pairs fit -> indeterminate
        same_cta_concurrent_feasible = None
    else:
        same_cta_concurrent_feasible = False
    regs_feasible = bool(unified_regs_per_thread <= reg_budget)

    resident_ctas = 0
    est_occ_pct = 0.0
    if backend_supported and smem_feasible and regs_feasible:
        occ_res = compute_sm_occupancy(
            regs_per_thread=unified_regs_per_thread,
            threads_per_cta=min(launch.threads_per_block, cap.max_threads_per_cta),
            smem_bytes_per_cta=unified_smem_bytes,
            device=dev_obj,
        )
        resident_ctas = int(occ_res["resident_ctas_per_sm"])
        est_occ_pct = float(occ_res["occupancy_pct"])

    infeasibility_reasons: list[str] = []
    if not backend_supported:
        infeasibility_reasons.append(
            f"backend_does_not_support_persistent_gpu_megakernel (vendor={cap.vendor}, arch={cap.arch})"
        )
    if backend_supported and not smem_feasible:
        infeasibility_reasons.append(
            f"unified_smem_exceeds_cta_limit ({unified_smem_kb:.1f} KiB > {smem_limit_kb:.1f} KiB on {cap.arch})"
        )
    if bp_has_infeasible_kernel or bp_explicit_infeasible:
        infeasibility_reasons.append("blueprint_declares_infeasible_or_inconsistent_kernel")
    if not regs_feasible:
        infeasibility_reasons.append(
            f"unified_register_pressure_exceeds_budget ({unified_regs_per_thread} regs/thr > {reg_budget} budget; "
            f"{len(distinct_families)} op families; static union without unverified setmaxnreg discount)"
        )
    if backend_supported and smem_feasible and regs_feasible and resident_ctas < 1:
        infeasibility_reasons.append("zero_resident_ctas_per_sm_under_unified_footprint")
    if signed_gain_sign < 0:
        infeasibility_reasons.append(f"negative_net_gain_sync_exceeds_savings ({signed_net_gain_us:.3f} us)")
    elif signed_gain_sign == 0:
        infeasibility_reasons.append("no_net_latency_recovery_above_roofline_floor")

    megakernel_feasible = len(infeasibility_reasons) == 0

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
