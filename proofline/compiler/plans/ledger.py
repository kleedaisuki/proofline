"""Charge reloads, stores and work overlap once in exact units."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from typing import Any, Iterator

from proofline._native import pipeline
from proofline.compiler.plans.operators import _edge_streaming_tile_ready_frac_exact
from proofline.compiler.plans.policy import Launch
from proofline.compiler.plans.quantities import _fr_to_float
from proofline.compiler.plans.stages import StageRecord, Stages


def _allocate(
    parents: list[list[int]],
    outputs: list[Fraction],
    reads: list[Fraction],
    capacity: Fraction,
    budget: Fraction,
) -> Iterator[tuple[int, int, Fraction]]:
    """Use a GIL-released integer batch whenever every quantity fits exactly."""
    if capacity <= 0 or budget <= 0:
        return
    quantities: Iterator[Fraction] = chain((capacity, budget), outputs, reads)
    if all(q.denominator == 1 and q.numerator.bit_length() <= 64 for q in quantities):
        grants: list[tuple[int, int, int]] = pipeline.allocate_bytes(
            parents,
            [q.numerator for q in outputs],
            [q.numerator for q in reads],
            capacity.numerator,
            budget.numerator,
        )
        for parent, child, amount in grants:
            yield parent, child, Fraction(amount)
    else:
        yield from pipeline.allocate_exact(parents, outputs, reads, capacity, budget)


@dataclass(frozen=True)
class Ledger:
    active_mega_fr: Fraction
    active_seq_fr: Fraction
    obs_tail_fr: Fraction
    unrec_tail_fr: Fraction
    rec_tail_fr: Fraction
    total_active_ov_fr: Fraction
    consumer_overlap_us: list[float]
    per_stage_tail_rec: list[float]
    edge_overlap_records: list[dict[str, Any]]
    ordered_parents_by_stage: list[list[int]]
    final_stage_tail_wave_us: float
    hbm_megakernel_mb: float
    l2_handoff_saved_mb: float
    l2_handoff_time_saved_us: float
    observed_tail_wave_us: float
    pure_store_load_overlap_us: float
    recoverable_tail_wave_us: float
    unrecoverable_tail_wave_us: float


def allocate_overlap(
    stages: Stages,
    bw_fr: Fraction,
    l2_bytes_fr: Fraction,
    q_min_io_bytes_fr: Fraction,
    q_stage_eff_bytes_fr: Fraction,
    active_roofline_floor_fr: Fraction,
    ov_eff_fr: Fraction,
    launch: Launch,
) -> Ledger:
    stage_records: list[StageRecord] = stages.stage_records
    stage_idx_by_node_id: dict[int, int] = stages.stage_idx_by_node_id
    n_stages: int = len(stage_records)
    # Allocate bytes independently of efficiency to keep each grant monotone.
    rem_prod_store_bytes_fr = [st["act_out_bytes_fr"] for st in stage_records]
    rem_cons_act_read_bytes_fr = [st["cons_act_read_cap_bytes_fr"] for st in stage_records]
    rem_l2_eliminable_bytes_fr = [max(Fraction(0), st["q_fwd_fr"] - st["q_hk_fwd_fr"]) for st in stage_records]
    rem_cons_wt_prefetch_us_fr = [st["t_load_wt_us_fr"] for st in stage_records]
    rem_comp_ex_fr = [max(Fraction(0), st["t_comp_us_fr"] - st["t_mem_us_fr"]) for st in stage_records]
    rem_mem_ex_fr = [max(Fraction(0), st["t_mem_us_fr"] - st["t_comp_us_fr"]) for st in stage_records]
    rem_l2_mem_ex_fr = [
        max(Fraction(0), st["t_mem_us_fr"] - max(st["t_comp_us_fr"], st["t_hk_us_fr"])) for st in stage_records
    ]
    rem_global_hbm_bytes_fr = max(Fraction(0), q_stage_eff_bytes_fr - q_min_io_bytes_fr)
    l2_budget_bytes_fr = Fraction(str(launch.l2_share)) * l2_bytes_fr

    l2_saved_bytes_fr_tot = Fraction(0)
    unit_l2_fr = Fraction(0)
    unit_sl_fr = Fraction(0)
    unit_stage_active_red_fr: list[Fraction] = [Fraction(0)] * n_stages
    unit_consumer_ov_fr: list[Fraction] = [Fraction(0)] * n_stages
    edge_c2p_unit_fr: dict[tuple[int, int], Fraction] = {}
    raw_edge_records: list[dict[str, Any]] = []

    children_stage_idxs: list[list[int]] = [[] for _ in range(n_stages)]
    ordered_parents_by_stage: list[list[int]] = [[] for _ in range(n_stages)]
    for i in range(1, n_stages):
        st = stage_records[i]
        if not st["has_parent"]:
            continue
        ordered_pids = sorted(
            st["parent_ids"],
            key=lambda pid: (0 if stage_idx_by_node_id[pid] == i - 1 else 1, stage_idx_by_node_id[pid]),
        )
        p_idxs = [stage_idx_by_node_id[pid] for pid in ordered_pids]
        ordered_parents_by_stage[i] = p_idxs
        for p_idx in p_idxs:
            children_stage_idxs[p_idx].append(i)

    overlap_share: Fraction = Fraction(str(launch.overlap_share))
    stage_ov_budget_rem_fr: list[Fraction] = [overlap_share * st["t_active_us_fr"] for st in stage_records]
    edge_reload_bytes_fr: dict[tuple[int, int], Fraction] = {}
    edge_l2_fr_map: dict[tuple[int, int], Fraction] = {}

    # Consumers debit their own read allowance, preserving the configured parent priority.
    reads: list[Fraction] = [
        min(read, limit) for read, limit in zip(rem_cons_act_read_bytes_fr, rem_l2_eliminable_bytes_fr)
    ]
    for p_idx, i, reload_b_fr in _allocate(
        ordered_parents_by_stage,
        rem_prod_store_bytes_fr,
        reads,
        l2_budget_bytes_fr,
        rem_global_hbm_bytes_fr,
    ):
        cand_c_t = min(
            (reload_b_fr / bw_fr) * Fraction(10**6),
            rem_l2_mem_ex_fr[i],
            rem_mem_ex_fr[i],
            stage_ov_budget_rem_fr[i],
        )
        rem_l2_eliminable_bytes_fr[i] = max(Fraction(0), rem_l2_eliminable_bytes_fr[i] - reload_b_fr)
        rem_global_hbm_bytes_fr = max(Fraction(0), rem_global_hbm_bytes_fr - reload_b_fr)
        rem_l2_mem_ex_fr[i] = max(Fraction(0), rem_l2_mem_ex_fr[i] - cand_c_t)
        rem_mem_ex_fr[i] = max(Fraction(0), rem_mem_ex_fr[i] - cand_c_t)
        stage_ov_budget_rem_fr[i] = max(Fraction(0), stage_ov_budget_rem_fr[i] - cand_c_t)
        if cand_c_t > 0:
            unit_stage_active_red_fr[i] += cand_c_t
            unit_l2_fr += cand_c_t
            edge_l2_fr_map[(p_idx, i)] = edge_l2_fr_map.get((p_idx, i), Fraction(0)) + cand_c_t
        l2_saved_bytes_fr_tot += reload_b_fr
        edge_reload_bytes_fr[(p_idx, i)] = reload_b_fr

    # Pass 2 (Producer Store Conservation)
    for p_idx in range(n_stages - 1):
        c_list = children_stage_idxs[p_idx]
        if not c_list or rem_global_hbm_bytes_fr <= 0 or l2_budget_bytes_fr <= 0:
            continue
        prod_st = stage_records[p_idx]
        act_b_fr = prod_st["act_out_bytes_fr"]
        if not (0 < act_b_fr <= l2_budget_bytes_fr):
            continue
        all_consumers_full_reload = all(
            edge_reload_bytes_fr.get((p_idx, c_i), Fraction(0)) >= act_b_fr for c_i in c_list
        )
        if not all_consumers_full_reload:
            continue
        store_b_fr = min(rem_prod_store_bytes_fr[p_idx], rem_l2_eliminable_bytes_fr[p_idx], rem_global_hbm_bytes_fr)
        if store_b_fr > 0:
            attr_c = next((c_i for c_i in c_list if c_i == p_idx + 1), c_list[0])
            cand_p_t = min(
                (store_b_fr / bw_fr) * Fraction(10**6),
                rem_l2_mem_ex_fr[p_idx],
                rem_mem_ex_fr[p_idx],
                stage_ov_budget_rem_fr[attr_c],
            )
            rem_prod_store_bytes_fr[p_idx] = max(Fraction(0), rem_prod_store_bytes_fr[p_idx] - store_b_fr)
            rem_l2_eliminable_bytes_fr[p_idx] = max(Fraction(0), rem_l2_eliminable_bytes_fr[p_idx] - store_b_fr)
            rem_global_hbm_bytes_fr = max(Fraction(0), rem_global_hbm_bytes_fr - store_b_fr)
            rem_l2_mem_ex_fr[p_idx] = max(Fraction(0), rem_l2_mem_ex_fr[p_idx] - cand_p_t)
            rem_mem_ex_fr[p_idx] = max(Fraction(0), rem_mem_ex_fr[p_idx] - cand_p_t)
            stage_ov_budget_rem_fr[attr_c] = max(Fraction(0), stage_ov_budget_rem_fr[attr_c] - cand_p_t)
            if cand_p_t > 0:
                unit_stage_active_red_fr[p_idx] += cand_p_t
                unit_l2_fr += cand_p_t
                edge_l2_fr_map[(p_idx, attr_c)] = edge_l2_fr_map.get((p_idx, attr_c), Fraction(0)) + cand_p_t
            l2_saved_bytes_fr_tot += store_b_fr

    # Pass 3 (True Store-activations || Load-next-weights overlap)
    us_to_bytes_fr = bw_fr / Fraction(10**6)
    for i in range(1, n_stages):
        cons_st = stage_records[i]
        for p_idx in ordered_parents_by_stage[i]:
            prod_st = stage_records[p_idx]
            edge_l2_fr = edge_l2_fr_map.get((p_idx, i), Fraction(0))
            edge_sl_fr = Fraction(0)
            rem_store_us_fr = (rem_prod_store_bytes_fr[p_idx] / bw_fr) * Fraction(10**6)
            rem_load_us_fr = rem_cons_wt_prefetch_us_fr[i]
            sl_budget_fr = min(rem_store_us_fr, rem_load_us_fr)
            if sl_budget_fr > 0 and stage_ov_budget_rem_fr[i] > 0:
                grant_p2c = min(rem_comp_ex_fr[p_idx], rem_mem_ex_fr[i], sl_budget_fr, stage_ov_budget_rem_fr[i])
                if grant_p2c > 0:
                    rem_comp_ex_fr[p_idx] = max(Fraction(0), rem_comp_ex_fr[p_idx] - grant_p2c)
                    rem_mem_ex_fr[i] = max(Fraction(0), rem_mem_ex_fr[i] - grant_p2c)
                    rem_l2_mem_ex_fr[i] = min(rem_l2_mem_ex_fr[i], rem_mem_ex_fr[i])
                    rem_cons_wt_prefetch_us_fr[i] = max(Fraction(0), rem_cons_wt_prefetch_us_fr[i] - grant_p2c)
                    rem_prod_store_bytes_fr[p_idx] = max(
                        Fraction(0), rem_prod_store_bytes_fr[p_idx] - grant_p2c * us_to_bytes_fr
                    )
                    stage_ov_budget_rem_fr[i] = max(Fraction(0), stage_ov_budget_rem_fr[i] - grant_p2c)
                    unit_stage_active_red_fr[i] += grant_p2c
                    unit_sl_fr += grant_p2c
                    edge_sl_fr += grant_p2c

                c2p_ready_frac_fr = (
                    _edge_streaming_tile_ready_frac_exact(prod_st, cons_st) if (p_idx == i - 1) else Fraction(0)
                )
                if c2p_ready_frac_fr > 0 and stage_ov_budget_rem_fr[i] > 0:
                    rem_store_us2_fr = (rem_prod_store_bytes_fr[p_idx] / bw_fr) * Fraction(10**6)
                    sl_budget2_fr = min(rem_store_us2_fr, rem_cons_wt_prefetch_us_fr[i])
                    ready_comp_cap_fr = rem_comp_ex_fr[i] * c2p_ready_frac_fr
                    grant_c2p = min(rem_mem_ex_fr[p_idx], ready_comp_cap_fr, sl_budget2_fr, stage_ov_budget_rem_fr[i])
                    if grant_c2p > 0:
                        rem_mem_ex_fr[p_idx] = max(Fraction(0), rem_mem_ex_fr[p_idx] - grant_c2p)
                        rem_l2_mem_ex_fr[p_idx] = min(rem_l2_mem_ex_fr[p_idx], rem_mem_ex_fr[p_idx])
                        rem_comp_ex_fr[i] = max(Fraction(0), rem_comp_ex_fr[i] - grant_c2p)
                        rem_cons_wt_prefetch_us_fr[i] = max(Fraction(0), rem_cons_wt_prefetch_us_fr[i] - grant_c2p)
                        rem_prod_store_bytes_fr[p_idx] = max(
                            Fraction(0), rem_prod_store_bytes_fr[p_idx] - grant_c2p * us_to_bytes_fr
                        )
                        stage_ov_budget_rem_fr[i] = max(Fraction(0), stage_ov_budget_rem_fr[i] - grant_c2p)
                        unit_stage_active_red_fr[i] += grant_c2p
                        unit_sl_fr += grant_c2p
                        edge_sl_fr += grant_c2p
                        edge_c2p_unit_fr[(p_idx, i)] = edge_c2p_unit_fr.get((p_idx, i), Fraction(0)) + grant_c2p

            if edge_l2_fr > 0 or edge_sl_fr > 0:
                raw_edge_records.append(
                    {
                        "producer_stage_id": p_idx,
                        "consumer_stage_id": i,
                        "adjacent": bool(p_idx == i - 1),
                        "_l2_unit_fr": edge_l2_fr,
                        "_sl_unit_fr": edge_sl_fr,
                    }
                )
                unit_consumer_ov_fr[i] += edge_l2_fr + edge_sl_fr

    # Exact-rational active-work conservation & `ov_eff` scaling
    stage_active_fr = sum((st["t_active_us_fr"] for st in stage_records), Fraction(0))
    _fr_to_float(stage_active_fr, "Stage active time sum")
    active_floor_fr = active_roofline_floor_fr
    active_seq_fr = max(active_floor_fr, stage_active_fr)
    raw_l2_fr = unit_l2_fr * ov_eff_fr
    raw_sl_fr = unit_sl_fr * ov_eff_fr
    raw_active_saved_fr = raw_l2_fr + raw_sl_fr
    max_legal_active_ov_fr = max(Fraction(0), active_seq_fr - active_floor_fr)
    if raw_active_saved_fr > max_legal_active_ov_fr and raw_active_saved_fr > 0:
        ov_sc_fr = max_legal_active_ov_fr / raw_active_saved_fr
        l2_saved_fr = raw_l2_fr * ov_sc_fr
        sl_saved_fr = raw_sl_fr * ov_sc_fr
        total_active_ov_fr = max_legal_active_ov_fr
        active_mega_fr = active_floor_fr
        eff_scale_fr = ov_eff_fr * ov_sc_fr
    else:
        l2_saved_fr = raw_l2_fr
        sl_saved_fr = raw_sl_fr
        total_active_ov_fr = raw_active_saved_fr
        active_mega_fr = active_seq_fr - total_active_ov_fr
        eff_scale_fr = ov_eff_fr

    l2_handoff_time_saved_us = _fr_to_float(l2_saved_fr, "l2_handoff_time_saved_us")
    pure_store_load_overlap_us = _fr_to_float(sl_saved_fr, "pure_store_load_overlap_us")
    _fr_to_float(total_active_ov_fr, "total_active_overlap_us")
    consumer_overlap_us: list[float] = [
        _fr_to_float(u_ov * eff_scale_fr, "consumer_overlap_us") if u_ov > 0 else 0.0 for u_ov in unit_consumer_ov_fr
    ]
    stage_active_reduced_fr: list[Fraction] = [u_red * eff_scale_fr for u_red in unit_stage_active_red_fr]
    edge_c2p_actual_fr: dict[tuple[int, int], Fraction] = {ek: ev * eff_scale_fr for ek, ev in edge_c2p_unit_fr.items()}

    edge_overlap_records: list[dict[str, Any]] = [
        {
            "producer_stage_id": rec["producer_stage_id"],
            "consumer_stage_id": rec["consumer_stage_id"],
            "adjacent": rec["adjacent"],
            "l2_time_saved_us": round(_fr_to_float(rec["_l2_unit_fr"] * eff_scale_fr, "edge_l2_us"), 3),
            "store_load_overlap_us": round(_fr_to_float(rec["_sl_unit_fr"] * eff_scale_fr, "edge_sl_us"), 3),
        }
        for rec in raw_edge_records
        if (rec["_l2_unit_fr"] + rec["_sl_unit_fr"]) * eff_scale_fr > 0
    ]

    # Recover only work not already consumed by the producer/consumer overlap.
    rem_active_work_fr: list[Fraction] = [
        max(Fraction(0), stage_records[s]["t_active_us_fr"] - stage_active_reduced_fr[s]) for s in range(n_stages)
    ]
    per_stage_tail_rec_fr: list[Fraction] = [Fraction(0)] * n_stages
    for i in range(n_stages - 1):
        st = stage_records[i]
        st_nxt = stage_records[i + 1]
        tail_i_fr = st["t_tail_us_fr"]
        if tail_i_fr <= 0:
            continue
        rem_nxt_fr = rem_active_work_fr[i + 1]
        if rem_nxt_fr <= 0:
            continue
        nxt_depends_on_cur = st["node_id"] in st_nxt["parent_ids"]
        if not nxt_depends_on_cur:
            ready_work_fr = rem_nxt_fr
        else:
            ready_frac_fr = _edge_streaming_tile_ready_frac_exact(st, st_nxt)
            c2p_used_fr = edge_c2p_actual_fr.get((i, i + 1), Fraction(0))
            non_c2p_red_fr = max(Fraction(0), stage_active_reduced_fr[i + 1] - c2p_used_fr)
            c_before_c2p_fr = max(Fraction(0), st_nxt["t_active_us_fr"] - non_c2p_red_fr)
            ready_work_fr = min(rem_nxt_fr, max(Fraction(0), c_before_c2p_fr * ready_frac_fr - c2p_used_fr))
        rec_tail_fr_i = min(tail_i_fr, ready_work_fr)
        per_stage_tail_rec_fr[i] = rec_tail_fr_i
        rem_active_work_fr[i + 1] = max(Fraction(0), rem_active_work_fr[i + 1] - rec_tail_fr_i)
    per_stage_tail_rec: list[float] = [_fr_to_float(x, "per_stage_tail_rec") for x in per_stage_tail_rec_fr]

    # Per-stage paired exact tail residuals eliminate grouped pre-subtraction cancellation
    per_stage_unrec_tail_fr: list[Fraction] = [
        max(Fraction(0), st["t_tail_us_fr"] - per_stage_tail_rec_fr[i]) for i, st in enumerate(stage_records)
    ]
    obs_tail_fr = sum((st["t_tail_us_fr"] for st in stage_records), Fraction(0))
    unrec_tail_fr = sum(per_stage_unrec_tail_fr, Fraction(0))
    rec_tail_fr = obs_tail_fr - unrec_tail_fr
    final_stage_tail_wave_us = stage_records[-1]["t_tail_us"]
    observed_tail_wave_us = _fr_to_float(obs_tail_fr, "observed_tail_wave_us")
    recoverable_tail_wave_us = _fr_to_float(rec_tail_fr, "recoverable_tail_wave_us")
    unrecoverable_tail_wave_us = _fr_to_float(unrec_tail_fr, "unrecoverable_tail_wave_us")

    l2_handoff_saved_bytes_cap_fr = min(
        l2_saved_bytes_fr_tot, max(Fraction(0), q_stage_eff_bytes_fr - q_min_io_bytes_fr)
    )
    hbm_megakernel_bytes_fr = max(q_min_io_bytes_fr, q_stage_eff_bytes_fr - l2_handoff_saved_bytes_cap_fr)
    l2_handoff_saved_mb = _fr_to_float(l2_handoff_saved_bytes_cap_fr / Fraction(10**6), "l2_handoff_saved_mb")
    hbm_megakernel_mb = _fr_to_float(hbm_megakernel_bytes_fr / Fraction(10**6), "hbm_megakernel_mb")

    return Ledger(
        active_mega_fr=active_mega_fr,
        active_seq_fr=active_seq_fr,
        obs_tail_fr=obs_tail_fr,
        unrec_tail_fr=unrec_tail_fr,
        rec_tail_fr=rec_tail_fr,
        total_active_ov_fr=total_active_ov_fr,
        consumer_overlap_us=consumer_overlap_us,
        per_stage_tail_rec=per_stage_tail_rec,
        edge_overlap_records=edge_overlap_records,
        ordered_parents_by_stage=ordered_parents_by_stage,
        final_stage_tail_wave_us=final_stage_tail_wave_us,
        hbm_megakernel_mb=hbm_megakernel_mb,
        l2_handoff_saved_mb=l2_handoff_saved_mb,
        l2_handoff_time_saved_us=l2_handoff_time_saved_us,
        observed_tail_wave_us=observed_tail_wave_us,
        pure_store_load_overlap_us=pure_store_load_overlap_us,
        recoverable_tail_wave_us=recoverable_tail_wave_us,
        unrecoverable_tail_wave_us=unrecoverable_tail_wave_us,
    )
