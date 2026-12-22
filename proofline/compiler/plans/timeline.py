"""Scale stage timelines for display without changing the cost ledger."""

from __future__ import annotations

import math
from typing import Any

from proofline.compiler.plans.ledger import Ledger
from proofline.compiler.plans.stages import StageRecord


def timeline(
    stage_records: list[StageRecord],
    ledger: Ledger,
    tau_graph_us: float,
    t_grid_drain_us: float,
    t_atomic_sync_us: float,
    t_seq_graph_us: float,
    t_megakernel_est_us: float,
) -> dict[str, Any]:
    n_stages: int = len(stage_records)
    # Build aligned Sequential vs Persistent Megakernel timeline stages (capped at 24 for compact offline SVG)
    max_timeline_stages = 24
    timeline_stages: list[dict[str, Any]] = []
    seq_cursor = tau_graph_us
    mega_cursor = tau_graph_us
    prev_mega_start = tau_graph_us
    seq_raw_spans: list[tuple[float, float, float, float, float, float, float]] = []
    mega_raw_spans: list[tuple[float, float, float, float, float]] = []

    for i, st in enumerate(stage_records):
        bubble_i = 0.0
        if i > 0:
            bubble_i = tau_graph_us + (t_grid_drain_us if st["has_parent"] else 0.0) + stage_records[i - 1]["t_tail_us"]
        seq_b_start = seq_cursor
        seq_s_start = seq_cursor + bubble_i
        dur_i = st["t_active_us"]
        # Proportional visual split including excess HK IO so HK-dominated stages with comp>0 still reflect IO attribution
        p_load_base = st["t_load_wt_us"] + st["t_read_act_us"]
        p_comp = st["t_comp_us"]
        p_store = st["t_store_act_us"]
        excess_hk_io = max(0.0, st["t_hk_us"] - (p_load_base + p_store))
        p_load = p_load_base + excess_hk_io
        p_max = max(p_load, p_comp, p_store)
        if p_max > 0.0 and dur_i > 0.0:
            norm_sum = (p_load / p_max) + (p_comp / p_max) + (p_store / p_max)
            load_vis = dur_i * ((p_load / p_max) / norm_sum)
            store_vis = dur_i * ((p_store / p_max) / norm_sum)
        else:
            load_vis = 0.0
            store_vis = 0.0
        seq_load_end = seq_s_start + load_vis
        seq_comp_end = seq_s_start + max(load_vis, dur_i - store_vis)
        seq_tail_start = seq_s_start + dur_i
        seq_s_end = seq_tail_start + (ledger.final_stage_tail_wave_us if i == n_stages - 1 else 0.0)
        seq_cursor = seq_s_end
        if i < max_timeline_stages:
            seq_raw_spans.append(
                (seq_b_start, seq_s_start, seq_load_end, seq_comp_end, seq_tail_start, seq_s_end, bubble_i)
            )

        ov_cons_i = ledger.consumer_overlap_us[i]
        sync_i = t_atomic_sync_us if (i > 0 and st["has_parent"]) else 0.0
        unrec_tail_prev = (stage_records[i - 1]["t_tail_us"] - ledger.per_stage_tail_rec[i - 1]) if i > 0 else 0.0
        unshifted_start = mega_cursor + sync_i + unrec_tail_prev
        mega_s_start = max(prev_mega_start, tau_graph_us, unshifted_start - ov_cons_i)
        actual_vis_shift = max(0.0, unshifted_start - mega_s_start)
        mega_tail_start = mega_s_start + dur_i
        mega_s_end = mega_tail_start + (ledger.final_stage_tail_wave_us if i == n_stages - 1 else 0.0)
        prev_mega_start = mega_s_start
        mega_cursor = max(mega_cursor, mega_s_end)
        if i < max_timeline_stages:
            mega_raw_spans.append((mega_s_start, mega_tail_start, mega_s_end, ov_cons_i, actual_vis_shift))

    # Normalize-first coordinate scaling avoids `target_time / raw_cursor` overflow on extreme finite floors
    def _scale_vis_time(raw_val: float, raw_cursor: float, target_total: float) -> float:
        if raw_cursor <= 0.0:
            return 0.0
        if raw_val == 0.0:
            return 0.0
        if target_total == raw_cursor:
            return raw_val
        frac = raw_val / raw_cursor
        res_v = frac * target_total
        return res_v if math.isfinite(res_v) else target_total

    seq_scale_opt: float | None = 1.0
    if seq_cursor > 0.0:
        try:
            _ss = t_seq_graph_us / seq_cursor
            seq_scale_opt = _ss if math.isfinite(_ss) else None
        except OverflowError:
            seq_scale_opt = None
    mega_scale_opt: float | None = 1.0
    if mega_cursor > 0.0:
        try:
            _ms = t_megakernel_est_us / mega_cursor
            mega_scale_opt = _ms if math.isfinite(_ms) else None
        except OverflowError:
            mega_scale_opt = None

    for i, st in enumerate(stage_records[:max_timeline_stages]):
        sb0, ss0, sl1, sc1, sts1, se1, bub = seq_raw_spans[i]
        ms0, mts1, me1, ov_adj_i, vis_shift_i = mega_raw_spans[i]
        timeline_stages.append(
            {
                "stage_id": st["stage_id"],
                "name": st["name"],
                "kind": st["kind"],
                "family": st["family"],
                "n_ctas": st["n_ctas"],
                "has_parent": st["has_parent"],
                "seq_bubble_start_us": round(_scale_vis_time(sb0, seq_cursor, t_seq_graph_us), 3),
                "seq_start_us": round(_scale_vis_time(ss0, seq_cursor, t_seq_graph_us), 3),
                "seq_load_end_us": round(_scale_vis_time(sl1, seq_cursor, t_seq_graph_us), 3),
                "seq_compute_end_us": round(_scale_vis_time(sc1, seq_cursor, t_seq_graph_us), 3),
                "seq_tail_start_us": round(_scale_vis_time(sts1, seq_cursor, t_seq_graph_us), 3),
                "seq_end_us": round(_scale_vis_time(se1, seq_cursor, t_seq_graph_us), 3),
                "boundary_bubble_us": round(bub, 3),
                "boundary_bubble_visual_us": round(_scale_vis_time(bub, seq_cursor, t_seq_graph_us), 3),
                "store_act_us": round(st["t_store_act_us"], 3),
                "load_wt_us": round(st["t_load_wt_us"], 3),
                "mega_start_us": round(_scale_vis_time(ms0, mega_cursor, t_megakernel_est_us), 3),
                "mega_tail_start_us": round(_scale_vis_time(mts1, mega_cursor, t_megakernel_est_us), 3),
                "mega_end_us": round(_scale_vis_time(me1, mega_cursor, t_megakernel_est_us), 3),
                "overlapped_us": round(ov_adj_i, 3),
                "overlapped_visual_us": round(_scale_vis_time(vis_shift_i, mega_cursor, t_megakernel_est_us), 3),
            }
        )

    return {
        "timeline_stages": timeline_stages,
        "timeline_truncated": n_stages > max_timeline_stages,
        "timeline_total_stages": n_stages,
        "timeline_visual_scaled": bool(
            seq_scale_opt is None
            or mega_scale_opt is None
            or abs(seq_scale_opt - 1.0) > 1e-6
            or abs(mega_scale_opt - 1.0) > 1e-6
        ),
        "timeline_seq_scale": round(seq_scale_opt, 6) if seq_scale_opt is not None else None,
        "timeline_mega_scale": round(mega_scale_opt, 6) if mega_scale_opt is not None else None,
    }
