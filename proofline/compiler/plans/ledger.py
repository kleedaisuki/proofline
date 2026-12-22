"""Charge reloads, stores and work overlap once in exact units."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from proofline._native import boundaries
from proofline.compiler.plans.operators import _edge_streaming_tile_ready_frac_exact
from proofline.compiler.plans.policy import Launch
from proofline.compiler.plans.quantities import _fr_to_float
from proofline.compiler.plans.stages import StageRecord, Stages


@dataclass(frozen=True)
class Ledger:
    native: boundaries.Ledger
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
    records: list[StageRecord] = stages.stage_records
    index: dict[int, int] = stages.stage_idx_by_node_id
    parents: list[list[int]] = [[index[p] for p in row["parent_ids"]] for row in records]
    # The semantic adapter knows which neighboring slices are independently
    # streamable. The native ledger owns scheduling and all conservation rules.
    ready: list[Fraction] = [
        _edge_streaming_tile_ready_frac_exact(records[i - 1], row)
        if i and i - 1 in parents[i] else Fraction(0)
        for i, row in enumerate(records)
    ]
    native: boundaries.Ledger = boundaries.allocate(
        records,
        parents,
        ready,
        (
            Fraction(10**6) / bw_fr,
            Fraction(str(launch.l2_share)) * l2_bytes_fr,
            q_min_io_bytes_fr,
            q_stage_eff_bytes_fr,
            active_roofline_floor_fr,
            ov_eff_fr,
            Fraction(str(launch.overlap_share)),
        ),
    )
    _fr_to_float(native.active_us, "Stage active time sum")
    _fr_to_float(native.hidden_us, "total_active_overlap_us")
    return Ledger(
        native=native,
        consumer_overlap_us=[_fr_to_float(value, "consumer_overlap_us") for value in native.overlap],
        per_stage_tail_rec=[_fr_to_float(value, "per_stage_tail_rec") for value in native.recovery],
        edge_overlap_records=[
            {
                "producer_stage_id": p,
                "consumer_stage_id": i,
                "adjacent": i == p + 1,
                "l2_time_saved_us": round(_fr_to_float(l2, "edge_l2_us"), 3),
                "store_load_overlap_us": round(_fr_to_float(stream, "edge_sl_us"), 3),
            }
            for p, i, l2, stream in native.handoffs
        ],
        ordered_parents_by_stage=native.parents,
        final_stage_tail_wave_us=records[-1]["t_tail_us"],
        hbm_megakernel_mb=_fr_to_float(native.remaining_bytes / 10**6, "hbm_megakernel_mb"),
        l2_handoff_saved_mb=_fr_to_float(native.saved_bytes / 10**6, "l2_handoff_saved_mb"),
        l2_handoff_time_saved_us=_fr_to_float(native.l2_us, "l2_handoff_time_saved_us"),
        observed_tail_wave_us=_fr_to_float(native.observed_us, "observed_tail_wave_us"),
        pure_store_load_overlap_us=_fr_to_float(native.stream_us, "pure_store_load_overlap_us"),
        recoverable_tail_wave_us=_fr_to_float(native.recovered_us, "recoverable_tail_wave_us"),
        unrecoverable_tail_wave_us=_fr_to_float(native.unrecovered_us, "unrecoverable_tail_wave_us"),
    )
