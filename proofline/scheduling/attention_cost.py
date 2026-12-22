"""Issue work per actual scheduling task; price packed, split and paired orders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from proofline._native import nongemm
from proofline.scheduling.causal_tiles import (
    _stage1_paired_pigeonhole_work_floor,
    _stage1_pigeonhole_work_floor,
    _stage2_pigeonhole_merge_floor,
)
from proofline.scheduling.non_gemm_common import (
    _safe_float,
    _safe_fsum,
    _sm_load_balance_eff,
)
from proofline.scheduling.nongemm_policy import Attention


def _dominant_stage_binding(stage_dicts: Sequence[dict[str, float]]) -> str:
    """Attribute each sequential stage's realized duration to the exact resource achieving its max."""
    totals: dict[str, float] = {}
    for st in stage_dicts:
        if not st:
            continue
        # Python's max() uses strict `>` comparisons, preserving dict insertion order on exact ties.
        winner: str = max(st, key=st.__getitem__)
        totals[winner] = totals.get(winner, 0.0) + st[winner]
    if not totals:
        return "unknown"
    return max(totals, key=totals.__getitem__)


@dataclass(frozen=True, slots=True)
class Order:
    seconds: float
    mma: float
    sfu: float
    overlap: bool
    name: str
    tasks: int
    max_tiles: int
    waves: int
    efficiency: float
    fill: float


@dataclass(frozen=True, slots=True)
class AttentionCost:
    """One immutable cost environment per problem, shared by every tile."""

    policy: Attention
    machine: nongemm.Machine
    processors: int
    alu_rate: float
    scalar_rate: float
    bandwidth: float
    launch: float
    l2_bytes: float
    queries: int
    keys: int
    causal: bool
    decode: bool
    query_width: int
    value_width: int
    query_bytes: float
    page_size: int | None
    total_mma_flops: float
    useful_pairs: float
    compulsory_kv_bytes: float
    kv_bytes_per_pos: float
    output_bytes: float
    minimum: float
    batch_heads: int
    latent: bool


@dataclass(frozen=True, slots=True)
class Tile:
    """A geometry has one work profile per overlap mode, independent of launch staging."""

    br: int
    bc: int
    split_kv: int
    q_blocks: int
    head_groups_per_kv: int
    q_stat: dict[str, Any]
    groups: int
    packed: int

    def estimate(self, rates: AttentionCost, overlap_mode: bool) -> dict[str, Any]:
        tot_qblk_kv_tiles: int = int(self.q_stat["total_tiles"])
        valid_kv_pos_grp: int = int(self.q_stat["valid_kv_positions_per_group"])
        active_q_blocks: int = int(self.q_stat["active_q_blocks"])
        active_q_rows_covered: int = int(self.q_stat["active_q_rows_covered"])
        total_active_shards: int = int(self.q_stat["total_active_shards"])
        max_shard_tiles: int = int(self.q_stat["max_shard_tiles"])
        cta_static_imb: float = float(self.q_stat["static_imbalance_active"])
        cta_shard_imb: float = float(self.q_stat["shard_imbalance_active"])
        cta_zigzag_imb: float = float(self.q_stat["zigzag_imbalance_active"])
        merge_rows_shards: int = int(self.q_stat["merge_active_rows_shards"])
        max_merge_row_shards: int = int(self.q_stat["max_merge_row_shards"])

        cta_count: int = (self.groups * self.q_blocks) * self.split_kv
        active_cta_count: int = max(1, self.groups * total_active_shards)
        # Issued MMA pairs using ACTUAL packed head groups (NEVER double-charging GQA-packed heads!)
        issued_tile_pairs: float = _safe_float(
            self.groups * tot_qblk_kv_tiles * self.br * self.bc, "issued_tile_pairs"
        )
        useful_pairs_f: float = rates.useful_pairs
        tile_quant_mult: float = max(1.0, issued_tile_pairs / max(useful_pairs_f, 1.0))

        # Unified task-unit evaluator: task count, waves, sm_fill, causal imbalance, and
        # multi-wave pigeonhole floors ALWAYS refer to the exact same scheduling task unit!
        tile_mma_flops: float = 2.0 * float(self.br * self.bc * (rates.query_width + rates.value_width))
        issued_rescale_tile_rows: int = max(0, tot_qblk_kv_tiles - total_active_shards) * self.br
        issued_exp2_ops: float = issued_tile_pairs + _safe_float(
            self.groups * issued_rescale_tile_rows, "issued_rescale_exp2_ops"
        )

        def _eval_stage1_order(
            order_nm: str, task_ctas: int, pen_imb: float, max_unit_tiles: int, pig_mma: int, pig_sfu: int
        ) -> Order:
            waves, efficiency = _sm_load_balance_eff(task_ctas, rates.processors)
            fill: float = min(1.0, float(task_ctas) / float(rates.processors))
            overlap: bool = overlap_mode and max_unit_tiles >= rates.policy.overlap_min_tiles
            seconds, mma, sfu = rates.machine.overlap(
                rates.total_mma_flops * tile_quant_mult,
                issued_exp2_ops,
                _safe_float(pig_mma, "pigeon_mma_tiles") * tile_mma_flops,
                _safe_float(pig_sfu, "pigeon_sfu_ops"),
                max(1e-6, min(efficiency, fill)),
                pen_imb,
                0.0 if overlap else rates.policy.exposed_fraction,
            )
            return Order(
                seconds, mma, sfu, overlap, order_nm, task_ctas, max_unit_tiles, waves, efficiency, fill
            )

        can_try_zigzag: bool = bool(
            rates.causal and not rates.decode and active_q_blocks >= 2 and self.split_kv == 1
        )
        std_pen: float = cta_static_imb if can_try_zigzag else 1.0
        pigeon_mma_std, pigeon_sfu_std = _stage1_pigeonhole_work_floor(
            rates.queries,
            rates.keys,
            self.br,
            self.bc,
            rates.causal,
            self.split_kv,
            self.groups,
            rates.processors,
        )
        best_ord: Order = _eval_stage1_order(
            "standard",
            active_cta_count,
            std_pen,
            max_shard_tiles,
            pigeon_mma_std,
            pigeon_sfu_std,
        )
        if can_try_zigzag:
            zz_task_ctas: int = max(1, self.groups * int(self.q_stat["zigzag_num_tasks"]))
            zz_max_t: int = int(self.q_stat["zigzag_max_task_tiles"])
            pigeon_mma_zz, pigeon_sfu_zz = _stage1_paired_pigeonhole_work_floor(
                self.q_stat["zigzag_task_hist"], self.br, self.bc, self.groups, rates.processors
            )
            zz_ord: Order = _eval_stage1_order(
                "persistent_zigzag_causal",
                zz_task_ctas,
                cta_zigzag_imb,
                zz_max_t,
                pigeon_mma_zz,
                pigeon_sfu_zz,
            )
            if zz_ord.seconds < best_ord.seconds:
                best_ord = zz_ord
        # Causal-bounded in-bounds KV HBM traffic: clamps tail tiles to kv_len (never counts OOB keys or empty Q-blocks!)
        uncached_kv_bytes: float = (
            _safe_float(self.groups * valid_kv_pos_grp, "uncached_valid_kv_pos") * rates.kv_bytes_per_pos
        )
        q_groups_sharing_kv: int = max(1, self.head_groups_per_kv * active_q_blocks)
        kv_fits_l2: bool = rates.compulsory_kv_bytes <= rates.policy.kv_cache_fraction * rates.l2_bytes
        raw_kv_mult: float = (
            1.0
            if (kv_fits_l2 or q_groups_sharing_kv == 1)
            else min(
                float(q_groups_sharing_kv),
                1.0 + rates.policy.kv_reload_fraction * (q_groups_sharing_kv - 1),
            )
        )

        paged_aligned: bool = True
        paged_penalty: float = 1.0
        if rates.page_size is not None:
            paged_aligned = (self.bc % rates.page_size == 0) or (rates.page_size % self.bc == 0)
            paged_penalty = (
                rates.policy.aligned_page_factor if paged_aligned else rates.policy.unaligned_page_factor
            )

        kv_eff_bytes: float = (
            min(uncached_kv_bytes, max(rates.compulsory_kv_bytes, rates.compulsory_kv_bytes * raw_kv_mult))
            * paged_penalty
        )
        # Active non-empty Q-block bytes (tile-aligned >= compulsory active Q rows, consistent across split & non-split!)
        q_active_tile_bytes: float = (
            _safe_float(rates.batch_heads * active_q_rows_covered * rates.query_width, "q_active_tile_elems")
            * rates.query_bytes
        )
        if self.split_kv > 1:
            # Stage 1: only active non-empty shards load their own Q rows and write partial (O, LSE) workspace!
            ws_bytes: float = _safe_float(rates.batch_heads * merge_rows_shards, "ws_row_shards") * (
                float(rates.value_width) * 4.0 + 4.0
            )
            q_split_uncached: float = (
                _safe_float(rates.batch_heads * merge_rows_shards, "q_split_active_rows")
                * float(rates.query_width)
                * rates.query_bytes
            )
            q_split_bytes: float = (
                min(q_active_tile_bytes, q_split_uncached)
                if q_active_tile_bytes <= rates.policy.query_cache_fraction * rates.l2_bytes
                else q_split_uncached
            )
            stage1_hbm_bytes: float = q_split_bytes + kv_eff_bytes + ws_bytes
            t_stage1_hbm_s: float = stage1_hbm_bytes / rates.bandwidth
            stage1_s: float = max(best_ord.seconds, t_stage1_hbm_s, rates.launch)

            # Stage 2 merge kernel: active merge CTAs drive compute parallelism; full-output launch also covers zero-fill CTAs for fully masked causal Q-blocks!
            stage2_ctas: int = max(1, rates.batch_heads * active_q_blocks)
            stage2_launched_ctas: int = max(1, rates.batch_heads * self.q_blocks)
            _, s2_eff = _sm_load_balance_eff(stage2_ctas, rates.processors)
            s2_par: float = max(1e-6, min(s2_eff, min(1.0, float(stage2_ctas) / float(rates.processors))))
            s2_alu_ops: float = _safe_float(rates.batch_heads * merge_rows_shards, "s2_row_shards") * (
                2.0 * float(rates.value_width) + 4.0
            )
            s2_sfu_ops: float = _safe_float(rates.batch_heads * merge_rows_shards, "s2_sfu")
            per_sm_fp32: float = rates.alu_rate / float(rates.processors)
            pigeon_merge_work: int = _stage2_pigeonhole_merge_floor(
                rates.queries,
                rates.keys,
                self.br,
                self.bc,
                rates.causal,
                self.split_kv,
                rates.batch_heads,
                rates.processors,
            )
            crit_merge_alu_s: float = (
                _safe_float(max(max_merge_row_shards, pigeon_merge_work), "pigeon_merge_work")
                * (2.0 * float(rates.value_width) + 4.0)
            ) / per_sm_fp32
            crit_merge_sfu_s: float = _safe_float(
                max(max_merge_row_shards, pigeon_merge_work), "pigeon_merge_work_sfu"
            ) / (rates.scalar_rate / float(rates.processors))
            stage2_comp_s: float = max(
                (s2_alu_ops / rates.alu_rate) / s2_par,
                (s2_sfu_ops / rates.scalar_rate) / s2_par,
                crit_merge_alu_s,
                crit_merge_sfu_s,
            )
            stage2_hbm_bytes: float = ws_bytes + rates.output_bytes
            t_stage2_hbm_s: float = stage2_hbm_bytes / rates.bandwidth
            stage2_s: float = max(stage2_comp_s, t_stage2_hbm_s, rates.launch)

            t_eff_s: float = stage1_s + stage2_s
            total_hbm_bytes: float = _safe_fsum([stage1_hbm_bytes, stage2_hbm_bytes], "total_hbm_bytes")
            t_hbm_s: float = total_hbm_bytes / rates.bandwidth
            sched_kind: str = "flash_decoding_split_kv"
            s1_comp_key: str = "sfu_exp2" if best_ord.sfu > best_ord.mma else "tensor_core_mma"
            binding: str = _dominant_stage_binding(
                [
                    {
                        "hbm_kv_bandwidth": t_stage1_hbm_s,
                        s1_comp_key: best_ord.seconds,
                        "launch_latency": rates.launch,
                    },
                    {
                        "split_kv_merge_workspace_hbm": t_stage2_hbm_s,
                        "split_kv_merge_compute": stage2_comp_s,
                        "launch_latency": rates.launch,
                    },
                ]
            )
        else:
            ws_bytes = 0.0
            stage2_launched_ctas = 0
            total_hbm_bytes = _safe_fsum(
                [q_active_tile_bytes, kv_eff_bytes, rates.output_bytes], "total_hbm_bytes"
            )
            t_hbm_s = total_hbm_bytes / rates.bandwidth
            t_eff_s = max(best_ord.seconds, t_hbm_s, rates.launch)
            sched_kind = (
                "flash_attn_mla"
                if rates.latent
                else ("flash_attn_gqa_packed" if self.packed > 1 else "flash_attn_standard")
            )
            s1_comp_key = "sfu_exp2" if best_ord.sfu > best_ord.mma else "tensor_core_mma"
            binding = _dominant_stage_binding(
                [
                    {
                        "hbm_kv_bandwidth": t_hbm_s,
                        s1_comp_key: best_ord.seconds,
                        "launch_latency": rates.launch,
                    }
                ]
            )
        empty_q_blocks: int = max(0, self.q_blocks - active_q_blocks)
        empty_q_zero_fill_ctas: int = (
            (rates.batch_heads * empty_q_blocks) if self.split_kv > 1 else (self.groups * empty_q_blocks)
        )
        # Account explicitly for zero-fill output writeback CTAs on fully masked causal Q-blocks
        launched_cta_count: int = (
            (best_ord.tasks + empty_q_zero_fill_ctas)
            if best_ord.name == "persistent_zigzag_causal"
            else cta_count
        )
        # Report true CTA/shard imbalance independently of whether zigzag timing penalty applied
        reported_cta_imb: float = (
            cta_zigzag_imb if best_ord.name == "persistent_zigzag_causal" else cta_shard_imb
        )
        lb_tol_s: float = max(1e-12, 1e-12 * max(t_eff_s, rates.minimum))
        if t_eff_s + lb_tol_s < rates.minimum:
            raise AssertionError(f"Attention candidate {t_eff_s} violated model lower bound {rates.minimum}")

        sfu_ratio: float = (best_ord.sfu / best_ord.mma) if best_ord.mma > 0.0 else 0.0
        return {
            "schedule_kind": sched_kind,
            "schedule_order": best_ord.name,
            "Br": self.br,
            "Bc": self.bc,
            "split_kv": self.split_kv,
            "gqa_packed_heads": self.packed,
            "cta_count": launched_cta_count,
            "active_non_empty_ctas": best_ord.tasks,
            "empty_q_zero_fill_ctas": empty_q_zero_fill_ctas,
            "stage2_merge_launched_ctas": stage2_launched_ctas,
            "max_kv_tiles_per_shard": max_shard_tiles,
            "max_kv_tiles_per_scheduling_task": best_ord.max_tiles,
            "waves": best_ord.waves,
            "wave_efficiency": round(best_ord.efficiency, 4),
            "sm_fill_ratio": round(best_ord.fill, 4),
            "tile_quant_mult": round(tile_quant_mult, 4),
            "cta_causal_imbalance_x": round(reported_cta_imb, 3),
            "sfu_mma_overlap_modeled": best_ord.overlap,
            "paged_kv_aligned": paged_aligned,
            "split_kv_workspace_mib": round(ws_bytes / (1024.0**2), 4),
            "total_hbm_mb": round(total_hbm_bytes / 1e6, 4),
            "t_mma_us": round(best_ord.mma * 1e6, 3),
            "t_sfu_exp2_us": round(best_ord.sfu * 1e6, 3),
            "t_hbm_us": round(t_hbm_s * 1e6, 3),
            "sfu_to_mma_ratio": round(sfu_ratio, 3),
            "est_effective_us": round(t_eff_s * 1e6, 3),
            "binding": binding,
            "_raw_est_s": t_eff_s,
            "_raw_ws": ws_bytes,
            "_raw_sfu_ratio": sfu_ratio,
            "_raw_causal_imb": reported_cta_imb,
            "_can_try_zigzag": can_try_zigzag,
        }
