"""Translate integer attention geometry and render the retained native schedules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from proofline._native import attention_search as native
from proofline._utils import ceil_div as _ceil_div
from proofline.scheduling.causal_tiles import (
    _causal_qblock_kv_counts,
    _stage1_paired_pigeonhole_work_floor,
    _stage1_pigeonhole_work_floor,
    _stage2_pigeonhole_merge_floor,
)
from proofline.scheduling.non_gemm_common import (
    _safe_float,
    _sm_load_balance_eff,
)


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
class AttentionBatch:
    """Integer domain for exact masking and wave counts, including >64-bit problems."""

    queries: int
    keys: int
    width: int
    heads: int
    batch_kv_heads: int
    group_heads: int
    processors: int
    causal: bool
    decode: bool
    page_size: int | None

    def page_aligned(self, columns: int) -> bool:
        page: int | None = self.page_size
        return page is None or columns % page == 0 or page % columns == 0

    def fits_word(self) -> bool:
        return (
            max(
                self.queries,
                self.keys,
                self.width,
                self.batch_kv_heads,
                self.group_heads,
                self.processors,
            ).bit_length()
            <= 64
        )


@dataclass(frozen=True, slots=True)
class LaunchDomain:
    warps: tuple[int, ...]
    stages: tuple[int, ...]
    barrier: int
    l2_bytes: float
    register_cap: int
    overlap: bool


@dataclass(frozen=True, slots=True)
class AttentionWork:
    query_width: int
    value_width: int
    query_bytes: float
    kv_bytes: float
    mma_work: float
    useful_pairs: float
    compulsory_kv: float
    output_bytes: float
    floor: float
    paged: bool
    latent: bool


@dataclass(frozen=True, slots=True)
class Tile:
    br: int
    bc: int
    split: int
    packed: int
    k_pad: int
    v_pad: int

    def lower(self, batch: AttentionBatch) -> native.Tile:
        return native.Tile(
            self.br,
            self.bc,
            self.split,
            self.packed,
            self.k_pad,
            self.v_pad,
            batch.page_aligned(self.bc),
        )

    def mask(self, batch: AttentionBatch) -> tuple[int, int, int, int, bool, int]:
        return batch.queries, batch.keys, self.br, self.bc, batch.causal, self.split

    def wide_population(self, batch: AttentionBatch) -> native.Population:
        """Periodic geometry for masks outside the bounded native histogram."""
        br, bc, split = self.br, self.bc, self.split
        groups_per_head: int = _ceil_div(batch.group_heads, self.packed)
        groups: int = groups_per_head * batch.batch_kv_heads
        mask: tuple[int, int, int, int, bool, int] = self.mask(batch)
        stats: dict[str, Any] = _causal_qblock_kv_counts(*mask)
        active: int = stats["active_q_blocks"]
        shards: int = stats["total_active_shards"]
        tiles: int = stats["total_tiles"]
        can_pair: bool = batch.causal and not batch.decode and active >= 2 and split == 1

        def tasks(
            count: int, imbalance: float, largest: int, floors: tuple[int, int]
        ) -> native.Tasks:
            total: int = groups * count
            _, efficiency = _sm_load_balance_eff(total, batch.processors)
            return native.Tasks(
                efficiency,
                min(1.0, total / batch.processors),
                imbalance,
                largest,
                _safe_float(floors[0], "pigeon_mma_tiles"),
                _safe_float(floors[1], "pigeon_sfu_ops"),
            )

        standard: native.Tasks = tasks(
            shards,
            stats["static_imbalance_active"] if can_pair else 1.0,
            stats["max_shard_tiles"],
            _stage1_pigeonhole_work_floor(*mask, groups, batch.processors),
        )
        paired: native.Tasks | None = None
        if can_pair:
            paired = tasks(
                stats["zigzag_num_tasks"],
                stats["zigzag_imbalance_active"],
                stats["zigzag_max_task_tiles"],
                _stage1_paired_pigeonhole_work_floor(
                    stats["zigzag_task_hist"], br, bc, groups, batch.processors
                ),
            )
        merge_parallelism: float = 1.0
        merge_floor: int = 0
        if split > 1:
            merge_ctas: int = batch.heads * active
            _, efficiency = _sm_load_balance_eff(merge_ctas, batch.processors)
            merge_parallelism = max(1e-6, min(efficiency, merge_ctas / batch.processors))
            merge_floor = max(
                stats["max_merge_row_shards"],
                _stage2_pigeonhole_merge_floor(*mask, batch.heads, batch.processors),
            )
        return native.Population(
            self.lower(batch),
            standard,
            paired,
            _safe_float(groups * tiles * br * bc, "issued_tile_pairs"),
            _safe_float(groups * max(0, tiles - shards) * br, "issued_rescale_exp2_ops"),
            _safe_float(groups * stats["valid_kv_positions_per_group"], "uncached_valid_kv_pos"),
            groups_per_head * active,
            _safe_float(
                batch.heads * stats["active_q_rows_covered"] * batch.width, "q_active_tile_elems"
            ),
            _safe_float(batch.heads * stats["merge_active_rows_shards"], "ws_row_shards"),
            merge_parallelism,
            _safe_float(merge_floor, "pigeon_merge_work"),
        )

    def tag(self, row: dict[str, Any]) -> dict[str, int]:
        return {
            "Br": self.br,
            "Bc": self.bc,
            "num_warps": row["num_warps"],
            "num_stages": row["num_stages"],
            "split_kv": self.split,
            "gqa_packed_heads": self.packed,
        }

    def render(
        self,
        row: dict[str, Any],
        batch: AttentionBatch,
        useful_pairs: float,
        bandwidth: float,
        latent: bool,
        k_layout: dict[str, Any],
        v_layout: dict[str, Any],
        smem_limit: float,
    ) -> dict[str, Any]:
        stats: dict[str, Any] = _causal_qblock_kv_counts(*self.mask(batch))
        groups_per_head: int = _ceil_div(batch.group_heads, self.packed)
        groups: int = groups_per_head * batch.batch_kv_heads
        tail: float = (
            float(batch.queries * batch.group_heads) / float(groups_per_head * self.br)
            if batch.decode
            else float(batch.queries) / float(stats["q_blocks"] * self.br)
        )
        paired: bool = row["paired"]
        split: bool = self.split > 1
        tasks: int = groups * (
            stats["zigzag_num_tasks"] if paired else stats["total_active_shards"]
        )
        waves, efficiency = _sm_load_balance_eff(tasks, batch.processors)
        blocks: int = stats["q_blocks"]
        empty: int = (batch.heads if split else groups) * (blocks - stats["active_q_blocks"])
        imbalance: float = (
            stats["zigzag_imbalance_active"] if paired else stats["shard_imbalance_active"]
        )
        ratio: float = row["scalar"] / row["tensor"] if row["tensor"] > 0 else 0.0
        occupancy: float = row["occupancy_pct"]
        swizzle: str = (
            k_layout["desc"]
            if k_layout["desc"] == v_layout["desc"]
            else f"K:{k_layout['desc']},V:{v_layout['desc']}"
        )
        return {
            **self.tag(row),
            "schedule_kind": "flash_decoding_split_kv"
            if split
            else "flash_attn_mla"
            if latent
            else "flash_attn_gqa_packed"
            if self.packed > 1
            else "flash_attn_standard",
            "schedule_order": "persistent_zigzag_causal" if paired else "standard",
            "cta_count": tasks + empty if paired else groups * blocks * self.split,
            "active_non_empty_ctas": tasks,
            "empty_q_zero_fill_ctas": empty,
            "stage2_merge_launched_ctas": batch.heads * blocks if split else 0,
            "max_kv_tiles_per_shard": stats["max_shard_tiles"],
            "max_kv_tiles_per_scheduling_task": stats["zigzag_max_task_tiles"]
            if paired
            else stats["max_shard_tiles"],
            "waves": waves,
            "wave_efficiency": round(efficiency, 4),
            "sm_fill_ratio": round(min(1.0, tasks / batch.processors), 4),
            "tile_quant_mult": round(
                max(
                    1.0,
                    float(groups * stats["total_tiles"] * self.br * self.bc) / useful_pairs,
                ),
                4,
            ),
            "cta_causal_imbalance_x": round(imbalance, 3),
            "sfu_mma_overlap_modeled": row["sfu_mma_overlap_modeled"],
            "paged_kv_aligned": batch.page_aligned(self.bc),
            "split_kv_workspace_mib": round(row["workspace"] / (1024.0**2), 4),
            "total_hbm_mb": round(row["traffic"] / 1e6, 4),
            "t_mma_us": round(row["tensor"] * 1e6, 3),
            "t_sfu_exp2_us": round(row["scalar"] * 1e6, 3),
            "t_hbm_us": round(row["traffic"] / bandwidth * 1e6, 3),
            "sfu_to_mma_ratio": round(ratio, 3),
            "est_effective_us": round(row["seconds"] * 1e6, 3),
            "binding": row["binding"],
            "_raw_sfu_ratio": ratio,
            "_raw_causal_imb": imbalance,
            "_can_try_zigzag": batch.causal
            and not batch.decode
            and stats["active_q_blocks"] >= 2
            and not split,
            "m_tail_efficiency": round(min(1.0, max(1e-6, tail)), 4),
            "smem_limit_per_cta_kb": round(smem_limit, 1),
            "smem_swizzle": swizzle,
            "smem_bank_conflict_free": bool(
                k_layout["conflict_free"] and v_layout["conflict_free"]
            ),
            "staged_smem_kb": round(row["smem_bytes"] / 1024.0, 2),
            "est_regs_per_thread": row["est_regs_per_thread"],
            "occupancy_pct": occupancy if occupancy >= 0 else None,
            "active_ctas_per_sm": row["active_ctas_per_sm"] if occupancy >= 0 else None,
            "occupancy_limiter": row["occupancy_limiter"],
            "next_reg_cliff_down": row["next_reg_cliff_down"] or None,
        }
