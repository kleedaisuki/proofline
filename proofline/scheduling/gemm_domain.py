"""Lower hardware capabilities and mutable user choices into a finite GEMM domain.

The same lowering serves the recommender and proof. The latter turns off shape
pruning and preserves every feasible candidate, including objective ties.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from proofline._native import occupancy, schedule
from proofline.hardware.arch_specs import (
    ArchCapability,
    _compute_sm_occupancy_ro,
    _occupancy_limits,
    get_arch_capability,
)
from proofline.hardware.devices import GPU, dtype_bytes
from proofline.scheduling.banks import _simulate_smem_bank_conflict_way
from proofline.scheduling.layout_policy import LAYOUT, LayoutPolicy
from proofline.scheduling.policies import GemmPolicy, resolve_policy

Report = dict[str, Any]
Swizzle = tuple[str, int, Report]
Strategy = tuple[str, int, int, int, float, float]


@dataclass(frozen=True)
class Machine:
    limits: occupancy.Limits
    sms: int
    bandwidth: float
    dram_latency: float
    alu_rate: float
    launch: float


def machine(dev: GPU) -> Machine:
    cap: ArchCapability = get_arch_capability(dev)
    return Machine(
        _occupancy_limits(dev),
        dev.sm_count,
        dev.BW,
        cap.est_dram_latency_ns * 1e-9,
        dev.peak_flops("fp32"),
        dev.tau_graph,
    )


@dataclass(frozen=True)
class Gemm:
    m: int
    n: int
    k: int
    batch: int
    element_bytes: float
    mma_rate: float
    l2_rate: float
    l2_bytes: float
    tmem_per_sm: float
    has_tmem: bool


@dataclass(frozen=True)
class Axes:
    blocks: tuple[tuple[int, int, float, bool], ...]
    inner: tuple[tuple[int, int, float], ...]
    strategies: tuple[Strategy, ...]
    max_registers: int
    barrier_bytes: int
    exhaustive: bool
    reference: tuple[int, int]


@dataclass(frozen=True)
class Reference:
    ctas: int
    wave: float
    m_utilization: float
    n_utilization: float
    duration_us: float
    epilogue_bytes: float
    epilogue_us: float
    bm: int
    bn: int


@dataclass(frozen=True)
class Search:
    reference: Reference
    rows: list[Report]
    rejected: list[Report]
    attempted: int
    feasible: int
    selected: int
    histogram: dict[str, int]


@lru_cache(maxsize=512)
def _swizzle(bk: int, elem_bytes: int, cap: ArchCapability, layout: LayoutPolicy) -> Swizzle:
    row_bytes: int = bk * elem_bytes
    width: int = layout.alignment_bytes
    vec_b: int = max(elem_bytes, min(width, layout.max_vector_bytes, row_bytes & -row_bytes))
    params: tuple[int, int, int] | None = None
    padding: int = max(1, width // elem_bytes)
    mode: str = f"PAD_+{padding}_ELEMS"
    for label, (bits, base, shift) in layout.swizzles:
        if (1 << base) == width and row_bytes % (1 << (base + bits)) == 0:
            mode, params, padding = label, (bits, base, shift), 0
            break

    def conflict(stride: int, swizzle: tuple[int, int, int] | None) -> int:
        return _simulate_smem_bank_conflict_way(
            rows=32,
            cols=bk,
            elem_bytes=elem_bytes,
            row_stride_elems=stride,
            access_mode="col",
            vec_bytes=vec_b,
            banks=cap.smem_banks,
            bank_width_bytes=cap.smem_bank_width_bytes,
            warp_size=cap.warp_size,
            swizzle=swizzle,
        )[0]

    before: int = conflict(bk, None)
    after: int = conflict(bk + padding, params)
    return (
        mode,
        padding,
        {
            "recommended_mode": mode,
            "pad_elems_per_row": padding,
            "simulated_vec_bytes": vec_b,
            "unswizzled_col_conflict_way": before,
            "repaired_col_conflict_way": after,
            "xor_swizzle_conflict_free": after == 1,
            "evidence": "DERIVED",
        },
    )


def _simulate_l2_swizzle_reuse(
    tiles_m: int, tiles_n: int, bm: int, bn: int, k: int, b_elem: float, n_sm: int, l2_bytes: float
) -> tuple[int, float]:
    return schedule.grouped_reuse(
        tiles_m,
        tiles_n,
        bm * (k * b_elem),
        bn * (k * b_elem),
        n_sm,
        l2_bytes,
        resolve_policy("gemm", GemmPolicy),
    )


def _simulate_stream_k_partitions(
    base_ctas: int, k_iters: int, persistent_ctas: int
) -> tuple[int, float, int]:
    return schedule.partitions(base_ctas, k_iters, max(1, persistent_ctas))


@lru_cache(maxsize=512)
def _strategies(
    cap: ArchCapability, policy: GemmPolicy, split: bool, stream: bool, specialize: bool
) -> tuple[Strategy, ...]:
    async_copy: bool = cap.has_cp_async or cap.has_tma
    grouped: bool = cap.has_wgmma or cap.has_tcgen05
    stages: tuple[int, ...] = policy.async_stages if async_copy else policy.sync_stages
    modes: list[tuple[str, int]] = []
    for mode in policy.modes:
        if mode == "split_k_two_stage":
            if split:
                modes.extend((mode, sk) for sk in policy.split_k)
        elif mode == "stream_k_persistent":
            if stream:
                modes.append((mode, 1))
        elif mode == "warp_specialized_persistent":
            if specialize and grouped and cap.has_setmaxnreg:
                modes.append((mode, 1))
        else:
            modes.append((mode, 1))

    out: list[Strategy] = []
    for kind, factor in modes:
        special: bool = kind == "warp_specialized_persistent"
        for nw in policy.specialized_warps if special else policy.warps:
            if nw > cap.max_warps_per_sm:
                continue
            for depth in stages:
                if special and depth < policy.specialize_min_stages:
                    continue
                deep: bool = depth >= policy.pipeline_min_stages
                efficiency: float = 1.0
                if grouped and not special:
                    efficiency = (
                        policy.group_mma_deep_efficiency
                        if deep
                        else policy.group_mma_shallow_efficiency
                    )
                elif async_copy and not deep and not special:
                    efficiency = policy.async_efficiency
                out.append((kind, factor, nw, depth, efficiency, efficiency if grouped else 1.0))
    return tuple(out)


def _domain(
    problem: Gemm,
    cap: ArchCapability,
    atom: tuple[int, int, int],
    policy: GemmPolicy,
    strategies: tuple[Strategy, ...],
    max_regs: int,
    exhaustive: bool,
) -> tuple[Axes, dict[int, Swizzle]]:
    def large(tile: int, extent: int) -> bool:
        return not exhaustive and tile > max(
            policy.oversize_floor, extent * policy.oversize_multiple
        )

    # A problem smaller than the entire configured grid still admits masked
    # tiles. In that case retain the declared choices, never inject a new tile.
    pairs = (
        tuple(
            (m, n) for m, n in policy.tiles if not large(m, problem.m) and not large(n, problem.n)
        )
        or policy.tiles
    )
    am, an, ak = atom
    blocks: list[tuple[int, int, float, bool]] = []
    for m, n in pairs:
        issue: float = next(
            (v for area, v in policy.issue_efficiency_by_area if m * n <= area), 1.0
        )
        blocks.append((m, n, issue, m >= am and n >= min(an, policy.specialize_n_cap)))
    inner: list[tuple[int, int, float]] = []
    audits: dict[int, Swizzle] = {}
    layout: LayoutPolicy = LAYOUT["shared_memory"]
    for k in policy.block_k:
        if (ak > 1 and k % ak) or (inner and large(k, problem.k)):
            continue
        audits[k] = _swizzle(k, math.ceil(problem.element_bytes), cap, layout)
        efficiency: float = next(
            (
                v
                for threshold, v in policy.loop_efficiency_by_row_bytes
                if k * problem.element_bytes < threshold
            ),
            1.0,
        )
        inner.append((k, audits[k][1], efficiency))
    return Axes(
        tuple(blocks),
        tuple(inner),
        strategies,
        max_regs,
        policy.barrier_bytes if cap.has_tma else 0,
        exhaustive,
        (
            next(
                (v for limit, v in policy.reference_m if problem.m <= limit),
                policy.reference_m_default,
            ),
            next(
                (v for limit, v in policy.reference_n if problem.n <= limit),
                policy.reference_n_default,
            ),
        ),
    ), audits


def _describe(
    row: Report,
    p: Gemm,
    cap: ArchCapability,
    policy: GemmPolicy,
    mma: str,
    atom: tuple[int, int, int],
    audits: dict[int, Swizzle],
) -> None:
    bm, bn, bk = row["BLOCK_M"], row["BLOCK_N"], row["BLOCK_K"]
    ws: bool = row["schedule_kind"] == "warp_specialized_persistent"
    mode, _, audit = audits[bk]
    triton: Report = {
        "BLOCK_SIZE_M": bm,
        "BLOCK_SIZE_N": bn,
        "BLOCK_SIZE_K": bk,
        "GROUP_SIZE_M": row["group_m"],
        "SPLIT_K": row["split_k"],
        "num_stages": row["num_stages"],
        "num_warps": row["num_warps"],
        "schedule_kind": row["schedule_kind"],
    }
    if ws:
        triton.update(
            warp_specialized=True,
            producer_warps=policy.producer_warps,
            consumer_warps=row["num_warps"] - policy.producer_warps,
        )
    workspace: float = row["_raw_ws_alloc_b"]
    smem_kb: float = row.pop("_smem_bytes") / 1024.0
    cliff: int | None = row["next_reg_cliff_down"] or None
    weights: float = p.batch * p.k * p.n * p.element_bytes

    def tail(size: int, tile: int) -> float:
        return round((size / (-(-size // tile) * tile)) * 100.0, 1)

    row.update(
        _raw_smem_kb=smem_kb,
        mma_instruction=mma
        if ws or (bm >= atom[0] and bn >= atom[1])
        else policy.fallback_instruction,
        mma_atom=list(atom),
        smem_swizzle=mode,
        smem_bank_audit=audit.copy(),
        m_tail_utilization_pct=tail(p.m, bm),
        n_tail_utilization_pct=tail(p.n, bn),
        k_tail_utilization_pct=tail(p.k, bk),
        staged_smem_kb=round(smem_kb, 2),
        smem_limit_per_cta_kb=round(cap.max_smem_per_cta_kb, 1),
        tmem_kb=round(row.pop("_tmem_bytes") / 1024.0, 2),
        occupancy_pct=round(row["_raw_occ_pct"], 1),
        next_reg_cliff_down=cliff if row["occupancy_limiter"] == "registers" else None,
        latency_hidden=None,
        est_l2_reuse_ratio=round(row.pop("_reuse"), 3),
        split_k_workspace_mib=round(workspace / 2**20, 3),
        workspace_io_mib=round(2 * workspace / 2**20, 3),
        workspace_vs_weights_pct=round(100.0 * workspace / max(weights, 1.0), 1),
        est_dram_traffic_mib=round(row.pop("_dram_bytes") / 2**20, 3),
        est_reduce_us=round(row.pop("_reduction_us"), 3),
        est_effective_us=round(row["_raw_est_us"], 3),
        triton_config=triton,
    )


def enumerate_gemm(
    m: int,
    n: int,
    k: int,
    batch: int,
    dk: str,
    dev: GPU,
    *,
    policy: GemmPolicy,
    allow_split_k: bool = True,
    allow_stream_k: bool = True,
    allow_warp_spec: bool = True,
    max_regs_per_thread: int,
    exhaustive_for_proof: bool,
    raw_dtype: Any,
    top_k: int = 0,
) -> Search:
    cap: ArchCapability = get_arch_capability(dev)
    mma, am, an, ak = cap.mma_atom(raw_dtype if raw_dtype is not None else dk)
    atom: tuple[int, int, int] = am, an, ak
    rate: float = dev.l2_bw_gbs * 1e9 if dev.l2_bw_gbs else dev.BW * policy.fallback_l2_bw_ratio
    p: Gemm = Gemm(
        m,
        n,
        k,
        batch,
        float(dtype_bytes(dk)),
        dev.peak_flops(dk),
        rate,
        dev.l2_bytes,
        dev.tmem_per_sm_kb * 1024.0,
        cap.has_tmem,
    )
    strategies: tuple[Strategy, ...] = _strategies(
        cap, policy, allow_split_k, allow_stream_k, allow_warp_spec
    )
    axes, audits = _domain(
        p, cap, atom, policy, strategies, max_regs_per_thread, exhaustive_for_proof
    )
    rows, failures, histogram, attempted, feasible, selected, baseline = schedule.search(
        p, machine(dev), axes, policy, top_k
    )
    for row in rows:
        _describe(row, p, cap, policy, mma, atom, audits)
    rejected: list[Report] = []
    for kind, tile, regs, smem, bucket in failures[: policy.explain_limit]:
        if bucket == "tmem_limit":
            del tile["num_warps"]
            size: float = tile["BLOCK_M"] * tile["BLOCK_N"] * 4 / 1024.0
            reason: str = f"TMEM accumulator ({size:.1f} KiB) > {cap.arch} TMEM limit ({dev.tmem_per_sm_kb:.0f} KiB)"
        else:
            occ: Report = _compute_sm_occupancy_ro(
                regs, tile["num_warps"] * cap.warp_size, smem, dev
            )
            reason = occ["infeasible_reason"] or (
                f"est regs/thread ({occ['quantized_regs_per_thread']}) > cap ({max_regs_per_thread})"
            )
        rejected.append({"schedule_kind": kind, "tile": tile, "bucket": bucket, "reason": reason})
    return Search(
        Reference(*baseline, *axes.reference),
        rows,
        rejected,
        attempted,
        feasible,
        selected,
        histogram,
    )
