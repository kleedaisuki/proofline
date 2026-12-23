"""Bind hardware and request snapshots to the native GEMM planner.

The same lowering serves the recommender and proof. The latter turns off shape
pruning and preserves every feasible candidate, including objective ties.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from proofline._native import occupancy, schedule
from proofline.config import current_config
from proofline.hardware.arch_specs import (
    ArchCapability,
    _compute_sm_occupancy_ro,
    _occupancy_limits,
    get_arch_capability,
)
from proofline.hardware.devices import GPU, _dtype_key, dtype_bytes
from proofline.scheduling.defaults import INHERIT, ScheduleDefaults
from proofline.scheduling.layout_policy import LAYOUT
from proofline.scheduling.policies import GemmPolicy, resolve_policy

if TYPE_CHECKING:
    from proofline._native import gemm_search

Report = dict[str, Any]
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
    dominated_split: tuple[int, int] | None = None


def _prepare(
    dev: GPU, key: str, atom: tuple[int, int, int], policy: GemmPolicy
) -> gemm_search.GemmPlanner:
    from proofline._native import gemm_search

    cap: ArchCapability = get_arch_capability(dev)
    rate: float = dev.l2_bw_gbs * 1e9 if dev.l2_bw_gbs else dev.BW * policy.fallback_l2_bw_ratio
    return gemm_search.GemmPlanner(
        machine(dev),
        cap,
        atom,
        float(dtype_bytes(key)),
        dev.peak_flops(key),
        rate,
        dev.l2_bytes,
        dev.tmem_per_sm_kb * 1024.0,
        policy,
        LAYOUT["shared_memory"],
    )


def _planner_cache() -> Callable[
    [GPU, str, tuple[int, int, int], GemmPolicy], gemm_search.GemmPlanner
]:
    return lru_cache(maxsize=128)(_prepare)


def prepare_gemm_planner(
    dev: GPU, dtype: Any, policy: GemmPolicy | None = None
) -> gemm_search.GemmPlanner:
    """Bind the same typed planner for code generation, recommendations and proofs."""
    if policy is None:
        policy = resolve_policy(ScheduleDefaults().policy("gemm", INHERIT), GemmPolicy)
    key: str = _dtype_key(dtype)
    _, am, an, ak = get_arch_capability(dev).mma_atom(dtype)
    atom: tuple[int, int, int] = (am, an, ak)
    try:
        hash(dev)
    except TypeError:
        return _prepare(dev, key, atom, policy)
    return current_config().memoize(_planner_cache)(dev, key, atom, policy)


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


def triton_config(row: Report, policy: GemmPolicy) -> Report:
    """Render a single selected tile for both report and exact-domain witnesses."""
    bm, bn, bk = row["BLOCK_M"], row["BLOCK_N"], row["BLOCK_K"]
    ws: bool = row["schedule_kind"] == "warp_specialized_persistent"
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
    return triton


def _describe(
    row: Report,
    shape: tuple[int, int, int],
    weights: float,
    cap: ArchCapability,
    policy: GemmPolicy,
    mma: str,
    atom: tuple[int, int, int],
    audits: dict[int, Report],
) -> None:
    bm, bn, bk = row["BLOCK_M"], row["BLOCK_N"], row["BLOCK_K"]
    ws: bool = row["schedule_kind"] == "warp_specialized_persistent"
    audit: Report = audits[bk]
    workspace: float = row["_raw_ws_alloc_b"]
    smem_kb: float = row.pop("_smem_bytes") / 1024.0
    cliff: int | None = row["next_reg_cliff_down"] or None
    m, n, k = shape

    def tail(size: int, tile: int) -> float:
        return round((size / (-(-size // tile) * tile)) * 100.0, 1)

    row.update(
        _raw_smem_kb=smem_kb,
        mma_instruction=mma
        if ws or (bm >= atom[0] and bn >= atom[1])
        else policy.fallback_instruction,
        mma_atom=list(atom),
        smem_swizzle=audit["recommended_mode"],
        smem_bank_audit=audit.copy(),
        m_tail_utilization_pct=tail(m, bm),
        n_tail_utilization_pct=tail(n, bn),
        k_tail_utilization_pct=tail(k, bk),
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
        triton_config=triton_config(row, policy),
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
    planner: gemm_search.GemmPlanner = prepare_gemm_planner(
        dev, raw_dtype if raw_dtype is not None else dk, policy
    )
    result, bm, bn, witness, audits = planner.search(
        m,
        n,
        k,
        batch,
        max_regs_per_thread,
        top_k,
        allow_split_k,
        allow_stream_k,
        allow_warp_spec,
        exhaustive_for_proof,
    )
    rows, failures, histogram, attempted, feasible, selected, baseline = result
    weights: float = batch * k * n * float(dtype_bytes(dk))
    for row in rows:
        _describe(row, (m, n, k), weights, cap, policy, mma, atom, audits)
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
        Reference(*baseline, bm, bn),
        rows,
        rejected,
        attempted,
        feasible,
        selected,
        histogram,
        witness,
    )
