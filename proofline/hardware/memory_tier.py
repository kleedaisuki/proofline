"""Unified K-tier memory hierarchy shared by L1 formal bounds and L2 calibrated cost models."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

TierClass = Literal["on_chip_local", "shared_cache", "main_memory", "host_interconnect"]
CacheRegime = Literal["cold", "warm"]


@dataclass(frozen=True, slots=True)
class MemoryTier:
    """Single physical storage tier ordered innermost (0) -> outermost (K-1)."""

    level_name: str
    capacity_per_domain_bytes: float
    bandwidth_bps: float
    num_domains: int = 1
    inclusive_with_inner: bool = False
    peer_group_size: float = 1.0
    persists_across_launches: bool = True
    non_inclusive_storage: bool = False
    tier_class: TierClass = "main_memory"
    latency_s: float = 0.0
    q_half_bytes: float = 0.0
    sub_ports_per_domain: int = 1


@dataclass(frozen=True, slots=True)
class ResolvedInterface:
    """Crossing interface l >= 1 into tiers[l] from inner tiers < l."""

    tier_index: int
    level_name: str
    tier_class: TierClass
    bandwidth_bps: float
    capacity_below_domain: float
    effective_domains: float
    capacity_below_aggregate: float
    domain_capacity_bytes: float
    persists_below: bool
    latency_s: float = 0.0
    q_half_bytes: float = 0.0
    sub_ports_per_domain: int = 1


_ARCH_UNIFIED_L1_SMEM_KB: dict[str, float] = {
    "sm70": 128.0,
    "sm75": 96.0,
    "sm80": 192.0,
    "sm82": 192.0,
    "sm86": 128.0,
    "sm87": 128.0,
    "sm89": 128.0,
    "sm90": 256.0,
    "sm90a": 256.0,
    "sm100": 256.0,
    "sm100a": 256.0,
    "sm103": 256.0,
    "sm120": 128.0,
    "sm121": 128.0,
}


def default_unified_l1_smem_bytes(arch: str, shared_bytes: float, sm_sram_bytes: float) -> float:
    """Conservative per-SM unified L1+SMEM capacity [bytes]."""
    return max(
        _ARCH_UNIFIED_L1_SMEM_KB.get(arch, 0.0) * 1024.0,
        float(shared_bytes),
        float(sm_sram_bytes),
        0.0,
    )


def cumulative_capacities(tiers: Sequence[MemoryTier]) -> tuple[float, ...]:
    """Lemma 3.1: conservative max distinct bytes per domain across tiers 0..j."""
    out: list[float] = []
    prev_m = 0.0
    prev_non_inc = 0.0
    prev_p = 1
    for j, t in enumerate(tiers):
        p = max(1, int(t.num_domains))
        c = (
            float(t.capacity_per_domain_bytes)
            if math.isfinite(t.capacity_per_domain_bytes) and t.capacity_per_domain_bytes > 0.0
            else math.inf
        )
        is_non_inc = bool(t.non_inclusive_storage or t.tier_class == "on_chip_local")
        if j == 0:
            out.append(c)
            prev_m = c
            prev_non_inc = c if is_non_inc else 0.0
            prev_p = p
            continue
        fan_in = math.ceil(prev_p / p)
        inner_m = fan_in * prev_m
        inner_non_inc = fan_in * prev_non_inc
        cur_m = (c + inner_m) if not t.inclusive_with_inner else max(c + inner_non_inc, inner_m)
        out.append(cur_m)
        prev_m = cur_m
        prev_non_inc = inner_non_inc + (c if is_non_inc else 0.0)
        prev_p = p
    return tuple(out)


def resolve_interfaces(
    tiers: Sequence[MemoryTier], *, allow_peer_bypass: bool = True
) -> tuple[ResolvedInterface, ...]:
    """Return resolved crossing interfaces l = 1..K-1 for simultaneous K-tier bounds."""
    if len(tiers) < 2:
        return ()
    m_le = cumulative_capacities(tiers)
    out: list[ResolvedInterface] = []
    for l in range(1, len(tiers)):
        inner = tiers[l - 1]
        outer = tiers[l]
        p_prev = float(max(1, int(inner.num_domains)))
        g_peer = min(p_prev, max(1.0, float(inner.peer_group_size))) if allow_peer_bypass else 1.0
        p_eff = math.ceil(p_prev / g_peer)
        out.append(
            ResolvedInterface(
                tier_index=l,
                level_name=outer.level_name,
                tier_class=outer.tier_class,
                bandwidth_bps=float(outer.bandwidth_bps),
                capacity_below_domain=g_peer * m_le[l - 1],
                effective_domains=float(p_eff),
                capacity_below_aggregate=p_prev * m_le[l - 1],
                domain_capacity_bytes=float(outer.capacity_per_domain_bytes),
                persists_below=bool(inner.persists_across_launches),
                latency_s=float(outer.latency_s),
                q_half_bytes=float(outer.q_half_bytes),
                sub_ports_per_domain=max(1, int(outer.sub_ports_per_domain)),
            )
        )
    return tuple(out)


def cpu_cache_tiers(
    *,
    cores: int,
    regfile_per_core_bytes: float = 16 * 1024.0,
    l1d_per_core_bytes: float = 32 * 1024.0,
    l1d_agg_bw_bps: float = 0.0,
    l2_per_core_bytes: float = 1024 * 1024.0,
    l2_agg_bw_bps: float = 0.0,
    l3_per_ccx_bytes: float = 32 * 1024 * 1024.0,
    l3_agg_bw_bps: float = 0.0,
    num_ccx: int = 1,
    dram_bytes: float = math.inf,
    dram_bw_bps: float = 0.0,
    l2_inclusive: bool = False,
    l3_inclusive: bool = False,
    coherent_l3_bypass: bool = True,
    dram_q_half_bytes: float = 0.0,
) -> tuple[MemoryTier, ...]:
    """Construct a sound 3-level CPU cache hierarchy (RF -> L1d -> L2 -> L3/CCX -> DRAM)."""
    p_cores = max(1, int(cores))
    p_ccx = max(1, int(num_ccx))
    cores_per_ccx = max(1, (p_cores + p_ccx - 1) // p_ccx)
    tiers: list[MemoryTier] = []
    if regfile_per_core_bytes > 0.0:
        tiers.append(
            MemoryTier(
                level_name="regfile",
                capacity_per_domain_bytes=regfile_per_core_bytes,
                bandwidth_bps=0.0,
                num_domains=p_cores,
                inclusive_with_inner=False,
                peer_group_size=1.0,
                persists_across_launches=False,
                non_inclusive_storage=True,
                tier_class="on_chip_local",
                latency_s=0.5e-9,
            )
        )
    if l1d_per_core_bytes > 0.0:
        tiers.append(
            MemoryTier(
                level_name="l1d",
                capacity_per_domain_bytes=l1d_per_core_bytes,
                bandwidth_bps=l1d_agg_bw_bps,
                num_domains=p_cores,
                inclusive_with_inner=False,
                persists_across_launches=True,
                tier_class="on_chip_local",
                latency_s=1.2e-9,
            )
        )
    if l2_per_core_bytes > 0.0:
        tiers.append(
            MemoryTier(
                level_name="l2",
                capacity_per_domain_bytes=l2_per_core_bytes,
                bandwidth_bps=l2_agg_bw_bps,
                num_domains=p_cores,
                inclusive_with_inner=l2_inclusive,
                persists_across_launches=True,
                tier_class="shared_cache",
                latency_s=4.5e-9,
            )
        )
    if l3_per_ccx_bytes > 0.0:
        tiers.append(
            MemoryTier(
                level_name="l3",
                capacity_per_domain_bytes=l3_per_ccx_bytes,
                bandwidth_bps=l3_agg_bw_bps,
                num_domains=p_ccx,
                inclusive_with_inner=l3_inclusive,
                peer_group_size=float(p_ccx) if coherent_l3_bypass else 1.0,
                persists_across_launches=True,
                tier_class="shared_cache",
                latency_s=16.0e-9,
                sub_ports_per_domain=cores_per_ccx,
            )
        )
    tiers.append(
        MemoryTier(
            level_name="dram",
            capacity_per_domain_bytes=dram_bytes,
            bandwidth_bps=dram_bw_bps,
            num_domains=1,
            inclusive_with_inner=False,
            persists_across_launches=True,
            tier_class="main_memory",
            latency_s=80.0e-9,
            q_half_bytes=dram_q_half_bytes,
        )
    )
    return tuple(tiers)
