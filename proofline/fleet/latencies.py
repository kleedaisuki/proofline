"""Latency hierarchy and checkpoint sizing from active fleet catalogs."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from proofline._native import fleet as kernel
from proofline._utils import sanitize_json as _sanitize_json
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.config import settings
from proofline.fleet import profiles
from proofline.fleet.profiles import (
    ClusterReliabilitySpec,
    ClusterStorageSpec,
    ClusterTopologySpec,
    _resolve_gpu,
    infer_cluster_storage,
    infer_cluster_topology,
)
from proofline.fleet.resources import _GIB, _MIB, footprint
from proofline.hardware.devices import GPU, dtype_bytes
from proofline.serving.llm_moe import LLMConfig
from proofline.serving.models import resolve_llm_config


def _fmt_ns(ns: float) -> str:
    if not math.isfinite(ns) or ns < 0:
        return "N/A"
    if ns < 1_000.0:
        return f"{ns:.1f} ns" if ns < 10.0 else f"{ns:.0f} ns"
    if ns < 1_000_000.0:
        return f"{ns / 1e3:.2f} us"
    if ns < 1_000_000_000.0:
        return f"{ns / 1e6:.2f} ms"
    if ns < 60_000_000_000.0:
        return f"{ns / 1e9:.2f} s"
    if ns < 3_600_000_000_000.0:
        return f"{ns / 60e9:.2f} min"
    return f"{ns / 3600e9:.2f} hr"


def cluster_latency_numbers(
    gpu: GPU | str | None = None,
    *,
    topology: ClusterTopologySpec | str | None = None,
    storage: ClusterStorageSpec | str | None = None,
    world_size: int | None = None,
    llm_config: LLMConfig | None = None,
    prompt_len: int | None = None,
    kv_dtype: str | None = None,
    reliability: ClusterReliabilitySpec | None = None,
    cross_dc_rtt_ms: float | None = None,
) -> dict[str, Any]:
    """Generate an AI-cluster 'Numbers Every Systems Engineer Should Know' latency & bandwidth hierarchy.

    Inspired by Jeff Dean's classic Stanford EE380 latency table, parametrized dynamically
    by the target GPU, 4-tier cluster fabric, storage tier, world size, and reference LLM KV payload.
    """
    if world_size is None:
        world_size = settings("cluster")["world_size"]
    if prompt_len is None:
        prompt_len = settings("cluster")["prompt_len"]
    if kv_dtype is None:
        kv_dtype = settings("cluster")["kv_dtype"]
    if cross_dc_rtt_ms is None:
        cross_dc_rtt_ms = settings("cluster")["cross_dc_rtt_ms"]
    ws = _strict_int(world_size, "world_size", min_val=1)
    plen = _strict_int(prompt_len, "prompt_len", min_val=1)
    wan_ms = _strict_float(cross_dc_rtt_ms, "cross_dc_rtt_ms", exclusive_min=0.0)
    g = _resolve_gpu(gpu)
    topo = infer_cluster_topology(g, topology)
    stor = infer_cluster_storage(storage)
    rel = reliability or profiles.default_reliability()
    cfg = llm_config or resolve_llm_config(settings("cluster")["model"])
    kv_bpe = dtype_bytes(kv_dtype)

    policy: profiles.Latency = profiles.latency()
    reg_ns, smem_ns, l2_ns, hbm_ns = (
        policy.cpu if g.vendor == "cpu" else policy.tpu if g.arch.startswith("tpu_") else policy.gpu
    )
    hbm_bw_gbs: float = g.BW / 1e9
    if g.vendor != "cpu" and hbm_bw_gbs >= policy.hbm_threshold_gbs:
        hbm_ns = policy.fast_hbm_ns
    l2_bw_gbs: float | None = g.l2_bw_gbs
    host_bw_gbs: float = max(policy.host_floor_gbs, float(g.host_bw_gbs))
    host_1mb_ns = (_MIB / (host_bw_gbs * 1e9)) * 1e9

    eff_leaf_bw = topo.effective_leaf_bw_gbs(0.5)
    eff_spine_bw = topo.effective_spine_bw_gbs(1.0)
    eff_spine_alpha_us = topo.effective_spine_alpha_us(1.0)

    # Reference 1-sequence KV transfer payload (exact MLA vs GQA via LLMConfig)
    full_layers = max(1, cfg.n_layers // max(1, cfg.full_attention_interval))
    kv_per_tok_bytes = float(full_layers * cfg.kv_elements_per_token_per_layer()) * float(kv_bpe)
    kv_1seq_bytes = float(plen) * float(kv_per_tok_bytes)
    kv_1seq_mib = kv_1seq_bytes / _MIB
    kv_su_ns = (topo.scale_up_alpha_us * 1e3) + (
        kv_1seq_bytes / (topo.scale_up_bw_uni_gbs * 1e9)
    ) * 1e9
    kv_rdma_ns = (eff_spine_alpha_us * 1e3) + (kv_1seq_bytes / (eff_spine_bw * 1e9)) * 1e9

    # Parallel FS checkpoint flush for the actual reference model's full unique state (weights + AdamW FP32 states)
    n_nodes = max(1, math.ceil(ws / topo.ranks_per_node))
    pinfo_ref = footprint(cfg)
    ckpt_ref_bytes = pinfo_ref.total * (kv_bpe + profiles.training().optimizer_bytes)
    ckpt_ref_gib = ckpt_ref_bytes / _GIB
    fs_eff_gbs = min(float(ws) * stor.parallel_fs_bw_gbs_per_gpu, stor.parallel_fs_cluster_cap_gbs)
    fs_ckpt_ns = (stor.parallel_fs_open_us * 1e3) + (ckpt_ref_bytes / (fs_eff_gbs * 1e9)) * 1e9
    nvme_1gb_ns = (stor.local_nvme_4k_read_us * 1e3) + (
        (_GIB) / (stor.local_nvme_bw_gbs_per_node * 1e9)
    ) * 1e9

    # Straggler barrier lag on a reference 100 ms synchronous training step across world_size GPUs

    strag_mult: float = kernel.straggler(
        ws, rel.rank_jitter_cv, rel.heavy_tail_prob_per_gpu_step, rel.heavy_tail_slowdown_frac
    )
    strag_lag_ns: float = 100_000_000.0 * max(0.0, strag_mult - 1.0)
    mtbf_hr: float = kernel.mtbf_hours(ws, n_nodes, rel.gpu_afr, rel.node_non_gpu_afr)
    restart_ns = rel.restart_recovery_min * 60.0 * 1e9
    mtbf_ns = mtbf_hr * 3600.0 * 1e9

    raw_rows = [
        (
            "T0_register",
            "Register file operand read",
            reg_ns,
            None,
            "L1 cache reference (0.5 ns)",
            "SPEC",
            "Keep reduction accumulators and tile fragments in registers.",
        ),
        (
            "T0_smem_l1",
            "SMEM / L1 cache hit (bank-conflict-free)",
            smem_ns,
            round(float(g.sm_count) * policy.smem_gbs_per_sm, 1),
            "L2 cache reference (7 ns)",
            "SPEC",
            "Tile Q/K/V and GEMM blocks in SMEM with CuTe XOR swizzle.",
        ),
        (
            "T0_l2_hit",
            f"GPU L2 cache slice hit ({g.l2_bytes / 1e6:.0f} MB)",
            l2_ns,
            round(l2_bw_gbs, 1) if l2_bw_gbs is not None else None,
            "Mutex lock/unlock (25 ns)",
            "SPEC",
            "Reuse recurrent weights / L2-resident KV chunks before spilling to HBM.",
        ),
        (
            "T0_hbm",
            f"HBM / main VRAM access ({hbm_bw_gbs:.0f} GB/s)",
            hbm_ns,
            round(hbm_bw_gbs, 1),
            "Main memory reference (100 ns)",
            "SPEC",
            "~20x slower than SMEM: fuse elementwise ops to avoid extra HBM round-trips.",
        ),
        (
            "T0_cuda_graph",
            "CUDA Graph kernel launch (tau_graph)",
            g.tau_graph * 1e9,
            None,
            "Compress 1K bytes (3,000 ns)",
            "SPEC",
            "Small decode kernels become launch-bound without CUDA Graphs.",
        ),
        (
            "T1_scale_up",
            f"Scale-Up hop: {topo.scale_up_tech} (domain={topo.scale_up_domain_size} GPUs)",
            topo.scale_up_alpha_us * 1e3,
            round(topo.scale_up_bw_uni_gbs, 1),
            "Send 2K over 1 Gbps net (20 us)",
            "SPEC",
            "Keep TP (and Wide-EP where possible, e.g. NVL72) strictly inside this domain.",
        ),
        (
            "T0_eager_launch",
            "Eager Python/CUDA kernel launch (tau_eager)",
            g.eager_tau * 1e9,
            None,
            "Send 2K over 1 Gbps net (20 us)",
            "SPEC",
            "Avoid eager launch loops for small-batch decode or recurrent steps.",
        ),
        (
            "T1_host_1mib",
            f"Host DRAM <-> GPU 1 MiB transfer ({host_bw_gbs:.0f} GB/s)",
            host_1mb_ns,
            round(host_bw_gbs, 1),
            "Read 1 MB seq from memory (250 us)",
            "DERIVED",
            "Grace C2C (450 GB/s) is ~8x faster than PCIe5 (56 GB/s) for offload/async ckpt.",
        ),
        (
            "T2_leaf_rdma",
            f"Leaf-rail RDMA 1-hop: {topo.leaf_tech} (radix={topo.leaf_radix_gpus} GPUs)",
            topo.leaf_alpha_us * 1e3,
            round(eff_leaf_bw, 1),
            "Send 2K over 1 Gbps net (20 us)",
            "SPEC",
            "Rail-aligned DP/EP traffic stays within leaf switch; ~5-18x slower BW than NVLink.",
        ),
        (
            "T3_spine_rdma",
            f"Spine/Clos cross-leaf RDMA ({topo.spine_oversubscription:.1f}:1 oversub, ECMP={topo.ecmp_collision_derate:.2f})",
            eff_spine_alpha_us * 1e3,
            round(eff_spine_bw, 1),
            "Round trip within same DC (500 us)",
            "DERIVED",
            "Spine oversubscription + ECMP/PFC derate governs Wide-EP + FSDP congestion.",
        ),
        (
            "T4_local_nvme_4k",
            "Local NVMe 4 KiB random read",
            stor.local_nvme_4k_read_us * 1e3,
            round(stor.local_nvme_bw_gbs_per_node, 1),
            "Disk seek (10,000,000 ns / 10 ms)",
            "SPEC",
            "~220x faster than spinning disk seek; viable for async local checkpoint staging.",
        ),
        (
            "T3_kv_transfer_1seq",
            f"PD KV-cache transfer: 1 seq ({kv_1seq_mib:.1f} MiB, {cfg.name} L0={plen}, {kv_dtype}) via Spine RDMA",
            kv_rdma_ns,
            round(eff_spine_bw, 1),
            "Read 1 MB seq from disk (20 ms)",
            "DERIVED",
            f"Scale-up NVLink takes {_fmt_ns(kv_su_ns)} vs Spine RDMA {_fmt_ns(kv_rdma_ns)} ({kv_rdma_ns / max(kv_su_ns, 1.0):.1f}x).",
        ),
        (
            "T4_straggler_100ms",
            f"Synchronous step straggler tail across N={ws:,} GPUs (on 100 ms step)",
            strag_lag_ns,
            None,
            "Read 1 MB seq from disk (20 ms)",
            "ESTIMATED",
            f"Expected max-rank lag adds +{(strag_mult - 1.0) * 100.0:.2f}% per barrier (~sqrt(2 ln N)).",
        ),
        (
            "T4_nvme_1gb",
            f"Local NVMe 1 GiB sequential read/write ({stor.local_nvme_bw_gbs_per_node:.0f} GB/s/node)",
            nvme_1gb_ns,
            round(stor.local_nvme_bw_gbs_per_node, 1),
            "Read 1 MB seq from disk (20 ms)",
            "DERIVED",
            "Stage optimizer checkpoints to local NVMe first to keep GPU pause < 3 s.",
        ),
        (
            "T5_cross_dc_wan",
            "Cross-DC / cross-region WAN packet RTT",
            wan_ms * 1e6,
            None,
            "CA -> Netherlands -> CA (150 ms)",
            "SPEC",
            "~50,000x slower than NVLink: synchronous TP/EP cannot cross WAN; use async outer-sync.",
        ),
        (
            "T4_pfs_ckpt_model",
            f"Parallel FS full checkpoint write ({ckpt_ref_gib:,.0f} GiB {cfg.name} state, {fs_eff_gbs:.0f} GB/s cap)",
            fs_ckpt_ns,
            round(fs_eff_gbs, 1),
            "Cluster persistent checkpoint I/O",
            "DERIVED",
            "Blocking all GPUs on shared FS stalls scale linearly with model state; use async NVMe staging.",
        ),
        (
            "T5_fault_recovery",
            f"Fault detect + spare swap + checkpoint restart (N={ws:,} GPUs, MTBF={mtbf_hr:.2f} hr)",
            restart_ns,
            None,
            "Cluster-scale reliability recovery",
            "ESTIMATED",
            f"At {ws:,} GPUs (~{24.0 / max(mtbf_hr, 1e-6):.2f} interrupts/day), restart time dominates ETTR.",
        ),
    ]

    entries: list[dict[str, Any]] = []
    for tier, label, lat_ns, bw_gbs, jd_ref, prov, note in sorted(raw_rows, key=lambda r: r[2]):
        entries.append(
            {
                "tier": tier,
                "label": label,
                "latency_ns": round(lat_ns, 3),
                "latency_human": _fmt_ns(lat_ns),
                "log10_ns": round(math.log10(max(lat_ns, 1e-3)), 3),
                "bandwidth_gbs": bw_gbs,
                "ratio_vs_smem": round(lat_ns / max(smem_ns, 1e-6), 2),
                "ratio_vs_hbm": round(lat_ns / max(hbm_ns, 1e-6), 2),
                "jeff_dean_2012_analog": jd_ref,
                "provenance": prov,
                "implication": note,
            }
        )

    return _sanitize_json(
        {
            "kind": "cluster_latency_numbers",
            "device": g.name,
            "topology": topo.to_dict(),
            "storage": stor.to_dict(),
            "world_size": ws,
            "reference_model": cfg.name,
            "reference_prompt_len": plen,
            "reference_kv_dtype": kv_dtype,
            "reference_kv_1seq_MiB": round(kv_1seq_mib, 3),
            "cluster_mtbf_hours": round(mtbf_hr, 3),
            "cluster_mtbf_ns": round(mtbf_ns, 1),
            "entries": entries,
        }
    )


def format_cluster_latency_numbers(report: Mapping[str, Any]) -> str:
    """Format the AI-cluster latency hierarchy as a clean Jeff-Dean-style ASCII table."""
    lines = [
        f"Numbers Every AI Systems Engineer Should Know ({report['device']} | {report['topology']['name']} | N={report['world_size']:,} GPUs)",
        "=" * 116,
        f"{'Operation':<62} {'Latency':>12} {'x HBM':>11} {'BW(GB/s)':>10} {'Prov':>10}",
        "-" * 116,
    ]
    for e in report["entries"]:
        bw = f"{e['bandwidth_gbs']:.1f}" if e["bandwidth_gbs"] is not None else "-"
        ratio = (
            f"{e['ratio_vs_hbm']:.2f}x" if e["ratio_vs_hbm"] < 1e5 else f"{e['ratio_vs_hbm']:.1e}x"
        )
        lbl = e["label"][:60]
        lines.append(
            f"{lbl:<62} {e['latency_human']:>12} {ratio:>11} {bw:>10} {e['provenance']:>10}"
        )
    lines.append("-" * 116)
    lines.append(
        f"Reference KV (1 seq, {report['reference_model']}, L0={report['reference_prompt_len']}, {report['reference_kv_dtype']}): "
        f"{report['reference_kv_1seq_MiB']:.2f} MiB | Estimated Cluster MTBF: {report['cluster_mtbf_hours']:.2f} hr"
    )
    return "\n".join(lines)
