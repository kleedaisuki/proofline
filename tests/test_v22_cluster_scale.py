"""Comprehensive zero-GPU test suite for Proofline v2.2 cluster-scale capabilities:
- Jeff-Dean-style AI-cluster latency & bandwidth hierarchy (`cluster_latency_numbers`)
- 4-tier Clos/NVL72 congestion-aware collectives (`analyze_cluster_collective`)
- 1k-16k+ GPU training loops (DualPipe, DeepEP, straggler tail, Young-Daly ETTR, Z3)
- 64-10k+ GPU production inference (PD disaggregation, KV fabric, P99 queuing, adaptive depth)
- Production trace parsers & reconciliation (NCCL/Kineto, Flight Recorder, training/serving logs)
- CLI (`proofline cluster`), MCP (`proofline_cluster`), HTML (`render_cluster_html_report`), zero-NumPy safety
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

import proofline
from proofline.cluster_scale import (
    CLUSTER_STORAGE_PRESETS,
    CLUSTER_TOPOLOGY_PRESETS,
    ClusterReliabilitySpec,
    ClusterStorageSpec,
    ClusterTopologySpec,
    _erlang_c,
    analyze_adaptive_depth_batching,
    analyze_cluster_collective,
    analyze_cluster_inference,
    analyze_cluster_training,
    cluster_latency_numbers,
    format_cluster_latency_numbers,
    format_cluster_report,
    infer_cluster_topology,
    parse_cluster_training_log,
    parse_flight_recorder,
    parse_nccl_trace,
    parse_serving_latency_log,
    prove_cluster_training_z3,
    recommend_cluster_training,
    reconcile_cluster_evidence,
)
from proofline.llm_moe import LLMConfig, deepseek_v3_config
from proofline.mcp_server import handle_mcp_message
from proofline.reporting import render_cluster_html_report
from proofline.subcommands import KNOWN_SUBCOMMANDS


REPO_ROOT = Path(__file__).resolve().parents[1]


def _llama70_cfg() -> LLMConfig:
    return LLMConfig(
        name="Llama-3-70B",
        n_layers=80,
        d_model=8192,
        n_q_heads=64,
        n_kv_heads=8,
        d_head=128,
        d_ff=28672,
        vocab_size=128256,
    )


def _llama405_cfg() -> LLMConfig:
    return LLMConfig(
        name="Llama-3.1-405B",
        n_layers=126,
        d_model=16384,
        n_q_heads=128,
        n_kv_heads=8,
        d_head=128,
        d_ff=53248,
        vocab_size=128256,
    )


# ---------------------------------------------------------------------------
# 1. AI-Cluster Latency Hierarchy ("Numbers Everyone Should Know")
# ---------------------------------------------------------------------------

def test_cluster_latency_numbers_hierarchy_and_arch_sensitivity() -> None:
    ds = deepseek_v3_config()
    l70 = _llama70_cfg()

    n_gb = cluster_latency_numbers("gb200", topology="gb200_nvl72_ib_xdr", world_size=2048, llm_config=ds)
    n_h100 = cluster_latency_numbers("h100", topology="h100_8gpu_ib_ndr_oversub2x", world_size=2048, llm_config=l70)

    assert n_gb["kind"] == "cluster_latency_numbers"
    entries = n_gb["entries"]
    assert len(entries) >= 15
    # Strictly sorted by latency_ns ascending
    lats = [e["latency_ns"] for e in entries]
    assert lats == sorted(lats)
    assert lats[0] < 5.0  # sub-5ns register file
    assert lats[-1] > 1e10  # >= 10 seconds fault recovery

    # All entries have valid provenance and finite JSON serialization
    assert all(e["provenance"] in ("SPEC", "DERIVED", "ESTIMATED", "MEASURED") for e in entries)
    json.dumps(n_gb, allow_nan=False)

    # Architecture sensitivity: Grace C2C host transfer is much faster than PCIe5; MLA KV is much smaller than GQA KV
    gb_by_tier = {e["tier"]: e for e in entries}
    h100_by_tier = {e["tier"]: e for e in n_h100["entries"]}
    assert gb_by_tier["T1_host_1mib"]["latency_ns"] < h100_by_tier["T1_host_1mib"]["latency_ns"] * 0.25
    assert n_gb["reference_kv_1seq_MiB"] < n_h100["reference_kv_1seq_MiB"] * 0.30
    assert gb_by_tier["T3_spine_rdma"]["bandwidth_gbs"] > h100_by_tier["T3_spine_rdma"]["bandwidth_gbs"] * 2.5

    ascii_tbl = format_cluster_latency_numbers(n_gb)
    assert "Numbers Every AI Systems Engineer Should Know" in ascii_tbl
    assert "GB200" in ascii_tbl and "MTBF" in ascii_tbl


# ---------------------------------------------------------------------------
# 2. 4-Tier Topology & Congestion-Aware Collectives
# ---------------------------------------------------------------------------

def test_4tier_collectives_domains_congestion_and_validation() -> None:
    msg = 64 * 1024 * 1024  # 64 MiB

    # EP=64 fits 100% inside GB200 NVL72 (domain=72), but spills to leaf_rail on 8-GPU H100
    c_nvl72 = analyze_cluster_collective("all_to_all", msg, 64, "gb200_nvl72_ib_xdr", skew_factor=1.25)
    c_h100_leaf = analyze_cluster_collective("all_to_all", msg, 64, "h100_8gpu_ib_ndr_rail", skew_factor=1.25)
    c_h100_spine = analyze_cluster_collective("all_to_all", msg, 512, "h100_8gpu_ib_ndr_rail", skew_factor=1.25)
    c_h100_oversub = analyze_cluster_collective("all_to_all", msg, 512, "h100_8gpu_ib_ndr_oversub2x", skew_factor=1.25)

    assert c_nvl72["tiers_crossed"] == ["scale_up"]
    assert "leaf_rail" in c_h100_leaf["tiers_crossed"] and "spine_clos" not in c_h100_leaf["tiers_crossed"]
    assert "spine_clos" in c_h100_spine["tiers_crossed"]
    assert c_nvl72["T_collective_us"] < c_h100_leaf["T_collective_us"] < c_h100_spine["T_collective_us"] < c_h100_oversub["T_collective_us"]

    # Concurrent fabric sharing reduces available BW -> strictly increases collective latency
    c_solo = analyze_cluster_collective("all_reduce", msg, 256, "h100_8gpu_ib_ndr_oversub2x", concurrent_fabric_share=1.0)
    c_shared = analyze_cluster_collective("all_reduce", msg, 256, "h100_8gpu_ib_ndr_oversub2x", concurrent_fabric_share=0.5)
    assert c_shared["T_collective_us"] > c_solo["T_collective_us"]

    # Hierarchical DeepEP overlap beats sequential intra+inter all_to_all
    c_ov = analyze_cluster_collective("all_to_all", msg, 64, "h100_8gpu_ib_ndr_rail", hierarchical_overlap=True)
    c_seq = analyze_cluster_collective("all_to_all", msg, 64, "h100_8gpu_ib_ndr_rail", hierarchical_overlap=False)
    assert c_ov["T_collective_us"] <= c_seq["T_collective_us"]

    # Validation guards
    with pytest.raises(ValueError):
        analyze_cluster_collective("bad_op", msg, 8, "gb200_nvl72_ib_xdr")
    with pytest.raises(ValueError):
        analyze_cluster_collective("all_reduce", float("nan"), 8, "gb200_nvl72_ib_xdr")
    with pytest.raises(ValueError):
        analyze_cluster_collective("all_reduce", msg, True, "gb200_nvl72_ib_xdr")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ClusterTopologySpec(name="bad", ranks_per_node=8, scale_up_domain_size=8, scale_up_tech="x", scale_up_bw_uni_gbs=100, scale_up_alpha_us=1.0, spine_oversubscription=0.5)


# ---------------------------------------------------------------------------
# 3. 1k-16k+ GPU Training Loops (DualPipe, DeepEP, Straggler, ETTR, Z3)
# ---------------------------------------------------------------------------

def test_cluster_training_scaling_ettr_young_daly_dualpipe_and_z3() -> None:
    ds = deepseek_v3_config()
    l405 = _llama405_cfg()

    # Scaling law: 64 -> 1024 -> 16384 GPUs => MTBF decreases strictly, straggler tax increases strictly
    r_64 = analyze_cluster_training(l405, "h100", world_size=64, tp=8, pp=8, global_batch_seqs=1024, seq_len=4096)
    r_1k = analyze_cluster_training(l405, "h100", world_size=1024, tp=8, pp=16, global_batch_seqs=1024, seq_len=4096)
    r_16k = analyze_cluster_training(l405, "h100", world_size=16384, tp=8, pp=16, global_batch_seqs=2048, seq_len=4096)

    assert r_64["reliability"]["mtbf_hours"] > r_1k["reliability"]["mtbf_hours"] > r_16k["reliability"]["mtbf_hours"]
    assert r_64["straggler_tax_pct"] < r_1k["straggler_tax_pct"] < r_16k["straggler_tax_pct"]
    assert r_64["ettr"] > r_1k["ettr"] > r_16k["ettr"]

    # Async local NVMe beats sync parallel FS and sync object store on ETTR
    rel_async = ClusterReliabilitySpec(checkpoint_mode="async_local_nvme", checkpoint_interval_min=15.0)
    rel_sync_fs = ClusterReliabilitySpec(checkpoint_mode="sync_parallel_fs", checkpoint_interval_min=15.0)
    rel_sync_obj = ClusterReliabilitySpec(checkpoint_mode="sync_object_store", checkpoint_interval_min=15.0)
    t_async = analyze_cluster_training(ds, "h100", world_size=4096, tp=1, pp=16, ep=64, quant="fp8", global_batch_seqs=4096, reliability=rel_async)
    t_sync_fs = analyze_cluster_training(ds, "h100", world_size=4096, tp=1, pp=16, ep=64, quant="fp8", global_batch_seqs=4096, reliability=rel_sync_fs)
    t_sync_obj = analyze_cluster_training(ds, "h100", world_size=4096, tp=1, pp=16, ep=64, quant="fp8", global_batch_seqs=4096, reliability=rel_sync_obj)
    assert t_async["ettr"] > t_sync_fs["ettr"] > t_sync_obj["ettr"]
    assert t_async["concurrent_spine_contention"] is True
    assert abs((t_async["ep_fabric_share"] + t_async["dp_fabric_share"]) - 1.0) < 1e-6

    # Young-Daly optimal checkpoint interval maximizes ETTR vs too-frequent (1 min) or too-rare (480 min)
    rel_opt = ClusterReliabilitySpec(checkpoint_mode="sync_parallel_fs", checkpoint_interval_min=None)
    rel_too_fast = ClusterReliabilitySpec(checkpoint_mode="sync_parallel_fs", checkpoint_interval_min=1.0)
    rel_too_slow = ClusterReliabilitySpec(checkpoint_mode="sync_parallel_fs", checkpoint_interval_min=480.0)
    t_opt = analyze_cluster_training(ds, "h100", world_size=8192, tp=1, pp=16, ep=64, quant="fp8", global_batch_seqs=8192, reliability=rel_opt)
    t_fast = analyze_cluster_training(ds, "h100", world_size=8192, tp=1, pp=16, ep=64, quant="fp8", global_batch_seqs=8192, reliability=rel_too_fast)
    t_slow = analyze_cluster_training(ds, "h100", world_size=8192, tp=1, pp=16, ep=64, quant="fp8", global_batch_seqs=8192, reliability=rel_too_slow)
    assert t_opt["ettr"] >= t_fast["ettr"]
    assert t_opt["ettr"] >= t_slow["ettr"]

    # DualPipe + DeepEP improves bubble & exposed EP communication over 1F1B when num_microbatches >= 2*PP
    t_1f1b = analyze_cluster_training(
        ds, "h100", world_size=2048, tp=1, pp=16, ep=64, quant="fp8",
        global_batch_seqs=4096, pipeline_schedule="1f1b", deepep_overlap=False,
    )
    t_dual = analyze_cluster_training(
        ds, "h100", world_size=2048, tp=1, pp=16, ep=64, quant="fp8",
        global_batch_seqs=4096, pipeline_schedule="dualpipe", deepep_overlap=True,
    )
    assert t_dual["pipeline_bubble_pct"] < t_1f1b["pipeline_bubble_pct"]
    assert t_dual["step_breakdown_ms"]["ep_comm_exposed"] < t_1f1b["step_breakdown_ms"]["ep_comm_exposed"]
    assert t_dual["tokens_per_sec_cluster_goodput"] > t_1f1b["tokens_per_sec_cluster_goodput"]

    # Recommender returns valid ranked fitting configs
    rec = recommend_cluster_training(ds, "gb200", world_size=1024, quant="fp8", global_batch_seqs=2048, top_k=3)
    assert rec["num_fitting"] >= 1 and rec["best"] is not None
    assert rec["best"]["fits_vram"] is True
    assert len(rec["top_candidates"]) >= 1

    # Z3 SMT check: SAT for achievable target, UNSAT with exact core for impossible target
    z_ok = prove_cluster_training_z3(t_dual, min_goodput_mfu_pct=10.0, min_ettr=0.70)
    if z_ok["z3_available"]:
        assert z_ok["status"] == "SAT" and z_ok["feasible"] is True and z_ok["unsat_core"] == []
        z_bad = prove_cluster_training_z3(t_dual, min_goodput_mfu_pct=99.0, min_ettr=0.9999)
        assert z_bad["status"] == "UNSAT" and z_bad["feasible"] is False
        assert "target_goodput_mfu_pct" in z_bad["unsat_core"] or "target_min_ettr" in z_bad["unsat_core"]


# ---------------------------------------------------------------------------
# 4. 64-10k+ GPU Inference (PD Disaggregation, KV Fabric, P99 Queuing, Adaptive Depth)
# ---------------------------------------------------------------------------

def test_cluster_inference_pd_kv_queuing_prefix_and_adaptive_depth() -> None:
    ds = deepseek_v3_config()
    l70 = _llama70_cfg()

    # Erlang-C overflow safety at massive scale (c=8192 servers)
    assert 0.0 <= _erlang_c(8192, 0.85) <= 1.0
    assert _erlang_c(128, 0.90) > _erlang_c(128, 0.50) > 0.0

    # KV transfer fabric ordering: NVLink < Leaf RDMA < Spine RDMA
    s_nv = analyze_cluster_inference(l70, "gb200", world_size=128, mode="pd_disaggregated", kv_transfer_path="scale_up_nvlink", layerwise_kv_transfer=False)
    s_lf = analyze_cluster_inference(l70, "gb200", world_size=128, mode="pd_disaggregated", kv_transfer_path="leaf_rdma_nixl", layerwise_kv_transfer=False)
    s_sp = analyze_cluster_inference(l70, "gb200", world_size=128, mode="pd_disaggregated", kv_transfer_path="spine_rdma_nixl", layerwise_kv_transfer=False)
    assert s_nv["selected"]["kv_transfer"]["raw_transfer_ms"] < s_lf["selected"]["kv_transfer"]["raw_transfer_ms"] < s_sp["selected"]["kv_transfer"]["raw_transfer_ms"]

    # Layerwise KV streaming cuts exposed TTFT vs blocking KV transfer
    s_sp_lw = analyze_cluster_inference(l70, "gb200", world_size=128, mode="pd_disaggregated", kv_transfer_path="spine_rdma_nixl", layerwise_kv_transfer=True)
    assert s_sp_lw["selected"]["kv_transfer"]["exposed_ttft_ms"] < s_sp["selected"]["kv_transfer"]["exposed_ttft_ms"]

    # P50 <= P95 <= P99 monotonicity & overload saturation gate
    sel = s_sp_lw["selected"]
    assert sel["TTFT_p50_ms"] <= sel["TTFT_p95_ms"] <= sel["TTFT_p99_ms"]
    assert sel["TPOT_p50_ms"] <= sel["TPOT_p95_ms"] <= sel["TPOT_p99_ms"]
    s_over = analyze_cluster_inference(l70, "h100", world_size=64, mode="pd_disaggregated", arrival_qps=1e6)
    assert s_over["selected"]["meets_p99_slo"] is False and s_over["selected"]["utilization_rho"] > 1.0

    # Prefix routing: KV-aware consistent hash preserves far more hit rate than round-robin across 512 GPUs
    s_kv = analyze_cluster_inference(l70, "h100", world_size=512, base_prefix_hit_rate=0.60, prefix_router="kv_aware_hash")
    s_rr = analyze_cluster_inference(l70, "h100", world_size=512, base_prefix_hit_rate=0.60, prefix_router="round_robin")
    assert s_kv["selected"]["effective_prefix_hit_rate"] > s_rr["selected"]["effective_prefix_hit_rate"]

    # Explicit multi-bucket request mix & HoL blocking when chunked_prefill=False
    mix = [{"weight": 0.85, "prompt_len": 1024, "gen_len": 256}, {"weight": 0.15, "prompt_len": 32768, "gen_len": 512}]
    s_no_chunk = analyze_cluster_inference(l70, "h100", world_size=128, mode="colocated", request_mix=mix, chunked_prefill=False)
    s_chunk = analyze_cluster_inference(l70, "h100", world_size=128, mode="colocated", request_mix=mix, chunked_prefill=True)
    assert s_no_chunk["selected"]["TPOT_p99_ms"] > s_chunk["selected"]["TPOT_p99_ms"]

    # Exact Adaptive-Depth Looped Model order-statistic check
    dist = {1: 0.70, 4: 0.20, 8: 0.08, 16: 0.02}
    ad_1 = analyze_adaptive_depth_batching(dist, 1)
    ad_32 = analyze_adaptive_depth_batching(dist, 32)
    ad_128 = analyze_adaptive_depth_batching(dist, 128)
    assert abs(ad_1["mean_depth_steps"] - 2.46) < 1e-6
    assert abs(ad_1["synchronous_expected_max_steps"] - 2.46) < 1e-6
    assert ad_1["synchronous_depth_straggler_waste_pct"] == 0.0
    assert ad_128["synchronous_expected_max_steps"] > ad_32["synchronous_expected_max_steps"] > ad_1["synchronous_expected_max_steps"]
    assert ad_128["continuous_depth_speedup_x"] > ad_32["continuous_depth_speedup_x"] > 2.0

    # End-to-end serving with adaptive depth: continuous_depth beats synchronous on throughput
    s_sync = analyze_cluster_inference(ds, "gb200", world_size=256, decode_ep=64, loop_depth_dist=dist, depth_batching_mode="synchronous")
    s_cont = analyze_cluster_inference(ds, "gb200", world_size=256, decode_ep=64, loop_depth_dist=dist, depth_batching_mode="continuous_depth")
    assert s_cont["selected"]["output_tok_per_s"] > s_sync["selected"]["output_tok_per_s"] * 2.0


# ---------------------------------------------------------------------------
# 5. Production Telemetry Parsers & Evidence Reconciliation
# ---------------------------------------------------------------------------

def test_cluster_evidence_parsers_and_reconciliation(tmp_path: Path) -> None:
    # Exact interval-union overlap: compute [0, 400ms], comm [100ms, 500ms] -> union=400, overlap=300, exposed=100
    trace = {
        "traceEvents": [
            {"name": "nvjet_gemm", "cat": "kernel", "ph": "X", "ts": 0, "dur": 400_000},
            {"name": "ncclDevKernel_AllToAll", "cat": "kernel", "ph": "X", "ts": 100_000, "dur": 400_000, "args": {"bytes": 400_000_000}},
            {"name": "nixl_kv_transfer", "cat": "gpu_memcpy", "ph": "X", "ts": 500_000, "dur": 50_000},
        ]
    }
    nt = parse_nccl_trace(trace)
    assert abs(nt["compute_union_ms"] - 400.0) < 1e-3
    assert abs(nt["comm_union_ms"] - 400.0) < 1e-3
    assert abs(nt["comm_overlapped_ms"] - 300.0) < 1e-3
    assert abs(nt["comm_exposed_ms"] - 100.0) < 1e-3
    assert abs(nt["kv_transfer_union_ms"] - 50.0) < 1e-3
    assert abs(nt["effective_bw_gbs_by_op"]["all_to_all"] - 1.0) < 1e-3

    # Flight Recorder stalled + straggler rank
    fr = parse_flight_recorder(
        {
            "entries": [
                {"rank": 0, "pg_name": "ep", "collective": "all_to_all", "state": "completed", "duration_ms": 20.0},
                {"rank": 1, "pg_name": "ep", "collective": "all_to_all", "state": "completed", "duration_ms": 20.0},
                {"rank": 7, "pg_name": "ep", "collective": "all_to_all", "state": "completed", "duration_ms": 50.0},
                {"rank": 7, "pg_name": "ep", "collective": "all_to_all", "state": "started"},
            ]
        }
    )
    assert fr["stalled_collectives_count"] == 1
    assert abs(fr["measured_straggler_ratio"] - 2.5) < 1e-3
    assert fr["slowest_ranks"][0]["rank"] == 7

    # CSV training log & JSONL serving log
    tr_csv = tmp_path / "train.csv"
    tr_csv.write_text(
        "step_time_ms,mfu_pct,wall_clock_s,checkpoint_stall_s,restart_downtime_s,num_failures\n"
        "500,45.0,3600,10,600,1\n"
        "510,44.5,3600,10,0,0\n"
        "580,42.0,3600,10,0,0\n",
        encoding="utf-8",
    )
    tl = parse_cluster_training_log(str(tr_csv))
    assert tl["num_records"] == 3 and tl["total_failures"] == 1
    assert tl["measured_ettr"] is not None and 0.90 < tl["measured_ettr"] < 0.96

    srv_jsonl = (
        '{"ttft_ms": 120, "tpot_ms": 18.0, "kv_transfer_ms": 12.0, "queue_wait_ms": 10.0, "prefix_hit": true, "loop_depth": 1}\n'
        '{"ttft_ms": 340, "tpot_ms": 22.0, "kv_transfer_ms": 28.0, "queue_wait_ms": 95.0, "prefix_hit": false, "loop_depth": 4}\n'
    )
    sl = parse_serving_latency_log(srv_jsonl)
    assert sl["num_requests"] == 2 and sl["measured_prefix_hit_rate"] == 0.5
    assert sl["empirical_loop_depth_dist"] == {"1": 0.5, "4": 0.5}

    # End-to-end reconciliation detects stalled collectives & gaps
    ds = deepseek_v3_config()
    pred_tr = analyze_cluster_training(ds, "gb200", world_size=1024, tp=1, pp=16, ep=64, quant="fp8", pipeline_schedule="dualpipe", deepep_overlap=True)
    rec = reconcile_cluster_evidence(pred_tr, nccl_trace=trace, flight_recorder={"entries": [{"rank": 0, "state": "started"}]}, training_log=str(tr_csv))
    assert rec["overall_status"] == "REFUTED"
    assert rec["dominant_gap_bucket"] != "none"
    assert any("stalled" in p.lower() for p in rec["prescriptions"])

    # Reconciliation requires at least one evidence artifact
    with pytest.raises(ValueError):
        reconcile_cluster_evidence(pred_tr)

    # Hardening regressions:
    # (1) `In msg nelems` without dtype must NOT be treated as bytes; with dtype must scale by bpe
    nt_nelems_no_dt = parse_nccl_trace({"traceEvents": [{"name": "ncclDevKernel_AllReduce", "cat": "kernel", "ph": "X", "ts": 0, "dur": 1000, "args": {"In msg nelems": 1_000_000}}]})
    assert "all_reduce" not in nt_nelems_no_dt["effective_bw_gbs_by_op"]
    nt_nelems_bf16 = parse_nccl_trace({"traceEvents": [{"name": "ncclDevKernel_AllReduce", "cat": "kernel", "ph": "X", "ts": 0, "dur": 1000, "args": {"In msg nelems": 1_000_000, "dtype": "bf16"}}]})
    assert abs(nt_nelems_bf16["effective_bw_gbs_by_op"]["all_reduce"] - 2.0) < 1e-3

    # (2) Training log without step_time_ms leaves step_ms_p50 as None (UNVERIFIED, not 0.0 REFUTED)
    tl_nostep = parse_cluster_training_log([{"wall_clock_s": 3600, "checkpoint_stall_s": 10, "restart_downtime_s": 0}])
    assert tl_nostep["step_ms_p50"] is None
    rec_nostep = reconcile_cluster_evidence(pred_tr, training_log=[{"wall_clock_s": 3600, "checkpoint_stall_s": 10, "restart_downtime_s": 0}])
    step_chk = [c for c in rec_nostep["checks"] if c["metric"] == "training_step_p50_ms"][0]
    assert step_chk["status"] == "UNVERIFIED"

    # (3) Empty NCCL trace / single-rank Flight Recorder stay UNVERIFIED rather than falsely REFUTED/CONFIRMED
    rec_empty = reconcile_cluster_evidence(pred_tr, nccl_trace={"traceEvents": []}, flight_recorder={"entries": [{"rank": 0, "state": "completed", "duration_ms": 10.0}]})
    assert all(c["status"] == "UNVERIFIED" for c in rec_empty["checks"])

    # (4) DualPipe with pp=1 must NOT get pp>=2 bidirectional overlap boost
    t_dp1 = analyze_cluster_training(ds, "h100", world_size=64, tp=1, pp=1, ep=64, quant="fp8", pipeline_schedule="dualpipe", deepep_overlap=False)
    t_1f1 = analyze_cluster_training(ds, "h100", world_size=64, tp=1, pp=1, ep=64, quant="fp8", pipeline_schedule="1f1b", deepep_overlap=False)
    assert t_dp1["step_breakdown_ms"]["ep_comm_exposed"] == t_1f1["step_breakdown_ms"]["ep_comm_exposed"]

    # (5) Hostile/partial dict passed to render_cluster_html_report must not crash on None/non-int world_size or NaN
    h_bad = render_cluster_html_report({"kind": "cluster_training", "world_size": None, "step_breakdown_ms": {"compute": float("nan")}})
    assert "Proofline Cluster-Scale Report" in h_bad

    # (6) Math-audit regressions:
    # - SP uses 8 half-volume AG/RS calls (matching 4 AR wire volume, NOT double-halved)
    tiny_dense = LLMConfig(name="Dense-8L", n_layers=8, d_model=4096, n_q_heads=32, n_kv_heads=8, d_head=128, d_ff=11008, vocab_size=32000)
    t_sp = analyze_cluster_training(tiny_dense, "mi355x", world_size=8, tp=8, pp=1, dp=1, sequence_parallel=True)
    t_nosp = analyze_cluster_training(tiny_dense, "mi355x", world_size=8, tp=8, pp=1, dp=1, sequence_parallel=False)
    # SP overlaps modestly better (0.70 vs 0.85 exposed) without cutting raw wire bytes in half
    assert t_sp["step_breakdown_ms"]["tp_comm_exposed"] > 0.70 * t_nosp["step_breakdown_ms"]["tp_comm_exposed"]
    # - ZeRO-2 includes post-step AllGather (not 2x cheaper than ZeRO-1!)
    t_z1 = analyze_cluster_training(tiny_dense, "mi355x", world_size=128, tp=8, pp=1, dp=16, zero_stage=1)
    t_z2 = analyze_cluster_training(tiny_dense, "mi355x", world_size=128, tp=8, pp=1, dp=16, zero_stage=2)
    assert t_z2["step_breakdown_ms"]["dp_fsdp_exposed"] >= 0.90 * t_z1["step_breakdown_ms"]["dp_fsdp_exposed"]
    # - Colocated decode uses c_tp=max(p_tp, d_tp), not stale d_tp
    s_c1 = analyze_cluster_inference(_llama70_cfg(), "gb200", world_size=64, mode="colocated", prefill_tp=8, decode_tp=4)
    s_c2 = analyze_cluster_inference(_llama70_cfg(), "gb200", world_size=64, mode="colocated", prefill_tp=8, decode_tp=8)
    assert abs(s_c1["selected"]["TPOT_p50_ms"] - s_c2["selected"]["TPOT_p50_ms"]) < 1e-6
    # - parse_cluster_training_log distinguishes 0.0 goodput / 0.0 ettr / missing reliability columns
    assert parse_cluster_training_log([{"wall_clock_s": 100.0, "goodput_s": 0.0}])["measured_ettr"] == 0.0
    assert parse_cluster_training_log([{"ettr": 0.0}])["measured_ettr"] == 0.0
    assert parse_cluster_training_log([{"wall_clock_s": 100.0, "step_time_ms": 500.0}])["measured_ettr"] is None


# ---------------------------------------------------------------------------
# 6. CLI, MCP, HTML Report (with XSS Escape), Exports & Zero-NumPy Gate
# ---------------------------------------------------------------------------

def test_cluster_cli_mcp_html_and_zero_numpy(tmp_path: Path) -> None:
    assert "cluster" in KNOWN_SUBCOMMANDS
    assert tuple(int(x) for x in proofline.__version__.split(".")[:2]) >= (2, 2)
    assert hasattr(proofline, "cluster_latency_numbers")
    assert hasattr(proofline, "render_cluster_html_report")

    # CLI: `proofline cluster numbers --json --html`
    html_out = tmp_path / "cluster_nums.html"
    p_num = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "cluster", "numbers", "--gpu", "gb200", "--world-size", "2048", "--json", "--html", str(html_out),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    num_json = json.loads(p_num.stdout)
    assert num_json["kind"] == "cluster_latency_numbers" and num_json["world_size"] == 2048
    assert html_out.is_file() and "AI-Cluster Latency Hierarchy" in html_out.read_text(encoding="utf-8")

    # CLI: `proofline cluster serve --loop-depth-dist`
    p_srv = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "cluster", "serve", "deepseek-v3", "--gpu", "gb200", "--world-size", "256",
            "--decode-ep", "64", "--loop-depth-dist", "1:0.7,4:0.2,8:0.1", "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    srv_json = json.loads(p_srv.stdout)
    assert srv_json["kind"] == "cluster_inference" and srv_json["adaptive_depth_comparison"] is not None

    # HTML XSS escaping check across all 4 report kinds
    tr_rep = analyze_cluster_training(_llama70_cfg(), "h100", world_size=512, tp=8, pp=8)
    for rep_obj in (num_json, tr_rep, srv_json):
        h = render_cluster_html_report(rep_obj, title="Test </script><img src=x onerror=alert(1)> Cluster")
        assert "</script><img" not in h

    # MCP: strict schema enforcement for `proofline_cluster`
    list_r = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    tools = {t["name"]: t for t in list_r["result"]["tools"]}
    assert "proofline_cluster" in tools and "proofline_forge" in tools and "proofline_discover" in tools and "proofline_autoopt" in tools and "proofline_pareto" in tools

    for req_id, args in (
        (10, {"action": "numbers", "gpu": "gb200", "world_size": 1024}),
        (11, {"action": "train", "model": "deepseek-v3", "gpu": "gb200", "world_size": 1024, "tp": 1, "pp": 16, "ep": 64, "quant": "fp8", "pipeline_schedule": "dualpipe", "deepep_overlap": True, "use_z3": True}),
        (12, {"action": "recommend_train", "model": "llama3-70b", "gpu": "h100", "world_size": 256, "top_k": 3}),
        (13, {"action": "serve", "model": "deepseek-v3", "gpu": "gb200", "world_size": 256, "decode_ep": 64, "loop_depth_dist": {"1": 0.7, "8": 0.3}}),
        (14, {"action": "reconcile", "serving_log": [{"ttft_ms": 200, "tpot_ms": 20.0}]}),
    ):
        resp = handle_mcp_message({"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": "proofline_cluster", "arguments": args}})
        assert resp["result"].get("isError") is not True, f"MCP call {req_id} failed: {resp}"
        payload = json.loads(resp["result"]["content"][0]["text"])
        assert "kind" in payload

    # Cross-action unknown key rejection (`arrival_qps` on `numbers`, string bool on `train`, bool in loop_depth_dist, default world_size=1024 on serve, empty out_path)
    bad1 = handle_mcp_message({"jsonrpc": "2.0", "id": 20, "method": "tools/call", "params": {"name": "proofline_cluster", "arguments": {"action": "numbers", "arrival_qps": 10.0}}})
    assert "error" in bad1 or bad1["result"].get("isError") is True
    bad2 = handle_mcp_message({"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "proofline_cluster", "arguments": {"action": "train", "model": "llama3-70b", "deepep_overlap": "true"}}})
    assert "error" in bad2 or bad2["result"].get("isError") is True
    bad3 = handle_mcp_message({"jsonrpc": "2.0", "id": 22, "method": "tools/call", "params": {"name": "proofline_cluster", "arguments": {"action": "serve", "model": "deepseek-v3", "loop_depth_dist": {"0": True}}}})
    assert "error" in bad3 or bad3["result"].get("isError") is True
    bad4 = handle_mcp_message({"jsonrpc": "2.0", "id": 23, "method": "tools/call", "params": {"name": "proofline_cluster", "arguments": {"action": "reconcile", "nccl_trace": "   "}}})
    assert "error" in bad4 or bad4["result"].get("isError") is True
    srv_def = handle_mcp_message({"jsonrpc": "2.0", "id": 24, "method": "tools/call", "params": {"name": "proofline_cluster", "arguments": {"action": "serve", "model": "deepseek-v3"}}})
    assert json.loads(srv_def["result"]["content"][0]["text"])["world_size"] == 1024
    with pytest.raises(ValueError):
        render_cluster_html_report(num_json, out_path="")

    # Zero-NumPy core import gate (matches `.github/workflows/publish.yml`)
    p_nonp = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-c",
            "import sys; sys.modules['numpy']=None; import proofline; "
            "r=proofline.cluster_latency_numbers('gb200', world_size=1024); "
            "assert r['kind']=='cluster_latency_numbers'",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert p_nonp.returncode == 0
