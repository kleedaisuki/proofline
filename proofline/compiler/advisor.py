"""
advisor -- Ranked Computation-Graph Bottleneck & Rewrite Waterfall Advisor.

Bridges the gap between "knowing the idealized roofline lower bound" and "knowing exactly how to
change the computation graph to approach it", for both PyTorch `nn.Module` graphs and
quantized `.gguf` LLM / Hybrid SSM+GQA / Speculative-Decoding graphs.

Detects, quantifies (`saved_us` / `saved_ms`), and ranks concrete graph transformations:
  1. Horizontal sibling projection fusion (`Q+K+V`, `gate+up`, `SSM gate+alpha+beta`),
     explicitly flagging mixed-quantization format blockers (e.g. `Q5_K` vs `IQ4_XS`).
  2. Skinny-matrix SM wave starvation (`CTAs < N_SM`) & Split-K / horizontal packing fixes.
  3. Unfused pointwise / normalization / gating epilogue chains (`Q_unfused - Q_fused`).
  4. Unfused manual `O(N^2)` attention vs online-softmax FlashAttention.
  5. Algebraic zero/identity/CSE redundancies and suboptimal matrix-chain parenthesizations.
  6. Speculative decoding batch-M (`1 + K_spec`) lookup-quant (`IQ4_XS`) kernel dispatch
     penalties (`MMVQ` vs `MMQ` M-tile padding) and optimal draft-length / confidence-threshold sweeps.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

import torch
import torch.nn as nn

from proofline._native import pipeline
from proofline.compiler.advice.backward import advise_backward
from proofline.compiler.advice.gguf import advise_gguf_graph as advise_gguf_graph
from proofline.compiler.advice.prescriptions import (
    GraphPrescription as GraphPrescription,
)
from proofline.compiler.canonical import trace_canonical_dag
from proofline.compiler.plans.policy import Advice, Wave, current_policy
from proofline.config import settings
from proofline.graph.autodiff_bounds import (
    ComputeDAG,
    dag_from_torch_module,
    evaluate_dag_bounds,
)
from proofline.graph.meter import report_from_dag
from proofline.graph.phase import Phase
from proofline.graph.stages import default_gpu
from proofline.graph.trace import require_complete_dag
from proofline.hardware.devices import GPU, GPU_PRESETS, parse_device_spec


def _cta_wave_penalty_s(
    m: int, n: int, k: int, batch: int, w_flops: float, device: GPU, dtype: Any
) -> tuple[float, int, float]:
    """Return `(wave_extra_s, n_ctas, sm_occupancy_ratio)` for a GEMM on `device`."""
    f_eff = float(device.peak_flops(dtype))
    ideal_s = w_flops / max(f_eff, 1e-12)
    n_sm = max(1, int(device.sm_count))
    if n_sm <= 1 or w_flops <= 0:
        return 0.0, 1, 1.0
    wave: Wave = current_policy().wave
    tm: int = (
        wave.small_rows if m <= wave.small_rows else wave.middle_rows if m <= wave.middle_rows else wave.large_rows
    )
    tn: int = wave.narrow_columns if n <= wave.wide_after else wave.wide_columns
    return pipeline.wave_cost(
        max(1, m), max(1, n), max(1, int(batch)), tm, tn, n_sm, max(0.0, ideal_s), wave.efficiency_floor
    )


def advise_torch_graph(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | None = None,
    *,
    dtype: Any = None,
    eager_dispatch: bool = True,
    include_backward: bool = False,
    eval_mode: bool = False,
    memory_budget_mb: float | None = None,
) -> dict[str, Any]:
    """Analyze a PyTorch `nn.Module` and return a ranked waterfall of concrete graph rewrites."""
    if not isinstance(include_backward, bool):
        raise ValueError(f"include_backward must be a bool, got {include_backward!r}")
    if not isinstance(eval_mode, bool):
        raise ValueError(f"eval_mode must be a bool, got {eval_mode!r}")
    if memory_budget_mb is not None:
        if (
            isinstance(memory_budget_mb, bool)
            or not isinstance(memory_budget_mb, (int, float))
            or not math.isfinite(float(memory_budget_mb))
            or float(memory_budget_mb) <= 0.0
        ):
            raise ValueError(f"memory_budget_mb must be a finite number > 0 or None, got {memory_budget_mb!r}")
    device: GPU = gpu or default_gpu()
    dtype = settings("analysis")["dtype"] if dtype is None else dtype
    raw_dag: ComputeDAG = dag_from_torch_module(model, example_input, dtype=dtype, gpu=device)
    require_complete_dag(raw_dag)
    return _advise_trace(
        raw_dag,
        report_from_dag(raw_dag, device, dtype=dtype),
        model,
        example_input,
        device,
        dtype,
        eager_dispatch,
        include_backward,
        eval_mode,
        memory_budget_mb,
    )


def _advise_trace(
    raw_dag: ComputeDAG,
    m_rep: dict[str, Any],
    model: nn.Module,
    example_input: Any,
    device: GPU,
    dtype: Any,
    eager_dispatch: bool,
    include_backward: bool,
    eval_mode: bool,
    memory_budget_mb: float | None,
) -> dict[str, Any]:
    """Reuse the actual traced path for metering, microarchitecture and raw-DAG advice."""
    f_eff = float(device.peak_flops(dtype))
    bw = float(device.BW)
    tau_g = float(device.tau_graph)
    tau_e = float(device.eager_tau)

    canon_dag, canon_stats = trace_canonical_dag(model, example_input, dtype=dtype, gpu=device)

    ev_canon = evaluate_dag_bounds(canon_dag, device, phase="forward")

    t_current_us = float(m_rep["T_eager_us"] if eager_dispatch else m_rep["T_stage_fwd_us"])
    t_stage_us = float(m_rep["T_stage_fwd_us"])
    t_canon_stage_us = float(ev_canon["T_stage_floor_us"])
    t_abs_canon_us = float(ev_canon["T_abs_floor_us"])
    headroom_us = max(0.0, t_current_us - t_canon_stage_us)

    advice: Advice = current_policy().advice
    raw_items: list[tuple[str, str, float, bool, str, dict[str, Any]]] = []

    # 1. Pointwise / Epilogue / CUDA-Graph Launch Fusion (`T_eager -> T_stage` + `Q_unfused -> Q_fused`)
    n_unfused_kernels = int(m_rep["n_kernels"])
    n_fused_stages = int(m_rep["n_stages"])
    q_spill_bytes = max(0.0, (float(m_rep["Q_unfused_MB"]) - float(m_rep["Q_fused_MB"])) * 1e6)
    saved_epilogue_s = q_spill_bytes / bw + (
        max(0, n_unfused_kernels - n_fused_stages) * tau_e + n_fused_stages * max(0.0, tau_e - tau_g)
        if eager_dispatch
        else max(0, n_unfused_kernels - n_fused_stages) * tau_g
    )
    if saved_epilogue_s * 1e6 > advice.min_gain_us and n_unfused_kernels > n_fused_stages:
        raw_items.append(
            (
                "epilogue_and_graph_fusion",
                f"{n_unfused_kernels} kernels -> {n_fused_stages} fused stages",
                saved_epilogue_s * 1e6,
                True,
                f"Fuse pointwise/norm/residual chains (`torch.compile` / Triton epilogue + CUDA Graph) to eliminate "
                f"{n_unfused_kernels - n_fused_stages} kernel launches and {q_spill_bytes / 1e6:.2f} MB intermediate HBM spills.",
                {
                    "unfused_kernels": n_unfused_kernels,
                    "fused_stages": n_fused_stages,
                    "eliminated_hbm_MB": q_spill_bytes / 1e6,
                },
            )
        )

    # 2. Horizontal Sibling Linear / 1x1-Conv Projection Fusion
    horizontally_fused_node_ids: set[int] = set()
    by_root: dict[Any, list[Any]] = {}
    for node in raw_dag.nodes:
        r_id = node.attrs.get("input_root_id")
        if r_id is not None and node.kind in ("gemm", "conv") and node.requires_grad_param:
            by_root.setdefault(r_id, []).append(node)
    for r_id, sibs in by_root.items():
        if len(sibs) < 2:
            continue
        act_b = float(sibs[0].attrs.get("act_in_bytes", 0.0))
        dup_read_b = act_b * float(len(sibs) - 1)
        # Also check wave tail savings when packing skinny sibling GEMMs together
        wave_before = 0.0
        n_sum = 0
        m_val = int(sibs[0].attrs.get("m", 1))
        k_val = int(sibs[0].attrs.get("k", 1))
        b_val = int(sibs[0].attrs.get("batch", 1))
        w_sum = 0.0
        all_gemm = all(s.kind == "gemm" and "n" in s.attrs for s in sibs)
        if all_gemm:
            for s in sibs:
                wp, _, _ = _cta_wave_penalty_s(
                    int(s.attrs["m"]),
                    int(s.attrs["n"]),
                    int(s.attrs["k"]),
                    int(s.attrs.get("batch", 1)),
                    s.W_fwd,
                    device,
                    dtype,
                )
                wave_before += wp
                n_sum += int(s.attrs["n"])
                w_sum += s.W_fwd
            wave_after, _, _ = _cta_wave_penalty_s(m_val, n_sum, k_val, b_val, w_sum, device, dtype)
            wave_saved_s = max(0.0, wave_before - wave_after)
        else:
            wave_saved_s = 0.0

        saved_sib_s = dup_read_b / bw + float(len(sibs) - 1) * tau_g + wave_saved_s
        sib_ids = [s.id for s in sibs]
        horizontally_fused_node_ids.update(sib_ids)
        names = "+".join(f"{s.name}(id={s.id})" for s in sibs[:4]) + ("..." if len(sibs) > 4 else "")
        raw_items.append(
            (
                "horizontal_sibling_fusion",
                names,
                saved_sib_s * 1e6,
                True,
                f"Concatenate {len(sibs)} sibling projections sharing input activation into one combined weight matrix "
                f"to save {dup_read_b / 1e6:.2f} MB duplicate reads, {len(sibs) - 1} barriers, and {wave_saved_s * 1e6:.2f} us SM wave tail waste.",
                {"n_siblings": len(sibs), "node_ids": sib_ids, "saved_read_MB": dup_read_b / 1e6},
            )
        )

    # 3. Manual Unfused O(N^2) Attention -> FlashAttention
    if int(canon_stats.get("manual_sdpa_collapsed", 0)) > 0:
        sdpa_mb = float(canon_stats["manual_sdpa_saved_MB"])
        n_col = int(canon_stats["manual_sdpa_collapsed"])
        saved_sdpa_us = (sdpa_mb * 1e6 / bw + 3.0 * n_col * tau_g) * 1e6
        raw_items.append(
            (
                "flash_attention_fusion",
                f"{n_col} manual QK^T->Softmax->PV subgraph(s)",
                saved_sdpa_us,
                True,
                f"Replace manual `(Q @ K.transpose(-2, -1)) * scale -> softmax -> @ V` with `F.scaled_dot_product_attention` "
                f"to eliminate {sdpa_mb:.2f} MB of O(N^2) intermediate HBM materialization.",
                {"subgraphs": n_col, "saved_MB": sdpa_mb},
            )
        )

    # 4. Algebraic Zero/Identity Elimination, CSE/LICM, Matrix-Chain DP & Eval BN Folding
    alg_saved_gflop = (
        float(canon_stats.get("zero_identity_eliminated_GFLOP", 0.0))
        + float(canon_stats.get("cse_eliminated_GFLOP", 0.0))
        + float(canon_stats.get("assoc_saved_GFLOP", 0.0))
        + float(canon_stats.get("eval_bn_folded", 0)) * 0.0
        + float(canon_stats.get("eval_bn_saved_GFLOP", 0.0))
    )
    alg_ops = (
        int(canon_stats.get("zero_identity_eliminated_ops", 0))
        + int(canon_stats.get("cse_eliminated_ops", 0))
        + int(canon_stats.get("dce_pruned_ops", 0))
        + int(canon_stats.get("eval_bn_folded", 0))
        + int(canon_stats.get("assoc_chains_canonicalized", 0))
    )
    if alg_ops > 0 or alg_saved_gflop > 1e-6:
        saved_alg_us = max((alg_saved_gflop * 1e9) / f_eff, alg_ops * tau_g) * 1e6
        raw_items.append(
            (
                "canonical_algebraic_simplification",
                f"{alg_ops} redundant/reassociable ops",
                saved_alg_us,
                True,
                f"Apply `optimize_fx_module` / canonical graph cleanup (zero-state unrolling, loop-invariant hoisting, "
                f"eval Conv+BN folding, and Matrix-Chain DP) to cut {alg_saved_gflop:.4f} GFLOPs across {alg_ops} ops.",
                dict(canon_stats),
            )
        )

    # Price alternative schedules only for shapes meeting the policy threshold.
    from proofline.scheduling.layout_analyzer import analyze_dag_layouts
    from proofline.scheduling.schedule_solver import solve_gemm_schedule

    wave: Wave = current_policy().wave
    skinny_nodes: list[dict[str, Any]] = []
    skinny_saved_us = 0.0
    skinny_strategy_hints: list[str] = []
    for node in raw_dag.nodes:
        if node.id in horizontally_fused_node_ids:
            continue
        if node.kind == "gemm" and all(k in node.attrs for k in ("m", "n", "k")):
            m_v, n_v, k_v = int(node.attrs["m"]), int(node.attrs["n"]), int(node.attrs["k"])
            b_v = int(node.attrs.get("batch", 1))
            wp_s, n_ctas, occ = _cta_wave_penalty_s(m_v, n_v, k_v, b_v, node.W_fwd, device, dtype)
            if occ < wave.skinny_below and wp_s * 1e6 > wave.min_penalty_us:
                gs = solve_gemm_schedule(
                    m_v,
                    n_v,
                    k_v,
                    batch=b_v,
                    dtype=dtype,
                    device=device,
                    top_k=2,
                    target_name=f"{node.name}(id={node.id})",
                )
                best_s = gs.get("best_schedule")
                realizable_us = float(gs.get("est_saved_vs_naive_us", 0.0))
                if realizable_us <= wave.min_schedule_gain_us:
                    realizable_us = min(wp_s * 1e6, max(0.0, wp_s * 1e6 * wave.fallback_recovery))
                skinny_saved_us += realizable_us
                entry = {
                    "id": node.id,
                    "shape_mnk": (m_v, n_v, k_v),
                    "naive_ctas": n_ctas,
                    "sm_occ": round(occ, 3),
                    "realizable_saved_us": round(realizable_us, 3),
                }
                if best_s is not None:
                    entry["best_schedule"] = {
                        "kind": best_s["schedule_kind"],
                        "tile": (best_s["BLOCK_M"], best_s["BLOCK_N"], best_s["BLOCK_K"]),
                        "split_k": best_s["split_k"],
                        "ctas": best_s["cta_count"],
                        "wave_efficiency": best_s["wave_efficiency"],
                        "workspace_mib": best_s["split_k_workspace_mib"],
                    }
                    if len(skinny_strategy_hints) < 2:
                        skinny_strategy_hints.append(
                            f"{best_s['schedule_kind']} {best_s['BLOCK_M']}x{best_s['BLOCK_N']}x{best_s['BLOCK_K']} "
                            f"(split_k={best_s['split_k']}, {best_s['cta_count']} CTAs, ws={best_s['split_k_workspace_mib']:.2f} MiB)"
                        )
                skinny_nodes.append(entry)
    if skinny_nodes:
        hint_str = f" Top solved candidate(s): {'; '.join(skinny_strategy_hints)}." if skinny_strategy_hints else ""
        raw_items.append(
            (
                "sm_wave_starvation_split_k",
                f"{len(skinny_nodes)} skinny GEMM node(s) (<{wave.skinny_below:.0%} of {device.sm_count} SMs)",
                skinny_saved_us,
                True,
                f"Retile narrow projections or use Split-K/Stream-K (pricing FP32 workspace & reduction cost) on "
                f"{len(skinny_nodes)} GEMM(s) launching fewer CTAs than {device.sm_count} SMs.{hint_str}",
                {"skinny_nodes": skinny_nodes[:8], "node_ids": [sn["id"] for sn in skinny_nodes]},
            )
        )

    # 5b. Tensor Layout, Implicit Copy Materialization & Vector Alignment Diagnostics
    layout_rep = analyze_dag_layouts(raw_dag, device)
    if (
        float(layout_rep["est_explicit_copy_us"]) > advice.min_gain_us
        or layout_rep["coalescing_hotspots"]
        or layout_rep["alignment_issues"]
    ):
        n_cp = int(layout_rep["n_copy_events"])
        n_coal = int(layout_rep["n_coalescing_hotspots"])
        n_al = int(layout_rep["n_alignment_issues"])
        lay_saved_us = float(layout_rep["est_explicit_copy_us"])
        parts_lbl: list[str] = []
        if n_cp:
            parts_lbl.append(f"{n_cp} copy/layout op(s) ({layout_rep['total_explicit_copy_mb']:.2f} MB)")
        if n_coal:
            parts_lbl.append(f"{n_coal} warp-coalescing hotspot(s)")
        if n_al:
            parts_lbl.append(f"{n_al} sub-16B alignment issue(s)")
        plan_hint = (
            layout_rep["layout_plans"][0]["title"]
            if layout_rep["layout_plans"]
            else "Eliminate layout-thrash `.contiguous()` copies and align innermost dims to 16B for `LDG.128`/TMA."
        )
        raw_items.append(
            (
                "tensor_layout_and_coalescing",
                ", ".join(parts_lbl),
                max(advice.layout_floor_us, lay_saved_us) if (n_cp or n_coal or n_al) else 0.0,
                True,
                f"{plan_hint} (DERIVED stride/sector audit; verify downstream op layout compatibility before changing memory_format).",
                {
                    "n_copy_events": n_cp,
                    "total_explicit_copy_mb": layout_rep["total_explicit_copy_mb"],
                    "n_coalescing_hotspots": n_coal,
                    "n_alignment_issues": n_al,
                    "layout_plans": layout_rep["layout_plans"][:3],
                },
            )
        )

    # 6. Weight-Shared Recurrent Loop L2 Residency & CUDA Graph Replay
    if int(m_rep.get("max_param_reuse_steps", 1)) >= advice.reuse_steps and bool(
        m_rep.get("l2_recurrent_resident", False)
    ):
        saved_l2_us = max(0.0, float(m_rep["T_stage_fwd_us"]) - float(m_rep["T_stage_l2_recurrent_us"]))
        if saved_l2_us > advice.min_gain_us:
            raw_items.append(
                (
                    "recurrent_l2_residency_and_cudagraph",
                    f"{m_rep['max_param_reuse_steps']}-step weight-shared loop ({m_rep['repeated_param_MB']:.2f} MB reused in L2)",
                    saved_l2_us,
                    True,
                    f"Capture the {m_rep['max_param_reuse_steps']}-step weight-shared rollout inside `torch.cuda.CUDAGraph` "
                    f"(on a dedicated stream with `capture_error_mode='thread_local'`; disable background `DataLoader(pin_memory=True)` "
                    f"during capture) so shared weights stay resident in the {device.sram_bytes / 1e6:.0f} MB L2 cache across steps "
                    f"instead of paying Python dispatch and cold HBM reload overhead.",
                    {
                        "reuse_steps": m_rep["max_param_reuse_steps"],
                        "reused_param_MB": round(float(m_rep["repeated_param_MB"]), 3),
                        "T_l2_recurrent_us": round(float(m_rep["T_stage_l2_recurrent_us"]), 3),
                    },
                )
            )

    # 7. cuSOLVER Sequential Panel Decompositions (`linalg.qr` / `svd` / `cholesky`) & Host Sync Barriers
    linalg_nodes = [n for n in raw_dag.nodes if n.kind == "linalg_decomp"]
    if linalg_nodes:
        total_sync_calls = sum(int(v) for v in m_rep.get("host_sync_ops", {}).values())
        panel_steps_tot = sum(max(0, int(n.attrs.get("panel_serial_steps", 1)) - 1) for n in linalg_nodes)
        linalg_ser_us = panel_steps_tot * advice.panel_factor * tau_g * 1e6 + total_sync_calls * tau_e * 1e6
        small_rank = [
            n for n in linalg_nodes if int(n.attrs.get("matrix_rank_min", advice.small_rank + 1)) <= advice.small_rank
        ]
        raw_items.append(
            (
                "linalg_panel_serialization_and_sync",
                f"{len(linalg_nodes)} decomposition op(s) ({', '.join(sorted({n.name for n in linalg_nodes}))})",
                max(advice.panel_floor_us, linalg_ser_us),
                len(small_rank) == 0,
                f"cuSOLVER panel factorizations incur O(rank) intra-kernel panel dependencies and {total_sync_calls} implicit host error-check sync(s) "
                f"(blocking `CUDAGraph` capture). For small subspace rank <= {advice.small_rank}, compare fixed-step Tensor-Core "
                f"Newton-Schulz / Cayley / Gram-Schmidt orthogonalization.",
                {
                    "count": len(linalg_nodes),
                    "small_rank_count": len(small_rank),
                    "total_host_sync_calls": total_sync_calls,
                    "host_sync_ops": m_rep.get("host_sync_ops", {}),
                },
            )
        )

    # 8. Irregular Point-Cloud / Graph Scatter Atomic Contention (`index_add`, `scatter_reduce`)
    high_fanin_scatters = [
        n
        for n in raw_dag.nodes
        if n.kind == "scatter_atomic" and float(n.attrs.get("atomic_fan_in", 1.0)) >= advice.scatter_fan_in
    ]
    if high_fanin_scatters:
        max_fi = max(float(n.attrs.get("atomic_fan_in", 1.0)) for n in high_fanin_scatters)
        scat_bytes = sum(n.Q_fwd for n in high_fanin_scatters)
        # Random atomic RMW contention penalty (~3x slower effective BW than sorted segment-reduce)
        saved_scat_us = (advice.scatter_extra_transfers * scat_bytes / bw) * 1e6
        raw_items.append(
            (
                "scatter_atomic_contention_csr",
                f"{len(high_fanin_scatters)} scatter/index_add node(s) (max fan-in={max_fi:.1f} edges/node)",
                max(advice.scatter_floor_us, saved_scat_us),
                True,
                f"Sort edge indices by destination node once per graph and replace random `index_add`/`scatter_reduce` "
                f"(fan-in {max_fi:.1f}) with coalesced CSR segment reduction to avoid L2 atomic RMW serialization.",
                {"count": len(high_fanin_scatters), "max_fan_in": round(max_fi, 2)},
            )
        )

    backward_summary: dict[str, Any] | None = None
    joint_headroom_us = 0.0
    if include_backward:
        backward_summary, joint_headroom_us = advise_backward(
            model,
            example_input,
            device,
            dtype,
            eval_mode,
            memory_budget_mb,
            canon_stats,
            bw,
            raw_items,
        )

    raw_items.sort(key=lambda x: x[2], reverse=True)
    fwd_only_sum = sum(x[2] for x in raw_items if not x[0].startswith("backward_"))
    fwd_denom = max(headroom_us, fwd_only_sum, 1e-9)
    waterfall_denom = (joint_headroom_us if joint_headroom_us > 1e-9 else fwd_denom) if include_backward else fwd_denom
    if include_backward and backward_summary is not None:
        backward_summary["waterfall_headroom_denom_us"] = round(waterfall_denom, 3)

    def _share_pct(sav_us: float) -> float:
        if waterfall_denom > 1e-9:
            return round(min(100.0, 100.0 * sav_us / waterfall_denom), 1)
        return 0.0 if sav_us <= 0.0 else 100.0

    prescriptions = [
        GraphPrescription(
            rank=idx + 1,
            category=cat,
            target=tgt,
            saved_us=round(sav, 3),
            share_of_headroom_pct=_share_pct(sav),
            lossless=lossless,
            action=act,
            details=det,
        )
        for idx, (cat, tgt, sav, lossless, act, det) in enumerate(raw_items)
    ]

    out_report: dict[str, Any] = {
        "model": raw_dag.name,
        "device": device.name,
        "dtype": str(dtype),
        "T_current_us": round(t_current_us, 3),
        "T_stage_fused_us": round(t_stage_us, 3),
        "T_canonical_stage_us": round(t_canon_stage_us, 3),
        "T_abs_floor_us": round(t_abs_canon_us, 3),
        "optimizable_headroom_us": round(headroom_us, 3),
        "potential_speedup_x": round(t_current_us / max(t_canon_stage_us, 1e-9), 3),
        "prescriptions": [asdict(p) for p in prescriptions],
    }
    if include_backward and backward_summary is not None:
        out_report["include_backward"] = True
        out_report["backward_summary"] = backward_summary
    return out_report


def print_graph_advice(report: dict[str, Any]) -> None:
    """Pretty-print ranked computation-graph optimization waterfall."""
    if "roofline_floor_ms" in report:
        print(
            f"\n[Graph Optimization Waterfall] {report['model']} ({report['architecture']}) on {report['device']}\n"
            f"  Current={report['reference_current_ms']:.2f} ms | Roofline Floor={report['roofline_floor_ms']:.2f} ms | "
            f"Headroom={report['optimizable_headroom_ms']:.2f} ms"
        )
    else:
        print(
            f"\n[Graph Optimization Waterfall] {report['model']} ({report['dtype']}) on {report['device']}\n"
            f"  Current={report['T_current_us']:.2f} us -> Canonical Stage Floor={report['T_canonical_stage_us']:.2f} us "
            f"({report['potential_speedup_x']:.2f}x potential, Abs Floor={report['T_abs_floor_us']:.2f} us)"
        )
    print("-" * 100)
    for p in report["prescriptions"]:
        loss_tag = "lossless" if p["lossless"] else "approx"
        print(
            f"  #{p['rank']} [{p['category']}] (-{p['saved_us']:.1f} us, {p['share_of_headroom_pct']:.1f}%, {loss_tag})\n"
            f"     Target : {p['target']}\n"
            f"     Action : {p['action']}"
        )
    bs = report.get("backward_summary")
    if isinstance(bs, dict):
        st_lbl = f" [{bs.get('status', 'ok').upper()}]" if bs.get("infeasible") else ""
        print("-" * 100)
        print(
            f"[Backward Summary]{st_lbl} kernels={bs.get('n_bwd_kernels', 0)} "
            f"({bs.get('n_bwd_dx_kernels', 0)} dX, {bs.get('n_bwd_dw_kernels', 0)} dW) | "
            f"Saved acts: {bs.get('saved_activations_store_all_mb', 0.0):.3f} -> "
            f"{bs.get('saved_activations_recompute_cheap_mb', 0.0):.3f} MB "
            f"(saved {bs.get('activation_memory_saved_mb', 0.0):.3f} MB, "
            f"remat {bs.get('recompute_extra_gflop', 0.0):.4f} GFLOP)\n"
            f"  dW share={bs.get('dw_work_share', 0.0) * 100:.1f}% | "
            f"Bwd serial={bs.get('t_bwd_fused_serial_us', 0.0):.2f} us -> "
            f"overlapped={bs.get('t_bwd_fused_overlapped_us', 0.0):.2f} us"
        )


def _resolve_gpu_arg(gpu: GPU | str | None) -> GPU:
    if isinstance(gpu, GPU):
        return gpu
    if gpu is not None and gpu.strip().lower() != "auto":
        try:
            device, count = parse_device_spec(gpu)
        except (KeyError, FileNotFoundError) as exc:
            raise ValueError(f"Unknown GPU preset or profile path: {gpu!r}") from exc
        if count != 1:
            raise ValueError("advisor requires a single device")
        return device

    backend: str = ""
    name: str = ""
    try:
        if torch.cuda.is_available():
            backend = "cuda"
            name = torch.cuda.get_device_name(0).lower()
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            from proofline.hardware.measure_machine import _detect_apple_silicon_chip

            backend = "mps"
            name = _detect_apple_silicon_chip().lower()
    except (RuntimeError, OSError, AssertionError):
        # Auto-detection is optional on hosts without working runtime drivers.
        backend = ""
    for pattern, preset in current_policy().detect.get(backend, ()):
        if pattern == "*" or all(token in name for token in pattern.lower().split()):
            return GPU_PRESETS[preset]
    return default_gpu()


def diagnose(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | str | None = "auto",
    *,
    dtype: Any = None,
    phase: str = "fwd",
    quiet: bool = False,
) -> dict[str, Any]:
    """One-call zero-GPU diagnosis combining roofline bounds, 5-wall microarch check, and top graph advice."""
    from proofline.hardware.microarch import microarch_report

    device = _resolve_gpu_arg(gpu)
    dtype = settings("analysis")["dtype"] if dtype is None else dtype
    raw_dag: ComputeDAG = dag_from_torch_module(model, example_input, dtype=dtype, gpu=device)
    m_rep: dict[str, Any] = report_from_dag(raw_dag, device, dtype=dtype)
    if not m_rep["ok"]:
        out_err = {"ok": False, "error": m_rep["error"], "device": device.name, "roofline": m_rep}
        if not quiet:
            print(f"[Proofline Diagnose] FAILED on {model.__class__.__name__}: {m_rep['error']}")
        return out_err

    u_phase: str = Phase.parse(phase).value
    u_rep = microarch_report(raw_dag, gpu=device, dtype=str(dtype), phase=u_phase)
    adv_rep: dict[str, Any] = _advise_trace(
        raw_dag,
        m_rep,
        model,
        example_input,
        device,
        dtype,
        True,
        False,
        False,
        None,
    )

    summary = {
        "ok": True,
        "model": model.__class__.__name__,
        "device": device.name,
        "dtype": m_rep["dtype"],
        "T_stage_fwd_us": round(float(m_rep["T_stage_fwd_us"]), 3),
        "T_stage_train_us": round(float(m_rep["T_stage_train_us"]), 3),
        "T_eager_us": round(float(m_rep["T_eager_us"]), 3),
        "T_microarch_floor_us": round(float(u_rep["T_microarch_floor_us"]), 3),
        "binding": m_rep["binding"],
        "dominant_wall": u_rep["dominant_wall"],
        "wave_efficiency": round(float(u_rep["wave_efficiency"]), 4),
        "fits_in_vram": bool(u_rep["fits_in_vram"]),
        "required_mem_GiB": round(float(u_rep["required_mem_gb"]), 3),
        "usable_vram_GiB": round(float(u_rep["usable_vram_gb"]), 3),
        "top_prescriptions": adv_rep["prescriptions"][:5],
        "roofline": m_rep,
        "microarch": u_rep,
        "advice": adv_rep,
    }
    if not quiet:
        print(
            f"[Proofline Diagnose] {summary['model']} on {device.name} ({summary['dtype']})\n"
            f"  Roofline : T_fwd={summary['T_stage_fwd_us']:.2f} us | T_train={summary['T_stage_train_us']:.2f} us | "
            f"T_eager={summary['T_eager_us']:.2f} us | binding={summary['binding']}\n"
            f"  Microarch: T_uArch={summary['T_microarch_floor_us']:.2f} us | wall={summary['dominant_wall']} | "
            f"WaveEff={summary['wave_efficiency'] * 100:.1f}% | VRAM={summary['required_mem_GiB']:.3f}/{summary['usable_vram_GiB']:.2f} GiB "
            f"({'fit' if summary['fits_in_vram'] else 'OVERFLOW'})"
        )
        for p in summary["top_prescriptions"][:3]:
            print(f"  #{p['rank']} [{p['category']}] (-{p['saved_us']:.1f} us): {p['action']}")
    return summary
