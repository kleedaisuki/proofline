"""Fusion planning: timing."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from proofline._native import fusion
from proofline.compiler.fusion.passes import (
    BackwardProblem,
    ForwardTotals,
    Gradients,
    Resources,
    Retention,
)
from proofline.compiler.fusion.verification import _verify_joint_graph_acyclic

# Kernel duration (microseconds), TC/ALU/SFU operations, HBM bytes.
_Cost = tuple[float, float, float, float, float]


def _paired_schedule(
    gradients: Gradients, resources: Resources, acyclic: bool
) -> tuple[fusion.Timing, fusion.Timing]:
    ids: dict[str, int] = {}
    jobs: list[tuple[_Cost, _Cost, bool]] = []
    kernel: dict[str, Any]
    for kernel in gradients.bwd_kernels:
        key: str = kernel["kernel_id"]
        ids[key] = len(jobs)
        raw: dict[str, float] = gradients.bwd_raw_work.get(key, {})
        candidate: _Cost = (
            raw.get("t_fused_us", kernel["T_fused_us"]),
            raw.get("w_tc", 0.0),
            raw.get("w_alu", 0.0),
            raw.get("w_sfu", 0.0),
            raw.get("hbm_fused", kernel["hbm_bytes_fused"]),
        )
        baseline: _Cost = (
            raw.get("t_unfused_us", kernel["T_unfused_us"]),
            raw.get("w_tc_unfused", candidate[1]),
            raw.get("w_alu_unfused", candidate[2]),
            raw.get("w_sfu_unfused", candidate[3]),
            raw.get("hbm_unfused", kernel["hbm_bytes_unfused"]),
        )
        jobs.append((baseline, candidate, kernel["critical_path"]))
    # Invalid plans still carry resource diagnostics. Their speedup is always zero.
    edges: list[tuple[int, int]] = (
        [(ids[edge["src_kernel"]], ids[edge["dst_kernel"]]) for edge in gradients.bwd_cut_edges]
        if acyclic
        else []
    )
    rates: tuple[float, ...] = tuple(
        rate / 1e6 for rate in (resources.f_tc, resources.f_alu, resources.f_sfu, resources.bw)
    )
    return fusion.timeline(jobs, edges, rates)


def summarize_training(
    problem: BackwardProblem,
    resources: Resources,
    retention: Retention,
    totals: ForwardTotals,
    gradients: Gradients,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:

    # Strip private helper fields from saved_activations
    saved_activations: list[dict[str, Any]] = [
        {
            "tensor_id": e["tensor_id"],
            "producer_kernel": e["producer_kernel"],
            "consumer_bwd_kernels": e["consumer_bwd_kernels"],
            "shape": e["shape"],
            "bytes": int(e["bytes"]),
            "decision": e["decision"],
            "hbm_saved_vs_store_all_bytes": int(e["hbm_saved_vs_store_all_bytes"]),
            "extra_recompute_gflop": float(e["extra_recompute_gflop"]),
            "reason": e["reason"],
        }
        for e in retention.planned_entries
    ]

    # Step 7: Strict joint graph validation & Kahn acyclicity check over full Fwd+Bwd graph
    fwd_dicts = [asdict(c) for c in problem.contracts]
    all_acyclic = _verify_joint_graph_acyclic(
        fwd_dicts, gradients.bwd_kernels, problem.cut_edges, saved_activations, gradients.bwd_cut_edges
    )

    baseline: fusion.Timing
    candidate: fusion.Timing
    baseline, candidate = _paired_schedule(gradients, resources, all_acyclic)
    bwd_hbm_unfused_b: float = baseline.traffic
    bwd_hbm_fused_b: float = candidate.traffic
    tot_step_hbm_u = totals.tot_hbm_before + bwd_hbm_unfused_b
    tot_step_hbm_f = totals.tot_hbm_after + bwd_hbm_fused_b
    tot_hbm_red_x = (
        round(tot_step_hbm_u / tot_step_hbm_f, 2)
        if (len(problem.contracts) > 0 and tot_step_hbm_f > 0.0)
        else 0.0
    )

    store_all_bytes = float(sum(sa["bytes"] for sa in saved_activations))
    planned_act_bytes = float(
        sum(sa["bytes"] for sa in saved_activations if sa["decision"] != "recompute_in_bwd")
    )
    act_saved_bytes = max(0.0, store_all_bytes - planned_act_bytes)
    recompute_extra_gf = float(sum(float(sa["extra_recompute_gflop"]) for sa in saved_activations))

    t_bwd_dx_crit_us: float = candidate.serialized
    t_bwd_dw_par_us: float = candidate.parallel
    t_bwd_serial_us: float = candidate.serialized + candidate.parallel
    n_bwd_dx: int = sum(1 for bk in gradients.bwd_kernels if bk["critical_path"])
    n_bwd_dw: int = sum(1 for bk in gradients.bwd_kernels if bk["bwd_role"] == "dw")
    t_bwd_overlapped_us: float = candidate.makespan if n_bwd_dw else t_bwd_serial_us
    t_bwd_unfused_us: float = baseline.makespan if n_bwd_dw else baseline.serialized + baseline.parallel
    t_step_unfused_us = totals.tot_t_before + t_bwd_unfused_us
    t_step_fused_us = totals.tot_t_after + t_bwd_overlapped_us
    any_infeas = (
        (not all_acyclic)
        or any(c.infeasible for c in problem.contracts)
        or any(bool(bk["infeasible"]) for bk in gradients.bwd_kernels)
    )
    if any_infeas or len(problem.contracts) == 0 or t_step_fused_us <= 0.0:
        est_step_speedup_x = 0.0
    else:
        est_step_speedup_x = round(t_step_unfused_us / t_step_fused_us, 2)

    training_step_summary: dict[str, Any] = {
        "fwd_hbm_unfused_mb": round(totals.tot_hbm_before / 1e6, 3),
        "fwd_hbm_fused_mb": round(totals.tot_hbm_after / 1e6, 3),
        "bwd_hbm_unfused_mb": round(bwd_hbm_unfused_b / 1e6, 3),
        "bwd_hbm_fused_mb": round(bwd_hbm_fused_b / 1e6, 3),
        "total_hbm_unfused_mb": round(tot_step_hbm_u / 1e6, 3),
        "total_hbm_fused_mb": round(tot_step_hbm_f / 1e6, 3),
        "total_hbm_reduction_x": tot_hbm_red_x,
        "saved_activations_store_all_mb": round(store_all_bytes / 1e6, 4),
        "saved_activations_planned_mb": round(planned_act_bytes / 1e6, 4),
        "activation_memory_saved_mb": round(act_saved_bytes / 1e6, 4),
        "recompute_extra_gflop": round(recompute_extra_gf, 4),
        "memory_budget_mb": float(problem.memory_budget_mb) if problem.memory_budget_mb is not None else None,
        "memory_budget_exceeded": bool(retention.memory_budget_exceeded),
        "t_fwd_fused_us": round(totals.tot_t_after, 2),
        "t_bwd_dx_critical_us": round(t_bwd_dx_crit_us, 2),
        "t_bwd_dw_parallel_us": round(t_bwd_dw_par_us, 2),
        "t_bwd_fused_serial_us": round(t_bwd_serial_us, 2),
        "t_bwd_fused_overlapped_us": round(t_bwd_overlapped_us, 2),
        "t_step_unfused_us": round(t_step_unfused_us, 2),
        "t_step_fused_us": round(t_step_fused_us, 2),
        "est_step_speedup_x": est_step_speedup_x,
        "n_fwd_kernels": len(problem.contracts),
        "n_bwd_kernels": len(gradients.bwd_kernels),
        "n_bwd_dx_kernels": n_bwd_dx,
        "n_bwd_dw_kernels": n_bwd_dw,
        "all_kernels_acyclic": bool(all_acyclic),
        "input_grad_policy": str(problem.input_grad_policy),
    }
    return gradients.bwd_kernels, gradients.bwd_cut_edges, saved_activations, training_step_summary
