"""Fusion planning: cost."""

from __future__ import annotations

from typing import Any

from proofline.compiler.fusion.backward import synthesize_backward
from proofline.compiler.fusion.contracts import _fmt_mb
from proofline.compiler.fusion.passes import (
    BackwardProblem,
    Boundary,
    ForwardPlan,
    ForwardProblem,
    Partition,
    StepCost,
)
from proofline.hardware.arch_specs import get_arch_capability


def aggregate_cost(
    problem: ForwardProblem,
    partition: Partition,
    forward: ForwardPlan,
    boundary: Boundary,
) -> StepCost:

    backward_kernels: list[dict[str, Any]] = []
    bwd_cut_edges: list[dict[str, Any]] = []
    saved_activations: list[dict[str, Any]] = []
    training_step_summary: dict[str, Any] | None = None

    if problem.include_backward:
        backward_problem: BackwardProblem = BackwardProblem(
            contracts=forward.contracts,
            fwd_meta_list=forward.fwd_meta_list,
            by_id=problem.by_id,
            roles=problem.roles,
            eval_inv_ids=partition.eval_inv_ids,
            spatial=partition.spatial,
            node_to_out_kidx=forward.node_to_out_kidx,
            cut_edges=boundary.cut_edges,
            device=problem.device,
            b_elem=problem.b_elem,
            dtype=problem.dtype,
            recompute_policy=problem.recompute_policy,
            memory_budget_mb=problem.memory_budget_mb,
            max_regs_per_thread=int(problem.max_regs_per_thread),
            output_node_ids=problem.output_node_ids,
            diff_output_node_ids=problem.dag.notes.get("diff_output_node_ids"),
            input_grad_policy=str(problem.dag.notes.get("input_grad_policy", "all_float_inputs")),
        )
        backward_kernels, bwd_cut_edges, saved_activations, training_step_summary = synthesize_backward(
            backward_problem
        )

    # Count forward totals after saved activation writes are materialized by the backward passes.
    raw_hoisted_hbm_b: float = sum(float(problem.by_id[i].Q_fwd) for i in partition.eval_inv_ids)
    tot_hbm_before: float = sum(c.hbm_bytes_unfused for c in forward.contracts) + raw_hoisted_hbm_b
    tot_hbm_after: float = sum(c.hbm_bytes_fused for c in forward.contracts)
    tot_t_before: float = sum(c.T_unfused_us for c in forward.contracts)
    tot_t_after: float = sum(c.T_fused_us for c in forward.contracts)

    joint_acyclic_ok = (
        True
        if training_step_summary is None
        else bool(training_step_summary.get("all_kernels_acyclic", True))
    )
    any_infeasible = (
        (not joint_acyclic_ok)
        or any(c.infeasible for c in forward.contracts)
        or any(bool(bk["infeasible"]) for bk in backward_kernels)
    )
    if len(forward.contracts) == 0 or tot_hbm_after <= 0.0:
        hbm_red_x = 0.0
    else:
        hbm_red_x = round(tot_hbm_before / tot_hbm_after, 2)

    if any_infeasible or len(forward.contracts) == 0 or tot_t_after <= 0.0:
        est_speedup_x = 0.0
    else:
        est_speedup_x = round(tot_t_before / tot_t_after, 2)

    for kc in forward.contracts:
        if kc.infeasible:
            problem.warnings_list.append(
                f"{kc.kernel_id} ({kc.title}) is infeasible: est SMEM {kc.est_smem_kb:.1f}/{kc.smem_limit_kb:.1f} KB, "
                f"est regs {kc.est_regs_per_thread}/{get_arch_capability(problem.device).max_regs_per_thread_hw} (0.0% occupancy)."
            )
        elif kc.est_regs_per_thread > int(problem.max_regs_per_thread):
            problem.warnings_list.append(
                f"{kc.kernel_id} ({kc.title}) exceeds max_regs_per_thread={problem.max_regs_per_thread} (est {kc.est_regs_per_thread} regs/thread)."
            )
    for bk in backward_kernels:
        if bk["infeasible"]:
            problem.warnings_list.append(
                f"{bk['kernel_id']} ({bk['title']}) is infeasible: est SMEM {bk['est_smem_kb']:.1f}/{bk['smem_limit_kb']:.1f} KB, "
                f"est regs {bk['est_regs_per_thread']}/{get_arch_capability(problem.device).max_regs_per_thread_hw} (0.0% occupancy)."
            )
        elif int(bk["est_regs_per_thread"]) > int(problem.max_regs_per_thread):
            problem.warnings_list.append(
                f"{bk['kernel_id']} ({bk['title']}) exceeds max_regs_per_thread={problem.max_regs_per_thread} (est {bk['est_regs_per_thread']} regs/thread)."
            )
    if training_step_summary is not None and training_step_summary.get("memory_budget_exceeded"):
        mb_val = float(training_step_summary["memory_budget_mb"])
        mb_fmt = f"{mb_val:.3f}" if mb_val >= 1e-3 else f"{mb_val:g}"
        planned_b_warn = sum(
            int(sa["bytes"]) for sa in saved_activations if sa["decision"] != "recompute_in_bwd"
        )
        planned_mb_warn = float(training_step_summary["saved_activations_planned_mb"])
        planned_fmt = (
            f"{planned_mb_warn:.3f} MB" if planned_mb_warn >= 1e-3 else _fmt_mb(float(planned_b_warn))
        )
        tail_msg = (
            "even after demoting recomputable tensors."
            if problem.recompute_policy == "auto"
            else f"under recompute_policy={problem.recompute_policy!r} (budget-driven demotion applies only under recompute_policy='auto')."
        )
        problem.warnings_list.append(
            f"Saved-activation memory ({planned_fmt}) exceeds memory_budget_mb={mb_fmt} MB {tail_msg}"
        )

    status = "infeasible" if any_infeasible else "ok"

    return StepCost(
        any_infeasible=any_infeasible,
        backward_kernels=backward_kernels,
        bwd_cut_edges=bwd_cut_edges,
        est_speedup_x=est_speedup_x,
        hbm_red_x=hbm_red_x,
        saved_activations=saved_activations,
        status=status,
        tot_hbm_after=tot_hbm_after,
        tot_hbm_before=tot_hbm_before,
        tot_t_after=tot_t_after,
        tot_t_before=tot_t_before,
        training_step_summary=training_step_summary,
    )
