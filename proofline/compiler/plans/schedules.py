"""Select unique kernel signatures and bind candidate schedules back to graph instances."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import Any

from torch import nn

from proofline._native import schedule_signatures as signatures
from proofline._native import selection
from proofline.compiler.plans.comparison import (
    CapturedBlueprint,
    capture_blueprint,
    no_blueprint,
)
from proofline.compiler.plans.policy import VALID_DEPTHS, Search, current_policy
from proofline.graph.autodiff_bounds import ComputeDAG
from proofline.graph.ir import OpNode
from proofline.hardware.devices import GPU
from proofline.scheduling.non_gemm_solvers import (
    solve_attention_schedule,
    solve_fused_reduction_schedule,
)
from proofline.scheduling.schedule_solver import solve_gemm_schedule

_DEPTH_RANK = {d: i for i, d in enumerate(VALID_DEPTHS)}


@contextlib.contextmanager
def _aligned_eval_mode(model: nn.Module, eval_mode: bool) -> Generator[None, None, None]:
    """Temporarily set uniform eval/train mode and restore EVERY submodule's `.training` flag non-recursively (handles shared modules!)."""
    orig_modes = [(subm, bool(subm.training)) for subm in model.modules()]
    try:
        model.train(not eval_mode)
        yield
    finally:
        # Assign `.training` directly per unique module so shared submodules (e.g. frozen BN) are never overwritten by another parent!
        for subm, orig_tr in orig_modes:
            subm.training = orig_tr


@dataclass(frozen=True)
class Schedules:
    work: selection.GraphWork
    blueprint: CapturedBlueprint
    gemm_coverage_info: dict[str, Any] | None
    kernel_schedules: list[dict[str, Any]]
    non_gemm_schedules: dict[str, Any] | None
    schedule_assignments: list[dict[str, Any]]


def _target(node: OpNode) -> str:
    return f"{node.name}(id={node.id})"


def _with_instances(schedule: dict[str, Any], instances: list[int]) -> dict[str, Any]:
    schedule.update(node_id=instances[0], instance_node_ids=instances, instance_count=len(instances))
    return schedule


def _skipped_conv(node: OpNode) -> dict[str, Any]:
    attrs: dict[str, Any] = node.attrs
    missing: list[str] = [
        key
        for key in ("batch", "h_out", "w_out", "c_out", "c_in")
        if not isinstance(attrs.get(key), int) or isinstance(attrs.get(key), bool)
    ]
    missing.extend(
        key
        for key in ("groups", "kh", "kw", "stride", "padding", "is_depthwise", "transposed")
        if attrs.get(key) is None
    )
    return {
        "node_id": node.id,
        "op": node.name,
        "groups": attrs.get("groups"),
        "kernel_size": [attrs.get("kh"), attrs.get("kw")],
        "stride": attrs.get("stride"),
        "padding": attrs.get("padding"),
        "is_depthwise": attrs.get("is_depthwise"),
        "transposed": attrs.get("transposed"),
        "missing_metadata": missing,
        "reason": (
            f"Incomplete conv metadata (missing: {', '.join(missing)})."
            if missing
            else "Strided/padded, grouped/depthwise, transposed, or spatial k>1 conv is not modeled as direct 1x1 dense GEMM."
        ),
    }


def plan_schedules(
    model: nn.Module,
    example_input: Any,
    raw_dag: ComputeDAG,
    device: GPU,
    *,
    dtype: str,
    eff_eval_mode: bool,
    include_backward: bool,
    max_regs_per_thread: int,
    memory_budget_mb: float | None,
    recompute_policy: str,
    top_k: int,
    d_rank: int,
    plan_fusion_blueprint: Callable[..., dict[str, Any]],
) -> Schedules:
    search: Search = current_policy().search
    # 2. Kernel layer: fusion blueprint + competitive dense-GEMM / exact 1x1-Conv schedule solver
    kernel_schedules: list[dict[str, Any]] = []
    schedule_assignments: list[dict[str, Any]] = []
    bp_raw: dict[str, Any] | None = None

    work: signatures.WorkLedger
    batch: signatures.Batch
    collect: bool = d_rank >= _DEPTH_RANK["kernel"]
    work, batch = signatures.prepare(
        raw_dag.nodes, collect, search.gemm_signatures, search.attention_signatures, search.reduction_signatures
    )
    invalid: set[int] = set(work.invalid)
    required: set[int] = set(work.required)
    state: selection.GraphWork = selection.GraphWork.NONZERO if required else selection.GraphWork.EMPTY
    if invalid:
        state = selection.GraphWork.INVALID
    blueprint: CapturedBlueprint
    if collect:
        with _aligned_eval_mode(model, eff_eval_mode):
            bp_raw = plan_fusion_blueprint(
                model,
                example_input,
                gpu=device,
                dtype=dtype,
                eval_mode=eff_eval_mode,
                include_backward=include_backward,
                recompute_policy=recompute_policy,
                memory_budget_mb=memory_budget_mb,
                max_regs_per_thread=max_regs_per_thread,
            )
        blueprint = capture_blueprint(
            bp_raw,
            backward=include_backward,
            evaluation=eff_eval_mode,
            required=required,
            universe=set(work.all),
            invalid=invalid,
        )

        # K prepares the complete batch and owns eligibility and membership.
        # The host resolves target-specific solver policies for each signature.
        nodes: dict[int, OpNode] = {node.id: node for node in raw_dag.nodes}
        gemms: list[signatures.GemmJob] = batch.gemms
        dimensions: list[list[int]] = [job.dimensions for job in gemms]
        for job, dims in zip(gemms, dimensions, strict=True):
            batch_size, m, n, k = dims
            instances: list[int] = job.instances
            schedule: dict[str, Any] = solve_gemm_schedule(
                m,
                n,
                k,
                batch=batch_size,
                dtype=dtype,
                device=device,
                epilogue_ops=tuple(job.epilogue),
                top_k=top_k,
                target_name=_target(nodes[instances[0]]),
                max_regs_per_thread=max_regs_per_thread,
            )
            kernel_schedules.append(_with_instances(schedule, instances))

        best: list[dict[str, Any] | None] = [row.get("best_schedule") for row in kernel_schedules]
        for node_id, job_index in batch.assignments:
            selected: dict[str, Any] | None = best[job_index]
            schedule_assignments.append(
                {
                    "node_id": node_id,
                    "op": nodes[node_id].name,
                    "shape_signature": dimensions[job_index].copy(),
                    "feasible": selected is not None,
                    "best_schedule_kind": selected["schedule_kind"] if selected else None,
                    "est_effective_us": selected["est_effective_us"] if selected else None,
                    "split_k_workspace_mib": selected["split_k_workspace_mib"] if selected else None,
                }
            )
        coverage: signatures.Coverage = batch.coverage([s is not None for s in best])
        gemm_coverage_info = {
            "total_eligible_gemm_nodes": coverage.eligible,
            "attempted_unique_shapes": coverage.attempted_shapes,
            "feasible_unique_shapes": coverage.feasible_shapes,
            "attempted_unique_schedule_signatures": len(gemms),
            "feasible_unique_schedule_signatures": coverage.feasible_jobs,
            "unique_shapes_solved": coverage.feasible_shapes,
            "attempted_gemm_nodes": len(schedule_assignments),
            "assigned_gemm_nodes": coverage.feasible_instances,
            "feasible_assigned_gemm_nodes": coverage.feasible_instances,
            "invalid_w_fwd_nodes": coverage.invalid,
            "flops_coverage_pct": (round(coverage.work_percent, 1) if coverage.work_percent is not None else None),
            "skipped_non_gemm_convs": [_skipped_conv(nodes[op_id]) for op_id in batch.skipped_convolutions],
        }
        attn_schedules: list[dict[str, Any]] = []
        for attention in batch.attention:
            size, hq, hkv, nq, nkv, dqk, dv = attention.dimensions
            instances = attention.instances
            schedule = solve_attention_schedule(
                batch=size,
                num_q_heads=hq,
                num_kv_heads=hkv,
                q_len=nq,
                kv_len=nkv,
                head_dim=dqk,
                v_head_dim=dv,
                causal=attention.causal,
                dtype=dtype,
                # The trace holds dense Q/K/V with one execution dtype.
                kv_dtype=None,
                mla_kv_lora_rank=None,
                paged_kv_block_size=None,
                device=device,
                top_k=top_k,
                max_regs_per_thread=max_regs_per_thread,
                target_name=_target(nodes[instances[0]]),
            )
            attn_schedules.append(_with_instances(schedule, instances))
        red_schedules: list[dict[str, Any]] = []
        for reduction in batch.reductions:
            instances = reduction.instances
            schedule = solve_fused_reduction_schedule(
                num_rows=reduction.rows,
                hidden_dim=reduction.width,
                op_kind=reduction.kind,
                dtype=dtype,
                device=device,
                top_k=top_k,
                max_regs_per_thread=max_regs_per_thread,
                target_name=_target(nodes[instances[0]]),
            )
            red_schedules.append(_with_instances(schedule, instances))

        skipped: list[dict[str, Any]] = []
        for node_id, reason in batch.exclusions:
            node: OpNode = nodes[node_id]
            if reason == "sdpa_dropout_nonzero_or_invalid":
                reason += f"({node.attrs.get('dropout_p')!r})"
            skipped.append({"node_id": node.id, "op": node.name, "reason": reason})
        non_gemm_schedules: dict[str, Any] | None = {
            "attention": attn_schedules,
            "reduction": red_schedules,
            "skipped_non_gemm_ops": skipped,
        }
    else:
        blueprint = no_blueprint()
        gemm_coverage_info = None
        non_gemm_schedules = None

    return Schedules(
        work=state,
        blueprint=blueprint,
        gemm_coverage_info=gemm_coverage_info,
        kernel_schedules=kernel_schedules,
        non_gemm_schedules=non_gemm_schedules,
        schedule_assignments=schedule_assignments,
    )
