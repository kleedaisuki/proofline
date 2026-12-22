"""
fusion_blueprint -- Zero-GPU Roofline-guided Kernel Fusion Partitioner & Blueprint Generator.

Synthesizes heuristic multi-kernel GPU execution blueprints from traceable PyTorch `nn.Module`
graphs on zero-VRAM `meta` tensors, combining:
  1. Convex Quotients & Tile-Graph Min-Cut Partitioning (Welder, OSDI 2023): guarantees an
     acyclic contracted kernel DAG and prefers cuts at small intermediate tensors (e.g. coarse
     downsampled tensors that fit within single-tensor L2 capacity estimates).
  2. 2D SRAM Halo-Tiled Stencil & Recurrent Loop Fusion (PolyMage ASPLOS 2015, ConvFusion,
     DeFiNES arXiv:2212.05344): computes DAG longest-path receptive-field halo expansion
     (accounting for stride and dilation) vs. per-SM SMEM opt-in limits and register pressure.
  3. Online-Softmax FlashAttention & FlashDecoding Synthesis (Dao et al., FlashAttention-2/3):
     detects unfused `Q @ K^T -> (scale/mask/bias/softcap) -> Softmax(dim=-1) -> @ V` subgraphs
     and native SDPA ops, solves `(B_r, B_c)` SRAM tiles, Split-KV wave balancing with explicit
     LSE reduction kernels for inference decode (`N_q within the configured decode threshold`), and GQA head-group K/V reuse.
  4. Inference-Time Local Recomputation (Checkmate, MLSys 2020) & Pure Eval-Invariant Subgraph
     Hoisting (`Cached 2D FFT` / static filter transforms under `eval, no_grad`).
  5. PipeLink-style SM Resource Contracts (arXiv:2610.37200) + Sanitized Mermaid Flowchart +
     D2K-Bench L1/L2/L3 Coding-Agent Prompt Spec (arXiv:2610.03226).

Note: Kernel fusion schedules and register/occupancy estimates are analytical heuristics
distinct from Proofline's Z3/Lean 4 idealized-model lower-bound certificates.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch.nn as nn

from proofline.compiler.fusion.contracts import KernelContract as KernelContract
from proofline.compiler.fusion.contracts import (
    _ensure_all_finite,
    _sanitize_mermaid_label,
    _validate_device_and_params,
)
from proofline.compiler.fusion.contracts import _max_warps_per_sm as _max_warps_per_sm
from proofline.compiler.fusion.cost import aggregate_cost
from proofline.compiler.fusion.cuts import connect_forward
from proofline.compiler.fusion.forward import emit_forward
from proofline.compiler.fusion.partition import partition_graph
from proofline.compiler.fusion.passes import (
    Boundary,
    ForwardPlan,
    ForwardProblem,
    Partition,
    StepCost,
)
from proofline.compiler.fusion.policy import partition_policy
from proofline.compiler.fusion.render import render_plan
from proofline.compiler.fusion.roles import _node_role
from proofline.compiler.fusion.verification import (
    _verify_joint_graph_acyclic as _verify_joint_graph_acyclic,
)
from proofline.config import effective_settings
from proofline.graph.autodiff_bounds import (
    ComputeDAG,
    dag_from_torch_module,
)
from proofline.hardware.devices import GPU, parse_device_spec


def plan_fusion_blueprint(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | str | None = None,
    *,
    dtype: str | None = None,
    eval_mode: bool = True,
    max_regs_per_thread: int | None = None,
    max_halo_overhead_pct: float | None = None,
    max_halo_radius: int | None = None,
    include_backward: bool = False,
    recompute_policy: str = "auto",
    memory_budget_mb: float | None = None,
    emit_tensorlean: bool = False,
    input_requires_grad: bool | Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Generate a zero-GPU Roofline-guided Multi-Kernel Fusion Blueprint (Mermaid + SM Contracts + D2K Prompt).

    Handles:
      - Unfused & native Attention -> Online-Softmax FlashAttention / FlashDecoding (Split-KV + LSE Reduce + GQA)
      - 2D Spatial Stencil & Weight-Shared Recurrent Chains -> SRAM 2D-Tile + Longest-Path Halo + Register Guard
      - Global Barriers (2D FFT / Pool / Spatial Reduction / Norm) + Acyclic Min-Cut Edges +
        Consumer-Fused Upsampling (`Bilinear Up` pulled into downstream kernel)
      - Pure deterministic eval-mode static weight subgraphs -> `eval_cached_subgraphs` (with per-step read accounting)
      - Inference-time local `on-the-fly` recomputation
      - Optional Joint Forward + Backward Blueprint & Checkmate Rematerialization Planning (`include_backward=True`)
    """
    if gpu is None or dtype is None or max_regs_per_thread is None:
        defaults: Mapping[str, Any] = effective_settings("blueprint")
        if gpu is None:
            gpu = defaults["gpu"]
        if dtype is None:
            dtype = defaults["dtype"]
        if max_regs_per_thread is None:
            max_regs_per_thread = defaults["max_regs"]
    if max_halo_overhead_pct is None:
        max_halo_overhead_pct = partition_policy().max_halo_overhead_pct
    device: GPU
    if isinstance(gpu, str):
        try:
            device, _ = parse_device_spec(gpu)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
    elif isinstance(gpu, GPU):
        device = gpu
    else:
        raise ValueError(f"gpu must be a GPU preset name, GPU instance, or None; got {type(gpu).__name__}")

    if not isinstance(eval_mode, bool):
        raise ValueError(f"eval_mode must be a bool, got {eval_mode!r}")
    if not isinstance(include_backward, bool):
        raise ValueError(f"include_backward must be a bool, got {include_backward!r}")
    if not isinstance(recompute_policy, str) or recompute_policy not in ("auto", "store_all", "recompute_cheap"):
        raise ValueError(
            f"recompute_policy must be one of ('auto', 'store_all', 'recompute_cheap'), got {recompute_policy!r}"
        )
    if memory_budget_mb is not None:
        if (
            isinstance(memory_budget_mb, bool)
            or not isinstance(memory_budget_mb, (int, float))
            or not math.isfinite(float(memory_budget_mb))
            or float(memory_budget_mb) <= 0.0
        ):
            raise ValueError(f"memory_budget_mb must be a finite number > 0 or None, got {memory_budget_mb!r}")
    if not isinstance(emit_tensorlean, bool):
        raise ValueError(f"emit_tensorlean must be a bool, got {emit_tensorlean!r}")
    if input_requires_grad is not None:
        if isinstance(input_requires_grad, (tuple, list)):
            if not all(isinstance(v, bool) for v in input_requires_grad):
                raise ValueError(f"input_requires_grad sequence elements must be bool, got {input_requires_grad!r}")
        elif not isinstance(input_requires_grad, bool):
            raise ValueError(f"input_requires_grad must be a bool, sequence of bool, or None; got {input_requires_grad!r}")

    b_elem, f_tc, f_alu, _f_sfu, bw, tau_g, _tau_e, l2_b, _smem_kb = _validate_device_and_params(
        device, dtype, max_regs_per_thread, max_halo_overhead_pct, max_halo_radius
    )

    if include_backward:
        phase = "train_fwd_bwd" if (not eval_mode) else "eval_mode_fwd_bwd"
    else:
        phase = "forward_eval" if eval_mode else "forward_train"

    resolved_in_rg: bool | Sequence[bool] = (
        (True if include_backward else (not eval_mode)) if input_requires_grad is None else input_requires_grad
    )
    dag: ComputeDAG = dag_from_torch_module(
        model,
        example_input,
        dtype=dtype,
        gpu=device,
        input_requires_grad=resolved_in_rg,
        eval_mode=bool(eval_mode),
        enable_grad=(True if include_backward else None),
    )

    # Abort cleanly on any trace error — never return partial kernels or fake speedups!
    trace_err = dag.notes.get("trace_error")
    if trace_err:
        err_str = str(trace_err)
        safe_err = _sanitize_mermaid_label(err_str[:160])
        mermaid_err = f'flowchart LR\n    ERR["Trace Error: {safe_err}"]'
        d2k_err = (
            "### L1: Trace Failed (Blueprint Aborted)\n"
            f"- Model: `{dag.name}` on `{device.name}` (`{dtype}`, eval_mode={bool(eval_mode)})\n"
            "- Status: `trace_error` — partitioning aborted; no kernel contracts or speedup estimates emitted.\n"
            f"- Error: `{err_str}`\n\n"
            "### L2: Kernel Partition & SM Resource Contracts\n"
            "- None (resolve the tracing error above before synthesizing kernels).\n\n"
            "### L3: Low-Level Guardrails & Verification Gate\n"
            "- Fix input shapes, dtypes, or unsupported ops so meta/FakeTensor tracing succeeds.\n"
        )
        err_bp = _ensure_all_finite(
            {
                "status": "trace_error",
                "phase": phase,
                "model": dag.name,
                "device": device.name,
                "dtype": dtype,
                "eval_mode": bool(eval_mode),
                "n_ops_unfused": 0,
                "n_kernels_fused": 0,
                "n_flash_attention_kernels": 0,
                "n_sram_2d_tile_kernels": 0,
                "n_l2_resident_cut_edges": 0,
                "HBM_unfused_MB": 0.0,
                "HBM_fused_MB": 0.0,
                "HBM_reduction_x": 0.0,
                "T_unfused_est_us": 0.0,
                "T_fused_est_us": 0.0,
                "est_speedup_x": 0.0,
                "eval_cached_subgraphs": [],
                "warnings": [f"Trace error: {err_str}"],
                "trace_error": err_str,
                "kernels": [],
                "cut_edges": [],
                "backward_kernels": [],
                "bwd_cut_edges": [],
                "saved_activations": [],
                "training_step_summary": None,
                "mermaid": mermaid_err,
                "d2k_agent_prompt": d2k_err,
                "tensorlean_spec": None,
            }
        )
        if emit_tensorlean:
            from proofline.evidence.ptx_verify import emit_tensorlean_spec

            err_bp["tensorlean_spec"] = emit_tensorlean_spec(err_bp)
        return err_bp

    nodes = list(dag.nodes)
    by_id = {n.id: n for n in nodes}
    roles: dict[int, tuple[str, int]] = {n.id: _node_role(n) for n in nodes}
    output_node_ids: set[int] = set(dag.notes.get("output_node_ids") or ())
    mutated_external_node_ids: set[int] = set(dag.notes.get("mutated_external_node_ids") or ())
    warnings_list: list[str] = list(dag.notes.get("warnings") or ())

    problem: ForwardProblem = ForwardProblem(
        model=model,
        dag=dag,
        nodes=nodes,
        by_id=by_id,
        roles=roles,
        output_node_ids=output_node_ids,
        mutated_external_node_ids=mutated_external_node_ids,
        warnings_list=warnings_list,
        eval_mode=eval_mode,
        include_backward=include_backward,
        device=device,
        dtype=dtype,
        b_elem=b_elem,
        f_tc=f_tc,
        f_alu=f_alu,
        bw=bw,
        tau_g=tau_g,
        l2_b=l2_b,
        max_regs_per_thread=max_regs_per_thread,
        max_halo_radius=max_halo_radius,
        max_halo_overhead_pct=max_halo_overhead_pct,
        memory_budget_mb=memory_budget_mb,
        recompute_policy=recompute_policy,
        phase=phase,
        emit_tensorlean=emit_tensorlean,
    )
    partition: Partition = partition_graph(problem)
    forward: ForwardPlan = emit_forward(problem, partition)
    boundary: Boundary = connect_forward(problem, partition, forward)
    cost: StepCost = aggregate_cost(problem, partition, forward, boundary)
    return render_plan(problem, forward, boundary, cost)
