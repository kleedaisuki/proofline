"""
canonical -- Implementation-Invariant Optimal ComputeDAG Builder & FX Graph Optimizer.

Maps differently implemented but mathematically equivalent PyTorch models
(e.g. naive unfused Python loops with zero-initialized accumulators, redundant
in-loop subexpressions, split Q/K/V projections, or suboptimal `(X @ W1) @ W2`
parenthesization vs. hand-fused persistent kernels, hoisted invariants, merged
GEMMs, and optimal `X @ (W1 @ W2)` association) onto a single canonical
minimum-bound ComputeDAG `G*`:

  1. Symbolic Zero / One / Algebraic Identity Elimination (`0 + x -> x`, `0 * x -> 0`,
     `1 * x -> x`, `x - x -> 0`, `Linear/Conv(0, W) -> 0` or bias broadcast).
  2. View-Chain Canonicalization & Structural Hash-Consing CSE / LICM
     (collapses duplicate expressions across loop iterations even through fresh tensor views).
  3. Dead-Code Elimination (prunes ops unreachable from model outputs).
  4. Associative MatMul Tree Flattening + Optimal Matrix-Chain DP (`(AB)C <-> A(BC)`).
  5. Horizontal Shared-Input Linear / 1x1-Conv Sibling Fusion (`[X@W1, X@W2] -> X@[W1|W2]`).
  6. Pointwise/Residual Stage Fusion + Persistent-Kernel Invariant Model Lower Bound.

Also provides `optimize_fx_module(model, example_input)` to emit an executable,
numerically equivalent `torch.fx.GraphModule` realizing these graph optimizations.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode

from proofline.compiler.canonical_passes import (
    _canonicalize_assoc_matmul_trees,
    _canonicalize_eval_bn_folding,
    _canonicalize_manual_sdpa_patterns,
    _canonicalize_shared_input_projections,
    _prune_dead_nodes,
)
from proofline.compiler.fx_rewrites import optimize_fx_module as optimize_fx_module
from proofline.compiler.rewrite_policy import RewritePolicy, resolve_rewrite_policy
from proofline.compiler.value_numbering import _CanonicalTraceMeter
from proofline.config import settings
from proofline.graph import meter as torch_meter
from proofline.graph.autodiff_bounds import (
    ComputeDAG,
    OpNode,
    dag_from_torch_module,
    evaluate_dag_bounds,
)
from proofline.graph.custom_ops import (
    CustomModuleSpec,
    CustomOpSpec,
    bind_active_tracer,
    cast_module_for_meta,
    decompose_custom_refs_context,
    intercept_custom_ops,
    materialize_meta_inputs,
    meta_trace_guards,
)
from proofline.graph.meta_inputs import CapturedOperands
from proofline.graph.phase import Phase
from proofline.graph.stages import default_gpu
from proofline.graph.trace import (
    describe_trace,
    require_complete_dag,
    trace_assumptions,
    trace_warnings,
)
from proofline.hardware.devices import GPU, dtype_bytes
from proofline.hardware.formats import _dtype_key
from proofline.hardware.microarch import fuse_stage_dag


def trace_canonical_dag(
    model: nn.Module,
    example_input: Any,
    dtype: Any = None,
    gpu: GPU | None = None,
    input_requires_grad: bool = False,
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None = None,
    decompose_refs: bool = True,
    eval_mode: bool = True,
    *,
    rewrite_policy: str | None = None,
) -> tuple[ComputeDAG, dict[str, Any]]:
    """Trace an `nn.Module` and canonicalize it into its implementation-invariant optimal ComputeDAG `G*`."""
    g: GPU = gpu or default_gpu()
    policy: RewritePolicy = resolve_rewrite_policy(rewrite_policy)
    if dtype is None:
        dtype = settings("pipeline")["canonical_dtype"]
    target_dtype: torch.dtype = torch_meter._parse_dtype(dtype)
    b_elem: int = target_dtype.itemsize

    hbm_fast_bytes: float = max(float(g.sram_bytes), float(g.sm_sram_bytes))
    err: str | None = None
    out_val: Any = None
    for use_fake in (True, False):
        # Match the raw DAG's dispatch order. Captured tensors can enter through
        # globals, imports or hooks. A retry must discard the first value table.
        m_trace: nn.Module = cast_module_for_meta(model, target_dtype, training=not eval_mode)
        meter: _CanonicalTraceMeter = _CanonicalTraceMeter(
            sm_sram_bytes=hbm_fast_bytes, b_elem=b_elem, input_requires_grad=input_requires_grad, policy=policy
        )
        meter.register_params(m_trace)
        with (
            meta_trace_guards(target_dtype),
            decompose_custom_refs_context(decompose_refs),
            intercept_custom_ops(m_trace, custom_ops=custom_ops, custom_modules=custom_modules, enabled=True),
            FakeTensorMode(allow_non_fake_inputs=True) if use_fake else nullcontext(),
        ):
            pos_in, kw_in = materialize_meta_inputs(example_input, target_dtype)
            meter.register_model_inputs((pos_in, kw_in))
            with (
                bind_active_tracer(meter),
                meter,
                torch.no_grad(),
                nullcontext() if use_fake else CapturedOperands(target_dtype),
            ):
                try:
                    out_val = m_trace(*pos_in, **kw_in)
                except Exception as exc:
                    err = repr(exc)[:240]
                else:
                    err = None
                    break

    assumptions: dict[str, Any] = trace_assumptions(meter.dynamic_ops_used, meter.auto_inferred_ops)
    trace_notes: dict[str, Any] = {
        "rewrite_policy": policy.name,
        "dtype_key": _dtype_key(dtype),
        "trace_width": target_dtype.itemsize,
        "trace_error": err,
        "trace_assumptions": assumptions,
        "warnings": trace_warnings(assumptions, err),
        "n_view_ops": meter.n_views,
        "custom_ops_used": dict(meter.custom_ops_used),
        "auto_inferred_ops": dict(meter.auto_inferred_ops),
        "dynamic_ops_used": dict(meter.dynamic_ops_used),
    }
    dt_str: str = str(target_dtype).replace("torch.", "")
    if err is not None:
        # An absent output on an interrupted execution does not imply dead work.
        # Keep the prefix intact for diagnostics, outside the canonical pass pipeline.
        return ComputeDAG(model.__class__.__name__, meter.nodes, dt_str, notes=trace_notes), {}

    # Collect live output roots & deduplicated materialized output bytes.
    # Identity / pure metadata views of model inputs or parameters (`producer_nid is None` and `const_kind is None`)
    # require zero HBM write transfers.
    out_seen_vns: set[int] = set()
    out_bytes = 0.0
    live_leaf_nids: set[int] = set()
    for ot in torch_meter._iter_tensors(out_val):
        inf = meter._get_info(ot)
        if inf.producer_nid is not None:
            live_leaf_nids.add(inf.producer_nid)
            if inf.base_vn not in out_seen_vns and inf.const_kind is None:
                out_seen_vns.add(inf.base_vn)
                out_bytes += float(inf.nbytes)
        elif inf.const_kind is not None:
            # Synthesized constant output (e.g. `x - x -> 0`) materializes output tensor without reading inputs.
            out_bytes += float(torch_meter._tensor_nbytes(ot))

    for leaf in live_leaf_nids:
        meter.nodes[leaf].attrs["model_output"] = True
    live_nodes, dce_pruned = _prune_dead_nodes(meter.nodes, live_leaf_nids)

    # Recompute compulsory input & parameter bytes strictly across surviving live_nodes after DCE!
    surviving_dense_param_vns: set[int] = set()
    surviving_sparse_param_bytes: dict[int, int] = {}
    surviving_input_vns: set[int] = set()
    for ln in live_nodes:
        sp_pair: tuple[int, int] | None = ln.attrs.get("sparse_param_vn_bytes")
        sp_vn: int | None = None
        if sp_pair is not None:
            sp_vn, gathered_bytes = sp_pair
            p_cap: int = meter.param_bytes_by_vn.get(sp_vn, gathered_bytes)
            surviving_sparse_param_bytes[sp_vn] = min(
                p_cap, surviving_sparse_param_bytes.get(sp_vn, 0) + gathered_bytes
            )
        for bvn in ln.attrs.get("in_base_vns", ()):
            if bvn in meter.ext_inputs_bytes:
                surviving_input_vns.add(bvn)
            elif bvn in meter.param_bytes_by_vn and bvn != sp_vn:
                surviving_dense_param_vns.add(bvn)

    in_bytes = float(sum(meter.ext_inputs_bytes[vn] for vn in surviving_input_vns))
    live_param_bytes = float(
        sum(meter.param_bytes_by_vn[vn] for vn in surviving_dense_param_vns)
        + sum(nb for vn, nb in surviving_sparse_param_bytes.items() if vn not in surviving_dense_param_vns)
    )

    n_sdpa_collapsed: int = 0
    sdpa_saved_bytes: float = 0.0
    if "manual_sdpa" in policy.enabled:
        live_nodes, n_sdpa_collapsed, sdpa_saved_bytes = _canonicalize_manual_sdpa_patterns(
            live_nodes, g, b_elem
        )

    n_bn_folded: int = 0
    bn_saved_flops: float = 0.0
    if eval_mode and "eval_batch_norm" in policy.enabled:
        live_nodes, live_param_bytes, n_bn_folded, bn_saved_flops = _canonicalize_eval_bn_folding(
            live_nodes, live_param_bytes
        )

    nodes_merged, product_stats = _canonicalize_products(live_nodes, g, b_elem, policy)
    raw_canon_dag = ComputeDAG(
        name=model.__class__.__name__,
        nodes=nodes_merged,
        dtype=dt_str,
        param_bytes=live_param_bytes,
        input_bytes=in_bytes,
        output_bytes=out_bytes,
        notes={**trace_notes, "is_canonical": True},
    )

    # Pass C: Fuse pointwise/residual chains into canonical optimal stage DAG `G*`
    g_star = fuse_stage_dag(raw_canon_dag)
    g_star.notes["is_canonical"] = True

    stats = {
        "zero_identity_eliminated_ops": meter.zero_identity_eliminated_ops,
        "zero_identity_eliminated_GFLOP": meter.zero_identity_eliminated_flops / 1e9,
        "cse_eliminated_ops": meter.cse_eliminated_ops,
        "cse_eliminated_GFLOP": meter.cse_eliminated_flops / 1e9,
        "dce_pruned_ops": dce_pruned,
        "manual_sdpa_collapsed": n_sdpa_collapsed,
        "manual_sdpa_saved_MB": sdpa_saved_bytes / 1e6,
        "eval_bn_folded": n_bn_folded,
        "eval_bn_saved_GFLOP": bn_saved_flops / 1e9,
        **product_stats,
        "canonical_stages": len(g_star.nodes),
    }
    g_star.notes["canonical_stats"] = stats
    return g_star, stats


def _canonicalize_products(
    nodes: list[OpNode],
    device: GPU,
    b_elem: int,
    policy: RewritePolicy,
) -> tuple[list[OpNode], dict[str, int | float]]:
    n_reassoc: int = 0
    assoc_saved: float = 0.0
    n_merged: int = 0
    merged_saved: float = 0.0
    if "matrix_chain" in policy.enabled:
        nodes, n_reassoc, assoc_saved = _canonicalize_assoc_matmul_trees(nodes, device, b_elem, policy)
    if "shared_input" in policy.enabled:
        nodes, n_merged, merged_saved = _canonicalize_shared_input_projections(nodes, device, b_elem, policy)
    return nodes, {
        "assoc_chains_canonicalized": n_reassoc,
        "assoc_saved_GFLOP": assoc_saved / 1e9,
        "shared_input_groups_fused": n_merged,
        "shared_input_saved_MB": merged_saved / 1e6,
    }


def canonicalize_dag(
    dag: ComputeDAG,
    device: GPU | None = None,
    *,
    rewrite_policy: str | None = None,
) -> ComputeDAG:
    """Canonicalize an already-built ComputeDAG (associative chains + sibling projections + stage fusion)."""
    require_complete_dag(dag)
    if dag.notes.get("is_canonical"):
        return dag
    g: GPU = device or default_gpu()
    b_elem = int(max(1, math.ceil(dtype_bytes(dag.dtype))))
    policy: RewritePolicy = resolve_rewrite_policy(rewrite_policy)
    nodes, stats = _canonicalize_products(list(dag.nodes), g, b_elem, policy)
    mid = ComputeDAG(
        name=dag.name,
        nodes=nodes,
        dtype=dag.dtype,
        param_bytes=dag.param_bytes,
        input_bytes=dag.input_bytes,
        output_bytes=dag.output_bytes,
        notes={**dag.notes, "is_canonical": True, "rewrite_policy": policy.name},
    )
    g_star = fuse_stage_dag(mid)
    g_star.notes["is_canonical"] = True
    g_star.notes["canonical_stats"] = {**stats, "canonical_stages": len(g_star.nodes)}
    return g_star


def evaluate_canonical_bounds(
    g_star: ComputeDAG,
    device: GPU,
    phase: str = "forward",
) -> dict[str, Any]:
    """Evaluate implementation-invariant persistent-kernel floor and optimal stage floor on `G*`.

    Key invariance guarantee:
      - `W_opt_flops`: total canonical FLOPs after zero/identity elimination, CSE/LICM, DCE, and associative DP.
      - `Q_opt_min_bytes`: boundary compulsory I/O (`input + output + live_params`) bounded below by
        any single fused stage's Hong-Kung SRAM spill (`max_i Q_hk(i)`), completely independent of
        how many intermediate stages an unfused implementation wrote to HBM.
      - `S_persistent`: 1 persistent kernel launch for forward (2 for train), completely independent of
        how many unfused eager kernels an implementation launched.
    """
    from proofline.graph.bounds import compile_dag

    canon: ComputeDAG = canonicalize_dag(g_star, device=device)
    return {
        **compile_dag(canon).evaluate_canonical(device, phase),
        "canonical_dag": canon,
        "canonical_stats": canon.notes.get("canonical_stats", {}),
    }


def canonical_report(
    model: nn.Module,
    input_shape: Any,
    gpu: GPU | None = None,
    dtype: Any = None,
    phase: str = "forward",
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None = None,
    *,
    rewrite_policy: str | None = None,
) -> dict[str, Any]:
    """Compare a model's raw traced bounds against its optimal canonical ComputeDAG `G*`."""
    g: GPU = gpu or default_gpu()
    if dtype is None:
        dtype = settings("pipeline")["canonical_dtype"]
    phase_id: Phase = Phase.parse(phase)
    is_fwd: bool = phase_id is Phase.FORWARD
    raw_dag: ComputeDAG = dag_from_torch_module(
        model,
        input_shape,
        dtype=dtype,
        gpu=g,
        input_requires_grad=not is_fwd,
        custom_ops=custom_ops,
        custom_modules=custom_modules,
    )
    require_complete_dag(raw_dag)
    raw: dict[str, Any] = torch_meter.report_from_dag(raw_dag, g, dtype=dtype)
    g_star, stats = trace_canonical_dag(
        model,
        input_shape,
        dtype=dtype,
        gpu=g,
        input_requires_grad=not is_fwd,
        rewrite_policy=rewrite_policy,
        custom_ops=custom_ops,
        custom_modules=custom_modules,
    )
    canon_ev = evaluate_canonical_bounds(g_star, g, phase=phase)
    if is_fwd:
        w_raw_cmp = float(raw["W_GFLOP"])
        t_raw_stage_cmp = float(raw["T_stage_fwd_us"])
        t_raw_eager_cmp = float(raw["T_eager_us"])
    else:
        raw_dag_ev = evaluate_dag_bounds(raw_dag, g, phase=phase_id)
        w_raw_cmp = float(raw_dag_ev["W_tot_GFLOP"])
        t_raw_stage_cmp = float(raw_dag_ev["T_stage_floor_us"])
        t_raw_eager_cmp = float(raw_dag_ev["T_eager_us"])

    return {
        **canon_ev,
        **describe_trace(g_star),
        "trace_error": g_star.notes.get("trace_error"),
        "W_raw_GFLOP": w_raw_cmp,
        "W_raw_fwd_GFLOP": raw["W_GFLOP"],
        "W_eliminated_GFLOP": max(0.0, w_raw_cmp - canon_ev["W_canonical_GFLOP"]),
        "Q_raw_fused_MB": raw["Q_fused_MB"],
        "T_raw_stage_fwd_us": raw["T_stage_fwd_us"],
        "T_raw_stage_phase_us": t_raw_stage_cmp,
        "T_raw_eager_us": t_raw_eager_cmp,
        "raw_stages": raw["n_stages"],
        "raw_kernels": raw["n_kernels"],
        "stage_speedup_to_optimal_x": t_raw_stage_cmp / max(canon_ev["T_canonical_stage_us"], 1e-12),
        "eager_speedup_to_abs_x": t_raw_eager_cmp / max(canon_ev["T_canonical_abs_us"], 1e-12),
        "canonical_stats": stats,
    }
