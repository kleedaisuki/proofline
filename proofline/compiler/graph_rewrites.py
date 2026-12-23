"""
graph_rewrites -- Exact Algebraic Equivalence Rewrite Family (R_exact).

Enumerates mathematically exact, semantics-preserving algebraic rewrites on a ComputeDAG:
  (a) matmul_chain_assoc: optimal DP parenthesization of consecutive Linear/MatMul chains
      without intermediate nonlinearity (e.g. (AB)C vs A(BC)).
  (b) fuse_shared_input_linears: fuse sibling Linear ops sharing the same input activation
      (e.g. Q/K/V or SwiGLU gate+up) into a single wider GEMM.
  (c) conv3x3_winograd_fft: exact Conv2d stride-1 Direct vs Winograd F(2x2, 3x3) (2.25x MAC
      reduction + explicit transform & tile SRAM check) vs FFT (large kernels k >= 5).
  (d) remat_tradeoff: activation save (2*A/BW) vs rematerialization (W_remat/F_eff) in training.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from proofline._compat import publish_records
from proofline._native import alternatives, compiler
from proofline._native.compiler import ChainPlan as ChainPlan  # noqa: PLC0414
from proofline._utils import strict_int
from proofline.compiler.rewrite_policy import RewritePolicy, resolve_rewrite_policy
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.phase import Phase
from proofline.graph.trace import require_complete_dag
from proofline.hardware.devices import GPU, dtype_bytes


@dataclass(frozen=True)
class RewriteVariant:
    variant: str
    W_flops: float
    Q_bytes: float
    S_steps: float
    reason: str
    valid: bool = True


@dataclass(frozen=True)
class RewriteGroup:
    group_id: str
    rule: str
    op_label: str
    node_ids: tuple[int, ...]
    baseline: RewriteVariant
    candidates: tuple[RewriteVariant, ...]


def plan_matrix_chain(
    dimensions: Sequence[int],
    *,
    rewrite_policy: str | None = None,
) -> ChainPlan:
    """Order a product with shapes (d0,d1), (d1,d2), ... under the selected write cost.

    Start with one slot per factor. For each (left, right) in plan.steps,
    append slots[left] @ slots[right]. The last slot is the resulting matrix.
    """
    if len(dimensions) < 2:
        raise ValueError("matrix chains require at least two dimensions")
    dims: list[int] = [
        strict_int(d, f"dimensions[{i}]", min_val=0) for i, d in enumerate(dimensions)
    ]
    policy: RewritePolicy = resolve_rewrite_policy(rewrite_policy)
    return compiler.matrix_chain(dims, policy.write_cost, policy.contraction, 1)


def _render(
    group: alternatives.AlternativeGroup,
    nodes: dict[int, OpNode],
    sram: float,
    projection_ids: set[int],
) -> RewriteGroup:
    """Map the typed choice to the established report and certificate vocabulary."""
    ids: tuple[int, ...] = tuple(group.members)
    first: int = ids[0]
    cost: alternatives.StageCost = group.baseline
    choice: (
        alternatives.Association
        | alternatives.PackedColumns
        | alternatives.ConvolutionMethods
        | alternatives.Recompute
    ) = group.choice
    base: RewriteVariant
    if isinstance(choice, alternatives.Association):
        base = RewriteVariant(
            "direct", cost.work, cost.traffic, cost.steps, "Sequential GEMM chain"
        )
        candidate: alternatives.StageCost = choice.improvement or cost
        reason: str = (
            f"Matrix-chain DP {choice.dimensions}: {cost.work / 1e6:.2f}M -> {candidate.work / 1e6:.2f}M FLOPs; "
            f"score {choice.original_score:g} -> {choice.optimal_score:g}"
            if choice.improvement is not None
            else f"Keep left-to-right association {choice.dimensions} under the configured saving threshold"
        )
        optimal: RewriteVariant = RewriteVariant(
            "assoc_opt", candidate.work, candidate.traffic, candidate.steps, reason
        )
        return RewriteGroup(
            f"matmul_chain_{first}",
            "matmul_chain_assoc",
            f"nodes[{first}..{ids[-1]}]",
            ids,
            base,
            (base, optimal),
        )
    if isinstance(choice, alternatives.PackedColumns):
        base = RewriteVariant(
            "unfused", cost.work, cost.traffic, cost.steps, f"{len(ids)} separate GEMMs"
        )
        packed: alternatives.StageCost = choice.packed
        saved_mb: float = max(0.0, cost.traffic - packed.traffic) / 1e6
        fused: RewriteVariant = RewriteVariant(
            "fused_gemm",
            packed.work,
            packed.traffic,
            packed.steps,
            f"Fuse {len(ids)} shared-input linears (N_tot={choice.width}): saves {saved_mb:.2f} MB HBM & {int(cost.steps - 1)} launches",
        )
        # A single storage root may have several incompatible views or
        # versions. Independent choices need distinct certificate symbols.
        group_id: str = f"shared_in_{choice.root}"
        if choice.root in projection_ids:
            group_id += f"_{first}"
        projection_ids.add(choice.root)
        return RewriteGroup(
            group_id,
            "fuse_shared_input_linears",
            "+".join(f"{nodes[i].name}#{i}" for i in ids),
            ids,
            base,
            (base, fused),
        )
    label: str = f"{nodes[first].name}#{first}"
    if isinstance(choice, alternatives.ConvolutionMethods):
        shape: str = f"{choice.kh}x{choice.kw}"
        base = RewriteVariant(
            "direct", cost.work, cost.traffic, cost.steps, f"Direct {shape} Conv2d"
        )
        variants: list[RewriteVariant] = [base]
        if choice.winograd_work is not None:
            variants.append(
                RewriteVariant(
                    "winograd_f2x2_3x3",
                    choice.winograd_work,
                    cost.traffic,
                    cost.steps,
                    f"Winograd F(2x2,3x3) reduces MACs by {cost.work / max(choice.winograd_work, 1.0):.2f}x "
                    f"(tile SRAM {choice.tile_bytes / 1024:.1f}KB <= {sram / 1024:.0f}KB)",
                )
            )
        if choice.fft_work is not None:
            variants.append(
                RewriteVariant(
                    "fft_conv",
                    choice.fft_work,
                    cost.traffic,
                    cost.steps,
                    f"FFT Conv ({shape}): {choice.fft_work / 1e6:.2f}M FLOPs vs Direct {cost.work / 1e6:.2f}M",
                )
            )
        return RewriteGroup(
            f"conv_{first}", "conv3x3_winograd_fft", f"{label}({shape})", ids, base, tuple(variants)
        )
    base = RewriteVariant(
        "store_act",
        cost.work,
        cost.traffic,
        cost.steps,
        f"Store activation ({cost.traffic / 1e6:.2f} MB HBM R+W)",
    )
    remat: RewriteVariant = RewriteVariant(
        "remat_act",
        choice.work,
        0.0,
        0.0,
        f"Rematerialize activation ({choice.work / 1e6:.2f} MFLOP, 0 MB HBM save)",
    )
    return RewriteGroup(f"remat_{first}", "remat_tradeoff", label, ids, base, (base, remat))


def enumerate_rewrite_candidates(
    dag: ComputeDAG,
    device: GPU,
    phase: str = "fwd",
    *,
    rewrite_policy: str | None = None,
) -> list[RewriteGroup]:
    """Enumerate all exact algebraic equivalence rewrite groups on a stage-fused ComputeDAG."""
    from proofline._native.region import Region
    from proofline.hardware.microarch import fuse_stage_dag
    from proofline.semantics import capture_dag, capture_nodes

    require_complete_dag(dag)
    policy: RewritePolicy = resolve_rewrite_policy(rewrite_policy)
    phase_id: Phase = Phase.parse(phase)
    fused: ComputeDAG = fuse_stage_dag(dag)
    b_elem: int = int(max(1, math.ceil(dtype_bytes(fused.dtype))))
    # Older serialized stage graphs retained *raw* exit IDs after contraction.
    # Their per-stage attributes remain usable, unlike those stale identifiers.
    region: Region = (
        capture_nodes(fused.nodes)
        if "raw_nodes" in fused.notes and "stage_by_raw_id" not in fused.notes
        else capture_dag(fused)
    )
    groups: list[alternatives.AlternativeGroup] = alternatives.enumerate_alternatives(
        region, fused.nodes, b_elem, device.sm_sram_bytes, phase_id is not Phase.FORWARD, policy
    )
    nodes: dict[int, OpNode] = {node.id: node for node in fused.nodes}
    projection_ids: set[int] = set()
    return [_render(group, nodes, device.sm_sram_bytes, projection_ids) for group in groups]


publish_records("proofline.graph_rewrites", RewriteVariant, RewriteGroup)
