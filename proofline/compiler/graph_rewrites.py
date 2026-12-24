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
from proofline.graph.l1_contracts import EquivalenceContract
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
    W_bwd_flops: float = 0.0
    param_bytes: float = 0.0
    retained_bytes: float = 0.0
    setup_flops: float = 0.0
    is_parallel_merge: bool = False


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


def _exact_chain_backward_flops(
    dims: Sequence[int],
    steps: Sequence[tuple[int, int]],
    leaf_requires_grad: Sequence[bool],
    batch: int,
) -> float:
    """Exact bottom-up reverse-mode AD work for a parenthesized matrix chain (handles frozen weights!)."""
    slots: list[tuple[int, int, bool, bool]] = []  # (m, n, has_batch, needs_grad)
    for i in range(len(dims) - 1):
        slots.append((int(dims[i]), int(dims[i + 1]), i == 0, bool(leaf_requires_grad[i])))
    bwd = 0.0
    for lhs, rhs in steps:
        sm, sk, lb, lg = slots[lhs]
        _, sn, rb, rg = slots[rhs]
        sb = lb or rb
        b_mul = float(batch if sb else 1)
        step_w = 2.0 * b_mul * float(sm) * float(sk) * float(sn)
        if lg:
            bwd += step_w
        if rg:
            bwd += step_w
        slots.append((sm, sn, sb, lg or rg))
    return bwd


def _detect_frozen_lora_groups(
    fused: ComputeDAG,
    claimed_ids: set[int],
    b_elem: int,
    contract: EquivalenceContract,
) -> list[RewriteGroup]:
    """Detect PR #10 frozen LoRA / residual-adapter sites: base(x) + s * up(down(x))."""
    if not (contract.semantics == "algebraic" and contract.frozen_weights):
        return []
    nodes_by_id: dict[int, OpNode] = {n.id: n for n in fused.nodes}
    children: dict[int, list[int]] = {n.id: [] for n in fused.nodes}
    for n in fused.nodes:
        for p in n.parents:
            if p in children:
                children[p].append(n.id)

    groups: list[RewriteGroup] = []
    for base in fused.nodes:
        if base.id in claimed_ids or base.kind != "gemm":
            continue
        if not base.attrs.get("is_linear"):
            continue
        x_root = base.attrs.get("input_root_id")
        if x_root is None:
            continue
        bm = int(base.attrs.get("m", 0) or 0)
        bk = int(base.attrs.get("k", 0) or 0)
        bn = int(base.attrs.get("n", 0) or 0)
        if bm <= 0 or bk <= 0 or bn <= 0:
            continue
        # Look for down(x) with same input root & (m, k) -> rank r, feeding up(r -> bn) merged with base.
        for down in fused.nodes:
            if down.id == base.id or down.id in claimed_ids or down.kind != "gemm":
                continue
            if not down.attrs.get("is_linear") or down.attrs.get("input_root_id") != x_root:
                continue
            if int(down.attrs.get("m", 0) or 0) != bm or int(down.attrs.get("k", 0) or 0) != bk:
                continue
            rank = int(down.attrs.get("n", 0) or 0)
            if rank <= 0 or rank >= min(bk, bn):
                continue
            up_cands = [
                nodes_by_id[cid]
                for cid in children.get(down.id, [])
                if cid not in claimed_ids
                and nodes_by_id[cid].kind == "gemm"
                and nodes_by_id[cid].attrs.get("is_linear")
                and int(nodes_by_id[cid].attrs.get("k", 0) or 0) == rank
                and int(nodes_by_id[cid].attrs.get("n", 0) or 0) == bn
            ]
            if not up_cands:
                continue
            up = up_cands[0]
            # Confirm residual merge: either base feeds up (fused add) or up feeds base or shared child add.
            merged = (
                (base.id in up.parents)
                or (up.id in base.parents)
                or bool(set(children.get(base.id, [])) & set(children.get(up.id, [])))
            )
            if not merged:
                continue
            batch = max(1, int(base.attrs.get("batch", 1) or 1))
            w_base = float(base.W_fwd)
            w_down = float(down.W_fwd)
            w_up = float(up.W_fwd)
            p_base = float(bk * bn * b_elem)
            p_lora = float((bk * rank + rank * bn) * b_elem)
            setup_w = 2.0 * float(bk) * float(rank) * float(bn) + float(bk * bn)
            amort_setup = 0.0 if contract.amortize_calls is None else (setup_w / float(contract.amortize_calls))
            x_b = float(batch * bm * bk * b_elem)
            y_b = float(batch * bm * bn * b_elem)
            factored = RewriteVariant(
                variant="factored_lora",
                W_flops=w_base + w_down + w_up,
                Q_bytes=x_b + p_base + p_lora + y_b,
                S_steps=2.0,
                reason=f"Factored LoRA r={rank} ({(w_base + w_down + w_up) / 1e6:.2f} MFLOP)",
                param_bytes=p_base + p_lora,
            )
            merged_v = RewriteVariant(
                variant="frozen_lora_merged",
                W_flops=w_base + amort_setup,
                Q_bytes=x_b + p_base + y_b,
                S_steps=1.0,
                reason=f"PR #10 frozen LoRA fold W_base + s*W_up@W_down (r={rank}, saves {(w_down + w_up) / 1e6:.2f} MFLOP & {p_lora / 1e6:.2f} MB)",
                param_bytes=p_base,
                setup_flops=setup_w,
            )
            ids = (base.id, down.id, up.id)
            claimed_ids.update(ids)
            groups.append(
                RewriteGroup(
                    group_id=f"frozen_lora_{base.id}",
                    rule="frozen_lora_merge",
                    op_label=f"{base.name}#{base.id}+{down.name}#{down.id}->{up.name}#{up.id}",
                    node_ids=ids,
                    baseline=factored,
                    candidates=(factored, merged_v),
                )
            )
            break
    return groups


def _detect_decode_kv_groups(
    fused: ComputeDAG,
    b_elem: int,
    contract: EquivalenceContract,
) -> list[RewriteGroup]:
    """Model PR #10 autoregressive KV-cache prefix reuse over `decode_steps = T_gen > 1`."""
    if contract.decode_steps <= 1 or contract.semantics == "fixed_dag":
        return []
    t_gen = int(contract.decode_steps)
    sdpa_nodes = [n for n in fused.nodes if n.kind == "sdpa" and n.attrs.get("is_causal", False)]
    if not sdpa_nodes:
        return []

    w_step_total = sum(float(n.W_fwd) for n in fused.nodes)
    # Approximate prompt length L0 from first causal SDPA node.
    s0 = sdpa_nodes[0]
    l0 = max(1, int(s0.attrs.get("n_q", s0.attrs.get("m", 1)) or 1))
    # Prefix recompute across T_gen steps: sum_{t=0}^{T_gen-1} scaling with (L0+t)/L0 (quadratic on SDPA).
    sdpa_w_l0 = sum(float(n.W_fwd) for n in sdpa_nodes)
    non_sdpa_w_l0 = max(0.0, w_step_total - sdpa_w_l0)
    recomp_w = 0.0
    kv_w = w_step_total  # Step 0 prefill
    kv_retained = 0.0
    kv_read_total = 0.0
    for n in sdpa_nodes:
        kv_heads = int(n.attrs.get("kv_heads_total", n.attrs.get("b_heads", 1)) or 1)
        d_k = int(n.attrs.get("d_qk", n.attrs.get("d", 64)) or 64)
        d_v = int(n.attrs.get("d_v", d_k) or d_k)
        kv_retained += float(kv_heads * (l0 + t_gen) * (d_k + d_v) * b_elem)
    for t in range(t_gen):
        cur_l = l0 + t
        recomp_w += non_sdpa_w_l0 * (cur_l / l0) + sdpa_w_l0 * ((cur_l / l0) ** 2)
        if t >= 1:
            # 1-token incremental decode step: linear ops at 1/L0 + SDPA against cur_l cached keys
            kv_w += non_sdpa_w_l0 * (1.0 / l0) + sdpa_w_l0 * (2.0 * cur_l / (l0 * l0))
            kv_read_total += kv_retained * (cur_l / float(l0 + t_gen))

    param_b = float(fused.param_bytes)
    recomp_q = float(t_gen) * (param_b + float(fused.input_bytes + fused.output_bytes))
    kv_q = float(t_gen) * param_b + float(fused.input_bytes + fused.output_bytes) + kv_read_total + kv_retained

    recomp_v = RewriteVariant(
        variant="prefix_recompute",
        W_flops=recomp_w,
        Q_bytes=recomp_q,
        S_steps=float(t_gen),
        reason=f"Recompute full causal prefix over {t_gen} decode steps (0 retained KV)",
        param_bytes=param_b,
        retained_bytes=0.0,
    )
    kv_v = RewriteVariant(
        variant="kv_cache_reuse",
        W_flops=kv_w,
        Q_bytes=kv_q,
        S_steps=float(t_gen),
        reason=f"PR #10 KV-cache reuse over {t_gen} steps (retains {kv_retained / 1e6:.2f} MB KV, saves {(recomp_w - kv_w) / 1e9:.3f} GFLOP)",
        param_bytes=param_b,
        retained_bytes=kv_retained,
    )
    return [
        RewriteGroup(
            group_id="decode_kv_cache",
            rule="decode_kv_cache",
            op_label=f"causal_decode(L0={l0},T={t_gen})",
            node_ids=tuple(n.id for n in sdpa_nodes),
            baseline=recomp_v,
            candidates=(recomp_v, kv_v),
        )
    ]


def enumerate_equivalence_candidates(
    dag: ComputeDAG,
    device: GPU,
    contract: EquivalenceContract,
    phase: str = "fwd",
    *,
    rewrite_policy: str | None = None,
) -> list[RewriteGroup]:
    """Enumerate pairwise-disjoint equivalence rewrite groups valid under `contract`."""
    from proofline.hardware.microarch import fuse_stage_dag

    require_complete_dag(dag)
    if contract.semantics == "fixed_dag":
        return []
    fused: ComputeDAG = fuse_stage_dag(dag)
    phase_id: Phase = Phase.parse(phase)
    b_elem: int = int(max(1, math.ceil(dtype_bytes(fused.dtype))))
    nodes_by_id: dict[int, OpNode] = {n.id: n for n in fused.nodes}

    raw_groups = enumerate_rewrite_candidates(fused, device, phase=phase, rewrite_policy=rewrite_policy)
    filtered: list[RewriteGroup] = []
    claimed: set[int] = set()

    # PR #10 Frozen LoRA merge (`base + s*up(down)`) strictly dominates horizontal packing of
    # `[base | down]`, so detect & claim frozen LoRA sites BEFORE `fuse_shared_input_linears`.
    filtered.extend(_detect_frozen_lora_groups(fused, claimed, b_elem, contract))

    for g in raw_groups:
        # Remove remat_tradeoff here (handled cleanly by post-rewrite fractional recovery LP).
        if g.rule == "remat_tradeoff":
            continue
        if contract.semantics == "exact_cse" and g.rule in ("matmul_chain_assoc", "conv3x3_winograd_fft"):
            continue
        if any(nid in claimed for nid in g.node_ids):
            continue

        # Recompute exact training backward work for matrix-chain & sibling packing.
        if g.rule == "matmul_chain_assoc":
            chain_nodes = [nodes_by_id[nid] for nid in g.node_ids if nid in nodes_by_id]
            base_bwd = sum(float(n.W_bwd_dx + n.W_bwd_dw) for n in chain_nodes) if phase_id is not Phase.FORWARD else 0.0
            new_cands: list[RewriteVariant] = []
            for c in g.candidates:
                if c.variant == g.baseline.variant or phase_id is Phase.FORWARD:
                    bwd_w = base_bwd if c.variant == g.baseline.variant else 0.0
                else:
                    dims = [int(chain_nodes[0].attrs.get("m", 1)), int(chain_nodes[0].attrs.get("k", 1))] + [
                        int(n.attrs.get("n", 1)) for n in chain_nodes
                    ]
                    leaf_rg = [bool(chain_nodes[0].requires_grad_in)] + [
                        bool(n.requires_grad_param) for n in chain_nodes
                    ]
                    plan = plan_matrix_chain(dims, rewrite_policy=rewrite_policy)
                    batch = max(1, int(chain_nodes[0].attrs.get("batch", 1) or 1))
                    bwd_w = _exact_chain_backward_flops(dims, plan.steps, leaf_rg, batch)
                new_cands.append(
                    RewriteVariant(
                        variant=c.variant,
                        W_flops=c.W_flops,
                        Q_bytes=c.Q_bytes,
                        S_steps=c.S_steps,
                        reason=c.reason,
                        valid=c.valid,
                        W_bwd_flops=bwd_w,
                        param_bytes=sum(float(n.attrs.get("param_bytes", 0.0)) for n in chain_nodes),
                    )
                )
            claimed.update(g.node_ids)
            filtered.append(
                RewriteGroup(g.group_id, g.rule, g.op_label, g.node_ids, new_cands[0], tuple(new_cands))
            )
        elif g.rule == "fuse_shared_input_linears":
            sib_nodes = [nodes_by_id[nid] for nid in g.node_ids if nid in nodes_by_id]
            base_bwd = sum(float(n.W_bwd_dx + n.W_bwd_dw) for n in sib_nodes) if phase_id is not Phase.FORWARD else 0.0
            p_bytes = sum(float(n.attrs.get("param_bytes", 0.0)) for n in sib_nodes)
            new_cands = [
                RewriteVariant(
                    variant=c.variant,
                    W_flops=c.W_flops,
                    Q_bytes=c.Q_bytes,
                    S_steps=c.S_steps,
                    reason=c.reason,
                    valid=c.valid,
                    W_bwd_flops=base_bwd,
                    param_bytes=p_bytes,
                    is_parallel_merge=(c.variant != g.baseline.variant),
                )
                for c in g.candidates
            ]
            claimed.update(g.node_ids)
            filtered.append(
                RewriteGroup(g.group_id, g.rule, g.op_label, g.node_ids, new_cands[0], tuple(new_cands))
            )
        else:
            op_nodes = [nodes_by_id[nid] for nid in g.node_ids if nid in nodes_by_id]
            base_fwd = max(1.0, sum(float(n.W_fwd) for n in op_nodes))
            base_bwd = sum(float(n.W_bwd_dx + n.W_bwd_dw) for n in op_nodes) if phase_id is not Phase.FORWARD else 0.0
            p_bytes = sum(float(n.attrs.get("param_bytes", 0.0)) for n in op_nodes)
            new_cands = [
                RewriteVariant(
                    variant=c.variant,
                    W_flops=c.W_flops,
                    Q_bytes=c.Q_bytes,
                    S_steps=c.S_steps,
                    reason=c.reason,
                    valid=c.valid,
                    W_bwd_flops=base_bwd * (c.W_flops / base_fwd) if phase_id is not Phase.FORWARD else 0.0,
                    param_bytes=p_bytes,
                )
                for c in g.candidates
            ]
            claimed.update(g.node_ids)
            filtered.append(
                RewriteGroup(g.group_id, g.rule, g.op_label, g.node_ids, new_cands[0], tuple(new_cands))
            )

    # Add PR #10 KV-cache decode trajectory group when decode_steps > 1.
    if phase_id is Phase.FORWARD:
        filtered.extend(_detect_decode_kv_groups(fused, b_elem, contract))
    return filtered


publish_records("proofline.graph_rewrites", RewriteVariant, RewriteGroup)
