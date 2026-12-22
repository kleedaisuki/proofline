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
from proofline._native import compiler
from proofline._native.compiler import ChainPlan as ChainPlan
from proofline._native.graph import gemm_io as _hong_kung_gemm_io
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
    dims: list[int] = [strict_int(d, f"dimensions[{i}]", min_val=0) for i, d in enumerate(dimensions)]
    policy: RewritePolicy = resolve_rewrite_policy(rewrite_policy)
    return compiler.matrix_chain(dims, policy.write_cost, policy.contraction, 1)


def _matmul_chain_groups(
    dag: ComputeDAG,
    device: GPU,
    used_nodes: set[int],
    b_elem: int,
    policy: RewritePolicy,
) -> list[RewriteGroup]:
    """Detect consecutive Linear/MatMul chains without intermediate nonlinearity."""
    nodes = dag.nodes
    children: dict[int, list[int]] = {i: [] for i in range(len(nodes))}
    for n in nodes:
        for p in n.parents:
            if 0 <= p < len(nodes):
                children[p].append(n.id)

    def _is_pure_chain_gemm(n: OpNode) -> bool:
        if n.kind != "gemm":
            return False
        if n.attrs.get("has_bias", False):
            return False
        return all(k in n.attrs for k in ("m", "k", "n"))

    groups: list[RewriteGroup] = []
    visited: set[int] = set()
    for i, node in enumerate(nodes):
        if i in visited or i in used_nodes or not _is_pure_chain_gemm(node):
            continue
        if node.attrs.get("has_fused_nonlinearity", False):
            continue
        # Walk forward along single-child linear chain
        chain = [node]
        cur = node
        while len(children[cur.id]) == 1:
            nxt_id = children[cur.id][0]
            nxt = nodes[nxt_id]
            if (
                nxt_id in used_nodes
                or not _is_pure_chain_gemm(nxt)
                or nxt.attrs.get("has_fused_ext_merge", False)
                or len(nxt.parents) != 1
                or int(nxt.attrs["k"]) != int(cur.attrs["n"])
                or int(nxt.attrs.get("batch", 1)) != int(cur.attrs.get("batch", 1))
            ):
                break
            chain.append(nxt)
            cur = nxt
            if nxt.attrs.get("has_fused_nonlinearity", False):
                break

        if len(chain) < 2:
            continue
        for c in chain:
            visited.add(c.id)

        # Chain of k GEMMs corresponds to multiplying k+1 matrices:
        # X: (M, K_0), W_0: (K_0, N_0), W_1: (N_0, N_1), ...
        batch = int(chain[0].attrs.get("batch", 1))
        m = int(chain[0].attrs["m"])
        dims = [m, int(chain[0].attrs["k"])] + [int(c.attrs["n"]) for c in chain]

        # Left-to-right (direct) cost
        w_direct = sum(c.W_fwd for c in chain)
        q_direct = sum(max(c.Q_fwd, c.Q_hk_fwd) for c in chain)
        s_direct = sum(c.tau_fwd for c in chain)

        # Optimal parenthesization across (X, W_0, ..., W_{L-1})
        plan: compiler.ChainPlan = compiler.matrix_chain(dims, policy.write_cost, policy.contraction, batch)
        w_opt: float = plan.work
        # Estimate Q for optimal association: if W_0 @ W_1 collapses inner dim, HBM traffic changes
        # Compulsory input + all weights + final output
        w_bytes = sum(float(c.attrs.get("param_bytes", 0.0)) for c in chain)
        x_bytes = float(chain[0].attrs.get("act_in_bytes", m * dims[1] * b_elem))
        y_bytes = float(chain[-1].attrs.get("out_bytes", m * dims[-1] * b_elem))
        q_comp_opt = x_bytes + w_bytes + y_bytes
        # Hong-Kung bound for the resulting fused/reassociated GEMM (M x N_last x K_first)
        q_hk_opt = _hong_kung_gemm_io(m, dims[-1], dims[1], batch, b_elem, q_comp_opt, device.sm_sram_bytes)
        # Keep FLOPs and the strategy's write penalty separate in the report.
        direct_elements: int = batch * m * sum(dims[2:])
        direct_score: float = w_direct + policy.write_cost * direct_elements
        plan_score: float = w_opt + policy.write_cost * plan.written_elements
        if plan_score < direct_score * (1.0 - policy.candidate_min_gain):
            q_opt = max(q_comp_opt, q_hk_opt)
            s_opt: float = float(len(plan.steps))
            reason = (
                f"Matrix-chain DP {dims}: {w_direct / 1e6:.2f}M -> {w_opt / 1e6:.2f}M FLOPs; "
                f"score {direct_score:g} -> {plan_score:g}"
            )
        else:
            w_opt = w_direct
            q_opt = q_direct
            s_opt = s_direct
            reason = f"Keep left-to-right association {dims} under the configured saving threshold"

        base = RewriteVariant("direct", w_direct, q_direct, s_direct, "Sequential GEMM chain")
        opt = RewriteVariant("assoc_opt", w_opt, q_opt, s_opt, reason)
        groups.append(
            RewriteGroup(
                group_id=f"matmul_chain_{chain[0].id}",
                rule="matmul_chain_assoc",
                op_label=f"nodes[{chain[0].id}..{chain[-1].id}]",
                node_ids=tuple(c.id for c in chain),
                baseline=base,
                candidates=(base, opt),
            )
        )
        used_nodes.update(c.id for c in chain)
    return groups


def _shared_input_linear_groups(
    dag: ComputeDAG,
    device: GPU,
    used_nodes: set[int],
    b_elem: int,
    policy: RewritePolicy,
) -> list[RewriteGroup]:
    """Detect sibling Linear ops sharing the exact same input activation tensor."""
    by_input: dict[int, list[OpNode]] = {}
    for n in dag.nodes:
        if n.id in used_nodes or n.kind != "gemm":
            continue
        if not n.attrs.get("is_linear", False):
            continue
        in_root = n.attrs.get("input_root_id")
        if in_root is None:
            continue
        by_input.setdefault(int(in_root), []).append(n)

    groups: list[RewriteGroup] = []
    for in_root, siblings in by_input.items():
        if len(siblings) < policy.projection_min_count:
            continue
        # All siblings share same M, K and input activation
        m = int(siblings[0].attrs.get("m", 1))
        k = int(siblings[0].attrs.get("k", 1))
        n_sum = sum(int(s.attrs.get("n", 1)) for s in siblings)

        w_unfused = sum(s.W_fwd for s in siblings)
        q_unfused = sum(max(s.Q_fwd, s.Q_hk_fwd) for s in siblings)
        s_unfused = sum(s.tau_fwd for s in siblings)

        # Fused GEMM reads shared input X once and writes concatenated output
        x_bytes = float(siblings[0].attrs.get("act_in_bytes", m * k * b_elem))
        w_bytes_sum = sum(
            float(s.attrs.get("param_bytes", k * int(s.attrs.get("n", 1)) * b_elem)) for s in siblings
        )
        y_bytes_sum = sum(
            float(s.attrs.get("out_bytes", m * int(s.attrs.get("n", 1)) * b_elem)) for s in siblings
        )
        q_comp_fused = x_bytes + w_bytes_sum + y_bytes_sum
        q_fused = max(q_comp_fused, q_unfused - float(len(siblings) - 1) * x_bytes)
        s_fused = 1.0

        saved_mb = max(0.0, q_unfused - q_fused) / 1e6
        base = RewriteVariant("unfused", w_unfused, q_unfused, s_unfused, f"{len(siblings)} separate GEMMs")
        fused = RewriteVariant(
            "fused_gemm",
            w_unfused,
            q_fused,
            s_fused,
            f"Fuse {len(siblings)} shared-input linears (N_tot={n_sum}): saves {saved_mb:.2f} MB HBM & {int(s_unfused - 1)} launches",
        )
        groups.append(
            RewriteGroup(
                group_id=f"shared_in_{in_root}",
                rule="fuse_shared_input_linears",
                op_label="+".join(f"{s.name}#{s.id}" for s in siblings),
                node_ids=tuple(s.id for s in siblings),
                baseline=base,
                candidates=(base, fused),
            )
        )
        used_nodes.update(s.id for s in siblings)
    return groups


def _conv_winograd_fft_groups(
    dag: ComputeDAG,
    device: GPU,
    used_nodes: set[int],
    b_elem: int,
    policy: RewritePolicy,
) -> list[RewriteGroup]:
    """Exact Conv2d stride-1 Direct vs Winograd F(2x2, 3x3) vs FFT."""
    groups: list[RewriteGroup] = []
    for n in dag.nodes:
        if n.id in used_nodes or n.kind != "conv":
            continue
        a = n.attrs
        if not all(
            k in a for k in ("batch", "c_in", "c_out", "h_out", "w_out", "kh", "kw", "stride_h", "stride_w")
        ):
            continue
        sh, sw = int(a["stride_h"]), int(a["stride_w"])
        kh, kw = int(a["kh"]), int(a["kw"])
        if sh != 1 or sw != 1:
            continue

        b = int(a["batch"])
        cin = int(a["c_in"])
        cout = int(a["c_out"])
        ho = int(a["h_out"])
        wo = int(a["w_out"])
        w_direct = n.W_fwd
        q_direct = max(n.Q_fwd, n.Q_hk_fwd)
        s_direct = n.tau_fwd

        base = RewriteVariant("direct", w_direct, q_direct, s_direct, f"Direct {kh}x{kw} Conv2d")
        cands = [base]

        try_winograd: bool = "winograd" in policy.enabled and kh == kw == 3
        try_fft: bool = "fft" in policy.enabled and min(kh, kw) >= policy.fft_min_kernel
        if not (try_winograd or try_fft):
            continue
        estimates: compiler.ConvolutionCost = compiler.convolution_cost(
            b,
            cin,
            cout,
            ho,
            wo,
            b_elem,
            policy.winograd_channel_tile,
            policy.fft_butterfly_cost,
            policy.complex_multiply_cost,
        )
        if try_winograd:
            w_wino: float = estimates.winograd_work
            tile_sram_need: float = estimates.tile_bytes
            sram_ok = (device.sm_sram_bytes <= 0.0) or (tile_sram_need <= device.sm_sram_bytes)
            if sram_ok:
                cands.append(
                    RewriteVariant(
                        "winograd_f2x2_3x3",
                        w_wino,
                        q_direct,
                        s_direct,
                        f"Winograd F(2x2,3x3) reduces MACs by {w_direct / max(w_wino, 1.0):.2f}x (tile SRAM {tile_sram_need / 1024:.1f}KB <= {device.sm_sram_bytes / 1024:.0f}KB)",
                        valid=True,
                    )
                )

        if try_fft:
            w_fft: float = estimates.fft_work
            cands.append(
                RewriteVariant(
                    "fft_conv",
                    w_fft,
                    q_direct,
                    s_direct,
                    f"FFT Conv ({kh}x{kw}): {w_fft / 1e6:.2f}M FLOPs vs Direct {w_direct / 1e6:.2f}M",
                    valid=True,
                )
            )

        if len(cands) > 1:
            groups.append(
                RewriteGroup(
                    group_id=f"conv_{n.id}",
                    rule="conv3x3_winograd_fft",
                    op_label=f"{n.name}#{n.id}({kh}x{kw})",
                    node_ids=(n.id,),
                    baseline=base,
                    candidates=tuple(cands),
                )
            )
            used_nodes.add(n.id)
    return groups


def _remat_tradeoff_groups(
    dag: ComputeDAG,
    phase: str,
) -> list[RewriteGroup]:
    """During training, choose activation save (2*A) vs rematerialization (W_remat) per node."""
    if Phase.parse(phase) is Phase.FORWARD:
        return []
    groups: list[RewriteGroup] = []
    for n in dag.nodes:
        if n.act_save_bytes <= 0.0 or n.remat_flops <= 0.0:
            continue
        if not (n.requires_grad_in or n.requires_grad_param):
            continue
        # Baseline is store (2*act_save_bytes HBM traffic, 0 extra FLOPs)
        base = RewriteVariant(
            "store_act",
            0.0,
            2.0 * n.act_save_bytes,
            0.0,
            f"Store activation ({2.0 * n.act_save_bytes / 1e6:.2f} MB HBM R+W)",
        )
        remat = RewriteVariant(
            "remat_act",
            n.remat_flops,
            0.0,
            0.0,
            f"Rematerialize activation ({n.remat_flops / 1e6:.2f} MFLOP, 0 MB HBM save)",
        )
        groups.append(
            RewriteGroup(
                group_id=f"remat_{n.id}",
                rule="remat_tradeoff",
                op_label=f"{n.name}#{n.id}",
                node_ids=(n.id,),
                baseline=base,
                candidates=(base, remat),
            )
        )
    return groups


def enumerate_rewrite_candidates(
    dag: ComputeDAG,
    device: GPU,
    phase: str = "fwd",
    *,
    rewrite_policy: str | None = None,
) -> list[RewriteGroup]:
    """Enumerate all exact algebraic equivalence rewrite groups on a stage-fused ComputeDAG."""
    from proofline.hardware.microarch import fuse_stage_dag

    require_complete_dag(dag)
    policy: RewritePolicy = resolve_rewrite_policy(rewrite_policy)
    phase_id: Phase = Phase.parse(phase)
    fused: ComputeDAG = fuse_stage_dag(dag)
    b_elem: int = int(max(1, math.ceil(dtype_bytes(fused.dtype))))
    used_nodes: set[int] = set()
    groups: list[RewriteGroup] = []
    if "matrix_chain" in policy.enabled:
        groups.extend(_matmul_chain_groups(fused, device, used_nodes, b_elem, policy))
    if "shared_input" in policy.enabled:
        groups.extend(_shared_input_linear_groups(fused, device, used_nodes, b_elem, policy))
    if policy.enabled.intersection(("winograd", "fft")):
        groups.extend(_conv_winograd_fft_groups(fused, device, used_nodes, b_elem, policy))
    if "rematerialization" in policy.enabled:
        groups.extend(_remat_tradeoff_groups(fused, phase_id))
    return groups


publish_records("proofline.graph_rewrites", RewriteVariant, RewriteGroup)
