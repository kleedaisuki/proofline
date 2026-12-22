"""Graph canonical forms. Shape/purity checks in Python delimit native product forests."""

from __future__ import annotations

import copy
from typing import Any

from proofline._native import compiler
from proofline.compiler.rewrite_policy import RewritePolicy
from proofline.config import settings
from proofline.graph import meter as torch_meter
from proofline.graph.autodiff_bounds import (
    OpNode,
    _hong_kung_gemm_io,
    _hong_kung_sdpa_io,
)
from proofline.graph.operator_policy import AttentionWork, attention_work
from proofline.hardware.devices import GPU


def _prune_dead_nodes(nodes: list[OpNode], live_leaf_nids: set[int]) -> tuple[list[OpNode], int]:
    """Keep only nodes backwards-reachable from final output tensors and re-index topologically."""
    if not nodes:
        return [], 0
    reachable: set[int] = set()
    stack = [nid for nid in live_leaf_nids if 0 <= nid < len(nodes)]
    while stack:
        cur = stack.pop()
        if cur in reachable:
            continue
        reachable.add(cur)
        for p in nodes[cur].parents:
            if 0 <= p < len(nodes) and p not in reachable:
                stack.append(p)

    pruned_count = len(nodes) - len(reachable)
    if pruned_count == 0:
        return nodes, 0

    kept: list[OpNode] = [node for node in nodes if node.id in reachable]
    return _reindex_nodes(kept), pruned_count


def _reindex_nodes(nodes: list[OpNode], id_remap: dict[int, int] | None = None) -> list[OpNode]:
    out: list[OpNode] = []
    local_map: dict[int, int] = {}
    for n in nodes:
        nid = len(out)
        local_map[n.id] = nid
        mapped_parents: set[int] = set()
        for p in n.parents:
            target_old = id_remap.get(p, p) if id_remap else p
            if target_old in local_map and local_map[target_old] < nid:
                mapped_parents.add(local_map[target_old])
        cp = copy.copy(n)
        cp.id = nid
        cp.parents = tuple(sorted(mapped_parents))
        out.append(cp)
    return out


def _canonicalize_assoc_matmul_trees(
    nodes: list[OpNode],
    device: GPU,
    b_elem: int,
    policy: RewritePolicy,
) -> tuple[list[OpNode], int, float]:
    """Flatten arbitrary parenthesizations of associative MatMul trees and emit unique DP-optimal node(s).

    Both `(A @ B) @ C` and `A @ (B @ C)` flatten to the exact same leaf sequence `[A, B, C]`
    and dimensions `[d0, d1, d2, d3]`, producing an identical canonical node representation.
    """
    if len(nodes) < 2:
        return nodes, 0, 0.0

    candidates: list[OpNode] = []
    use_count: dict[int, int] = {}
    for node in nodes:
        for parent in node.parents:
            use_count[parent] = use_count.get(parent, 0) + 1
        if (
            node.kind == "gemm"
            and node.name in ("mm", "matmul", "bmm", "linear")
            and not node.attrs.get("has_bias")
            and not node.attrs.get("has_fused_nonlinearity")
            and not node.attrs.get("is_complex")
            and all(k in node.attrs for k in ("batch", "m", "k", "n"))
        ):
            candidates.append(node)
    if len(candidates) < 2:
        return nodes, 0, 0.0

    products: list[compiler.Product] = []
    indices: dict[int, int] = {}
    for node in candidates:
        m, k, ncol, batch = (int(node.attrs[key]) for key in ("m", "k", "n", "batch"))
        operands: list[int | None] = [None, None]
        inputs: tuple[int, ...] = node.attrs.get("in_vns", ())
        for pid in node.parents:
            if pid not in indices or use_count[pid] != 1:
                continue
            parent_node: OpNode = candidates[indices[pid]]
            attrs = parent_node.attrs
            if int(attrs["batch"]) != batch or attrs.get("model_output"):
                continue
            matches: tuple[bool, bool] = (
                (int(attrs["m"]), int(attrs["n"])) == (m, k),
                node.name != "linear" and (int(attrs["m"]), int(attrs["n"])) == (k, ncol),
            )
            outputs: tuple[int, ...] = attrs.get("out_vns", ())
            if outputs and len(inputs) >= 2:
                # A non-identity view (transpose, slice, ...) is a barrier.
                # Repeated use of the same matrix must stay materialized too.
                sides: list[int] = [i for i in range(2) if inputs[i] in outputs]
                if len(sides) != 1 or not matches[sides[0]]:
                    continue
                operands[sides[0]] = indices[pid]
            else:
                # Older serialized DAGs carry dimensions but no value numbers.
                for side in range(2):
                    if matches[side] and operands[side] is None:
                        operands[side] = indices[pid]
                        break
        indices[node.id] = len(products)
        products.append(compiler.Product(m, k, ncol, batch, *operands))

    root_replacements: dict[int, OpNode] = {}
    old_to_root: dict[int, int] = {}
    n_reassoc: int = 0
    flops_saved: float = 0.0
    for tree in compiler.plan_products(products, policy.write_cost, policy.contraction):
        n: OpNode = candidates[tree.root]
        batch = int(n.attrs["batch"])
        members: list[OpNode] = [candidates[i] for i in tree.members]
        tree_nids: set[int] = {node.id for node in members}
        ext_parents: set[int] = {pid for node in members for pid in node.parents} - tree_nids
        param_sum: float = sum(float(node.attrs.get("param_bytes", 0.0)) for node in members)
        req_in: bool = any(node.requires_grad_in for node in members)
        req_p: bool = any(node.requires_grad_param for node in members)
        w_orig: float = sum(node.W_fwd for node in members)
        old_to_root.update((tid, n.id) for tid in tree_nids if tid != n.id)
        dims: list[int] = tree.dimensions
        w_opt: float = tree.plan.work
        m_first, k_first, n_last = dims[0], dims[1], dims[-1]
        x_bytes = float(batch * m_first * k_first * b_elem)
        y_bytes = float(batch * m_first * n_last * b_elem)
        # Sum of leaf matrix bytes across chain `dims[0..L]`: if parameters exist use param_sum + x_bytes, else all leaf activations
        if param_sum > 0:
            in_total_bytes = x_bytes + param_sum
        else:
            in_total_bytes = float(sum(batch * dims[i] * dims[i + 1] * b_elem for i in range(len(dims) - 1)))
        q_comp = in_total_bytes + y_bytes
        hbm_fast = max(float(device.sram_bytes), float(device.sm_sram_bytes))
        q_hk = _hong_kung_gemm_io(m_first, n_last, min(dims[1:-1]), batch, b_elem, q_comp, hbm_fast)
        n_steps = float(len(dims) - 2)

        if w_orig - w_opt > 1.0:
            flops_saved += w_orig - w_opt
        n_reassoc += 1

        root_replacements[n.id] = OpNode(
            id=n.id,
            name=f"matmul_chain_{len(dims) - 1}",
            kind="gemm",
            W_fwd=w_opt,
            W_bwd_dx=(2.0 if not req_p else 1.0) * w_opt if req_in else 0.0,
            W_bwd_dw=w_opt if req_p else 0.0,
            Q_fwd=q_comp,
            Q_bwd_store=q_comp + y_bytes,
            Q_bwd_remat=q_comp,
            Q_hk_fwd=q_hk,
            Q_hk_bwd=(q_hk if req_in else 0.0) + (q_hk if req_p else 0.0) or q_comp,
            act_save_bytes=x_bytes,
            remat_flops=w_opt,
            tau_fwd=n_steps,
            tau_bwd=n_steps if (req_in or req_p) else 0.0,
            parents=tuple(sorted(ext_parents)),
            requires_grad_in=req_in,
            requires_grad_param=req_p,
            attrs={
                "batch": batch,
                "m": m_first,
                "k": k_first,
                "n": n_last,
                "chain_dims": tuple(dims),
                "chain_steps": tuple(tree.plan.steps),
                "act_in_bytes": x_bytes if param_sum > 0 else in_total_bytes,
                "param_bytes": param_sum,
                "out_bytes": y_bytes,
                "is_canonical_chain": True,
            },
        )

    if not root_replacements:
        return nodes, 0, 0.0
    if len(old_to_root) + 1 == len(nodes):
        # A chain spanning the entire graph has no incoming edges to remap.
        root: OpNode = next(iter(root_replacements.values()))
        root.id = 0
        return [root], n_reassoc, flops_saved

    new_nodes: list[OpNode] = [root_replacements.get(n.id, n) for n in nodes if n.id not in old_to_root]
    return _reindex_nodes(new_nodes, old_to_root), n_reassoc, flops_saved


def _canonicalize_shared_input_projections(
    nodes: list[OpNode],
    device: GPU,
    b_elem: int,
    policy: RewritePolicy,
) -> tuple[list[OpNode], int, float]:
    """Merge sibling Linear / 1x1-Conv projections sharing the exact same canonical input root.

    Guarantees `[Linear(d, d_1)(x), Linear(d, d_2)(x)]` and `Linear(d, d_1 + d_2)(x).split(...)`
    collapse to the exact same canonical `OpNode` `(M, K, d_1 + d_2)`.
    """
    if len(nodes) < policy.projection_min_count:
        return nodes, 0, 0.0
    groups_map: dict[tuple[Any, ...], list[OpNode]] = {}
    for n in nodes:
        in_root = n.attrs.get("input_root_id")
        if in_root is None:
            continue
        if (
            n.kind == "gemm"
            and n.attrs.get("is_linear", False)
            and not n.attrs.get("is_canonical_chain", False)
            and all(k in n.attrs for k in ("batch", "m", "k", "n"))
        ):
            gkey = (
                "linear",
                int(in_root),
                int(n.attrs["batch"]),
                int(n.attrs["m"]),
                int(n.attrs["k"]),
                n.parents,
            )
            groups_map.setdefault(gkey, []).append(n)
        elif (
            n.kind == "conv"
            and int(n.attrs.get("kh", 0)) == 1
            and int(n.attrs.get("kw", 0)) == 1
            and int(n.attrs.get("stride_h", 0)) == 1
            and int(n.attrs.get("stride_w", 0)) == 1
            and int(n.attrs.get("groups", 1)) == 1
        ):
            gkey = (
                "conv1x1",
                int(in_root),
                int(n.attrs["batch"]),
                int(n.attrs["c_in"]),
                int(n.attrs["h_out"]),
                int(n.attrs["w_out"]),
                n.parents,
            )
            groups_map.setdefault(gkey, []).append(n)

    merged_first: dict[int, OpNode] = {}
    old_to_merged: dict[int, int] = {}
    dropped_siblings: set[int] = set()
    n_groups = 0
    bytes_saved = 0.0

    for gkey, sibs in groups_map.items():
        if len(sibs) < policy.projection_min_count:
            continue
        n_groups += 1
        anchor = sibs[0]
        for s in sibs[1:]:
            dropped_siblings.add(s.id)
            old_to_merged[s.id] = anchor.id

        w_sum = sum(float(s.W_fwd) for s in sibs)
        x_bytes = float(anchor.attrs.get("act_in_bytes", 0.0))
        p_sum = sum(float(s.attrs.get("param_bytes", 0.0)) for s in sibs)
        y_sum = sum(float(s.attrs.get("out_bytes", 0.0)) for s in sibs)
        q_unfused = sum(float(s.Q_fwd) for s in sibs)
        q_comp = x_bytes + p_sum + y_sum
        bytes_saved += max(0.0, q_unfused - q_comp)

        req_in = any(s.requires_grad_in for s in sibs)
        req_p = any(s.requires_grad_param for s in sibs)
        has_bias = any(bool(s.attrs.get("has_bias", False)) for s in sibs)

        if gkey[0] == "linear":
            batch, m, k = int(anchor.attrs["batch"]), int(anchor.attrs["m"]), int(anchor.attrs["k"])
            n_tot = sum(int(s.attrs["n"]) for s in sibs)
            hbm_fast = max(float(device.sram_bytes), float(device.sm_sram_bytes))
            q_hk = _hong_kung_gemm_io(m, n_tot, k, batch, b_elem, q_comp, hbm_fast)
            new_attrs = {
                **anchor.attrs,
                "n": n_tot,
                "has_bias": has_bias,
                "is_linear": True,
                "act_in_bytes": x_bytes,
                "param_bytes": p_sum,
                "out_bytes": y_sum,
            }
            kind = "gemm"
            name = "linear"
        else:
            cout_tot = sum(int(s.attrs["c_out"]) for s in sibs)
            q_hk = q_comp
            new_attrs = {
                **anchor.attrs,
                "c_out": cout_tot,
                "has_bias": has_bias,
                "act_in_bytes": x_bytes,
                "param_bytes": p_sum,
                "out_bytes": y_sum,
            }
            kind = "conv"
            name = "convolution"

        merged_first[anchor.id] = OpNode(
            id=anchor.id,
            name=name,
            kind=kind,
            W_fwd=w_sum,
            W_bwd_dx=w_sum if req_in else 0.0,
            W_bwd_dw=w_sum if req_p else 0.0,
            Q_fwd=q_comp,
            Q_bwd_store=y_sum * (2.0 if req_in else 1.0) + x_bytes + (p_sum if req_p else 0.0),
            Q_bwd_remat=y_sum * (2.0 if req_in else 1.0) + (p_sum if req_p else 0.0),
            Q_hk_fwd=q_hk,
            Q_hk_bwd=(q_hk if req_in else 0.0) + (q_hk if req_p else 0.0) or q_comp,
            act_save_bytes=x_bytes,
            remat_flops=w_sum,
            tau_fwd=1.0,
            tau_bwd=1.0 if (req_in or req_p) else 0.0,
            parents=anchor.parents,
            requires_grad_in=req_in,
            requires_grad_param=req_p,
            attrs=new_attrs,
        )

    if not merged_first:
        return nodes, 0, 0.0

    new_nodes = [merged_first.get(n.id, n) for n in nodes if n.id not in dropped_siblings]
    return _reindex_nodes(new_nodes, old_to_merged), n_groups, bytes_saved


def _canonicalize_manual_sdpa_patterns(
    nodes: list[OpNode],
    device: GPU,
    b_elem: int,
) -> tuple[list[OpNode], int, float]:
    """Collapse manual `(Q @ K^T [* scale]) -> softmax -> @ V` subgraphs into canonical fused `sdpa`.

    Unifies manual eager attention, `F.scaled_dot_product_attention`, and `flash_attn_func`
    onto the exact same `OpNode` FLOPs, compulsory QKVO bytes, and Hong-Kung SRAM spill.
    """
    if len(nodes) < 3:
        return nodes, 0, 0.0

    use_count: dict[int, int] = {n.id: 0 for n in nodes}
    for n in nodes:
        for p in n.parents:
            if p in use_count:
                use_count[p] += 1
    by_id = {n.id: n for n in nodes}

    consumed: set[int] = set()
    replacements: dict[int, OpNode] = {}
    old_to_new: dict[int, int] = {}
    n_collapsed = 0
    bytes_saved = 0.0
    hbm_fast = max(float(device.sram_bytes), float(device.sm_sram_bytes))

    sdpa_backward_ratio: float = settings("graph")["sdpa_backward_ratio"]
    for av in reversed(nodes):
        if (
            av.id in consumed
            or av.kind != "gemm"
            or av.name not in ("bmm", "matmul")
            or av.requires_grad_param
        ):
            continue
        av_shapes = av.attrs.get("in_shapes", ())
        if len(av_shapes) < 2 or len(av_shapes[0]) < 2 or len(av_shapes[1]) < 2:
            continue

        # Find softmax parent of `av`
        sm_node: OpNode | None = None
        for pid in av.parents:
            cand = by_id.get(pid)
            if cand is not None and "softmax" in cand.name and use_count.get(cand.id, 0) == 1:
                sm_node = cand
                break
        if sm_node is None or len(sm_node.parents) != 1:
            continue

        # Walk through optional scalar scale (`mul`/`div`/`true_divide`) or causal `masked_fill`
        mid_nodes: list[OpNode] = []
        is_causal = False
        cur_p = by_id.get(sm_node.parents[0])
        while (
            cur_p is not None
            and cur_p.id not in consumed
            and use_count.get(cur_p.id, 0) == 1
            and cur_p.name in ("mul", "div", "true_divide", "masked_fill")
            and not cur_p.requires_grad_param
            and len(cur_p.parents) == 1
        ):
            if cur_p.name == "masked_fill":
                is_causal = True
            mid_nodes.append(cur_p)
            cur_p = by_id.get(cur_p.parents[0])

        if (
            cur_p is None
            or cur_p.kind != "gemm"
            or cur_p.name not in ("bmm", "matmul")
            or cur_p.requires_grad_param
        ):
            continue
        if use_count.get(cur_p.id, 0) != 1:
            continue
        qk_node = cur_p
        qk_shapes = qk_node.attrs.get("in_shapes", ())
        if len(qk_shapes) < 2 or len(qk_shapes[0]) < 2 or len(qk_shapes[1]) < 2:
            continue

        # Optional pre-scaled Q (`(Q * scale) @ K^T`)
        pre_scale_nodes: list[OpNode] = []
        for q_pid in qk_node.parents:
            qc = by_id.get(q_pid)
            if (
                qc is not None
                and qc.id not in consumed
                and use_count.get(qc.id, 0) == 1
                and qc.name in ("mul", "div", "true_divide")
                and not qc.requires_grad_param
                and len(qc.attrs.get("in_shapes", ())) == 1
            ):
                pre_scale_nodes.append(qc)

        q_shp, kt_shp = qk_shapes[0], qk_shapes[1]
        v_shp = av_shapes[1]
        n_q = int(q_shp[-2])
        d_qk = int(q_shp[-1])
        n_kv = int(kt_shp[-1])
        d_v = int(v_shp[-1])
        if int(kt_shp[-2]) != d_qk or int(v_shp[-2]) != n_kv or int(av_shapes[0][-2]) != n_q:
            continue

        b_heads = 1
        for s in q_shp[:-2]:
            b_heads *= int(s)

        pattern_ids = {qk_node.id, sm_node.id, *(m.id for m in mid_nodes), *(p.id for p in pre_scale_nodes)}
        if any(by_id[i].attrs.get("model_output") for i in pattern_ids):
            continue
        ext_parents: set[int] = set()
        for pid in (*qk_node.parents, *av.parents, *(p for ps in pre_scale_nodes for p in ps.parents)):
            if pid not in pattern_ids and pid != av.id:
                ext_parents.add(pid)

        pairs: float = float(b_heads * n_q * n_kv) * (0.5 if is_causal else 1.0)
        work: AttentionWork = attention_work(pairs, d_qk, d_v)
        w_sdpa: float = work.total

        # Deduplicate Q/K/V base roots if they come from a single packed QKV tensor vs separate tensors
        qkv_base_vns = list(qk_node.attrs.get("in_base_vns", ())) + list(av.attrs.get("in_base_vns", ())[1:])
        q_bytes = float(b_heads * n_q * d_qk * b_elem)
        k_bytes = float(torch_meter._prod(kt_shp) * b_elem)
        v_bytes = float(torch_meter._prod(v_shp) * b_elem)
        out_b = float(b_heads * n_q * d_v * b_elem)
        q_in = q_bytes + k_bytes + v_bytes
        q_fwd = q_in + out_b
        q_hk = _hong_kung_sdpa_io(b_heads, n_q, n_kv, d_qk, b_elem, q_fwd, hbm_fast, is_causal)

        q_unfused = sum(by_id[i].Q_fwd for i in (*pattern_ids, av.id))
        bytes_saved += max(0.0, q_unfused - q_fwd)
        n_collapsed += 1

        req_in = any(by_id[i].requires_grad_in for i in (*pattern_ids, av.id))
        for pid in pattern_ids:
            consumed.add(pid)
            old_to_new[pid] = av.id

        replacements[av.id] = OpNode(
            id=av.id,
            name="scaled_dot_product_attention",
            kind="sdpa",
            W_fwd=w_sdpa,
            W_bwd_dx=sdpa_backward_ratio * w_sdpa if req_in else 0.0,
            W_bwd_dw=0.0,
            Q_fwd=q_fwd,
            Q_bwd_store=out_b * (2.0 if req_in else 1.0) + q_in,
            Q_bwd_remat=out_b * (2.0 if req_in else 1.0),
            Q_hk_fwd=q_hk,
            Q_hk_bwd=sdpa_backward_ratio * q_hk if req_in else q_fwd,
            act_save_bytes=q_in,
            remat_flops=w_sdpa,
            tau_fwd=1.0,
            tau_bwd=1.0 if req_in else 0.0,
            parents=tuple(sorted(ext_parents)),
            requires_grad_in=req_in,
            requires_grad_param=False,
            attrs={
                "b_heads": b_heads,
                "m": n_q,
                "n": n_kv,
                "d": d_qk,
                "is_causal": is_causal,
                "act_in_bytes": q_in,
                "param_bytes": 0.0,
                "out_bytes": out_b,
                "unit_flops": work.units,
                "qkv_roots": tuple(qkv_base_vns),
            },
        )

    if not replacements:
        return nodes, 0, 0.0

    new_nodes = [replacements.get(n.id, n) for n in nodes if n.id not in consumed]
    return _reindex_nodes(new_nodes, old_to_new), n_collapsed, bytes_saved


def _canonicalize_eval_bn_folding(
    nodes: list[OpNode],
    live_param_bytes: float,
) -> tuple[list[OpNode], float, int, float]:
    """Fold inference-mode (`eval`) BatchNorm into its single-consumer preceding Conv or Linear node."""
    if len(nodes) < 2:
        return nodes, live_param_bytes, 0, 0.0

    use_count: dict[int, int] = {n.id: 0 for n in nodes}
    for n in nodes:
        for p in n.parents:
            if p in use_count:
                use_count[p] += 1
    by_id = {n.id: n for n in nodes}

    dropped_bn: set[int] = set()
    updated_conv: dict[int, OpNode] = {}
    old_to_conv: dict[int, int] = {}
    n_folded = 0
    flops_saved = 0.0

    for n in nodes:
        if "batch_norm" not in n.name or len(n.parents) != 1:
            continue
        p_id = n.parents[0]
        p_node = updated_conv.get(p_id, by_id.get(p_id))
        if p_node is None or use_count.get(p_id, 0) != 1 or p_node.attrs.get("model_output"):
            continue
        if not (p_node.kind == "conv" or (p_node.kind == "gemm" and p_node.attrs.get("is_linear", False))):
            continue

        bn_param_b = float(n.attrs.get("param_bytes", 0.0))
        had_bias = bool(p_node.attrs.get("has_bias", False))
        added_bias_b = 0.0 if had_bias else 0.5 * bn_param_b
        live_param_bytes = max(0.0, live_param_bytes - bn_param_b + added_bias_b)

        cp = copy.copy(p_node)
        cp.Q_fwd = float(p_node.Q_fwd) + added_bias_b
        cp.Q_hk_fwd = max(float(p_node.Q_hk_fwd), cp.Q_fwd)
        cp.attrs = {
            **p_node.attrs,
            "has_bias": True,
            "param_bytes": float(p_node.attrs.get("param_bytes", 0.0)) + added_bias_b,
        }
        updated_conv[p_id] = cp
        dropped_bn.add(n.id)
        old_to_conv[n.id] = p_id
        n_folded += 1
        flops_saved += float(n.W_fwd)

    if not dropped_bn:
        return nodes, live_param_bytes, 0, 0.0

    new_nodes = [updated_conv.get(n.id, n) for n in nodes if n.id not in dropped_bn]
    return _reindex_nodes(new_nodes, old_to_conv), live_param_bytes, n_folded, flops_saved
