"""Fusion planning: attention pattern."""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

from proofline.graph.autodiff_bounds import (
    OpNode,
)


def _detect_manual_attention_groups(
    nodes: list[OpNode],
    b_elem: float,
    output_node_ids: set[int],
    is_convex: Callable[[Sequence[int]], bool],
    by_id_all: dict[int, OpNode],
) -> list[dict[str, Any]]:
    """Detect unfused `(Q @ K^T) -> [scale/mask/bias/softcap] -> Softmax(dim=-1) -> (@ V)` subgraphs safely."""
    by_id = {n.id: n for n in nodes}
    use_cnt: dict[int, int] = {n.id: 0 for n in nodes}
    for n in nodes:
        for p in n.parents:
            if p in use_cnt:
                use_cnt[p] += 1

    claimed: set[int] = set()
    groups: list[dict[str, Any]] = []
    mid_allowed = {
        "mul", "div", "true_divide", "add", "sub", "masked_fill", "where",
        "tanh", "clamp", "hardtanh", "minimum", "maximum",
    }

    for av in reversed(nodes):
        if av.id in claimed or av.kind != "gemm" or av.name not in ("bmm", "matmul"):
            continue
        if av.requires_grad_param:
            continue
        av_in = av.attrs.get("in_shapes", ())
        if len(av_in) < 2 or len(av_in[0]) < 2 or len(av_in[1]) < 2:
            continue

        # Locate softmax parent strictly as operand 0 (P in P @ V), normalizing along the last dim,
        # without any axis-mutating view (rejects P.T @ V!), and not exported or used outside `av`.
        av_in_parents = av.attrs.get("input_parents")
        av_view_mut = av.attrs.get("operand_view_mutated") or ()
        sm = None
        if isinstance(av_in_parents, (tuple, list)) and len(av_in_parents) >= 2:
            p0 = av_in_parents[0]
            p1 = av_in_parents[1]
            p0_mut = bool(av_view_mut[0]) if len(av_view_mut) > 0 else False
            if p0 is not None and p0 != p1 and (not p0_mut):
                cand = by_id.get(p0)
                if (
                    cand is not None
                    and cand.id not in claimed
                    and "softmax" in cand.name
                    and cand.attrs.get("is_last_dim", False) is True
                    and use_cnt.get(cand.id, 0) == 1
                    and cand.id not in output_node_ids
                ):
                    sm = cand
        else:
            p0_mut = bool(av_view_mut[0]) if len(av_view_mut) > 0 else False
            if not p0_mut:
                for pid in av.parents:
                    cand = by_id.get(pid)
                    if (
                        cand is not None
                        and cand.id not in claimed
                        and "softmax" in cand.name
                        and cand.attrs.get("is_last_dim", False) is True
                        and use_cnt.get(cand.id, 0) == 1
                        and cand.id not in output_node_ids
                    ):
                        sm = cand
                        break

        if sm is None or not sm.parents:
            continue
        sm_view_mut = sm.attrs.get("operand_view_mutated") or ()
        if len(sm_view_mut) > 0 and sm_view_mut[0]:
            continue

        # Walk back through optional scalar scale / causal mask / additive bias / tanh softcap
        mid_nodes: list[OpNode] = []
        has_causal_mask = False
        has_bias = False
        has_attn_mask = False
        attn_mask_bytes = 0.0
        bias_carries_grad = False
        bias_shape_det: tuple[int, ...] = ()
        mask_parent_ids_det: list[int] = []
        has_softcap = False
        cur = by_id.get(sm.parents[0])
        steps = 0
        while cur is not None and cur.id not in claimed and steps < 6:
            steps += 1
            if cur.kind == "gemm" and cur.name in ("bmm", "matmul") and not cur.requires_grad_param:
                break
            if (
                cur.name in mid_allowed
                and use_cnt.get(cur.id, 0) == 1
                and cur.id not in output_node_ids
                and (not cur.requires_grad_param or cur.name in ("add", "sub"))
            ):
                # Reject runtime tensor scaling (`scores * t`) or 2-tensor min/max so dynamic operands are NEVER dropped
                if cur.name in ("mul", "div", "true_divide") and cur.attrs.get("scalar_val") is None:
                    cur = None
                    break
                if cur.name in ("minimum", "maximum") and len(cur.attrs.get("in_shapes", ())) > 1:
                    cur = None
                    break
                if cur.name in ("masked_fill", "where"):
                    if cur.attrs.get("is_verified_causal_mask_op", False):
                        has_causal_mask = True
                    else:
                        has_attn_mask = True
                        # Account for non-causal explicit mask tensor read bytes
                        for ext in cur.attrs.get("external_inputs", ()):
                            attn_mask_bytes += float(ext.get("bytes", 0.0))
                        # Also count any non-score parent tensor (e.g. computed padding or tril mask)
                        cur_in_p_m = cur.attrs.get("input_parents")
                        if cur.name == "masked_fill" and isinstance(cur_in_p_m, (tuple, list)) and cur_in_p_m:
                            score_pid = cur_in_p_m[0]
                        elif cur.name == "where" and isinstance(cur_in_p_m, (tuple, list)) and len(cur_in_p_m) >= 2:
                            w_sc = [by_id[p] for p in cur_in_p_m[1:] if p is not None and p in by_id]
                            score_pid = max(w_sc, key=lambda x: float(x.attrs.get("out_bytes", 0.0))).id if w_sc else None
                        else:
                            sp_cand = max(
                                (by_id[p] for p in cur.parents if p in by_id),
                                key=lambda x: float(x.attrs.get("out_bytes", 0.0)),
                                default=None,
                            )
                            score_pid = sp_cand.id if sp_cand is not None else None
                        for pid in cur.parents:
                            if score_pid is not None and pid == score_pid:
                                continue
                            if pid in by_id_all:
                                attn_mask_bytes += float(by_id_all[pid].attrs.get("out_bytes", 0.0))
                                if pid not in mask_parent_ids_det:
                                    mask_parent_ids_det.append(pid)
                if cur.name in ("add", "sub"):
                    if cur.attrs.get("is_verified_causal_mask_op", False):
                        has_causal_mask = True
                    elif len(cur.attrs.get("in_shapes", ())) >= 2:
                        has_bias = True
                        attn_mask_bytes += float(cur.attrs.get("param_bytes", 0.0))
                        for ext in cur.attrs.get("external_inputs", ()):
                            attn_mask_bytes += float(ext.get("bytes", 0.0))
                        score_parent = max(
                            (by_id[p] for p in cur.parents if p in by_id),
                            key=lambda x: float(x.attrs.get("out_bytes", 0.0)),
                            default=None,
                        )
                        cur_in_p_b = cur.attrs.get("input_parents") or ()
                        cur_cg_b = cur.attrs.get("operand_carries_grad") or ()
                        cur_tp_b = cur.attrs.get("operand_trainable_param") or ()
                        cur_sh_b = cur.attrs.get("in_shapes") or ()
                        for idx_b_op in range(max(len(cur_in_p_b), len(cur_sh_b))):
                            p_b = cur_in_p_b[idx_b_op] if idx_b_op < len(cur_in_p_b) else None
                            if score_parent is not None and p_b == score_parent.id:
                                continue
                            if (idx_b_op < len(cur_cg_b) and cur_cg_b[idx_b_op]) or (
                                idx_b_op < len(cur_tp_b) and cur_tp_b[idx_b_op]
                            ):
                                bias_carries_grad = True
                            if idx_b_op < len(cur_sh_b) and not bias_shape_det:
                                bias_shape_det = tuple(int(s) for s in cur_sh_b[idx_b_op])
                        for pid in cur.parents:
                            if score_parent is not None and pid == score_parent.id:
                                continue
                            if pid in by_id_all:
                                attn_mask_bytes += float(by_id_all[pid].attrs.get("out_bytes", 0.0))
                                if pid not in mask_parent_ids_det:
                                    mask_parent_ids_det.append(pid)
                if cur.name == "tanh":
                    has_softcap = True
                mid_nodes.append(cur)
                cur_in_p = cur.attrs.get("input_parents")
                cur_vm = cur.attrs.get("operand_view_mutated") or ()
                next_cur: OpNode | None = None
                if cur.name == "masked_fill" and isinstance(cur_in_p, (tuple, list)) and cur_in_p and cur_in_p[0] in by_id:
                    next_cur = by_id[cur_in_p[0]]
                elif cur.name == "where" and isinstance(cur_in_p, (tuple, list)) and len(cur_in_p) >= 2:
                    w_cands = [by_id[p] for p in cur_in_p[1:] if p is not None and p in by_id]
                    next_cur = max(w_cands, key=lambda x: float(x.attrs.get("out_bytes", 0.0))) if w_cands else None
                else:
                    cands = [by_id[p] for p in cur.parents if p in by_id]
                    next_cur = max(cands, key=lambda x: float(x.attrs.get("out_bytes", 0.0))) if cands else None
                if next_cur is None:
                    cur = None
                    break
                # Reject if the score tensor underwent a non-identity axis view before `cur`
                if isinstance(cur_in_p, (tuple, list)) and cur_vm:
                    if any(
                        p_id == next_cur.id and idx_p < len(cur_vm) and cur_vm[idx_p]
                        for idx_p, p_id in enumerate(cur_in_p)
                    ):
                        cur = None
                        break
                cur = next_cur
            else:
                cur = None
                break

        if (
            cur is None
            or cur.id in claimed
            or cur.kind != "gemm"
            or cur.name not in ("bmm", "matmul")
            or use_cnt.get(cur.id, 0) != 1
            or cur.id in output_node_ids
        ):
            continue

        qk = cur
        qk_in = qk.attrs.get("in_shapes", ())
        if len(qk_in) < 2 or len(qk_in[0]) < 2 or len(qk_in[1]) < 2:
            continue
        q_sh, kt_sh = qk_in[0], qk_in[1]
        v_sh = av_in[1]
        n_q = int(q_sh[-2])
        d_qk = int(q_sh[-1])
        n_kv = int(kt_sh[-1])
        d_v = int(v_sh[-1])
        if (
            int(kt_sh[-2]) != d_qk
            or int(v_sh[-2]) != n_kv
            or int(av_in[0][-2]) != n_q
            or int(av_in[0][-1]) != n_kv
        ):
            continue

        b_heads = 1
        for dim in q_sh[:-2]:
            b_heads *= int(dim)
        batch_prod = 1
        if len(q_sh) >= 4:
            for dim in q_sh[:-3]:
                batch_prod *= int(dim)
        h_q = int(q_sh[-3]) if len(q_sh) >= 4 else b_heads
        kt_total = 1
        for dim in kt_sh[:-2]:
            kt_total *= int(dim)
        vt_total = 1
        for dim in v_sh[:-2]:
            vt_total *= int(dim)
        h_k = int(kt_sh[-3]) if len(kt_sh) >= 4 else (kt_total if len(kt_sh) >= 3 else 1)
        h_v = int(v_sh[-3]) if len(v_sh) >= 4 else (vt_total if len(v_sh) >= 3 else 1)
        h_kv = h_k if h_k == h_v else h_q
        k_heads_total = kt_total
        v_heads_total = vt_total
        kv_heads_total = kt_total if (h_k == h_v and kt_total == vt_total) else b_heads

        # GQA provenance via verified contiguous block-repeat (require K and V to agree!)
        gqa_parent_ids: list[int] = []
        qk_h_kv = qk.attrs.get("inferred_h_kv")
        av_h_kv = av.attrs.get("inferred_h_kv")
        inferred_h_kv = qk_h_kv if (qk_h_kv is not None and av_h_kv is not None and int(qk_h_kv) == int(av_h_kv)) else None
        raw_gqa_expand_ids = [
            *(qk.attrs.get("gqa_expand_node_ids") or ()),
            *(av.attrs.get("gqa_expand_node_ids") or ()),
        ]
        if inferred_h_kv is not None and 0 < int(inferred_h_kv) < h_q and (h_q % int(inferred_h_kv) == 0):
            for cand_gqa in raw_gqa_expand_ids:
                if (
                    cand_gqa in by_id
                    and cand_gqa not in claimed
                    and cand_gqa not in output_node_ids
                    and use_cnt.get(cand_gqa, 0) == 1
                    and cand_gqa not in gqa_parent_ids
                ):
                    gqa_parent_ids.append(cand_gqa)

        # Optional scalar pre-scale on Q/K (`Q * scale`)
        pre_nodes: list[OpNode] = []
        for pid in qk.parents:
            pc = by_id.get(pid)
            if (
                pc is not None
                and pc.id not in claimed
                and pc.id not in gqa_parent_ids
                and pc.id not in output_node_ids
                and pc.name in ("mul", "div", "true_divide")
                and pc.attrs.get("scalar_val") is not None
                and len(pc.attrs.get("in_shapes", ())) == 1
                and use_cnt.get(pc.id, 0) == 1
                and not pc.requires_grad_param
            ):
                pre_nodes.append(pc)

        base_member_ids = sorted({qk.id, sm.id, av.id, *(m.id for m in mid_nodes), *(p.id for p in pre_nodes)})
        member_ids = sorted({*base_member_ids, *gqa_parent_ids})
        if not is_convex(member_ids):
            # Retry without gqa_parent_ids if absorbing expand broke convexity
            if gqa_parent_ids and is_convex(base_member_ids):
                member_ids = base_member_ids
                gqa_parent_ids = []
            else:
                continue

        k_out_sh = tuple(int(s) for s in (*kt_sh[:-2], n_kv, d_qk))
        v_out_sh = tuple(int(s) for s in v_sh)
        if inferred_h_kv is not None and (gqa_parent_ids or not raw_gqa_expand_ids):
            h_kv = int(inferred_h_kv)
            h_k = h_kv
            h_v = h_kv
            k_heads_total = batch_prod * h_kv if len(q_sh) >= 4 else h_kv
            v_heads_total = k_heads_total
            kv_heads_total = k_heads_total
            if len(k_out_sh) >= 3:
                kl = list(k_out_sh)
                kl[-3] = h_kv
                k_out_sh = tuple(kl)
            if len(v_out_sh) >= 3:
                vl = list(v_out_sh)
                vl[-3] = h_kv
                v_out_sh = tuple(vl)

        # Preserve ordered score pipeline & extract exact scalar scale / softcap
        score_ops: list[str] = []
        saw_scale = False
        saw_tanh = False
        all_pre_tanh_factors: list[float] = []
        mid_pre_tanh_factors: list[float] = []
        softcap_val: float | None = None
        for pnd in sorted(pre_nodes, key=lambda x: x.id):
            sv = pnd.attrs.get("scalar_val")
            if sv is not None:
                if pnd.name == "mul":
                    all_pre_tanh_factors.append(float(sv))
                    saw_scale = True
                    score_ops.append(f"pre_mul({float(sv):g})")
                elif pnd.name in ("div", "true_divide") and float(sv) != 0.0:
                    all_pre_tanh_factors.append(1.0 / float(sv))
                    saw_scale = True
                    score_ops.append(f"pre_div({float(sv):g})")
        for mnd in reversed(mid_nodes):
            sv = mnd.attrs.get("scalar_val")
            if mnd.name == "mul" and sv is not None:
                score_ops.append(f"mul({float(sv):g})")
                if saw_tanh:
                    softcap_val = float(sv)
                else:
                    all_pre_tanh_factors.append(float(sv))
                    mid_pre_tanh_factors.append(float(sv))
                    saw_scale = True
            elif mnd.name in ("div", "true_divide") and sv is not None and float(sv) != 0.0:
                score_ops.append(f"div({float(sv):g})")
                if not saw_tanh:
                    inv_f = 1.0 / float(sv)
                    all_pre_tanh_factors.append(inv_f)
                    mid_pre_tanh_factors.append(inv_f)
                    saw_scale = True
            elif mnd.name == "tanh":
                saw_tanh = True
                score_ops.append("tanh")
            elif mnd.name in ("masked_fill", "where"):
                if mnd.attrs.get("is_verified_causal_mask_op"):
                    score_ops.append("causal_mask")
                else:
                    fv = mnd.attrs.get("mask_fill_val")
                    if fv is None and mnd.attrs.get("scalar_args"):
                        fv = mnd.attrs["scalar_args"][0]
                    if fv is not None:
                        br = mnd.attrs.get("mask_fill_branch")
                        if mnd.name == "where" and br:
                            score_ops.append(f"where({br}_fill={repr(fv)})")
                        else:
                            score_ops.append(f"{mnd.name}(fill={repr(fv)})")
                    else:
                        score_ops.append(mnd.name)
            elif mnd.name in ("add", "sub"):
                if mnd.attrs.get("is_verified_causal_mask_op"):
                    score_ops.append("causal_add_mask")
                elif sv is not None:
                    score_ops.append(f"{mnd.name}({float(sv):g})")
                else:
                    score_ops.append(f"{mnd.name}(bias)")
            else:
                score_ops.append(mnd.name)

        eff_scale: float = 1.0
        if saw_scale:
            rem_factors = list(all_pre_tanh_factors)
            if (
                softcap_val is not None
                and softcap_val != 0.0
                and mid_pre_tanh_factors
                and rem_factors
                and abs(mid_pre_tanh_factors[-1] * softcap_val - 1.0) < 1e-4
            ):
                # Cancel ONLY the softcap `1/C` reciprocal factor while preserving pre-scale factors!
                rem_factors.pop()
            eff_scale = float(math.prod(rem_factors)) if rem_factors else 1.0

        # Check if Q, K, V share input roots (aliased self-attention like bmm(x, x)) and extract per-operand grad flags
        q_root = qk.attrs.get("input_parents", (None, None))
        aliased_qk = bool(
            isinstance(q_root, (tuple, list))
            and len(q_root) >= 2
            and q_root[0] is not None
            and q_root[0] == q_root[1]
        )
        qk_cg_m = qk.attrs.get("operand_carries_grad")
        av_cg_m = av.attrs.get("operand_carries_grad")
        q_cg_man = bool(qk_cg_m[0]) if (isinstance(qk_cg_m, (tuple, list)) and len(qk_cg_m) >= 1) else True
        k_cg_man = bool(qk_cg_m[1]) if (isinstance(qk_cg_m, (tuple, list)) and len(qk_cg_m) >= 2) else True
        v_cg_man = bool(av_cg_m[1]) if (isinstance(av_cg_m, (tuple, list)) and len(av_cg_m) >= 2) else True

        member_id_set = set(member_ids)

        def _trace_outside_parents(start_pid: int | None) -> list[int]:
            out_pids: list[int] = []
            if start_pid is None:
                return out_pids
            q_tr = [int(start_pid)]
            seen_tr: set[int] = set()
            while q_tr:
                cur_p = q_tr.pop()
                if cur_p in seen_tr:
                    continue
                seen_tr.add(cur_p)
                if cur_p not in member_id_set:
                    out_pids.append(cur_p)
                elif cur_p in by_id:
                    for pp in by_id[cur_p].parents:
                        q_tr.append(pp)
            return out_pids

        av_in_p = av.attrs.get("input_parents") or ()
        q_ext_pids = _trace_outside_parents(q_root[0] if isinstance(q_root, (tuple, list)) and len(q_root) >= 1 else None)
        k_ext_pids = _trace_outside_parents(q_root[1] if isinstance(q_root, (tuple, list)) and len(q_root) >= 2 else None)
        v_ext_pids = _trace_outside_parents(av_in_p[1] if len(av_in_p) >= 2 else None)

        claimed.update(member_ids)
        score_bytes = float(b_heads * n_q * n_kv) * b_elem
        eliminated_score_hbm = float(sum(by_id[i].Q_fwd for i in member_ids)) - float(
            (b_heads * n_q * d_qk + k_heads_total * n_kv * d_qk + v_heads_total * n_kv * d_v + b_heads * n_q * d_v) * b_elem
        )
        groups.append(
            {
                "op_ids": member_ids,
                "anchor_id": av.id,
                "batch": batch_prod,
                "b_heads": b_heads,
                "kv_heads_total": kv_heads_total,
                "k_heads_total": k_heads_total,
                "v_heads_total": v_heads_total,
                "h_q": h_q,
                "h_k": h_k,
                "h_v": h_v,
                "h_kv": h_kv,
                "n_q": n_q,
                "n_kv": n_kv,
                "d_qk": d_qk,
                "d_v": d_v,
                "is_causal": has_causal_mask,
                "causal_alignment": "top_left",
                "has_bias": has_bias,
                "has_attn_mask": has_attn_mask,
                "attn_mask_bytes": attn_mask_bytes,
                "attn_mask_is_float": bool(has_bias),
                "attn_mask_is_bool": False,
                "attn_mask_carries_grad": bool(bias_carries_grad),
                "attn_mask_shape": bias_shape_det,
                "q_carries_grad": q_cg_man,
                "k_carries_grad": k_cg_man,
                "v_carries_grad": v_cg_man,
                "q_parent_ids": q_ext_pids,
                "k_parent_ids": k_ext_pids,
                "v_parent_ids": v_ext_pids,
                "mask_parent_ids": [p for p in mask_parent_ids_det if p not in member_id_set],
                "has_softcap": has_softcap,
                "softcap": softcap_val,
                "score_ops": score_ops,
                "dropout_p": 0.0,
                "scale": eff_scale,
                "layout": "bhsd",
                "q_shape": tuple(int(s) for s in q_sh),
                "k_shape": k_out_sh,
                "v_shape": v_out_sh,
                "out_shape": tuple(int(s) for s in (*q_sh[:-2], n_q, d_v)),
                "aliased_qk": aliased_qk,
                "score_matrix_bytes": score_bytes,
                "eliminated_hbm_bytes": max(0.0, eliminated_score_hbm),
                "source": "manual_unfused_attention",
            }
        )
    return list(reversed(groups))
