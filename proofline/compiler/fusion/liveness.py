"""Fusion planning: liveness."""
from __future__ import annotations

from typing import Any

from proofline.compiler.fusion.adjoints import _node_primary_out_bytes
from proofline.compiler.fusion.contracts import _max_warps_per_sm
from proofline.compiler.fusion.passes import BackwardProblem, Liveness, Resources
from proofline.graph.autodiff_bounds import (
    OpNode,
)


def resource_limits(
    problem: BackwardProblem,
) -> Resources:

    from proofline.evidence._fp_bounds import _CANON_DTYPE

    f_tc = float(problem.device.peak_flops(problem.dtype))
    f_alu = float(problem.device.peak_flops("fp32"))
    f_sfu = float(problem.device.sfu_flops())
    bw = float(problem.device.BW)
    tau_g = float(problem.device.tau_graph)
    l2_b = float(problem.device.l2_bytes)
    smem_limit_b = float(problem.device.smem_per_sm_kb) * 1024.0
    max_warps_sm = float(_max_warps_per_sm(problem.device))
    reg_file_words = int(float(problem.device.regfile_per_sm_kb) * 1024.0 / 4.0)
    hbm_fast_bytes = max(float(problem.device.sram_bytes), float(problem.device.sm_sram_bytes))
    dt_key = str(problem.dtype).lower().strip()
    safe_dt = _CANON_DTYPE.get(dt_key)

    return Resources(
        bw=bw,
        f_alu=f_alu,
        f_sfu=f_sfu,
        f_tc=f_tc,
        hbm_fast_bytes=hbm_fast_bytes,
        l2_b=l2_b,
        max_warps_sm=max_warps_sm,
        reg_file_words=reg_file_words,
        safe_dt=safe_dt,
        smem_limit_b=smem_limit_b,
        tau_g=tau_g,
    )


def analyze_liveness(
    problem: BackwardProblem,
) -> Liveness:
    out_nids_set: set[int] = problem.output_node_ids

    # Step 0: Exact reverse autodiff liveness walk from differentiable returned outputs ONLY
    live_bwd_nodes: set[int] = set()
    if problem.diff_output_node_ids is not None:
        seed_q = [int(nid) for nid in problem.diff_output_node_ids if int(nid) in problem.by_id]
    else:
        seed_q = [
            int(nid) for nid in out_nids_set
            if int(nid) in problem.by_id and (problem.by_id[int(nid)].requires_grad_in or problem.by_id[int(nid)].requires_grad_param)
        ]
    while seed_q:
        cur_nid = seed_q.pop()
        if cur_nid in live_bwd_nodes:
            continue
        cnd = problem.by_id.get(cur_nid)
        if cnd is None:
            continue
        if not (cnd.requires_grad_in or cnd.requires_grad_param):
            continue
        live_bwd_nodes.add(cur_nid)
        in_ps = cnd.attrs.get("input_parents")
        op_cg = cnd.attrs.get("operand_carries_grad")
        if in_ps is not None and op_cg is not None and len(in_ps) == len(op_cg):
            for p_nid, p_cg in zip(in_ps, op_cg):
                if p_nid is not None and p_cg and p_nid in problem.by_id and p_nid not in live_bwd_nodes:
                    seed_q.append(int(p_nid))
        elif cnd.requires_grad_in:
            for p_nid in cnd.parents:
                if p_nid in problem.by_id and p_nid not in live_bwd_nodes:
                    seed_q.append(int(p_nid))

    def _node_live_dx(nd: OpNode) -> bool:
        if nd.id not in live_bwd_nodes:
            return False
        op_cg = nd.attrs.get("operand_carries_grad")
        op_ip = nd.attrs.get("operand_is_param")
        op_ib = nd.attrs.get("operand_is_buffer")
        op_id = nd.attrs.get("operand_is_diff_dtype")
        if op_cg is not None and op_ip is not None and len(op_cg) == len(op_ip):
            for i_o in range(len(op_cg)):
                is_b = bool(op_ib[i_o]) if (op_ib is not None and i_o < len(op_ib)) else False
                is_d = bool(op_id[i_o]) if (op_id is not None and i_o < len(op_id)) else True
                if op_cg[i_o] and (not op_ip[i_o]) and (not is_b) and is_d:
                    return True
            return False
        return bool(nd.requires_grad_in)

    def _node_live_dw(nd: OpNode) -> bool:
        if nd.id not in live_bwd_nodes:
            return False
        op_tp = nd.attrs.get("operand_trainable_param")
        if op_tp is not None:
            return any(bool(v) for v in op_tp)
        return bool(nd.requires_grad_param)

    # Identify all forward cut tensor IDs (already materialized to HBM between forward kernels)
    cut_tensor_pids: set[int] = set()
    for ce in problem.cut_edges:
        t_s = str(ce.get("tensor_id", ""))
        if t_s.startswith("t") and t_s[1:].isdigit():
            cut_tensor_pids.add(int(t_s[1:]))
    externalized_pids: set[int] = cut_tensor_pids | out_nids_set
    diff_out_nids_set: set[int] = (
        {int(nid) for nid in problem.diff_output_node_ids if int(nid) in problem.by_id}
        if problem.diff_output_node_ids is not None
        else set(out_nids_set)
    )

    # Step 1: Decide which backward kernels (dX / prep / dW) exist for each forward kernel K_i
    n_fwd = len(problem.contracts)
    live_knodes_of: dict[int, list[OpNode]] = {}
    dx_kid_of: dict[int, str | None] = {}
    dx_terminal_kid_of: dict[int, str | None] = {}
    fa_operand_prods_of: dict[int, dict[str, Any]] = {}
    prep_kid_of: dict[int, str | None] = {}
    dw_kid_of: dict[int, str | None] = {}
    fwd_needs_dx: dict[int, bool] = {}
    fwd_needs_dw: dict[int, bool] = {}

    for fk_idx, fkc in enumerate(problem.contracts):
        fmeta = problem.fwd_meta_list[fk_idx]
        g_kind = str(fmeta["g_kind"])
        knodes_all: list[OpNode] = fmeta["knodes"]
        live_kn = [nd for nd in knodes_all if nd.id in live_bwd_nodes]
        live_knodes_of[fk_idx] = live_kn
        kid = fkc.kernel_id
        if g_kind == "flash_attention":
            has_grad = bool(live_kn) and any(_node_live_dx(nd) or _node_live_dw(nd) for nd in live_kn)
            attn_m = fmeta.get("meta") or {}
            is_empty = (
                int(attn_m.get("b_heads", 0)) == 0
                or int(attn_m.get("n_q", 0)) == 0
                or int(attn_m.get("n_kv", 0)) == 0
                or int(attn_m.get("d_v", 0)) == 0
            )
            fwd_needs_dx[fk_idx] = has_grad
            fwd_needs_dw[fk_idx] = False
            if has_grad:
                prep_kid_of[fk_idx] = None if is_empty else f"B_{kid}_prep"
                dx_kid_of[fk_idx] = f"B_{kid}_bwd"
                dx_terminal_kid_of[fk_idx] = f"B_{kid}_bwd"
            else:
                prep_kid_of[fk_idx] = None
                dx_kid_of[fk_idx] = None
                dx_terminal_kid_of[fk_idx] = None
            dw_kid_of[fk_idx] = None
            continue

        needs_dx = any(_node_live_dx(nd) for nd in live_kn)
        needs_dw = any(_node_live_dw(nd) for nd in live_kn)
        fwd_needs_dx[fk_idx] = needs_dx
        fwd_needs_dw[fk_idx] = needs_dw
        prep_kid_of[fk_idx] = None
        dx_kid_of[fk_idx] = f"B_{kid}_dx" if needs_dx else None
        dx_terminal_kid_of[fk_idx] = dx_kid_of[fk_idx]
        if needs_dw:
            if g_kind == "triton_sram_2d_tile":
                dw_kid_of[fk_idx] = f"B_{kid}_dw_reduce"
            else:
                dw_kid_of[fk_idx] = f"B_{kid}_dw"
        else:
            dw_kid_of[fk_idx] = None

    # Exact grad-carrying inter-kernel consumer edges `(src_k, dst_k, pid)` (ignores detached consumer edges!)
    grad_cut_edge_keys: set[tuple[int, int, int]] = set()
    for dst_idx in range(n_fwd):
        live_dst_nodes = live_knodes_of[dst_idx]
        if not live_dst_nodes:
            continue
        dst_all_ids = {nd.id for nd in problem.fwd_meta_list[dst_idx]["knodes"]}
        for nd in live_dst_nodes:
            in_ps = nd.attrs.get("input_parents")
            op_cg = nd.attrs.get("operand_carries_grad")
            op_ip = nd.attrs.get("operand_is_param") or ()
            op_ib = nd.attrs.get("operand_is_buffer") or ()
            if in_ps is not None and op_cg is not None and len(in_ps) == len(op_cg):
                for i_o, pid in enumerate(in_ps):
                    if pid is None or pid in dst_all_ids or pid in problem.eval_inv_ids:
                        continue
                    is_p = bool(op_ip[i_o]) if i_o < len(op_ip) else False
                    is_b = bool(op_ib[i_o]) if i_o < len(op_ib) else False
                    if (not is_p) and (not is_b) and op_cg[i_o]:
                        src_k = problem.node_to_out_kidx.get(int(pid))
                        if src_k is not None and src_k != dst_idx and int(pid) in live_bwd_nodes:
                            grad_cut_edge_keys.add((src_k, dst_idx, int(pid)))
            elif _node_live_dx(nd):
                for pid in nd.parents:
                    if pid in dst_all_ids or pid in problem.eval_inv_ids:
                        continue
                    src_k = problem.node_to_out_kidx.get(int(pid))
                    if src_k is not None and src_k != dst_idx and int(pid) in live_bwd_nodes:
                        grad_cut_edge_keys.add((src_k, dst_idx, int(pid)))

    def _live_cotangents_for_kernel(fk_i: int) -> tuple[list[str], float]:
        """Derive backward cotangent inputs strictly from live differentiable forward output slots (never checkpoints!)."""
        k_nodes = live_knodes_of[fk_i]
        c_lbls: list[str] = []
        c_bytes = 0.0
        for nd in k_nodes:
            is_diff_out = nd.id in diff_out_nids_set
            has_grad_cons = any(sk == fk_i and pid == nd.id for (sk, _dk, pid) in grad_cut_edge_keys)
            if is_diff_out or has_grad_cons:
                lbl = f"d_t{nd.id}"
                if lbl not in c_lbls:
                    c_lbls.append(lbl)
                    c_bytes += _node_primary_out_bytes(nd)
        if not c_lbls and k_nodes:
            nd_last = k_nodes[-1]
            c_lbls.append(f"d_t{nd_last.id}")
            c_bytes += _node_primary_out_bytes(nd_last)
        return c_lbls, c_bytes

    return Liveness(
        live_cotangents_for_kernel=_live_cotangents_for_kernel,
        node_live_dw=_node_live_dw,
        node_live_dx=_node_live_dx,
        dw_kid_of=dw_kid_of,
        dx_kid_of=dx_kid_of,
        dx_terminal_kid_of=dx_terminal_kid_of,
        externalized_pids=externalized_pids,
        fa_operand_prods_of=fa_operand_prods_of,
        grad_cut_edge_keys=grad_cut_edge_keys,
        live_knodes_of=live_knodes_of,
        n_fwd=n_fwd,
        prep_kid_of=prep_kid_of,
    )
