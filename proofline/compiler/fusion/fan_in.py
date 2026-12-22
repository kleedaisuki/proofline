"""Fusion planning: fan in."""
from __future__ import annotations

from typing import Any

from proofline.compiler.fusion.adjoints import _node_primary_out_bytes
from proofline.compiler.fusion.contracts import KernelContract
from proofline.compiler.fusion.passes import BackwardProblem, FanIn, Liveness, Primals
from proofline.graph.autodiff_bounds import (
    OpNode,
)


def analyze_fan_in(
    problem: BackwardProblem,
    live: Liveness,
    primals: Primals,
) -> FanIn:

    # Step 4: Analyze grad-carrying forward cut edges ONLY to compute multi-branch residual fan-in counts!
    fwd_tensor_consumers: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ce in problem.cut_edges:
        sf = str(ce["src_kernel"])
        df = str(ce["dst_kernel"])
        tf = str(ce["tensor_id"])
        if sf.startswith("K") and df.startswith("K") and tf.startswith("t") and tf[1:].isdigit():
            try:
                sk_i = int(sf[1:]) - 1
                dk_i = int(df[1:]) - 1
                p_i = int(tf[1:])
            except ValueError:
                continue
            if (sk_i, dk_i, p_i) in live.grad_cut_edge_keys:
                fwd_tensor_consumers.setdefault((sf, tf), []).append(ce)

    fwd_k_fanin_info: dict[int, list[tuple[str, int, float]]] = {}
    for (src_kid_str, tid_str), edges_for_t in fwd_tensor_consumers.items():
        if len(edges_for_t) >= 2 and src_kid_str.startswith("K"):
            try:
                src_idx = int(src_kid_str[1:]) - 1
            except ValueError:
                continue
            if 0 <= src_idx < live.n_fwd:
                ob_t = float(edges_for_t[0].get("bytes", float(edges_for_t[0]["bytes_MB"]) * 1e6))
                fwd_k_fanin_info.setdefault(src_idx, []).append((tid_str, len(edges_for_t), ob_t))

    # Helper to compute exact differentiable gradient output labels for a backward dX kernel
    def _dx_output_labels_for_knodes(k_nodes: list[OpNode], fkc_obj: KernelContract) -> tuple[list[str], float, bool]:
        in_set_l = {nd.id for nd in k_nodes}
        out_lbls: list[str] = []
        seen_lbls: set[str] = set()
        grad_out_b = 0.0
        seen_pids_g: set[int] = set()
        seen_exts_g: set[tuple[Any, ...]] = set()
        for nd in k_nodes:
            in_ps = nd.attrs.get("input_parents") or ()
            op_cg = nd.attrs.get("operand_carries_grad") or ()
            op_ip = nd.attrs.get("operand_is_param") or ()
            op_ib = nd.attrs.get("operand_is_buffer") or ()
            op_id = nd.attrs.get("operand_is_diff_dtype") or ()
            op_rids = nd.attrs.get("operand_root_ids") or ()
            op_bs = nd.attrs.get("operand_bytes") or ()
            if in_ps and len(op_cg) == len(in_ps):
                for i_o, p_nid in enumerate(in_ps):
                    is_p = bool(op_ip[i_o]) if i_o < len(op_ip) else False
                    is_b = bool(op_ib[i_o]) if i_o < len(op_ib) else False
                    is_d = bool(op_id[i_o]) if i_o < len(op_id) else True
                    if is_p or is_b or (not is_d) or (not op_cg[i_o]):
                        continue
                    if p_nid is not None:
                        if p_nid in in_set_l or p_nid in problem.eval_inv_ids or p_nid not in problem.by_id:
                            continue
                        if p_nid not in seen_pids_g:
                            seen_pids_g.add(p_nid)
                            lbl = f"d_t{p_nid}"
                            if lbl not in seen_lbls:
                                seen_lbls.add(lbl)
                                out_lbls.append(lbl)
                            grad_out_b += _node_primary_out_bytes(problem.by_id[p_nid])
                    else:
                        trid = op_rids[i_o] if i_o < len(op_rids) else None
                        m_ext = None
                        for ext in nd.attrs.get("external_inputs") or ():
                            if ext.get("is_buffer") or not ext.get("is_diff_dtype", True):
                                continue
                            if trid is not None and ext.get("root_id") == trid:
                                m_ext = ext
                                break
                        if m_ext is not None:
                            ek = (m_ext.get("root_id"), m_ext.get("byte_range"), m_ext.get("view_sig"))
                            if ek not in seen_exts_g:
                                seen_exts_g.add(ek)
                                etid = primals.get_ext_tid(m_ext)
                                lbl = f"d_{etid}"
                                if lbl not in seen_lbls:
                                    seen_lbls.add(lbl)
                                    out_lbls.append(lbl)
                                grad_out_b += float(m_ext.get("bytes", 0.0))
                        else:
                            nb_o = float(op_bs[i_o]) if i_o < len(op_bs) else 0.0
                            lbl = f"d_x{i_o}" if i_o > 0 else "d_x"
                            if lbl not in seen_lbls:
                                seen_lbls.add(lbl)
                                out_lbls.append(lbl)
                            grad_out_b += nb_o
        has_ext_grad_out = bool(out_lbls)
        if not out_lbls:
            out_lbls = [f"d_{i.split()[0]}" for i in fkc_obj.inputs]
        return out_lbls, grad_out_b, has_ext_grad_out

    return FanIn(
        dx_output_labels_for_knodes=_dx_output_labels_for_knodes,
        fwd_k_fanin_info=fwd_k_fanin_info,
        fwd_tensor_consumers=fwd_tensor_consumers,
    )
