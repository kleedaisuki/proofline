"""Fusion planning: joins."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

from proofline.compiler.fusion.contracts import KernelContract, _fmt_mb
from proofline.compiler.fusion.passes import (
    BackwardProblem,
    FanIn,
    Gradients,
    Liveness,
    Resources,
)
from proofline.compiler.fusion.policy import fits_l2


def join_parameter_gradients(
    problem: BackwardProblem,
    resources: Resources,
    gradients: Gradients,
) -> None:

    # Step 5b: Emit explicit parameter-root gradient join kernels whenever >= 2 dW kernels share a trainable parameter!
    # Accumulate ALL per-root partial outputs without overwriting earlier roots or non-shared parameter gradients!
    shared_p_idx = 0
    shared_prid_set = {prid for prid, pl in gradients.dw_param_producers.items() if len(pl) >= 2}
    p_dict_by_kid: dict[str, dict[str, Any]] = {}
    p_shared_part_outs: dict[str, list[str]] = {}
    for prid, prod_list in gradients.dw_param_producers.items():
        if len(prod_list) < 2:
            continue
        shared_p_idx += 1
        acc_kid = f"B_grad_accum_P{shared_p_idx}"
        pr_bytes = max(pnb for _, pnb in prod_list)
        n_parts = len(prod_list)
        w_acc = float(n_parts - 1) * max(1.0, pr_bytes / max(problem.b_elem, 1.0))
        hbm_acc = float(n_parts + 1) * pr_bytes
        t_acc_us = max(w_acc / resources.f_alu, hbm_acc / resources.bw, resources.tau_g) * 1e6
        part_in_lbls: list[str] = []
        for idx_p, (p_dict, _pnb) in enumerate(prod_list):
            p_kid_str = str(p_dict["kernel_id"])
            p_dict_by_kid[p_kid_str] = p_dict
            part_name = f"dW_part_P{shared_p_idx}_{idx_p}"
            part_lbl = f"{part_name} ({_fmt_mb(pr_bytes)})"
            part_in_lbls.append(part_lbl)
            p_shared_part_outs.setdefault(p_kid_str, []).append(part_lbl)
            gradients.bwd_cut_edges.append(
                {
                    "src_kernel": p_kid_str,
                    "dst_kernel": acc_kid,
                    "tensor_id": part_name,
                    "fwd_tensor_id": f"param_P{shared_p_idx}",
                    "shape": [],
                    "bytes": int(round(pr_bytes)),
                    "bytes_MB": round(pr_bytes / 1e6, 4),
                    "l2_resident": fits_l2(pr_bytes, resources.l2_b),
                    "is_skip_bypass": False,
                    "fan_in_count": n_parts,
                    "grad_accum_fused": False,
                    "saved_hbm_passes": 0,
                    "saved_hbm_MB": 0.0,
                }
            )
        acc_kc = KernelContract(
            kernel_id=acc_kid,
            title=f"Shared-Weight Gradient Accumulator (P{shared_p_idx}, {n_parts} uses)",
            backend="triton_grad_accum",
            op_ids=[],
            op_names=["shared_weight_grad_accum"],
            inputs=part_in_lbls,
            outputs=[f"dW_P{shared_p_idx} ({_fmt_mb(pr_bytes)})"],
            on_the_fly_recompute=[],
            tile_config={"n_partials": n_parts, "uses_global_atomic_add": False, "reduction_strategy": "deterministic_partial_sum"},
            est_smem_kb=0.0,
            smem_limit_kb=float(problem.device.smem_per_sm_kb),
            est_regs_per_thread=32,
            est_occupancy_pct=100.0,
            register_spill_risk="low",
            infeasible=False,
            hbm_bytes_unfused=hbm_acc,
            hbm_bytes_fused=hbm_acc,
            W_GFLOP=round(w_acc / 1e9, 4),
            T_unfused_us=round(t_acc_us, 3),
            T_fused_us=round(t_acc_us, 3),
            notes=[f"Deterministically sums {n_parts} partial weight gradients for shared parameter root P{shared_p_idx} ({_fmt_mb(pr_bytes)})."],
            fp_error_bound={"status": "unavailable", "kind": "grad_accum", "dtype": str(problem.dtype), "reduction_len": n_parts},
        )
        gradients.bwd_kernels.append(
            {
                **asdict(acc_kc),
                "pass_type": "backward",
                "bwd_role": "grad_accum",
                "critical_path": False,
                "overlappable_with": None,
                "fwd_kernel_id": str(prod_list[0][0]["fwd_kernel_id"]),
            }
        )
        gradients.bwd_raw_work[acc_kid] = {
            "w_tc": 0.0,
            "w_alu": w_acc,
            "w_sfu": 0.0,
            "w_tc_unfused": 0.0,
            "w_alu_unfused": w_acc,
            "w_sfu_unfused": 0.0,
            "hbm_fused": hbm_acc,
            "hbm_unfused": hbm_acc,
            "t_fused_us": t_acc_us,
            "t_unfused_us": t_acc_us,
        }

    # Finalize multi-root shared parameter producer outputs (preserving every partial + any unshared parameter gradient!)
    for p_kid_str, part_outs in p_shared_part_outs.items():
        p_dict = p_dict_by_kid[p_kid_str]
        unshared_b = sum(
            pnb for prid, pnb in gradients.dw_train_params_by_kid.get(p_kid_str, {}).items() if prid not in shared_prid_set
        )
        final_outs = list(part_outs)
        if unshared_b > 0.0:
            final_outs.append(f"dW_unshared ({_fmt_mb(unshared_b)})")
        p_dict["outputs"] = final_outs



def route_cotangents(
    problem: BackwardProblem,
    resources: Resources,
    live: Liveness,
    fan_in: FanIn,
    gradients: Gradients,
) -> None:
    fwd_tensor_consumers: dict[tuple[str, str], list[dict[str, Any]]] = fan_in.fwd_tensor_consumers

    # Step 6: Build reverse gradient `bwd_cut_edges` strictly from grad-carrying consumer edges + per-operand FA routing!
    bwd_out_tokens_by_kid: dict[str, set[str]] = {}
    for bk in gradients.bwd_kernels:
        toks_bk: set[str] = set()
        for o_s in bk.get("outputs") or ():
            head_o = str(o_s).strip().split()[0]
            toks_bk.add(head_o)
            toks_bk.add(head_o.split("[", 1)[0])
        bwd_out_tokens_by_kid[str(bk["kernel_id"])] = toks_bk

    def _fa_roles_for_parent(dst_idx_fa: int, target_pid: int) -> list[str]:
        fmeta_fa = problem.fwd_meta_list[dst_idx_fa]
        attn_m = fmeta_fa.get("meta") or {}
        src_type = str(attn_m.get("source", ""))
        roles_hit: list[str] = []
        if src_type == "native_sdpa":
            anc_id = attn_m.get("anchor_id")
            anc_nd = problem.by_id.get(int(anc_id)) if anc_id is not None else None
            dst_all_ids = {nd.id for nd in fmeta_fa["knodes"]}

            def _anc_reaches(start_p: int | None) -> bool:
                if start_p is None:
                    return False
                q_r = [int(start_p)]
                seen_r: set[int] = set()
                while q_r:
                    cp = q_r.pop()
                    if cp == target_pid:
                        return True
                    if cp in seen_r:
                        continue
                    seen_r.add(cp)
                    if cp in dst_all_ids and cp in problem.by_id:
                        q_r.extend(problem.by_id[cp].parents)
                return False

            if anc_nd is not None:
                in_ps_a = anc_nd.attrs.get("input_parents") or ()
                if str(attn_m.get("layout", "bhsd")) == "qkvpacked":
                    if len(in_ps_a) >= 1 and _anc_reaches(in_ps_a[0]):
                        return ["q", "k"]
                else:
                    slot_names = ("q", "k", "v", "mask")
                    for s_i, r_nm in enumerate(slot_names):
                        if s_i < len(in_ps_a) and _anc_reaches(in_ps_a[s_i]):
                            roles_hit.append(r_nm)
        else:
            if target_pid in (attn_m.get("q_parent_ids") or ()):
                roles_hit.append("q")
            if target_pid in (attn_m.get("k_parent_ids") or ()):
                roles_hit.append("k")
            if target_pid in (attn_m.get("v_parent_ids") or ()):
                roles_hit.append("v")
            if target_pid in (attn_m.get("mask_parent_ids") or ()):
                roles_hit.append("mask")
        return roles_hit

    seen_bwd_edges: set[tuple[str, str, str]] = set()
    credited_fanin: set[tuple[str, str]] = set()
    for ce in reversed(problem.cut_edges):
        src_f = str(ce["src_kernel"])
        dst_f = str(ce["dst_kernel"])
        tid_f = str(ce["tensor_id"])
        if not (src_f.startswith("K") and dst_f.startswith("K")):
            continue
        try:
            src_idx = int(src_f[1:]) - 1
            dst_idx = int(dst_f[1:]) - 1
        except ValueError:
            continue
        if not (0 <= src_idx < live.n_fwd and 0 <= dst_idx < live.n_fwd):
            continue
        # Only emit reverse cotangent edge when `dst_idx` genuinely consumes `pid` on a grad-carrying operand edge!
        if tid_f.startswith("t") and tid_f[1:].isdigit():
            pid_int = int(tid_f[1:])
            if (src_idx, dst_idx, pid_int) not in live.grad_cut_edge_keys:
                continue
        else:
            pid_int = -1

        # Determine exact backward source kernel(s) that write `d_{tid_f}`!
        bwd_srcs: list[str] = []
        if str(problem.fwd_meta_list[dst_idx]["g_kind"]) == "flash_attention" and dst_idx in live.fa_operand_prods_of:
            prods_fa = live.fa_operand_prods_of[dst_idx]
            hit_roles = _fa_roles_for_parent(dst_idx, pid_int) if pid_int >= 0 else []
            for r_nm in hit_roles:
                pk_r = prods_fa.get(r_nm, "")
                if pk_r and pk_r not in bwd_srcs:
                    bwd_srcs.append(pk_r)
            if not bwd_srcs and pid_int < 0:
                term_r = prods_fa.get("terminal", "")
                if term_r:
                    bwd_srcs.append(term_r)
        else:
            cand_src = live.dx_terminal_kid_of.get(dst_idx) or live.dx_kid_of.get(dst_idx)
            if cand_src is not None:
                # Verify `cand_src` actually emits `d_{tid_f}`!
                if f"d_{tid_f}" in bwd_out_tokens_by_kid.get(cand_src, set()):
                    bwd_srcs.append(cand_src)

        if not bwd_srcs:
            continue

        fan_in_count: int = len(fwd_tensor_consumers.get((src_f, tid_f), (ce,)))
        ob_e = float(ce.get("bytes", float(ce["bytes_MB"]) * 1e6))
        bwd_dsts: list[str] = []
        if live.prep_kid_of.get(src_idx):
            bwd_dsts.append(str(live.prep_kid_of[src_idx]))
        if live.dx_kid_of.get(src_idx):
            bwd_dsts.append(str(live.dx_kid_of[src_idx]))
        if live.dw_kid_of.get(src_idx) and src_idx not in gradients.dw_rolled_gated_only_fk:
            bwd_dsts.append(str(live.dw_kid_of[src_idx]))
        primary_fanin_dst = live.dx_kid_of.get(src_idx) or live.dw_kid_of.get(src_idx)
        fa_packed_slices = (
            live.fa_operand_prods_of[dst_idx].get("_packed_edge_slices")
            if (str(problem.fwd_meta_list[dst_idx]["g_kind"]) == "flash_attention" and dst_idx in live.fa_operand_prods_of)
            else None
        )
        bwd_dict_by_kid_c = {bk["kernel_id"]: bk for bk in gradients.bwd_kernels}
        for bwd_src in bwd_srcs:
            if str(problem.fwd_meta_list[dst_idx]["g_kind"]) == "flash_attention" and bwd_src in bwd_dict_by_kid_c:
                tc_src = bwd_dict_by_kid_c[bwd_src].setdefault("tile_config", {})
                em_list = tc_src.setdefault("emitted_cotangent_tids", [])
                if f"d_{tid_f}" not in em_list:
                    em_list.append(f"d_{tid_f}")
            slice_info = (
                fa_packed_slices.get(bwd_src)
                if (isinstance(fa_packed_slices, dict) and len(bwd_srcs) >= 2)
                else None
            )
            edge_b = float(slice_info["bytes"]) if isinstance(slice_info, dict) else ob_e
            edge_sh = list(slice_info["shape"]) if isinstance(slice_info, dict) else list(ce["shape"])
            edge_l2 = fits_l2(edge_b, resources.l2_b) if isinstance(slice_info, dict) else bool(ce["l2_resident"])
            for bwd_dst in bwd_dsts:
                ek = (bwd_src, bwd_dst, f"d_{tid_f}")
                if ek in seen_bwd_edges:
                    continue
                seen_bwd_edges.add(ek)
                # Credit fan-in HBM savings strictly ONCE per (bwd_dst, fwd_tensor_id)!
                want_accum_credit = bool(
                    fan_in_count >= 2
                    and bwd_dst == primary_fanin_dst
                    and (bwd_dst, tid_f) not in credited_fanin
                )
                if want_accum_credit:
                    credited_fanin.add((bwd_dst, tid_f))
                edge_rec: dict[str, Any] = {
                    "src_kernel": bwd_src,
                    "dst_kernel": bwd_dst,
                    "tensor_id": f"d_{tid_f}",
                    "fwd_tensor_id": tid_f,
                    "shape": edge_sh,
                    "bytes": int(round(edge_b)),
                    "bytes_MB": round(edge_b / 1e6, 4),
                    "l2_resident": edge_l2,
                    "is_skip_bypass": bool(ce["is_skip_bypass"]),
                    "fan_in_count": fan_in_count,
                    "grad_accum_fused": want_accum_credit,
                    "saved_hbm_passes": int(2 * (fan_in_count - 1)) if want_accum_credit else 0,
                    "saved_hbm_MB": round((2.0 * (fan_in_count - 1) * ob_e) / 1e6, 4) if want_accum_credit else 0.0,
                }
                if isinstance(slice_info, dict):
                    edge_rec["packed_slice"] = str(slice_info["slice"])
                gradients.bwd_cut_edges.append(edge_rec)
