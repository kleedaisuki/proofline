"""Fusion planning: gradient kernels."""

from __future__ import annotations

from typing import Any

from proofline.compiler.fusion.adjoints import (
    _node_primary_out_bytes,
)
from proofline.compiler.fusion.attention_backward import (
    _solve_flash_attention_backward_contracts,
)
from proofline.compiler.fusion.gemm_adjoint import emit_gemm
from proofline.compiler.fusion.passes import (
    AdjointGroup,
    BackwardProblem,
    FanIn,
    Gradients,
    Liveness,
    Primals,
    Replay,
    Resources,
)
from proofline.compiler.fusion.spatial_adjoint import emit_spatial


def emit_gradients(
    problem: BackwardProblem,
    resources: Resources,
    live: Liveness,
    primals: Primals,
    replay: Replay,
    fan_in: FanIn,
) -> Gradients:

    # Step 5: Synthesize backward kernels in strict reverse topological order of forward contracts
    bwd_kernels: list[dict[str, Any]] = []
    bwd_cut_edges: list[dict[str, Any]] = []
    bwd_raw_work: dict[str, dict[str, float]] = {}
    dw_param_producers: dict[int, list[tuple[dict[str, Any], float]]] = {}
    dw_train_params_by_kid: dict[str, dict[int, float]] = {}
    dw_rolled_gated_only_fk: set[int] = set()

    # Include any explicit rematerialization replay kernels (`bwd_role="remat"`) and their edges
    if replay.replay_kernels_map:
        bwd_kernels.extend(replay.replay_kernels_map.values())
        bwd_cut_edges.extend(replay.replay_edges)
        bwd_raw_work.update(replay.replay_raw_work)

    gradients: Gradients = Gradients(
        bwd_cut_edges=bwd_cut_edges,
        bwd_kernels=bwd_kernels,
        bwd_raw_work=bwd_raw_work,
        dw_param_producers=dw_param_producers,
        dw_rolled_gated_only_fk=dw_rolled_gated_only_fk,
        dw_train_params_by_kid=dw_train_params_by_kid,
    )
    for fk_idx in range(live.n_fwd - 1, -1, -1):
        fkc = problem.contracts[fk_idx]
        fmeta = problem.fwd_meta_list[fk_idx]
        g_kind = str(fmeta["g_kind"])
        knodes = live.live_knodes_of[fk_idx]
        dx_kid = live.dx_kid_of[fk_idx]
        dw_kid = live.dw_kid_of[fk_idx]
        if (dx_kid is None and dw_kid is None) or not knodes:
            continue

        if g_kind == "flash_attention":
            fa_bwd_list, fa_edges, fa_raw_w, fa_prods = _solve_flash_attention_backward_contracts(
                fkc,
                fmeta.get("meta") or {},
                problem.device,
                problem.b_elem,
                problem.dtype,
                knodes,
                max_regs_per_thread=problem.max_regs_per_thread,
            )
            bwd_kernels.extend(fa_bwd_list)
            bwd_cut_edges.extend(fa_edges)
            bwd_raw_work.update(fa_raw_w)
            live.fa_operand_prods_of[fk_idx] = fa_prods
            live.dx_terminal_kid_of[fk_idx] = fa_prods.get("terminal") or dx_kid
            continue

        kid = fkc.kernel_id
        op_ids = [nd.id for nd in knodes]
        w_dx_raw = float(sum(nd.W_bwd_dx for nd in knodes))
        w_dw_raw = float(sum(nd.W_bwd_dw for nd in knodes))
        # Ensure pointwise ops with trainable params (e.g. `x ** p`) get nonzero compute work
        if dw_kid is not None and w_dw_raw <= 0.0:
            for nd in knodes:
                if live.node_live_dw(nd):
                    w_dw_raw += max(float(nd.W_fwd), _node_primary_out_bytes(nd) / max(problem.b_elem, 1.0))

        # Exact live differentiable cotangents & bytes (NEVER pull dead siblings or `[saved]` checkpoints!)
        live_cots, out_b_tot = live.live_cotangents_for_kernel(fk_idx)

        # Separate parameter read bytes (all weights read by dX) vs trainable parameter write bytes (dW ONLY!)
        seen_in_b = 0.0
        seen_pids_k: set[int] = set()
        seen_exts_k: set[tuple[Any, ...]] = set()
        seen_all_params_k: dict[int, float] = {}
        seen_train_params_k: dict[int, float] = {}
        fallback_p_k = 0.0
        in_set_k = set(op_ids)
        for nd in knodes:
            for ext in nd.attrs.get("external_inputs") or ():
                if ext.get("is_buffer"):
                    continue
                ek = (ext.get("root_id"), ext.get("byte_range"), ext.get("view_sig"))
                if ek not in seen_exts_k:
                    seen_exts_k.add(ek)
                    seen_in_b += float(ext.get("bytes", 0.0))
            for pid in nd.parents:
                if (
                    pid in in_set_k
                    or pid in seen_pids_k
                    or pid in problem.eval_inv_ids
                    or pid not in problem.by_id
                ):
                    continue
                seen_pids_k.add(pid)
                seen_in_b += _node_primary_out_bytes(problem.by_id[pid])
            prm = nd.attrs.get("param_root_bytes")
            if isinstance(prm, dict) and prm:
                for prid, pnb in prm.items():
                    seen_all_params_k[int(prid)] = max(seen_all_params_k.get(int(prid), 0.0), float(pnb))
            else:
                fallback_p_k += float(nd.attrs.get("param_bytes", 0.0))
            tprm = nd.attrs.get("trainable_param_root_bytes")
            if isinstance(tprm, dict) and tprm:
                for prid, pnb in tprm.items():
                    seen_train_params_k[int(prid)] = max(seen_train_params_k.get(int(prid), 0.0), float(pnb))
        param_read_b = sum(seen_all_params_k.values()) + fallback_p_k
        grad_param_b = (
            sum(seen_train_params_k.values())
            if seen_train_params_k
            else (param_read_b if dw_kid is not None else 0.0)
        )
        if seen_in_b <= 0.0 and knodes:
            seen_in_b = float(knodes[0].attrs.get("act_in_bytes", 0.0))

        # Exact differentiable dX output labels and bytes
        dx_out_labels, dx_grad_out_b, dx_has_ext_grad_out = fan_in.dx_output_labels_for_knodes(knodes, fkc)
        if dx_grad_out_b <= 0.0 and dx_has_ext_grad_out:
            dx_grad_out_b = seen_in_b

        # Fan-in residual gradient accumulation: fused consumer reads all k branches + performs (k-1)*N adds!
        fanin_items = fan_in.fwd_k_fanin_info.get(fk_idx, [])
        fanin_fused_extra_hbm = sum(float(cnt - 1) * ob_t for _tid, cnt, ob_t in fanin_items)
        fanin_add_flops = sum(
            float(cnt - 1) * (ob_t / max(problem.b_elem, 1.0)) for _tid, cnt, ob_t in fanin_items
        )
        fanin_unfused_extra_hbm = sum(3.0 * float(cnt - 1) * ob_t for _tid, cnt, ob_t in fanin_items)
        fanin_extra_launches = sum(cnt - 1 for _tid, cnt, _ob in fanin_items)

        group: AdjointGroup = AdjointGroup(
            fk_idx=fk_idx,
            kid=kid,
            fkc=fkc,
            fmeta=fmeta,
            g_kind=g_kind,
            knodes=knodes,
            dx_kid=dx_kid,
            dw_kid=dw_kid,
            op_ids=op_ids,
            live_cots=live_cots,
            seen_train_params_k=seen_train_params_k,
            dx_has_ext_grad_out=dx_has_ext_grad_out,
            dx_out_labels=dx_out_labels,
            fanin_items=fanin_items,
            fanin_extra_launches=fanin_extra_launches,
            w_dx_raw=w_dx_raw,
            w_dw_raw=w_dw_raw,
            out_b_tot=out_b_tot,
            param_read_b=param_read_b,
            grad_param_b=grad_param_b,
            seen_in_b=seen_in_b,
            dx_grad_out_b=dx_grad_out_b,
            fanin_fused_extra_hbm=fanin_fused_extra_hbm,
            fanin_add_flops=fanin_add_flops,
            fanin_unfused_extra_hbm=fanin_unfused_extra_hbm,
        )
        if g_kind == "cublas":
            emit_gemm(group, gradients, problem, resources, primals, replay)
        else:
            emit_spatial(group, gradients, problem, resources, primals, replay, live)
    return gradients
