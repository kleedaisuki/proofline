"""Fusion planning: render."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

from proofline.compiler.fusion.contracts import (
    _ensure_all_finite,
    _fmt_mb,
    _fmt_shape_mermaid,
    _sanitize_mermaid_label,
)
from proofline.compiler.fusion.passes import (
    Boundary,
    ForwardPlan,
    ForwardProblem,
    StepCost,
)


def render_plan(
    problem: ForwardProblem,
    forward: ForwardPlan,
    boundary: Boundary,
    cost: StepCost,
) -> dict[str, Any]:

    # 8. Build sanitized Mermaid `flowchart LR` diagram (every node & edge encoded via _sanitize_mermaid_label!)
    if not problem.include_backward:
        m_lines = ["flowchart LR"]
        if boundary.eval_cached:
            ec0 = boundary.eval_cached[0]
            cache_lbl = _sanitize_mermaid_label(
                f"Eval Static Cache footprint {_fmt_mb(ec0['cache_footprint_bytes'])}, "
                f"read {_fmt_mb(ec0['per_step_read_bytes'])}/step: "
                + ", ".join(ec0["op_names"][:3])
            )
            m_lines.append(f'    CACHE["{cache_lbl}"]')
        for kc in forward.contracts:
            extra = ""
            if kc.backend == "flash_attention":
                tc = kc.tile_config
                extra = f" / Br={tc['B_r']},Bc={tc['B_c']}" + (f",splitKV={tc['split_kv']}" if tc.get("split_kv", 1) > 1 else "")
            elif kc.backend == "triton_sram_2d_tile" and kc.tile_config.get("halo_radius", 0) > 0:
                tc = kc.tile_config
                extra = f" / tile {tc['BLOCK_H']}x{tc['BLOCK_W']} r={tc['halo_radius']} {kc.est_smem_kb:.0f}KB SMEM"
            if kc.infeasible:
                extra += " INFEASIBLE"
            safe_node_lbl = _sanitize_mermaid_label(f"{kc.kernel_id}: {kc.title}{extra}")
            m_lines.append(f'    {kc.kernel_id}["{safe_node_lbl}"]')
        if boundary.eval_cached:
            for pid, dst_k in forward.cache_consumer_edges:
                pnd = problem.by_id[pid]
                ob = float(pnd.attrs.get("out_bytes", 0.0))
                sh_m = _fmt_shape_mermaid(pnd.attrs.get("out_shape"))
                edge_lbl = _sanitize_mermaid_label(f"t{pid} {sh_m}, {_fmt_mb(ob)}, cached")
                m_lines.append(f'    CACHE -.->|"{edge_lbl}"| K{dst_k + 1}')
        for ce in boundary.cut_edges:
            sh_m = _fmt_shape_mermaid(ce["shape"])
            l2_tag = ", L2 est" if ce["l2_resident"] else ""
            edge_lbl = _sanitize_mermaid_label(f"{ce['tensor_id']} {sh_m}, {_fmt_mb(ce.get('bytes', ce['bytes_MB'] * 1e6))}{l2_tag}")
            arrow = "-.->" if ce["is_skip_bypass"] else "-->"
            m_lines.append(f'    {ce["src_kernel"]} {arrow}|"{edge_lbl}"| {ce["dst_kernel"]}')
        mermaid_str = "\n".join(m_lines)
    else:
        m_lines = ["flowchart LR", "    subgraph Forward"]
        if boundary.eval_cached:
            ec0 = boundary.eval_cached[0]
            cache_lbl = _sanitize_mermaid_label(
                f"Eval Static Cache footprint {_fmt_mb(ec0['cache_footprint_bytes'])}, "
                f"read {_fmt_mb(ec0['per_step_read_bytes'])}/step: "
                + ", ".join(ec0["op_names"][:3])
            )
            m_lines.append(f'        CACHE["{cache_lbl}"]')
        for kc in forward.contracts:
            extra = ""
            if kc.backend == "flash_attention":
                tc = kc.tile_config
                extra = f" / Br={tc['B_r']},Bc={tc['B_c']}"
            elif kc.backend == "triton_sram_2d_tile" and kc.tile_config.get("halo_radius", 0) > 0:
                tc = kc.tile_config
                extra = f" / tile {tc['BLOCK_H']}x{tc['BLOCK_W']} r={tc['halo_radius']} {kc.est_smem_kb:.0f}KB SMEM"
            if kc.infeasible:
                extra += " INFEASIBLE"
            safe_node_lbl = _sanitize_mermaid_label(f"{kc.kernel_id}: {kc.title}{extra}")
            m_lines.append(f'        {kc.kernel_id}["{safe_node_lbl}"]')
        if boundary.eval_cached:
            for pid, dst_k in forward.cache_consumer_edges:
                pnd = problem.by_id[pid]
                ob = float(pnd.attrs.get("out_bytes", 0.0))
                sh_m = _fmt_shape_mermaid(pnd.attrs.get("out_shape"))
                edge_lbl = _sanitize_mermaid_label(f"t{pid} {sh_m}, {_fmt_mb(ob)}, cached")
                m_lines.append(f'        CACHE -.->|"{edge_lbl}"| K{dst_k + 1}')
        for ce in boundary.cut_edges:
            sh_m = _fmt_shape_mermaid(ce["shape"])
            l2_tag = ", L2 est" if ce["l2_resident"] else ""
            edge_lbl = _sanitize_mermaid_label(f"{ce['tensor_id']} {sh_m}, {_fmt_mb(ce.get('bytes', ce['bytes_MB'] * 1e6))}{l2_tag}")
            arrow = "-.->" if ce["is_skip_bypass"] else "-->"
            m_lines.append(f'        {ce["src_kernel"]} {arrow}|"{edge_lbl}"| {ce["dst_kernel"]}')
        m_lines.append("    end")
        m_lines.append("    subgraph Backward")
        for bk in cost.backward_kernels:
            extra_b = f" {bk['bwd_role']}"
            if not bk["critical_path"]:
                extra_b += " parallel"
            if bk["infeasible"]:
                extra_b += " INFEASIBLE"
            safe_b_lbl = _sanitize_mermaid_label(f"{bk['kernel_id']}: {bk['title']} /{extra_b}")
            m_lines.append(f'        {bk["kernel_id"]}["{safe_b_lbl}"]')
        for be in cost.bwd_cut_edges:
            sh_m = _fmt_shape_mermaid(be["shape"])
            acc_tag = f", +accum x{be['fan_in_count']}" if be.get("grad_accum_fused") else ""
            edge_lbl = _sanitize_mermaid_label(f"{be['tensor_id']} {sh_m}, {_fmt_mb(be.get('bytes', be['bytes_MB'] * 1e6))}{acc_tag}")
            arrow = "-.->" if be["is_skip_bypass"] else "-->"
            m_lines.append(f'        {be["src_kernel"]} {arrow}|"{edge_lbl}"| {be["dst_kernel"]}')
        m_lines.append("    end")
        emitted_input_node = False
        for sa in cost.saved_activations:
            if sa["decision"] not in ("save_to_hbm", "lse_compact"):
                continue
            prod = str(sa["producer_kernel"])
            if prod == "INPUT" and not emitted_input_node:
                m_lines.append('    INPUT["Model Input"]')
                emitted_input_node = True
            sh_m = _fmt_shape_mermaid(sa["shape"])
            sa_lbl = _sanitize_mermaid_label(f"{sa['tensor_id']} {sh_m}, {_fmt_mb(sa['bytes'])}, {sa['decision']}")
            for dst_b in sa["consumer_bwd_kernels"]:
                m_lines.append(f'    {prod} -.->|"{sa_lbl}"| {dst_b}')
        mermaid_str = "\n".join(m_lines)

    # 9. Build D2K-Bench L1/L2/L3 Coding-Agent Prompt Spec (accurate traffic wording, zero overclaims!)
    if len(forward.contracts) == 0:
        traffic_desc = "0 runtime kernels (view-only or all static ops hoisted into eval cache)."
    elif cost.tot_hbm_after <= 0.0:
        traffic_desc = f"HBM {_fmt_mb(cost.tot_hbm_before)} -> {_fmt_mb(cost.tot_hbm_after)}."
    elif cost.tot_hbm_after < cost.tot_hbm_before:
        traffic_desc = f"HBM {_fmt_mb(cost.tot_hbm_before)} -> {_fmt_mb(cost.tot_hbm_after)} ({cost.tot_hbm_before / cost.tot_hbm_after:.2f}x traffic reduction)."
    elif cost.tot_hbm_after > cost.tot_hbm_before:
        traffic_desc = f"HBM {_fmt_mb(cost.tot_hbm_before)} -> {_fmt_mb(cost.tot_hbm_after)} ({cost.tot_hbm_after / max(cost.tot_hbm_before, 1.0):.2f}x traffic overhead from scratch/split buffers)."
    else:
        traffic_desc = f"HBM {_fmt_mb(cost.tot_hbm_before)} -> {_fmt_mb(cost.tot_hbm_after)} (1.00x, unchanged)."

    l1_lines = [
        f"- Model: `{problem.dag.name}` on `{problem.device.name}` (`{problem.dtype}`, eval_mode={bool(problem.eval_mode)}, phase={problem.phase}, status={cost.status})",
        f"- Heuristic partition: {len(problem.nodes)} traced ops -> {len(forward.contracts)} fused kernels; {traffic_desc}",
    ]
    if problem.include_backward and cost.training_step_summary is not None:
        ts = cost.training_step_summary
        l1_lines.append(
            f"- Joint Fwd+Bwd plan (recompute_policy={problem.recompute_policy}, acyclic={ts['all_kernels_acyclic']}): "
            f"{ts['n_fwd_kernels']} fwd + {ts['n_bwd_kernels']} bwd ({ts['n_bwd_dx_kernels']} dX critical, "
            f"{ts['n_bwd_dw_kernels']} dW parallel) | Total HBM {ts['total_hbm_unfused_mb']:.2f} -> "
            f"{ts['total_hbm_fused_mb']:.2f} MB ({ts['total_hbm_reduction_x']:.2f}x) | "
            f"Step {ts['t_step_unfused_us']:.1f} -> {ts['t_step_fused_us']:.1f} us ({ts['est_step_speedup_x']:.2f}x)."
        )
        l1_lines.append(
            f"- Activation rematerialization: store_all={ts['saved_activations_store_all_mb']:.3f} MB -> "
            f"planned={ts['saved_activations_planned_mb']:.3f} MB (saved={ts['activation_memory_saved_mb']:.3f} MB, "
            f"extra_recompute={ts['recompute_extra_gflop']:.4f} GFLOP, budget_exceeded={ts['memory_budget_exceeded']})."
        )
    elif not problem.eval_mode:
        l1_lines.append(
            "- Phase scope: forward training graph only (`.train()`, grad enabled); "
            "backward-pass GEMMs and saved-activation traffic are evaluated separately via `autodiff_bounds`."
        )
    if cost.any_infeasible:
        l1_lines.append(
            "- Feasibility gate: one or more kernels cannot fit SMEM/register residency limits; speedup estimate is suppressed to `0.0`."
        )
    if boundary.eval_cached:
        ec0 = boundary.eval_cached[0]
        l1_lines.append(
            f"- Eval-invariant precompute: hoist `{', '.join(ec0['op_names'])}` into cached static buffer "
            f"(footprint {_fmt_mb(ec0['cache_footprint_bytes'])}, per-step read {_fmt_mb(ec0['per_step_read_bytes'])}, "
            f"invalidate on `{ec0['invalidation_key']}`)."
        )
    if problem.warnings_list:
        for w_msg in problem.warnings_list[:4]:
            l1_lines.append(f"- Warning: {w_msg}")

    l2_lines = []
    if problem.include_backward:
        saved_names = [sa["tensor_id"] for sa in cost.saved_activations if sa["decision"] != "recompute_in_bwd"]
        remat_names = [sa["tensor_id"] for sa in cost.saved_activations if sa["decision"] == "recompute_in_bwd"]
        if len(forward.contracts) == 0 and len(cost.backward_kernels) == 0:
            l2_lines.append(
                "- Paired `torch.autograd.Function` contract: no runtime forward or backward compute kernels required "
                "(identity/view-only or non-differentiable graph)."
            )
        else:
            fwd_span = f"K1..K{len(forward.contracts)}" if len(forward.contracts) > 1 else ("K1" if len(forward.contracts) == 1 else "none")
            replay_kids = [bk["kernel_id"] for bk in cost.backward_kernels if bk.get("bwd_role") == "remat"]
            replay_kid_set = set(replay_kids)
            inline_remat_toks: list[str] = []
            for bk in cost.backward_kernels:
                if bk.get("bwd_role") == "remat":
                    continue
                for tok in bk.get("on_the_fly_recompute") or ():
                    base_tok = str(tok).split("(", 1)[0]
                    if base_tok in remat_names and base_tok not in inline_remat_toks:
                        inline_remat_toks.append(base_tok)
            if replay_kids:
                dep_chain = [
                    f"{e['src_kernel']} -> {e['dst_kernel']} ({e['tensor_id']})"
                    for e in cost.bwd_cut_edges
                    if e.get("src_kernel") in replay_kid_set
                ]
                remat_clause = (
                    f"launches standalone replay kernel(s) [{', '.join(replay_kids)}]"
                    + (f" ({'; '.join(dep_chain[:6])})" if dep_chain else "")
                    + (
                        f" plus inline on-the-fly recomputation of [{', '.join(inline_remat_toks)}]"
                        if inline_remat_toks
                        else ""
                    )
                )
            else:
                remat_clause = f"recomputes [{', '.join(remat_names) if remat_names else 'none'}] on the fly"
            dw_bks = [bk for bk in cost.backward_kernels if bk.get("bwd_role") == "dw"]
            has_overlapped_dw = any(bk.get("overlappable_with") for bk in dw_bks)
            if dw_bks and not has_overlapped_dw:
                dispatch_clause = "and dispatches critical-path `dX` kernels followed by serialized `dW` handoff kernels."
            elif not dw_bks:
                dispatch_clause = "and dispatches critical-path `dX` backward kernels (no trainable `dW` kernels required)."
            else:
                dispatch_clause = "and dispatches critical-path `dX` kernels overlapped with parallel-stream `dW` kernels."
            l2_lines.append(
                f"- Paired `torch.autograd.Function` contract: `forward(ctx, ...)` runs {fwd_span} and calls "
                f"`ctx.save_for_backward({', '.join(saved_names) if saved_names else ''})`; "
                f"`backward(ctx, grad_out)` {remat_clause} {dispatch_clause}"
            )
    for kc in forward.contracts:
        feas_tag = " | INFEASIBLE" if kc.infeasible else ""
        l2_lines.append(
            f"- {kc.kernel_id} [{kc.backend}] {kc.title} | tile={kc.tile_config} | "
            f"SMEM={kc.est_smem_kb:.1f}/{kc.smem_limit_kb:.0f} KB | est_regs={kc.est_regs_per_thread} | "
            f"est={kc.T_fused_us:.2f} us{feas_tag}"
        )
    if problem.include_backward and cost.backward_kernels:
        for bk in cost.backward_kernels:
            feas_tag = " | INFEASIBLE" if bk["infeasible"] else ""
            ov_tag = f" | overlap={bk['overlappable_with']}" if bk.get("overlappable_with") else ""
            l2_lines.append(
                f"- {bk['kernel_id']} [{bk['backend']}] ({bk['bwd_role']}, crit={bk['critical_path']}{ov_tag}) "
                f"{bk['title']} | tile={bk['tile_config']} | SMEM={bk['est_smem_kb']:.1f}/{bk['smem_limit_kb']:.0f} KB | "
                f"est_regs={bk['est_regs_per_thread']} | est={bk['T_fused_us']:.2f} us{feas_tag}"
            )
    if not l2_lines:
        l2_lines.append("- None (no runtime compute kernels required).")

    l3_lines = [
        f"- Guard register pressure <= {problem.max_regs_per_thread} regs/thread (inspect ptxas / Triton compiler metadata; split or tune num_warps if spilling).",
        "- Widen block/stride index arithmetic to `int64` (`pid.to(tl.int64) * stride`) to prevent signed int32 offset wraparound and 32-bit loop non-termination.",
        "- Guard online-softmax rescaling (`m - m_new`) against `-inf - (-inf) = NaN` when an entire masked tile block is `-inf`.",
        "- On Hopper/Blackwell PTX, insert `fence.proxy.async.shared::cta` between generic `st.shared` and async engines (`wgmma`/`tcgen05`/TMA), and guard `mbarrier.init` with a CTA-unique leader (`tid==0` or warp-0 `elect.sync`) plus `__syncwarp()` after `mbarrier.try_wait` before predicated TMA.",
    ]
    if problem.include_backward:
        l3_lines.extend(
            [
                "- Separate backward `dX` (critical path) from `dW` (parallel async stream) and skip `dW` / input `X` saving for frozen weights (`requires_grad=False`).",
                "- Enforce non-atomic `dQ`/`dW` guardrails: use deterministic `dQ` accumulation buffers for FlashAttention backward and separate 2-stage deterministic `triton_spatial_dw_reduce` for 2D spatial `dW` (never shove full-spatial `(B,H,W)` `atomicAdd` into 2D halo kernels).",
                "- Run PyTorch reference forward+backward numerical parity and `torch.autograd.gradcheck`, plus `proofline lint-triton` and `proofline verify-ptx` before GPU benchmarking.",
            ]
        )
    else:
        l3_lines.append(
            "- Run `proofline lint-triton` and `proofline verify-ptx` pre-flight, and enforce reference-vs-engine numerical parity (within dtype tolerance) before benchmarking."
        )
    l3_lines.append("- Measure wall-clock speedup on an idle GPU and decompose remaining gap with `proofline gap`.")

    d2k_prompt = (
        "### L1: Algorithmic & Memory Invariants\n"
        + "\n".join(l1_lines)
        + "\n\n### L2: Kernel Partition & SM Resource Contracts\n"
        + "\n".join(l2_lines)
        + "\n\n### L3: Low-Level Guardrails & Verification Gate\n"
        + "\n".join(l3_lines)
        + "\n\n### Topology Blueprint (Mermaid)\n```mermaid\n"
        + mermaid_str
        + "\n```\n"
    )

    result_payload: dict[str, Any] = {
        "status": cost.status,
        "phase": problem.phase,
        "model": problem.dag.name,
        "device": problem.device.name,
        "dtype": problem.dtype,
        "eval_mode": bool(problem.eval_mode),
        "n_ops_unfused": len(problem.nodes),
        "n_kernels_fused": len(forward.contracts),
        "n_flash_attention_kernels": sum(1 for c in forward.contracts if c.backend == "flash_attention"),
        "n_sram_2d_tile_kernels": sum(1 for c in forward.contracts if c.backend == "triton_sram_2d_tile"),
        "n_l2_resident_cut_edges": sum(1 for e in boundary.cut_edges if e["l2_resident"]),
        "HBM_unfused_MB": round(cost.tot_hbm_before / 1e6, 3),
        "HBM_fused_MB": round(cost.tot_hbm_after / 1e6, 3),
        "HBM_reduction_x": cost.hbm_red_x,
        "T_unfused_est_us": round(cost.tot_t_before, 2),
        "T_fused_est_us": round(cost.tot_t_after, 2),
        "est_speedup_x": cost.est_speedup_x,
        "eval_cached_subgraphs": boundary.eval_cached,
        "warnings": problem.warnings_list,
        "trace_error": None,
        "kernels": [asdict(c) for c in forward.contracts],
        "cut_edges": boundary.cut_edges,
        "backward_kernels": cost.backward_kernels,
        "bwd_cut_edges": cost.bwd_cut_edges,
        "saved_activations": cost.saved_activations,
        "training_step_summary": cost.training_step_summary,
        "mermaid": mermaid_str,
        "d2k_agent_prompt": d2k_prompt,
        "tensorlean_spec": None,
    }
    if problem.emit_tensorlean:
        from proofline.evidence.ptx_verify import emit_tensorlean_spec

        result_payload["tensorlean_spec"] = emit_tensorlean_spec(result_payload)

    return _ensure_all_finite(result_payload)
