"""Fusion planning: gemm adjoints."""
from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

from proofline.compiler.fusion.adjoints import (
    _backward_adjoint_op_name,
    _op_needs_input_for_dw,
)
from proofline.compiler.fusion.contracts import KernelContract, _fmt_mb, _fmt_shape
from proofline.compiler.fusion.passes import (
    AdjointGroup,
    BackwardProblem,
    Gradients,
    Primals,
    Replay,
    Resources,
)
from proofline.config import settings
from proofline.evidence._fp_bounds import infer_fp_error_bound
from proofline.graph.autodiff_bounds import (
    OpNode,
    _hong_kung_gemm_io,
)


def emit_gemm(
    group: AdjointGroup,
    gradients: Gradients,
    problem: BackwardProblem,
    resources: Resources,
    primals: Primals,
    replay: Replay,
) -> None:

    input_bound: float = settings("verify_ptx")["input_bound"]
    is_horiz = len(group.knodes) >= 2
    is_act_act = all(
        (not nd.attrs.get("is_linear", False))
        and (
            (isinstance(nd.attrs.get("act_gemm_operands"), (tuple, list)) and all(nd.attrs["act_gemm_operands"]))
            or (not nd.attrs.get("param_root_ids"))
        )
        for nd in group.knodes
    )
    any_w_grad = any(bool(nd.attrs.get("weight_requires_grad", False)) for nd in group.knodes)
    any_b_grad = any(bool(nd.attrs.get("bias_requires_grad", False)) for nd in group.knodes)
    if not any_w_grad and not any_b_grad and group.dw_kid is not None:
        any_w_grad = any(_op_needs_input_for_dw(nd) for nd in group.knodes)
    is_bias_only_dw = bool(group.dw_kid is not None and (not any_w_grad) and any_b_grad)
    has_nonunit_alpha = any(abs(float(nd.attrs.get("kw_alpha", 1.0)) - 1.0) > 1e-12 for nd in group.knodes)
    has_nonunit_beta = any(abs(float(nd.attrs.get("kw_beta", 1.0)) - 1.0) > 1e-12 for nd in group.knodes)
    alpha_vals = sorted({float(nd.attrs.get("kw_alpha", 1.0)) for nd in group.knodes})
    beta_vals = sorted({float(nd.attrs.get("kw_beta", 1.0)) for nd in group.knodes})

    # Exact reduction length K for dX: dense Conv2d/Conv3d uses (c_out // groups) * prod(kernel_size)!
    def _cublas_dx_k(nd_c: OpNode) -> int:
        if nd_c.kind == "conv" and not nd_c.attrs.get("is_pointwise_1x1", False):
            co = int(nd_c.attrs.get("c_out", 0) or 0)
            gr = max(1, int(nd_c.attrs.get("groups", 1) or 1))
            ks = nd_c.attrs.get("kernel_size") or ()
            kp = int(math.prod(int(d) for d in ks)) if ks else (int(nd_c.attrs.get("kh", 1) or 1) * int(nd_c.attrs.get("kw", 1) or 1))
            return (co // gr) * kp
        return int(nd_c.attrs.get("n", nd_c.attrs.get("c_out", 0)) or 0)

    n_sum = sum(_cublas_dx_k(nd) for nd in group.knodes)
    # Exact reduction length M for dW: Conv3d multiplies ALL spatial output dimensions (B * D_out * H_out * W_out)!
    m_red = 0
    if group.knodes:
        nd0 = group.knodes[0]
        if nd0.attrs.get("is_pointwise_1x1") or nd0.kind == "conv":
            osh0 = nd0.attrs.get("out_shape") or ()
            if len(osh0) >= 3:
                m_red = int(osh0[0]) * int(math.prod(int(d) for d in osh0[2:]))
            else:
                m_red = (
                    int(nd0.attrs.get("batch", 1) or 1)
                    * int(nd0.attrs.get("d_out", 1) or 1)
                    * int(nd0.attrs.get("h_out", 1) or 1)
                    * int(nd0.attrs.get("w_out", 1) or 1)
                )
        else:
            m_red = int(nd0.attrs.get("batch", 1) or 1) * int(nd0.attrs.get("m", 1) or 1)

    # Hong-Kung fast-memory I/O lower bound per GEMM contraction
    def _gemm_hk_for_node(nd_g: OpNode, n_contractions: int) -> float:
        if n_contractions <= 0 or nd_g.kind != "gemm":
            return 0.0
        b_g = int(nd_g.attrs.get("batch", 1) or 1)
        m_g = int(nd_g.attrs.get("m", 0) or 0)
        n_g = int(nd_g.attrs.get("n", 0) or 0)
        k_g = int(nd_g.attrs.get("k", 0) or 0)
        if m_g <= 0 or n_g <= 0 or k_g <= 0:
            return 0.0
        return float(n_contractions) * _hong_kung_gemm_io(
            m_g, n_g, k_g, b_g, int(max(1, round(problem.b_elem))), 0.0, resources.hbm_fast_bytes
        )

    if group.dx_kid is not None:
        remat_w_dx = replay.bwd_recompute_flops.get(group.dx_kid, 0.0)
        w_dx_tot = group.w_dx_raw + remat_w_dx
        saved_read_dx = replay.bwd_saved_read_bytes.get(group.dx_kid, 0.0)
        saved_lbls_dx = replay.bwd_saved_input_labels.get(group.dx_kid, [])
        buf_read_dx = primals.bwd_buf_read_bytes.get(group.dx_kid, 0.0)
        buf_lbls_dx = primals.bwd_buf_input_labels.get(group.dx_kid, [])
        if is_act_act:
            n_act_contractions = 0
            for nd_a in group.knodes:
                acg = nd_a.attrs.get("act_gemm_carries_grad")
                if isinstance(acg, (tuple, list)):
                    n_act_contractions += sum(1 for v in acg if v)
                else:
                    n_act_contractions += 2
            q_hk_dx = sum(_gemm_hk_for_node(nd_a, 2 if not isinstance(nd_a.attrs.get("act_gemm_carries_grad"), (tuple, list)) else sum(1 for v in nd_a.attrs["act_gemm_carries_grad"] if v)) for nd_a in group.knodes)
            comp_dx_hbm = group.out_b_tot + saved_read_dx + buf_read_dx + group.dx_grad_out_b + group.fanin_fused_extra_hbm
            hbm_dx_fused = max(comp_dx_hbm, q_hk_dx)
            hbm_dx_unfused = max(
                group.out_b_tot * float(max(1, n_act_contractions)) + saved_read_dx + buf_read_dx + group.dx_grad_out_b + group.fanin_unfused_extra_hbm,
                q_hk_dx,
            )
            dx_in_list = list(group.live_cots) + list(saved_lbls_dx) + list(buf_lbls_dx)
            dx_title = f"{group.fkc.title.replace(' (cuBLAS)', '')} ActxAct dA,dB (cuBLAS)"
            dx_notes = [
                f"Activation-by-activation GEMM backward ({n_act_contractions} contraction(s): dA=dY@B^T, dB=A^T@dY) "
                f"reading saved operands ({_fmt_mb(saved_read_dx)}) and writing gradients ({_fmt_mb(group.dx_grad_out_b)})."
            ]
        else:
            # Weight-bearing Linear / Conv dX = alpha * (dY @ W) (only weight bytes read, NOT bias!)
            w_only_read_b = sum(
                float(nd.attrs.get("weight_bytes", 0.0)) if "weight_bytes" in nd.attrs else float(nd.attrs.get("param_bytes", 0.0))
                for nd in group.knodes
            )
            if w_only_read_b <= 0.0:
                w_only_read_b = group.param_read_b
            q_hk_dx = sum(_gemm_hk_for_node(nd_l, 1) for nd_l in group.knodes)
            comp_dx_hbm = group.out_b_tot + w_only_read_b + buf_read_dx + group.dx_grad_out_b + group.fanin_fused_extra_hbm
            hbm_dx_fused = max(comp_dx_hbm, q_hk_dx)
            hbm_dx_unfused = max(
                group.out_b_tot
                + w_only_read_b
                + buf_read_dx
                + float(len(group.knodes)) * group.dx_grad_out_b
                + (2.0 * float(len(group.knodes) - 1) * group.dx_grad_out_b if is_horiz else 0.0)
                + group.fanin_unfused_extra_hbm,
                q_hk_dx,
            )
            dx_in_list = list(group.live_cots) + [f"W ({_fmt_mb(w_only_read_b)})"]
            if saved_lbls_dx:
                dx_in_list.extend(saved_lbls_dx)
            if buf_lbls_dx:
                dx_in_list.extend(buf_lbls_dx)
            dx_title = (
                f"Fused {len(group.knodes)}x Sibling dX GEMM (cuBLAS)" if is_horiz
                else (
                    f"{group.knodes[0].name} dX (cuBLAS)"
                    if len(group.fmeta["knodes"]) > len(group.knodes)
                    else f"{group.fkc.title.replace(' (cuBLAS)', '')} dX (cuBLAS)"
                )
            )
            dx_notes = [
                (
                    f"Fuses {len(group.knodes)} sibling backward gradients (e.g. [dQ,dK,dV]) into 1 cuBLAS dX GEMM, "
                    f"avoiding {len(group.knodes) - 1} redundant dX write+add passes."
                )
                if is_horiz
                else "Critical-path activation gradient dX = dY @ W on cuBLAS/CUTLASS Tensor Cores (no X activation save required)."
            ]

        t_dx_u = max(
            group.w_dx_raw / resources.f_tc,
            group.fanin_add_flops / resources.f_alu if group.fanin_add_flops > 0.0 else 0.0,
            hbm_dx_unfused / resources.bw,
            float(len(group.knodes) + group.fanin_extra_launches) * resources.tau_g,
        ) * 1e6
        t_dx_f = max(
            w_dx_tot / resources.f_tc,
            (remat_w_dx + group.fanin_add_flops) / resources.f_alu if (remat_w_dx + group.fanin_add_flops) > 0.0 else 0.0,
            hbm_dx_fused / resources.bw,
            resources.tau_g,
        ) * 1e6
        dx_regs = 72
        if has_nonunit_alpha:
            dx_notes.append(f"Preserves non-unit GEMM alpha={alpha_vals[0]:g} scaling in dX = alpha * dY @ W.")
        if group.dw_kid is not None:
            dx_notes.append(f"Overlappable with parallel parameter-gradient kernel {group.dw_kid} on an async stream.")
        for f_tid, f_cnt, f_ob in group.fanin_items:
            dx_notes.append(
                f"Fused residual gradient fan-in ({f_cnt} incoming branches for d_{f_tid}): "
                f"reads all {f_cnt} branches, performs {f_cnt - 1} elementwise adds, and eliminates "
                f"{2 * (f_cnt - 1)} HBM passes ({_fmt_mb(2 * (f_cnt - 1) * f_ob)})."
            )
        dx_fp_bnd: dict[str, Any]
        if has_nonunit_alpha:
            dx_fp_bnd = {
                "status": "unavailable",
                "kind": "gemm",
                "dtype": resources.safe_dt if resources.safe_dt is not None else str(problem.dtype),
                "reduction_len": n_sum,
                "reason": f"non-unit addmm/baddbmm alpha={alpha_vals[0]:g} requires scaled GEMM FP error template",
            }
        elif group.fanin_items:
            max_fi_dx = max(cnt for _t, cnt, _o in group.fanin_items)
            dx_fp_bnd = {
                "status": "unavailable",
                "kind": "gemm",
                "dtype": resources.safe_dt if resources.safe_dt is not None else str(problem.dtype),
                "reduction_len": n_sum,
                "reason": f"residual gradient fan-in (x{max_fi_dx}) widens cotangent interval beyond [-6, 6] and adds pre-GEMM rounding",
            }
        elif resources.safe_dt is not None and n_sum > 0 and not is_act_act:
            gb = infer_fp_error_bound("gemm", dtype=resources.safe_dt, accum_dtype="fp32", reduction_len=n_sum, input_bound=input_bound, atomic_writers=1)
            dx_fp_bnd = {
                "status": "available" if (gb["domain_valid"] and not gb["may_overflow"]) else "unavailable",
                "kind": "gemm",
                "dtype": gb["dtype"],
                "accum_dtype": gb["accum_dtype"],
                "reduction_len": n_sum,
                "input_bound": input_bound,
                "domain_valid": gb["domain_valid"],
                "may_overflow": gb["may_overflow"],
                "lo": gb["lo"],
                "hi": gb["hi"],
                "atol": gb["atol"],
                "rtol": gb["rtol"],
                "max_total_error": gb["max_total_error"],
                "permutation_invariant": False,
            }
        else:
            dx_fp_bnd = {
                "status": "unavailable",
                "reason": "actxact dual-contraction or reduction length unavailable",
                "dtype": str(problem.dtype),
            }

        dx_tile_cfg: dict[str, Any] = {
            "backend": "cuBLAS/CUTLASS Tensor Core",
            "horizontal_fused_dx": len(group.knodes),
        }
        if n_sum > 0:
            dx_tile_cfg["K"] = n_sum
        if has_nonunit_alpha:
            dx_tile_cfg["alpha"] = alpha_vals[0]
        if group.fanin_items:
            dx_tile_cfg["fused_grad_accum_inputs"] = [f"d_{t}" for t, _c, _o in group.fanin_items]

        dx_kc = KernelContract(
            kernel_id=group.dx_kid,
            title=dx_title,
            backend="cublas",
            op_ids=group.op_ids,
            op_names=[_backward_adjoint_op_name(nd, is_dw=False) for nd in group.knodes],
            inputs=dx_in_list,
            outputs=group.dx_out_labels,
            on_the_fly_recompute=replay.bwd_recompute_labels.get(group.dx_kid, []),
            tile_config=dx_tile_cfg,
            est_smem_kb=0.0,
            smem_limit_kb=float(problem.device.smem_per_sm_kb),
            est_regs_per_thread=dx_regs,
            est_occupancy_pct=50.0,
            register_spill_risk="high" if dx_regs > int(problem.max_regs_per_thread) else "low",
            infeasible=False,
            hbm_bytes_unfused=hbm_dx_unfused,
            hbm_bytes_fused=hbm_dx_fused,
            W_GFLOP=round((w_dx_tot + group.fanin_add_flops) / 1e9, 4),
            T_unfused_us=round(t_dx_u, 3),
            T_fused_us=round(t_dx_f, 3),
            notes=dx_notes,
            fp_error_bound=dx_fp_bnd,
        )
        gradients.bwd_kernels.append(
            {
                **asdict(dx_kc),
                "pass_type": "backward",
                "bwd_role": "dx",
                "critical_path": True,
                "overlappable_with": group.dw_kid,
                "fwd_kernel_id": group.kid,
            }
        )
        gradients.bwd_raw_work[group.dx_kid] = {
            "w_tc": group.w_dx_raw,
            "w_alu": remat_w_dx + group.fanin_add_flops,
            "w_sfu": 0.0,
            "w_tc_unfused": group.w_dx_raw,
            "w_alu_unfused": group.fanin_add_flops,
            "w_sfu_unfused": 0.0,
            "hbm_fused": hbm_dx_fused,
            "hbm_unfused": hbm_dx_unfused,
            "t_fused_us": t_dx_f,
            "t_unfused_us": t_dx_u,
        }

    if group.dw_kid is not None:
        remat_w_dw = replay.bwd_recompute_flops.get(group.dw_kid, 0.0)
        saved_read_dw = replay.bwd_saved_read_bytes.get(group.dw_kid, 0.0)
        saved_lbls_dw = replay.bwd_saved_input_labels.get(group.dw_kid, [])
        buf_read_dw = primals.bwd_buf_read_bytes.get(group.dw_kid, 0.0)
        buf_lbls_dw = primals.bwd_buf_input_labels.get(group.dw_kid, [])
        # Parallel dW receives raw incoming branch edges directly, so it pays its own fan-in read + adds!
        fanin_dw_extra = group.fanin_fused_extra_hbm
        fanin_dw_adds = group.fanin_add_flops
        fanin_dw_unfused = group.fanin_unfused_extra_hbm

        if is_bias_only_dw:
            # Per-bias reduction: `beta * sum_to_size(dY, bias_shape)` for EVERY trainable bias node!
            bias_nodes = [nd for nd in group.knodes if bool(nd.attrs.get("bias_requires_grad", False))] or group.knodes
            bias_red_specs: list[dict[str, Any]] = []
            dw_out_list = []
            red_lens_b: list[int] = []
            for idx_bn, nd_b in enumerate(bias_nodes):
                b_sh_i = tuple(int(s) for s in (nd_b.attrs.get("bias_shape") or ()))
                b_nb_i = float(nd_b.attrs.get("bias_bytes", 0) or 0)
                if b_nb_i <= 0.0:
                    b_nb_i = group.grad_param_b / float(max(1, len(bias_nodes)))
                osh_b = tuple(int(s) for s in (nd_b.attrs.get("out_shape") or ()))
                out_num_b = int(math.prod(osh_b)) if osh_b else max(1, m_red)
                b_num_i = int(math.prod(b_sh_i)) if b_sh_i else 1
                rlen_i = max(1, out_num_b // max(1, b_num_i))
                beta_i = float(nd_b.attrs.get("kw_beta", 1.0))
                red_lens_b.append(rlen_i)
                sh_tag_i = _fmt_shape(b_sh_i) if b_sh_i else "[]"
                out_tok_i = "dBias" if len(bias_nodes) == 1 else f"dBias_{idx_bn}"
                out_lbl_i = f"{out_tok_i} {sh_tag_i} ({_fmt_mb(b_nb_i)})"
                dw_out_list.append(out_lbl_i)
                bias_red_specs.append(
                    {
                        "output": out_tok_i,
                        "cotangent": f"d_t{nd_b.id}",
                        "bias_shape": list(b_sh_i),
                        "bias_bytes": int(round(b_nb_i)),
                        "reduction_len": rlen_i,
                        "beta": beta_i,
                        "formula": f"{beta_i:g} * sum_to_size(d_t{nd_b.id}, {list(b_sh_i)})" if abs(beta_i - 1.0) > 1e-12 else f"sum_to_size(d_t{nd_b.id}, {list(b_sh_i)})",
                    }
                )
            eff_bias_red = max(red_lens_b) if red_lens_b else max(1, m_red)
            w_dw_tot = group.w_dw_raw + remat_w_dw + fanin_dw_adds
            hbm_dw_fused = group.out_b_tot + group.grad_param_b + buf_read_dw + fanin_dw_extra
            hbm_dw_unfused = group.out_b_tot + group.grad_param_b + buf_read_dw + fanin_dw_unfused
            t_dw_u = max((group.w_dw_raw + fanin_dw_adds) / resources.f_alu, hbm_dw_unfused / resources.bw, float(len(group.knodes) + group.fanin_extra_launches) * resources.tau_g) * 1e6
            t_dw_f = max(w_dw_tot / resources.f_alu, hbm_dw_fused / resources.bw, resources.tau_g) * 1e6
            dw_regs = 32
            dw_backend_c = "triton_bias_reduce"
            beta_tag = f"{beta_vals[0]:g} * " if has_nonunit_beta else ""
            dw_title = f"Bias Gradient Reduction dBias = {beta_tag}sum_to_size(dY) ({group.kid})"
            dw_op_names_c = ["bias_grad_sum"]
            dw_in_list = list(group.live_cots) + list(buf_lbls_dw)
            dw_notes = [
                f"Frozen weight + trainable bias ({len(bias_nodes)} output(s)): computes {beta_tag}sum_to_size(dY, bias_shape) "
                f"into {', '.join(dw_out_list)} without saving X or running a weight GEMM."
            ]
            if has_nonunit_beta:
                dw_fp_bnd = {
                    "status": "unavailable",
                    "kind": "reduction",
                    "dtype": resources.safe_dt if resources.safe_dt is not None else str(problem.dtype),
                    "reduction_len": eff_bias_red,
                    "reason": f"non-unit addmm/baddbmm beta={beta_vals[0]:g} requires scaled bias reduction FP template",
                }
            elif group.fanin_items:
                dw_fp_bnd = {
                    "status": "unavailable",
                    "kind": "reduction",
                    "dtype": resources.safe_dt if resources.safe_dt is not None else str(problem.dtype),
                    "reduction_len": eff_bias_red,
                    "reason": "residual gradient fan-in widens cotangent interval beyond [-6, 6]",
                }
            elif len(set(red_lens_b)) > 1:
                dw_fp_bnd = {
                    "status": "unavailable",
                    "kind": "reduction",
                    "dtype": resources.safe_dt if resources.safe_dt is not None else str(problem.dtype),
                    "reduction_len": eff_bias_red,
                    "reason": "heterogeneous fused bias reduction lengths",
                }
            elif resources.safe_dt is not None and eff_bias_red > 0:
                rb_b = infer_fp_error_bound("reduction", dtype=resources.safe_dt, accum_dtype="fp32", reduction_len=eff_bias_red, input_bound=input_bound, atomic_writers=1)
                dw_fp_bnd = {
                    "status": "available" if (rb_b["domain_valid"] and not rb_b["may_overflow"]) else "unavailable",
                    "kind": "reduction",
                    "dtype": rb_b["dtype"],
                    "accum_dtype": rb_b["accum_dtype"],
                    "reduction_len": eff_bias_red,
                    "input_bound": input_bound,
                    "domain_valid": rb_b["domain_valid"],
                    "may_overflow": rb_b["may_overflow"],
                    "lo": rb_b["lo"],
                    "hi": rb_b["hi"],
                    "atol": rb_b["atol"],
                    "rtol": rb_b["rtol"],
                    "max_total_error": rb_b["max_total_error"],
                    "permutation_invariant": False,
                }
            else:
                dw_fp_bnd = {"status": "unavailable", "reason": "reduction length M unavailable", "dtype": str(problem.dtype)}
            dw_tile_cfg: dict[str, Any] = {
                "backend": "Triton bias reduction",
                "reduction_len": eff_bias_red,
                "bias_only": True,
                "bias_reductions": bias_red_specs,
            }
            if has_nonunit_beta:
                dw_tile_cfg["beta"] = beta_vals[0]
            if group.fanin_items:
                dw_tile_cfg["fused_grad_accum_inputs"] = [f"d_{t}" for t, _c, _o in group.fanin_items]
            dw_raw_tc, dw_raw_alu = 0.0, w_dw_tot
            dw_raw_tc_u, dw_raw_alu_u = 0.0, group.w_dw_raw + fanin_dw_adds
        else:
            w_dw_tot = group.w_dw_raw + remat_w_dw
            q_hk_dw = sum(_gemm_hk_for_node(nd_l, 1 if bool(nd_l.attrs.get("weight_requires_grad", True)) else 0) for nd_l in group.knodes)
            comp_dw_hbm = group.out_b_tot + saved_read_dw + buf_read_dw + group.grad_param_b + fanin_dw_extra
            hbm_dw_fused = max(comp_dw_hbm, q_hk_dw)
            hbm_dw_unfused = max(
                group.out_b_tot + float(len(group.knodes)) * group.seen_in_b + buf_read_dw + group.grad_param_b + fanin_dw_unfused,
                q_hk_dw,
            )
            t_dw_u = max(
                group.w_dw_raw / resources.f_tc,
                fanin_dw_adds / resources.f_alu if fanin_dw_adds > 0.0 else 0.0,
                hbm_dw_unfused / resources.bw,
                float(len(group.knodes) + group.fanin_extra_launches) * resources.tau_g,
            ) * 1e6
            t_dw_f = max(
                group.w_dw_raw / resources.f_tc,
                (remat_w_dw + fanin_dw_adds) / resources.f_alu if (remat_w_dw + fanin_dw_adds) > 0.0 else 0.0,
                hbm_dw_fused / resources.bw,
                resources.tau_g,
            ) * 1e6
            dw_regs = 72
            dw_backend_c = "cublas"
            dw_title = (
                f"Fused {len(group.knodes)}x Sibling dW GEMM (cuBLAS)" if is_horiz
                else (
                    f"{group.knodes[0].name} dW (cuBLAS)"
                    if len(group.fmeta["knodes"]) > len(group.knodes)
                    else f"{group.fkc.title.replace(' (cuBLAS)', '')} dW (cuBLAS)"
                )
            )
            dw_op_names_c = [_backward_adjoint_op_name(nd, is_dw=True) for nd in group.knodes]
            dw_in_list = list(group.live_cots) + list(saved_lbls_dw) + list(buf_lbls_dw)
            dw_out_list = [f"dW ({_fmt_mb(group.grad_param_b)})"]
            dw_notes = [
                "Parallel bypass weight gradient dW = dY^T @ X off the dX critical path (launch on async side stream)."
            ]
            if has_nonunit_alpha:
                dw_notes.append(f"Preserves non-unit GEMM alpha={alpha_vals[0]:g} scaling in dW = alpha * dY^T @ X.")
            if is_horiz:
                dw_notes.append(f"Shares single saved input X across {len(group.knodes)} fused sibling dW projections.")
            if group.dx_kid is not None:
                dw_notes.append(f"Overlappable with critical-path kernel {group.dx_kid}.")
            for f_tid, f_cnt, _f_ob in group.fanin_items:
                dw_notes.append(
                    f"Independently sums {f_cnt} incoming residual gradient branches for d_{f_tid} before dW contraction."
                )
            if has_nonunit_alpha or (any_b_grad and has_nonunit_beta):
                dw_fp_bnd = {
                    "status": "unavailable",
                    "kind": "gemm",
                    "dtype": resources.safe_dt if resources.safe_dt is not None else str(problem.dtype),
                    "reduction_len": m_red,
                    "reason": "non-unit addmm/baddbmm alpha/beta scaling requires scaled GEMM FP error template",
                }
            elif group.fanin_items:
                dw_fp_bnd = {
                    "status": "unavailable",
                    "kind": "gemm",
                    "dtype": resources.safe_dt if resources.safe_dt is not None else str(problem.dtype),
                    "reduction_len": m_red,
                    "reason": "residual gradient fan-in widens cotangent interval beyond [-6, 6]",
                }
            elif resources.safe_dt is not None and m_red > 0:
                gbw = infer_fp_error_bound("gemm", dtype=resources.safe_dt, accum_dtype="fp32", reduction_len=m_red, input_bound=input_bound, atomic_writers=1)
                dw_fp_bnd = {
                    "status": "available" if (gbw["domain_valid"] and not gbw["may_overflow"]) else "unavailable",
                    "kind": "gemm",
                    "dtype": gbw["dtype"],
                    "accum_dtype": gbw["accum_dtype"],
                    "reduction_len": m_red,
                    "input_bound": input_bound,
                    "domain_valid": gbw["domain_valid"],
                    "may_overflow": gbw["may_overflow"],
                    "lo": gbw["lo"],
                    "hi": gbw["hi"],
                    "atol": gbw["atol"],
                    "rtol": gbw["rtol"],
                    "max_total_error": gbw["max_total_error"],
                    "permutation_invariant": False,
                }
            else:
                dw_fp_bnd = {"status": "unavailable", "reason": "reduction length M unavailable", "dtype": str(problem.dtype)}
            dw_tile_cfg = {"backend": "cuBLAS/CUTLASS Tensor Core", "horizontal_fused_dw": len(group.knodes)}
            if m_red > 0:
                dw_tile_cfg["K"] = m_red
            if has_nonunit_alpha:
                dw_tile_cfg["alpha"] = alpha_vals[0]
            if any_b_grad and has_nonunit_beta:
                dw_tile_cfg["beta"] = beta_vals[0]
            if group.fanin_items:
                dw_tile_cfg["fused_grad_accum_inputs"] = [f"d_{t}" for t, _c, _o in group.fanin_items]
            dw_raw_tc, dw_raw_alu = group.w_dw_raw, remat_w_dw + fanin_dw_adds
            dw_raw_tc_u, dw_raw_alu_u = group.w_dw_raw, fanin_dw_adds

        dw_kc = KernelContract(
            kernel_id=group.dw_kid,
            title=dw_title,
            backend=dw_backend_c,
            op_ids=group.op_ids,
            op_names=dw_op_names_c,
            inputs=dw_in_list,
            outputs=dw_out_list,
            on_the_fly_recompute=replay.bwd_recompute_labels.get(group.dw_kid, []),
            tile_config=dw_tile_cfg,
            est_smem_kb=0.0,
            smem_limit_kb=float(problem.device.smem_per_sm_kb),
            est_regs_per_thread=dw_regs,
            est_occupancy_pct=50.0,
            register_spill_risk="high" if dw_regs > int(problem.max_regs_per_thread) else "low",
            infeasible=False,
            hbm_bytes_unfused=hbm_dw_unfused,
            hbm_bytes_fused=hbm_dw_fused,
            W_GFLOP=round((dw_raw_tc + dw_raw_alu) / 1e9, 4),
            T_unfused_us=round(t_dw_u, 3),
            T_fused_us=round(t_dw_f, 3),
            notes=dw_notes,
            fp_error_bound=dw_fp_bnd,
        )
        dw_dict = {
            **asdict(dw_kc),
            "pass_type": "backward",
            "bwd_role": "dw",
            "critical_path": False,
            "overlappable_with": group.dx_kid,
            "fwd_kernel_id": group.kid,
        }
        gradients.bwd_kernels.append(dw_dict)
        gradients.bwd_raw_work[group.dw_kid] = {
            "w_tc": dw_raw_tc,
            "w_alu": dw_raw_alu,
            "w_sfu": 0.0,
            "w_tc_unfused": dw_raw_tc_u,
            "w_alu_unfused": dw_raw_alu_u,
            "w_sfu_unfused": 0.0,
            "hbm_fused": hbm_dw_fused,
            "hbm_unfused": hbm_dw_unfused,
            "t_fused_us": t_dw_f,
            "t_unfused_us": t_dw_u,
        }
        gradients.dw_train_params_by_kid[group.dw_kid] = dict(group.seen_train_params_k)
        for prid, pnb in group.seen_train_params_k.items():
            gradients.dw_param_producers.setdefault(prid, []).append((dw_dict, pnb))
