"""Fusion planning: spatial adjoints."""
from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

from proofline.compiler.fusion.adjoints import (
    _backward_adjoint_op_name,
    _node_primary_out_bytes,
    _op_needs_param_for_dw,
)
from proofline.compiler.fusion.contracts import KernelContract, _fmt_mb, _fmt_shape
from proofline.compiler.fusion.passes import (
    AdjointGroup,
    BackwardProblem,
    Gradients,
    Liveness,
    Primals,
    Replay,
    Resources,
)
from proofline.compiler.fusion.policy import (
    SpatialSearch,
    fits_l2,
    register_risk,
    spatial_search,
)
from proofline.compiler.fusion.roles import _NORM_TOKENS, _is_fft_op
from proofline.compiler.fusion.spatial import BackwardTile, _solve_2d_sram_tile_backward
from proofline.graph.autodiff_bounds import (
    OpNode,
)
from proofline.hardware.arch_specs import ArchCapability, get_arch_capability


def emit_spatial(
    group: AdjointGroup,
    gradients: Gradients,
    problem: BackwardProblem,
    resources: Resources,
    primals: Primals,
    replay: Replay,
    live: Liveness,
) -> None:

    # ---- Branch 2: 2D Overlapped SRAM Halo / DWConv + Pointwise / Global FFT / Barrier / Triton Fused ----
    fwd_tile = group.fmeta.get("tile_info") or {}
    policy: SpatialSearch = spatial_search()
    cap: ArchCapability = get_arch_capability(problem.device)
    bwd_tile: BackwardTile
    if group.g_kind == "triton_sram_2d_tile":
        bwd_tile = _solve_2d_sram_tile_backward(
            group.knodes, problem.roles, problem.device, problem.b_elem, fwd_tile,
            max_regs_per_thread=problem.max_regs_per_thread,
            model=problem.spatial,
        )
    else:
        fwd_smem_b = float(group.fkc.est_smem_kb) * 1024.0
        register_limit: int = cap.max_regs_per_thread_hw
        bwd_smem_b: float = fwd_smem_b * policy.backward_smem_scale
        raw_bwd_regs: int = policy.backward_registers(group.fkc.est_regs_per_thread)
        threads_b: int = policy.threads(cap.warp_size, cap.max_threads_per_cta)
        max_c_reg = 0 if raw_bwd_regs > register_limit else (resources.reg_file_words // max(1, raw_bwd_regs * threads_b))
        max_c_smem = int(resources.smem_limit_b // max(1.0, bwd_smem_b)) if bwd_smem_b > 0.0 else max_c_reg
        res_c = min(max_c_reg, max_c_smem)
        b_infeas = bool(bwd_smem_b > resources.smem_limit_b or res_c <= 0 or raw_bwd_regs > register_limit)
        b_occ = 0.0 if b_infeas else min(100.0, 100.0 * float(res_c * (threads_b // cap.warp_size)) / resources.max_warps_sm)
        bwd_tile = {
            "has_spatial_2d": False,
            "tile_h": int(fwd_tile.get("tile_h", 1)),
            "tile_w": int(fwd_tile.get("tile_w", 1)),
            "tile_c": int(fwd_tile.get("tile_c", policy.max_pointwise_channels)),
            "req_in_h": int(fwd_tile.get("req_in_h", 1)),
            "req_in_w": int(fwd_tile.get("req_in_w", 1)),
            "halo_radius": int(fwd_tile.get("halo_radius", 0)),
            "rolled_loop_steps": int(fwd_tile.get("rolled_loop_steps", 1)),
            "halo_compute_overhead_pct": 0.0,
            "w_bwd_dx_eff": group.w_dx_raw,
            "est_smem_kb": round(bwd_smem_b / 1024.0, 2),
            "est_regs_per_thread": raw_bwd_regs,
            "est_occupancy_pct": round(b_occ, 1),
            "register_spill_risk": register_risk(raw_bwd_regs, problem.max_regs_per_thread, policy),
            "infeasible": b_infeas,
        }

    # Collect per-transform FFT adjoint descriptors (direction, dims, signal sizes, norm, parity, Hermitian weights)
    has_fft = any(_is_fft_op(nd) for nd in group.knodes)
    fft_nd_first = next((nd for nd in group.knodes if _is_fft_op(nd)), None)
    fft_ndim_k = int(fft_nd_first.attrs.get("fft_ndim", 2)) if fft_nd_first is not None else 2
    fft_norm_k = str(fft_nd_first.attrs.get("fft_norm", "backward")) if fft_nd_first is not None else "backward"
    fft_transforms_bwd: list[dict[str, Any]] = []
    for fnd in reversed(group.knodes):
        if _is_fft_op(fnd):
            fnm_l = fnd.name.lower()
            f_dir = str(
                fnd.attrs.get(
                    "fft_direction",
                    "r2c" if ("r2c" in fnm_l or "rfft" in fnm_l) else ("c2r" if ("c2r" in fnm_l or "irfft" in fnm_l) else "c2c"),
                )
            )
            f_dims = [int(d) for d in (fnd.attrs.get("fft_dims") or (-1,))]
            f_sig = [int(s) for s in (fnd.attrs.get("fft_signal_sizes") or ())]
            f_norm = str(fnd.attrs.get("fft_norm", "backward"))
            f_one = bool(fnd.attrs.get("fft_onesided", f_dir in ("r2c", "c2r")))
            f_even = bool(fnd.attrs.get("fft_last_dim_even", (f_sig[-1] % 2 == 0) if f_sig else True))
            adj_dir = "c2r" if f_dir == "r2c" else ("r2c" if f_dir == "c2r" else "c2c")
            if f_one:
                bin_w_desc = (
                    "DC=1, interior=2, Nyquist=1 (even N_last)"
                    if f_even
                    else "DC=1, interior=2, last_bin=2 (odd N_last)"
                )
            else:
                bin_w_desc = "uniform=1 (two-sided)"
            fft_transforms_bwd.append(
                {
                    "op_id": fnd.id,
                    "fwd_op": fnd.name,
                    "bwd_op": _backward_adjoint_op_name(fnd, is_dw=False),
                    "fwd_direction": f_dir,
                    "bwd_direction": adj_dir,
                    "dims": f_dims,
                    "signal_sizes": f_sig,
                    "norm": f_norm,
                    "onesided": f_one,
                    "last_dim_even": f_even,
                    "hermitian_bin_weights": bin_w_desc,
                }
            )

    # Collect upsample/resample geometry descriptors (mode, ndim, align_corners, scale_factors, support_radius)
    has_norm = any(any(tok in nd.name.lower() for tok in _NORM_TOKENS) for nd in group.knodes)
    has_resample = any(problem.roles[nd.id][0] in ("resample_up", "downsample_pool") for nd in group.knodes)
    resample_geom_list: list[dict[str, Any]] = []
    for rnd in group.knodes:
        if problem.roles[rnd.id][0] == "resample_up":
            u_m = str(rnd.attrs.get("upsample_mode", "bilinear"))
            u_nd = int(rnd.attrs.get("upsample_ndim", 2))
            in_sp_r = list(rnd.attrs.get("upsample_in_spatial") or ())
            out_sp_r = list(rnd.attrs.get("upsample_out_spatial") or ())
            if not in_sp_r and rnd.attrs.get("in_shapes") and len(rnd.attrs["in_shapes"][0]) >= 3:
                in_sp_r = [int(s) for s in rnd.attrs["in_shapes"][0][2:]]
            if not out_sp_r and rnd.attrs.get("out_shape") and len(rnd.attrs["out_shape"]) >= 3:
                out_sp_r = [int(s) for s in rnd.attrs["out_shape"][2:]]
            supp_r = 0 if "nearest" in u_m else (2 if "bicubic" in u_m else 1)
            scales_r = [round(float(o) / float(max(1, i)), 4) for i, o in zip(in_sp_r, out_sp_r)]
            resample_geom_list.append(
                {
                    "op_id": rnd.id,
                    "mode": u_m,
                    "ndim": u_nd,
                    "align_corners": rnd.attrs.get("align_corners", None),
                    "in_spatial": in_sp_r,
                    "out_spatial": out_sp_r,
                    "scale_factors": scales_r,
                    "support_radius": supp_r,
                }
            )

    def _is_cotangent_modifying_trailing_op(tnd: OpNode) -> bool:
        nm_t = tnd.name.lower()
        if _is_fft_op(tnd):
            return False
        if nm_t in ("add", "add_", "radd", "sub", "sub_", "clone", "contiguous", "_to_copy", "to", "alias", "detach"):
            return False
        return True

    dw_nodes_pre = [nd for nd in group.knodes if live.node_live_dw(nd)] if group.dw_kid is not None else []
    rolled_steps = int(bwd_tile.get("rolled_loop_steps", 1))
    needs_rolled_cotangents = bool(rolled_steps >= 2 and group.dx_kid is not None and group.dw_kid is not None)
    has_trailing_gate_after_conv = bool(
        needs_rolled_cotangents
        and dw_nodes_pre
        and any(_is_cotangent_modifying_trailing_op(tnd) for tnd in group.knodes if tnd.id > max(d.id for d in dw_nodes_pre))
    )
    single_gated_dw_nodes: list[OpNode] = (
        [
            d
            for d in dw_nodes_pre
            if any(_is_cotangent_modifying_trailing_op(tnd) for tnd in group.knodes if tnd.id > d.id)
        ]
        if (not needs_rolled_cotangents and group.dx_kid is not None and group.dw_kid is not None and dw_nodes_pre)
        else []
    )
    single_gated_items: list[tuple[str, str, list[int], float]] = [
        (
            f"d_t{gnd.id}",
            f"t{gnd.id}",
            list(gnd.attrs.get("out_shape", ())),
            max(0.0, _node_primary_out_bytes(gnd)),
        )
        for gnd in single_gated_dw_nodes
    ]
    all_dw_gated_single = bool(single_gated_items and len(single_gated_dw_nodes) == len(dw_nodes_pre))
    any_dw_depends_on_dx = bool(needs_rolled_cotangents or single_gated_items)
    all_dw_gated_from_dx = bool(has_trailing_gate_after_conv or all_dw_gated_single)

    rolled_cot_count = rolled_steps if has_trailing_gate_after_conv else (rolled_steps - 1 if needs_rolled_cotangents else 0)
    conv_step_sh = list(dw_nodes_pre[-1].attrs.get("out_shape", ())) if (needs_rolled_cotangents and dw_nodes_pre) else []
    rolled_cot_shape = [rolled_cot_count, *conv_step_sh] if needs_rolled_cotangents else []
    rolled_cot_bytes = (
        float(rolled_cot_count) * group.out_b_tot
        if needs_rolled_cotangents
        else float(sum(nb for _, _, _, nb in single_gated_items))
    )
    if all_dw_gated_from_dx:
        gradients.dw_rolled_gated_only_fk.add(group.fk_idx)

    if group.dx_kid is not None:
        if group.g_kind == "triton_sram_2d_tile":
            dx_backend = "triton_sram_2d_tile_bwd_dx"
        elif group.g_kind == "triton_global_fft" and has_fft:
            dx_backend = f"cuFFT_irfft{fft_ndim_k}"
        elif has_norm:
            dx_backend = "triton_norm_bwd"
        elif has_resample and not any(problem.roles[nd.id][0] == "spatial_stencil" for nd in group.knodes):
            dx_backend = "triton_resample_bwd"
        elif group.g_kind == "triton_global_barrier":
            dx_backend = "triton_global_barrier_bwd"
        else:
            dx_backend = "triton_fused_bwd"

        remat_w_dx = replay.bwd_recompute_flops.get(group.dx_kid, 0.0)
        w_dx_eff = float(bwd_tile["w_bwd_dx_eff"]) + remat_w_dx + group.fanin_add_flops
        saved_read_dx = replay.bwd_saved_read_bytes.get(group.dx_kid, 0.0)
        saved_lbls_dx = replay.bwd_saved_input_labels.get(group.dx_kid, [])
        buf_read_dx = primals.bwd_buf_read_bytes.get(group.dx_kid, 0.0)
        buf_lbls_dx = primals.bwd_buf_input_labels.get(group.dx_kid, [])
        is_gate_only_dx = bool((not group.dx_has_ext_grad_out) and all_dw_gated_single and not needs_rolled_cotangents)
        if is_gate_only_dx:
            min_gated_id = min(g.id for g in single_gated_dw_nodes)
            gate_p_roots: dict[int, float] = {}
            gate_p_fb = 0.0
            for gnd_t in group.knodes:
                if gnd_t.id <= min_gated_id:
                    continue
                prm_g = gnd_t.attrs.get("param_root_bytes")
                if isinstance(prm_g, dict) and prm_g:
                    for prid_g, pnb_g in prm_g.items():
                        gate_p_roots[int(prid_g)] = max(gate_p_roots.get(int(prid_g), 0.0), float(pnb_g))
                else:
                    gate_p_fb += float(gnd_t.attrs.get("param_bytes", 0.0))
            dx_param_read_b = sum(gate_p_roots.values()) + gate_p_fb
        else:
            dx_param_read_b = group.param_read_b
        # Internal saved forward writes are charged to the forward kernel, NEVER here!
        hbm_dx_fused = group.out_b_tot + group.dx_grad_out_b + dx_param_read_b + saved_read_dx + buf_read_dx + group.fanin_fused_extra_hbm + rolled_cot_bytes
        hbm_dx_unfused = float(sum(nd.Q_bwd_store for nd in group.knodes)) + buf_read_dx + group.fanin_unfused_extra_hbm
        hbm_dx_unfused = max(hbm_dx_unfused, group.out_b_tot + group.dx_grad_out_b + dx_param_read_b + buf_read_dx + replay.bwd_store_all_read_bytes.get(group.dx_kid, 0.0))

        t_dx_u = max((group.w_dx_raw + group.fanin_add_flops) / resources.f_alu, hbm_dx_unfused / resources.bw, float(len(group.knodes) + group.fanin_extra_launches) * resources.tau_g) * 1e6
        t_dx_f = max(w_dx_eff / resources.f_alu, hbm_dx_fused / resources.bw, resources.tau_g) * 1e6

        adj_ops_uniq: list[str] = []
        for nd in reversed(group.knodes):
            anm = _backward_adjoint_op_name(nd, is_dw=False)
            if anm not in adj_ops_uniq:
                adj_ops_uniq.append(anm)

        if dx_backend == "triton_sram_2d_tile_bwd_dx":
            loop_tag = f" k={rolled_steps - 1}..0" if rolled_steps >= 2 else ""
            dx_title = f"SRAM 2D-Tile Bwd dX{loop_tag} (r={bwd_tile['halo_radius']}): " + " + ".join(adj_ops_uniq[:4])
        elif dx_backend.startswith("cuFFT_"):
            dx_title = "Global/FFT Adjoint dX: " + " -> ".join(adj_ops_uniq[:4])
        elif dx_backend == "triton_norm_bwd":
            dx_title = "Norm Backward dX: " + " + ".join(adj_ops_uniq[:4])
        elif dx_backend == "triton_resample_bwd":
            dx_title = "Resample Adjoint dX: " + " + ".join(adj_ops_uniq[:4])
        else:
            dx_title = "Fused Triton Bwd dX: " + " + ".join(adj_ops_uniq[:4])

        dx_notes = []
        if bwd_tile["infeasible"]:
            dx_notes.append(
                f"INFEASIBLE: backward tile requires {bwd_tile['est_smem_kb']:.1f} KB SMEM "
                f"(limit {problem.device.smem_per_sm_kb:.1f} KB/SM) / {bwd_tile['est_regs_per_thread']} regs/thread (0.0% occupancy)."
            )
        elif dx_backend == "triton_sram_2d_tile_bwd_dx":
            dx_notes.append(
                f"Transposed 2D SRAM halo tile (dX={bwd_tile['tile_h']}x{bwd_tile['tile_w']}xC{bwd_tile['tile_c']}, "
                f"dY_tile={bwd_tile['req_in_h']}x{bwd_tile['req_in_w']}, halo={bwd_tile['halo_radius']}, "
                f"SMEM={bwd_tile['est_smem_kb']:.1f} KB) computes dX only."
            )
        if group.dw_kid is not None and dx_backend == "triton_sram_2d_tile_bwd_dx":
            dx_notes.append(
                f"Spatial dW reduction is strictly isolated into separate 2-stage deterministic kernel {group.dw_kid} "
                "(never executes full-spatial atomicAdd inside the 2D halo kernel)."
            )
        if needs_rolled_cotangents:
            gate_tag = "gated per-step convolution cotangents (including final activation gate)" if has_trailing_gate_after_conv else "reverse-time intermediate step cotangent(s)"
            dx_notes.append(
                f"Emits {rolled_cot_count} {gate_tag} {_fmt_shape(rolled_cot_shape)} ({_fmt_mb(rolled_cot_bytes)}) "
                f"to {group.dw_kid} for exact unrolled dW = sum_t (df_t/dW)^T g_t."
            )
        if has_resample:
            res_names = [anm for anm in adj_ops_uniq if "UpBwd" in anm or "pool" in anm]
            dx_notes.append(f"Linear resample/pool adjoint ({', '.join(res_names) or 'ResampleBwd'}) needs zero saved output activations.")
        if has_fft:
            dx_notes.append(
                f"Linear {fft_ndim_k}D FFT adjoint (norm={fft_norm_k}, {len(fft_transforms_bwd)} transform(s)) preserves "
                "per-transform dims/lengths/Hermitian bin multiplicities and Wirtinger conj(W) on complex multiplies."
            )
        if replay.bwd_recompute_labels.get(group.dx_kid):
            dx_notes.append(
                f"Recomputes cheap pointwise/halo intermediates in SRAM/regs: {', '.join(replay.bwd_recompute_labels[group.dx_kid][:6])}."
            )
        for f_tid, f_cnt, f_ob in group.fanin_items:
            dx_notes.append(
                f"Fused residual gradient fan-in ({f_cnt} incoming branches for d_{f_tid}): "
                f"reads all {f_cnt} branches, performs {f_cnt - 1} adds, and eliminates "
                f"{2 * (f_cnt - 1)} HBM passes ({_fmt_mb(2 * (f_cnt - 1) * f_ob)})."
            )

        dx_tile_cfg: dict[str, Any] = {
            "BLOCK_H": bwd_tile["tile_h"],
            "BLOCK_W": bwd_tile["tile_w"],
            "BLOCK_C": bwd_tile["tile_c"],
            "IN_TILE_H": bwd_tile["req_in_h"],
            "IN_TILE_W": bwd_tile["req_in_w"],
            "halo_radius": bwd_tile["halo_radius"],
            "halo_overhead_pct": bwd_tile["halo_compute_overhead_pct"],
            "transposed_halo": bool(dx_backend == "triton_sram_2d_tile_bwd_dx"),
            "uses_global_atomic_add": False,
        }
        if "tile_d" in bwd_tile and "req_in_d" in bwd_tile:
            dx_tile_cfg["BLOCK_D"] = bwd_tile["tile_d"]
            dx_tile_cfg["IN_TILE_D"] = bwd_tile["req_in_d"]
        if has_fft:
            dx_tile_cfg["fft_ndim"] = fft_ndim_k
            dx_tile_cfg["fft_norm"] = fft_norm_k
            dx_tile_cfg["fft_transforms"] = fft_transforms_bwd
        if resample_geom_list:
            dx_tile_cfg["resample_geometry"] = resample_geom_list
            dx_tile_cfg["upsample_mode"] = resample_geom_list[0]["mode"]
            dx_tile_cfg["upsample_ndim"] = resample_geom_list[0]["ndim"]
            if resample_geom_list[0]["align_corners"] is not None:
                dx_tile_cfg["align_corners"] = bool(resample_geom_list[0]["align_corners"])
        if group.fanin_items:
            dx_tile_cfg["fused_grad_accum_inputs"] = [f"d_{t}" for t, _c, _o in group.fanin_items]

        dx_inputs_b2 = list(group.live_cots)
        if dx_param_read_b > 0.0:
            dx_inputs_b2.append(f"W ({_fmt_mb(dx_param_read_b)})")
        if saved_lbls_dx:
            dx_inputs_b2.extend(saved_lbls_dx)
        if buf_lbls_dx:
            dx_inputs_b2.extend(buf_lbls_dx)
        dx_outputs_b2 = list(group.dx_out_labels) if (group.dx_has_ext_grad_out or not any_dw_depends_on_dx) else []
        if needs_rolled_cotangents:
            dx_tile_cfg["rolled_cotangent_steps"] = rolled_cot_count
            dx_tile_cfg["rolled_cotangent_gated"] = bool(has_trailing_gate_after_conv)
            dx_outputs_b2.append(
                f"d_steps_{group.kid}[0..{rolled_cot_count - 1}] {_fmt_shape(rolled_cot_shape)} ({_fmt_mb(rolled_cot_bytes)})"
            )
        elif single_gated_items:
            dx_tile_cfg["rolled_cotangent_steps"] = 1
            dx_tile_cfg["rolled_cotangent_gated"] = True
            dx_tile_cfg["gated_dw_cotangent_ids"] = [g_tid for g_tid, _, _, _ in single_gated_items]
            for g_tid, _g_ftid, g_sh, g_nb in single_gated_items:
                dx_outputs_b2.append(f"{g_tid} {_fmt_shape(g_sh)} ({_fmt_mb(g_nb)})")

        dx_kc = KernelContract(
            kernel_id=group.dx_kid,
            title=dx_title,
            backend=dx_backend,
            op_ids=group.op_ids,
            op_names=adj_ops_uniq,
            inputs=dx_inputs_b2,
            outputs=dx_outputs_b2,
            on_the_fly_recompute=replay.bwd_recompute_labels.get(group.dx_kid, [])[:8],
            tile_config=dx_tile_cfg,
            est_smem_kb=bwd_tile["est_smem_kb"],
            smem_limit_kb=float(problem.device.smem_per_sm_kb),
            est_regs_per_thread=bwd_tile["est_regs_per_thread"],
            est_occupancy_pct=bwd_tile["est_occupancy_pct"],
            register_spill_risk=bwd_tile["register_spill_risk"],
            infeasible=bwd_tile["infeasible"],
            hbm_bytes_unfused=hbm_dx_unfused,
            hbm_bytes_fused=hbm_dx_fused,
            W_GFLOP=round(w_dx_eff / 1e9, 4),
            T_unfused_us=round(t_dx_u, 3),
            T_fused_us=round(t_dx_f, 3),
            notes=dx_notes,
            fp_error_bound={"status": "unavailable", "reason": f"composite backward kernel ({dx_backend})", "dtype": str(problem.dtype)},
        )
        gradients.bwd_kernels.append(
            {
                **asdict(dx_kc),
                "pass_type": "backward",
                "bwd_role": "dx",
                "critical_path": True,
                "overlappable_with": None if any_dw_depends_on_dx else group.dw_kid,
                "fwd_kernel_id": group.kid,
            }
        )
        gradients.bwd_raw_work[group.dx_kid] = {
            "w_tc": 0.0,
            "w_alu": w_dx_eff,
            "w_sfu": 0.0,
            "w_tc_unfused": 0.0,
            "w_alu_unfused": group.w_dx_raw + group.fanin_add_flops,
            "w_sfu_unfused": 0.0,
            "hbm_fused": hbm_dx_fused,
            "hbm_unfused": hbm_dx_unfused,
            "t_fused_us": t_dx_f,
            "t_unfused_us": t_dx_u,
        }

    if group.dw_kid is not None:
        dw_nodes = dw_nodes_pre or [nd for nd in group.knodes if live.node_live_dw(nd)]
        is_spatial_dw = (
            group.g_kind == "triton_sram_2d_tile"
            or any(nd.attrs.get("is_depthwise", False) for nd in dw_nodes)
            or has_norm
        )
        has_1x1_dw = any(nd.attrs.get("is_pointwise_1x1", False) for nd in dw_nodes)
        if is_spatial_dw:
            dw_backend = "triton_spatial_dw_reduce"
        elif has_1x1_dw and not has_fft:
            dw_backend = "cublas"
        else:
            dw_backend = "triton_spatial_dw_reduce"

        # Check if FFT inverse transform lies downstream of complex weight multiply (`irfft(rfft(x) * W)`)
        max_dw_id = max((nd.id for nd in dw_nodes), default=-1)
        post_fft_nodes = [
            nd for nd in group.knodes if _is_fft_op(nd) and nd.id > max_dw_id
        ] if (has_fft and max_dw_id >= 0) else []
        post_fft_w = float(sum(max(float(nd.W_fwd), _node_primary_out_bytes(nd) / max(problem.b_elem, 1.0)) for nd in post_fft_nodes))
        post_fft_descs = [ft for ft in fft_transforms_bwd if any(pfn.id == ft["op_id"] for pfn in post_fft_nodes)]

        # Check if dW requires reading the parameter primal `W` itself (e.g. `pow(x, p)`, `pow(p, x)`)
        dw_needs_param_primal = bool(any(_op_needs_param_for_dw(nd) for nd in dw_nodes) and group.param_read_b > 0.0)
        dw_param_read_b = group.param_read_b if dw_needs_param_primal else 0.0

        # Extract exact per-operator reduction length (respecting LayerNorm/RMSNorm normalized_shape_len!)
        sp_b, sp_c, sp_h, sp_w, kh_v, kw_v = 1, 1, 1, 1, 1, 1
        spatial_red_len = 1
        is_conv_spatial = False
        for nd in dw_nodes:
            nm_d = nd.name.lower()
            osh = nd.attrs.get("out_shape", ())
            out_numel_d = int(math.prod(int(s) for s in osh)) if osh else 1
            if nm_d in ("native_layer_norm", "rms_norm") and osh:
                n_len_n = int(nd.attrs.get("normalized_shape_len", 1) or 1)
                lead_dims = osh[:-n_len_n] if len(osh) > n_len_n else ()
                red_n = int(math.prod(int(s) for s in lead_dims)) if lead_dims else 1
                spatial_red_len = max(spatial_red_len, red_n)
                sp_c = max(sp_c, int(math.prod(int(s) for s in osh[-n_len_n:])))
            elif nm_d in ("native_batch_norm", "native_group_norm") and len(osh) >= 2:
                sp_b = int(osh[0])
                sp_c = int(osh[1])
                sp_rest = int(math.prod(int(s) for s in osh[2:])) if len(osh) > 2 else 1
                spatial_red_len = max(spatial_red_len, sp_b * sp_rest)
                if len(osh) == 4:
                    sp_h, sp_w = int(osh[2]), int(osh[3])
                    is_conv_spatial = True
            elif nd.kind == "conv" and len(osh) >= 3:
                sp_b = int(osh[0])
                sp_c = int(osh[1])
                sp_rest = int(math.prod(int(s) for s in osh[2:]))
                spatial_red_len = max(spatial_red_len, sp_b * sp_rest)
                if len(osh) == 4:
                    sp_h, sp_w = int(osh[2]), int(osh[3])
                    is_conv_spatial = True
            else:
                op_ip = nd.attrs.get("operand_is_param") or ()
                op_cg_d = nd.attrs.get("operand_carries_grad") or ()
                in_shs_d = nd.attrs.get("in_shapes") or ()
                op_bs_d = nd.attrs.get("operand_bytes") or ()
                matched_p_red = False
                for idx_p, is_p_d in enumerate(op_ip):
                    if not is_p_d:
                        continue
                    if idx_p < len(op_cg_d) and not op_cg_d[idx_p]:
                        continue
                    if idx_p < len(in_shs_d):
                        p_sh_d = in_shs_d[idx_p]
                        p_numel_d = int(math.prod(int(s) for s in p_sh_d)) if p_sh_d else 1
                    elif idx_p < len(op_bs_d) and float(op_bs_d[idx_p]) > 0.0:
                        p_numel_d = max(1, int(round(float(op_bs_d[idx_p]) / max(problem.b_elem, 1.0))))
                    else:
                        p_numel_d = 1
                    spatial_red_len = max(spatial_red_len, max(1, out_numel_d // max(1, p_numel_d)))
                    sp_c = max(sp_c, p_numel_d)
                    matched_p_red = True
                if not matched_p_red and len(osh) >= 2:
                    sp_b = int(math.prod(int(s) for s in osh[:-1]))
                    sp_c = max(sp_c, int(osh[-1]))
                    spatial_red_len = max(spatial_red_len, sp_b)
            if nd.attrs.get("kh"):
                kh_v = int(nd.attrs["kh"])
                kw_v = int(nd.attrs.get("kw", kh_v))

        if is_conv_spatial:
            n_sp_tiles = max(1, sp_b * math.ceil(sp_h / policy.gradient_tile_side) * math.ceil(sp_w / policy.gradient_tile_side))
        else:
            n_sp_tiles = max(1, math.ceil(spatial_red_len / policy.gradient_reduction_elements))

        # Skip scratch round-trip when single tile suffices; add exact stage-2 merge FLOPs when n_sp_tiles > 1!
        param_elems_dw = max(1.0, group.grad_param_b / max(problem.b_elem, 1.0))
        if n_sp_tiles > 1:
            partial_scratch_b = float(n_sp_tiles) * group.grad_param_b * (4.0 / max(problem.b_elem, 1.0))
            merge_flops_dw = float(n_sp_tiles - 1) * param_elems_dw
            dw_launches = 2.0
        else:
            partial_scratch_b = 0.0
            merge_flops_dw = 0.0
            dw_launches = 1.0

        remat_w_dw = replay.bwd_recompute_flops.get(group.dw_kid, 0.0)
        fanin_dw_extra = 0.0 if all_dw_gated_from_dx else group.fanin_fused_extra_hbm
        fanin_dw_adds = 0.0 if all_dw_gated_from_dx else group.fanin_add_flops
        fanin_dw_unfused = 0.0 if all_dw_gated_from_dx else group.fanin_unfused_extra_hbm
        w_dw_base = group.w_dw_raw + post_fft_w
        w_dw_tot = w_dw_base + remat_w_dw + merge_flops_dw + fanin_dw_adds
        saved_read_dw = replay.bwd_saved_read_bytes.get(group.dw_kid, 0.0)
        saved_lbls_dw = replay.bwd_saved_input_labels.get(group.dw_kid, [])
        buf_read_dw = primals.bwd_buf_read_bytes.get(group.dw_kid, 0.0)
        buf_lbls_dw = primals.bwd_buf_input_labels.get(group.dw_kid, [])
        cot_read_dw_b = rolled_cot_bytes if all_dw_gated_from_dx else (group.out_b_tot + rolled_cot_bytes)
        hbm_dw_fused = cot_read_dw_b + saved_read_dw + buf_read_dw + dw_param_read_b + 2.0 * partial_scratch_b + group.grad_param_b + fanin_dw_extra
        hbm_dw_unfused = group.out_b_tot + max(group.seen_in_b, replay.bwd_store_all_read_bytes.get(group.dw_kid, 0.0)) + buf_read_dw + dw_param_read_b + 2.0 * group.grad_param_b + fanin_dw_unfused
        f_dw = resources.f_tc if (has_1x1_dw and not is_spatial_dw) else resources.f_alu
        t_dw_u = max((w_dw_base + fanin_dw_adds) / f_dw, hbm_dw_unfused / resources.bw, float(max(1, len(dw_nodes)) + (0 if all_dw_gated_from_dx else group.fanin_extra_launches)) * resources.tau_g) * 1e6
        t_dw_f = max(w_dw_tot / f_dw, hbm_dw_fused / resources.bw, dw_launches * resources.tau_g) * 1e6

        dw_regs = policy.gradient_registers
        dw_threads = policy.threads(cap.warp_size, cap.max_threads_per_cta)
        dw_smem_b = float(min(sp_c, policy.gradient_channels) * max(1, kh_v * kw_v) * 4 * 4)
        dw_ctas_reg = resources.reg_file_words // max(1, dw_regs * dw_threads)
        dw_ctas_smem = int(resources.smem_limit_b // max(1.0, dw_smem_b)) if dw_smem_b > 0.0 else dw_ctas_reg
        dw_res = min(dw_ctas_reg, dw_ctas_smem)
        dw_infeas = bool(dw_smem_b > resources.smem_limit_b or dw_res <= 0)
        dw_occ = 0.0 if dw_infeas else min(100.0, 100.0 * float(dw_res * (dw_threads // cap.warp_size)) / resources.max_warps_sm)

        dw_fp_bnd: dict[str, Any] = {
            "status": "unavailable",
            "kind": "spatial_dw_reduce",
            "dtype": resources.safe_dt if resources.safe_dt is not None else str(problem.dtype),
            "accum_dtype": "fp32",
            "reduction_len": spatial_red_len,
            "reduction_strategy": "2_stage_deterministic_tree" if n_sp_tiles > 1 else "single_tile_deterministic",
            "atomic_writers": 1,
            "permutation_invariant": False,
            "reason": "spatial dW = sum(dY * X) requires a bilinear product-then-reduce FP error template",
        }

        dw_op_names = list(dict.fromkeys(_backward_adjoint_op_name(nd, is_dw=True) for nd in dw_nodes))
        if post_fft_nodes:
            fft_cot_ops = [_backward_adjoint_op_name(pfn, is_dw=False) for pfn in reversed(post_fft_nodes)]
            dw_op_names = [*fft_cot_ops, "hermitian_bin_scale", *dw_op_names]
        dw_title = f"2-Stage Spatial dW Reduce ({group.kid}): " + " + ".join(dw_op_names[:4])
        dw_notes = [
            f"Deterministic spatial reduction across {spatial_red_len} elements "
            f"({n_sp_tiles} tile(s), scratch={_fmt_mb(partial_scratch_b)}, merge_adds={int(merge_flops_dw)} -> final dW): "
            "zero global atomicAdd contention."
        ]
        if post_fft_nodes:
            dw_notes.append(
                f"Transforms real output cotangent through adjoint {', '.join(_backward_adjoint_op_name(pfn, is_dw=False) for pfn in reversed(post_fft_nodes))} "
                f"with Hermitian bin weights ({post_fft_descs[0]['hermitian_bin_weights'] if post_fft_descs else 'DC=1, interior=2'}) before conj_mul_dW."
            )
        if dw_needs_param_primal:
            dw_notes.append(f"Reads parameter primal W ({_fmt_mb(dw_param_read_b)}) required by non-linear parameter VJP.")
        if needs_rolled_cotangents:
            dw_notes.append(
                f"Consumes {rolled_cot_count} {'gated ' if has_trailing_gate_after_conv else ''}per-step convolution cotangent(s) "
                f"{_fmt_shape(rolled_cot_shape)} from {group.dx_kid} ({_fmt_mb(rolled_cot_bytes)})."
            )
        elif single_gated_items:
            dw_notes.append(
                f"Consumes gated post-activation cotangent(s) {', '.join(g_tid for g_tid, _, _, _ in single_gated_items)} "
                f"from {group.dx_kid} ({_fmt_mb(rolled_cot_bytes)}) before spatial dW reduction."
            )
        elif group.dx_kid is not None:
            dw_notes.append(f"Runs off the dX critical path; overlappable with {group.dx_kid} on a parallel stream.")
        if group.fanin_items and not all_dw_gated_from_dx:
            for f_tid, f_cnt, _f_ob in group.fanin_items:
                dw_notes.append(f"Independently sums {f_cnt} incoming residual branches for d_{f_tid} before dW reduction.")

        if has_trailing_gate_after_conv:
            dw_in_b2 = [
                f"d_steps_{group.kid}[0..{rolled_cot_count - 1}] {_fmt_shape(rolled_cot_shape)} ({_fmt_mb(rolled_cot_bytes)})"
            ]
        elif all_dw_gated_single:
            dw_in_b2 = [f"{g_tid} {_fmt_shape(g_sh)} ({_fmt_mb(g_nb)})" for g_tid, _, g_sh, g_nb in single_gated_items]
        else:
            dw_in_b2 = list(group.live_cots)
            if needs_rolled_cotangents:
                dw_in_b2.append(
                    f"d_steps_{group.kid}[0..{rolled_cot_count - 1}] {_fmt_shape(rolled_cot_shape)} ({_fmt_mb(rolled_cot_bytes)})"
                )
            elif single_gated_items:
                for g_tid, _, g_sh, g_nb in single_gated_items:
                    dw_in_b2.append(f"{g_tid} {_fmt_shape(g_sh)} ({_fmt_mb(g_nb)})")
        if dw_needs_param_primal:
            dw_in_b2.append(f"W ({_fmt_mb(dw_param_read_b)})")
        if saved_lbls_dw:
            dw_in_b2.extend(saved_lbls_dw)
        if buf_lbls_dw:
            dw_in_b2.extend(buf_lbls_dw)

        dw_tile_b2: dict[str, Any] = {
            "reduction_strategy": "2_stage_deterministic_tree",
            "uses_global_atomic_add": False,
            "spatial_tiles": n_sp_tiles,
            "reduction_len": spatial_red_len,
            "merge_flops": int(merge_flops_dw),
            "kH": kh_v,
            "kW": kw_v,
            "C": sp_c,
        }
        if has_fft:
            dw_tile_b2["fft_transforms"] = fft_transforms_bwd
        if post_fft_descs:
            dw_tile_b2["cotangent_transform"] = post_fft_descs
        if needs_rolled_cotangents:
            dw_tile_b2["rolled_cotangent_steps"] = rolled_cot_count
            dw_tile_b2["rolled_cotangent_gated"] = bool(has_trailing_gate_after_conv)
        elif single_gated_items:
            dw_tile_b2["rolled_cotangent_steps"] = 1
            dw_tile_b2["rolled_cotangent_gated"] = True
            dw_tile_b2["gated_dw_cotangent_ids"] = [g_tid for g_tid, _, _, _ in single_gated_items]
        if group.fanin_items and not all_dw_gated_from_dx:
            dw_tile_b2["fused_grad_accum_inputs"] = [f"d_{t}" for t, _c, _o in group.fanin_items]

        dw_kc = KernelContract(
            kernel_id=group.dw_kid,
            title=dw_title,
            backend=dw_backend,
            op_ids=[nd.id for nd in dw_nodes],
            op_names=dw_op_names,
            inputs=dw_in_b2,
            outputs=[f"dW ({_fmt_mb(group.grad_param_b)})"],
            on_the_fly_recompute=replay.bwd_recompute_labels.get(group.dw_kid, [])[:6],
            tile_config=dw_tile_b2,
            est_smem_kb=round(dw_smem_b / 1024.0, 2),
            smem_limit_kb=float(problem.device.smem_per_sm_kb),
            est_regs_per_thread=dw_regs,
            est_occupancy_pct=round(dw_occ, 1),
            register_spill_risk="high" if dw_regs > int(problem.max_regs_per_thread) else "low",
            infeasible=dw_infeas,
            hbm_bytes_unfused=hbm_dw_unfused,
            hbm_bytes_fused=hbm_dw_fused,
            W_GFLOP=round(w_dw_tot / 1e9, 4),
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
            "overlappable_with": None if any_dw_depends_on_dx else group.dx_kid,
            "fwd_kernel_id": group.kid,
        }
        gradients.bwd_kernels.append(dw_dict)
        gradients.bwd_raw_work[group.dw_kid] = {
            "w_tc": w_dw_tot if f_dw == resources.f_tc else 0.0,
            "w_alu": 0.0 if f_dw == resources.f_tc else w_dw_tot,
            "w_sfu": 0.0,
            "w_tc_unfused": (w_dw_base + fanin_dw_adds) if f_dw == resources.f_tc else 0.0,
            "w_alu_unfused": 0.0 if f_dw == resources.f_tc else (w_dw_base + fanin_dw_adds),
            "w_sfu_unfused": 0.0,
            "hbm_fused": hbm_dw_fused,
            "hbm_unfused": hbm_dw_unfused,
            "t_fused_us": t_dw_f,
            "t_unfused_us": t_dw_u,
        }
        gradients.dw_train_params_by_kid[group.dw_kid] = dict(group.seen_train_params_k)
        for prid, pnb in group.seen_train_params_k.items():
            gradients.dw_param_producers.setdefault(prid, []).append((dw_dict, pnb))

        if needs_rolled_cotangents and group.dx_kid is not None:
            gradients.bwd_cut_edges.append(
                {
                    "src_kernel": group.dx_kid,
                    "dst_kernel": group.dw_kid,
                    "tensor_id": f"d_steps_{group.kid}",
                    "fwd_tensor_id": f"{group.kid}_rolled_steps",
                    "shape": rolled_cot_shape,
                    "bytes": int(round(rolled_cot_bytes)),
                    "bytes_MB": round(rolled_cot_bytes / 1e6, 4),
                    "l2_resident": fits_l2(rolled_cot_bytes, resources.l2_b),
                    "is_skip_bypass": False,
                    "fan_in_count": rolled_cot_count,
                    "grad_accum_fused": False,
                    "saved_hbm_passes": 0,
                    "saved_hbm_MB": 0.0,
                }
            )
        elif single_gated_items and group.dx_kid is not None:
            for g_tid, g_ftid, g_sh, g_nb in single_gated_items:
                gradients.bwd_cut_edges.append(
                    {
                        "src_kernel": group.dx_kid,
                        "dst_kernel": group.dw_kid,
                        "tensor_id": g_tid,
                        "fwd_tensor_id": g_ftid,
                        "shape": g_sh,
                        "bytes": int(round(g_nb)),
                        "bytes_MB": round(g_nb / 1e6, 4),
                        "l2_resident": fits_l2(g_nb, resources.l2_b),
                        "is_skip_bypass": False,
                        "fan_in_count": 1,
                        "grad_accum_fused": False,
                        "saved_hbm_passes": 0,
                        "saved_hbm_MB": 0.0,
                    }
                )
