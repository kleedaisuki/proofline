"""Fusion planning: spatial."""
from __future__ import annotations

import math
from typing import Any, TypedDict

from proofline.compiler.fusion.contracts import _max_warps_per_sm
from proofline.compiler.fusion.policy import (
    SpatialSearch,
    register_risk,
    spatial_search,
)
from proofline.compiler.fusion.roles import _is_pure_deterministic_op
from proofline.graph.autodiff_bounds import (
    OpNode,
)
from proofline.hardware.arch_specs import ArchCapability, get_arch_capability
from proofline.hardware.devices import GPU


def _dag_spatial_tile_extent(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    out_h: int,
    out_w: int,
) -> tuple[int, int, int, float, dict[int, int], dict[int, int], dict[int, int], dict[int, int]]:
    """Compute exact required input tile `(req_h, req_w)`, `max_halo_r`, stride-normalized `max_halo_ratio`,
    and per-node `(need_h, need_w, cum_sh, cum_sw)` along the DAG longest path inside `group_nodes`."""
    in_set = {n.id for n in group_nodes}
    ordered = sorted(group_nodes, key=lambda x: x.id)
    oh = max(1, int(out_h))
    ow = max(1, int(out_w))
    need_h: dict[int, int] = {n.id: oh for n in ordered}
    need_w: dict[int, int] = {n.id: ow for n in ordered}
    cum_sh: dict[int, int] = {n.id: 1 for n in ordered}
    cum_sw: dict[int, int] = {n.id: 1 for n in ordered}
    path_r: dict[int, int] = {n.id: 0 for n in ordered}
    max_in_h = oh
    max_in_w = ow
    max_r = 0
    max_halo_ratio = 1.0

    for nd in reversed(ordered):
        nh = need_h[nd.id]
        nw = need_w[nd.id]
        csh = cum_sh[nd.id]
        csw = cum_sw[nd.id]
        pr = path_r[nd.id]
        if roles[nd.id][0] == "spatial_stencil":
            kh = int(nd.attrs.get("kh", 3))
            kw = int(nd.attrs.get("kw", 3))
            sh = max(1, int(nd.attrs.get("stride_h", 1)))
            sw = max(1, int(nd.attrs.get("stride_w", 1)))
            dh = max(1, int(nd.attrs.get("dilation_h", 1)))
            dw = max(1, int(nd.attrs.get("dilation_w", 1)))
            eff_kh = (kh - 1) * dh + 1
            eff_kw = (kw - 1) * dw + 1
            in_h = (nh - 1) * sh + eff_kh
            in_w = (nw - 1) * sw + eff_kw
            in_sh = csh * sh
            in_sw = csw * sw
            cur_r = pr + max(eff_kh // 2, eff_kw // 2)
        else:
            in_h, in_w = nh, nw
            in_sh, in_sw = csh, csw
            cur_r = pr

        max_in_h = max(max_in_h, in_h)
        max_in_w = max(max_in_w, in_w)
        max_r = max(max_r, cur_r)
        base_area = float(max(1, oh * in_sh * ow * in_sw))
        max_halo_ratio = max(max_halo_ratio, float(in_h * in_w) / base_area)
        for pid in nd.parents:
            if pid in in_set:
                if in_h > need_h[pid]:
                    need_h[pid] = in_h
                if in_w > need_w[pid]:
                    need_w[pid] = in_w
                if in_sh > cum_sh[pid]:
                    cum_sh[pid] = in_sh
                if in_sw > cum_sw[pid]:
                    cum_sw[pid] = in_sw
                if cur_r > path_r[pid]:
                    path_r[pid] = cur_r

    return max_in_h, max_in_w, max_r, max_halo_ratio, need_h, need_w, cum_sh, cum_sw


def _solve_2d_sram_tile(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    device: GPU,
    b_elem: float,
    max_regs_per_thread: int,
) -> dict[str, Any]:
    """Solve `(tile_h, tile_w, tile_c, req_in_h, req_in_w, halo_r, w_fused_eff, est_smem_kb, est_regs, est_occ, spill_risk, infeasible, halo_overhead_pct)`."""
    has_spatial_2d = any(roles[n.id][0] in ("spatial_stencil", "resample_up") for n in group_nodes)
    # Infer output spatial dims (H, W) from sink nodes' 4D NCHW outputs (so strided convs size output tiles accurately!)
    in_set = {n.id for n in group_nodes}
    internal_parents = {pid for n in group_nodes for pid in n.parents if pid in in_set}
    sink_nodes = [n for n in group_nodes if n.id not in internal_parents] or group_nodes

    h_max, w_max, c_max = 0, 0, 0
    has_4d_nchw = False
    for n in sink_nodes:
        osh = n.attrs.get("out_shape", ())
        if len(osh) == 4:
            has_4d_nchw = True
            h_max = max(h_max, int(osh[2]))
            w_max = max(w_max, int(osh[3]))
            c_max = max(c_max, int(osh[1]))
    for n in group_nodes:
        osh = n.attrs.get("out_shape", ())
        if len(osh) == 4:
            has_4d_nchw = True
            c_max = max(c_max, int(osh[1]))
            if h_max == 0:
                h_max = max(h_max, int(osh[2]))
                w_max = max(w_max, int(osh[3]))
        for ish in n.attrs.get("in_shapes", ()):
            if len(ish) == 4:
                has_4d_nchw = True
                c_max = max(c_max, int(ish[1]))
                if h_max == 0:
                    h_max = max(h_max, int(ish[2]))
                    w_max = max(w_max, int(ish[3]))
    h_max = max(1, h_max)
    w_max = max(1, w_max)
    c_max = max(1, c_max)

    # DAG longest-path halo radius
    _, _, halo_r, _, _, _, _, _ = _dag_spatial_tile_extent(group_nodes, roles, 16, 16)

    from proofline.hardware.arch_specs import compute_sm_occupancy
    from proofline.scheduling.schedule_solver import solve_2d_tile_pareto

    smem_limit_b = float(device.smem_per_sm_kb) * 1024.0
    smem_cta_limit_b = float(device.max_smem_per_cta_kb) * 1024.0
    # Active ping-pong buffers in SMEM (state + readout + stencil halo scratch)
    n_bufs = 3 if halo_r >= 2 else 2
    best_th, best_tw, best_ct, best_smem_b = 16, 16, 16, 0.0
    best_in_h, best_in_w = 16, 16
    best_halo_ratio = 1.0
    best_need_h: dict[int, int] = {}
    best_need_w: dict[int, int] = {}
    best_cum_sh: dict[int, int] = {}
    best_cum_sw: dict[int, int] = {}
    pareto_alts: list[dict[str, Any]] = []
    pareto_rejected: list[dict[str, Any]] = []
    policy: SpatialSearch = spatial_search()
    cap: ArchCapability = get_arch_capability(device)
    chosen_threads: int = policy.threads(cap.warp_size, cap.max_threads_per_cta)
    infeasible = False

    # Precompute rolled-loop register estimator before Pareto tile search
    stencil_nodes = [n for n in group_nodes if roles[n.id][0] == "spatial_stencil"]
    stencil_sigs = [
        (
            n.name,
            n.attrs.get("param_root_ids", ()),
            n.attrs.get("c_in"),
            n.attrs.get("c_out"),
            n.attrs.get("kh"),
            n.attrs.get("kw"),
            n.attrs.get("stride"),
            n.attrs.get("dilation"),
        )
        for n in stencil_nodes
    ]
    n_stencils_tot = len(stencil_nodes)
    n_unique_stencils = len(set(stencil_sigs))
    all_weight_shared = bool(
        n_stencils_tot >= 2
        and n_unique_stencils == 1
        and bool(stencil_nodes[0].attrs.get("param_root_ids"))
    )
    single_r = max(1, roles[stencil_nodes[0].id][1]) if stencil_nodes else 1
    is_sequential_chain = bool(all_weight_shared and halo_r >= n_stencils_tot * single_r)
    rolled_steps = n_stencils_tot if is_sequential_chain else 1
    eff_body_ops = (len(group_nodes) // rolled_steps + 2) if rolled_steps >= 2 else len(group_nodes)
    eff_stencils = 1 if rolled_steps >= 2 else n_stencils_tot
    n_norms = sum(1 for n in group_nodes if roles[n.id][0] == "norm")
    eff_norms = min(n_norms, 2) if rolled_steps >= 2 else n_norms

    register_limit: int = cap.max_regs_per_thread_hw

    def _est_raw_regs(hr: int) -> int:
        return min(
            register_limit,
            policy.register_base
            + eff_body_ops * policy.registers_per_op
            + eff_stencils * policy.registers_per_stencil
            + eff_norms * policy.registers_per_norm
            + hr * policy.registers_per_halo,
        )

    batch_est = 1
    for n in sink_nodes:
        osh = n.attrs.get("out_shape", ())
        if len(osh) == 4 and int(osh[0]) > 0:
            batch_est = max(batch_est, int(osh[0]))

    if has_spatial_2d and has_4d_nchw:
        def _extent_with_work(th_e: int, tw_e: int) -> tuple[Any, ...]:
            req_h, req_w, hr_v, h_ratio, nh_m, nw_m, csh_m, csw_m = _dag_spatial_tile_extent(
                group_nodes, roles, th_e, tw_e
            )
            w_eff = 0.0
            for nd in group_nodes:
                nh_v = nh_m.get(nd.id, th_e)
                nw_v = nw_m.get(nd.id, tw_e)
                csh_v = csh_m.get(nd.id, 1)
                csw_v = csw_m.get(nd.id, 1)
                nd_ratio = max(1.0, float(nh_v * nw_v) / float(max(1, th_e * csh_v * tw_e * csw_v)))
                w_eff += float(nd.W_fwd) * nd_ratio
            return req_h, req_w, hr_v, h_ratio, nh_m, nw_m, csh_m, csw_m, w_eff

        pareto = solve_2d_tile_pareto(
            h_max=h_max,
            w_max=w_max,
            c_max=c_max,
            batch_size=batch_est,
            n_bufs=n_bufs,
            b_elem=b_elem,
            est_regs_fn=_est_raw_regs,
            extent_fn=_extent_with_work,
            device=device,
            max_regs_per_thread=max_regs_per_thread,
        )
        pareto_alts = pareto["alternatives"]
        pareto_rejected = pareto["rejected"]
        if pareto["feasible"] and pareto["best"] is not None:
            b_row = pareto["best"]
            best_th, best_tw, best_ct = int(b_row["tile_h"]), int(b_row["tile_w"]), int(b_row["tile_c"])
            best_in_h, best_in_w = int(b_row["req_in_h"]), int(b_row["req_in_w"])
            best_halo_ratio = float(b_row["halo_ratio"])
            best_need_h, best_need_w = b_row["nh_m"], b_row["nw_m"]
            best_cum_sh, best_cum_sw = b_row["csh_m"], b_row["csw_m"]
            best_smem_b = float(b_row["smem_b"])
            w_fused_eff = float(b_row["w_eff"])
            chosen_threads = int(b_row["threads"])
        else:
            best_th, best_tw, best_ct = min(h_max, policy.min_tile_size), min(w_max, policy.min_tile_size), min(c_max, policy.min_tile_size)
            best_in_h, best_in_w, _, best_halo_ratio, best_need_h, best_need_w, best_cum_sh, best_cum_sw, w_fused_eff = (
                _extent_with_work(best_th, best_tw)
            )
            best_smem_b = float(n_bufs * best_in_h * best_in_w * best_ct) * b_elem
            if best_smem_b > smem_cta_limit_b:
                infeasible = True
        halo_factor = best_halo_ratio
    else:
        best_th, best_tw, best_ct = 1, 1, min(policy.max_pointwise_channels, c_max) if has_4d_nchw else policy.max_pointwise_channels
        best_in_h, best_in_w = 1, 1
        best_smem_b = float(best_ct * n_bufs * 4) * b_elem
        if best_smem_b > smem_cta_limit_b:
            infeasible = True
        halo_factor = 1.0
        w_fused_eff = float(sum(nd.W_fwd for nd in group_nodes))

    raw_est_regs = _est_raw_regs(halo_r)
    occ_rep = compute_sm_occupancy(raw_est_regs, chosen_threads, best_smem_b, device)
    est_regs = int(occ_rep["quantized_regs_per_thread"])
    if occ_rep["infeasible"] or best_smem_b > smem_limit_b:
        infeasible = True
        est_occ = 0.0
    else:
        est_occ = float(occ_rep["occupancy_pct"]) if occ_rep["occupancy_pct"] is not None else 100.0 * policy.fallback_occupancy_fraction

    spill_risk = register_risk(est_regs, max_regs_per_thread, policy)

    return {
        "has_spatial_2d": bool(has_spatial_2d and has_4d_nchw),
        "tile_h": best_th,
        "tile_w": best_tw,
        "tile_c": best_ct,
        "num_warps": chosen_threads // cap.warp_size,
        "req_in_h": best_in_h,
        "req_in_w": best_in_w,
        "halo_radius": halo_r,
        "rolled_loop_steps": rolled_steps,
        "halo_compute_overhead_pct": round(max(0.0, (halo_factor - 1.0) * 100.0), 1),
        "w_fused_eff": w_fused_eff,
        "est_smem_kb": round(best_smem_b / 1024.0, 2),
        "est_regs_per_thread": est_regs,
        "est_occupancy_pct": round(est_occ, 1),
        "occupancy_limiter": occ_rep["limiting_resource"],
        "next_reg_cliff_down": occ_rep["next_reg_cliff_down"],
        "register_spill_risk": spill_risk,
        "infeasible": infeasible,
        "alternative_tiles": pareto_alts,
        "rejected_tiles": pareto_rejected,
    }


def _find_on_the_fly_recompute(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    device: GPU,
) -> list[str]:
    """Identify pure, deterministic lightweight pointwise/norm ops inside a fused kernel worth recomputing vs HBM spill."""
    bw = max(1e9, float(device.BW))
    f_alu = max(1e9, float(device.peak_flops("fp32")))
    out: list[str] = []
    for n in group_nodes:
        if not _is_pure_deterministic_op(n):
            continue
        role, _r = roles[n.id]
        if role not in ("pointwise", "norm"):
            continue
        ob = float(n.attrs.get("out_bytes", 0.0))
        if ob < 64e3:
            continue
        t_remat = float(n.W_fwd) / f_alu
        t_hbm_rw = (2.0 * ob) / bw
        if t_remat < t_hbm_rw * 0.65:
            out.append(f"{n.name}#{n.id}")
    return out[:6]


def _dag_spatial_tile_extent_backward(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    dx_tile_h: int,
    dx_tile_w: int,
) -> tuple[int, int, int, float, dict[int, int], dict[int, int]]:
    """Compute exact backward transposed-halo `dY` tile extent required to produce a `(dx_tile_h, dx_tile_w)` `dX` tile.

    For a forward strided stencil `i = s * j - pad + d * r`, `r in [0, k - 1]`, producing `nh` contiguous `dX`
    rows requires `((nh - 1) + (eff_k - 1)) // s + 1` contiguous `dY` rows (clipped to `dY`'s spatial size).
    For a forward upsample with scale `(sh, sw)` and interpolation support radius `supp`, producing `nh` `dX`
    rows gathers from `min(H_out, ceil(nh * sh) + 2 * supp)` `dY` rows.
    """
    in_set = {n.id for n in group_nodes}
    ordered = sorted(group_nodes, key=lambda x: x.id)
    entry_ids = {n.id for n in ordered if not any(p in in_set for p in n.parents)}
    if not entry_ids and ordered:
        entry_ids = {ordered[0].id}
    # Initialize ONLY entry nodes to `(dx_tile_h, dx_tile_w)` so strided contraction is never clobbered by downstream pointwise ops!
    need_h: dict[int, int] = {n.id: (dx_tile_h if n.id in entry_ids else 0) for n in ordered}
    need_w: dict[int, int] = {n.id: (dx_tile_w if n.id in entry_ids else 0) for n in ordered}
    path_r: dict[int, int] = {n.id: 0 for n in ordered}

    max_dy_h = 0
    max_dy_w = 0
    max_r = 0
    max_halo_ratio = 1.0

    for nd in ordered:
        cur_h = need_h[nd.id] if need_h[nd.id] > 0 else dx_tile_h
        cur_w = need_w[nd.id] if need_w[nd.id] > 0 else dx_tile_w
        cur_r = path_r[nd.id]
        r_kind = roles[nd.id][0]
        if r_kind == "spatial_stencil":
            kh = int(nd.attrs.get("kh", 3))
            kw = int(nd.attrs.get("kw", 3))
            sh = max(1, int(nd.attrs.get("stride_h", 1)))
            sw = max(1, int(nd.attrs.get("stride_w", 1)))
            dh = max(1, int(nd.attrs.get("dilation_h", 1)))
            dw = max(1, int(nd.attrs.get("dilation_w", 1)))
            eff_kh = (kh - 1) * dh + 1
            eff_kw = (kw - 1) * dw + 1
            dy_h = ((max(1, cur_h) - 1) + (eff_kh - 1)) // sh + 1
            dy_w = ((max(1, cur_w) - 1) + (eff_kw - 1)) // sw + 1
            h_out_cap = int(nd.attrs.get("h_out", 0) or 0)
            w_out_cap = int(nd.attrs.get("w_out", 0) or 0)
            if h_out_cap > 0:
                dy_h = min(dy_h, h_out_cap)
            if w_out_cap > 0:
                dy_w = min(dy_w, w_out_cap)
            nxt_r = cur_r + max(eff_kh // 2, eff_kw // 2)
            base_dy_area = float(max(1, math.ceil(cur_h / float(sh)) * math.ceil(cur_w / float(sw))))
        elif r_kind == "resample_up":
            in_sp = nd.attrs.get("upsample_in_spatial") or ()
            out_sp = nd.attrs.get("upsample_out_spatial") or ()
            if not in_sp:
                in_shs = nd.attrs.get("in_shapes") or ()
                if in_shs and len(in_shs[0]) >= 3:
                    in_sp = tuple(int(s) for s in in_shs[0][2:])
            if not out_sp:
                osh_u = nd.attrs.get("out_shape") or ()
                if len(osh_u) >= 3:
                    out_sp = tuple(int(s) for s in osh_u[2:])
            u_mode = str(nd.attrs.get("upsample_mode", "bilinear"))
            supp_pad = 0 if "nearest" in u_mode else (2 if "bicubic" in u_mode else 1)
            if len(in_sp) >= 2 and len(out_sp) >= 2 and in_sp[-2] > 0 and in_sp[-1] > 0:
                sh_up = float(out_sp[-2]) / float(in_sp[-2])
                sw_up = float(out_sp[-1]) / float(in_sp[-1])
                dy_h = min(int(out_sp[-2]), int(math.ceil(cur_h * sh_up)) + 2 * supp_pad)
                dy_w = min(int(out_sp[-1]), int(math.ceil(cur_w * sw_up)) + 2 * supp_pad)
                base_dy_area = float(max(1, int(math.ceil(cur_h * sh_up)) * int(math.ceil(cur_w * sw_up))))
            elif len(in_sp) == 1 and len(out_sp) == 1 and in_sp[0] > 0:
                sw_up = float(out_sp[0]) / float(in_sp[0])
                dy_h = cur_h
                dy_w = min(int(out_sp[0]), int(math.ceil(cur_w * sw_up)) + 2 * supp_pad)
                base_dy_area = float(max(1, cur_h * int(math.ceil(cur_w * sw_up))))
            else:
                dy_h, dy_w = cur_h, cur_w
                base_dy_area = float(max(1, cur_h * cur_w))
            nxt_r = cur_r + supp_pad
        else:
            dy_h, dy_w = cur_h, cur_w
            nxt_r = cur_r
            base_dy_area = float(max(1, cur_h * cur_w))

        max_dy_h = max(max_dy_h, dy_h)
        max_dy_w = max(max_dy_w, dy_w)
        max_r = max(max_r, nxt_r)
        max_halo_ratio = max(max_halo_ratio, float(dy_h * dy_w) / max(1.0, base_dy_area))
        need_h[nd.id] = dy_h
        need_w[nd.id] = dy_w
        # Propagate strictly forward to internal children
        for child in ordered:
            if nd.id in child.parents:
                if dy_h > need_h[child.id]:
                    need_h[child.id] = dy_h
                if dy_w > need_w[child.id]:
                    need_w[child.id] = dy_w
                if nxt_r > path_r[child.id]:
                    path_r[child.id] = nxt_r

    sink_ids = {n.id for n in ordered if not any(n.id in c.parents for c in ordered)}
    if sink_ids:
        req_dy_h = max(need_h[sid] for sid in sink_ids)
        req_dy_w = max(need_w[sid] for sid in sink_ids)
    else:
        req_dy_h = max(1, max_dy_h)
        req_dy_w = max(1, max_dy_w)
    return req_dy_h, req_dy_w, max_r, max_halo_ratio, need_h, need_w


class _DepthExtent(TypedDict, total=False):
    tile_d: int
    req_in_d: int


class BackwardTile(_DepthExtent):
    """Spatial and pointwise dX contracts share these cost and geometry fields."""

    has_spatial_2d: bool
    tile_h: int
    tile_w: int
    tile_c: int
    req_in_h: int
    req_in_w: int
    halo_radius: int
    rolled_loop_steps: int
    halo_compute_overhead_pct: float
    w_bwd_dx_eff: float
    est_smem_kb: float
    est_regs_per_thread: int
    est_occupancy_pct: float
    register_spill_risk: str
    infeasible: bool


def _solve_2d_sram_tile_backward(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    device: GPU,
    b_elem: float,
    fwd_tile_info: dict[str, Any],
    *,
    max_regs_per_thread: int,
) -> BackwardTile:
    """Independent 2D/3D SRAM halo backward solver tiling over the `dX` spatial grid with exact transposed-halo extents."""
    has_resample_in_g = any(roles[n.id][0] == "resample_up" for n in group_nodes)
    has_spatial_2d = bool(fwd_tile_info.get("has_spatial_2d", False) or has_resample_in_g)
    halo_r = int(fwd_tile_info.get("halo_radius", 0))
    smem_limit_b = float(device.smem_per_sm_kb) * 1024.0
    policy: SpatialSearch = spatial_search()
    smem_target_b: float = smem_limit_b * policy.preferred_smem_fraction

    in_set = {n.id for n in group_nodes}
    entry_nodes = [n for n in group_nodes if not any(p in in_set for p in n.parents)] or group_nodes

    # Tile over the actual dX grid (input spatial shape of entry nodes, supporting 4D and 5D!)
    d_max, h_max, w_max, c_max = 0, 0, 0, 0
    for n in entry_nodes:
        for ish in n.attrs.get("in_shapes", ()):
            if len(ish) == 5:
                d_max = max(d_max, int(ish[2]))
                h_max = max(h_max, int(ish[3]))
                w_max = max(w_max, int(ish[4]))
                c_max = max(c_max, int(ish[1]))
            elif len(ish) == 4:
                h_max = max(h_max, int(ish[2]))
                w_max = max(w_max, int(ish[3]))
                c_max = max(c_max, int(ish[1]))
            elif len(ish) == 3 and has_resample_in_g:
                h_max = max(h_max, 1)
                w_max = max(w_max, int(ish[2]))
                c_max = max(c_max, int(ish[1]))
    for n in group_nodes:
        osh = n.attrs.get("out_shape", ())
        if len(osh) == 5:
            c_max = max(c_max, int(osh[1]))
            if h_max == 0:
                d_max = max(d_max, int(osh[2]))
                h_max = max(h_max, int(osh[3]))
                w_max = max(w_max, int(osh[4]))
        elif len(osh) == 4:
            c_max = max(c_max, int(osh[1]))
            if h_max == 0:
                h_max = max(h_max, int(osh[2]))
                w_max = max(w_max, int(osh[3]))
    h_max = max(1, h_max)
    w_max = max(1, w_max)
    c_max = max(1, c_max)

    # Track 3D depth extent if present (e.g. trilinear3d upsample)
    tile_d = min(d_max, policy.depth) if d_max > 0 else 0
    req_in_d = tile_d
    if d_max > 0:
        for nd in group_nodes:
            if roles[nd.id][0] == "resample_up":
                in_sp = nd.attrs.get("upsample_in_spatial") or ()
                out_sp = nd.attrs.get("upsample_out_spatial") or ()
                if len(in_sp) == 3 and len(out_sp) == 3 and in_sp[0] > 0:
                    sd_up = float(out_sp[0]) / float(in_sp[0])
                    u_m = str(nd.attrs.get("upsample_mode", "trilinear"))
                    supp_d = 0 if "nearest" in u_m else 1
                    req_in_d = min(int(out_sp[0]), int(math.ceil(tile_d * sd_up)) + 2 * supp_d)

    n_bufs_bwd = 5 if halo_r >= 2 else 4
    best_th, best_tw, best_ct, best_smem_b = 16, 16, 16, 0.0
    best_in_h, best_in_w = 16, 16
    best_halo_ratio = 1.0
    best_need_h: dict[int, int] = {}
    best_need_w: dict[int, int] = {}
    infeasible = False

    if has_spatial_2d:
        for cap_b in (smem_target_b, smem_limit_b):
            for th, tw in policy.tiles:
                th_e = min(h_max, th)
                tw_e = min(w_max, tw)
                req_h, req_w, _, h_ratio, nh_m, nw_m = _dag_spatial_tile_extent_backward(
                    group_nodes, roles, th_e, tw_e
                )
                # SMEM holds both dY input tile (req_h x req_w) and dX/primal staging (th_e x tw_e)
                smem_h = max(req_h, th_e)
                smem_w = max(req_w, tw_e)
                d_mult = max(1, max(req_in_d, tile_d)) if d_max > 0 else 1
                for ct in policy.channels:
                    ct_e = min(c_max, ct)
                    need = float(n_bufs_bwd * d_mult * smem_h * smem_w * ct_e) * b_elem
                    if need <= cap_b:
                        best_th, best_tw, best_ct, best_smem_b = th_e, tw_e, ct_e, need
                        best_in_h, best_in_w = req_h, req_w
                        best_halo_ratio = h_ratio
                        best_need_h, best_need_w = nh_m, nw_m
                        break
                if best_smem_b > 0.0:
                    break
            if best_smem_b > 0.0:
                break
        if best_smem_b == 0.0:
            best_th, best_tw, best_ct = min(h_max, policy.tiles[-1][0]), min(w_max, policy.tiles[-1][1]), min(c_max, policy.channels[-1])
            best_in_h, best_in_w, _, best_halo_ratio, best_need_h, best_need_w = (
                _dag_spatial_tile_extent_backward(group_nodes, roles, best_th, best_tw)
            )
            smem_h = max(best_in_h, best_th)
            smem_w = max(best_in_w, best_tw)
            d_mult = max(1, max(req_in_d, tile_d)) if d_max > 0 else 1
            best_smem_b = float(n_bufs_bwd * d_mult * smem_h * smem_w * best_ct) * b_elem
            if best_smem_b > smem_limit_b:
                infeasible = True
        w_dx_eff = 0.0
        for nd in group_nodes:
            nh_v = best_need_h.get(nd.id, best_th)
            nw_v = best_need_w.get(nd.id, best_tw)
            if roles[nd.id][0] == "resample_up":
                in_sp = nd.attrs.get("upsample_in_spatial") or ()
                out_sp = nd.attrs.get("upsample_out_spatial") or ()
                if len(in_sp) >= 2 and len(out_sp) >= 2 and in_sp[-2] > 0 and in_sp[-1] > 0:
                    base_a = float(
                        max(1, int(math.ceil(best_th * float(out_sp[-2]) / float(in_sp[-2]))) * int(math.ceil(best_tw * float(out_sp[-1]) / float(in_sp[-1]))))
                    )
                else:
                    base_a = float(max(1, best_th * best_tw))
            else:
                sh_v = max(1, int(nd.attrs.get("stride_h", 1)))
                sw_v = max(1, int(nd.attrs.get("stride_w", 1)))
                base_a = float(max(1, math.ceil(best_th / float(sh_v)) * math.ceil(best_tw / float(sw_v))))
            nd_ratio = max(1.0, float(nh_v * nw_v) / base_a)
            w_dx_eff += float(nd.W_bwd_dx) * nd_ratio
    else:
        best_th, best_tw, best_ct = 1, 1, min(policy.max_pointwise_channels, c_max)
        best_in_h, best_in_w = 1, 1
        best_smem_b = float(best_ct * n_bufs_bwd * 4) * b_elem
        if best_smem_b > smem_limit_b:
            infeasible = True
        w_dx_eff = float(sum(nd.W_bwd_dx for nd in group_nodes))

    fwd_regs = int(fwd_tile_info.get("est_regs_per_thread", 32))
    cap: ArchCapability = get_arch_capability(device)
    register_limit: int = cap.max_regs_per_thread_hw
    raw_regs_bwd: int = policy.backward_registers(fwd_regs)
    threads: int = policy.threads(cap.warp_size, cap.max_threads_per_cta)
    max_warps_sm = float(_max_warps_per_sm(device))
    reg_words = int(float(device.regfile_per_sm_kb) * 1024.0 / 4.0)
    max_ctas_reg = 0 if raw_regs_bwd > register_limit else (reg_words // max(1, raw_regs_bwd * threads))
    max_ctas_smem = int(smem_limit_b // max(1.0, best_smem_b))
    resident_ctas = min(max_ctas_reg, max_ctas_smem)
    if resident_ctas <= 0 or best_smem_b > smem_limit_b or raw_regs_bwd > register_limit:
        infeasible = True
        est_occ = 0.0
    else:
        active_warps = resident_ctas * (threads // cap.warp_size)
        est_occ = min(100.0, 100.0 * float(active_warps) / max_warps_sm)

    spill_risk = register_risk(raw_regs_bwd, max_regs_per_thread, policy)
    out_tile: BackwardTile = {
        "has_spatial_2d": has_spatial_2d,
        "tile_h": best_th,
        "tile_w": best_tw,
        "tile_c": best_ct,
        "req_in_h": best_in_h,
        "req_in_w": best_in_w,
        "halo_radius": halo_r,
        "rolled_loop_steps": int(fwd_tile_info.get("rolled_loop_steps", 1)),
        "halo_compute_overhead_pct": round(max(0.0, (best_halo_ratio - 1.0) * 100.0), 1),
        "w_bwd_dx_eff": w_dx_eff,
        "est_smem_kb": round(best_smem_b / 1024.0, 2),
        "est_regs_per_thread": raw_regs_bwd,
        "est_occupancy_pct": round(est_occ, 1),
        "register_spill_risk": spill_risk,
        "infeasible": infeasible,
    }
    if d_max > 0:
        out_tile["tile_d"] = tile_d
        out_tile["req_in_d"] = req_in_d
    return out_tile
