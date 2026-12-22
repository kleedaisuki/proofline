"""Fusion planning: replay."""
from __future__ import annotations

from dataclasses import asdict
from typing import Any

from proofline.compiler.fusion.adjoints import _node_primary_out_bytes
from proofline.compiler.fusion.contracts import KernelContract, _fmt_mb, _fmt_shape
from proofline.compiler.fusion.passes import (
    BackwardProblem,
    ForwardTotals,
    Liveness,
    Primals,
    Replay,
    Resources,
    Retention,
)
from proofline.compiler.fusion.policy import fits_l2
from proofline.compiler.fusion.roles import _is_fft_op
from proofline.graph.autodiff_bounds import (
    OpNode,
)


def plan_replay(
    problem: BackwardProblem,
    resources: Resources,
    live: Liveness,
    primals: Primals,
    retention: Retention,
) -> Replay:

    # Step 3b: Sound backend-aware replay planning!
    # - Triton consumers inline pure Triton replay ops (deduplicating shared ancestors per consumer!).
    # - cuBLAS consumers and heavy/GEMM replay ops emit explicit `B_replay_t{u}` kernels (`bwd_role="remat"`)
    #   binding exact parameter weights, buffers, intermediate HBM traffic, launch overhead, and `bwd_cut_edges`!
    bwd_cid_is_cublas: dict[str, bool] = {}
    bwd_cid_is_critical: dict[str, bool] = {}
    for fk_i_c in range(live.n_fwd):
        is_cb_k = str(problem.fwd_meta_list[fk_i_c]["g_kind"]) == "cublas"
        if live.dx_kid_of[fk_i_c]:
            bwd_cid_is_cublas[str(live.dx_kid_of[fk_i_c])] = is_cb_k
            bwd_cid_is_critical[str(live.dx_kid_of[fk_i_c])] = True
        if live.prep_kid_of[fk_i_c]:
            bwd_cid_is_cublas[str(live.prep_kid_of[fk_i_c])] = False
            bwd_cid_is_critical[str(live.prep_kid_of[fk_i_c])] = True
        if live.dw_kid_of[fk_i_c]:
            bwd_cid_is_cublas[str(live.dw_kid_of[fk_i_c])] = is_cb_k
            bwd_cid_is_critical[str(live.dw_kid_of[fk_i_c])] = False

    final_saved_tids = {e["tensor_id"] for e in retention.planned_entries if e["decision"] != "recompute_in_bwd"}
    final_recomp_tids = {e["tensor_id"] for e in retention.planned_entries if e["decision"] == "recompute_in_bwd"}

    # Reset ALL consumer lists to original direct consumers so transitive demotion anchors never stick to downstream dW!
    for e_rst in retention.planned_entries:
        e_rst["consumer_bwd_kernels"] = sorted(retention.orig_direct_consumers.get(e_rst["tensor_id"], set()))

    bwd_saved_read_bytes: dict[str, float] = {}
    bwd_saved_input_labels: dict[str, list[str]] = {}
    bwd_saved_seen: dict[str, set[str]] = {}
    bwd_recompute_flops: dict[str, float] = {}
    bwd_recompute_labels: dict[str, list[str]] = {}
    bwd_store_all_read_bytes: dict[str, float] = {}

    def _bind_bwd_read(cid: str, tid_r: str, nb_r: float) -> None:
        s_set = bwd_saved_seen.setdefault(cid, set())
        if tid_r in s_set:
            return
        s_set.add(tid_r)
        bwd_saved_read_bytes[cid] = bwd_saved_read_bytes.get(cid, 0.0) + float(nb_r)
        bwd_saved_input_labels.setdefault(cid, []).append(f"{tid_r} ({_fmt_mb(nb_r)})")

    for e in retention.planned_entries:
        for cid in e["consumer_bwd_kernels"]:
            bwd_store_all_read_bytes[cid] = bwd_store_all_read_bytes.get(cid, 0.0) + float(e["bytes"])
            if e["decision"] != "recompute_in_bwd":
                _bind_bwd_read(cid, e["tensor_id"], float(e["bytes"]))

    replay_kernels_map: dict[str, dict[str, Any]] = {}
    replay_raw_work: dict[str, dict[str, float]] = {}
    replay_edges: list[dict[str, Any]] = []
    seen_replay_edges: set[tuple[str, str, str]] = set()
    inline_ops_by_cid: dict[str, set[int]] = {}
    inline_param_roots_by_cid: dict[str, dict[int, float]] = {}

    def _is_heavy_replay_op(und: OpNode) -> bool:
        return bool(
            und.kind in ("gemm", "sdpa", "fft")
            or _is_fft_op(und)
            or (und.kind == "conv" and not und.attrs.get("is_depthwise"))
        )

    def _ensure_replay_kernel(
        out_pid: int,
        stage_ops: list[int],
        *,
        pre_replay_tids: dict[int, str],
        is_crit_consumer: bool,
    ) -> str:
        rkid = f"B_replay_t{out_pid}"
        if rkid in replay_kernels_map:
            if is_crit_consumer:
                replay_kernels_map[rkid]["critical_path"] = True
            return rkid

        out_nd = problem.by_id[out_pid]
        out_nb = max(0.0, _node_primary_out_bytes(out_nd))
        out_sh = list(out_nd.attrs.get("out_shape", ()))
        stage_set = set(stage_ops)
        src_kidx = problem.node_to_out_kidx.get(out_pid)
        src_fkid = problem.contracts[src_kidx].kernel_id if (src_kidx is not None and 0 <= src_kidx < live.n_fwd) else "K1"
        has_gemm_s = any(problem.by_id[u].kind == "gemm" for u in stage_ops if u in problem.by_id)
        rk_backend = "cublas" if (has_gemm_s and len(stage_ops) == 1) else "triton_remat"

        w_tc_r = 0.0
        w_alu_r = 0.0
        p_roots_r: dict[int, float] = {}
        p_fb_r = 0.0
        in_read_b = 0.0
        in_lbls_r: list[str] = []
        seen_in_r: set[str] = set()
        recomp_tags_r: list[str] = []

        for u in stage_ops:
            und = problem.by_id[u]
            w_u = float(und.W_fwd)
            if w_u <= 0.0:
                w_u = max(1.0, _node_primary_out_bytes(und) / max(problem.b_elem, 1.0))
            if und.kind in ("gemm", "sdpa"):
                w_tc_r += w_u
            else:
                w_alu_r += w_u
            if f"t{u}" in final_recomp_tids:
                recomp_tags_r.append(f"t{u}(recompute)")
            prm_u = und.attrs.get("param_root_bytes")
            if isinstance(prm_u, dict) and prm_u:
                for prid_u, pnb_u in prm_u.items():
                    p_roots_r[int(prid_u)] = max(p_roots_r.get(int(prid_u), 0.0), float(pnb_u))
            else:
                p_fb_r += float(und.attrs.get("param_bytes", 0.0))

            for ext in und.attrs.get("external_inputs") or ():
                if ext.get("is_buffer"):
                    nb_b = float(ext.get("bytes", 0.0))
                    b_lbl = f"buf_replay {_fmt_shape(ext.get('shape'))} ({_fmt_mb(nb_b)})".replace("  ", " ")
                    if b_lbl not in seen_in_r:
                        seen_in_r.add(b_lbl)
                        in_read_b += nb_b
                        in_lbls_r.append(b_lbl)
                    continue
                etid = primals.get_ext_tid(ext)
                if etid not in seen_in_r:
                    seen_in_r.add(etid)
                    nb_e = float(ext.get("bytes", 0.0))
                    in_read_b += nb_e
                    in_lbls_r.append(f"{etid} ({_fmt_mb(nb_e)})")
                    if etid in retention.entry_by_tid and rkid not in retention.entry_by_tid[etid]["consumer_bwd_kernels"]:
                        retention.entry_by_tid[etid]["consumer_bwd_kernels"].append(rkid)

            for p_nid in und.parents:
                if p_nid in stage_set or p_nid in problem.eval_inv_ids or p_nid not in problem.by_id:
                    continue
                ptid = f"t{p_nid}"
                p_nb = max(0.0, _node_primary_out_bytes(problem.by_id[p_nid]))
                if ptid not in seen_in_r:
                    seen_in_r.add(ptid)
                    in_read_b += p_nb
                    in_lbls_r.append(f"{ptid} ({_fmt_mb(p_nb)})")
                if p_nid in pre_replay_tids:
                    src_rk = pre_replay_tids[p_nid]
                    ek_r = (src_rk, rkid, ptid)
                    if ek_r not in seen_replay_edges:
                        seen_replay_edges.add(ek_r)
                        replay_edges.append(
                            {
                                "src_kernel": src_rk,
                                "dst_kernel": rkid,
                                "tensor_id": ptid,
                                "fwd_tensor_id": ptid,
                                "shape": list(problem.by_id[p_nid].attrs.get("out_shape", ())),
                                "bytes": int(round(p_nb)),
                                "bytes_MB": round(p_nb / 1e6, 4),
                                "l2_resident": fits_l2(p_nb, resources.l2_b),
                                "is_skip_bypass": False,
                                "fan_in_count": 1,
                                "grad_accum_fused": False,
                                "saved_hbm_passes": 0,
                                "saved_hbm_MB": 0.0,
                            }
                        )
                elif ptid in retention.entry_by_tid and retention.entry_by_tid[ptid]["decision"] != "recompute_in_bwd":
                    if rkid not in retention.entry_by_tid[ptid]["consumer_bwd_kernels"]:
                        retention.entry_by_tid[ptid]["consumer_bwd_kernels"].append(rkid)

        p_read_r = sum(p_roots_r.values()) + p_fb_r
        if p_read_r > 0.0:
            in_read_b += p_read_r
            in_lbls_r.append(f"W_{src_fkid} ({_fmt_mb(p_read_r)})")

        hbm_r = in_read_b + out_nb
        t_r_us = max(w_tc_r / resources.f_tc if w_tc_r > 0.0 else 0.0, w_alu_r / resources.f_alu if w_alu_r > 0.0 else 0.0, hbm_r / resources.bw, resources.tau_g) * 1e6
        rk_regs = 64 if rk_backend == "cublas" else 48
        rk_kc = KernelContract(
            kernel_id=rkid,
            title=f"Remat Replay t{out_pid} ({' + '.join(dict.fromkeys(problem.by_id[u].name for u in stage_ops))})",
            backend=rk_backend,
            op_ids=list(stage_ops),
            op_names=[problem.by_id[u].name for u in stage_ops],
            inputs=in_lbls_r,
            outputs=[f"t{out_pid} {_fmt_shape(out_sh)} ({_fmt_mb(out_nb)})"],
            on_the_fly_recompute=recomp_tags_r,
            tile_config={
                "remat_replay": True,
                "replay_target": f"t{out_pid}",
                "param_read_bytes": int(round(p_read_r)),
                "uses_global_atomic_add": False,
            },
            est_smem_kb=0.0,
            smem_limit_kb=float(problem.device.smem_per_sm_kb),
            est_regs_per_thread=rk_regs,
            est_occupancy_pct=50.0 if rk_backend == "cublas" else 75.0,
            register_spill_risk="high" if rk_regs > int(problem.max_regs_per_thread) else "low",
            infeasible=False,
            hbm_bytes_unfused=0.0,
            hbm_bytes_fused=hbm_r,
            W_GFLOP=round((w_tc_r + w_alu_r) / 1e9, 4),
            T_unfused_us=0.0,
            T_fused_us=round(t_r_us, 3),
            notes=[
                f"Explicit backward rematerialization replay of t{out_pid} ({_fmt_mb(out_nb)}) "
                f"reading anchors + weights ({_fmt_mb(p_read_r)}) before downstream consumer(s)."
            ],
            fp_error_bound={"status": "unavailable", "kind": "remat_replay", "dtype": str(problem.dtype), "reason": "rematerialization replay step"},
        )
        replay_kernels_map[rkid] = {
            **asdict(rk_kc),
            "pass_type": "backward",
            "bwd_role": "remat",
            "critical_path": bool(is_crit_consumer),
            "overlappable_with": None,
            "fwd_kernel_id": src_fkid,
        }
        replay_raw_work[rkid] = {
            "w_tc": w_tc_r, "w_alu": w_alu_r, "w_sfu": 0.0,
            "w_tc_unfused": 0.0, "w_alu_unfused": 0.0, "w_sfu_unfused": 0.0,
            "hbm_fused": hbm_r, "hbm_unfused": 0.0,
            "t_fused_us": t_r_us, "t_unfused_us": 0.0,
        }
        return rkid

    # Wire every `recompute_in_bwd` entry to its consumers using inline Triton replay OR explicit `B_replay_*` kernels
    for e in retention.planned_entries:
        if e["decision"] != "recompute_in_bwd":
            continue
        dpid = e.get("_dag_pid")
        if dpid is None:
            continue
        cl = retention.collect_replay_closure(dpid, final_saved_tids, final_recomp_tids)
        if not cl["ok"]:
            continue
        ops_sorted = list(cl["ops"])
        heavy_ops = [u for u in ops_sorted if u in problem.by_id and _is_heavy_replay_op(problem.by_id[u])]
        triton_ops = [u for u in ops_sorted if u not in heavy_ops]

        for cid in list(e["consumer_bwd_kernels"]):
            cid_cb = bwd_cid_is_cublas.get(cid, False)
            cid_crit = bwd_cid_is_critical.get(cid, True)
            if (not cid_cb) and (not heavy_ops):
                # Pure Triton inlineable replay: deduplicate ops per consumer & wire saved anchors directly to `cid`!
                inline_ops_by_cid.setdefault(cid, set()).update(ops_sorted)
                for prid_i, pnb_i in cl["param_roots"].items():
                    pr_m = inline_param_roots_by_cid.setdefault(cid, {})
                    pr_m[prid_i] = max(pr_m.get(prid_i, 0.0), pnb_i)
                for b_lbl_i in cl["buf_labels"]:
                    primals.add_bwd_buffer_primal(cid, ("rep_buf", b_lbl_i), b_lbl_i, 0.0)
                if cl["buf_bytes"] > 0.0:
                    primals.bwd_buf_read_bytes[cid] = primals.bwd_buf_read_bytes.get(cid, 0.0) + float(cl["buf_bytes"])
                lbl_rec = f"{e['tensor_id']}(recompute)"
                if lbl_rec not in bwd_recompute_labels.setdefault(cid, []):
                    bwd_recompute_labels[cid].append(lbl_rec)
                for anc in cl["anchors"]:
                    atid = anc["tensor_id"]
                    if atid in retention.entry_by_tid and retention.entry_by_tid[atid]["decision"] != "recompute_in_bwd":
                        if cid not in retention.entry_by_tid[atid]["consumer_bwd_kernels"]:
                            retention.entry_by_tid[atid]["consumer_bwd_kernels"].append(cid)
                        _bind_bwd_read(cid, atid, float(retention.entry_by_tid[atid]["bytes"]))
                continue

            # Explicit replay kernel path (cuBLAS consumer OR heavy GEMM/Conv/FFT op in replay chain)
            pre_rep_map: dict[int, str] = {}
            for hu in heavy_ops:
                rk_h = _ensure_replay_kernel(hu, [hu], pre_replay_tids=pre_rep_map, is_crit_consumer=cid_crit)
                pre_rep_map[hu] = rk_h

            if dpid in pre_rep_map:
                # Target tensor itself was materialized by a heavy replay kernel (e.g. B_replay_t0)
                src_rk = pre_rep_map[dpid]
                ek_c = (src_rk, cid, e["tensor_id"])
                if ek_c not in seen_replay_edges:
                    seen_replay_edges.add(ek_c)
                    replay_edges.append(
                        {
                            "src_kernel": src_rk,
                            "dst_kernel": cid,
                            "tensor_id": e["tensor_id"],
                            "fwd_tensor_id": e["tensor_id"],
                            "shape": list(e["shape"]),
                            "bytes": int(e["bytes"]),
                            "bytes_MB": round(float(e["bytes"]) / 1e6, 4),
                            "l2_resident": fits_l2(float(e["bytes"]), resources.l2_b),
                            "is_skip_bypass": False,
                            "fan_in_count": 1,
                            "grad_accum_fused": False,
                            "saved_hbm_passes": 0,
                            "saved_hbm_MB": 0.0,
                        }
                    )
                _bind_bwd_read(cid, e["tensor_id"], float(e["bytes"]))
            elif cid_cb:
                # cuBLAS consumer needs materialized Triton output `t{dpid}` -> emit `B_replay_t{dpid}`!
                rk_t = _ensure_replay_kernel(dpid, triton_ops or [dpid], pre_replay_tids=pre_rep_map, is_crit_consumer=cid_crit)
                ek_c = (rk_t, cid, e["tensor_id"])
                if ek_c not in seen_replay_edges:
                    seen_replay_edges.add(ek_c)
                    replay_edges.append(
                        {
                            "src_kernel": rk_t,
                            "dst_kernel": cid,
                            "tensor_id": e["tensor_id"],
                            "fwd_tensor_id": e["tensor_id"],
                            "shape": list(e["shape"]),
                            "bytes": int(e["bytes"]),
                            "bytes_MB": round(float(e["bytes"]) / 1e6, 4),
                            "l2_resident": fits_l2(float(e["bytes"]), resources.l2_b),
                            "is_skip_bypass": False,
                            "fan_in_count": 1,
                            "grad_accum_fused": False,
                            "saved_hbm_passes": 0,
                            "saved_hbm_MB": 0.0,
                        }
                    )
                _bind_bwd_read(cid, e["tensor_id"], float(e["bytes"]))
            else:
                # Triton consumer after a heavy replay kernel: read heavy output via `bwd_cut_edges`, inline Triton ops!
                inline_ops_by_cid.setdefault(cid, set()).update(triton_ops)
                lbl_rec = f"{e['tensor_id']}(recompute)"
                if lbl_rec not in bwd_recompute_labels.setdefault(cid, []):
                    bwd_recompute_labels[cid].append(lbl_rec)
                for hu, rk_h in pre_rep_map.items():
                    htid = f"t{hu}"
                    h_nb = max(0.0, _node_primary_out_bytes(problem.by_id[hu]))
                    ek_h = (rk_h, cid, htid)
                    if ek_h not in seen_replay_edges:
                        seen_replay_edges.add(ek_h)
                        replay_edges.append(
                            {
                                "src_kernel": rk_h,
                                "dst_kernel": cid,
                                "tensor_id": htid,
                                "fwd_tensor_id": htid,
                                "shape": list(problem.by_id[hu].attrs.get("out_shape", ())),
                                "bytes": int(round(h_nb)),
                                "bytes_MB": round(h_nb / 1e6, 4),
                                "l2_resident": fits_l2(h_nb, resources.l2_b),
                                "is_skip_bypass": False,
                                "fan_in_count": 1,
                                "grad_accum_fused": False,
                                "saved_hbm_passes": 0,
                                "saved_hbm_MB": 0.0,
                            }
                        )
                    _bind_bwd_read(cid, htid, h_nb)
                for anc in cl["anchors"]:
                    atid = anc["tensor_id"]
                    # Only attach anchors directly consumed by the Triton ops (not already consumed by heavy replay!)
                    anc_needed_by_triton = False
                    for tu in triton_ops:
                        tnd = problem.by_id[tu]
                        if atid.startswith("t") and atid[1:].isdigit() and int(atid[1:]) in tnd.parents:
                            anc_needed_by_triton = True
                        elif any(primals.get_ext_tid(ext) == atid for ext in (tnd.attrs.get("external_inputs") or ()) if not ext.get("is_buffer")):
                            anc_needed_by_triton = True
                    if anc_needed_by_triton and atid in retention.entry_by_tid and retention.entry_by_tid[atid]["decision"] != "recompute_in_bwd":
                        if cid not in retention.entry_by_tid[atid]["consumer_bwd_kernels"]:
                            retention.entry_by_tid[atid]["consumer_bwd_kernels"].append(cid)
                        _bind_bwd_read(cid, atid, float(retention.entry_by_tid[atid]["bytes"]))

    # Compute deduplicated inline replay FLOPs per consumer (counting shared replay ancestors ONCE per consumer!)
    for cid, op_set_i in inline_ops_by_cid.items():
        w_dedup = 0.0
        for u in op_set_i:
            und = problem.by_id.get(u)
            if und is None:
                continue
            w_u = float(und.W_fwd)
            if w_u <= 0.0:
                w_u = max(1.0, _node_primary_out_bytes(und) / max(problem.b_elem, 1.0))
            w_dedup += w_u
        bwd_recompute_flops[cid] = w_dedup
        p_in_m = inline_param_roots_by_cid.get(cid, {})
        if p_in_m:
            p_in_b = sum(p_in_m.values())
            primals.add_bwd_buffer_primal(cid, ("inline_replay_params", cid), f"W_replay ({_fmt_mb(p_in_b)})", p_in_b)

    # Recompute exact `extra_recompute_gflop` across inline + explicit replay kernels without double-counting shared ancestors
    tot_actual_remat_w = sum(bwd_recompute_flops.values()) + sum(
        float(rw["w_tc"] + rw["w_alu"]) for rw in replay_raw_work.values()
    )
    recomp_entries_list = [e for e in retention.planned_entries if e["decision"] == "recompute_in_bwd"]
    if recomp_entries_list:
        raw_sum_e = sum(max(0.0, float(e["_recompute_w"]) * max(1, len(e["consumer_bwd_kernels"]))) for e in recomp_entries_list)
        if raw_sum_e > 0.0 and tot_actual_remat_w > 0.0:
            for e in recomp_entries_list:
                share_e = (max(0.0, float(e["_recompute_w"]) * max(1, len(e["consumer_bwd_kernels"]))) / raw_sum_e)
                e["extra_recompute_gflop"] = round((share_e * tot_actual_remat_w) / 1e9, 6)

    return Replay(
        bwd_recompute_flops=bwd_recompute_flops,
        bwd_recompute_labels=bwd_recompute_labels,
        bwd_saved_input_labels=bwd_saved_input_labels,
        bwd_saved_read_bytes=bwd_saved_read_bytes,
        bwd_store_all_read_bytes=bwd_store_all_read_bytes,
        replay_edges=replay_edges,
        replay_kernels_map=replay_kernels_map,
        replay_raw_work=replay_raw_work,
    )


def charge_writes(
    problem: BackwardProblem,
    resources: Resources,
    live: Liveness,
    primals: Primals,
    retention: Retention,
) -> ForwardTotals:

    # Charge internal saved intermediate forward writes ONCE to the producing forward kernel!
    for e in retention.planned_entries:
        if e["decision"] != "recompute_in_bwd" and e["_is_internal"] and e["_owner_fk_idx"] is not None:
            o_idx = int(e["_owner_fk_idx"])
            if 0 <= o_idx < live.n_fwd:
                primals.fwd_extra_writes.setdefault(o_idx, []).append(
                    (f"{e['tensor_id']} {_fmt_shape(e['shape'])} ({_fmt_mb(e['bytes'])}) [saved]", float(e["bytes"]))
                )

    # Apply incremental forward save writes (LSE, PhiloxRNG, internal saved intermediates) to forward contracts
    for f_i, ex_list in primals.fwd_extra_writes.items():
        fkc_u = problem.contracts[f_i]
        extra_b = 0.0
        for lbl_ex, nb_ex in ex_list:
            if lbl_ex not in fkc_u.outputs:
                fkc_u.outputs.append(lbl_ex)
            extra_b += nb_ex
        if extra_b > 0.0:
            fkc_u.hbm_bytes_fused = float(fkc_u.hbm_bytes_fused) + extra_b
            fmeta_u = problem.fwd_meta_list[f_i]
            if fmeta_u.get("g_kind") == "flash_attention" and str((fmeta_u.get("meta") or {}).get("source", "")) == "native_sdpa":
                fkc_u.hbm_bytes_unfused = float(fkc_u.hbm_bytes_unfused) + extra_b
                new_u_bw_us = (fkc_u.hbm_bytes_unfused / resources.bw) * 1e6
                if new_u_bw_us > fkc_u.T_unfused_us:
                    fkc_u.T_unfused_us = round(new_u_bw_us, 3)
            new_bw_us = (fkc_u.hbm_bytes_fused / resources.bw) * 1e6
            if new_bw_us > fkc_u.T_fused_us:
                fkc_u.T_fused_us = round(new_bw_us, 3)

    # Recompute forward totals (both fused AND unfused!) after adding forward save writes
    tot_hbm_after = float(sum(c.hbm_bytes_fused for c in problem.contracts))
    tot_t_after = float(sum(c.T_fused_us for c in problem.contracts))
    tot_t_before = float(sum(c.T_unfused_us for c in problem.contracts))
    tot_hbm_before = float(sum(c.hbm_bytes_unfused for c in problem.contracts)) + float(
        sum(float(problem.by_id[i].Q_fwd) for i in problem.eval_inv_ids)
    )

    return ForwardTotals(
        tot_hbm_after=tot_hbm_after,
        tot_hbm_before=tot_hbm_before,
        tot_t_after=tot_t_after,
        tot_t_before=tot_t_before,
    )
