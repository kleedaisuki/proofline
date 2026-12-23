"""Fusion planning: forward."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from proofline.compiler.fusion.adjoints import _node_primary_out_bytes
from proofline.compiler.fusion.attention_forward import _solve_flash_attention_contracts
from proofline.compiler.fusion.contracts import KernelContract, _fmt_mb, _fmt_shape
from proofline.compiler.fusion.fp_bounds import (
    _attach_contract_fp_bound,
    _extract_contract_reduction_len,
)
from proofline.compiler.fusion.passes import ForwardPlan, ForwardProblem, Partition
from proofline.compiler.fusion.roles import _is_fft_op
from proofline.compiler.fusion.spatial import (
    _find_on_the_fly_recompute,
    _solve_2d_sram_tile,
)

if TYPE_CHECKING:
    from proofline.graph.ir import OpNode


def emit_forward(
    problem: ForwardProblem,
    partition: Partition,
) -> ForwardPlan:

    # Map each active node to its final contract index (accounting for 2-kernel FlashDecoding expansion!)
    # First solve each raw_group to know exact contracts & contract-index mapping.
    # Notice: for a 2-kernel FlashDecoding group, incoming edges go to K_attn (first kernel),
    # and outgoing edges to downstream consumers leave from K_reduce (second kernel)!
    node_to_in_kidx: dict[int, int] = {}
    node_to_out_kidx: dict[int, int] = {}

    # Preliminary consumer lookup by raw_group index (for knowing which outputs escape each group)
    node_to_gidx: dict[int, int] = {}
    for gi, (_gk, gns, _gm) in enumerate(partition.raw_groups):
        for nd in gns:
            node_to_gidx[nd.id] = gi

    group_consumers: dict[int, set[int]] = {n.id: set() for n in partition.active_nodes}
    for nd in partition.active_nodes:
        dst_g = node_to_gidx.get(nd.id)
        for pid in nd.parents:
            if pid in group_consumers and dst_g is not None and node_to_gidx.get(pid) != dst_g:
                group_consumers[pid].add(dst_g)

    # Track which eval_inv tensors are actually consumed by which kernels (and whether they contain FFT!)
    eval_inv_has_fft: dict[int, bool] = {}
    for nid in sorted(partition.eval_inv_ids):
        nd = problem.by_id[nid]
        eval_inv_has_fft[nid] = _is_fft_op(nd) or any(eval_inv_has_fft.get(p, False) for p in nd.parents)

    cache_consumer_edges: list[tuple[int, int]] = []  # (eval_inv_pid, contract_idx)
    seen_cache_edges: set[tuple[int, int]] = set()
    cache_read_bytes_total = 0.0

    contracts: list[KernelContract] = []
    fwd_meta_list: list[dict[str, Any]] = []
    extra_internal_cut_edges: list[dict[str, Any]] = []

    def emit_contract(main: KernelContract, merge: KernelContract | None = None) -> None:
        # Keep a split producer and its consumer in the same numerical study.
        nodes: list[OpNode] = [problem.by_id[oid] for oid in main.op_ids if oid in problem.by_id]
        _attach_contract_fp_bound(
            main, dtype=problem.dtype, arch=str(problem.device.arch), knodes=nodes, merge=merge
        )
        contracts.append(main)
        if merge is not None:
            contracts.append(merge)

    for gi, (g_kind, knodes, meta) in enumerate(partition.raw_groups):
        base_k_idx = len(contracts)
        if g_kind == "flash_attention" and meta is not None:
            fa_kcs, split_edge = _solve_flash_attention_contracts(
                meta,
                problem.device,
                problem.b_elem,
                problem.dtype,
                knodes,
                eval_mode=(bool(problem.eval_mode) and not problem.include_backward),
                max_regs_per_thread=int(problem.max_regs_per_thread),
            )
            for offset, fkc in enumerate(fa_kcs):
                fkc.kernel_id = f"K{base_k_idx + offset + 1}"
                fwd_meta_list.append(
                    {
                        "g_kind": "flash_attention" if offset == 0 else "triton_fused",
                        "knodes": knodes if offset == 0 else [],
                        "meta": meta if offset == 0 else None,
                        "tile_info": None,
                    }
                )
            emit_contract(fa_kcs[0], fa_kcs[1] if split_edge is not None else None)
            first_idx = base_k_idx
            last_idx = base_k_idx + len(fa_kcs) - 1
            for nd in knodes:
                node_to_in_kidx[nd.id] = first_idx
                node_to_out_kidx[nd.id] = last_idx
                for pid in nd.parents:
                    if pid in partition.eval_inv_ids and (pid, first_idx) not in seen_cache_edges:
                        # On-the-fly causal FlashAttention does not read a cached triangular mask buffer
                        if meta.get("is_causal") and problem.by_id[pid].attrs.get("is_triangular_mask", False):
                            continue
                        seen_cache_edges.add((pid, first_idx))
                        cache_consumer_edges.append((pid, first_idx))
                        cache_read_bytes_total += float(problem.by_id[pid].attrs.get("out_bytes", 0.0))
            if split_edge is not None:
                extra_internal_cut_edges.append(
                    {
                        "src_kernel": f"K{first_idx + 1}",
                        "dst_kernel": f"K{last_idx + 1}",
                        **split_edge,
                    }
                )
            continue

        kid = f"K{base_k_idx + 1}"
        op_ids = [nd.id for nd in knodes]
        op_names = [nd.name for nd in knodes]
        in_set = set(op_ids)
        w_tot = float(sum(nd.W_fwd for nd in knodes))
        hbm_unfused = float(sum(nd.Q_fwd for nd in knodes))

        # Exact external input accounting: ALL external non-DAG inputs, ALL cross-kernel & cached parents,
        # and ALL deduplicated parameters read by this kernel.
        ext_in_bytes = 0.0
        ext_in_labels: list[str] = []
        seen_ext_keys: set[tuple[Any, ...]] = set()
        seen_parent_ids: set[int] = set()
        seen_param_roots: dict[int, float] = {}
        fallback_param_bytes = 0.0
        consumes_cached_fft = False

        for nd in knodes:
            ext_list = nd.attrs.get("external_inputs")
            if ext_list is not None:
                for ext in ext_list:
                    ek = (ext.get("root_id"), ext.get("byte_range"), ext.get("view_sig"))
                    if ek not in seen_ext_keys:
                        seen_ext_keys.add(ek)
                        ext_in_bytes += float(ext.get("bytes", 0.0))
                        idx_tag = "" if len(seen_ext_keys) == 1 else str(len(seen_ext_keys) - 1)
                        ext_in_labels.append(f"x{idx_tag} {_fmt_shape(ext.get('shape'))}")
            elif not nd.parents:
                # Fallback for synthetic OpNodes lacking `external_inputs`
                ext_in_bytes += float(nd.attrs.get("act_in_bytes", 0.0))
                act_sh = nd.attrs.get("input_act_shapes") or nd.attrs.get("in_shapes", ())
                sh0 = act_sh[0] if act_sh else ()
                ext_in_labels.append(f"x {_fmt_shape(sh0)}")

            for pid in nd.parents:
                if pid in in_set or pid in seen_parent_ids:
                    continue
                if pid in problem.by_id:
                    seen_parent_ids.add(pid)
                    pnd = problem.by_id[pid]
                    p_ob = _node_primary_out_bytes(pnd)
                    ext_in_bytes += p_ob
                    if pid in partition.eval_inv_ids:
                        ext_in_labels.append(f"cache:t{pid} {_fmt_shape(pnd.attrs.get('out_shape'))}")
                        if (pid, base_k_idx) not in seen_cache_edges:
                            seen_cache_edges.add((pid, base_k_idx))
                            cache_consumer_edges.append((pid, base_k_idx))
                            cache_read_bytes_total += p_ob
                        if eval_inv_has_fft.get(pid, False):
                            consumes_cached_fft = True
                    else:
                        ext_in_labels.append(f"t{pid} {_fmt_shape(pnd.attrs.get('out_shape'))}")

            p_root_map = nd.attrs.get("param_root_bytes")
            if isinstance(p_root_map, dict) and p_root_map:
                for prid, pnb in p_root_map.items():
                    seen_param_roots[prid] = max(seen_param_roots.get(prid, 0.0), float(pnb))
            else:
                fallback_param_bytes += float(nd.attrs.get("param_bytes", 0.0))

        ext_in_bytes += sum(seen_param_roots.values()) + fallback_param_bytes

        # Exact external output accounting: ALL tensors consumed by another kernel, returned by the model,
        # OR written back in-place to an externally visible input/parameter/buffer storage!
        ext_out_bytes = 0.0
        ext_out_labels: list[str] = []
        last_id = op_ids[-1]
        for nd in knodes:
            is_ext_out = (
                bool(group_consumers.get(nd.id))
                or (nd.id in problem.output_node_ids)
                or (nd.id in problem.mutated_external_node_ids)
                or (
                    not problem.output_node_ids
                    and not problem.mutated_external_node_ids
                    and nd.id == last_id
                    and gi == len(partition.raw_groups) - 1
                )
            )
            if is_ext_out:
                ob = _node_primary_out_bytes(nd)
                ext_out_bytes += ob
                mut_tag = " [in-place]" if (nd.id in problem.mutated_external_node_ids and nd.id not in problem.output_node_ids) else ""
                ext_out_labels.append(f"t{nd.id} {_fmt_shape(nd.attrs.get('out_shape'))} ({_fmt_mb(ob)}){mut_tag}")

        if len(knodes) == 1 and knodes[0].kind in ("embedding", "scatter_atomic", "custom", "ssm_scan", "deform_conv", "spatial_mem"):
            hbm_fused = float(knodes[0].Q_fwd)
        else:
            hbm_fused = ext_in_bytes + ext_out_bytes

        for nd in knodes:
            node_to_in_kidx[nd.id] = base_k_idx
            node_to_out_kidx[nd.id] = base_k_idx

        if g_kind == "cublas":
            nd0 = knodes[0]
            if len(knodes) >= 2:
                tag_sib = "QKV" if len(knodes) == 3 else f"{len(knodes)}x Sibling"
                lbl_short = f"Fused {tag_sib} GEMM (cuBLAS)"
            else:
                if nd0.attrs.get("is_pointwise_1x1"):
                    lbl_short = "1x1 (cuBLAS)"
                elif nd0.attrs.get("transposed"):
                    lbl_short = "ConvTranspose (cuDNN/cuBLAS)"
                else:
                    lbl_short = f"{nd0.name} (cuBLAS)"
            t_u = max(w_tot / problem.f_tc, hbm_unfused / problem.bw, float(len(knodes)) * problem.tau_g) * 1e6
            t_f = max(w_tot / problem.f_tc, hbm_fused / problem.bw, problem.tau_g) * 1e6
            cublas_regs = 64
            cublas_smem_kb = 0.0
            cublas_occ_pct = 50.0
            cublas_notes = [
                f"Concatenate {len(knodes)} sibling projections sharing exact input view into one combined cuBLAS GEMM."
                if len(knodes) >= 2
                else "Keep dense 1x1 / GEMM / Conv on cuBLAS/cuDNN Tensor Cores; fuse only adjacent bias/epilogue."
            ]
            cublas_tile_cfg: dict[str, Any] = {
                "backend": "cuBLAS/CUTLASS Tensor Core",
                "horizontal_fused_projections": len(knodes),
            }
            cublas_k = _extract_contract_reduction_len(knodes)
            if cublas_k is not None:
                cublas_tile_cfg["K"] = cublas_k

            # Solve real hardware-grounded GEMM schedule `(BM, BN, BK, warps, stages, split_k, group_m, swizzle)`
            gemm_m = int(nd0.attrs.get("m", 0) or 0)
            gemm_k = int(nd0.attrs.get("k", 0) or 0)
            gemm_n = sum(int(s.attrs.get("n", 0) or 0) for s in knodes)
            gemm_b = int(nd0.attrs.get("batch", 1) or 1)
            if (
                gemm_m <= 0
                and nd0.kind == "conv"
                and not nd0.attrs.get("is_depthwise", False)
                and int(nd0.attrs.get("groups", 1) or 1) == 1
                and all(k_c in nd0.attrs for k_c in ("batch", "h_out", "w_out", "c_out", "c_in"))
            ):
                gemm_b = 1
                gemm_m = int(nd0.attrs["batch"]) * int(nd0.attrs["h_out"]) * int(nd0.attrs["w_out"])
                gemm_n = sum(int(s.attrs.get("c_out", 0) or 0) for s in knodes)
                gemm_k = int(nd0.attrs["c_in"]) * int(nd0.attrs.get("kh", 1)) * int(nd0.attrs.get("kw", 1))
            if gemm_m > 0 and gemm_n > 0 and gemm_k > 0:
                from proofline.scheduling.schedule_solver import solve_gemm_schedule

                gs = solve_gemm_schedule(
                    gemm_m, gemm_n, gemm_k,
                    batch=gemm_b, dtype=problem.dtype, device=problem.device, top_k=2,
                    target_name=lbl_short, max_regs_per_thread=int(problem.max_regs_per_thread),
                )
                best_gs = gs.get("best_schedule")
                if best_gs is not None:
                    cublas_regs = int(best_gs["est_regs_per_thread"])
                    cublas_smem_kb = float(best_gs["staged_smem_kb"])
                    cublas_occ_pct = float(best_gs["occupancy_pct"])
                    cublas_tile_cfg.update(
                        {
                            "M": gemm_m,
                            "N": gemm_n,
                            "K": gemm_k,
                            "BLOCK_M": best_gs["BLOCK_M"],
                            "BLOCK_N": best_gs["BLOCK_N"],
                            "BLOCK_K": best_gs["BLOCK_K"],
                            "num_warps": best_gs["num_warps"],
                            "num_stages": best_gs["num_stages"],
                            "split_k": best_gs["split_k"],
                            "group_m": best_gs["group_m"],
                            "schedule_kind": best_gs["schedule_kind"],
                            "mma_instruction": best_gs["mma_instruction"],
                            "smem_swizzle": best_gs["smem_swizzle"],
                            "ctas": best_gs["cta_count"],
                            "wave_efficiency": best_gs["wave_efficiency"],
                            "littles_law_hiding_ratio": best_gs["littles_law_hiding_ratio"],
                        }
                    )
                    cublas_notes.append(
                        f"Solved candidate schedule [{best_gs['schedule_kind']}]: "
                        f"tile {best_gs['BLOCK_M']}x{best_gs['BLOCK_N']}x{best_gs['BLOCK_K']}, "
                        f"warps={best_gs['num_warps']}, stages={best_gs['num_stages']}, "
                        f"split_k={best_gs['split_k']}, GROUP_M={best_gs['group_m']} "
                        f"({best_gs['cta_count']} CTAs, wave={best_gs['wave_efficiency']*100:.1f}%, "
                        f"SMEM={cublas_smem_kb:.1f} KiB, {best_gs['smem_swizzle']})."
                    )
            if cublas_regs > int(problem.max_regs_per_thread):
                cublas_notes.append(
                    f"Register budget exceeded: est {cublas_regs} regs/thread > max_regs_per_thread={problem.max_regs_per_thread} (spill risk=high)."
                )
            emit_contract(
                KernelContract(
                    kernel_id=kid,
                    title=lbl_short,
                    backend="cublas",
                    op_ids=op_ids,
                    op_names=op_names,
                    inputs=list(dict.fromkeys(ext_in_labels))[:8],
                    outputs=list(dict.fromkeys(ext_out_labels)),
                    tile_config=cublas_tile_cfg,
                    est_smem_kb=cublas_smem_kb,
                    smem_limit_kb=float(problem.device.smem_per_sm_kb),
                    est_regs_per_thread=cublas_regs,
                    est_occupancy_pct=cublas_occ_pct,
                    register_spill_risk="high" if cublas_regs > int(problem.max_regs_per_thread) else "low",
                    infeasible=False,
                    hbm_bytes_unfused=hbm_unfused,
                    hbm_bytes_fused=hbm_fused,
                    W_GFLOP=round(w_tot / 1e9, 4),
                    T_unfused_us=round(t_u, 3),
                    T_fused_us=round(t_f, 3),
                    notes=cublas_notes,
                )
            )
            fwd_meta_list.append({"g_kind": "cublas", "knodes": knodes, "meta": None, "tile_info": None})
            continue

        tile_info = _solve_2d_sram_tile(
            knodes, problem.roles, problem.device, problem.b_elem,
            max_regs_per_thread=problem.max_regs_per_thread,
            model=partition.spatial,
        )
        remat_ops = _find_on_the_fly_recompute(knodes, problem.roles, problem.device)
        w_fused_eff = float(tile_info.get("w_fused_eff", w_tot))

        # Apples-to-apples launch baseline (`tau_g` on both unfused and fused sides);
        # repeated halo arithmetic applies ONLY to upstream ops actually recomputed (`w_fused_eff`)!
        t_unfused_us = max(w_tot / problem.f_alu, hbm_unfused / problem.bw, float(len(knodes)) * problem.tau_g) * 1e6
        t_fused_us = max(w_fused_eff / problem.f_alu, hbm_fused / problem.bw, problem.tau_g) * 1e6

        # Readable title summarizing key stages inside the fused kernel
        uniq_ops: list[str] = []
        for nd in knodes:
            short_nm = nd.name
            if "upsample_bilinear2d" in short_nm or (short_nm == "interpolate"):
                if problem.roles[nd.id][0] == "resample_up":
                    short_nm = "BilinearUp"
                elif problem.roles[nd.id][0] == "downsample_pool":
                    short_nm = "BilinearDown"
                else:
                    short_nm = "BilinearResample"
            elif short_nm == "convolution":
                short_nm = "DWConv" if nd.attrs.get("is_depthwise") else "Conv"
            if short_nm not in uniq_ops:
                uniq_ops.append(short_nm)

        if g_kind == "triton_global_fft":
            title = "Global/FFT: " + " -> ".join(uniq_ops[:4])
            if consumes_cached_fft:
                title += " (Cached Static FFT)"
        elif g_kind == "triton_global_barrier":
            title = "Global Barrier: " + " + ".join(uniq_ops[:4])
        elif tile_info["halo_radius"] > 0 and g_kind == "triton_sram_2d_tile":
            loop_tag = f" k=0..{tile_info['rolled_loop_steps'] - 1}" if tile_info.get("rolled_loop_steps", 1) >= 2 else ""
            title = f"SRAM 2D-Tile{loop_tag} (r={tile_info['halo_radius']}): " + " + ".join(uniq_ops[:5])
        else:
            title = "Fused Triton: " + " + ".join(uniq_ops[:5])

        knotes: list[str] = []
        if tile_info["infeasible"]:
            knotes.append(
                f"INFEASIBLE: minimum 2D tile requires {tile_info['est_smem_kb']:.1f} KB SMEM "
                f"(limit {problem.device.smem_per_sm_kb:.1f} KB/SM, 0.0% occupancy)."
            )
        if tile_info["halo_radius"] > 0 and g_kind == "triton_sram_2d_tile":
            knotes.append(
                f"Overlapped 2D SRAM tile ({tile_info['tile_h']}x{tile_info['tile_w']}xC{tile_info['tile_c']}, "
                f"input {tile_info['req_in_h']}x{tile_info['req_in_w']}, halo={tile_info['halo_radius']}, "
                f"+{tile_info['halo_compute_overhead_pct']:.1f}% halo tile overlap) reduces HBM traffic by {_fmt_mb(max(0.0, hbm_unfused - hbm_fused))}."
            )
        if remat_ops:
            knotes.append(f"On-the-fly recompute candidates inside registers/SMEM: {', '.join(remat_ops)}.")
        # Only claim upsampling buffer avoidance when resample_up output is ACTUALLY consumed internally (not a cut edge!)
        resample_nodes = [nd for nd in knodes if problem.roles[nd.id][0] == "resample_up"]
        if resample_nodes:
            any_resample_internal = any(
                not group_consumers.get(rnd.id) and rnd.id not in problem.output_node_ids for rnd in resample_nodes
            )
            if any_resample_internal:
                knotes.append(
                    "Coarse-to-fine upsampling fused into consumer kernel to avoid materializing the full-resolution intermediate buffer in HBM."
                )
            else:
                knotes.append(
                    "Upsampled tensor crosses a kernel boundary (cut edge) and is materialized in HBM for the downstream consumer."
                )
        if any(nd.attrs.get("is_host_sync", False) for nd in knodes):
            knotes.append("Contains host-sync op (_local_scalar_dense / .item()); cannot be fused into a device-only Triton kernel.")
        if tile_info["est_regs_per_thread"] > int(problem.max_regs_per_thread):
            knotes.append(
                f"Register budget exceeded: est {tile_info['est_regs_per_thread']} regs/thread > "
                f"max_regs_per_thread={problem.max_regs_per_thread} (spill risk=high)."
            )
        elif tile_info["register_spill_risk"] != "low":
            knotes.append(
                f"Register pressure caution (~{tile_info['est_regs_per_thread']} regs/thread, risk={tile_info['register_spill_risk']}): "
                "verify with ptxas/Triton num_warps to avoid local-memory spill."
            )
        if problem.max_halo_radius is not None and tile_info["halo_radius"] > int(problem.max_halo_radius):
            knotes.append(
                f"Halo radius {tile_info['halo_radius']} exceeds requested max_halo_radius={problem.max_halo_radius}."
            )

        triton_tile_cfg: dict[str, Any] = {
            "BLOCK_H": tile_info["tile_h"],
            "BLOCK_W": tile_info["tile_w"],
            "BLOCK_C": tile_info["tile_c"],
            "IN_TILE_H": tile_info["req_in_h"],
            "IN_TILE_W": tile_info["req_in_w"],
            "halo_radius": tile_info["halo_radius"],
            "halo_overhead_pct": tile_info["halo_compute_overhead_pct"],
        }
        triton_red_k = _extract_contract_reduction_len(knodes)
        if triton_red_k is not None:
            triton_tile_cfg["reduction_len"] = triton_red_k
        emit_contract(
            KernelContract(
                kernel_id=kid,
                title=title,
                backend=g_kind,
                op_ids=op_ids,
                op_names=op_names,
                inputs=list(dict.fromkeys(ext_in_labels))[:8],
                outputs=list(dict.fromkeys(ext_out_labels)),
                on_the_fly_recompute=remat_ops,
                tile_config=triton_tile_cfg,
                est_smem_kb=tile_info["est_smem_kb"],
                smem_limit_kb=float(problem.device.smem_per_sm_kb),
                est_regs_per_thread=tile_info["est_regs_per_thread"],
                est_occupancy_pct=tile_info["est_occupancy_pct"],
                register_spill_risk=tile_info["register_spill_risk"],
                infeasible=tile_info["infeasible"],
                hbm_bytes_unfused=hbm_unfused,
                hbm_bytes_fused=hbm_fused,
                W_GFLOP=round(w_tot / 1e9, 4),
                T_unfused_us=round(t_unfused_us, 3),
                T_fused_us=round(t_fused_us, 3),
                notes=knotes,
            )
        )
        fwd_meta_list.append({"g_kind": g_kind, "knodes": knodes, "meta": meta, "tile_info": tile_info})

    return ForwardPlan(
        cache_consumer_edges=cache_consumer_edges,
        cache_read_bytes_total=cache_read_bytes_total,
        contracts=contracts,
        extra_internal_cut_edges=extra_internal_cut_edges,
        fwd_meta_list=fwd_meta_list,
        node_to_gidx=node_to_gidx,
        node_to_in_kidx=node_to_in_kidx,
        node_to_out_kidx=node_to_out_kidx,
    )
