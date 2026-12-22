"""Fusion planning: partition."""
from __future__ import annotations

from typing import Any, Callable, Sequence

from proofline._native.fusion import Graph
from proofline.compiler.fusion.attention_pattern import _detect_manual_attention_groups
from proofline.compiler.fusion.passes import ForwardProblem, Partition
from proofline.compiler.fusion.policy import PartitionPolicy, partition_policy
from proofline.compiler.fusion.roles import (
    _compatible_cublas_siblings,
    _detect_eval_invariant_nodes,
    _is_fft_op,
)
from proofline.compiler.fusion.spatial import _solve_2d_sram_tile
from proofline.graph.autodiff_bounds import (
    OpNode,
)


def partition_graph(
    problem: ForwardProblem,
) -> Partition:

    policy: PartitionPolicy = partition_policy()
    small_tensor_limit: float = policy.small_tensor_bytes(problem.l2_b)

    # 1. Pure deterministic eval-invariant static weight subgraph hoisting
    #    When include_backward=True, NEVER hoist any node touching/depending on a trainable parameter!
    eval_inv_ids = (
        _detect_eval_invariant_nodes(problem.nodes, exclude_trainable_params=bool(problem.include_backward))
        if problem.eval_mode
        else set()
    )
    active_nodes = [n for n in problem.nodes if n.id not in eval_inv_ids]
    active_by_id = {n.id: n for n in active_nodes}

    graph: Graph = Graph([n.id for n in active_nodes], [n.parents for n in active_nodes])
    is_convex: Callable[[Sequence[int]], bool] = graph.convex

    def quotient(groups: Sequence[tuple[str, list[OpNode], dict[str, Any] | None]]) -> list[int] | None:
        return graph.quotient([[node.id for node in group] for _, group, _ in groups])

    # Precompute use counts on active nodes
    active_use_cnt: dict[int, int] = {n.id: 0 for n in active_nodes}
    for n in active_nodes:
        for p in n.parents:
            if p in active_use_cnt:
                active_use_cnt[p] += 1

    # 2. Detect unfused manual Attention subgraphs -> FlashAttention / FlashDecoding
    manual_attns = _detect_manual_attention_groups(
        active_nodes, problem.b_elem, problem.output_node_ids, is_convex, problem.by_id
    )
    attn_node_to_group: dict[int, dict[str, Any]] = {}
    for ag in manual_attns:
        for oid in ag["op_ids"]:
            attn_node_to_group[oid] = ag

    # 3. Partition remaining nodes with convexity & quotient-acyclicity guards
    raw_groups: list[tuple[str, list[OpNode], dict[str, Any] | None]] = []
    emitted_attn_anchors: set[int] = set()

    cur_kind = ""
    cur_nodes: list[OpNode] = []

    def _flush() -> None:
        nonlocal cur_kind, cur_nodes
        if cur_nodes:
            raw_groups.append((cur_kind, cur_nodes, None))
            cur_kind = ""
            cur_nodes = []

    def _can_merge_into_group(target_idx: int, extra_nodes: list[OpNode]) -> bool:
        existing_nodes = raw_groups[target_idx][1]
        cand_ids = [x.id for x in existing_nodes] + [x.id for x in extra_nodes]
        if not is_convex(cand_ids):
            return False
        trial_groups = list(raw_groups)
        gk, gns, gm = trial_groups[target_idx]
        trial_groups[target_idx] = (gk, [*gns, *extra_nodes], gm)
        if cur_nodes:
            trial_groups.append((cur_kind, cur_nodes, None))
        return quotient(trial_groups) is not None

    def _can_append_cur(extra_node: OpNode) -> bool:
        if not cur_nodes:
            return True
        cand_ids = [x.id for x in cur_nodes] + [extra_node.id]
        if not is_convex(cand_ids):
            return False
        trial_groups = [*raw_groups, (cur_kind, [*cur_nodes, extra_node], None)]
        return quotient(trial_groups) is not None

    for n in active_nodes:
        # Handle manual unfused attention cluster (verified convex & quotient-acyclic!)
        if n.id in attn_node_to_group:
            ag = attn_node_to_group[n.id]
            if ag["anchor_id"] not in emitted_attn_anchors:
                _flush()
                cand_nodes_attn = [problem.by_id[i] for i in ag["op_ids"]]
                trial = [*raw_groups, ("flash_attention", cand_nodes_attn, ag)]
                if quotient(trial) is not None:
                    emitted_attn_anchors.add(ag["anchor_id"])
                    raw_groups.append(("flash_attention", cand_nodes_attn, ag))
                else:
                    # Reject this manual attention cluster if interacting with existing groups would form a cycle
                    for oid in ag["op_ids"]:
                        attn_node_to_group.pop(oid, None)
                    # Fall through to partition `n` ordinarily
                    role, r_rad = problem.roles[n.id]
                    raw_groups.append(("cublas" if role == "gemm_cublas" else "triton_fused", [n], None))
            continue

        role, r_rad = problem.roles[n.id]

        # Native SDPA -> FlashAttention / FlashDecoding contract (including GQA repeat_interleave / HF expand+reshape!)
        if role == "sdpa_native":
            _flush()
            h_q_v = int(n.attrs.get("h_q", 1))
            h_kv_v = int(n.attrs.get("h_kv", h_q_v))
            h_k_v = int(n.attrs.get("h_k", h_kv_v))
            h_v_v = int(n.attrs.get("h_v", h_kv_v))
            batch_v = int(n.attrs.get("batch", 1))
            b_heads_v = int(n.attrs.get("b_heads", 1))
            kv_tot_v = int(n.attrs.get("kv_heads_total", batch_v * h_kv_v if h_kv_v > 0 else b_heads_v))
            k_tot_v = int(n.attrs.get("k_heads_total", kv_tot_v))
            v_tot_v = int(n.attrs.get("v_heads_total", kv_tot_v))
            gqa_parent_ids: list[int] = []
            cand_inf_h_kv: int | None = None

            # Provenance from autodiff_bounds (expand+clone / repeat_interleave / verified MQA repeat)
            inf_h_kv = n.attrs.get("inferred_h_kv")
            raw_exp_ids = list(n.attrs.get("gqa_expand_node_ids") or ())
            if inf_h_kv is not None and 0 < int(inf_h_kv) < h_q_v and (h_q_v % int(inf_h_kv) == 0):
                cand_inf_h_kv = int(inf_h_kv)
                for pid in raw_exp_ids:
                    if (
                        pid in active_by_id
                        and pid not in problem.output_node_ids
                        and active_use_cnt.get(pid, 0) == 1
                        and pid not in gqa_parent_ids
                    ):
                        gqa_parent_ids.append(pid)

            # Direct repeat_interleave fallback (strictly requires BOTH K and V to agree; NEVER fold arbitrary index_select or repeat!)
            if cand_inf_h_kv is None:
                in_ps = n.attrs.get("input_parents") or ()
                k_pid = in_ps[1] if len(in_ps) > 1 else None
                v_pid = in_ps[2] if len(in_ps) > 2 else None
                kpnd = active_by_id.get(k_pid) if k_pid is not None else None
                vpnd = active_by_id.get(v_pid) if v_pid is not None else None
                if (
                    kpnd is not None
                    and vpnd is not None
                    and "repeat_interleave" in kpnd.name
                    and "repeat_interleave" in vpnd.name
                ):
                    kp_in = kpnd.attrs.get("in_shapes", ())
                    vp_in = vpnd.attrs.get("in_shapes", ())
                    if (
                        kp_in
                        and vp_in
                        and len(kp_in[0]) >= 4
                        and len(vp_in[0]) >= 4
                        and int(kp_in[0][-3]) == int(vp_in[0][-3])
                        and 0 < int(kp_in[0][-3]) < h_q_v
                        and (h_q_v % int(kp_in[0][-3]) == 0)
                    ):
                        cand_inf_h_kv = int(kp_in[0][-3])
                        for pid_g in (k_pid, v_pid):
                            if (
                                pid_g is not None
                                and pid_g not in problem.output_node_ids
                                and active_use_cnt.get(pid_g, 0) == 1
                                and pid_g not in gqa_parent_ids
                            ):
                                gqa_parent_ids.append(pid_g)

            # Absorb standalone GQA expand groups only when convexity + acyclicity hold
            absorbed_gqa: list[int] = []
            if gqa_parent_ids:
                cand_ids = [n.id, *gqa_parent_ids]
                if is_convex(cand_ids):
                    trial_groups = [
                        (gk, [x for x in gns if x.id not in gqa_parent_ids], gm)
                        for gk, gns, gm in raw_groups
                        if any(x.id not in gqa_parent_ids for x in gns)
                    ]
                    trial_groups.append(("flash_attention", [n, *(problem.by_id[p] for p in gqa_parent_ids)], None))
                    if quotient(trial_groups) is not None:
                        raw_groups = [
                            (gk, [x for x in gns if x.id not in gqa_parent_ids], gm)
                            for gk, gns, gm in raw_groups
                            if any(x.id not in gqa_parent_ids for x in gns)
                        ]
                        absorbed_gqa = list(gqa_parent_ids)

            layout_nat = str(n.attrs.get("layout", "bhsd"))
            k_sh_nat = n.attrs.get("k_shape")
            v_sh_nat = n.attrs.get("v_shape")
            # Reconstruct pre-expand K/V shapes & head counts whenever GQA expansion is absorbed (or zero-copy)
            if cand_inf_h_kv is not None and (absorbed_gqa or not raw_exp_ids):
                h_kv_v = min(h_kv_v, cand_inf_h_kv)
                h_k_v = h_kv_v
                h_v_v = h_kv_v
                kv_tot_v = batch_v * h_kv_v if batch_v > 0 else h_kv_v
                k_tot_v = kv_tot_v
                v_tot_v = kv_tot_v
                head_ax = -2 if layout_nat == "bshd" else -3
                if k_sh_nat and len(k_sh_nat) >= abs(head_ax):
                    kl = list(k_sh_nat)
                    kl[head_ax] = h_kv_v
                    k_sh_nat = tuple(kl)
                if v_sh_nat and len(v_sh_nat) >= abs(head_ax):
                    vl = list(v_sh_nat)
                    vl[head_ax] = h_kv_v
                    v_sh_nat = tuple(vl)

            d_qk_v = int(n.attrs.get("d_qk", n.attrs.get("d_head", 64)))
            d_v_v = int(n.attrs.get("d_v", d_qk_v))
            ag_nat = {
                "op_ids": [n.id, *absorbed_gqa],
                "anchor_id": n.id,
                "batch": batch_v,
                "b_heads": b_heads_v,
                "kv_heads_total": kv_tot_v,
                "k_heads_total": k_tot_v,
                "v_heads_total": v_tot_v,
                "h_q": h_q_v,
                "h_k": h_k_v,
                "h_v": h_v_v,
                "h_kv": h_kv_v,
                "n_q": int(n.attrs.get("n_q", 0)),
                "n_kv": int(n.attrs.get("n_kv", 0)),
                "d_qk": d_qk_v,
                "d_v": d_v_v,
                "is_causal": bool(n.attrs.get("is_causal", False)),
                "causal_alignment": str(n.attrs.get("causal_alignment", "top_left")),
                "window_size": n.attrs.get("window_size", (-1, -1)),
                "has_window_mask": bool(n.attrs.get("has_window_mask", False)),
                "has_bias": False,
                "has_attn_mask": bool(n.attrs.get("has_attn_mask", False)),
                "attn_mask_bytes": float(n.attrs.get("attn_mask_bytes", 0.0)),
                "attn_mask_is_float": bool(n.attrs.get("attn_mask_is_float", False)),
                "attn_mask_is_bool": bool(n.attrs.get("attn_mask_is_bool", False)),
                "attn_mask_carries_grad": bool(n.attrs.get("attn_mask_carries_grad", False)),
                "attn_mask_shape": n.attrs.get("attn_mask_shape", ()),
                "q_carries_grad": bool(n.attrs.get("q_carries_grad", True)),
                "k_carries_grad": bool(n.attrs.get("k_carries_grad", True)),
                "v_carries_grad": bool(n.attrs.get("v_carries_grad", True)),
                "has_softcap": bool(n.attrs.get("has_softcap", False)),
                "softcap": n.attrs.get("softcap", None),
                "dropout_p": float(n.attrs.get("dropout_p", 0.0)),
                "scale": n.attrs.get("scale", None),
                "layout": layout_nat,
                "q_shape": n.attrs.get("q_shape"),
                "k_shape": k_sh_nat,
                "v_shape": v_sh_nat,
                "out_shape": n.attrs.get("out_shape"),
                "absorbed_gqa": bool(absorbed_gqa or (cand_inf_h_kv is not None and not raw_exp_ids)),
                "eliminated_hbm_bytes": sum(float(problem.by_id[p].Q_fwd) for p in absorbed_gqa),
                "source": "native_sdpa",
            }
            raw_groups.append(("flash_attention", [n, *(problem.by_id[p] for p in absorbed_gqa)], ag_nat))
            continue

        # Heavy cuBLAS 1x1 / Linear / Dense Conv / ConvTranspose anchor
        if role == "gemm_cublas":
            # Keep coarse-grid 1x1 projection (`W_post_acc`) inside a global FFT kernel if output is small (<= 4 MB)
            if (
                cur_kind == "triton_global_fft"
                and n.attrs.get("is_pointwise_1x1", False)
                and float(n.attrs.get("out_bytes", 1e9)) <= small_tensor_limit
                and _can_append_cur(n)
            ):
                cur_nodes.append(n)
                _flush()  # Cut right after coarse projection -> Min-Cut edge
                continue
            _flush()
            # Merge consecutive compatible sibling GEMMs sharing the EXACT same input view signature
            if (
                raw_groups
                and raw_groups[-1][0] == "cublas"
                and _compatible_cublas_siblings(raw_groups[-1][1][0], n)
                and all(p not in {x.id for x in raw_groups[-1][1]} for p in n.parents)
                and _can_merge_into_group(len(raw_groups) - 1, [n])
            ):
                raw_groups[-1][1].append(n)
                continue
            raw_groups.append(("cublas", [n], None))
            continue

        # Absorb trailing layout-copy (`clone`/`contiguous`/`to`) after FlashAttention ONLY when parent does NOT escape
        # (not a model output, single active use, not an in-place external write) and keep metadata `op_ids` synchronized!
        if (
            n.name in ("clone", "contiguous", "to", "_to_copy")
            and raw_groups
            and raw_groups[-1][0] == "flash_attention"
            and n.parents
            and n.id not in problem.mutated_external_node_ids
            and all(
                p in {x.id for x in raw_groups[-1][1]}
                and p not in problem.output_node_ids
                and active_use_cnt.get(p, 0) == 1
                for p in n.parents
            )
            and _can_merge_into_group(len(raw_groups) - 1, [n])
        ):
            raw_groups[-1][1].append(n)
            if raw_groups[-1][2] is not None:
                raw_groups[-1][2]["op_ids"] = [x.id for x in raw_groups[-1][1]]
            continue

        # Downsample pool starts the coarse-grid / FFT block so the high-res input enters once
        if role == "downsample_pool":
            _flush()
            cur_kind = "triton_global_fft"
            cur_nodes = [n]
            continue

        # Global barrier (FFT vs global reduction / BatchNorm / GroupNorm / spatial softmax / host sync)
        if role == "global_barrier":
            is_fft = _is_fft_op(n)
            small_fft = is_fft and float(n.attrs.get("out_bytes", 0.0)) <= small_tensor_limit
            if (
                small_fft
                and cur_kind == "triton_global_fft"
                and _can_append_cur(n)
            ):
                cur_nodes.append(n)
            else:
                _flush()
                if is_fft:
                    cur_kind = "triton_global_fft"
                    cur_nodes = [n]
                    if not small_fft:
                        _flush()
                else:
                    # Non-FFT global reduction / BatchNorm / GroupNorm / host sync: isolated barrier kernel!
                    raw_groups.append(("triton_global_barrier", [n], None))
            continue

        # Resample-up (Bilinear Up): hard cut BEFORE it, then pull `resample_up` INTO downstream consumer kernel
        if role == "resample_up":
            _flush()
            cur_kind = "triton_sram_2d_tile"
            cur_nodes = [n]
            continue

        # Coarse-scale pointwise right after FFT stays inside FFT kernel until upsample or large tensor
        if cur_kind == "triton_global_fft":
            out_b = float(n.attrs.get("out_bytes", 0.0))
            if out_b <= small_tensor_limit and role in ("pointwise", "norm") and _can_append_cur(n):
                cur_nodes.append(n)
                continue
            _flush()

        cand_nodes = [*cur_nodes, n]
        tile_check = _solve_2d_sram_tile(cand_nodes, problem.roles, problem.device, problem.b_elem, max_regs_per_thread=problem.max_regs_per_thread)
        exceeds_budget = (
            len(cur_nodes) > 0
            and (
                tile_check["infeasible"]
                or tile_check["est_smem_kb"] > float(problem.device.smem_per_sm_kb) * policy.split_smem_fraction
                or tile_check["est_regs_per_thread"] > int(problem.max_regs_per_thread)
                or tile_check["halo_compute_overhead_pct"] > float(problem.max_halo_overhead_pct)
                or (problem.max_halo_radius is not None and tile_check["halo_radius"] > int(problem.max_halo_radius))
                or (not _can_append_cur(n))
            )
        )
        # Separate initial large-kernel DWConv (e.g. 7x7 r=3) from subsequent multi-step 3x3 recurrent tile
        cur_has_big_stencil = any(problem.roles[x.id][1] >= 3 for x in cur_nodes)
        if cur_has_big_stencil and role == "spatial_stencil" and r_rad >= 1 and len(cur_nodes) >= 2:
            exceeds_budget = True

        if exceeds_budget:
            _flush()
            cur_kind = "triton_sram_2d_tile" if role in ("spatial_stencil", "resample_up") else "triton_fused"
            cur_nodes = [n]
        else:
            if not cur_nodes:
                cur_kind = "triton_sram_2d_tile" if role in ("spatial_stencil", "resample_up") else "triton_fused"
            elif role in ("spatial_stencil", "resample_up"):
                cur_kind = "triton_sram_2d_tile"
            cur_nodes.append(n)

    _flush()

    # 4. Topologically sort emitted groups & guarantee strict quotient-DAG acyclicity!
    topo_order = quotient(raw_groups)
    if topo_order is None:
        # Defensive fallback: split all non-singleton groups into singletons and re-sort
        problem.warnings_list.append("Contracted graph cycle detected during fallback; split into acyclic single-op kernels.")
        raw_groups = [
            (
                "cublas" if problem.roles[nd.id][0] == "gemm_cublas" else (
                    "triton_global_barrier" if problem.roles[nd.id][0] == "global_barrier" else (
                        "triton_sram_2d_tile" if problem.roles[nd.id][0] in ("spatial_stencil", "resample_up") else "triton_fused"
                    )
                ),
                [nd],
                None,
            )
            for nd in active_nodes
        ]
        topo_order = quotient(raw_groups)
        assert topo_order is not None, "Original traced DAG must be acyclic"
    raw_groups = [raw_groups[i] for i in topo_order]

    return Partition(
        active_nodes=active_nodes,
        eval_inv_ids=eval_inv_ids,
        raw_groups=raw_groups,
    )
