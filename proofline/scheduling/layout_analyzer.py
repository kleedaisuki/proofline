"""
layout_analyzer -- Tensor Layout, Stride, Vectorization, Warp Sector Coalescing & SMEM Bank-Conflict Engine.

Bridges logical tensor shapes/bytes to physical memory access behavior on GPU:
  1. Exact physical-order layout classification (scalar, empty, negative-stride, broadcast,
     row-major contiguous, 4D channels-last NHWC including degenerate singleton dims).
  2. Legal contiguous vector load/store width (`LDG.128` / `LDG.64` / `LDG.32` / scalar) enforcing
     `cand <= inner_bytes`, non-empty bounds, explicit storage-base alignment assumptions, and
     strict positive-stride TMA descriptor eligibility (`DERIVED`).
  3. Warp-level 32-byte L2/DRAM modeled sector footprint using exact merged byte intervals
     (`unique_bytes <= requested_bytes`, `0 <= util <= 100%`, `amp >= 1.0x`, `broadcast_reuse_x`) (`DERIVED`).
  4. Ordinary shared-memory 32-bank conflict simulator across ALL valid tile columns/rows with
     full-period minimal row-padding synthesis and verified CuTe `Swizzle<B, M, S>` (`S >= B`
     involution, `2**M >= vec_bytes` vector contiguity/alignment, and whole-tile allocation
     closure — zero out-of-bounds false zero-overhead claims!) (`DERIVED`).
  5. None-safe DAG layout, copy/risk separation, and edge-verified counterfactual layout plans (`STATIC`/`ESTIMATED`).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from proofline._utils import resolve_gpu
from proofline.config import settings
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU
from proofline.scheduling.access import (
    _int_or_none,
    _int_tuple_or_none,
    analyze_warp_coalescing,
    classify_tensor_layout,
    max_legal_vector_width,
)
from proofline.scheduling.banks import (  # noqa: F401 - compatibility with existing direct imports
    _analyze_smem_bank_conflicts_cached,
    _apply_cute_swizzle,
    _check_access_alignment,
    _simulate_smem_bank_conflict_way,
    _simulate_smem_bank_conflict_way_cached,
    _validate_cute_swizzle_for_tile,
    analyze_smem_bank_conflicts,
)
from proofline.scheduling.layout_policy import LAYOUT, LayoutPolicy

if TYPE_CHECKING:
    from proofline.graph.autodiff_bounds import ComputeDAG, OpNode


def _at(xs: Any, i: int = 0) -> Any:
    if xs is None:
        return None
    try:
        return xs[i] if len(xs) > i else None
    except TypeError:
        return None


def analyze_dag_layouts(
    dag: ComputeDAG,
    device: GPU | None = None,
) -> dict[str, Any]:
    """Analyze tensor layouts, vectorization alignment, copy attribution & edge-verified layout plans on a ComputeDAG.

    Strictly None-safe against partial `autodiff_bounds.py` layout metadata; separates confirmed copies
    from backend risk events (`masked_fill`); accumulates exact unrounded bytes/us; never claims
    disconnected copies as guaranteed savings for Conv/NHWC or SDPA/BSHD plans.
    """
    dev: GPU = resolve_gpu(device or settings("analysis")["gpu"], single_only=True, caller="layout")
    cap = get_arch_capability(dev)
    policy: LayoutPolicy = LAYOUT["shared_memory"]
    bw = max(float(dev.BW), 1.0)
    tau_g_us = float(dev.tau_graph) * 1e6

    by_id: dict[int, OpNode] = {n.id: n for n in dag.nodes}
    children: dict[int, list[int]] = {n.id: [] for n in dag.nodes}
    for n in dag.nodes:
        for pid in n.parents:
            if pid in children:
                children[pid].append(n.id)

    copy_events: list[dict[str, Any]] = []
    copy_risk_events: list[dict[str, Any]] = []
    alignment_issues: list[dict[str, Any]] = []
    coalescing_hotspots: list[dict[str, Any]] = []
    conv4d_nchw_nodes: list[OpNode] = []
    norm4d_nchw_nodes: list[OpNode] = []
    sdpa_bhsd_nodes: list[OpNode] = []

    raw_copy_bytes_total = 0.0
    raw_copy_us_total = 0.0
    copy_event_by_id: dict[int, dict[str, Any]] = {}

    for n in dag.nodes:
        a = n.attrs or {}
        in_shapes = a.get("in_shapes")
        in_strides = a.get("in_strides")
        in_offsets = a.get("in_storage_offsets")
        in_eb = a.get("in_elem_sizes")
        in_contig = a.get("in_contiguous")
        in_cl = a.get("in_channels_last")
        out_shape = _int_tuple_or_none(a.get("out_shape"))
        out_strides = _int_tuple_or_none(a.get("out_strides"))
        out_eb = _int_or_none(a.get("out_elem_size"))
        raw_out_cl = a.get("out_channels_last", None)
        out_cl: bool | None = raw_out_cl if isinstance(raw_out_cl, bool) else None

        sh0 = _int_tuple_or_none(_at(in_shapes, 0))
        st0 = _int_tuple_or_none(_at(in_strides, 0))
        eb0 = _int_or_none(_at(in_eb, 0))
        off0 = _int_or_none(_at(in_offsets, 0))
        c0_raw = _at(in_contig, 0)
        c0: bool | None = c0_raw if isinstance(c0_raw, bool) else None
        cl0_raw = _at(in_cl, 0)
        cl0: bool | None = cl0_raw if isinstance(cl0_raw, bool) else None

        # 1. Explicit copy / layout-materialization ops vs backend copy-risk ops (Fixes R2 P1-5!)
        nm_low = n.name.lower()
        if nm_low in ("contiguous", "clone", "_to_copy", "copy_"):
            # `copy_(dst, src)`: source is ALWAYS operand 1; if missing, NEVER pretend dst is src!
            if nm_low == "copy_":
                src_sh = _int_tuple_or_none(_at(in_shapes, 1))
                src_st = _int_tuple_or_none(_at(in_strides, 1))
                src_c_raw = _at(in_contig, 1)
                src_cl_raw = _at(in_cl, 1)
                in_layout = classify_tensor_layout(
                    src_sh, src_st,
                    is_contiguous=src_c_raw if isinstance(src_c_raw, bool) else None,
                    is_channels_last=src_cl_raw if isinstance(src_cl_raw, bool) else None,
                )
                same_layout = bool(
                    src_sh is not None and out_shape is not None and src_st is not None and out_strides is not None
                    and src_sh == out_shape and src_st == out_strides
                )
            else:
                in_layout = classify_tensor_layout(sh0, st0, is_contiguous=c0, is_channels_last=cl0)
                same_layout = bool(
                    sh0 is not None and out_shape is not None and st0 is not None and out_strides is not None
                    and sh0 == out_shape and st0 == out_strides
                )
            out_layout = classify_tensor_layout(out_shape, out_strides, is_channels_last=out_cl)
            prod_names = [f"{by_id[p].name}(id={p})" for p in n.parents if p in by_id]
            cons_names = [f"{by_id[c].name}(id={c})" for c in children.get(n.id, ()) if c in by_id]

            # Separate: no-op contiguous (rowmajor or NHWC preserved), dtype conversion, layout-preserving clone, vs true layout change
            is_noop = (
                nm_low == "contiguous"
                and same_layout
                and in_layout in ("contiguous_rowmajor", "channels_last_nhwc")
            )
            if is_noop:
                cause = f"no_op_already_{in_layout}"
                copy_status = "no_op"
                q_copy_b = 0.0
                est_copy_us = 0.0
            elif nm_low == "_to_copy" and eb0 is not None and out_eb is not None and eb0 != out_eb:
                cause = f"dtype_conversion_copy({eb0}B -> {out_eb}B)"
                copy_status = "semantic_conversion"
                q_copy_b = float(n.Q_fwd)
                est_copy_us = (q_copy_b / bw) * 1e6 + tau_g_us
            elif nm_low == "clone" and (same_layout or out_strides is None):
                cause = (
                    "explicit_or_alias_protection_clone_layout_preserved"
                    if same_layout
                    else "explicit_or_alias_protection_clone_output_layout_unknown"
                )
                copy_status = "possible_alias_copy"
                q_copy_b = float(n.Q_fwd)
                est_copy_us = (q_copy_b / bw) * 1e6 + tau_g_us
            elif (
                not same_layout
                and (
                    in_layout in ("transposed_colmajor", "strided_noncontiguous", "broadcast_stride0", "negative_stride_reversed")
                    or (in_layout == "strided_unit_inner" and out_layout == "contiguous_rowmajor")
                )
            ):
                cause = f"noncontiguous_view_materialization({in_layout} -> {out_layout})"
                copy_status = "confirmed_layout_copy"
                q_copy_b = float(n.Q_fwd)
                est_copy_us = (q_copy_b / bw) * 1e6 + tau_g_us
            elif in_layout == "channels_last_nhwc" and out_layout == "contiguous_rowmajor":
                cause = "nhwc_to_nchw_layout_thrash"
                copy_status = "confirmed_layout_copy"
                q_copy_b = float(n.Q_fwd)
                est_copy_us = (q_copy_b / bw) * 1e6 + tau_g_us
            elif nm_low == "clone":
                cause = "explicit_or_alias_protection_clone"
                copy_status = "possible_alias_copy"
                q_copy_b = float(n.Q_fwd)
                est_copy_us = (q_copy_b / bw) * 1e6 + tau_g_us
            else:
                cause = "layout_materialization"
                copy_status = "confirmed_copy"
                q_copy_b = float(n.Q_fwd)
                est_copy_us = (q_copy_b / bw) * 1e6 + tau_g_us

            if not is_noop:
                raw_copy_bytes_total += q_copy_b
                raw_copy_us_total += est_copy_us
                ev_item = {
                    "node_id": n.id,
                    "op": n.name,
                    "copy_status": copy_status,
                    "cause": cause,
                    "in_layout": in_layout,
                    "out_layout": out_layout,
                    "out_rank": len(out_shape) if out_shape is not None else None,
                    "producers": prod_names,
                    "consumers": cons_names,
                    "_raw_bytes": q_copy_b,
                    "_raw_us": est_copy_us,
                    "hbm_traffic_mb": round(q_copy_b / 1e6, 4),
                    "est_cost_us": round(est_copy_us, 3),
                    "evidence": "STATIC+ESTIMATED",
                }
                copy_events.append(ev_item)
                copy_event_by_id[n.id] = ev_item
        elif nm_low == "masked_fill":
            # Keep copy-risk events strictly separate from confirmed `copy_events`!
            copy_risk_events.append(
                {
                    "node_id": n.id,
                    "op": n.name,
                    "cause": "backend_out_of_place_copy_risk",
                    "in_layout": "preserved",
                    "out_layout": "preserved",
                    "producers": [f"{by_id[p].name}(id={p})" for p in n.parents if p in by_id],
                    "consumers": [f"{by_id[c].name}(id={c})" for c in children.get(n.id, ()) if c in by_id],
                    "op_hbm_footprint_mb": round(float(n.Q_fwd) / 1e6, 4),
                    "est_cost_us": 0.0,
                    "evidence": "STATIC_RISK",
                    "note": "Out-of-place masked_fill may issue an extra DtoD clone in eager backends; prefer `torch.where` or in-place `masked_fill_` when safe, and verify with `gap --from-trace`.",
                }
            )

        # 2. Vectorization & 16B alignment check on primary activation operand (None-safe!)
        if sh0 is not None and len(sh0) > 0 and all(s > 0 for s in sh0) and st0 is not None and len(st0) == len(sh0) and eb0 is not None and eb0 > 0:
            layout0 = classify_tensor_layout(sh0, st0, is_contiguous=c0, is_channels_last=cl0)
            # Analyze unit-stride inner axis (C=1 for NHWC, -1 otherwise!) (Fixes P2!)
            vec_axis = 1 if (layout0 == "channels_last_nhwc" and len(sh0) == 4) else (len(sh0) - 1)
            vec_info = max_legal_vector_width(
                sh0, st0, eb0,
                storage_offset_elems=off0,
                axis=vec_axis,
                max_vec_bytes=cap.max_vec_load_bytes,
            )
            mvb = vec_info["max_vec_bytes"]
            if (
                n.Q_fwd >= policy.min_operand_bytes
                and mvb is not None
                and mvb < min(cap.max_vec_load_bytes, max(eb0 * 2, 4))
            ):
                alignment_issues.append(
                    {
                        "node_id": n.id,
                        "op": n.name,
                        "shape": list(sh0),
                        "strides": list(st0),
                        "elem_bytes": eb0,
                        "layout": layout0,
                        "axis_analyzed": vec_axis,
                        "max_vec_bytes": mvb,
                        "ideal_vec_bytes": vec_info["ideal_vec_bytes"],
                        "blocker": vec_info["blocker"],
                        "recommended_inner_pad_to": vec_info["recommended_inner_pad_to"],
                        "tma_16b_aligned": vec_info["tma_16b_aligned"],
                        "alignment_assumption": vec_info["alignment_assumption"],
                        "evidence": vec_info["evidence"],
                    }
                )

            base_off_b = (off0 * eb0) if off0 is not None else None

            # 3. 4D NCHW vs Channels-Last (NHWC) warp coalescing & Tensor Core layout analysis
            if len(sh0) == 4 and sh0[1] >= 8 and sh0[2] * sh0[3] >= 16:
                if n.kind == "conv" and layout0 == "contiguous_rowmajor":
                    conv4d_nchw_nodes.append(n)
                if (
                    ("norm" in nm_low or nm_low in ("native_group_norm", "native_layer_norm", "rms_norm"))
                    and layout0 == "contiguous_rowmajor"
                ):
                    norm4d_nchw_nodes.append(n)
                    nchw_coal = analyze_warp_coalescing(
                        sh0, st0, eb0, warp_axis=1, base_offset_bytes=base_off_b,
                        warp_size=cap.warp_size, sector_bytes=cap.sector_bytes,
                    )
                    nhwc_strides = (sh0[1] * sh0[2] * sh0[3], 1, sh0[3] * sh0[1], sh0[1])
                    nhwc_coal = analyze_warp_coalescing(
                        sh0, nhwc_strides, eb0, warp_axis=1, base_offset_bytes=base_off_b,
                        warp_size=cap.warp_size, sector_bytes=cap.sector_bytes,
                    )
                    amp_v = nchw_coal["sector_amplification_x"]
                    if amp_v is not None and amp_v >= policy.sector_amplification:
                        coalescing_hotspots.append(
                            {
                                "node_id": n.id,
                                "op": n.name,
                                "shape": list(sh0),
                                "current_layout": "NCHW",
                                "current_strides": list(st0),
                                "warp_axis": 1,
                                "warp_axis_name": "C (channels)",
                                "current_sectors_per_warp": nchw_coal["sectors_touched"],
                                "ideal_sectors_per_warp": nchw_coal["ideal_sectors"],
                                "current_sector_utilization_pct": nchw_coal["sector_utilization_pct"],
                                "sector_amplification_x": amp_v,
                                "channels_last_sectors_per_warp": nhwc_coal["sectors_touched"],
                                "channels_last_utilization_pct": nhwc_coal["sector_utilization_pct"],
                                "recommended": "Propagate `torch.channels_last` (NHWC) across 4D Conv -> Norm -> Act chain, or remap Triton lanes along W and reduce C per thread.",
                                "guard": "Verify downstream ops (especially custom Triton/FFT kernels) accept NHWC without inserting hidden NCHW `.contiguous()` copies.",
                                "evidence": "DERIVED",
                                "assumption": nchw_coal["assumption"],
                            }
                        )

            # 4. Strided non-contiguous activation input to GEMM / pointwise / reduction
            if layout0 in ("transposed_colmajor", "strided_noncontiguous", "negative_stride_reversed") and n.Q_fwd >= policy.min_operand_bytes:
                coal_cur = analyze_warp_coalescing(
                    sh0, st0, eb0, warp_axis=-1, base_offset_bytes=base_off_b,
                    warp_size=cap.warp_size, sector_bytes=cap.sector_bytes,
                )
                amp_v = coal_cur["sector_amplification_x"]
                if amp_v is not None and amp_v >= policy.sector_amplification:
                    coalescing_hotspots.append(
                        {
                            "node_id": n.id,
                            "op": n.name,
                            "shape": list(sh0),
                            "current_layout": layout0,
                            "current_strides": list(st0),
                            "warp_axis": len(sh0) - 1,
                            "warp_axis_name": "innermost",
                            "current_sectors_per_warp": coal_cur["sectors_touched"],
                            "ideal_sectors_per_warp": coal_cur["ideal_sectors"],
                            "current_sector_utilization_pct": coal_cur["sector_utilization_pct"],
                            "sector_amplification_x": amp_v,
                            "recommended": "Fuse transpose into producer epilogue or remap warp lanes along the unit-stride axis (use SMEM transpose with verified padding/XOR swizzle).",
                            "guard": "Only materialize `.contiguous()` if the transposed tensor is read >= 2 times downstream.",
                            "evidence": "DERIVED",
                            "assumption": coal_cur["assumption"],
                        }
                    )

        # Require explicit BHSD layout attribute for SDPA (do not default missing layout to BHSD!)
        if n.kind == "sdpa" and str(a.get("layout", "")).lower() == "bhsd":
            sdpa_bhsd_nodes.append(n)

    # Edge-verified counterfactual whole-graph layout propagation candidates (Fixes R2 P1-4 & P1-6!)
    layout_plans: list[dict[str, Any]] = []

    def _is_4d_node(nid: int) -> bool:
        nd = by_id.get(nid)
        if nd is None:
            return False
        osh = _int_tuple_or_none((nd.attrs or {}).get("out_shape"))
        if osh is not None:
            return len(osh) == 4
        ish0 = _int_tuple_or_none(_at((nd.attrs or {}).get("in_shapes"), 0))
        return ish0 is not None and len(ish0) == 4

    def _collect_4d_preserving(starts: Sequence[int], adj: dict[int, list[int]]) -> set[int]:
        """Walk only rank-4 activation-preserving ops; stop at flatten/reshape/GEMM boundaries (Fixes R2 P1-6!)."""
        vis: set[int] = set(starts)
        q = deque(starts)
        while q:
            u = q.popleft()
            for v in adj.get(u, ()):
                if v in vis:
                    continue
                nd_v = by_id.get(v)
                if nd_v is None or nd_v.kind == "gemm" or not _is_4d_node(v):
                    continue
                vis.add(v)
                q.append(v)
        return vis

    if conv4d_nchw_nodes:
        conv_ids = [c.id for c in conv4d_nchw_nodes]
        conv_4d_desc = _collect_4d_preserving(conv_ids, children)
        norm_after_conv = [nd for nd in norm4d_nchw_nodes if nd.id in conv_4d_desc]
        # Explicitly check groups == 1 and is_depthwise is False (Fixes R2 P1-4: never treat None as dense!)
        tc_convs = [
            c for c in conv4d_nchw_nodes
            if _int_or_none(c.attrs.get("groups")) == 1 and c.attrs.get("is_depthwise") is False
        ]
        # Strictly source-lineage 4D Conv copy matching (Fixes R6 P1: prevents multi-parent `copy_(dst, src)`
        # contamination where dst matches shape while a different parent provides Conv reachability!):
        # Walk ONLY the copy's source operand lineage (`parents[1]` for `copy_`, `parents[0]` for unary layout ops),
        # requiring a direct source-preserving 4D chain back to a Conv node whose 4D shape matches `c_osh`.
        connected_copy_ids: list[int] = []
        seen_conv_cp: set[int] = set()
        conv_id_set = set(conv_ids)
        def _single_source_parent_with_shape(nd_x: OpNode, req_shape: tuple[int, ...]) -> int | None:
            """Return the unique source parent ID of `nd_x` if operand role & 4D shape strictly match `req_shape`."""
            nm_x = nd_x.name.lower()
            if nm_x == "copy_":
                # `copy_(dst, src)`: source MUST be operand 1 (never dst operand 0!)
                if len(nd_x.parents) < 2:
                    return None
                src_sh_x = _int_tuple_or_none(_at((nd_x.attrs or {}).get("in_shapes"), 1))
                return nd_x.parents[1] if src_sh_x == req_shape else None
            if len(nd_x.parents) != 1:
                return None
            src_sh_x = _int_tuple_or_none(_at((nd_x.attrs or {}).get("in_shapes"), 0))
            return nd_x.parents[0] if src_sh_x == req_shape else None

        for cid, cev in copy_event_by_id.items():
            if cid not in conv_4d_desc or cev.get("out_rank") != 4:
                continue
            if not ("nhwc" in cev["cause"] or cev["copy_status"] == "confirmed_layout_copy"):
                continue
            c_nd_cp = by_id.get(cid)
            if c_nd_cp is None:
                continue
            c_osh = _int_tuple_or_none((c_nd_cp.attrs or {}).get("out_shape"))
            if c_osh is None or len(c_osh) != 4:
                continue
            first_src = _single_source_parent_with_shape(c_nd_cp, c_osh)
            if first_src is None:
                continue
            # Follow operand-role-verified, shape-preserving 4D source lineage at EVERY hop! (Fixes R7 P1!)
            vis_src: set[int] = {cid}
            q_src = deque([first_src])
            found_same_path_conv = False
            while q_src:
                u = q_src.popleft()
                if u in vis_src:
                    continue
                vis_src.add(u)
                nd_u = by_id.get(u)
                if nd_u is None or nd_u.kind == "gemm":
                    continue
                u_osh = _int_tuple_or_none((nd_u.attrs or {}).get("out_shape"))
                if u_osh != c_osh:
                    continue
                if u in conv_id_set:
                    found_same_path_conv = True
                    break
                nxt_src = _single_source_parent_with_shape(nd_u, c_osh)
                if nxt_src is not None:
                    q_src.append(nxt_src)
            if found_same_path_conv and cid not in seen_conv_cp:
                seen_conv_cp.add(cid)
                connected_copy_ids.append(cid)
        cand_saved_b = sum(float(copy_event_by_id[cid]["_raw_bytes"]) for cid in connected_copy_ids)
        cand_saved_us = sum(float(copy_event_by_id[cid]["_raw_us"]) for cid in connected_copy_ids)
        # None-safe footprint aggregation (Fixes R2 P1-4!)
        conv_act_b = 0.0
        conv_act_complete = True
        for c in tc_convs:
            ai = c.attrs.get("act_in_bytes")
            ob = c.attrs.get("out_bytes")
            if ai is None or ob is None or isinstance(ai, bool) or isinstance(ob, bool):
                conv_act_complete = False
            else:
                conv_act_b += float(ai) + float(ob)
        layout_plans.append(
            {
                "plan_id": "propagate_channels_last_nhwc",
                "title": "Propagate `torch.channels_last` (NHWC) across connected 4D Conv/Norm/Act subgraph",
                "affected_nodes": len(conv4d_nchw_nodes) + len(norm_after_conv),
                "dense_tc_convs": len(tc_convs),
                "connected_copy_event_ids": connected_copy_ids,
                "guaranteed_saved_copy_mb": 0.0,
                "candidate_copy_saved_mb": round(cand_saved_b / 1e6, 4),
                "candidate_copy_saved_us": round(cand_saved_us, 3),
                "tc_conv_activation_footprint_mb": round(conv_act_b / 1e6, 4) if conv_act_complete else None,
                "pytorch_change": "model.to(memory_format=torch.channels_last); x = x.to(memory_format=torch.channels_last)",
                "downstream_guard": (
                    "Ensure downstream ops (custom Triton/FFT/flatten) either consume NHWC natively or transition once at a "
                    "single Min-Cut boundary; savings require verifying no new NCHW conversion copies are introduced."
                ),
                "evidence": "ESTIMATED",
            }
        )

    if alignment_issues:
        pad_targets = [x for x in alignment_issues if x.get("recommended_inner_pad_to") is not None]
        if pad_targets:
            ex = pad_targets[0]
            ax_e = int(ex.get("axis_analyzed", len(ex["shape"]) - 1))
            layout_plans.append(
                {
                    "plan_id": "pad_inner_dim_16b_vector_alignment",
                    "title": f"Pad unaligned inner dim ({ex['shape'][ax_e]} -> {ex['recommended_inner_pad_to']}) for 16B `LDG.128`/TMA alignment",
                    "affected_nodes": len(pad_targets),
                    "example_node": f"{ex['op']}(id={ex['node_id']})",
                    "current_max_vec_bytes": ex["max_vec_bytes"],
                    "target_vec_bytes": ex["ideal_vec_bytes"],
                    "downstream_guard": (
                        "Prefer physical stride/pitch padding over changing logical shape. If logically padded, "
                        "apply valid-length masks (-inf before softmax/max, original unpadded denominator for mean/var, "
                        "zero-pad only for sum/GEMM) so mathematical outputs remain invariant."
                    ),
                    "evidence": "DERIVED",
                }
            )

    if sdpa_bhsd_nodes:
        # Order-independent SDPA QKV attribution: verify `cid in s_nd.parents` even for explicit `qkv_parent_ids`,
        # and aggregate verified vs unverified sets independently so consumer order never suppresses provenance! (Fixes R5 P1!)
        verified_sdpa_cp: set[int] = set()
        unverified_sdpa_cp: set[int] = set()
        for s_nd in sdpa_bhsd_nodes:
            q_shape = _int_tuple_or_none(_at((s_nd.attrs or {}).get("in_shapes"), 0))
            if q_shape is None or len(q_shape) != 4:
                continue
            parent_set = set(s_nd.parents)
            explicit_qkv = (s_nd.attrs or {}).get("qkv_parent_ids")
            explicit_set = (
                {pid for pid in explicit_qkv if pid in parent_set}
                if isinstance(explicit_qkv, (list, tuple, set))
                else set()
            )
            for cid in s_nd.parents:
                if cid not in copy_event_by_id:
                    continue
                cev = copy_event_by_id[cid]
                if not cev["cause"].startswith("noncontiguous_view_materialization"):
                    continue
                if cev.get("out_rank") != 4:
                    continue
                c_nd = by_id.get(cid)
                c_osh = _int_tuple_or_none((c_nd.attrs or {}).get("out_shape")) if c_nd is not None else None
                if c_osh is None or len(c_osh) != 4 or c_osh != q_shape:
                    continue
                if cid in explicit_set:
                    verified_sdpa_cp.add(cid)
                else:
                    unverified_sdpa_cp.add(cid)
        sdpa_copy_ids = sorted(verified_sdpa_cp)
        sdpa_unverified_ids = sorted(unverified_sdpa_cp - verified_sdpa_cp)
        if sdpa_copy_ids or sdpa_unverified_ids:
            sdpa_saved_b = sum(float(copy_event_by_id[cid]["_raw_bytes"]) for cid in sdpa_copy_ids)
            sdpa_saved_us = sum(float(copy_event_by_id[cid]["_raw_us"]) for cid in sdpa_copy_ids)
            layout_plans.append(
                {
                    "plan_id": "keep_bshd_for_flash_attention",
                    "title": "Use native `BSHD` layout directly into FlashAttention to eliminate upstream rank-4 QKV `.transpose(1,2).contiguous()` copies",
                    "affected_nodes": len(sdpa_bhsd_nodes),
                    "connected_copy_event_ids": sdpa_copy_ids,
                    "unverified_parent_copy_event_ids": sdpa_unverified_ids,
                    "qkv_operand_provenance": "explicit" if sdpa_copy_ids else "unavailable",
                    "guaranteed_saved_copy_mb": 0.0,
                    "candidate_copy_saved_mb": round(sdpa_saved_b / 1e6, 4) if sdpa_copy_ids else None,
                    "candidate_copy_saved_us": round(sdpa_saved_us, 3) if sdpa_copy_ids else None,
                    "downstream_guard": (
                        "PyTorch `F.scaled_dot_product_attention` expects `BHSD` (zero-copy view if QKV split avoids `.contiguous()`); "
                        "FlashAttention-2/3 `flash_attn_func` natively takes `BSHD`. Savings are summed only for copies with explicit Q/K/V operand provenance."
                    ),
                    "evidence": "ESTIMATED",
                }
            )

    clean_copy_events = [{k: v for k, v in ev.items() if not k.startswith("_")} for ev in copy_events]

    return {
        "device": dev.name,
        "arch": cap.arch,
        "sector_bytes": cap.sector_bytes,
        "max_vec_load_bytes": cap.max_vec_load_bytes,
        "n_copy_events": len(clean_copy_events),
        "n_copy_risk_events": len(copy_risk_events),
        "total_explicit_copy_mb": round(raw_copy_bytes_total / 1e6, 4),
        "est_explicit_copy_us": round(raw_copy_us_total, 3),
        "copy_events": clean_copy_events,
        "copy_risk_events": copy_risk_events,
        "n_alignment_issues": len(alignment_issues),
        "alignment_issues": alignment_issues,
        "n_coalescing_hotspots": len(coalescing_hotspots),
        "coalescing_hotspots": coalescing_hotspots,
        "layout_plans": layout_plans,
        "evidence": {
            "strides_and_alignment": "STATIC",
            "modeled_sector_footprint_and_vec_width": "DERIVED",
            "copy_time_and_propagation_gain": "ESTIMATED",
        },
    }
