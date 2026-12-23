"""Translate logical DAG metadata to a native layout study and render its decisions."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from proofline._native import layout_study as native
from proofline._utils import resolve_gpu
from proofline.config import settings
from proofline.hardware.arch_specs import ArchCapability, get_arch_capability
from proofline.hardware.devices import GPU
from proofline.scheduling.access import (
    _int_or_none,
    _int_tuple_or_none,
    _vector_blocker,
    _warp_assumption,
    analyze_warp_coalescing,  # noqa: F401 - compatibility re-export
    classify_tensor_layout,
    max_legal_vector_width,  # noqa: F401 - compatibility re-export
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
    from proofline.graph.ir import ComputeDAG, OpNode

Report = dict[str, Any]


def _at(xs: Any, i: int = 0) -> Any:
    if xs is None:
        return None
    try:
        return xs[i] if len(xs) > i else None
    except TypeError:
        return None


def _bytes(value: Any) -> float | None:
    return None if value is None or isinstance(value, bool) else float(value)


class _Capture:
    """IDs and tuple identities are scoped to this request, not the machine word size."""

    def __init__(self, dag: ComputeDAG, cap: ArchCapability) -> None:
        self.cap: ArchCapability = cap
        self.nodes: list[OpNode] = sorted(dag.nodes, key=lambda node: node.id)
        self.index: dict[int, int] = {node.id: i for i, node in enumerate(self.nodes)}
        self.keys: dict[tuple[int, ...], int] = {}
        self.primary: dict[int, native.View] = {}
        self.outputs: dict[int, native.View] = {}
        self.rows: list[native.Row] = [self._row(n) for n in dag.nodes]

    def _view(
        self,
        shape: object,
        strides: object,
        element: object,
        offset: object,
        contiguous: object,
        last: object,
    ) -> native.View:
        sh: native.Dims = _int_tuple_or_none(shape)
        st: native.Dims = _int_tuple_or_none(strides)
        return (
            self.keys.setdefault(sh, len(self.keys)) if sh is not None else None,
            self.keys.setdefault(st, len(self.keys)) if st is not None else None,
            sh,
            st,
            _int_or_none(element),
            _int_or_none(offset),
            contiguous is True,
            last is True,
        )

    def _row(self, node: OpNode) -> native.Row:
        a: Report = node.attrs or {}
        key: int = self.index[node.id]
        name: str = node.name.lower()

        def operand(i: int) -> native.View:
            return self._view(
                _at(a.get("in_shapes"), i),
                _at(a.get("in_strides"), i),
                _at(a.get("in_elem_sizes"), i),
                _at(a.get("in_storage_offsets"), i),
                _at(a.get("in_contiguous"), i),
                _at(a.get("in_channels_last"), i),
            )

        self.primary[key] = operand(0)
        self.outputs[key] = self._view(
            a.get("out_shape"),
            a.get("out_strides"),
            a.get("out_elem_size"),
            None,
            None,
            a.get("out_channels_last"),
        )
        qkv: object = a.get("qkv_parent_ids")
        operands: object = a.get("input_parents")
        depthwise: object = a.get("is_depthwise")
        # A missing edge retains its original operand slot: the second input
        # of copy_(destination, source) can itself be an external operand.
        return (
            key,
            name,
            node.kind,
            [self.index.get(p, -1) for p in node.parents],
            float(node.Q_fwd),
            self.primary[key],
            operand(1) if name == "copy_" else None,
            self.outputs[key],
            _int_or_none(a.get("groups")),
            depthwise if isinstance(depthwise, bool) else None,
            str(a.get("layout", "")).lower() == "bhsd",
            _bytes(a.get("act_in_bytes")),
            _bytes(a.get("out_bytes")),
            [self.index.get(p, -1) for p in qkv]
            if isinstance(qkv, (list, tuple, set))
            else [],
            [self.index.get(p) for p in operands]
            if isinstance(operands, (list, tuple))
            else None,
        )

    def reduce_view(self, view: native.View) -> native.Reduced:
        """Fit symbolic extents into a word while preserving alignment and lane residues."""
        _, _, shape, strides, _, offset, contiguous, last = view
        order: str = classify_tensor_layout(
            shape, strides, is_contiguous=contiguous, is_channels_last=last
        )
        period: int = math.lcm(16, self.cap.sector_bytes, self.cap.max_vec_load_bytes)
        threshold: int = self.cap.warp_size + period

        def reduce(value: int) -> int:
            if abs(value) <= threshold:
                return value
            return (1 if value > 0 else -1) * (
                threshold + (abs(value) - threshold) % period
            )

        return (
            order,
            tuple(map(reduce, shape)) if shape is not None else None,
            tuple(map(reduce, strides)) if strides is not None else None,
            reduce(offset) if offset is not None else None,
        )

    def event(self, i: int, parents: list[int], users: list[int]) -> Report:
        def label(index: int) -> str:
            op: OpNode = self.nodes[index]
            return f"{op.name}(id={op.id})"

        return {
            "node_id": self.nodes[i].id,
            "op": self.nodes[i].name,
            "producers": list(map(label, parents)),
            "consumers": list(map(label, users)),
        }

    def copies(self, result: native.Study) -> list[Report]:
        events: list[Report] = []
        for (
            i,
            parents,
            users,
            reason,
            before,
            after,
            traffic,
            duration,
        ) in result.transfers:
            output: native.View = self.outputs[i]
            cause: str
            status: str
            if reason == native.Cause.CONVERSION:
                status, cause = (
                    "semantic_conversion",
                    f"dtype_conversion_copy({self.primary[i][4]}B -> {output[4]}B)",
                )
            elif reason == native.Cause.MATERIALIZATION:
                status, cause = (
                    "confirmed_layout_copy",
                    f"noncontiguous_view_materialization({before} -> {after})",
                )
            elif reason == native.Cause.CHANNELS_FIRST:
                status, cause = "confirmed_layout_copy", "nhwc_to_nchw_layout_thrash"
            elif reason == native.Cause.COPY:
                status, cause = "confirmed_copy", "layout_materialization"
            else:
                status, cause = (
                    "possible_alias_copy",
                    "explicit_or_alias_protection_clone",
                )
                if reason == native.Cause.CLONE_PRESERVED:
                    cause += "_layout_preserved"
                elif reason == native.Cause.CLONE_UNKNOWN:
                    cause += "_output_layout_unknown"
            events.append(
                {
                    **self.event(i, parents, users),
                    "copy_status": status,
                    "cause": cause,
                    "in_layout": before,
                    "out_layout": after,
                    "out_rank": len(output[2]) if output[2] is not None else None,
                    "hbm_traffic_mb": round(traffic / 1e6, 4),
                    "est_cost_us": round(duration, 3),
                    "evidence": "STATIC+ESTIMATED",
                }
            )
        return events

    def issues(self, result: native.Study) -> list[Report]:
        issues: list[Report] = []
        for i, axis, order, width, ideal, padding, tma in result.alignment:
            _, _, shape, strides, element, offset, _, _ = self.primary[i]
            assert shape is not None and strides is not None and element is not None
            issues.append(
                {
                    "node_id": self.nodes[i].id,
                    "op": self.nodes[i].name,
                    "shape": list(shape),
                    "strides": list(strides),
                    "elem_bytes": element,
                    "layout": order,
                    "axis_analyzed": axis,
                    "max_vec_bytes": width,
                    "ideal_vec_bytes": ideal,
                    "blocker": _vector_blocker(
                        shape, strides, axis, element, offset, width, ideal
                    ),
                    "recommended_inner_pad_to": shape[axis] + padding
                    if padding
                    else None,
                    "tma_16b_aligned": tma,
                    "alignment_assumption": f"conditional_on_{ideal}B_aligned_storage_base",
                    "evidence": "DERIVED",
                }
            )
        return issues

    def hotspots(self, result: native.Study) -> list[Report]:
        spots: list[Report] = []
        for i, order, current, alternative in result.hotspots:
            _, _, shape, strides, element, offset, _, _ = self.primary[i]
            assert shape is not None and strides is not None and element is not None
            axis: int = 1 if alternative else len(shape) - 1
            base: int | None = offset * element if offset is not None else None
            event: Report = {
                "node_id": self.nodes[i].id,
                "op": self.nodes[i].name,
                "shape": list(shape),
                "current_layout": "NCHW" if alternative else order,
                "current_strides": list(strides),
                "warp_axis": axis,
                "warp_axis_name": "C (channels)" if alternative else "innermost",
                "current_sectors_per_warp": current[0],
                "ideal_sectors_per_warp": current[1],
                "current_sector_utilization_pct": round(current[2], 2),
                "sector_amplification_x": round(current[3], 2),
                "evidence": "DERIVED",
                "assumption": _warp_assumption(
                    min(self.cap.warp_size, shape[axis]),
                    axis,
                    1,
                    self.cap.sector_bytes,
                    base,
                ),
            }
            if alternative:
                event.update(
                    channels_last_sectors_per_warp=alternative[0],
                    channels_last_utilization_pct=round(alternative[2], 2),
                    recommended="Propagate `torch.channels_last` (NHWC) across 4D Conv -> Norm -> Act chain, or remap Triton lanes along W and reduce C per thread.",
                    guard="Verify downstream ops (especially custom Triton/FFT kernels) accept NHWC without inserting hidden NCHW `.contiguous()` copies.",
                )
            else:
                event.update(
                    recommended="Fuse transpose into producer epilogue or remap warp lanes along the unit-stride axis (use SMEM transpose with verified padding/XOR swizzle).",
                    guard="Only materialize `.contiguous()` if the transposed tensor is read >= 2 times downstream.",
                )
            spots.append(event)
        return spots

    def plans(self, result: native.Study, issues: list[Report]) -> list[Report]:
        plans: list[Report] = []
        conv: native.ChannelsLast | None = result.channels_last
        if conv is not None:
            connected: list[int] = [self.nodes[i].id for i in conv.savings.copies]
            plans.append(
                {
                    "plan_id": "propagate_channels_last_nhwc",
                    "title": "Propagate `torch.channels_last` (NHWC) across connected 4D Conv/Norm/Act subgraph",
                    "affected_nodes": conv.affected,
                    "dense_tc_convs": conv.dense,
                    "connected_copy_event_ids": connected,
                    "guaranteed_saved_copy_mb": 0.0,
                    "candidate_copy_saved_mb": round(conv.savings.bytes / 1e6, 4),
                    "candidate_copy_saved_us": round(conv.savings.microseconds, 3)
                    if connected
                    else 0,
                    "tc_conv_activation_footprint_mb": round(
                        conv.activation_bytes / 1e6, 4
                    )
                    if conv.activation_bytes is not None
                    else None,
                    "pytorch_change": "model.to(memory_format=torch.channels_last); x = x.to(memory_format=torch.channels_last)",
                    "downstream_guard": "Ensure downstream ops (custom Triton/FFT/flatten) either consume NHWC natively or transition once at a single Min-Cut boundary; savings require verifying no new NCHW conversion copies are introduced.",
                    "evidence": "ESTIMATED",
                }
            )
        padding: list[int] = result.padding
        if padding:
            ex: Report = issues[padding[0]]
            axis: int = ex["axis_analyzed"]
            plans.append(
                {
                    "plan_id": "pad_inner_dim_16b_vector_alignment",
                    "title": f"Pad unaligned inner dim ({ex['shape'][axis]} -> {ex['recommended_inner_pad_to']}) for 16B `LDG.128`/TMA alignment",
                    "affected_nodes": len(padding),
                    "example_node": f"{ex['op']}(id={ex['node_id']})",
                    "current_max_vec_bytes": ex["max_vec_bytes"],
                    "target_vec_bytes": ex["ideal_vec_bytes"],
                    "downstream_guard": "Prefer physical stride/pitch padding over changing logical shape. If logically padded, apply valid-length masks (-inf before softmax/max, original unpadded denominator for mean/var, zero-pad only for sum/GEMM) so mathematical outputs remain invariant.",
                    "evidence": "DERIVED",
                }
            )
        attention: native.Attention | None = result.attention
        if attention is not None:
            verified: list[int] = [self.nodes[i].id for i in attention.savings.copies]
            plans.append(
                {
                    "plan_id": "keep_bshd_for_flash_attention",
                    "title": "Use native `BSHD` layout directly into FlashAttention to eliminate upstream rank-4 QKV `.transpose(1,2).contiguous()` copies",
                    "affected_nodes": attention.affected,
                    "connected_copy_event_ids": verified,
                    "unverified_parent_copy_event_ids": [
                        self.nodes[i].id for i in attention.unverified
                    ],
                    "qkv_operand_provenance": "explicit" if verified else "unavailable",
                    "guaranteed_saved_copy_mb": 0.0,
                    "candidate_copy_saved_mb": round(attention.savings.bytes / 1e6, 4)
                    if verified
                    else None,
                    "candidate_copy_saved_us": round(attention.savings.microseconds, 3)
                    if verified
                    else None,
                    "downstream_guard": "PyTorch `F.scaled_dot_product_attention` expects `BHSD` (zero-copy view if QKV split avoids `.contiguous()`); FlashAttention-2/3 `flash_attn_func` natively takes `BSHD`. Savings are summed only for copies with explicit Q/K/V operand provenance.",
                    "evidence": "ESTIMATED",
                }
            )
        return plans


def analyze_dag_layouts(dag: ComputeDAG, device: GPU | None = None) -> Report:
    """Project tensor views and graph edges once; only native decisions are rendered."""
    dev: GPU = resolve_gpu(
        device or settings("analysis")["gpu"], single_only=True, caller="layout"
    )
    cap: ArchCapability = get_arch_capability(dev)
    policy: LayoutPolicy = LAYOUT["shared_memory"]
    target: native.Target = native.Target(
        dev.BW,
        dev.tau_graph * 1e6,
        cap.warp_size,
        cap.sector_bytes,
        cap.max_vec_load_bytes,
        policy.min_operand_bytes,
        policy.sector_amplification,
    )
    capture: _Capture = _Capture(dag, cap)
    result: native.Study = native.analyze(capture.rows, target, capture.reduce_view)
    copies: list[Report] = capture.copies(result)
    issues: list[Report] = capture.issues(result)
    spots: list[Report] = capture.hotspots(result)
    risks: list[Report] = [
        {
            **capture.event(i, parents, users),
            "cause": "backend_out_of_place_copy_risk",
            "in_layout": "preserved",
            "out_layout": "preserved",
            "op_hbm_footprint_mb": round(float(capture.nodes[i].Q_fwd) / 1e6, 4),
            "est_cost_us": 0.0,
            "evidence": "STATIC_RISK",
            "note": "Out-of-place masked_fill may issue an extra DtoD clone in eager backends; prefer `torch.where` or in-place `masked_fill_` when safe, and verify with `gap --from-trace`.",
        }
        for i, parents, users in result.risks
    ]
    return {
        "device": dev.name,
        "arch": cap.arch,
        "sector_bytes": cap.sector_bytes,
        "max_vec_load_bytes": cap.max_vec_load_bytes,
        "n_copy_events": len(copies),
        "n_copy_risk_events": len(risks),
        "total_explicit_copy_mb": round(result.copy_bytes / 1e6, 4),
        "est_explicit_copy_us": round(result.copy_us, 3),
        "copy_events": copies,
        "copy_risk_events": risks,
        "n_alignment_issues": len(issues),
        "alignment_issues": issues,
        "n_coalescing_hotspots": len(spots),
        "coalescing_hotspots": spots,
        "layout_plans": capture.plans(result, issues),
        "evidence": {
            "strides_and_alignment": "STATIC",
            "modeled_sector_footprint_and_vec_width": "DERIVED",
            "copy_time_and_propagation_gain": "ESTIMATED",
        },
    }
