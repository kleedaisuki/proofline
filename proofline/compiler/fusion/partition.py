"""Translate trace metadata into native blueprint facts, then restore host payloads."""

from __future__ import annotations

from typing import Any

from proofline._native import blueprint as native
from proofline._native.spatial import SpatialModel
from proofline.compiler.fusion.attention_pattern import _detect_manual_attention_groups
from proofline.compiler.fusion.passes import ForwardProblem, Partition
from proofline.compiler.fusion.policy import PartitionPolicy, partition_policy
from proofline.compiler.fusion.roles import _is_fft_op, _is_pure_deterministic_op
from proofline.compiler.fusion.spatial import spatial_model
from proofline.graph.ir import OpNode
from proofline.semantics import Region, capture_dag

_ROLE: dict[str, native.Role] = {
    "gemm_cublas": native.Role.GEMM,
    "sdpa_native": native.Role.ATTENTION,
    "pointwise": native.Role.POINTWISE,
    "norm": native.Role.NORM,
    "downsample_pool": native.Role.DOWNSAMPLE,
    "resample_up": native.Role.UPSAMPLE,
    "global_barrier": native.Role.BARRIER,
    "spatial_stencil": native.Role.STENCIL,
}
_CONSTANTS: frozenset[str] = frozenset(
    {"ones", "zeros", "full", "arange", "triu", "tril", "linspace", "eye"}
)


def _freeze_view(value: Any) -> Any:
    """JSON replay turns nested view/stride tuples into lists."""
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_view(item) for item in value)
    return value


def _projection(node: OpNode, views: dict[Any, int]) -> native.Projection | None:
    attrs: dict[str, Any] = node.attrs
    signature: Any = attrs.get("input_root_sig")
    if signature is None:
        return None
    # A logical activation view, including its stride and byte range, owns
    # one ID in this request. The native engine never sees Python identities.
    try:
        key: int = views.setdefault(signature, len(views))
    except TypeError:
        key = views.setdefault(_freeze_view(signature), len(views))
    batch: int = int(attrs.get("batch") or 0)
    if attrs.get("is_linear"):
        return native.Projection.linear(
            key, batch, int(attrs.get("m") or 0), int(attrs.get("k") or 0)
        )
    if attrs.get("is_pointwise_1x1"):
        return native.Projection.pointwise(
            key,
            batch,
            int(attrs.get("h_out") or 0),
            int(attrs.get("w_out") or 0),
            int(attrs.get("c_in") or 0),
        )
    return None


def _expansion_provenance(
    n: OpNode, by_id: dict[int, OpNode]
) -> tuple[int | None, list[int]]:
    """Recognize the two recorded forms of grouped-query K/V replication."""
    heads: int = int(n.attrs.get("h_q", 1))
    inferred: int | None = n.attrs.get("inferred_h_kv")
    if (
        inferred is not None
        and 0 < int(inferred) < heads
        and heads % int(inferred) == 0
    ):
        return int(inferred), list(n.attrs.get("gqa_expand_node_ids") or ())
    parents: tuple[int | None, ...] = n.attrs.get("input_parents") or ()
    if len(parents) >= 3:
        kv_heads: list[int] = []
        ids: list[int] = []
        for pid in parents[1:3]:
            source: OpNode | None = by_id.get(pid) if pid is not None else None
            if source is None or "repeat_interleave" not in source.name:
                break
            inputs: tuple[tuple[int, ...], ...] = source.attrs.get("in_shapes", ())
            if not inputs or len(inputs[0]) < 4:
                break
            kv_heads.append(int(inputs[0][-3]))
            ids.append(source.id)
        if (
            len(kv_heads) == 2
            and kv_heads[0] == kv_heads[1]
            and 0 < kv_heads[0] < heads
            and heads % kv_heads[0] == 0
        ):
            return kv_heads[0], ids
    return None, []


def _native_attention(
    n: OpNode, by_id: dict[int, OpNode], absorbed_gqa: list[int]
) -> dict[str, Any]:
    h_q_v: int = int(n.attrs.get("h_q", 1))
    h_kv_v: int = int(n.attrs.get("h_kv", h_q_v))
    h_k_v: int = int(n.attrs.get("h_k", h_kv_v))
    h_v_v: int = int(n.attrs.get("h_v", h_kv_v))
    batch_v: int = int(n.attrs.get("batch", 1))
    b_heads_v: int = int(n.attrs.get("b_heads", 1))
    kv_tot_v: int = int(
        n.attrs.get("kv_heads_total", batch_v * h_kv_v if h_kv_v > 0 else b_heads_v)
    )
    k_tot_v: int = int(n.attrs.get("k_heads_total", kv_tot_v))
    v_tot_v: int = int(n.attrs.get("v_heads_total", kv_tot_v))
    cand_inf_h_kv, _ = _expansion_provenance(n, by_id)
    raw_exp_ids: list[int] = list(n.attrs.get("gqa_expand_node_ids") or ())
    layout_nat: str = str(n.attrs.get("layout", "bhsd"))
    k_sh_nat: tuple[int, ...] | None = n.attrs.get("k_shape")
    v_sh_nat: tuple[int, ...] | None = n.attrs.get("v_shape")
    # Reconstruct pre-expand K/V shapes & head counts whenever GQA expansion is absorbed (or zero-copy)
    if cand_inf_h_kv is not None and (absorbed_gqa or not raw_exp_ids):
        h_kv_v = min(h_kv_v, cand_inf_h_kv)
        h_k_v = h_kv_v
        h_v_v = h_kv_v
        kv_tot_v = batch_v * h_kv_v if batch_v > 0 else h_kv_v
        k_tot_v = kv_tot_v
        v_tot_v = kv_tot_v
        head_ax: int = -2 if layout_nat == "bshd" else -3
        if k_sh_nat and len(k_sh_nat) >= abs(head_ax):
            kl: list[int] = list(k_sh_nat)
            kl[head_ax] = h_kv_v
            k_sh_nat = tuple(kl)
        if v_sh_nat and len(v_sh_nat) >= abs(head_ax):
            vl: list[int] = list(v_sh_nat)
            vl[head_ax] = h_kv_v
            v_sh_nat = tuple(vl)

    d_qk_v: int = int(n.attrs.get("d_qk", n.attrs.get("d_head", 64)))
    d_v_v: int = int(n.attrs.get("d_v", d_qk_v))
    return {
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
        "absorbed_gqa": bool(
            absorbed_gqa or (cand_inf_h_kv is not None and not raw_exp_ids)
        ),
        "eliminated_hbm_bytes": sum(float(by_id[p].Q_fwd) for p in absorbed_gqa),
        "source": "native_sdpa",
    }


def _facts(problem: ForwardProblem) -> list[native.Facts]:
    views: dict[Any, int] = {}
    facts: list[native.Facts] = []
    for node in problem.nodes:
        label, radius = problem.roles[node.id]
        role: native.Role = _ROLE[label]
        if role == native.Role.BARRIER and _is_fft_op(node):
            role = native.Role.FFT
        attrs: dict[str, Any] = node.attrs
        projection: native.Projection | None = (
            _projection(node, views) if role == native.Role.GEMM else None
        )
        expansions: list[int] = (
            _expansion_provenance(node, problem.by_id)[1]
            if role == native.Role.ATTENTION
            else []
        )
        point: bool = bool(attrs.get("is_pointwise_1x1"))
        facts.append(
            native.Facts(
                id=node.id,
                role=role,
                pure_internal=_is_pure_deterministic_op(node)
                and not attrs.get("has_external_input", False),
                invariant_source=bool(attrs.get("eval_param_only"))
                or (
                    node.name.lower() in _CONSTANTS
                    and not attrs.get("has_external_input", True)
                ),
                trainable=bool(
                    node.requires_grad_param or attrs.get("has_trainable_param")
                ),
                layout_copy=node.name in ("clone", "contiguous", "to", "_to_copy"),
                point_projection=point,
                radius=radius,
                output_bytes=float(attrs.get("out_bytes", 1e9 if point else 0.0)),
                projection=projection,
                expansions=expansions,
            )
        )
    return facts


def partition_graph(problem: ForwardProblem) -> Partition:
    policy: PartitionPolicy = partition_policy()
    region: Region = capture_dag(problem.dag)
    prepared: native.Blueprint = native.Blueprint(
        region,
        _facts(problem),
        problem.eval_mode,
        problem.include_backward,
    )
    active_ids: list[int] = prepared.active
    active: list[OpNode] = [problem.by_id[i] for i in active_ids]
    patterns: list[dict[str, Any]] = _detect_manual_attention_groups(
        region, active_ids, problem.by_id, problem.b_elem
    )
    spatial: SpatialModel = spatial_model(
        active,
        problem.roles,
        problem.device,
        problem.b_elem,
        problem.max_regs_per_thread,
    )
    limits: native.Limits = native.Limits(
        policy.small_tensor_bytes(problem.l2_b),
        float(problem.device.smem_per_sm_kb) * policy.split_smem_fraction,
        int(problem.max_regs_per_thread),
        float(problem.max_halo_overhead_pct),
        problem.max_halo_radius,
    )
    groups: list[tuple[str, list[OpNode], dict[str, Any] | None]] = []
    for group in prepared.partition([m["op_ids"] for m in patterns], spatial, limits):
        members: list[int] = group.members
        nodes: list[OpNode] = [problem.by_id[i] for i in members]
        metadata: dict[str, Any] | None = None
        if group.kind == "flash_attention":
            index: int | None = group.manual_attention
            metadata = (
                _native_attention(nodes[0], problem.by_id, group.expansions)
                if index is None
                else patterns[index]
            )
            metadata["op_ids"] = members
        groups.append((group.kind, nodes, metadata))
    return Partition(
        active_nodes=active,
        eval_inv_ids=set(problem.by_id).difference(active_ids),
        raw_groups=groups,
        spatial=spatial,
    )
