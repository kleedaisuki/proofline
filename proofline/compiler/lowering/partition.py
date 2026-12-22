"""Translate FX pattern capabilities to the native partitioner and bind its result."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING, Any

from proofline.compiler.lowering.patterns import (
    _broadcast_kind,
    _classify_gemm_node,
    _classify_native_reduction_node,
    _classify_pointwise_node,
    _is_view_or_meta_node,
    _match_decomposed_rmsnorm_cores,
    _node_tensor_meta,
)

if TYPE_CHECKING:
    from torch.fx import Node

    from proofline._native.fx_partition import Group

Descriptor = dict[str, Any]


def _node_fx_inputs(node: Node) -> list[Node]:
    return node.all_input_nodes


def _epilogue(
    node: Node, previous: Node, desc: Descriptor, edges: list[tuple[Node, str]]
) -> Descriptor:
    """Bind the non-chain operand of a selected step to its launcher argument."""
    from torch.fx import Node

    side: str = "only"
    external: Node | None = None
    broadcast: str | None = None
    scalar: float | None = None
    if desc["kind"] == "binary":
        lhs, rhs = desc["lhs"], desc["rhs"]
        if lhs is previous and rhs is previous:
            side = "both"
        else:
            side = "lhs" if lhs is previous else "rhs"
            other: Any = rhs if lhs is previous else lhs
            if isinstance(other, Node):
                external = other
                broadcast = dict(edges)[other]
            else:
                scalar = float(other)
    return {
        "node": node,
        "desc": desc,
        "cur_side": side,
        "ext_node": external,
        "ext_bcast": broadcast,
        "scalar_val": scalar,
    }


def _materialize(
    group: Group,
    nodes: list[Node],
    descriptors: dict[Node, Descriptor],
    edges: dict[Node, list[tuple[Node, str]]],
) -> Descriptor:
    from proofline._native.fx_partition import Role

    anchor: Node = nodes[group.anchor]
    members: list[Node] = [nodes[i] for i in group.members]
    member_set: set[Node] = set(members)
    outputs: list[Node] = [nodes[i] for i in group.outputs]
    result: Descriptor = {
        "nodes": members,
        "node_set": member_set,
        "out_nodes": outputs,
    }
    if group.role == Role.REFERENCE:
        return dict(
            result,
            pattern="unfused_fallback",
            node=anchor,
            is_view=_is_view_or_meta_node(anchor),
            out_node=anchor,
            module_names=[str(anchor.target)] if anchor.op == "call_module" else [],
        )
    if group.role == Role.POINTWISE:
        # The same broadcast relation holds across the whole equal-shape cluster.
        inputs: dict[Node, str] = {
            parent: broadcast
            for node in members
            for parent, broadcast in edges[node]
            if parent not in member_set
        }
        return dict(
            result,
            pattern="fused_pointwise_dag",
            shape=_node_tensor_meta(anchor)[0],
            pw_descs={n: descriptors[n] for n in members},
            ext_inputs=list(inputs.items()),
            out_node=outputs[-1],
            module_names=[
                descriptors[n]["module_name"]
                for n in members
                if descriptors[n].get("module_name")
            ],
        )

    chain: list[Node] = [anchor, *(nodes[i] for i in group.epilogue)]
    result.update(
        out_node=outputs[0],
        module_names=[
            descriptors[n]["module_name"]
            for n in chain
            if descriptors[n].get("module_name")
        ],
        epilogue=[
            _epilogue(n, prev, descriptors[n], edges[n]) for prev, n in pairwise(chain)
        ],
    )
    if group.role == Role.PRODUCT:
        return dict(result, pattern="fused_gemm_epilogue", gemm=descriptors[anchor])
    residual: Node | None = (
        nodes[group.residual] if group.residual is not None else None
    )
    return dict(
        result,
        pattern="fused_rowwise_reduction",
        reduction=descriptors[anchor],
        residual_node=residual,
        residual_lhs=descriptors[residual]["lhs"] if residual is not None else None,
        residual_rhs=descriptors[residual]["rhs"] if residual is not None else None,
        save_residual=residual in outputs,
    )


def _partition_fx_graph(gm: Any) -> list[Descriptor]:
    """Describe backend-supported expressions once, then lower the chosen partition."""
    from torch.fx import Node

    from proofline._native.fx_partition import Capability, Role, partition
    from proofline.semantics import capture_fx

    modules: dict[str, Any] = dict(gm.named_modules())
    nodes: list[Node] = list(gm.graph.nodes)
    ids: dict[Node, int] = {node: i for i, node in enumerate(nodes)}
    compute: list[Node] = [
        n for n in nodes if n.op not in ("placeholder", "get_attr", "output")
    ]
    rms: dict[Node, Descriptor] = {
        r["out_node"]: r for r in _match_decomposed_rmsnorm_cores(compute)
    }
    descriptors: dict[Node, Descriptor] = {}
    edges: dict[Node, list[tuple[Node, str]]] = {}
    capabilities: list[Capability] = []
    for node in compute:
        ordinal: int = ids[node]
        product: Descriptor | None = _classify_gemm_node(node, modules)
        if product is not None:
            descriptors[node] = product
            capabilities.append(Capability(ordinal, Role.PRODUCT))
            continue
        reduction: Descriptor | None = rms.get(node) or _classify_native_reduction_node(
            node, modules
        )
        if reduction is not None:
            descriptors[node] = reduction
            capabilities.append(
                Capability(
                    ordinal,
                    Role.REDUCTION,
                    [ids[n] for n in reduction["core_nodes"]],
                    ids[reduction["x_node"]],
                )
            )
            continue
        point: Descriptor | None = _classify_pointwise_node(node, modules)
        shape, _ = _node_tensor_meta(node)
        if point is not None and shape is not None:
            operands: list[tuple[Node, str]] = []
            for parent in _node_fx_inputs(node):
                source, _ = _node_tensor_meta(parent)
                broadcast: str | None = (
                    _broadcast_kind(source, shape) if source is not None else None
                )
                if broadcast is None:
                    break
                operands.append((parent, broadcast))
            else:
                edges[node] = operands
                descriptors[node] = point
                add: bool = (
                    point["op"] == "add"
                    and abs(float(point.get("alpha", 1.0)) - 1.0) < 1e-12
                    and isinstance(point["lhs"], Node)
                    and isinstance(point["rhs"], Node)
                    and all(b == "same" for _, b in operands)
                )
                capabilities.append(
                    Capability(ordinal, Role.ADD if add else Role.POINTWISE)
                )
                continue
        capabilities.append(Capability(ordinal, Role.REFERENCE))
    groups: list[Group] = partition(capture_fx(gm), capabilities)
    return [_materialize(g, nodes, descriptors, edges) for g in groups]
