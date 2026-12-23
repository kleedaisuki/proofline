"""Normalize dependency references before scheduling."""

from __future__ import annotations

from proofline._native import pipeline
from proofline.graph.autodiff_bounds import OpNode


def _validate_and_topo_sort_dag(nodes: list[OpNode]) -> list[OpNode]:
    """Validate unique integer node IDs, valid parent references, and acyclicity; return the stable order."""
    orig_order: dict[int, int] = {}
    for pos, nd in enumerate(nodes):
        if isinstance(nd.id, bool) or not isinstance(nd.id, int):
            raise ValueError(f"OpNode at index {pos} has non-integer id: {nd.id!r}")
        if nd.id in orig_order:
            raise ValueError(f"Duplicate OpNode id={nd.id} in ComputeDAG")
        orig_order[nd.id] = pos

    children: list[list[int]] = [[] for _ in nodes]
    for index, nd in enumerate(nodes):
        raw_parents = () if nd.parents is None else nd.parents
        if not isinstance(raw_parents, (list, tuple)):
            raise ValueError(f"OpNode id={nd.id} has non-sequence parents: {raw_parents!r}")
        seen_p: set[int] = set()
        for p in raw_parents:
            if isinstance(p, bool) or not isinstance(p, int):
                raise ValueError(f"OpNode id={nd.id} has non-integer parent id: {p!r}")
            if p == nd.id:
                raise ValueError(f"OpNode id={nd.id} has self-loop parent reference")
            if p not in orig_order:
                raise ValueError(f"OpNode id={nd.id} references missing parent id={p}")
            if p in seen_p:
                continue
            seen_p.add(p)
            children[orig_order[p]].append(index)

    # Preserve arbitrary Python identifiers at the boundary; only dense slots cross the ABI.
    return [nodes[index] for index in pipeline.stable_order(children)]
