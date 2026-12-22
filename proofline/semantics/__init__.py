"""Host adapters for the immutable program semantics contract."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from proofline._native import region
from proofline._native.region import Effect, Operation, Region
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.trace import (
    CompleteTrace,
    IncompleteTraceError,
    PartialTrace,
    require_complete_dag,
)

from .ir import Instruction

if TYPE_CHECKING:
    from torch.fx import GraphModule

__all__ = [
    "Effect",
    "Instruction",
    "Operation",
    "Region",
    "capture_dag",
    "capture_fx",
    "capture_nodes",
]


def capture_fx(gm: GraphModule) -> Region:
    """Map all FX nodes, including placeholders and output, to ordinal IDs."""
    from .fx import capture_fx as capture

    return capture(gm)


def capture_nodes(nodes: Sequence[OpNode], outputs: Iterable[int] = ()) -> Region:
    """Capture a topological slice; dependencies outside it are external inputs."""
    return region.capture_nodes(nodes, list(outputs))


def capture_dag(dag: ComputeDAG | CompleteTrace | PartialTrace) -> Region:
    """Snapshot an editable DAG with its exits, mutations and path assumptions."""
    if isinstance(dag, PartialTrace):
        raise IncompleteTraceError(f"Incomplete trace (trace_error): {dag.error}")
    graph: ComputeDAG = dag.graph if isinstance(dag, CompleteTrace) else dag
    require_complete_dag(graph)
    assumptions: list[str] = [
        f"{key}={value!r}"
        for key, value in sorted(graph.notes.get("trace_assumptions", {}).items())
    ]
    return region.capture_nodes(
        graph.nodes,
        graph.notes.get("output_node_ids"),
        graph.notes.get("mutated_external_node_ids") or (),
        assumptions,
        slice=False,
    )
