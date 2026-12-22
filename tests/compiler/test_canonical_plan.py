"""Follow declared outputs across native canonical transformations and stage fusion."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from torch import nn

from proofline import GPU_PRESETS, enumerate_rewrite_candidates
from proofline.compiler.canonical import canonicalize_dag, trace_canonical_dag
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.semantics import capture_dag


def _matrix(node_id: int, parents: tuple[int, ...], m: int, k: int, n: int) -> OpNode:
    work: float = float(2 * m * k * n)
    return OpNode(
        node_id,
        "mm",
        "gemm",
        work,
        0,
        work,
        0,
        0,
        0,
        parents=parents,
        attrs={"m": m, "k": k, "n": n, "batch": 1},
    )


def test_capture_scope_survives_two_transformations() -> None:
    chain: list[OpNode] = [
        _matrix(901, (), 256, 16, 256),
        _matrix(73, (901,), 256, 256, 16),
        OpNode(54, "relu", "pointwise", 4096, 4096, 0, 0, 0, 0, parents=(73,)),
    ]
    outputs: list[dict[str, Any]] = [
        {"node_id": 54},
        {"node_id": 73},
        {"node_id": None},
    ]
    graph: ComputeDAG = ComputeDAG(
        "chain",
        chain,
        notes={"output_node_ids": [54, 73], "model_outputs": outputs},
    )
    result: ComputeDAG = canonicalize_dag(graph)
    assert result.notes["canonical_stats"]["assoc_chains_canonicalized"] == 1
    assert result.notes["output_node_ids"] == [0]
    assert result.notes["model_outputs"] == [
        {"node_id": 0},
        {"node_id": 0},
        {"node_id": None},
    ]
    assert capture_dag(result).live() == [0]
    assert graph.notes["output_node_ids"] == [54, 73]
    assert graph.nodes[0].id == 901

    visible: ComputeDAG = replace(graph, notes={"output_node_ids": [901, 54]})
    separate: ComputeDAG = canonicalize_dag(visible)
    assert separate.notes["canonical_stats"]["assoc_chains_canonicalized"] == 0
    assert capture_dag(separate).live() == [0, 1]


def test_projection_group_cannot_cross_mutation() -> None:
    a: OpNode = _matrix(0, (), 32, 32, 32)
    a.attrs.update(is_linear=True, input_root_id=21)
    b: OpNode = replace(a, id=2)
    write: OpNode = OpNode(1, "copy_", "pointwise", 0, 0, 0, 0, 0, 0)
    dag: ComputeDAG = ComputeDAG(
        "mutating", [a, write, b], notes={"mutated_external_node_ids": [1]}
    )
    result: ComputeDAG = canonicalize_dag(dag)
    assert result.notes["canonical_stats"]["shared_input_groups_fused"] == 0
    assert capture_dag(result).at(1).barrier


class _Twin(nn.Module):
    def __init__(self, *, transpose: bool) -> None:
        super().__init__()
        self.transpose: bool = transpose
        self.left: nn.Linear = nn.Linear(16, 8)
        self.right: nn.Linear = nn.Linear(16, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rhs: torch.Tensor = x.T if self.transpose else x.reshape(16, 16)
        return self.left(x) + self.right(rhs)


def test_equal_storage_and_shape_do_not_imply_equal_projection_values() -> None:
    for transpose, groups in ((True, 0), (False, 1)):
        _, stats = trace_canonical_dag(_Twin(transpose=transpose), (16, 16))
        assert stats["shared_input_groups_fused"] == groups


def test_replay_preserves_serialized_layout_signatures() -> None:
    nodes: list[OpNode] = []
    for i, strides in enumerate(([32, 1], [1, 32], [32, 1])):
        node: OpNode = _matrix(i, (), 32, 32, 32)
        node.attrs.update(
            is_linear=True,
            input_root_id=1,
            has_bias=True,
            input_root_sig=[1, [0, 4096], [[32, 32], strides]],
        )
        nodes.append(node)
    graph: ComputeDAG = ComputeDAG("serialized", nodes)
    stages: ComputeDAG = canonicalize_dag(graph)
    assert len(stages.nodes) == 2
    groups = enumerate_rewrite_candidates(graph, GPU_PRESETS["h100"])
    assert [group.node_ids for group in groups] == [(0, 2)]
