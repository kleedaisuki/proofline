"""Model-visible intermediate results and storage versions bound candidate families."""

from __future__ import annotations

from proofline import GPU_PRESETS, enumerate_rewrite_candidates
from proofline.compiler.graph_rewrites import RewriteGroup
from proofline.graph.ir import ComputeDAG, OpNode


def _linear(stage: int, rows: int = 256, *, parent: int | None = None) -> OpNode:
    return OpNode(
        stage,
        "linear",
        "gemm",
        2097152,
        0,
        0,
        1000000,
        0,
        0,
        parents=() if parent is None else (parent,),
        attrs={
            "m": rows,
            "k": 16 if parent is None else 256,
            "n": 256 if parent is None else 16,
            "batch": 1,
            "input_root_id": 0 if parent is None else parent,
            "is_linear": True,
        },
    )


def test_sibling_groups_preserve_view_domains_and_mutation_barriers() -> None:
    mutation: OpNode = OpNode(
        9, "write", "other", 0, 0, 0, 0, 0, 0, attrs={"is_inplace": True}
    )
    dag: ComputeDAG = ComputeDAG(
        "projections",
        [
            _linear(10),
            _linear(3, 32),
            _linear(4),
            _linear(5, 32),
            mutation,
            _linear(17),
            _linear(21),
        ],
        notes={"is_stage_fused": True},
    )
    groups: list[RewriteGroup] = enumerate_rewrite_candidates(dag, GPU_PRESETS["h100"])
    assert [g.node_ids for g in groups] == [(10, 4), (3, 5), (17, 21)]
    assert len({g.group_id for g in groups}) == len(groups)
    assert groups[0].group_id == "shared_in_0"


def test_exported_matrix_intermediate_blocks_reassociation() -> None:
    dag: ComputeDAG = ComputeDAG(
        "matrix chain",
        [_linear(10), _linear(3, parent=10)],
        notes={"is_stage_fused": True, "output_node_ids": [3]},
    )
    groups: list[RewriteGroup] = enumerate_rewrite_candidates(dag, GPU_PRESETS["h100"])
    assert groups[0].candidates[1].W_flops == 262144
    dag.notes["output_node_ids"] = [10, 3]
    assert enumerate_rewrite_candidates(dag, GPU_PRESETS["h100"]) == []


def test_legacy_stage_graph_keeps_raw_exit_ids() -> None:
    dag: ComputeDAG = ComputeDAG(
        "saved QKV",
        [_linear(0), _linear(1), _linear(2)],
        notes={
            "is_stage_fused": True,
            "raw_nodes": 5,
            "fused_stages": 3,
            "output_node_ids": [4],
        },
    )
    groups: list[RewriteGroup] = enumerate_rewrite_candidates(dag, GPU_PRESETS["h100"])
    assert groups[0].node_ids == (0, 1, 2)
    assert dag.notes["output_node_ids"] == [4]
