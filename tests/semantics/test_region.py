"""Replay captured analytical, dispatch and native program contracts."""

from __future__ import annotations

import pytest

from proofline.graph.analytical import dag_from_op
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.trace import CompleteTrace, IncompleteTraceError, trace_result
from proofline.semantics import Effect, Instruction, Region, capture_dag, capture_nodes


def _op(identity: int, *parents: int) -> OpNode:
    return OpNode(identity, "op", "pointwise", 0, 0, 0, 0, 0, 0, parents=parents)


def test_closed_graph_sinks_and_externally_held_slice_inputs() -> None:
    analytical: ComputeDAG = dag_from_op("gemm", M=8, K=8, N=16)
    assert capture_dag(analytical).live() == [0]
    dag: ComputeDAG = ComputeDAG(
        "diamond",
        [_op(70, 20, 40), _op(40, 10), _op(20, 10), _op(10)],
    )
    region: Region = capture_dag(dag)
    assert region.live() == [10, 40, 20, 70]
    assert region.outputs == [70]
    assert region.at(70).parents == [20, 40]

    projected: Region = capture_nodes([_op(40, 10), _op(70, 20, 40)], outputs={20, 70})
    assert projected.live() == [40, 70]
    assert projected.at(70).parents == [40]
    with pytest.raises(ValueError, match="missing"):
        capture_dag(ComputeDAG("missing", [_op(40, 10)]))


def test_snapshot_survives_caller_edits_and_rejects_reuse_of_failed_trace() -> None:
    dag: ComputeDAG = ComputeDAG("scope", [_op(0), _op(1, 0), _op(2, 0)])
    dag.notes = {"output_node_ids": [1], "trace_assumptions": {"scalar_default": -1}}
    trace: CompleteTrace = CompleteTrace(dag)
    region: Region = capture_dag(trace)
    dag.nodes.clear()
    dag.notes = {"trace_error": "runtime input required"}
    assert region.assumptions == ["scalar_default=-1"]
    assert region.live() == [0, 1]
    assert region.at(2).users == []
    with pytest.raises(IncompleteTraceError, match="runtime input required"):
        capture_dag(trace)
    with pytest.raises(IncompleteTraceError, match="runtime input required"):
        capture_dag(trace_result(dag))


def test_metadata_preserves_mutations_random_and_empty_output_contract() -> None:
    dag: ComputeDAG = ComputeDAG(
        "effects",
        [_op(0), _op(1), _op(2, 0, 1), _op(3), _op(4)],
        notes={"output_node_ids": []},
    )
    dag.nodes[2].attrs.update(is_inplace=True, input_parents=(0, 1), write_inputs=(1,))
    dag.nodes[3].attrs["is_random"] = True
    snapshot: Region = capture_dag(dag)
    assert snapshot.at(2).storage == 1
    assert not snapshot.at(0).observable
    assert snapshot.at(1).observable
    assert snapshot.at(3).effect == Effect.RANDOM
    assert snapshot.live() == [0, 1, 2, 3]
    dag.nodes[2].attrs["write_inputs"] = (0, 1)
    multi: Region = capture_dag(dag)
    assert multi.at(0).observable and multi.at(1).observable
    assert multi.at(2).storage == 2


def test_public_records_batch_preserves_shape_and_source() -> None:
    instructions: list[Instruction] = [
        Instruction(0, "input", (), shape=(), dtype="fp32"),
        Instruction(1, "relu", (0,), origin="module.forward:1"),
    ]
    region: Region = Region(instructions, [1])
    instructions.clear()
    assert region.at(0).shape == []
    assert region.at(1).shape is None
    assert region.at(1).origin == "module.forward:1"


def test_symbolic_shapes_do_not_concretize_during_capture() -> None:
    class Unknown:
        def __int__(self) -> int:
            raise AssertionError("an unknown extent must remain symbolic")

    value: OpNode = _op(73)
    value.attrs["out_shape"] = (Unknown(), 4096)
    assert capture_nodes([value]).at(value.id).shape is None
