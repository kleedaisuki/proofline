"""The same semantic records travel through independent frontends and saved IR."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.trace import CompleteTrace, PartialTrace
from proofline.source import compile_files, from_ir, from_spec, from_trace


def _replay(document: dict[str, Any]) -> dict[str, Any]:
    loaded: dict[str, Any] = from_ir(json.loads(json.dumps(document)))
    assert loaded["program"] == document["program"]
    return loaded["program"]["functions"][0]


def test_model_spec_named_values_and_outputs() -> None:
    document: dict[str, Any] = from_spec(
        {
            "name": "head",
            "inputs": {
                "x": {"shape": ["B", 16], "dtype": "fp32"},
                "scale": [],
                "unknown": None,
            },
            "parameters": {"w": [16, 8]},
            "nodes": [
                {"name": "y", "op": "torch.mm", "inputs": ["x", "w"]},
                {"name": "z", "op": "add", "inputs": ["y", "y"]},
                {"name": "custom", "op": "vendor.add", "inputs": ["z"]},
            ],
            "outputs": ["z", "custom", "z"],
        }
    )
    fn: dict[str, Any] = _replay(document)
    assert fn["outputs"] == [5, 6, 5]
    assert fn["parameters"] == ["x", "scale", "unknown"]
    terms: list[dict[str, Any]] = fn["terms"]
    assert [t["type"]["shape"] for t in terms[:4]] == [
        ["B", "16"],
        [],
        None,
        ["16", "8"],
    ]
    assert terms[4]["op"] == "matmul"
    assert terms[5]["inputs"] == [4, 4]
    assert terms[6]["effect"] == "opaque"


def test_repeated_operands_are_distinct_from_hazards_and_views() -> None:
    # Parent 0 produces a [2,3,4] activation. The trace folded a reshape
    # to [6,4] into the two uses in node 2, and parent 1 orders a write.
    trace: dict[str, Any] = {
        "name": "summed",
        "nodes": [
            {
                "id": 0,
                "name": "relu",
                "attrs": {"input_parents": [None], "out_shape": [2, 3, 4]},
            },
            {
                "id": 1,
                "name": "copy_",
                "attrs": {
                    "input_parents": [None, None],
                    "is_inplace": True,
                    "write_inputs": [0],
                },
            },
            {
                "id": 2,
                "name": "aten.add.Tensor",
                "parents": [0, 1],
                "attrs": {"input_parents": [0, 0], "in_shapes": [[6, 4], [6, 4]]},
            },
        ],
        "notes": {"output_node_ids": [2]},
    }
    fn: dict[str, Any] = _replay(from_trace(trace))
    assert fn["outputs"] == [2]
    by_id: dict[int, dict[str, Any]] = {t["id"]: t for t in fn["terms"]}
    assert by_id[1]["alias"] == by_id[1]["inputs"][0]
    assert by_id[2]["dependencies"] == [1]
    assert by_id[2]["op"] == "add"
    views: list[dict[str, Any]] = [by_id[i] for i in by_id[2]["inputs"]]
    assert len(views) == 2
    assert all(t["alias"] == 0 and t["type"]["shape"] == ["6", "4"] for t in views)


def test_live_dag_preserves_captured_scope() -> None:
    first: OpNode = OpNode(0, "relu", "pointwise", 1, 0, 0, 8, 0, 0)
    second: OpNode = OpNode(
        1,
        "add",
        "pointwise",
        1,
        0,
        0,
        12,
        0,
        0,
        parents=(0,),
        attrs={"input_parents": (0, 0)},
    )
    graph: ComputeDAG = ComputeDAG(
        "head", [first, second], notes={"output_node_ids": []}
    )
    fn: dict[str, Any] = _replay(from_trace(CompleteTrace(graph)))
    assert fn["terms"][0]["effect"] == "opaque"
    assert fn["terms"][1]["inputs"] == [0, 0]
    assert fn["outputs"] == []
    graph.notes["trace_error"] = "missing implementation"
    prefix: dict[str, Any] = _replay(
        from_trace(PartialTrace(graph, "missing implementation"))
    )
    assert prefix["attributes"]["trace.scope"] == "prefix"
    assert prefix["attributes"]["trace.error"] == "missing implementation"
    assert prefix["terms"] == fn["terms"]


def test_replay_survives_removing_author_tree(tmp_path: Path) -> None:
    path: Path = tmp_path / "layer.py"
    path.write_text(
        """import torch.nn as nn
class Dense(nn.Module):
    def __init__(self):
        self.p = nn.Linear(16, 16)
    def forward(self, 输入, gate):
        if gate:
            return self.p(输入)
        return 输入
""",
        encoding="utf-8",
    )
    document: dict[str, Any] = compile_files([path], stage="compile")
    path.unlink()
    _replay(document)
    damaged: dict[str, Any] = json.loads(json.dumps(document))
    damaged["program"]["functions"][0]["terms"][0]["effect"] = "surprise"
    with pytest.raises(ValueError, match="effect"):
        from_ir(damaged)


def test_source_revision_includes_helpers_outside_models(tmp_path: Path) -> None:
    project: Path = tmp_path / "source"
    project.mkdir()
    ops: Path = project / "ops.py"
    original: str = "def project(x, u):\n    return x @ u\n"
    ops.write_text(original, encoding="utf-8")
    (project / "model.py").write_text(
        "from torch.nn import Module\n"
        "from ops import project\n"
        "class Layer(Module):\n"
        "    def forward(self, x, u, d): return project(x, u) @ d\n",
        encoding="utf-8",
    )
    image: dict[str, Any] = compile_files(project)
    options: dict[str, Any] = {
        "stage": "optimize",
        "entry": "Layer",
        "inputs": {"x": [256, 16], "u": [16, 256], "d": [256, 16]},
        "semantics": "algebraic",
        "project_root": project,
        "emit_source": tmp_path / "generated",
    }
    ops.write_text(original.replace("@", "+"), encoding="utf-8")
    # Saved semantic queries are independent of the current checkout.
    assert from_ir(image)["program"] == image["program"]
    with pytest.raises(ValueError, match="ops.py: source differs"):
        from_ir(image, **options)
    assert not options["emit_source"].exists()
    ops.write_text(original, encoding="utf-8")
    preview: dict[str, Any] = from_ir(image, **{**options, "emit_source": None})
    assert not options["emit_source"].exists()
    fresh: dict[str, Any] = from_ir(image, **options)
    assert "model.py" in fresh["deployment"]["files"]
    assert preview["deployment"]["changes"] == fresh["deployment"]["changes"]
    for file in image["files"]:
        file.pop("revision")
    legacy: dict[str, Any] = from_ir(image, **options)
    assert legacy["deployment"]["changes"] == fresh["deployment"]["changes"]
