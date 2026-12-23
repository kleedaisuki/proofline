"""Shape and constraint parity across source, specs and tensor-only traces."""

from __future__ import annotations

from typing import Any

import pytest

from proofline.source import from_ir, from_spec, from_trace


@pytest.mark.parametrize(
    ("name", "metadata", "output"),
    [
        ("aten.sum.dim_IntList", {"dim": [1]}, [2, 16]),
        ("aten.mean.dim", {"reduce_dims": (2,), "reduce_ndim": 3}, [2, 8, 1]),
        ("aten.mean.dim", {"dim": [-1], "keepdim": False}, [2, 8]),
        ("aten.sum.dim_IntList", {}, [2, 8]),
        ("aten.view.default", {}, [16, 16]),
        ("aten.flatten.using_ints", {}, [2, 128]),
    ],
)
def test_observed_rank_survives_scalar_elision(
    name: str, metadata: dict[str, Any], output: list[int]
) -> None:
    # OpNode records tensor arguments. The tracer can omit keepdim, or even
    # the whole scalar argument list, while retaining the actual output.
    attrs: dict[str, Any] = {
        "input_parents": [None],
        "in_shapes": [[2, 8, 16]],
        "out_shape": output,
        **metadata,
    }
    trace: dict[str, Any] = {"nodes": [{"id": 0, "name": name, "attrs": attrs}]}
    study: dict[str, Any] = from_trace(trace, stage="analyze")
    for doc in (study, from_ir(study, stage="analyze")):
        facts: list[dict[str, Any]] = doc["linkage"]["functions"][0]["facts"]
        fact: dict[str, Any] = next(row for row in facts if row["id"] == 0)
        assert fact["type"]["shape"] == [str(size) for size in output]
        assert fact["constraints"] == []
        assert doc["analysis"]["sites"][-1]["status"] != "invalid"


def test_spec_axes_propagate_into_contraction_and_comparison() -> None:
    spec: dict[str, Any] = {
        "inputs": {
            "x": {"shape": ["B", 8, 16], "device": "cpu"},
            "w": [16, 32],
            "threshold": [32],
        },
        "nodes": [
            {"op": "sum", "name": "s", "inputs": ["x"], "attributes": {"dim": 1}},
            {"op": "matmul", "name": "y", "inputs": ["s", "w"]},
            {"op": "gt", "name": "mask", "inputs": ["y", "threshold"]},
            {
                "op": "mean",
                "name": "m",
                "inputs": ["x"],
                "attributes": {"dim": [0, -1], "keepdim": True},
            },
        ],
    }
    result: dict[str, Any] = from_spec(spec, stage="analyze", bindings={"B": 4})
    facts: list[dict[str, Any]] = result["linkage"]["functions"][0]["facts"]
    assert facts[3]["type"]["shape"] == ["B", "16"]
    assert result["analysis"]["sites"][4]["flops"]["value"] == 4096
    assert facts[5]["type"]["shape"] == ["B", "32"]
    assert facts[5]["type"]["device"] == "cpu"
    assert facts[5]["type"]["dtype"] == "bool"
    assert facts[6]["type"]["shape"] == ["1", "8", "1"]
