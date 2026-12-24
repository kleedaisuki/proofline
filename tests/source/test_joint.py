"""Use the transformed SSA, its fusion boundary and its cross-file source map."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from proofline.source import compile_files


def _lane(block: dict[str, Any], result: int, value: float) -> float:
    """Replay the proposed elementwise grid at one lane in SSA order."""
    values: dict[int, float] = {}
    for inst in block["instructions"]:
        args: list[float] = [values[i] for i in inst["inputs"]]
        op: str = inst["op"]
        if op == "argument":
            if inst["attributes"]["name"] == "x":
                values[inst["id"]] = value
        elif op == "relu":
            values[inst["id"]] = max(0.0, args[0])
        elif op == "mul":
            values[inst["id"]] = args[0] * args[1]
        elif op == "add":
            values[inst["id"]] = args[0] + args[1]
        else:
            assert op == "return"
    return values[result]


def test_joint_helper_fusion_preserves_both_definitions(tmp_path: Path) -> None:
    helper: Path = tmp_path / "helpers.py"
    helper.write_text(
        "import torch\ndef activate(x):\n    return torch.relu(x) * x\n",
        encoding="utf-8",
    )
    caller: Path = tmp_path / "network.py"
    caller.write_text(
        """from helpers import activate
import torch
class Network(torch.nn.Module):
    def forward(self, x):
        return activate(x) + torch.relu(x)
""",
        encoding="utf-8",
    )
    document: dict[str, Any] = compile_files(
        [caller, helper],
        root=tmp_path,
        stage="optimize",
        entry="network.Network",
        inputs={"x": [256, 16]},
    )
    source: dict[str, Any] = {
        fn["symbol"]: fn for fn in document["program"]["functions"]
    }
    target: dict[str, Any] = {
        fn["symbol"]: fn for fn in document["optimization"]["functions"]
    }
    assert set(target) == {"network.Network.forward", "helpers.activate"}
    fn: dict[str, Any] = target["network.Network.forward"]
    site: dict[str, Any]
    (site,) = fn["inlines"]
    assert site["target"] == "helpers.activate"
    caller_terms: dict[int, Any] = {t["id"]: t for t in source[fn["symbol"]]["terms"]}
    assert caller_terms[site["call"]]["op"] == "call"
    assert caller_terms[site["call"]]["location"]["line"] == 5

    block: dict[str, Any]
    (block,) = fn["blocks"]
    launch: dict[str, Any]
    (launch,) = block["launches"]
    ops: dict[int, Any] = {t["id"]: t for t in block["instructions"]}
    assert [ops[i]["op"] for i in launch["members"]] == ["relu", "mul", "add"]
    assert launch["outputs"] == fn["outputs"]
    shared: dict[str, Any] = ops[launch["members"][0]]
    original: dict[int, int] = {new: old for old, new in site["results"]}
    callee_terms: dict[int, Any] = {t["id"]: t for t in source[site["target"]]["terms"]}
    left: int
    right: int
    left, right = shared["origins"]
    assert shared["location"] == callee_terms[original[left]]["location"]
    assert shared["location"]["path"] == "helpers.py"
    assert caller_terms[right]["location"]["path"] == "network.py"
    for x in (-7.0, 0.0, 0.5, 3.0):
        assert _lane(block, fn["outputs"][0], x) == max(x, 0.0) * x + max(x, 0.0)


def test_linked_helper_exposes_product_only_where_it_wins(tmp_path: Path) -> None:
    (tmp_path / "helpers.py").write_text(
        "def apply(x, w):\n    return x @ w\n", encoding="utf-8"
    )
    (tmp_path / "network.py").write_text(
        """from helpers import apply
import torch
from torch import nn
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.u = nn.Parameter(torch.randn(16, 256))
        self.d = nn.Parameter(torch.randn(256, 16))

    def forward(self, x, y):
        a = apply(x, self.u) @ self.d
        b = apply(y, self.u) @ self.d
        return a, b
""",
        encoding="utf-8",
    )
    for rows in (8, 256):
        result: dict[str, Any] = compile_files(
            [tmp_path],
            root=tmp_path,
            stage="optimize",
            entry="network.Network",
            inputs={"x": [rows, 16], "y": [256 if rows == 8 else 8, 16]},
            semantics="algebraic",
        )
        body: dict[str, Any] = next(
            fn
            for fn in result["optimization"]["functions"]
            if fn["symbol"] == "network.Network.forward"
        )
        ops: list[dict[str, Any]] = body["blocks"][0]["instructions"]
        assert len(result["optimization"]["functions"]) == 2
        (site,) = body["inlines"]
        assert site["target"] == "helpers.apply"
        (retained,) = [op for op in ops if op["target"] == "helpers.apply"]
        assert retained["type"]["shape"] == ["8", "256"]
        (edit,) = body["edits"]
        assert edit["action"] == "reassociate"
        assert (edit["original_work"], edit["replacement_work"]) == (4194304, 262144)
        assert [op["type"]["shape"] for op in ops if op["id"] in edit["after"]] == [
            ["16", "16"],
            ["256", "16"],
        ]
