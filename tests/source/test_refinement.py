"""Source predicates refine individual reads, never the saved definitions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir

Document = dict[str, Any]


def _term(body: Document, op: str) -> Document:
    return next(term for term in body["terms"] if term["op"] == op)


def _use(projection: Document, term: Document) -> Document:
    operand: int = term["inputs"][0]
    for row in projection["uses"]:
        if row["user"] == term["id"] and row["operand"] == operand:
            return row
    return next(row for row in projection["values"] if row["id"] == operand)


def test_tensor_predicates_keep_identity_and_lazy_assertion_message(
    tmp_path: Path,
) -> None:
    source: str = """import torch as t
from torch import Tensor as T
class Layer(t.nn.Module):
    def forward(self, x: T, y):
        assert x is not None, describe(x)
        if isinstance(y, T) and t.is_tensor(x) and x.is_cuda:
            if y.device.type == "cuda" and y.is_contiguous():
                return x + y
        return x

    def shadow(self, x, isinstance):
        return isinstance(x, T)
"""
    path: Path = tmp_path / "model.py"
    path.write_text(source, encoding="utf-8")
    program: Document = compile_files(path)["program"]
    functions: dict[str, Document] = {
        row["symbol"]: row for row in program["functions"]
    }
    terms: list[dict[str, Any]] = functions["model.Layer.forward"]["terms"]
    by_op: dict[str, dict[str, Any]] = {term["op"]: term for term in terms}
    x, y = (
        term
        for term in terms
        if term["op"] == "argument" and term["attributes"]["name"] != "self"
    )
    assert x["attributes"]["annotation_target"] == "torch.Tensor"
    assert by_op["assert"]["inputs"] == [by_op["is_not"]["id"]]
    assert by_op["assert"]["attributes"]["message"] == "describe(x)"
    assert "call" not in by_op
    assert [
        (term["target"], term["inputs"][0])
        for term in terms
        if term["op"] == "is_tensor"
    ] == [("builtins.isinstance", y["id"]), ("torch.is_tensor", x["id"])]
    assert by_op["is_cuda"]["inputs"] == [x["id"]]
    assert by_op["device_type"]["inputs"] == [by_op["device"]["id"]]
    assert by_op["device"]["inputs"] == by_op["is_contiguous"]["inputs"] == [y["id"]]
    shadow: dict[str, Any] = functions["model.Layer.shadow"]
    assert shadow["terms"][shadow["outputs"][0]]["op"] == "call"


def test_short_circuit_refinement_crosses_a_call_after_saved_ir_replay(
    tmp_path: Path,
) -> None:
    helper: Path = tmp_path / "ops.py"
    helper.write_text("def activate(x): return x.relu()\n", encoding="utf-8")
    path: Path = tmp_path / "net.py"
    path.write_text(
        """import torch as t
from torch import Tensor as T, float16 as half
from ops import activate
class Net(t.nn.Module):
    def forward(self, x):
        if not isinstance(x, T):
            return None
        if x.ndim != 3 or x.size(-1) != 64:
            return x
        if x.is_cuda and x.is_contiguous() and x.dtype is half:
            return activate(x)
        return x
""",
        encoding="utf-8",
    )
    saved: Document = json.loads(json.dumps(compile_files(tmp_path)))
    path.unlink()
    helper.unlink()
    study: Document = from_ir(saved, stage="link", entry="Net")
    assert study["program"] == saved["program"]
    body: Document = next(
        fn for fn in study["program"]["functions"] if fn["symbol"] == "net.Net.forward"
    )
    summaries: dict[str, Document] = {
        row["symbol"]: row for row in study["linkage"]["functions"]
    }
    projection: Document = summaries["net.Net.forward"]["refinements"]
    assert _use(projection, _term(body, "ndim"))["tensor"] is True
    assert _use(projection, _term(body, "size"))["rank"] == 3
    at_call: Document = _use(projection, _term(body, "call"))
    assert at_call["contiguous"] is True and at_call["cuda"] is True
    assert at_call["rank"] == 3 and at_call["type"]["shape"][-1] == "64"
    assert at_call["type"]["dtype"] == "fp16"
    assert at_call["type"]["device"] == "cuda"
    assert summaries["ops.activate"]["inputs"]["x"] == at_call["type"]
    assert _term(body, "ne")["attributes"]["value_kind"] == "scalar"


def test_workload_selects_an_exit_but_preserves_source_invariants(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "branch.py"
    path.write_text(
        """from torch.nn import Module
class Branch(Module):
    def forward(self, x):
        if x.is_cuda:
            return x.relu()
        return x.float()
""",
        encoding="utf-8",
    )
    study: Document = compile_files(
        path,
        stage="link",
        entry="Branch",
        inputs={"x": {"shape": [4, 8], "device": "cuda:1", "dtype": "float16"}},
    )
    body: Document = study["program"]["functions"][0]
    summary: Document = study["linkage"]["functions"][0]
    source: Document = summary["invariants"]
    workload: Document = summary["refinements"]
    fallback: Document = _term(body, "float")
    negative: Document = _use(source, fallback)
    assert negative["cuda"] is False
    assert negative["type"]["device"] == ""
    assert not source["unreachable_blocks"]
    assert fallback["block"] in workload["unreachable_blocks"]
    relu: Document = _term(body, "relu")
    generic: Document = _use(source, relu)
    assert generic["type"]["device"] == "cuda"
    assert generic["rank"] is None and generic["type"]["dtype"] == ""
    known: Document = _use(workload, relu)
    assert known["type"]["shape"] == ["4", "8"]
    assert known["type"]["device"] == "cuda:1" and known["type"]["dtype"] == "fp16"


def test_partial_extent_precedes_rank_and_memory_format_is_specific(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "partial.py"
    path.write_text(
        """import torch
class Partial(torch.nn.Module):
    def forward(self, x):
        if x.shape[-1] == 1_024 and x.device.type == "cu" "da" and x.is_contiguous(memory_format=torch.channels_last):
            return x.relu()
        return x
""",
        encoding="utf-8",
    )
    study: Document = compile_files(path, stage="link", entry="Partial")
    body: Document = study["program"]["functions"][0]
    facts: Document = study["linkage"]["functions"][0]["refinements"]
    value: Document = _use(facts, _term(body, "relu"))
    assert value["rank"] is None and value["axes"] == {-1: "1024"}
    assert value["type"]["device"] == "cuda"
    assert value["contiguous"] is None


def test_cached_shape_describes_the_value_before_resize(tmp_path: Path) -> None:
    path: Path = tmp_path / "cached.py"
    path.write_text(
        """from torch.nn import Module
class Cached(Module):
    def forward(self, x):
        sizes = x.shape
        x.resize_(16)
        if len(sizes) == 2:
            return x.relu()
        return x
""",
        encoding="utf-8",
    )
    study: Document = compile_files(path, stage="link", entry="Cached")
    body: Document = study["program"]["functions"][0]
    facts: Document = study["linkage"]["functions"][0]["invariants"]
    value: Document = _use(facts, _term(body, "relu"))
    assert value["rank"] != 2


def test_slice_uses_the_dominating_shape_not_the_argument_definition(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "select_token.py"
    path.write_text(
        """from torch.nn import Module
class Decoder(Module):
    def forward(self, x):
        if x.dim() == 3 and x.size(-1) == 128:
            return x[:, -1, :].relu()
        return x
""",
        encoding="utf-8",
    )
    study: Document = compile_files(path, stage="link", entry="Decoder")
    body: Document = study["program"]["functions"][0]
    summary: Document = study["linkage"]["functions"][0]
    for projection in ("invariants", "refinements"):
        value: Document = _use(summary[projection], _term(body, "relu"))
        assert value["rank"] == 2 and value["type"]["shape"][-1] == "128"


def test_relations_transfer_later_facts_through_early_returns_and_phi(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "pair.py"
    path.write_text(
        """import torch
class Pair(torch.nn.Module):
    def forward(self, x, y, flag):
        if x.shape != y.size() or x.dtype != y.dtype or y.device != x.device:
            return y
        if x.shape != (4, 16) or y.dtype != torch.half or not x.is_cuda:
            return x
        z = x if flag else y
        return z.relu()
""",
        encoding="utf-8",
    )
    study: Document = compile_files(
        path,
        stage="link",
        entry="Pair",
        inputs={"x": {"shape": ["B", 16], "device": "cuda:2"}},
    )
    summary: Document = study["linkage"]["functions"][0]
    relu: Document = _term(study["program"]["functions"][0], "relu")
    for projection, device in (("invariants", "cuda"), ("refinements", "cuda:2")):
        joined: Document = _use(summary[projection], relu)
        assert joined["type"]["shape"] == ["4", "16"]
        assert joined["type"]["dtype"] == "fp16"
        assert joined["type"]["device"] == device and joined["cuda"] is True


@pytest.mark.parametrize(
    ("test", "expected"),
    [
        ("x.shape == torch.Size([2, 8])", ["2", "8"]),
        ("(2, 8) == x.size()", ["2", "8"]),
        ("list(x.shape) == [2, 8]", ["2", "8"]),
        ("tuple(x.size()) == ()", []),
        ("x.shape == [2, 8]", None),
    ],
)
def test_shape_literal_respects_python_sequence_equality(
    tmp_path: Path, test: str, expected: list[str] | None
) -> None:
    path: Path = tmp_path / "literal.py"
    path.write_text(
        f"""import torch
class Literal(torch.nn.Module):
    def forward(self, x):
        if {test}:
            return x.relu()
        return x
""",
        encoding="utf-8",
    )
    study: Document = compile_files(path, stage="link", entry="Literal")
    projection: Document = study["linkage"]["functions"][0]["invariants"]
    relu: Document = _term(study["program"]["functions"][0], "relu")
    if expected is None:
        assert relu["block"] in projection["unreachable_blocks"]
    else:
        assert _use(projection, relu)["type"]["shape"] == expected


def test_signed_axes_propagate_in_both_directions_until_a_write(tmp_path: Path) -> None:
    path: Path = tmp_path / "axes.py"
    path.write_text(
        """import torch
class Axes(torch.nn.Module):
    def forward(self, x, y, z):
        if x.size(-1) != y.shape[0] or z.shape[-2] != y.size(0):
            return x
        if x.shape != torch.Size((64, 64)):
            return y
        a = z.relu()
        same = x.shape == y.shape
        y.resize_(8)
        if same:
            return y.float()
        return a
""",
        encoding="utf-8",
    )
    study: Document = compile_files(path, stage="link", entry="Axes")
    projection: Document = study["linkage"]["functions"][0]["invariants"]
    body: Document = study["program"]["functions"][0]
    assert _use(projection, _term(body, "relu"))["axes"] == {-2: "64"}
    assert _term(body, "float")["block"] not in projection["unreachable_blocks"]
    assert _use(projection, _term(body, "float"))["rank"] is None


def test_active_relation_ends_at_resize_but_a_repeated_read_folds(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "mutation.py"
    path.write_text(
        """from torch.nn import Module
class Mutation(Module):
    def forward(self, x, y):
        if x.shape == y.shape:
            if y.shape != x.shape:
                return x.relu()
            y.resize_(12)
            if x.shape == (4, 8):
                return y.float()
        return x
""",
        encoding="utf-8",
    )
    study: Document = compile_files(path, stage="link", entry="Mutation")
    projection: Document = study["linkage"]["functions"][0]["invariants"]
    body: Document = study["program"]["functions"][0]
    assert _term(body, "relu")["block"] in projection["unreachable_blocks"]
    assert _use(projection, _term(body, "float"))["rank"] is None


def test_conflicting_workload_and_distinct_cuda_ordinals(tmp_path: Path) -> None:
    path: Path = tmp_path / "conflict.py"
    path.write_text(
        """import torch
class Conflict(torch.nn.Module):
    def forward(self, x, y):
        if x.shape == y.shape:
            return x.relu()
        if x.device == y.device:
            return y.float()
        return x
""",
        encoding="utf-8",
    )
    study: Document = compile_files(
        path,
        stage="link",
        entry="Conflict",
        inputs={
            "x": {"shape": [4, 16], "device": "cuda:0"},
            "y": {"shape": [4, 32], "device": "cuda:1"},
        },
    )
    body: Document = study["program"]["functions"][0]
    summary: Document = study["linkage"]["functions"][0]
    assert not summary["invariants"]["unreachable_blocks"]
    dead: list[int] = summary["refinements"]["unreachable_blocks"]
    assert all(_term(body, op)["block"] in dead for op in ("relu", "float"))


def test_peer_shape_supplies_the_row_width_to_a_multiversion_gpu_region(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "source"
    source.mkdir()
    model: Path = source / "peer.py"
    model.write_text(
        """import torch
class Peer(torch.nn.Module):
    def forward(self, x, y):
        if x.shape != y.shape or y.shape != (4, 128, 64):
            return x
        if x.dtype != y.dtype or y.dtype != torch.float16:
            return x
        if x.device == y.device and y.is_cuda and x.is_contiguous():
            return torch.softmax(x.relu() * 2.0, dim=-1)
        return x
""",
        encoding="utf-8",
    )
    report: Document = compile_files(
        model,
        project_root=source,
        stage="optimize",
        entry="Peer",
        semantics="numerical",
        backend="triton",
        dtype="fp16",
        dispatch="multiversion",
        inference=True,
        emit_source=tmp_path / "optimized",
    )
    (region,) = report["deployment"]["device_regions"]
    assert region["inputs"] == ["x"]
    (launch,) = region["launches"]
    assert {
        "x0.width=64",
        "x0.rank=3",
        "x0.cuda",
        "x0.dtype=fp16",
        f"{launch}.width=64",
    } <= set(region["folded"])
