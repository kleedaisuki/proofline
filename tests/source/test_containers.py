"""Model container slots bind to definitions; iteration stays symbolic."""

from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir


@pytest.mark.parametrize(
    "contents, count",
    [
        ("[Block(width) for _ in range(depth)]", "depth"),
        ("Block(width) for i in range(depth)", "depth"),
        ("[Block(width), Block(width)]", "2"),
    ],
)
def test_shared_block_definition(tmp_path: Path, contents: str, count: str) -> None:
    (tmp_path / "blocks.py").write_text(
        """import torch.nn as nn
class Block(nn.Module):
    def __init__(self, width):
        self.proj = nn.Linear(width, width)
    def forward(self, x):
        return self.proj(x)
""",
        encoding="utf-8",
    )
    (tmp_path / "model.py").write_text(
        f"""from blocks import Block
import torch.nn as nn
class Stack(nn.Module):
    def __init__(self, depth=128, width=512):
        self.layers = nn.ModuleList({contents})
    def forward(self, x):
        for block in self.layers:
            x = block(x)
        return self.layers[0](x)
""",
        encoding="utf-8",
    )
    image: dict[str, Any] = compile_files([tmp_path])
    linked: dict[str, Any] = from_ir(image, stage="link", entry="model.Stack")
    fn: dict[str, Any] = next(
        f for f in image["program"]["functions"] if f["symbol"] == "model.Stack.forward"
    )
    ops: dict[str, Any] = {t["op"]: t for t in fn["terms"]}
    assert ops["loop"]["attributes"]["trip_count"] == count
    assert ops["iterate"]["attributes"]["name"] == "block"
    assert ops["iterate"]["attributes"]["module_slot"] == "layers[*]"
    calls: list[dict[str, Any]] = [
        c for c in linked["linkage"]["calls"] if c["target"] == "blocks.Block.forward"
    ]
    assert [c["receiver"] for c in calls] == ["self.layers[*]", "self.layers[0]"]
    assert (
        sum(
            f["symbol"] == "blocks.Block.forward" for f in image["program"]["functions"]
        )
        == 1
    )


def test_heterogeneous_list_dictionary_and_indirect_calls(tmp_path: Path) -> None:
    source: str = """import torch.nn as nn
class A(nn.Module):
    def forward(self, x):
        return x
class B(nn.Module):
    def forward(self, x):
        return x * x
class Dispatch(nn.Module):
    def __init__(self):
        self.routes = nn.ModuleDict({'one': A(), 'two': B()})
        self.blocks = nn.ModuleList([B(), A()])
    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        z = x.relu
        return self.routes["two"](self.blocks[1](z()))
"""
    (tmp_path / "dispatch.py").write_text(source, encoding="utf-8")
    linked: dict[str, Any] = compile_files([tmp_path], stage="link", entry="Dispatch")
    calls: list[dict[str, Any]] = linked["linkage"]["calls"]
    assert {c["receiver"]: c["target"] for c in calls if c["target"]} == {
        "self.blocks[1]": "dispatch.A.forward",
        'self.routes["two"]': "dispatch.B.forward",
    }
    fn: dict[str, Any] = next(
        f
        for f in linked["program"]["functions"]
        if f["symbol"].endswith("Dispatch.forward")
    )
    terms: dict[int, Any] = {t["id"]: t for t in fn["terms"]}
    assert [
        terms[t["inputs"][0]]["op"]
        for t in fn["terms"]
        if t["attributes"].get("indirect") == "true"
    ] == ["iterate", "attribute"]
