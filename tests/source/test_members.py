"""Model bindings are symbolic: a constructor is read, never invoked."""

from pathlib import Path
from typing import Any

from proofline.source import compile_files


def _bindings(path: Path, symbol: str) -> dict[str, dict[str, Any]]:
    document: dict[str, Any] = compile_files([path], stage="compile")
    models: list[dict[str, Any]] = document["program"]["models"]
    model: dict[str, Any] = next(
        m for m in models if m["symbol"].endswith("." + symbol)
    )
    result: dict[str, dict[str, Any]] = {m["name"]: m for m in model["members"]}
    assert len(result) == len(model["members"])
    return result


def test_module_parameters_and_registered_state(tmp_path: Path) -> None:
    path: Path = tmp_path / "bindings.py"
    path.write_text(
        """from torch import nn as layers
import torch as t

class Stack(layers.Module):
    features = 64
    def __init__(this, n=16, /, *, width=32, device):
        super().__init__()
        this.hidden = 2 * width
        local = layers.Linear(n, out_features=this.hidden, bias=False)
        this.linear = local
        this.other = this.linear
        this.p = layers.Parameter(t.randn(n, width) * 0.125)
        this.register_buffer("mask", t.ones((n, n), dtype=t.bool).triu(1))
        this.register_parameter(name="bias", param=layers.Parameter(t.zeros(width)))
        this.add_module("norm", layers.LayerNorm(width))
        raise RuntimeError("constructor executed")
    def forward(this, x):
        return this.linear(x)
""",
        encoding="utf-8",
    )
    fields: dict[str, dict[str, Any]] = _bindings(path, "Stack")
    assert fields["features"]["attributes"]["value"] == "64"
    assert fields["linear"]["target"] == "torch.nn.Linear"
    assert fields["linear"]["attributes"]["in_features"] == "n"
    assert fields["linear"]["attributes"]["out_features"] == "2 * width"
    assert fields["linear"]["attributes"]["default.width"] == "32"
    assert fields["other"]["attributes"]["alias"] == "linear"
    assert fields["p"]["kind"] == fields["bias"]["kind"] == "parameter"
    assert fields["p"]["type"]["shape"] == ["n", "width"]
    assert fields["p"]["attributes"]["default.n"] == "16"
    assert fields["p"]["attributes"]["default.width"] == "32"
    assert fields["bias"]["type"]["shape"] == ["width"]
    assert fields["mask"]["kind"] == "buffer"
    assert fields["mask"]["type"]["shape"] == ["n", "n"]
    assert fields["norm"]["target"] == "torch.nn.LayerNorm"


def test_rebinding_and_conditional_constructor(tmp_path: Path) -> None:
    path: Path = tmp_path / "conditional.py"
    path.write_text(
        """import torch.nn as nn

class Block(nn.Module):
    def __init__(self, mode):
        self.choice = nn.ReLU()
        if mode:
            self.choice = nn.Sigmoid()
            self.fixed = nn.Linear(8, 8)
        self.fixed = nn.Linear(16, 8)
    def forward(self, x):
        return self.choice(self.fixed(x))

class Parent(nn.Module):
    def __init__(self, mode):
        self.child = Block(mode=mode)
""",
        encoding="utf-8",
    )
    fields: dict[str, dict[str, Any]] = _bindings(path, "Block")
    assert not fields["choice"]["target"]
    assert fields["choice"]["attributes"]["conditional"] == "true"
    assert fields["fixed"]["attributes"]["in_features"] == "16"
    child: dict[str, Any] = _bindings(path, "Parent")["child"]
    assert child["target"].endswith(".Block")
    assert child["attributes"]["kw.mode"] == "mode"
