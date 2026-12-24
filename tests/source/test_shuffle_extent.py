"""Spatial permutations preserve element volume, not their last three extents."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proofline.source import SourceSession, compile_files, from_ir

Record = dict[str, Any]


def _output(doc: Record) -> Record:
    (root,) = doc["linkage"]["roots"]
    body: Record = next(f for f in doc["program"]["functions"] if f["symbol"] == root)
    summary: Record = next(
        f for f in doc["linkage"]["functions"] if f["symbol"] == root
    )
    (result,) = body["outputs"]
    return next(f for f in summary["facts"] if f["id"] == result)


def test_linked_super_resolution_output_survives_saved_ir(tmp_path: Path) -> None:
    model: Path = tmp_path / "image.py"
    model.write_text("""from torch import nn
class Upscale(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.pipeline = nn.Sequential(
            nn.Conv2d(32, scale ** 2, 3, padding=1), nn.PixelShuffle(scale)
        )

    def forward(self, x):
        return self.pipeline(x)
""")
    image: Record = compile_files(model)
    session: SourceSession = SourceSession()
    for batch in (1, 8):
        query: Record = {
            "stage": "link",
            "entry": "Upscale",
            "bindings": {"scale": 3},
            "inputs": {"x": {"shape": [batch, 32, 160, 160], "dtype": "fp32"}},
        }
        direct: Record = compile_files(model, session=session, **query)
        saved: Record = from_ir(image, **query)
        assert _output(direct) == _output(saved)
        output: Record = _output(direct)
        assert output["type"]["shape"] == [str(batch), "1", "480", "480"]
        assert output["type"]["dtype"] == "fp32"
        assert not output["constraints"]
        (slot,) = direct["linkage"]["functions"][-1]["slots"]
        assert slot["outputs"][0]["shape"] == [str(batch), "9", "160", "160"]
        assert slot["outputs"][1] == output["type"]


@pytest.mark.parametrize(
    ("layer", "output", "constraints"),
    [
        (
            "PixelShuffle(upscale_factor=r)",
            ["C//(r**2)", "r*H", "r*W"],
            ["r > 0", "C%(r**2) == 0"],
        ),
        (
            "PixelUnshuffle(downscale_factor=3)",
            ["9*C", "H//3", "W//3"],
            ["H%3 == 0", "W%3 == 0"],
        ),
        ("PixelShuffle(1)", ["C", "H", "W"], []),
    ],
)
def test_symbolic_spatial_permutation(
    tmp_path: Path, layer: str, output: list[str], constraints: list[str]
) -> None:
    model: Path = tmp_path / "shuffle.py"
    model.write_text(f"""from torch import nn
class Image(nn.Module):
    def __init__(self, r):
        super().__init__()
        self.layer = nn.{layer}

    def forward(self, x):
        return self.layer(x)
""")
    facts: Record = _output(
        compile_files(
            model,
            stage="link",
            entry="Image",
            inputs={
                "x": {
                    "shape": ["B", "T", "C", "H", "W"],
                    "dtype": "fp16",
                    "device": "cuda:1",
                }
            },
        )
    )
    assert facts["type"]["shape"] == ["B", "T", *output]
    assert facts["type"]["device"] == "cuda:1"
    assert facts["type"]["dtype"] == "fp16"
    assert facts["flops"] == "0"
    assert facts["constraints"] == constraints
