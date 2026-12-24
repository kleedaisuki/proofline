"""Transfer tensor metadata without tracing a model or loading a device."""

from pathlib import Path
from typing import Any

from proofline.source import compile_files, from_ir

Document = dict[str, Any]


def test_conversion_overloads_and_memory_format(tmp_path: Path) -> None:
    (tmp_path / "casts.py").write_text(
        """import torch
class Casts(torch.nn.Module):
    def forward(self, x, y, dtype):
        a = x.to(dtype=torch.float16, device='cuda:1')
        b = a.contiguous(memory_format=torch.channels_last)
        c = b.to(y)
        d = c.to(dtype=dtype)
        return d.cpu().contiguous().float()
"""
    )
    saved: Document = compile_files(tmp_path)
    linked: Document = from_ir(
        saved,
        stage="link",
        entry="Casts",
        inputs={
            "x": {"shape": ["B", 3, 4, 5], "dtype": "fp32", "device": "cpu"},
            "y": {"shape": [1], "dtype": "bf16", "device": "cuda:2"},
        },
    )
    terms: list[Document] = linked["program"]["functions"][0]["terms"]
    facts: dict[int, Document] = {
        row["id"]: row["type"] for row in linked["linkage"]["functions"][0]["facts"]
    }
    results: list[Document] = [
        facts[t["id"]] for t in terms if t["op"] in {"to", "contiguous", "cpu", "float"}
    ]
    assert all(t["shape"] == ["B", "3", "4", "5"] for t in results)
    assert [(t["dtype"], t["device"]) for t in results] == [
        ("fp16", "cuda:1"),
        ("fp16", "cuda:1"),
        ("bf16", "cuda:2"),
        ("", "cuda:2"),
        ("", "cpu"),
        ("", "cpu"),
        ("fp32", "cpu"),
    ]
    assert results[1]["layout"] == "channels_last"
    assert results[-1]["layout"] == "contiguous"


def test_unranked_tensor_still_has_partial_type(tmp_path: Path) -> None:
    (tmp_path / "unranked.py").write_text(
        """from torch import nn
class Net(nn.Module):
    def forward(self, x):
        return x.cuda().half().relu().contiguous()
"""
    )
    linked: Document = compile_files(tmp_path, stage="link", entry="Net")
    facts: list[Document] = linked["linkage"]["functions"][0]["facts"]
    assert facts[-2]["type"] == {
        "shape": None,
        "device": "cuda",
        "dtype": "fp16",
        "layout": "contiguous",
    }
