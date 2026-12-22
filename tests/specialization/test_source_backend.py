"""One backend implementation serves the typed C++ SDK and source exports."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from proofline._native import emission
from proofline.compiler.specialization import Lowered, lower_regions
from proofline.compiler.specialization._dispatch import _span
from proofline.compiler.specialization.contract import Instruction, Kernel

_SCALE: str = """import torch
from torch import nn

class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1,8,1,1))
        self.proj = nn.Linear(31,47)
        self.register_buffer("calls", torch.zeros((),dtype=torch.int32))

    def forward(self, x):
        self.calls.add_(1)
        if x.ndim == 4:
            return self.scale * x.relu() + x
        if x.sum().item() > 0:
            return self.proj(x).relu()
        return torch.softmax(x + 2.0, dim=-1)
"""


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((1, 8, 1, 1), 35),
        ((8, 1, 1), 35),
        ((7,), 1),
        ((1, 1, 5, 7), 1),
        ((2, 1, 5, 1), 0),
        ((1, 8, 1, 7), 0),
        ((3,), 0),
    ],
)
def test_inferred_broadcast_span(shape: tuple[int, ...], expected: int) -> None:
    assert _span(torch.empty(2, 8, 5, 7), torch.empty(shape)) == expected


def _program() -> emission.KernelProgram:
    return Kernel(
        "pointwise",
        ("x", "scale"),
        (
            Instruction("relu", (0,)),
            Instruction("mul", (1, 2)),
            Instruction("add", (3, 0)),
        ),
        broadcast_inputs=(1,),
    ).native()


@pytest.mark.parametrize("kind", ["triton", "cuda"])
def test_standalone_module_obeys_reference_fallback(tmp_path: Path, kind: str) -> None:
    result: emission.KernelArtifact = emission.emit_kernel(
        _program(), emission.parse_backend(kind), "fp32", "exact", [2, 8, 5, 7]
    )
    assert result.guard.supported
    assert "import proofline" not in result.source
    script: Path = tmp_path / "generated.py"
    script.write_text(
        result.source
        + """
x = torch.randn(2, 8, 5, 7, requires_grad=True)
scale = torch.randn(1, 8, 1, 1, requires_grad=True)
output = run(lambda: scale * x.relu() + x, x, scale)
output.sum().backward()
assert scale.grad is not None
assert proofline_dispatch_stats()["region"]["last"].startswith("reference:")
""",
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(script)], check=True)


def test_native_kernel_assembly_replays_original_forward(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.3")
    namespace: dict[str, Any] = {}
    exec(compile(_SCALE, "original.py", "exec"), namespace)  # noqa: S102
    program: Lowered = lower_regions(
        _SCALE,
        "Block",
        namespace["Block"](),
        (torch.randn(2, 8, 31),),
        target="h100",
        backend="triton",
        specialize="aot",
        dynamic=True,
        mode="inference",
        semantics="algebraic",
    )
    assert program.decisions[0]["broadcast_inputs"] == [1]
    helper: str = next(iter(program.helpers))
    (tmp_path / "original.py").write_text(_SCALE, encoding="utf-8")
    (tmp_path / "candidate.py").write_text(program.source, encoding="utf-8")
    (tmp_path / helper).write_text(program.helpers[helper], encoding="utf-8")
    replay: Path = tmp_path / "replay.py"
    replay.write_text(
        f"""import torch, sys
sys.modules["proofline"] = None
import candidate, original
torch.manual_seed(7)
a = original.Block().eval()
b = candidate.Block().eval()
dispatch = candidate.{Path(helper).stem}
with torch.no_grad():
    for batch in (2, 3):
        a.scale.normal_()
        a.proj.weight.normal_()
        b.load_state_dict(a.state_dict())
        for x in (torch.randn(batch,8,5,7), torch.rand(batch,8,31), -torch.rand(batch,8,31)):
            torch.testing.assert_close(b(x), a(x), atol=1e-4, rtol=1e-4)
            assert a.calls == b.calls
    for stats in dispatch.proofline_dispatch_stats().values():
        assert sum(stats["counts"].values()) == 2, stats
        assert stats["last"].startswith("triton_interpreter:bucket"), stats
    handle = b.proj.register_forward_hook(lambda m, args, output: output + 3)
    x = torch.rand(3,8,31)
    torch.testing.assert_close(b(x), (a.proj(x) + 3).relu())
    handle.remove()
""",
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, str(replay)],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
    )
