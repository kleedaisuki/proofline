"""Static input contracts concern arguments, not every interior tensor."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.source import Backend, Dispatch, compile_files


def _publish(
    root: Path,
    backend: Backend,
    view: str,
    *,
    body: str = "return torch.relu(z + y) * 2.0",
    dispatch: Dispatch = "static",
    volume: bool = False,
    columns: int = 0,
) -> dict[str, Any]:
    project: Path = root / "source"
    project.mkdir(parents=True)
    source: Path = project / "layer.py"
    source.write_text(
        "import torch\n"
        "class Layer(torch.nn.Module):\n"
        "    def forward(self, x, y):\n"
        f"        z = {view}\n"
        f"        {body}\n",
        encoding="utf-8",
    )
    inputs: dict[str, list[int]] = {
        "x": [2, 7, 37] if volume else [7, 37],
        "y": [37, 7, 2] if volume else [7, columns] if columns else [37, 7],
    }
    plan: dict[str, Any] = compile_files(
        source,
        project_root=project,
        entry="Layer",
        stage="optimize",
        inputs=inputs,
        dispatch=dispatch,
        backend=backend,
        semantics="numerical",
        inference=True,
        emit_source=root / "export",
    )["deployment"]
    assert any(row["selected"] == f"{backend}.fuse" for row in plan["decisions"])
    (region,) = plan["device_regions"]
    return region


@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_static_abi_distinguishes_same_shape_different_strides(
    tmp_path: Path, backend: Backend
) -> None:
    transposed: str = "x.transpose(-2, -1)"
    view: dict[str, Any] = _publish(tmp_path / "view", backend, transposed)
    dense: dict[str, Any] = _publish(
        tmp_path / "dense", backend, transposed + ".contiguous()"
    )
    # Both matrices are [37, 7]. The first address is row + 37 * column;
    # after contiguous() it is 7 * row + column.
    assert "x0.strides=(1, 37)" in view["folded"]
    assert "x0.strides=(1, 37)" not in dense["folded"]


@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_view_kernels_preserve_indices_and_observable_layout(
    tmp_path: Path, backend: Backend
) -> None:
    torch: Any = pytest.importorskip("torch")
    gpu: bool = torch.cuda.is_available() and not torch.version.hip
    if backend == "cuda":
        if not gpu:
            pytest.skip("CUDA driver required")
        pytest.importorskip("cuda.bindings.nvrtc")
    else:
        pytest.importorskip("triton", minversion="3.3")
    _publish(tmp_path / "transpose", backend, "x.transpose(-2, -1)")
    _publish(tmp_path / "clone", backend, "x.T.clone()")
    _publish(tmp_path / "slice", backend, "x[:, 1::2]", columns=18)
    _publish(tmp_path / "volume", backend, "x.permute(2, 1, 0)", volume=True)
    _publish(
        tmp_path / "row",
        backend,
        "x.transpose(0, 1)",
        body="return torch.softmax(z.relu() * 2.0, dim=-1)",
    )
    # Equal shapes and equal values, but TensorIterator gives the first
    # unambiguous operand priority when choosing output dimension order.
    # Users can see the difference both in the branch and in the result.
    modes: tuple[Dispatch, ...] = ("static", "multiversion")
    for mode in modes:
        for side, operands in (("left", "z + y"), ("right", "y + z")):
            _publish(
                tmp_path / f"observe-{side}-{mode}",
                backend,
                "x.T",
                dispatch=mode,
                body=(
                    f"t = torch.relu({operands}) * 2.0\n"
                    "        if t.is_contiguous():\n"
                    "            return t + 3.0, t.stride()\n"
                    "        return t, t.stride()"
                ),
            )
    # Run the published files as an independent consumer. All inputs are
    # contiguous. The slice has a nonzero offset; the reduction axis has
    # stride 37 and a non-power-of-two width.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
from pathlib import Path
sys.modules["proofline"] = None
device = sys.argv[2]
torch.manual_seed(1776)
with torch.inference_mode():
    for case in sorted(Path(sys.argv[1]).iterdir()):
        before = runpy.run_path(str(case / "source/layer.py"))["Layer"]().eval()
        after = runpy.run_path(str(case / "export/layer.py"))["Layer"]().eval()
        shape = (2, 7, 37) if case.name == "volume" else (7, 37)
        other = (7, 18) if case.name == "slice" else shape[::-1]
        x = torch.randn(shape, device=device)
        y = torch.randn(other, device=device)
        torch.testing.assert_close(after(x, y), before(x, y), rtol=3e-5, atol=2e-6,
                                   check_stride=case.name.startswith("observe-"),
                                   msg=lambda reason: case.name + ": " + reason)
""",
            str(tmp_path),
            "cuda" if gpu else "cpu",
        ],
        env={**os.environ, "TRITON_INTERPRET": "0" if gpu else "1"},
        check=True,
    )
