"""Export and execute one joint real/imaginary kernel per complex rotation."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.source import Backend, Dispatch, compile_files

_PAIR: str = """        qr, qi = q.float().reshape(q.shape[:-1] + (-1, 2)).unbind(-1)
        kr, ki = k.float().reshape(k.shape[:-1] + (-1, 2)).unbind(-1)
        qre = qr * cos - qi * sin
        qim = qr * sin + qi * cos
        kre = kr * cos - ki * sin
        kim = kr * sin + ki * cos
        qo = torch.stack([qre, qim], dim=-1).flatten(3)
        ko = torch.stack([kre, kim], dim=-1).flatten(3)
        return qo.type_as(q), ko.type_as(k)"""
_PREFILL: dict[str, list[int]] = {
    "q": [2, 128, 6, 32],
    "k": [2, 128, 3, 32],
    "cos": [1, 128, 1, 16],
    "sin": [1, 128, 1, 16],
}


def _export(
    root: Path,
    body: str,
    *,
    backend: Backend = "triton",
    shapes: dict[str, list[int]] | None = None,
    instrument_dispatch: bool = False,
    dispatch: Dispatch = "multiversion",
) -> list[dict[str, Any]]:
    source: Path = root / "source"
    source.mkdir()
    if shapes is None:
        shapes = {key: [1, 7, 1 if key in ("c", "s") else 3, 5] for key in "abcsuv"}
    (source / "model.py").write_text(
        "import torch\n"
        "class Block(torch.nn.Module):\n"
        f"    def forward(self, {', '.join(shapes)}):\n"
        f"{body}\n"
    )
    report: dict[str, Any] = compile_files(
        source,
        project_root=source,
        stage="optimize",
        entry="Block",
        inputs=shapes,
        inference=True,
        semantics="numerical",
        backend=backend,
        instrument_dispatch=instrument_dispatch,
        dispatch=dispatch,
        emit_source=root / "export",
    )["deployment"]
    return [row for row in report["decisions"] if row["rule"] == "gpu_rotary"]


@pytest.mark.parametrize("backend", ["triton", "cuda"])
def test_direct_rotation_uses_the_same_axes_during_prefill_and_decode(
    tmp_path: Path, backend: Backend
) -> None:
    cuts: list[dict[str, Any]] = _export(
        tmp_path, _PAIR, backend=backend, shapes=_PREFILL, dispatch="static"
    )
    assert [cut["selected"] for cut in cuts] == [f"{backend}.rotary"] * 2
    output: Path = tmp_path / "export"
    helper: str = next(output.glob("_proofline_gpu_*.py")).read_text()
    assert helper.count("def _launch_") == 1
    assert "_layout(" not in helper and "_mapping(" not in helper
    assert "_lookup(" not in helper and "lru_cache" not in helper
    torch: Any = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("direct NVIDIA GPU launch required")
    if backend == "triton":
        pytest.importorskip("triton", minversion="3.3")
    else:
        pytest.importorskip("cuda.bindings.nvrtc")
    original: Any = runpy.run_path(str(tmp_path / "source" / "model.py"))[
        "Block"
    ]().eval()
    deployed: Any = runpy.run_path(str(output / "model.py"))["Block"]().eval()
    with torch.inference_mode():
        for tokens in (128, 1):
            # Reuse the same artifact with a different token count. Key and
            # query share a packed row stride but start at different offsets.
            packed: Any = torch.randn(2, tokens, 12, 32, device="cuda")
            phase: Any = torch.randn(1, tokens, 1, 16, device="cuda")
            args: tuple[Any, ...] = (
                packed[:, :, :6],
                packed[:, :, 6:9],
                phase.cos(),
                phase.sin(),
            )
            torch.testing.assert_close(deployed(*args), original(*args), rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["triton", "cuda"])
def test_stories_rotation_wraps_frequencies_across_packed_qkv_batches(
    tmp_path: Path, backend: Backend
) -> None:
    pytest.importorskip("torch")
    if backend == "triton":
        pytest.importorskip("triton", minversion="3.3")
    cuts: list[dict[str, Any]] = _export(
        tmp_path,
        _PAIR,
        backend=backend,
        instrument_dispatch=True,
        shapes=_PREFILL,
    )
    assert [cut["selected"] for cut in cuts] == [f"{backend}.rotary"] * 2
    if backend == "cuda":
        sidecar: Path = next((tmp_path / "export").glob("_proofline_gpu_*.py"))
        assert sidecar.read_text().count("__global__") == 1
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
sys.modules["proofline"] = None
backend = sys.argv[3]
if backend == "cuda":
    sys.modules["triton"] = sys.modules["cuda.bindings"] = None
torch.set_num_threads(1)
torch.manual_seed(17)
reference = runpy.run_path(sys.argv[1])["Block"]().eval()
module = runpy.run_path(sys.argv[2])
layer = module["Block"]().eval()
runtime = module["_proofline_gpu"]
assert len([key for key in vars(runtime) if key.startswith("_launch_")]) == 1
with torch.inference_mode():
    for batch, steps, width in ((2, 128, 32), (2, 128, 32), (3, 13, 10)):
        # Q and K are separate views with different head counts, both
        # keeping the row stride of the entire packed QKV allocation.
        packed = torch.randn(batch, steps, 12, width)
        q, k = packed[:, :, :6], packed[:, :, 6:9]
        assert q.stride(1) == k.stride(1) == 12 * width
        assert k.storage_offset() == 6 * width
        angles = torch.randn(1, steps, 1, width // 2)
        args = q, k, angles.cos(), angles.sin()
        torch.testing.assert_close(layer(*args), reference(*args), rtol=0, atol=0)
        stats = runtime.proofline_dispatch_stats()
        assert len(stats) == 2, stats
        for row in stats.values():
            if backend == "triton":
                assert row["last"].startswith("triton_interpreter:"), stats
            else:
                assert row["last"] == "reference:device", stats
""",
            str(tmp_path / "source" / "model.py"),
            str(tmp_path / "export" / "model.py"),
            backend,
        ],
        env={
            **os.environ,
            "TRITON_INTERPRET": "1" if backend == "triton" else "0",
            "CUDA_VISIBLE_DEVICES": "",
        },
        check=True,
    )


def test_joint_rotations_share_one_entry_and_report_both_launches(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.3")
    cuts: list[dict[str, Any]] = _export(
        tmp_path,
        """        qr = a * c - b * s  # diagonal
        qi = a * s + b * c
        ki, kr = v * c + u * s, c * u - s * v
        return qr, qi, ki, kr""",
        instrument_dispatch=True,
    )
    assert [cut["selected"] for cut in cuts] == ["triton.rotary"] * 2
    for cut in cuts:
        original, fused = [variant["cost"] for variant in cut["alternatives"]]
        assert original["work"] == fused["work"] == 6 * 105
        assert (original["launches"], fused["launches"]) == (6, 1)
        assert (original["peak_bytes"], fused["peak_bytes"]) == (2 * 105 * 4, 0)
        assert fused["bytes"] == (4 * 105 + 2 * 35) * 4
    directory: Path = tmp_path / "export"
    module: Path = directory / "model.py"
    assert "# diagonal" in module.read_text()
    assert module.read_text().count("_proofline_gpu.region_") == 1
    sidecar: Path = next(directory.glob("_proofline_gpu_*.py"))
    assert sidecar.read_text().count("@triton.jit") == 1
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
sys.modules["proofline"] = None
module = runpy.run_path(sys.argv[1])
layer = module["Block"]().eval()
stats = module["_proofline_gpu"].proofline_dispatch_stats
torch.manual_seed(7)
with torch.inference_mode():
    for heads in (3, 3, 1):
        a, b = torch.randn(1, 7, heads, 5, 2).unbind(-1)
        u, v = torch.randn(1, 7, heads, 5, 2).unbind(-1)
        c, s = torch.randn(2, 1, 7, 1, 5)
        expected = a*c-b*s, a*s+b*c, v*c+u*s, u*c-v*s
        actual = layer(a, b, c, s, u, v)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert len(stats()) == 2, stats()
        assert all(r["last"].startswith("triton_interpreter:") for r in stats().values()), stats()
    actual = layer(a.double(), b, c, s, u.double(), v)
    expected = a.double()*c-b*s, a.double()*s+b*c, v*c+u.double()*s, u.double()*c-v*s
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert all(r["last"].startswith("reference:") for r in stats().values()), stats()
""",
            str(module),
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )


@pytest.mark.parametrize(
    "body",
    [
        "        return a * c - b * s, a * c + b * s",
        """        r = a * c - b * s
        a.add_(u)
        i = a * s + b * c
        return r, i""",
    ],
)
def test_rotary_requires_matching_cross_terms_and_adjacent_evaluation(
    tmp_path: Path, body: str
) -> None:
    assert _export(tmp_path, body) == []
