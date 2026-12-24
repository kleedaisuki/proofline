"""Check the code a serving process imports, separately from launch diagnostics."""

from __future__ import annotations

import ast
import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.source import Backend, Dispatch, compile_files


def _export(
    root: Path,
    backend: Backend,
    dispatch: Dispatch = "multiversion",
    *,
    mutate: bool = False,
    instrument: bool = False,
) -> Path:
    project: Path = root / "source"
    project.mkdir(exist_ok=True)
    body: str = (
        "        first = torch.relu(x + y) * x\n"
        "        x.add_(0.25)\n"
        "        return first, torch.relu(y + x) * y\n"
        if mutate
        else "        return torch.relu(x + y) * x, torch.relu(y + x) * y\n"
    )
    (project / "model.py").write_text(
        "import torch\n"
        "class Block(torch.nn.Module):\n"
        "    def forward(self, x, y):\n" + body,
        encoding="utf-8",
    )
    output: Path = root / f"{backend}-{dispatch}-{mutate}-{instrument}"
    report: dict[str, Any] = compile_files(
        project,
        project_root=project,
        stage="optimize",
        entry="Block",
        inputs={"x": [3, 37], "y": [3, 37]},
        inference=True,
        semantics="algebraic",
        backend=backend,
        dispatch=dispatch,
        instrument_dispatch=instrument,
        emit_source=output,
    )["deployment"]
    installed: list[str] = [
        row["selected"] for row in report["decisions"] if row["rule"] == "gpu_fusion"
    ]
    assert installed == [f"{backend}.fuse"] * 2
    regions: list[dict[str, Any]] = report["device_regions"]
    assert len({key for region in regions for key in region["kernels"]}) == 1
    if dispatch != "static" and not mutate:
        (boundary,) = regions
        assert boundary["inputs"] == ["x", "y"]
        assert len(boundary["launches"]) == 2
    if dispatch != "adaptive":
        assert all(
            any(fold.startswith(key + ".tile=") for fold in region["folded"])
            for region in regions
            for key in region["launches"]
        )
    return output / "model.py"


@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_published_entry_owns_dispatch_and_only_live_helpers(
    tmp_path: Path, backend: Backend
) -> None:
    modes: tuple[Dispatch, ...] = ("static", "multiversion", "adaptive")
    for mode in modes:
        model: Path = _export(tmp_path, backend, mode)
        sidecar: Path = next(model.parent.glob("_proofline_gpu_*.py"))
        helper: str = sidecar.read_text(encoding="utf-8")
        # Both call sites use the same physical executable. A production
        # build contains neither the diagnostics API nor its hot-path work.
        assert helper.count("@triton.jit" if backend == "triton" else "__global__") == 1
        assert "proofline_dispatch_stats" not in helper
        assert "_record(" not in helper and "Counter" not in helper
        assert "class _Dispatch" not in helper
        assert "_linear_ready" not in helper
        if backend == "triton":
            assert "_cuda_run" not in helper
        else:
            assert "import triton" not in helper
        source: str = model.read_text(encoding="utf-8")
        if mode == "static":
            assert "_proofline_gpu.region_" not in source
            assert "torch.relu" not in source
            assert not any(
                isinstance(n, ast.Lambda) for n in ast.walk(ast.parse(source))
            )
            assert "_prepare_" not in helper and "_TensorGuards" not in helper
        else:
            assert source.count("_proofline_gpu.region_") == 1
    # A writable alias separates the two evaluations, even though the
    # launchers and their external arguments are structurally identical.
    split: str = _export(tmp_path, backend, mutate=True).read_text(encoding="utf-8")
    before, after = split.split("x.add_(0.25)")
    assert before.count("_proofline_gpu.region_") == 1
    assert after.count("_proofline_gpu.region_") == 1


def test_only_dominating_refinements_remove_region_checks(tmp_path: Path) -> None:
    project: Path = tmp_path / "source"
    project.mkdir()
    (project / "model.py").write_text(
        """import torch
class Block(torch.nn.Module):
    def forward(self, x):
        if x.ndim == 0:
            return torch.softmax(x.relu() * 2.0, dim=-1), x
        if x.ndim != 2:
            return x, x
        if x.is_cuda and x.is_contiguous() and x.dtype == torch.float32 and x.shape[-1] == 37:
            branch = torch.relu(x + 1.) * x
        else:
            branch = x
        return branch, torch.relu(x + 2.) * x
""",
        encoding="utf-8",
    )
    output: Path = tmp_path / "export"
    report: dict[str, Any] = compile_files(
        project,
        project_root=project,
        stage="optimize",
        entry="Block",
        inputs={"x": {"shape": [3, 37], "device": "cuda:0", "dtype": "float32"}},
        inference=True,
        semantics="numerical",
        backend="cuda",
        emit_source=output,
    )["deployment"]
    # Scalar softmax is a valid PyTorch expression, but this row kernel
    # would index shape[-1]. Only the two pointwise regions are applicable.
    guarded, joined = report["device_regions"]
    # The workload matches the true branch. Only the early return proves
    # something about every call that can reach the second expression.
    scoped: set[str] = {"x0.cuda", "x0.contiguous", "x0.dtype=fp32", "x0.width=37"}
    assert scoped <= set(guarded["folded"])
    assert scoped.isdisjoint(joined["folded"])
    assert "x0.rank=2" in guarded["folded"] and "x0.rank=2" in joined["folded"]
    sidecar: Path = next(output.glob("_proofline_gpu_*.py"))
    helper: str = sidecar.read_text(encoding="utf-8")
    assert helper.count("__global__") == 2
    module: ast.Module = ast.parse(helper)
    reads: dict[str, set[str]] = {
        fn.name: {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
        for fn in module.body
        if isinstance(fn, ast.FunctionDef)
    }
    queries: set[str] = {"dtype", "is_contiguous"}
    assert queries.isdisjoint(reads[guarded["entry"]])
    assert queries <= reads[joined["entry"]]


def test_static_and_dynamic_exports_follow_live_operands(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.3")
    models: dict[str, Path] = {
        "static": _export(tmp_path, "triton", "static"),
        "static_diagnostics": _export(tmp_path, "triton", "static", instrument=True),
        "shared": _export(tmp_path, "triton"),
        "mutating": _export(tmp_path, "triton", mutate=True),
        "adaptive": _export(tmp_path, "triton", "adaptive", instrument=True),
    }
    # Load all variants without the compiler. Compare both values and the
    # observable input mutation, including a return to the original shape.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
sys.modules["proofline"] = None
torch.manual_seed(7)
for case, path in zip(sys.argv[1::2], sys.argv[2::2], strict=True):
    module = runpy.run_path(path)
    runtime = module["_proofline_gpu"]
    layer = module["Block"]().eval()
    diagnostics = case in ("adaptive", "static_diagnostics")
    assert hasattr(runtime, "proofline_dispatch_stats") == diagnostics
    shapes = [(3, 37), (3, 37)] if case.startswith("static") else [(3, 37), (5, 53), (3, 37)]
    with torch.no_grad():
        for rows, cols in shapes:
            x = torch.randn(rows, cols)
            y = torch.randn(cols, rows).T if rows == 5 else torch.randn_like(x)
            first = torch.relu(x + y) * x
            updated = x + 0.25 if case == "mutating" else x.clone()
            second = torch.relu(y + updated) * y
            torch.testing.assert_close(layer(x, y), (first, second))
            torch.testing.assert_close(x, updated)
    if diagnostics:
        stats = runtime.proofline_dispatch_stats()
        assert len(stats) == 2, stats
        for row in stats.values():
            assert sum(row["counts"].values()) == len(shapes), stats
            assert all(p.startswith("triton_interpreter:") for p in row["counts"]), stats
            assert len(row["counts"]) == (2 if case == "adaptive" else 1), stats
    if case == "adaptive":
        x.requires_grad_()
        layer(x, y)[0].sum().backward()
        assert x.grad is not None
        assert all(r["last"] == "reference:grad" for r in runtime.proofline_dispatch_stats().values())
""",
            *(str(item) for pair in models.items() for item in pair),
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )


def test_warm_region_rebinds_every_input_after_alias_and_stride_changes(
    tmp_path: Path,
) -> None:
    torch: Any = pytest.importorskip("torch")
    if (
        not torch.cuda.is_available()
        or torch.version.hip
        or os.getenv("TRITON_INTERPRET") == "1"
    ):
        pytest.skip("direct NVIDIA GPU launch required")
    pytest.importorskip("triton", minversion="3.3")
    model: Path = _export(tmp_path, "triton", instrument=True)
    module: dict[str, Any] = runpy.run_path(str(model))
    layer: Any = module["Block"]().eval()
    runtime: Any = module["_proofline_gpu"]
    # Keep the first input stable. At warmup both operands are the same
    # object; then they partially overlap, then their layouts differ.
    with torch.inference_mode():
        storage: Any = torch.randn(3 * 37 + 1, device="cuda")
        x: Any = storage[:-1].view(3, 37)
        others: tuple[Any, ...] = (
            x,
            storage[1:].view_as(x),
            torch.randn(37, 3, device="cuda").T,
            x.clone(),
        )
        for y in others:
            expected: Any = torch.relu(x + y)
            torch.testing.assert_close(layer(x, y), (expected * x, expected * y))
        stats: dict[str, Any] = runtime.proofline_dispatch_stats()
        assert len(stats) == 2
        for row in stats.values():
            assert sum(row["counts"].values()) == len(others), stats
            assert all(p.startswith("triton:graph:") for p in row["counts"]), stats


@pytest.mark.parametrize("consumer", ["independent", "dependent"])
def test_region_fallback_precedes_every_launch(tmp_path: Path, consumer: str) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.3")
    project: Path = tmp_path / "source"
    project.mkdir()
    dependent: bool = consumer == "dependent"
    inputs: dict[str, list[int]] = {
        name: [3, 37] for name in ("xy" if dependent else "xyuv")
    }
    body: str = (
        "        t = torch.relu(x + y) * 2.0\n"
        "        return torch.softmax(t, dim=-1), torch.sigmoid(t - 1.0)\n"
        if dependent
        else "        return torch.relu(x + y) * x, torch.relu(u + v) * u\n"
    )
    source: Path = project / "model.py"
    source.write_text(
        "import torch\nclass Block(torch.nn.Module):\n"
        f"    def forward(self, {', '.join(inputs)}):\n" + body,
        encoding="utf-8",
    )
    output: Path = tmp_path / "export"
    report: dict[str, Any] = compile_files(
        project,
        project_root=project,
        stage="optimize",
        entry="Block",
        inputs=inputs,
        inference=True,
        semantics="numerical",
        backend="triton",
        profile={"choices": {"gpu_fanout": "triton.materialize"}}
        if dependent
        else None,
        instrument_dispatch=True,
        emit_source=output,
    )["deployment"]
    (region,) = report["device_regions"]
    assert len(region["launches"]) == (3 if dependent else 2)
    assert region["inputs"] == list(inputs)
    # The second kernel sees either an unexpected broadcast or an intermediate
    # with no reduction axis. A miss must precede even the first launch.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
reference = runpy.run_path(sys.argv[1])["Block"]().eval()
module = runpy.run_path(sys.argv[2])
runtime = module["_proofline_gpu"]
layer = module["Block"]().eval()
def unexpected(*args, **kwargs):
    raise AssertionError("a regional miss must precede every kernel launch")
names = ["_launch_" + key for key in sys.argv[4:]]
launches = {name: getattr(runtime, name) for name in names}
for name in launches:
    setattr(runtime, name, unexpected)
if sys.argv[3] == "dependent":
    args = torch.randn(()), torch.randn(())
else:
    args = (*torch.randn(3, 3, 37), torch.randn(1, 37))
with torch.no_grad():
    torch.testing.assert_close(layer(*args), reference(*args))
stats = runtime.proofline_dispatch_stats()
assert len(stats) == (3 if sys.argv[3] == "dependent" else 2), stats
assert all(row["last"].startswith("reference:") for row in stats.values()), stats
for name, launch in launches.items():
    setattr(runtime, name, launch)
with torch.no_grad():
    args = torch.randn(len(args), 3, 37).unbind()
    torch.testing.assert_close(layer(*args), reference(*args))
stats = runtime.proofline_dispatch_stats()
assert all(row["last"].startswith("triton_interpreter:") for row in stats.values()), stats
""",
            str(source),
            str(output / "model.py"),
            consumer,
            *sorted(set(region["kernels"])),
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
