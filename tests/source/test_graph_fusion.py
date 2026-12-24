"""Exercise graph cuts, their storage lifetimes and their deployed programs."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.source import Objective, compile_files, from_ir, from_spec, from_trace


def _export(
    root: Path,
    body: str,
    shapes: dict[str, list[int]],
    label: str,
    *,
    profile: dict[str, Any] | None = None,
    objective: Objective = "latency",
    budget: int | None = None,
    instrument_dispatch: bool = False,
) -> dict[str, Any]:
    project: Path = root / "source"
    project.mkdir(exist_ok=True)
    (project / "model.py").write_text(
        "import torch\nclass Block(torch.nn.Module):\n"
        f"    def forward(self, {', '.join(shapes)}):\n{body}\n"
    )
    return compile_files(
        project,
        project_root=project,
        stage="optimize",
        entry="Block",
        inputs=shapes,
        inference=True,
        semantics="numerical",
        backend="triton",
        emit_source=root / label,
        profile=profile,
        objective=objective,
        memory_budget=budget,
        instrument_dispatch=instrument_dispatch,
    )["deployment"]


def _cut(report: dict[str, Any], rule: str) -> dict[str, Any]:
    return next(row for row in report["decisions"] if row["rule"] == rule)


def test_physical_cut_is_independent_of_frontend_and_python_locations() -> None:
    shape: list[int] = [32, 64]
    spec: dict[str, Any] = {
        "name": "branch",
        "inputs": {"x": shape, "y": shape},
        "nodes": [
            {"name": "s", "op": "add", "inputs": ["x", "y"]},
            {"name": "h", "op": "relu", "inputs": ["s"]},
            {"name": "a", "op": "softmax", "inputs": ["h"], "attributes": {"dim": -1}},
            {"name": "b", "op": "sigmoid", "inputs": ["h"]},
        ],
        "outputs": ["a", "b"],
    }
    trace: dict[str, Any] = {
        "name": "branch",
        "nodes": [
            {
                "id": 40,
                "name": "aten.add.Tensor",
                "attrs": {
                    "input_parents": [None, None],
                    "in_shapes": [shape, shape],
                    "out_shape": shape,
                },
            },
            {
                "id": 41,
                "name": "relu",
                "attrs": {"input_parents": [40], "out_shape": shape},
            },
            {
                "id": 42,
                "name": "softmax",
                "attrs": {"input_parents": [41], "out_shape": shape, "dim": -1},
            },
            {
                "id": 43,
                "name": "sigmoid",
                "attrs": {"input_parents": [41], "out_shape": shape},
            },
        ],
        "notes": {"output_node_ids": [42, 43]},
    }
    opts: dict[str, Any] = {
        "stage": "optimize",
        "semantics": "numerical",
        "objective": "memory",
    }
    for result in (
        from_spec(spec, **opts),
        from_trace(trace, **opts),
        from_ir(from_spec(spec), **opts),
    ):
        cuts: list[dict[str, Any]] = result["optimization"]["functions"][0][
            "gpu_choices"
        ]
        fanout: dict[str, Any] = next(
            cut for cut in cuts if cut["decision"]["selected"] == "recompute"
        )
        assert fanout["original"]["peak_bytes"] == 2 * 32 * 64 * 4
        winner: dict[str, Any] = fanout["alternatives"][-1]
        assert winner["cost"]["peak_bytes"] == 0
        assert winner["cost"]["work"] > fanout["original"]["work"]


@pytest.mark.parametrize(("name", "resident"), [("t", 3), ("h", 2)])
def test_python_local_ownership_changes_peak_but_not_ssa(
    tmp_path: Path, name: str, resident: int
) -> None:
    source: Path = tmp_path / "source" / "model.py"
    source.parent.mkdir()
    source.write_text(
        f"""import torch
class Block(torch.nn.Module):
    def forward(self, x, y):
        h = torch.relu(x + y)
        {name} = h * 2.0
        return torch.softmax({name}, dim=-1), torch.sigmoid({name} - 1.0)
"""
    )
    result: dict[str, Any] = compile_files(
        source,
        stage="optimize",
        entry="Block",
        inputs={"x": [256, 1024], "y": [256, 1024]},
        inference=True,
        semantics="numerical",
        backend="triton",
        objective="memory",
        project_root=source.parent,
        emit_source=tmp_path / "export",
    )
    function: dict[str, Any] = result["optimization"]["functions"][0]
    choice: dict[str, Any] = next(
        c
        for c in function["gpu_choices"]
        if any(alt["name"] == "recompute" for alt in c["alternatives"])
    )
    assert choice["original"]["peak_bytes"] == 2 << 20
    site: dict[str, Any] = _cut(result["deployment"], "gpu_fanout")
    assert site["alternatives"][0]["cost"]["peak_bytes"] == resident << 20
    assert site["selected"] == "triton.recompute"


def test_same_tile_cut_can_trade_latency_for_storage(tmp_path: Path) -> None:
    # Compare like-for-like: the library arm also includes the prefix launch.
    timings: dict[str, float] = {
        "original": 21.0,
        "triton.library_gemm": 14.0,
        "triton.materialize": 32.0,
        "triton.tile_recompute": 25.0,
    }

    def select(label: str, objective: Objective, budget: int | None) -> dict[str, Any]:
        deployed: dict[str, Any] = _export(
            tmp_path,
            "        h = torch.relu(x + y)\n        return h @ z",
            {"x": [256, 1024], "y": [256, 1024], "z": [1024, 64]},
            label,
            profile={"measurements": {"gpu_tile": timings}},
            objective=objective,
            budget=budget,
        )
        return _cut(deployed, "gpu_tile")

    latency: dict[str, Any] = select("fast", "latency", None)
    assert latency["selected"] == "triton.library_gemm"
    peak: dict[str, int] = {
        row["name"]: row["cost"]["peak_bytes"] for row in latency["alternatives"]
    }
    assert peak == {
        "original": 2 << 20,
        "triton.materialize": 1 << 20,
        "triton.library_gemm": 1 << 20,
        "triton.tile_recompute": 0,
    }
    assert select("small", "memory", None)["selected"] == "triton.tile_recompute"
    assert select("tight", "latency", 512 << 10)["selected"] == "triton.tile_recompute"
    assert select("fit", "latency", 1 << 20)["selected"] == "triton.library_gemm"


def test_published_branches_and_reassociated_epilogue_execute(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.3")
    for strategy in ("materialize", "library_consumers", "recompute"):
        report: dict[str, Any] = _export(
            tmp_path,
            """        h = torch.relu(
            x @ w + y  # only the pointwise prelude should be repeated
        )
        t = h * 2.0
        return torch.softmax(t, dim=-1), torch.sigmoid(t - 1.0)""",
            {"x": [5, 37], "y": [5, 37], "w": [37, 37]},
            strategy,
            profile={"choices": {"gpu_fanout": "triton." + strategy}},
            instrument_dispatch=True,
        )
        assert _cut(report, "gpu_fanout")["selected"] == "triton." + strategy
        emitted: str = (tmp_path / strategy / "model.py").read_text()
        assert emitted.count("x @ w") == 1
    chain: dict[str, Any] = _export(
        tmp_path,
        "        p = x @ y\n        return torch.relu(p @ z)",
        {"x": [65, 4], "y": [4, 256], "z": [256, 8]},
        "chain",
        instrument_dispatch=True,
    )
    tree: dict[str, Any] = _cut(chain, "gpu_product_tree")
    assert tree["selected"] == "triton.reassociate_fuse"
    # Both tensors in the unoptimized tree are live during its outer product.
    before, library, after = tree["alternatives"]
    assert before["cost"]["peak_bytes"] == 65 * (256 + 8) * 4
    assert library["name"] == "product_tree"
    assert library["cost"]["peak_bytes"] == (4 + 65) * 8 * 4
    assert after["cost"]["peak_bytes"] == 4 * 8 * 4
    _export(
        tmp_path,
        "        return torch.relu(torch.addmm(mat2=w, input=b, mat1=x))",
        {"x": [13, 17], "w": [17, 7], "b": [7]},
        "keyword",
        instrument_dispatch=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
from pathlib import Path
sys.modules["proofline"] = None
torch.set_num_threads(1)
for label, launches in (("materialize", 3), ("library_consumers", 2), ("recompute", 2), ("chain", 1), ("keyword", 1)):
    module = runpy.run_path(str(Path(sys.argv[1]) / label / "model.py"))
    layer = module["Block"]().eval()
    with torch.inference_mode():
        if label == "chain":
            x = torch.linspace(-1, 1, 65 * 4).view(65, 4)
            y = torch.linspace(-0.2, 0.2, 4 * 256).view(4, 256)
            z = torch.linspace(-0.3, 0.3, 256 * 8).view(256, 8)
            actual = layer(x, y, z)
            expected = torch.relu(x @ (y @ z))
        elif label == "keyword":
            x = torch.linspace(-1, 1, 13 * 17).view(13, 17)
            w = torch.linspace(-0.2, 0.2, 17 * 7).view(17, 7)
            b = torch.linspace(-0.5, 0.5, 7)
            actual = layer(x, w, b)
            expected = torch.relu(torch.addmm(b, x, w))
        else:
            x = torch.linspace(-1, 1, 5 * 37).view(5, 37)
            y = torch.full_like(x, 0.1)
            t = torch.relu(x + y) * 2.0
            actual = layer(x, y, torch.eye(37))
            expected = torch.softmax(t, dim=-1), torch.sigmoid(t - 1.0)
        torch.testing.assert_close(actual, expected)
        stats = module["_proofline_gpu"].proofline_dispatch_stats()
        assert len(stats) == launches
        assert all(row["last"].startswith("triton_interpreter:") for row in stats.values()), stats
""",
            str(tmp_path),
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )


def test_shared_product_prices_epilogue_on_every_edge(tmp_path: Path) -> None:
    model: Path = tmp_path / "source" / "network.py"
    model.parent.mkdir()
    model.write_text(
        """import torch
from torch import nn

class Block(nn.Module):
    def __init__(self, k, n):
        super().__init__()
        self.register_buffer("a", torch.empty(64, 64))
        self.w = nn.Parameter(torch.empty(k, n))

    def forward(self, x):
        return torch.relu(torch.mm(torch.mm(self.a, x), self.w))

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = Block(96, 16)
        self.down = Block(16, 8)

    def forward(self, x):
        return self.down(self.up(x))
""",
        encoding="utf-8",
    )
    # Two distinct input widths share one implementation. The result of
    # the reassociated GEMM is still a full tensor until ReLU consumes it.
    profile: dict[str, Any] = {
        "vendor": "nvidia",
        "measurements": {
            "gpu_product_tree": {
                "original": 40.0,
                "product_tree": 10.0,
                "triton.reassociate_fuse": 20.0,
            }
        },
    }
    for budget, expected in ((8192, "product_tree"), (4096, "triton.reassociate_fuse")):
        folder: Path = tmp_path / str(budget)
        doc: dict[str, Any] = compile_files(
            model,
            stage="optimize",
            entry="Model",
            inputs={"x": [64, 96]},
            semantics="numerical",
            inference=True,
            memory_budget=budget,
            profile=profile,
            emit_source=folder,
        )
        plan: dict[str, Any] = doc["deployment"]
        cut: dict[str, Any] = _cut(plan, "gpu_product_tree")
        assert cut["calls"] == 2 and cut["selected"] == expected
        assert [v["peak_bytes"] for v in cut["alternatives"]] == [28672, 8192, 4096]
        assert plan["memory"]["peak_bytes"] == budget
        assert bool(plan["companions"]) == (budget == 4096)
        assert not any(d["rule"] == "reassociate" for d in plan["decisions"])
    # The smaller measurement site remains independently addressable.
    # This control isolates arithmetic edits from whole-forward recording.
    pinned: dict[str, Any] = compile_files(
        model,
        stage="optimize",
        entry="Model",
        inputs={"x": [64, 96]},
        inference=True,
        cuda_graphs=False,
        semantics="numerical",
        profile={"vendor": "nvidia", "choices": {"reassociate": "original"}},
    )
    assert _cut(pinned["deployment"], "reassociate")["requested"]
    assert not pinned["deployment"]["changes"]
