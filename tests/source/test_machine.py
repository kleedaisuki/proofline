"""Replay machine-selected product orders in the exported user project."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

_SITE: str = "model.Project.forward:5"
_PROGRAM: str = """import torch
class Project(torch.nn.Module):
    def forward(self, x, a, b):
        return (x @ a) @ b
"""


def _compile(
    directory: Path,
    inputs: dict[str, list[int]] | None,
    *,
    source: str = _PROGRAM,
    **options: Any,
) -> tuple[dict[str, Any], Path]:
    root: Path = directory / "src"
    root.mkdir(parents=True)
    (root / "model.py").write_text(source, encoding="utf-8")
    output: Path = directory / "published"
    report: dict[str, Any] = compile_files(
        root,
        stage="optimize",
        entry="Project",
        inputs=inputs,
        backend="torch",
        semantics="algebraic",
        emit_source=output,
        **options,
    )
    function: dict[str, Any] = next(
        fn
        for fn in report["optimization"]["functions"]
        if fn["symbol"] == "model.Project.forward"
    )
    return function, output / "model.py"


def test_hardware_choice_can_do_more_arithmetic_and_measurements_can_reverse_it(
    tmp_path: Path,
) -> None:
    inputs: dict[str, list[int]] = {
        "x": [32, 4096],
        "a": [4096, 1024],
        "b": [1024, 32],
    }
    # A loose memory budget still optimizes latency. The source portfolio
    # must keep the machine's positive margin even when FLOPs increase.
    native, source = _compile(
        tmp_path / "modeled", inputs, gpu="h100", memory_budget="1GiB"
    )
    plan: dict[str, Any] = native["decisions"][0]
    original, _, tiled = plan["alternatives"]
    assert plan["selected"] == tiled["name"] == "tiled"
    assert tiled["cost"]["work"] > original["cost"]["work"]
    assert tiled["score_us"] < original["score_us"]
    assert "x @ (a @ b)" in source.read_text(encoding="utf-8")

    shape: str = _SITE + "@32,4096,1024,32"
    times: dict[str, dict[str, float]] = {
        _SITE: {"original": 15, "reassociate": 12},
        shape: {"original": 11, "reassociate": 13},
    }
    measured, source = _compile(
        tmp_path / "observed", inputs, gpu="h100", profile={"measurements": times}
    )
    decision: dict[str, Any] = measured["decisions"][0]
    assert decision["site"] == shape and decision["selected"] == "original"
    assert decision["alternatives"][-1]["measured_us"] == 13
    assert "(x @ a) @ b" in source.read_text(encoding="utf-8")

    forced, source = _compile(
        tmp_path / "candidate",
        inputs,
        gpu="h100",
        profile={"measurements": times, "choices": {_SITE: "reassociate"}},
    )
    assert forced["decisions"][0]["requested"]
    assert "x @ (a @ b)" in source.read_text(encoding="utf-8")

    _, source = _compile(
        tmp_path / "margin",
        inputs,
        gpu="h100",
        memory_budget="1GiB",
        profile={"minimum_gain": 0.8},
    )
    assert source.read_text(encoding="utf-8") == _PROGRAM


@pytest.mark.parametrize(
    ("x", "a", "b", "old_work", "new_work", "peak"),
    [
        ([2, 3, 7, 16], [16, 256], [256, 16], 688128, 152576, 1024),
        ([4, 256, 16], [4, 16, 256], [4, 256, 16], 16777216, 1048576, 4096),
        (
            [2, 1, 256, 16],
            [1, 3, 16, 256],
            [1, 3, 256, 16],
            25165824,
            1179648,
            3072,
        ),
    ],
)
def test_broadcast_costs_match_executed_contractions(
    tmp_path: Path,
    x: list[int],
    a: list[int],
    b: list[int],
    old_work: int,
    new_work: int,
    peak: int,
) -> None:
    torch: Any = pytest.importorskip("torch")
    function, source = _compile(tmp_path, {"x": x, "a": a, "b": b}, objective="memory")
    decision: dict[str, Any] = function["decisions"][0]
    before, after = decision["alternatives"]
    assert decision["selected"] == after["name"] == "work"
    assert before["cost"]["work"] == old_work
    assert after["cost"]["work"] == new_work
    assert after["peak_bytes"] == peak
    model: Any = runpy.run_path(str(source))["Project"]()
    rng: Any = torch.Generator().manual_seed(938)
    args: list[Any] = [
        torch.randn(*shape, generator=rng, requires_grad=True, dtype=torch.float64)
        for shape in (x, a, b)
    ]
    result: Any = model(*args)
    expected: Any = (args[0] @ args[1]) @ args[2]
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), args),
        torch.autograd.grad(expected.sum(), args),
    )


def test_intermediate_budget_selects_a_third_order(tmp_path: Path) -> None:
    dims: list[int] = [128, 8, 64, 2, 4, 128, 8]
    inputs: dict[str, list[int]] = {
        name: dims[i : i + 2] for i, name in enumerate("abcdef")
    }
    program: str = """import torch
class Project(torch.nn.Module):
    def forward(self, a, b, c, d, e, f):
        return a @ b @ c @ d @ e @ f
"""
    function, source = _compile(tmp_path, inputs, source=program, memory_budget=1200)
    decision: dict[str, Any] = function["decisions"][0]
    alternatives: dict[str, Any] = {
        row["name"]: row for row in decision["alternatives"] if row["pareto"]
    }
    assert sorted(
        (row["peak_bytes"], row["cost"]["work"]) for row in alternatives.values()
    ) == [(384, 27008), (1152, 24832), (1216, 18560), (2112, 16384)]
    selected: dict[str, Any] = alternatives[decision["selected"]]
    assert selected["feasible"] and selected["peak_bytes"] == 1152
    assert "return a @ b @ c" not in source.read_text(encoding="utf-8")

    # Time only the work optimum. A large budget should retain the faster
    # measured original rather than compare it with an unpriced tree.
    _, retained = _compile(
        tmp_path / "paired",
        inputs,
        source=program,
        memory_budget="1GiB",
        profile={"measurements": {decision["site"]: {"original": 10, "work": 14}}},
    )
    assert retained.read_text(encoding="utf-8") == program


@pytest.mark.parametrize(
    ("formula", "dims", "budget", "local", "joint", "workspace"),
    [
        (
            "a @ b @ c @ d @ e @ f",
            [128, 8, 64, 2, 4, 128, 8],
            1700,
            "frontier_2",
            "product_tree.frontier_1",
            1152,
        ),
        ("a @ b @ c", [2, 6, 24, 6], 672, "original", "product_tree.alternate", 144),
        (
            "step(a,b) @ c",
            [2, 6, 24, 6],
            672,
            "original",
            "product_tree.alternate",
            144,
        ),
    ],
)
def test_joint_budget_can_reopen_a_static_tree_after_a_weight_is_prepared(
    tmp_path: Path,
    formula: str,
    dims: list[int],
    budget: int,
    local: str,
    joint: str,
    workspace: int,
) -> None:
    torch: Any = pytest.importorskip("torch")
    names: str = "abcdef"[: len(dims) - 1]
    inputs: dict[str, list[int]] = {
        name: dims[i : i + 2] for i, name in enumerate(names)
    }
    inputs["z"] = [3, 8]
    program: str = f"""import torch
from torch import nn
def step(a, b):
    return a @ b
class Project(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(8, 8, bias=False)
        self.k = nn.Linear(8, 8, bias=False)
    def forward(self, {", ".join(names)}, z):
        return {formula}, torch.cat((self.q(z), self.k(z)), dim=-1)
"""
    root: Path = tmp_path / "input"
    root.mkdir()
    (root / "model.py").write_text(program, encoding="utf-8")
    output: Path = tmp_path / "output"
    report: dict[str, Any] = compile_files(
        root,
        stage="optimize",
        entry="Project",
        inputs=inputs,
        backend="torch",
        semantics="algebraic",
        frozen=True,
        emit_source=output,
        memory_budget=budget,
        profile={
            "measurements": {"pack_projections": {"original": 110, "packed_result": 1}}
        },
    )
    (ir,) = [
        fn
        for fn in report["optimization"]["functions"]
        if fn["symbol"].endswith(".forward")
    ]
    assert ir["decisions"][0]["selected"] == local
    plan: dict[str, Any] = report["deployment"]
    installed: dict[str, str] = {
        row["rule"]: row["selected"] for row in plan["decisions"]
    }
    assert installed["pack_projections"] == "packed_result"
    assert installed["reassociate"] == joint
    assert plan["memory"]["retained_bytes"] == 512
    assert plan["memory"]["workspace_bytes"] == workspace
    assert plan["memory"]["peak_bytes"] == 512 + workspace <= budget
    reference: Any = runpy.run_path(str(root / "model.py"))["Project"]().eval()
    optimized: Any = runpy.run_path(str(output / "model.py"))["Project"]().eval()
    optimized.load_state_dict(reference.state_dict())
    rng: Any = torch.Generator().manual_seed(411)
    tensors: list[Any] = [
        torch.randn(*shape, generator=rng) / shape[0] ** 0.5
        for shape in inputs.values()
    ]
    with torch.inference_mode():
        torch.testing.assert_close(optimized(*tensors), reference(*tensors))
    if "step(" in formula:
        _, unpressured = _compile(
            tmp_path / "loose", inputs, source=program, memory_budget="1GiB"
        )
        assert "step(a,b) @ c" in unpressured.read_text(encoding="utf-8")


def test_shape_only_dispatch_uses_paired_peaks_in_the_published_model(
    tmp_path: Path,
) -> None:
    torch: Any = pytest.importorskip("torch")
    profile: dict[str, Any] = {
        "measurements": {_SITE: {"original": 9, "reassociate": 13}},
        "peak_measurements": {
            _SITE: {"original": 128, "reassociate": 256},
            _SITE + "@16,8,64,8": {"original": 2048, "reassociate": 256},
            _SITE + "@4,16,8,64,8": {"original": 512, "reassociate": 128},
        },
    }
    _, source = _compile(
        tmp_path, None, gpu="h100", memory_budget="1KiB", profile=profile
    )
    layer: Any = runpy.run_path(str(source))["Project"]()
    rng: Any = torch.Generator().manual_seed(188)
    a: Any = torch.randn(8, 64, generator=rng)
    b: Any = torch.randn(64, 8, generator=rng)
    for rows in (16, 64, 16):
        x: Any = torch.randn(rows, 8, generator=rng)
        expected: Any = x @ (a @ b) if rows == 16 else (x @ a) @ b
        torch.testing.assert_close(layer(x, a, b), expected, atol=0, rtol=0)

    for batch in (2, 4):
        x = torch.randn(batch, 16, 8, generator=rng)
        a = torch.randn(batch, 8, 64, generator=rng)
        b = torch.randn(batch, 64, 8, generator=rng)
        expected = x @ (a @ b) if batch == 2 else (x @ a) @ b
        torch.testing.assert_close(layer(x, a, b), expected, atol=0, rtol=0)

    static, _ = _compile(
        tmp_path / "static",
        {"x": [4, 16, 8], "a": [4, 8, 64], "b": [4, 64, 8]},
        gpu="h100",
        memory_budget="1KiB",
        profile=profile,
    )
    decision: dict[str, Any] = static["decisions"][0]
    assert decision["site"] == _SITE + "@4,16,8,64,8"
    assert decision["selected"] == "original"


def test_unbound_products_share_the_machine_query_but_keep_their_own_profiles(
    tmp_path: Path,
) -> None:
    torch: Any = pytest.importorskip("torch")
    program: str = """import torch
class Project(torch.nn.Module):
    def forward(self, x, a, b, y, c, d):
        return (x @ a) @ b, y @ (c @ d)
"""
    _, shared = _compile(tmp_path / "shared", None, source=program, gpu="h100")
    assert shared.read_text(encoding="utf-8").count("def gemm(rows:") == 1
    _, specialized = _compile(
        tmp_path / "specialized",
        None,
        source=program,
        gpu="h100",
        profile={
            "measurements": {
                "model.Project.forward:8": {"original": 10, "reassociate": 12},
                "model.Project.forward:10": {"original": 20, "reassociate": 24},
            }
        },
    )
    layer: Any = runpy.run_path(str(specialized))["Project"]()
    rng: Any = torch.Generator().manual_seed(519)
    x: Any = torch.randn(32, 8, generator=rng)
    a: Any = torch.randn(8, 64, generator=rng)
    b: Any = torch.randn(64, 8, generator=rng)
    first, second = layer(x, a, b, x, a, b)
    torch.testing.assert_close(first, (x @ a) @ b, atol=0, rtol=0)
    torch.testing.assert_close(second, x @ (a @ b), atol=0, rtol=0)
    _, reference = _compile(
        tmp_path / "reference",
        None,
        source=program,
        gpu="h100",
        profile={
            "choices": {
                "model.Project.forward:8": "original",
                "model.Project.forward:10": "original",
            }
        },
    )
    assert reference.read_text(encoding="utf-8") == program
