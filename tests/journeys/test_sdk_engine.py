"""Follow one model and one configuration across the public product boundaries."""

from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import proofline as pl


def test_installed_native_catalog_matches_host_profiles() -> None:
    from proofline._native import profile

    with pl.use_config(pl.load_config(discover=False)):
        assert set(profile.builtin_targets()) == set(pl.GPU_PRESETS)
        for key in pl.GPU_PRESETS:
            assert (
                profile.builtin_target(key).revision()
                == pl.GPU_PRESETS[key].resource_profile().revision()
            )
        # Pricing is an offer, not an attribute of the physical target.
        original: str = pl.Engine("h100").native.target.revision()
        with pl.use_config({"catalogs": {"devices": {"h100": {"hourly_usd": 99.0}}}}):
            assert pl.Engine("h100").native.target.revision() == original


def test_study_preserves_policy_provenance_across_target_changes(
    tmp_path: Path,
) -> None:
    import torch

    from examples.source_export import DynamicProjection

    model: DynamicProjection = DynamicProjection().eval()
    with pl.use_config(
        {
            "defaults": {"trace": {"scalar_default": -1}},
            "catalogs": {"devices": {"h100": {"BW": 2e12}}},
        }
    ):
        study: pl.Engine = pl.Engine("h100")
    with pl.use_config({"defaults": {"trace": {"scalar_default": 1}}}):
        program: pl.CapturedProgram = study.capture(model, (256, 16))
        assert program.engine.dtype == "fp32"
        assert program.analyze()["trace_assumptions"] == {"scalar_default": -1}
        assert program.engine.native.target.bandwidth() == 2e12
        assert program.region.assumptions == ["scalar_default=-1"]
        assert program.estimate().estimate.work == 4096 + 4194304
        results: list[dict[str, Any]] = program.sweep(["h100", "h200", "h100"])
        assert results[0] == results[2] == program.analyze()
        assert results[0]["device"] != results[1]["device"]
        edits: pl.SourcePlan = program.optimize(backend="triton", semantics="algebraic")
    assert edits.explain()["dtype"] == "fp32"
    optimized: torch.nn.Module = edits.compile()
    assert optimized.up is model.up
    with torch.no_grad():
        for rows, sign in ((256, 1.0), (256, -1.0), (3, -1.0), (1, 1.0)):
            x: torch.Tensor = torch.full((rows, 16), sign)
            torch.testing.assert_close(model(x), optimized(x), rtol=1e-4, atol=1e-4)
    export: pl.SourceExport = edits.export(
        tmp_path / "project", patch=tmp_path / "project.patch"
    )
    assert export.manifest["plan_id"] == edits.plan_id
    assert export.patch and export.patch.stat().st_size > 0


def test_native_plan_keeps_a_portable_path_and_tariffs_separate() -> None:
    from examples.source_export import DynamicProjection

    model: DynamicProjection = DynamicProjection().eval()
    for target in ("mi300x", "v100"):
        plan: pl.SourcePlan = pl.plan_source(
            model, (32, 16), gpu=target, dtype="bf16", backend="cuda"
        )
        decisions: list[dict[str, Any]] = plan.explain()["decisions"]
        skipped: list[dict[str, Any]] = [
            row for row in decisions if row["kind"] == "cuda_pointwise"
        ]
        assert skipped and skipped[0]["status"] == "skipped"
    fleet: pl.Engine = pl.Engine("8xh200")
    assert fleet.fit("deepseek-v3", quant="fp8", compare=["8xh200", "8xb200"]).slo[
        "fits_vram"
    ]
    with pytest.raises(ValueError, match="one target"):
        _ = fleet.device


def test_study_pins_the_device_file_before_precision_inference(tmp_path: Path) -> None:
    from examples.source_export import DynamicProjection

    profiles: Path = Path(__file__).resolve().parents[2] / "profiles"
    initial: bytes = (profiles / "apple-m3.json").read_bytes()
    profile: Path = tmp_path / "device.json"
    profile.write_bytes(initial)
    study: pl.Engine = pl.Engine(str(profile))
    profile.write_bytes((profiles / "apple-m4-pro.json").read_bytes())

    program: pl.CapturedProgram = study.capture(DynamicProjection().eval(), (256, 16))
    changed: pl.SourcePlan = program.optimize(target=str(profile))
    profile.unlink()
    captured: dict[str, Any] = program.optimize(backend="triton").explain()
    revision: str = program.analyze()["target_revision"]
    assert revision == study.native.target.revision() == captured["resource_revision"]
    assert captured["profile_sha256"] == hashlib.sha256(initial).hexdigest()
    assert captured["gpu"] == "device.json"
    assert changed.explain()["resource_revision"] != revision
    assert program.sweep([str(profile)])[0]["target_revision"] == revision


def test_typed_recipe_binds_one_invocation_for_costs_and_source() -> None:
    from examples.source_export import DynamicProjection

    signature: str = "x=256,16:float32"
    recipe: dict[str, str] = {
        "target": "examples/source_export.py:DynamicProjection",
        "input": signature,
    }
    with pl.use_config({"catalogs": {"targets": {"projection": recipe}}}):
        study: pl.Engine = pl.Engine("h100")
    program: pl.CapturedProgram = study.capture("@projection")
    assert program.engine.dtype == "fp32"
    assert program.analyze() == study.analyze(DynamicProjection().eval(), signature)
    plan: pl.SourcePlan = program.optimize(backend="triton")
    assert plan.explain()["inputs"] == [
        {"name": "x", "shape": [256, 16], "dtype": "float32"}
    ]


def test_generated_graph_remains_analyzable_without_a_source_file() -> None:
    import torch

    model: torch.fx.GraphModule = torch.fx.symbolic_trace(torch.nn.Linear(8, 4))
    captured: pl.CapturedProgram = pl.capture(model, (16, 8), target="h100")
    assert not captured.has_source
    assert captured.estimate().estimate.work >= 16 * 8 * 4 * 2
    assert captured.sweep(["h100", "h200"])[0] == captured.analyze()
    with pytest.raises(ValueError, match="plan_fx_rewrites"):
        captured.optimize()


def test_live_capture_rejects_source_drift_in_local_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    package: Path = tmp_path / "pinned_layers"
    package.mkdir()
    (package / "__init__.py").write_text(
        "import torch\nfrom .block import Block\n"
        "class Main(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.child = Block()\n"
        "    def forward(self, x):\n"
        "        return self.child(x)\n"
    )
    child: Path = package / "block.py"
    original: str = (
        "import torch\nclass Block(torch.nn.Module):\n"
        "    def forward(self, x):\n"
        "        return torch.relu(x + 1.) * x\n"
    )
    child.write_text(original)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        module: ModuleType = importlib.import_module("pinned_layers")
        model: torch.nn.Module = module.Main()
        program: pl.CapturedProgram = pl.capture(model, (4, 2), target="h100")
        plan: pl.SourcePlan = program.optimize(backend="triton", semantics="algebraic")
        assert "pinned_layers/block.py" in plan.explain()["captured_revisions"]
        child.write_text(original.replace("+ 1.", "+ 100."))
        with pytest.raises(ValueError, match=r"Source changed.*block.py"):
            program.optimize(backend="triton", semantics="algebraic")
        with pytest.raises(ValueError, match=r"Source changed.*block.py"):
            plan.export(tmp_path / "changed")
        x: torch.Tensor = torch.ones(4, 2)
        torch.testing.assert_close(plan.compile()(x), model(x))
    finally:
        sys.modules.pop("pinned_layers.block", None)
        sys.modules.pop("pinned_layers", None)
