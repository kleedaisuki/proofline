"""Consumer journeys for captured and published source plans."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from examples.source_export import DynamicProjection
from proofline import compile as compile_model
from proofline.config import use_config
from proofline.export import export_source
from proofline.export.api import SourceExport, SourcePlan, plan_source


def test_reuse_plan_with_separate_live_state_and_persistent_evidence(
    tmp_path: Path,
) -> None:
    model: DynamicProjection = DynamicProjection()
    profile: dict[str, Any] = {"reuse": 1000, "hot_threshold": 2}
    with use_config(
        {"defaults": {"compile": {"backend": "triton", "specialize": "hybrid"}}}
    ):
        plan: SourcePlan = plan_source(
            model,
            (256, 16),
            gpu="h100",
            dtype="fp32",
            semantics="algebraic",
            profile=profile,
        )
    profile["reuse"] = 1
    explanation: dict[str, Any] = plan.explain()
    assert explanation["resource_revision"]
    assert explanation["profile"]["reuse"] == 1000
    assert explanation["backend"] == "triton"
    edited: dict[str, Any] = {
        d["kind"]: d for d in explanation["decisions"] if d["status"] == "applied"
    }
    assert {"matrix_chain", "triton_pointwise"} <= edited.keys()
    assert edited["matrix_chain"]["costs"]["flops_after"] == 262144
    site: str = edited["triton_pointwise"]["site"]
    explanation["decisions"].clear()
    result: SourceExport = plan.export(
        tmp_path / "output", patch=tmp_path / "change.patch"
    )
    assert result.manifest["plan_id"] == plan.plan_id
    assert result.manifest["decisions"] == plan.explain()["decisions"]
    assert result.manifest == json.loads(
        (tmp_path / "output" / "optimization.json").read_bytes()
    )

    compiled = plan.compile()
    assert compiled.up is model.up and compiled.down is model.down
    for value in (torch.ones(256, 16), -torch.ones(256, 16), torch.ones(3, 32)[:, ::2]):
        torch.testing.assert_close(compiled(value), model(value), atol=1e-4, rtol=1e-4)
    stats: dict[str, Any] = compiled.forward.proofline_dispatch_stats()
    assert sum(stats[site]["counts"].values()) == 2


def test_multifile_named_inputs_and_revision_binding(tmp_path: Path) -> None:
    project: Path = tmp_path / "my_layers"
    project.mkdir()
    (project / "__init__.py").write_bytes(b"")
    block: Path = project / "block.py"
    block.write_text(
        Path(__file__).parents[2].joinpath("examples/source_export.py").read_text()
    )
    main: Path = project / "network.py"
    main.write_text(
        """from torch import nn
from .block import DynamicProjection

class Network(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layer = DynamicProjection(width)

    def forward(self, y, x):
        return self.layer(x) + y
""",
    )
    plan: SourcePlan = plan_source(
        f"{main}:Network(16)",
        "x=256,16;y=16",
        dtype="fp32",
        semantics="algebraic",
    )
    assert any(
        row["status"] == "applied" and row["source"] == "my_layers/block.py"
        for row in plan.explain()["decisions"]
    )
    network = plan.compile()
    assert network.layer.up.device.type == "cpu"
    assert network(y=torch.zeros(16), x=torch.ones(8, 16)).shape == (8, 16)
    plan.export(tmp_path / "portable")
    block.write_text(block.read_text() + "\n# another revision\n")
    with pytest.raises(ValueError, match="Source changed"):
        plan.export(patch=tmp_path / "changed.patch")
    assert not (tmp_path / "changed.patch").exists()


def test_explicit_target_resolution_and_live_compile(tmp_path: Path) -> None:
    model: DynamicProjection = DynamicProjection()
    candidate = compile_model(model, (256, 16), target="h100", semantics="algebraic")
    assert candidate is not model
    assert list(candidate.state_dict()) == list(model.state_dict())
    with pytest.raises(ValueError, match="Factory .*missing"):
        export_source("examples.source_export:missing", output=tmp_path / "bad")


def test_live_dispatch_uses_concrete_precision_unless_configured() -> None:
    model: DynamicProjection = DynamicProjection().half()
    plan: SourcePlan = plan_source(model, (256, 16))
    assert plan.explain()["dtype"] == "fp16"
    sample: torch.Tensor = torch.ones(8, 16, dtype=torch.float32)
    assert plan_source(model, sample).explain()["dtype"] == "fp32"
    with use_config({"defaults": {"analysis": {"dtype": "bf16"}}}):
        assert plan_source(model, sample).explain()["dtype"] == "bf16"
        assert plan_source(model, sample, dtype="fp32").explain()["dtype"] == "fp32"


def test_torch_builtin_is_a_dependency_not_a_project_copy(tmp_path: Path) -> None:
    result: SourceExport = export_source(
        "torch.nn:Linear(4, 8)", (2, 4), output=tmp_path / "linear", dtype="fp32"
    )
    assert result.manifest["dependencies"] == ["torch"]
    assert result.manifest["framework_import"] == "torch.nn"
    assert (tmp_path / "linear/model.py").read_text() == "from torch.nn import Linear\n"
    assert not (tmp_path / "linear/torch").exists()
