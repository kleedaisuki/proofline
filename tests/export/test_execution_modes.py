"""A tensor op can be observable even for an ordinary, dense Tensor instance."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from torch import nn
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from examples.source_export import TrainingStack
from proofline import SourcePlan, plan_source


class _Observe(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []
        self.sines: int = 0

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        self.calls.append(str(func))
        value: Any = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.sin.default:
            self.sines += 1
            return value + self.sines
        return value


class _Properties(TorchFunctionMode):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def __torch_function__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        self.calls.append(func.__name__)
        return func(*args, **(kwargs or {}))


class _Pair(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Parameter(torch.randn(4, 64))
        self.b = nn.Parameter(torch.randn(64, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            return torch.sin(x) + torch.sin(x)
        return (x @ self.a) @ self.b


def _observe(
    model: nn.Module, sample: torch.Tensor
) -> tuple[torch.Tensor, list[str], list[str]]:
    mode: _Observe = _Observe()
    properties: _Properties = _Properties()
    with properties, mode:
        value: torch.Tensor = model(sample)
    return value, properties.calls, mode.calls


@pytest.mark.parametrize("semantics", ["exact", "algebraic"])
def test_mode_overrides_survive_live_and_exported_rewrites(
    tmp_path: Path, semantics: str
) -> None:
    model: nn.Module = _Pair()
    plan: SourcePlan = plan_source(model, (64, 4), semantics=semantics)
    applied: set[str] = {
        row["kind"] for row in plan.explain()["decisions"] if row["status"] == "applied"
    }
    assert applied == ({"cse"} if semantics == "exact" else {"cse", "matrix_chain"})
    folder: Path = tmp_path / "edited"
    plan.export(folder)
    spec = importlib.util.spec_from_file_location("edited_model", folder / "model.py")
    assert spec and spec.loader
    artifact: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(artifact)
    emitted: nn.Module = artifact._Pair()
    emitted.load_state_dict(model.state_dict(), strict=True)
    for candidate in (plan.compile(), emitted):
        for x in (torch.ones(4), torch.randn(64, 4)):
            expected, properties, calls = _observe(model, x)
            actual, observed_properties, observed_calls = _observe(candidate, x)
            assert calls == observed_calls
            assert observed_properties == properties
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        observer: _Properties = _Properties()
        scalar: torch.Tensor = torch.ones(4)
        with observer:
            candidate(scalar)
        baseline: _Properties = _Properties()
        with baseline:
            model(scalar)
        assert observer.calls == baseline.calls
        # Dispatch mode alone must preserve both calls and the changing values.
        mode: _Observe = _Observe()
        with mode:
            result: torch.Tensor = candidate(torch.ones(4))
        assert mode.sines == 2
        torch.testing.assert_close(result, torch.ones(4).sin() * 2 + 3)


def test_checkpoint_retains_original_op_trace_under_dispatch() -> None:
    model: nn.Module = TrainingStack(depth=2)
    sample: torch.Tensor = torch.ones(64, 32)
    plan: SourcePlan = plan_source(model, sample, mode="training", objective="memory")
    assert plan.explain()["decisions"][0]["status"] == "applied"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        expected, properties, calls = _observe(model, sample)
        torch.manual_seed(7)
        actual, observed_properties, observed_calls = _observe(plan.compile(), sample)
    assert observed_properties == properties and observed_calls == calls
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
