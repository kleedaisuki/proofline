"""Replay exported model source directly, including both sides of a branch."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from proofline.compiler.specialization import Lowered, lower_regions

_DYNAMIC: str = '''"""The user's public module."""
from __future__ import annotations

import torch

class Dynamic(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.sum().item() > 0:
            return torch.relu(x + 1.0) * x
        return x.sin()
'''


def _program(**settings: Any) -> Lowered:
    options: dict[str, Any] = {
        "target": "h100",
        "backend": "auto",
        "specialize": "hybrid",
        "dynamic": True,
        "mode": "inference",
        "semantics": "exact",
    }
    options.update(settings)
    return lower_regions(_DYNAMIC, "Dynamic", None, (torch.ones(2, 128),), **options)


def _write(directory: Path, program: Lowered) -> str:
    directory.mkdir(exist_ok=True)
    (directory / "model.py").write_text(program.source, encoding="utf-8")
    ((filename, source),) = program.helpers.items()
    (directory / filename).write_text(source, encoding="utf-8")
    return Path(filename).stem


def _module(directory: Path, program: Lowered) -> tuple[ModuleType, ModuleType]:
    name: str = _write(directory, program)
    spec = importlib.util.spec_from_file_location("model", directory / "model.py")
    assert spec and spec.loader
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, getattr(module, name)


@pytest.mark.parametrize("backend", ["triton", "cuda", "auto"])
def test_edited_model_replays_alternating_paths_and_backward(
    tmp_path: Path, backend: str
) -> None:
    program: Lowered = _program(backend=backend)
    assert program.source.count("x.sum().item()") == 1
    assert [row["status"] for row in program.decisions] == ["applied", "skipped"]
    module, helper = _module(tmp_path, program)
    assert module.__doc__ == "The user's public module."
    model: torch.nn.Module = module.Dynamic()
    for sign in [1.0, -1.0, 1.0]:
        x: torch.Tensor = torch.full((2, 128), sign, requires_grad=True)
        actual: torch.Tensor = model(x)
        reference: torch.Tensor = x * torch.relu(x + 1.0) if sign > 0 else x.sin()
        torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(
            *[torch.autograd.grad(output.sum(), x)[0] for output in (actual, reference)]
        )
    (counts,) = helper.proofline_dispatch_stats().values()
    assert sum(counts["counts"].values()) == 2
    assert counts["last"].startswith("reference:")
    helper.reset_proofline_dispatch_stats()
    assert all(not row["counts"] for row in helper.proofline_dispatch_stats().values())


def test_native_portfolio_decision_reaches_exported_guards(tmp_path: Path) -> None:
    costs: list[dict[str, Any]] = [
        {"shape": [2, 128], "weight": 4, "reference_us": 8, "kernel_us": 2},
        {"shape": [2, 512], "weight": 1, "reference_us": 3, "kernel_us": 4},
    ]
    profile: dict[str, Any] = {
        "shapes": costs,
        "dispatch_us": 0.1,
        "setup_us": 1,
        "reuse": 10,
        "max_variants": 2,
        "hot_threshold": 2,
    }
    program: Lowered = _program(profile=profile)
    row: dict[str, Any] = program.decisions[0]
    assert row["estimated_reference_us"] == pytest.approx(7)
    assert row["estimated_dispatch_total_us"] == pytest.approx(2.4)
    _, helper = _module(tmp_path, program)
    site: Any = getattr(helper, "dispatch_" + row["site"])
    assert site._choose((2, 128), 256)[0] == "static"
    assert site._choose((2, 512), 1024) == ("excluded", None)
    assert site._choose((2, 129), 258) == ("cold", None)
    assert site._choose((2, 129), 258) == ("admit", (512, 4))
    assert site._choose((2, 129), 258) == ("hot", (512, 4))
    assert site._choose((2, 130), 260) == ("capacity", None)
    omitted: Lowered = _program(profile={**profile, "dispatch_us": 5})
    assert omitted.source == _DYNAMIC and not omitted.helpers
    assert "reference preferred" in omitted.decisions[0]["reason"]


def test_shape_static_portfolio_and_per_site_profiles(tmp_path: Path) -> None:
    first: dict[str, Any] = _program().decisions[0]
    site_id: str = f"{first['line']}:{first['column']}"
    settings: dict[str, Any] = {"sites": {site_id: {"shapes": [{"shape": [8, 63]}]}}}
    program: Lowered = _program(profile=settings, dynamic=False, specialize="aot")
    _, helper = _module(tmp_path, program)
    site: Any = getattr(helper, "dispatch_" + first["site"])
    assert site._choose((8, 63), 504) == ("static", (512, 4))
    assert site._choose((2, 128), 256) == ("shape", None)


def test_emitted_runtime_drives_cpu_triton_interpreter(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.3")
    script: Path = tmp_path / "run.py"
    modules: list[str] = [
        "import torch, sys, importlib",
        "sys.modules['proofline'] = None",
    ]
    for mode in ("jit", "aot", "hybrid"):
        program: Lowered = _program(specialize=mode, profile={"hot_threshold": 2})
        module: str = _write(tmp_path / mode, program)
        modules.extend(
            [
                f"mod = importlib.import_module('{mode}.model')",
                f"helper = mod.{module}",
                "model = mod.Dynamic()",
                "def run(x):",
                "    torch.testing.assert_close(model(x), torch.relu(x + 1.) * x)",
                "    return next(iter(helper.proofline_dispatch_stats().values()))['last']",
                "torch.testing.assert_close(model(-torch.ones(2,128)), (-torch.ones(2,128)).sin())",
                "assert next(iter(helper.proofline_dispatch_stats().values()))['last'] is None",
                "x = torch.ones(2, 128)",
                "assert run(x.requires_grad_()) == 'reference:grad'",
                "assert run(torch.ones(4, 128)[::2]) == 'reference:layout'",
                "assert run(torch.ones(2,128,dtype=torch.float64)) == 'reference:interpreter_domain'",
                "x = x.detach()",
            ]
        )
        if mode == "jit":
            modules += [
                "assert run(x) == 'reference:cold'",
                "assert run(x).startswith('triton_interpreter:admit:')",
                "assert run(x).startswith('triton_interpreter:hot:')",
            ]
        else:
            modules += ["assert run(x).startswith('triton_interpreter:static:')"]
        modules += ["x = torch.ones(17, 137)"]
        if mode == "aot":
            modules += ["assert run(x).startswith('triton_interpreter:bucket:')"]
        else:
            modules += [
                "assert run(x) == 'reference:cold'",
                "assert run(x).startswith('triton_interpreter:admit:')",
            ]
    script.write_text("\n".join(modules), encoding="utf-8")
    subprocess.run(
        [sys.executable, str(script)],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
    )
