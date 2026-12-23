"""One captured stage workload, multiple targets and diagnostic-only prefixes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from proofline import GPU, GPU_PRESETS, compare_models, trace_torch_module
from proofline.graph.analytical import dag_from_op
from proofline.graph.bounds import CompiledDAG, compile_dag
from proofline.graph.ir import ComputeDAG
from proofline.graph.meter import report_from_dag, reports_from_dag
from proofline.graph.trace import PartialTrace, TraceResult


class _Branch(torch.nn.Module):
    calls: int = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        type(self).calls += 1
        value: torch.Tensor = x + 1
        if value.sum().item() > 0:
            raise RuntimeError("unsupported hot branch")
        return value


def test_replay_preserves_trace_identity_and_report_independence() -> None:
    device: GPU = GPU_PRESETS["h100"]
    targets: list[GPU] = [device, replace(device, BW=device.BW * 0.125), device]
    model: torch.nn.Module = torch.nn.Linear(1024, 1024, bias=False)
    captured: TraceResult = trace_torch_module(model, (8, 1024), dtype="w4a16")
    reports: list[dict[str, Any]] = reports_from_dag(captured, targets)
    assert reports == [report_from_dag(captured, gpu) for gpu in targets]
    assert reports[1]["T_memory_us"] == pytest.approx(reports[0]["T_memory_us"] * 8)
    reports[0]["stages"].clear()
    reports[0]["rec"].clear()
    assert reports[2]["stages"] and reports[2]["rec"]
    assert reports_from_dag(captured, []) == []


def test_prefix_is_diagnostic_and_never_outranks_a_complete_trace() -> None:
    device: GPU = GPU_PRESETS["h100"]
    captured: TraceResult = trace_torch_module(_Branch(), (8, 32))
    assert isinstance(captured, PartialTrace)
    calls: int = _Branch.calls
    reports: list[dict[str, Any]] = reports_from_dag(
        captured, [device, GPU_PRESETS["h200"]]
    )
    assert _Branch.calls == calls
    assert all(
        not row["ok"] and "unsupported hot branch" in row["error"] for row in reports
    )
    models: dict[str, torch.nn.Module] = {
        "prefix": _Branch(),
        "first": torch.nn.Linear(32, 128),
        "second": torch.nn.Linear(32, 128),
    }
    for metric, field in (
        ("stage_fwd", "T_stage_fwd_us"),
        ("stage_train", "T_stage_train_us"),
        ("abs_floor", "T_abs_floor_fwd_us"),
        ("eager", "T_eager_us"),
    ):
        rows: list[dict[str, Any]] = compare_models(models, (8, 32), device, use=metric)
        assert [row["name"] for row in rows] == ["first", "second", "prefix"]
        assert [row["vs_best"] for row in rows] == [1, 1, None]
        assert all(row[field] == row["sort_val"] for row in rows)
    assert compare_models({}, (8, 32), device) == []


@pytest.mark.parametrize("dtype", ["fp32", "FP32", "torch.float32"])
def test_profile_uses_the_captured_format_alias(dtype: str) -> None:
    device: GPU = GPU_PRESETS["h100"]
    dag: ComputeDAG = dag_from_op("gemm", M=256, K=256, N=256)
    dag.dtype = dtype
    plan: CompiledDAG = compile_dag(dag)
    assert plan.estimate(device, "forward").compute_seconds == pytest.approx(
        2 * 256**3 / device.peak_flops(dtype)
    )


def test_command_advice_uses_the_same_capture_as_its_baseline(tmp_path: Path) -> None:
    from proofline.commands.application import CheckRequest, CheckResult, check

    # A user factory may perform observable work on every call. Capture the
    # baseline and the separate canonical scenario, not a second raw baseline.
    calls: Path = tmp_path / "calls"
    source: Path = tmp_path / "workload.py"
    source.write_text(
        "from pathlib import Path\n"
        "import torch\n"
        "class Block(torch.nn.Module):\n"
        "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
        "        with Path(__file__).with_name('calls').open('a') as log:\n"
        "            log.write('x')\n"
        "        return torch.relu(x + 1) * x\n"
    )
    result: CheckResult = check(
        CheckRequest(
            f"{source}:Block", "h100", "fp32", "1,256", 1, 1, "bf16", advise=True
        )
    )
    assert result.report["ok"] and result.advice is not None
    assert result.advice["T_current_us"] == round(result.report["T_eager_us"], 3)
    assert calls.read_text() == "xx"
