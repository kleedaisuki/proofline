"""Exercise the native stage boundary through traces, configuration, and legacy APIs."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch
from proofline.latency_bounds import count_ops, no_fusion_min, theoretical_min
from proofline.meter import report_from_dag
from torch import nn

from proofline import (
    GPU,
    GPU_PRESETS,
    ComputeDAG,
    analyze,
    dag_from_torch_module,
    phase_report,
    trace_stages,
)
from proofline.config import use_config
from proofline.graph.trace import IncompleteTraceError, trace_result


class SharedWeights(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear: nn.Linear = nn.Linear(128, 128, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.linear(x))


def test_cache_working_set_and_scoped_overrides() -> None:
    # 32 KiB of hot weights, two reads, 512 bytes of I/O per stage.
    model: nn.Module = SharedWeights()
    gpu: GPU = replace(
        GPU_PRESETS["h100"],
        BW=1e9,
        l2_bw_gbs=10.0,
        sram_bytes=40 * 1024,
        tau_graph=0.0,
    )

    def measure() -> dict[str, Any]:
        return analyze(model, (1, 128), gpu, dtype="bf16")

    report: dict[str, Any] = measure()
    assert report["l2_recurrent_resident"]
    assert report["repeated_param_MB"] * 1e6 == pytest.approx(32768)
    assert report["T_stage_fwd_us"] == pytest.approx(66.56)
    assert report["T_stage_l2_recurrent_us"] == pytest.approx(33.28 + max(0.512, 3.328))
    with use_config({"defaults": {"stages": {"recurrent_l2_fraction": 0.8, "backward_traffic_ratio": 3.0}}}):
        limited: dict[str, Any] = measure()
        assert not limited["l2_recurrent_resident"]
        assert limited["T_stage_l2_recurrent_us"] == limited["T_stage_fwd_us"]
        assert limited["T_stage_train_us"] == pytest.approx(4 * report["T_stage_fwd_us"])
    assert measure()["l2_recurrent_resident"]


def test_custom_precision_reaches_legacy_and_native_interfaces() -> None:
    model: nn.Module = nn.Linear(128, 32, bias=False)
    shape: tuple[int, int] = (2, 128)
    gpu: GPU = replace(GPU_PRESETS["h100"], BW=1e9, tau_graph=0.0)
    fmt: dict[str, Any] = {
        "storage_bytes": 0.75,
        "activation_bytes": 2.0,
        "trace_dtype": "fp32",
        "packed": True,
    }
    expected: float = 128 * 32 * 0.75 + 2 * (128 + 32) * 2
    with use_config({"catalogs": {"formats": {"custom6": fmt}}}):
        report: dict[str, Any] = analyze(model, shape, gpu, dtype="custom6")
        assert report["ok"], report["error"]
        assert report["trace_dtype"] == "float32"
        assert report["dtype_key"] == "custom6"
        for key in ("Q_fused_MB", "Q_unfused_MB", "Q_min_io_MB"):
            assert report[key] * 1e6 == pytest.approx(expected)
        assert trace_stages(model, shape, dtype="custom6") == report["stages"]
        phase: dict[str, Any] = phase_report(model, shape, gpu=gpu, dtype="custom6")
        assert phase["unique_param_bytes"] == 128 * 32 * 0.75
        assert phase["理论最短_前向_秒"] == pytest.approx(expected / gpu.BW)
        assert theoretical_min(model, shape, phase="fwd", gpu=gpu, dtype="custom6")[0] == pytest.approx(
            expected / gpu.BW
        )


def test_phase_configuration_and_default_machine() -> None:
    model: nn.Module = nn.Linear(512, 512, bias=False)
    gpu: GPU = GPU_PRESETS["h100"]
    overrides: dict[str, Any] = {"analysis": {"gpu": "h100"}, "stages": {"backward_work_ratio": 3.0}}
    with use_config({"defaults": overrides}):
        assert no_fusion_min(10) == pytest.approx(10 * gpu.tau_graph)
        report: dict[str, Any] = phase_report(model, (1024, 512), 1e9, 1e12, dtype="bf16")
        assert report["理论最短_训练一步_秒"] == pytest.approx(4 * report["理论最短_前向_秒"])
        traced: dict[str, Any] = analyze(model, (1024, 512), replace(gpu, F=1e9), dtype="bf16")
        assert traced["T_stage_train_us"] == pytest.approx(4 * traced["T_stage_fwd_us"])


def test_partial_trace_exposes_only_diagnostics_to_phase_apis() -> None:
    class Aborted(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y: torch.Tensor = x.relu()
            if y.is_meta:
                raise RuntimeError("stage trace aborted")
            return y @ y.T

    model: nn.Module = Aborted()
    shape: tuple[int, int] = (8, 8)
    gpu: GPU = GPU_PRESETS["h100"]
    dag: ComputeDAG = dag_from_torch_module(model, shape, gpu=gpu)
    report: dict[str, Any] = report_from_dag(trace_result(dag), gpu)
    assert not report["ok"] and report["trace_status"] == "partial"
    assert report["n_ops"] == 1
    assert any("prefix" in note for note in report["runtime_caveats"])
    for api in (phase_report, trace_stages, count_ops, theoretical_min):
        with pytest.raises(IncompleteTraceError, match="stage trace aborted"):
            api(model, shape)


def test_reuse_trace_keeps_storage_format_and_snapshot() -> None:
    gpu: GPU = GPU_PRESETS["h100"]
    dag: ComputeDAG = dag_from_torch_module(SharedWeights(), (2, 128), gpu=gpu, dtype="w4a16")
    first: dict[str, Any] = report_from_dag(trace_result(dag), gpu)
    assert first["dtype_key"] == "w4a16"
    first["stages"].clear()
    first["rec"].clear()
    second: dict[str, Any] = report_from_dag(dag, gpu, dtype="fp16")
    assert second["stages"] and second["rec"]
    assert first["Q_MB"] < second["Q_MB"]
    with pytest.raises(ValueError, match="retrace"):
        report_from_dag(dag, gpu, dtype="fp32")
    dag.nodes.pop()
    with pytest.raises(ValueError, match="stale stage_summary"):
        report_from_dag(dag, gpu)
    dag.notes.clear()
    with pytest.raises(ValueError, match="missing stage_summary"):
        report_from_dag(dag, gpu)
