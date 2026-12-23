"""Published Python and CLI workflows across the native kernel migration.

Reference: 29fd769, 2026-12-22, CPython 3.13.5, PyTorch 2.16.0+cpu.
Values are model outputs, not GPU benchmarks. These tests run unchanged on the
reference checkout. Freeze user decisions and units rather than entire reports.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import proofline as pl


def test_legacy_python_trace_and_cost() -> None:
    from proofline.devices import GPU, GPU_PRESETS
    from proofline.meter import analyze

    from examples.quickstart_models import transformer_block

    assert pl.GPU is GPU and pl.analyze is analyze
    gpu: GPU = GPU_PRESETS["rtx5090_measured"]
    report: dict[str, Any] = analyze(
        transformer_block(), (1, 256, 512), gpu, dtype="bf16"
    )
    assert report["ok"], report["error"]
    assert report["W_GFLOP"] == pytest.approx(1.683494912)
    assert report["binding"] == "compute"
    assert report["T_abs_floor_fwd_us"] == pytest.approx(8.60242673479816)
    assert report["T_stage_fwd_us"] == pytest.approx(11.275560715380685)
    assert report["T_stage_train_us"] > report["T_stage_fwd_us"]


def test_gemm_solver_and_analytical_dag() -> None:
    from proofline.autodiff_bounds import dag_from_op, evaluate_dag_bounds
    from proofline.schedule_solver import solve_gemm_schedule

    gpu: pl.GPU = pl.GPU_PRESETS["h100"]
    dag: pl.ComputeDAG = dag_from_op(
        "gemm", gpu, B=2, M=320, N=1536, K=640, input_requires_grad=True
    )
    forward: dict[str, Any] = evaluate_dag_bounds(dag, gpu, phase="forward")
    training: dict[str, Any] = evaluate_dag_bounds(dag, gpu, phase="train_store")
    assert forward["W_tot_GFLOP"] == pytest.approx(2 * 2 * 320 * 1536 * 640 / 1e9)
    assert training["W_tot_GFLOP"] == pytest.approx(3 * forward["W_tot_GFLOP"])
    assert forward["binding"] == "memory"
    assert training["binding"] == "compute"
    assert forward["T_abs_floor_us"] == pytest.approx(1.4183164179104477)
    assert training["T_abs_floor_us"] == pytest.approx(3.815315949060037)

    schedule: dict[str, Any] = solve_gemm_schedule(4096, 11008, 4096, device=gpu)
    plan: dict[str, Any] = schedule["best_schedule"]
    assert schedule["n_feasible"] == 787
    assert plan["schedule_kind"] == "stream_k_persistent"
    assert (plan["BLOCK_M"], plan["BLOCK_N"], plan["BLOCK_K"]) == (128, 256, 64)
    assert plan["est_effective_us"] == pytest.approx(388.178, abs=0.001)
    assert plan["smem_bank_audit"]["repaired_col_conflict_way"] == 1


def test_same_model_inference_and_training() -> None:
    from proofline.cluster_scale import (
        analyze_cluster_collective,
        analyze_cluster_training,
    )
    from proofline.llm_moe import analyze_llm_generation, deepseek_v3_config

    cfg: pl.LLMConfig = deepseek_v3_config()
    serving: dict[str, Any] = analyze_llm_generation(
        cfg, "h100", prompt_len=3072, gen_len=192, batch_size=4, quant="fp8"
    )
    assert serving["fits_vram"] is False
    assert serving["kv_bytes_per_sequence"] == (3072 + 192) * 61 * (512 + 64)
    assert serving["n_moe_layers"] == 58
    assert serving["TTFT_ms"] == pytest.approx(490.9984977933195)
    assert serving["TPOT_mean_ms"] == pytest.approx(29.36549364537314)

    collective: dict[str, Any] = analyze_cluster_collective(
        "all_to_all", 2**26, 512, "h100_8gpu_ib_ndr_rail", skew_factor=1.2
    )
    assert collective["num_leaves_spanned"] == 2
    assert collective["T_collective_us"] == pytest.approx(1735.16, abs=0.001)
    training: dict[str, Any] = analyze_cluster_training(
        cfg,
        "gb200",
        world_size=1024,
        tp=1,
        pp=16,
        ep=64,
        quant="fp8",
        pipeline_schedule="dualpipe",
    )
    assert training["fits_vram"] is True
    assert training["global_tokens_per_step"] == 1024 * 4096
    assert training["T_step_with_straggler_ms"] == pytest.approx(564.125, abs=0.001)
    assert training["effective_goodput_mfu_pct"] == pytest.approx(36.1, abs=0.01)


def test_public_cli_serving_decision() -> None:
    # Test the original module invocation and its machine-readable stdout in a new interpreter.
    process: subprocess.CompletedProcess[str] = subprocess.run(
        [
            sys.executable,
            "-E",
            "-s",
            "-B",
            "-m",
            "proofline.cli",
            "fit",
            "deepseek-v3",
            "--gpu",
            "8xb200",
            "--quant",
            "fp8",
            "--compare-gpus",
            "8xh200,8xb200,8xmi355x",
            "--json",
        ],
        cwd=Path(__file__).resolve().parents[2],
        env={k: v for k, v in os.environ.items() if k != "PROOFLINE_CONFIG"},
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    report: dict[str, Any] = json.loads(process.stdout)
    assert report["tp_degree"] == report["launch_configs"]["tp"] == 8
    assert report["vram_weights_GiB"] == pytest.approx(624.941, abs=0.001)
    assert report["kv_per_seq_MiB"] == pytest.approx(154.406, abs=0.001)
    assert [row["device"] for row in report["economics"]] == ["MI355X", "B200", "H200"]
    assert report["best_usd_per_1m_output_tokens"] == pytest.approx(0.0801, abs=0.00005)


def test_resume_session_written_before_native_migration(tmp_path: Path) -> None:
    from proofline.autoloop import OptimizationSession

    # OptimizationSession.create(baseline_model=nn.ReLU(), example_input=(64,256),
    # gpu="h100") on 29fd769; omitted derived plan, layout and diagnostic details.
    path: Path = tmp_path / "session.json"
    shutil.copyfile(Path(__file__).with_name("relu_session_v2_1.json"), path)
    session: OptimizationSession = OptimizationSession.load(path)
    diagnosis: dict[str, Any] = session.diagnose(measured_latency_us=15.0)
    assert diagnosis["device"] == "H100"
    assert diagnosis["latency_summary_us"]["total_gap_us"] == pytest.approx(14.0)
    resumed: OptimizationSession = pl.OptimizationSession.load(path)
    assert (
        resumed.state["latest_diagnosis"]["latency_summary_us"]["measured_latency_us"]
        == 15
    )
    assert resumed.state["config"]["gpu_profile"]["hourly_usd"] == 2.8
    assert resumed.state["baseline"]["workload_identity"]["baseline_class"] == "ReLU"
