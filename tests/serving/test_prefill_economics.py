"""Zero generation means prompt capacity and latency without a decode stream."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.commands.mcp.registry import dispatch
from proofline.config import use_config
from proofline.serving.economics import analyze_serving_slo, compare_serving_economics
from proofline.serving.generation import analyze_llm_generation
from proofline.serving.gguf import analyze_gguf_generation
from proofline.serving.models import LLMConfig, resolve_llm_config
from proofline.serving.routing import analyze_moe_offload_placement

_STATUS: str = "not_applicable_prefill_only"


@pytest.mark.parametrize("replicas", [1, 4])
def test_prompt_only_grid_matches_each_actual_batch(replicas: int) -> None:
    cfg: LLMConfig = resolve_llm_config("llama3-8b")
    with use_config({"catalogs": {"serving": {"inference": {"tp_degrees": [1]}}}}):
        result: dict[str, Any] = analyze_serving_slo(
            cfg,
            "h100",
            num_gpus=replicas,
            prompt_len=4096,
            gen_len=0,
            tpot_slo_ms=1e-10,
        )
    assert result["recommended_mode"] == "prefill_only"
    assert result["meets_slo"] and result["best_prefill_ms"] <= result["ttft_slo_ms"]
    assert result["output_metrics_status"] == _STATUS
    assert (
        result["best_output_tok_per_s"] == result["best_usd_per_1m_output_tokens"] == 0
    )
    assert result["pd_disaggregated_best"] is None
    assert result["best_input_tok_per_s"] > 0
    assert result["best_usd_per_1m_input_tokens"] > 0
    assert len(result["batch_sweep"]) > 1
    for row in result["batch_sweep"]:
        batch: int = row["batch_per_replica"]
        report: dict[str, Any] = analyze_llm_generation(
            cfg, "h100", batch_size=batch, prompt_len=4096, gen_len=0, quant="w4a16"
        )
        assert (
            report["output_metrics_status"] == row["output_metrics_status"] == _STATUS
        )
        assert row["TTFT_ms"] == round(report["TTFT_ms"], 2)
        assert (
            row["TPOT_ms"]
            == row["output_tok_per_s"]
            == row["usd_per_1m_output_tokens"]
            == 0
        )
        assert row["total_tok_per_s"] == round(
            report["input_tokens_per_sec"] * replicas, 1
        )
        assert row["input_tok_per_s"] == row["total_tok_per_s"]
        assert row["usd_per_1m_input_tokens"] == row["usd_per_1m_total_tokens"]


def test_precheck_distinguishes_capacity_failure_from_missed_latency() -> None:
    dense: LLMConfig = resolve_llm_config("llama3-8b")
    slow: dict[str, Any] = analyze_serving_slo(
        dense, "2xh100", gen_len=0, ttft_slo_ms=1e-6
    )
    assert slow["fits_vram"] and not slow["meets_slo"]
    assert slow["best_prefill_ms"] is None and slow["best_input_tok_per_s"] == 0
    assert slow["batch_sweep"] and slow["batch_sweep"][0]["TTFT_ms"] > 0
    sparse: LLMConfig = resolve_llm_config("deepseek-v3")
    overflow: dict[str, Any] = analyze_serving_slo(sparse, "h100", gen_len=0)
    assert not overflow["fits_vram"] and not overflow["meets_slo"]
    offload: dict[str, Any] = analyze_moe_offload_placement(
        sparse, gen_len=0, spec_tokens=8
    )
    assert offload["host_ram_required_GiB"] > 0
    assert (
        offload["verify_tokens_M"]
        == offload["ceiling_cpu_expert_hybrid_tok_per_s"]
        == 0
    )
    assert offload["speedup_hybrid_vs_naive_swap_x"] == 0


def test_prefill_fleet_ranking_uses_input_prices() -> None:
    cfg: LLMConfig = resolve_llm_config("llama3-8b")
    with use_config(
        {
            "catalogs": {
                "devices": {
                    "slow": {"extends": "h100", "name": "Expensive", "hourly_usd": 12},
                    "cheap": {"extends": "h100", "name": "Cheap", "hourly_usd": 1},
                }
            }
        }
    ):
        ranked: list[dict[str, Any]] = compare_serving_economics(
            cfg, ["slow", "cheap"], gen_len=0
        )
    assert ranked[0]["device"] == "Cheap"
    assert (
        ranked[0]["best_usd_per_1m_input_tokens"]
        < ranked[1]["best_usd_per_1m_input_tokens"]
    )


def test_gguf_zero_steps_does_not_load_or_bill_a_draft(tmp_path: Path) -> None:
    path: Path = tmp_path / "input.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    result: dict[str, Any] = analyze_gguf_generation(
        path,
        prompt_len=1024,
        gen_len=0,
        spec_tokens=4,
        draft_gguf_path=tmp_path / "unused.gguf",
    )
    assert result["output_metrics_status"] == _STATUS
    assert result["allocated_context"] == 1024 and result["gen_len"] == 0
    assert result["TTFT_floor_s"] > 0 and result["input_tokens_per_sec"] > 0
    assert result["TPOT_no_draft_floor_ms"] == result["no_draft_ceiling_tok_per_s"] == 0
    assert result["speculative"] is None and result["draft_info"] is None


def test_fit_zero_crosses_cli_and_rpc_without_normalization(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["fit", "llama3-8b", "--gpu", "4xh100", "--gen-len", "0", "--json"])
    cli: dict[str, Any] = json.loads(capsys.readouterr().out)
    with use_config({"defaults": {"fit": {"gen_len": 0}}}):
        rpc: dict[str, Any] = dispatch(
            "proofline_fit", {"target": "llama3-8b", "gpu": "4xh100"}
        )
    assert cli["gen_len"] == rpc["slo"]["gen_len"] == 0
    assert cli["best_input_tok_per_s"] == rpc["slo"]["best_input_tok_per_s"] > 0
    assert cli["sweep"] == rpc["quant_sweep"]
    for row in cli["sweep"]:
        assert row["output_metrics_status"] == _STATUS
        assert row["best_usd_per_1m_output_tokens"] == row["best_output_tok_per_s"] == 0
