"""Prompt-only workloads report latency, input economics and resident capacity."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.commands.mcp.registry import dispatch
from proofline.config import use_config


def test_prefill_economics_matches_wire_units(capsys: pytest.CaptureFixture[str]) -> None:
    main(
        [
            "fit",
            "llama3-8b",
            "--gpu",
            "4xh100",
            "--compare-gpus",
            "h100,4xh100",
            "--gen-len",
            "0",
            "--tpot-slo-ms",
            "1e-10",
        ]
    )
    text: str = capsys.readouterr().out
    rpc: dict[str, Any] = dispatch("proofline_fit", {"target": "llama3-8b", "gpu": "4xh100", "gen_len": 0})
    slo: dict[str, Any] = rpc["slo"]
    assert f"Goodput={slo['best_input_tok_per_s']:.1f} input tok/s" in text
    assert f"Cost=${slo['best_usd_per_1m_input_tokens']:.4f}/1M input tok" in text
    assert f"Prefill={slo['best_prefill_ms']:.3f} ms" in text
    assert "Input(tok/s)" in text and "$/1M input" in text and "mode=prefill_only" in text
    assert "TPOT" not in text and "out tok" not in text
    selected: dict[str, Any] = next(
        row for row in rpc["quant_sweep"] if row["quant_label"] == slo["quant_label"]
    )
    for key in ("best_input_tok_per_s", "best_usd_per_1m_input_tokens", "best_prefill_ms"):
        assert selected[key] == slo[key] > 0


def test_infeasible_prefill_reports_capacity_without_decode_ceilings(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["fit", "deepseek-v3", "--gpu", "h100", "--gen-len", "0", "--compare-gpus", "h100"])
    text: str = capsys.readouterr().out
    assert "mode=infeasible" in text and "MoE Offload" in text and "host required=" in text
    assert "DDR5 ceiling" not in text and "Goodput=" not in text and "TPOT" not in text
    main(["--llm", "deepseek-v3", "--gpu", "h100", "--gen-len", "0", "--llm-sweep", "--moe-offload"])
    text = capsys.readouterr().out
    assert "host_req=" in text and "Input(tok/s)" in text and "Prefill Only" in text
    assert "TPOT" not in text and "Ceilings" not in text and "Decode" not in text


def test_header_and_preset_prefill_have_distinct_time_units(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path: Path = tmp_path / "prompt.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    for target in (str(path), "llama3-8b"):
        main(["check", target, "--gen-len", "0"])
        text: str = capsys.readouterr().out
        rpc: dict[str, Any] = dispatch("proofline_check", {"target": target, "gen_len": 0})
        ttft: str = (
            f"{rpc['TTFT_floor_s'] * 1e3:.3f}" if target.endswith(".gguf") else f"{rpc['TTFT_ms']:.2f}"
        )
        assert f"TTFT={ttft} ms" in text and f"{rpc['input_tokens_per_sec']:.1f} input tok/s" in text
        assert "gen=0" in text and "Decode" not in text and "TPOT" not in text


def test_legacy_and_check_gguf_advice_use_the_requested_workload(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path: Path = tmp_path / "prompt.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    workload: list[str] = ["--prompt-len", "8192", "--gen-len", "0", "--batch-size", "4", "--json"]
    main(["check", str(path), "--advise", *workload])
    check: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert check["gen_len"] == 0 and check["prompt_len"] == 8192
    expected: float = round(check["TTFT_floor_s"] * 1000, 3)
    main(["--advise-gguf", str(path), *workload])
    direct: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert direct["roofline_floor_ms"] == expected
    with use_config({"defaults": {"serving": {"gen_len": 0, "prompt_len": 8192, "batch_size": 4}}}):
        main(["--advise-gguf", str(path), "--json"])
        inherited: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert inherited["roofline_floor_ms"] == expected


@pytest.mark.parametrize("layout", [["--dist", "tp=2"], ["--recommend-parallel", "2"]])
def test_distributed_prefill_preserves_global_batch(
    layout: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    command: list[str] = [
        "--llm",
        "llama3-8b",
        "--gpu",
        "h100",
        "--batch-size",
        "3",
        "--prompt-len",
        "731",
        "--gen-len",
        "0",
        *layout,
    ]
    main([*command, "--json"])
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    row: dict[str, Any] = report.get("best", report)
    assert row["phase"] == "prefill"
    assert row["output_metrics_status"] == "not_applicable_prefill_only"
    assert row["input_tokens_per_sec"] == pytest.approx(3 * 731 * 1000 / row["TTFT_ms"])
    if "best" in report:
        assert row["throughput_per_sec"] == row["input_tokens_per_sec"]
    main(command)
    text: str = capsys.readouterr().out
    assert f"{row['input_tokens_per_sec']:.1f} input tok/s" in text
    assert "TPOT" not in text and "out tok/s" not in text
