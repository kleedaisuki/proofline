"""Exercise user-edited recipe data through the public entry points."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

import pytest
from proofline.llm_moe import LLMConfig

from proofline import (
    emit_launch_configs,
    format_profile_submission,
    get_validation_scorecard,
)
from proofline.config import ConfigError, use_config


def test_custom_command_keeps_model_as_one_argument() -> None:
    cfg: LLMConfig = LLMConfig(name="models/a b's")
    slo: dict[str, Any] = {"tp_degree": 2, "max_kv_batch_per_replica": 128, "fits_vram": True}
    command: dict[str, Any] = {
        "command": "custom --model {model} --parallel {parallel}",
        "options": [
            {"quant": ["fp8"], "when": "tp > 1 and supports_fp8", "args": "--shards {tp}"},
            {"when": "pinned", "args": "--offload"},
        ],
    }
    with use_config(
        {"catalogs": {"launch": {"custom": command}}, "defaults": {"launch": {"max_parallel": 7}}}
    ):
        for gpu, expected in (("2xh100", ["--shards", "2"]), ("2xv100", [])):
            launch: dict[str, Any] = emit_launch_configs(cfg, gpu, quant="fp8", slo_report=slo)
            assert launch["commands"]["custom"] == launch["custom"]
            assert shlex.split(launch["custom"]) == [
                "custom",
                "--model",
                cfg.name,
                "--parallel",
                "7",
                *expected,
            ]
            assert shlex.split(launch["vllm"])[2] == cfg.name
    assert "custom" not in emit_launch_configs(cfg, "2xh100", slo_report=slo)
    with use_config({"catalogs": {"launch": {"custom": {"command": "serve {unknown}"}}}}):
        with pytest.raises(ConfigError, match="launch.custom.*unknown"):
            emit_launch_configs(cfg, "2xh100", slo_report=slo)


def test_user_measured_scorecard_and_profile_resubmission(tmp_path: Path) -> None:
    before: dict[str, Any] = get_validation_scorecard()
    row: dict[str, Any] = {
        "extends": "rtx5090_bf16",
        "workload": "replayed training kernel",
        "measured_us": 1000,
        "source": "local measurement",
    }
    with use_config({"catalogs": {"scorecard": {"local": row}}}):
        updated: dict[str, Any] = get_validation_scorecard()
        assert updated["n_benchmarks"] == before["n_benchmarks"] + 1
        assert updated["rows"][-1]["workload"] == row["workload"]
        assert updated["rows"][-1]["T_measured_us"] == 1000
    assert get_validation_scorecard() == before

    path: Path = tmp_path / "legacy.json"
    raw: dict[str, Any] = {
        "F": 4e12,
        "BW": 1e11,
        "t": 1e-5,
        "hourly_usd": 3.5,
        "hostname": "private",
    }
    path.write_text(json.dumps(raw), encoding="utf-8")
    sanitized: dict[str, Any] = format_profile_submission(path)["sanitized_profile"]
    assert sanitized["t"] == raw["t"]
    assert sanitized["hourly_usd"] == raw["hourly_usd"]
    assert "hostname" not in sanitized


def test_inherited_profile_is_portable(tmp_path: Path) -> None:
    from proofline.hardware.profiles import decode_profile

    path: Path = tmp_path / "overlay.json"
    overlay: dict[str, Any] = {"extends": "lab", "hourly_usd": 3.25}
    path.write_text(json.dumps(overlay), encoding="utf-8")
    with use_config({"catalogs": {"devices": {"lab": {"extends": "h100", "BW": 1.5e12}}}}):
        exported: dict[str, Any] = format_profile_submission(path)["sanitized_profile"]
    device, _, _ = decode_profile(json.loads(json.dumps(exported)))
    assert device.hourly_usd == 3.25 and device.BW == 1.5e12


def test_triton_model_changes_estimate_without_changing_counts() -> None:

    from proofline import lint_triton_kernel

    tl: Any = None  # The linter reads AST only.

    def kernel(x: Any, y: Any) -> None:
        tl.store(y, tl.exp(tl.load(x)))

    base: dict[str, Any] = lint_triton_kernel(kernel, grid=128, verify_symbolic=False)
    with use_config({"catalogs": {"triton_lint": {"default": {"work": "32 * M * N"}}}}):
        edited: dict[str, Any] = lint_triton_kernel(kernel, grid=128, verify_symbolic=False)
    assert edited["ast_counts"] == base["ast_counts"]
    assert edited["arithmetic_intensity"] == 8
    assert base["arithmetic_intensity"] == 1.25
