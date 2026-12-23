"""Editable hardware policies exercised through public legacy consumer APIs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from proofline.calibrate import load_profile, save_profile
from proofline.devices import (
    GPU,
    GPU_PRESETS,
    Cost,
    bound_by,
    dtype_bytes,
    mlp,
    parse_device_spec,
    rank,
    score,
)
from proofline.llm_moe import LLMConfig, analyze_serving_slo

from proofline.config import ConfigError, use_config
from proofline.graph.analytical import dag_from_op
from proofline.hardware.formats import format_spec
from proofline.hardware.profiles import decode_profile


def test_preset_units_and_profile_roundtrip(tmp_path: Path) -> None:
    # A missing graph step in a measured profile invokes an estimator. A
    # measured preset having exactly the conventional default must stay exact.
    assert GPU_PRESETS["rtx5090_measured"].tau_graph == 0.93e-6
    assert parse_device_spec("apple-m4-pro")[0].BW == 273e9
    assert parse_device_spec("apple-m4-pro.json")[0].BW == pytest.approx(213.48e9, rel=1e-5)
    path: Path = tmp_path / "device.json"
    for gpu in GPU_PRESETS.values():
        save_profile(gpu, -1.5e-6, path, costs={"element": 2.5e-6})
        assert load_profile(path) == (gpu, -1.5e-6, {"element": 2.5e-6})


def test_custom_profile_keeps_cost_channels_and_price(tmp_path: Path) -> None:
    path: Path = tmp_path / "device.json"
    row: dict[str, Any] = {
        "extends": "h100",
        "name": "leased",
        "F_fp8": 1.1e15,
        "format_rates": {"fp8_block": 1e15},
        "hourly_usd": 3.25,
        "supports_fp4": "false",
        "measurement_metadata": {"driver": "unspecified"},
    }
    path.write_text(json.dumps(row), encoding="utf-8")
    device: GPU
    count: int
    device, count = parse_device_spec(f"2x{path}")
    assert count == 2 and device.BW == GPU_PRESETS["h100"].BW
    assert device.peak_flops("fp8") == 1.1e15
    assert device.peak_flops("fp8_block128") == 1e15
    assert not device.supports_fp4
    result: dict[str, Any] = analyze_serving_slo(
        LLMConfig(), device, num_gpus=count, prompt_len=128, gen_len=16
    )
    assert result["fleet_hourly_usd"] == 6.5
    assert result["best_usd_per_1m_output_tokens"] > 0
    save_profile(device, 0, path)
    assert load_profile(path)[0] == device


def test_architecture_supplies_conventions_and_device_overrides_win() -> None:
    row: dict[str, Any] = {"F": 1e14, "BW": 1e12, "t": 0.0, "arch": "cdna4"}
    device: GPU = decode_profile(row)[0]
    assert device.vendor == "amd" and device.supports_fp4
    assert device.smem_per_sm_kb == 160.0
    limited: GPU = decode_profile({**row, "supports_fp4": False, "smem_per_sm_kb": 64})[0]
    assert not limited.supports_fp4 and limited.smem_per_sm_kb == 64
    volta: GPU = decode_profile({**row, "arch": "sm70"})[0]
    assert not (volta.supports_bf16 or volta.supports_fp8 or volta.supports_fp4)


def test_named_device_and_format_scopes(tmp_path: Path) -> None:
    source: Path = tmp_path / "lab.toml"
    source.write_text(
        """
[catalogs.devices.lab]
extends = "h100"
BW = 8.0e11
F = 2.0e14
hourly_usd = 1.25
[catalogs.formats.compact]
extends = "fp8"
storage_bytes = 0.375
rates = [{source = "F", scale = 1.75}]
[catalogs.formats.tiny]
aliases = ["e3"]
storage_bytes = 0.4375
activation_bytes = 1
rates = [{source = "F_fp4", requires = "supports_fp4"}, {source = "F", scale = 2}]
""",
        encoding="utf-8",
    )
    with use_config(source):
        device: GPU = GPU_PRESETS["lab"]
        assert device.peak_flops("compact") == 3.5e14
        assert device.peak_flops("torch.float8") == device.F_fp8
        assert device.peak_flops("tiny") == 4e14
        assert dtype_bytes("compact") == 0.375
        assert dtype_bytes("E3") == 0.4375
        assert format_spec("e3").activation_bytes == 1
        with use_config({"catalogs": {"formats": {"tiny": {"rates": [{"source": "F"}]}}}}):
            assert device.peak_flops("e3") == 2e14
        assert device.peak_flops("e3") == 4e14
    assert "lab" not in GPU_PRESETS
    assert format_spec("tiny") is None


@pytest.mark.parametrize(
    "field, value",
    [("F", -3), ("BW", 0), ("t", None), ("tau_graph", "nan"), ("hourly_usd", False)],
)
def test_incompatible_inputs_name_origin(field: str, value: Any) -> None:
    params: dict[str, Any] = {"F": 1e14, "BW": 1e12, "t": 0.0, field: value}
    with pytest.raises(ValueError, match=f"probe.json.*{field}"):
        decode_profile(params, source="probe.json")
    with use_config({"catalogs": {"devices": {"lab": params}}}):
        with pytest.raises(ConfigError, match=f"catalogs.devices.lab.*{field}"):
            _ = GPU_PRESETS["lab"]


def test_rank_stable_under_ties_and_policy_changes() -> None:
    device: GPU = GPU("unit", F=10, BW=5, t=1)
    candidates: dict[str, Cost] = {
        "compute": Cost("compute", 20, 10, 2),
        "memory": Cost("memory", 0, 10, 1),
        "serial": Cost("serial", 0, 0, 1),
    }
    for name, cost in candidates.items():
        assert bound_by(cost, device) == name
    assert rank(candidates, device) == [
        ("serial", 1, "serial", 1),
        ("compute", 2, "compute", 2),
        ("memory", 2, "memory", 2),
    ]
    assert rank({}, device) == []
    assert score(Cost("zero", 0, 0, 0), device) == 0


def test_cost_and_graph_share_expressions() -> None:
    base: Cost = mlp(8, 128)
    with use_config({"catalogs": {"graph_ops": {"mlp": {"let": {"work": "B*N*2*ratio*C*C"}}}}}):
        assert mlp(8, 128).W == base.W / 2
        assert dag_from_op("mlp", C=8, N=128).nodes[0].W_fwd == base.W / 2
    assert mlp(8, 128) == base
