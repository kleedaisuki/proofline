"""Hardware assumptions resolve at construction, not at import or deserialization."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pytest

from proofline.config import ConfigError, load_config, use_config
from proofline.hardware.arch_specs import ArchCapability, get_arch_capability
from proofline.hardware.devices import GPU, GPU_PRESETS, Cost, custom_device
from proofline.hardware.profiles import decode_profile


def test_construction_and_profile_defaults_are_snapshot_local(tmp_path: Path) -> None:
    config: Path = tmp_path / "machine.toml"
    config.write_text(
        """
[defaults.analysis]
dtype = "fp32"

[defaults.hardware]
smem_per_sm_kb = 84
regfile_per_sm_kb = 128
tau_graph = 2.5e-6
vram_gb = 16
host_bw_gbs = 12.5
hourly_usd = 0.125
supports_fp8 = false

[defaults.custom_device]
bandwidth_bps = 3.2e11
tau_graph = 4e-6
tau_eager = 7e-6
sram_mb = 20

[catalogs.devices.small]
F = 1e14
BW = 1e12
tau_eager = 8e-6
""",
        encoding="utf-8",
    )
    with use_config(config):
        manual: GPU = GPU("manual", 1e14, 1e12, 8e-6)
        helper: GPU = custom_device("small", 1e14)
        measured: GPU = decode_profile({"F": 1e14, "BW": 1e12, "tau_eager": 8e-6})[0]
        named: GPU = GPU_PRESETS["small"]
        cost: Cost = Cost("one", 1, 0, 0)
        override: GPU = custom_device("custom", 1e12, 3e11, 6e11, 0, 0, 0, 24)
        assert GPU_PRESETS["h100"].vram_gb == 80
        assert GPU_PRESETS["h100"].supports_fp8

    for gpu in (manual, helper, measured, named):
        assert gpu.vram_gb == 16 and gpu.hourly_usd == 0.125
        assert gpu.host_bw_gbs == 12.5 and gpu.regfile_per_sm_kb == 128
        assert gpu.smem_per_sm_kb == 84 and gpu.sm_sram_bytes == 84 * 1024
        assert not gpu.supports_fp8
    assert manual.tau_graph == 2.5e-6
    assert helper.tau_graph == 4e-6 and helper.eager_tau == 7e-6
    assert helper.sram_bytes == 20e6 and helper.BW == 3.2e11 and helper.F_fp32 == 5e13
    assert measured.tau_graph == named.tau_graph == 2e-6
    assert override.tau_graph == override.eager_tau == override.sram_bytes == 0
    assert override.BW == 6e11 and override.F_fp32 == 3e11
    assert override.sm_sram_bytes == 24 * 1024
    assert cost.dtype == "fp32" and Cost("new", 1, 0, 0).dtype == "bf16"
    assert GPU("outside", 1e14, 1e12, 0.0).tau_graph == 0.93e-6


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("hardware", "vendor", ""),
        ("hardware", "smem_per_sm_kb", 0),
        ("hardware", "hourly_usd", -1.0),
        ("custom_device", "bandwidth_bps", 0),
    ],
)
def test_malformed_machine_defaults(section: str, key: str, value: Any) -> None:
    with pytest.raises(ConfigError, match=f"defaults.{section}.{key}"):
        load_config({"defaults": {section: {key: value}}}, discover=False)


def test_pickle_preserves_snapshot_and_restores_legacy_fields() -> None:
    with use_config(
        {
            "defaults": {"analysis": {"dtype": "fp32"}, "hardware": {"vram_gb": 12}},
            "catalogs": {
                "architectures": {
                    "sm90": {
                        "mma_atoms": {"bf16": ["custom.variant", 8, 8, 2]},
                        "mma_aliases": {"custom": "bf16"},
                    }
                }
            },
        }
    ):
        machine: GPU = GPU("manual", 1e14, 1e12, 8e-6)
        cost: Cost = Cost("one", 1, 0, 0)
        architecture: ArchCapability = get_arch_capability(GPU_PRESETS["h100"])
        payload: bytes = pickle.dumps((machine, cost, architecture))

    restored: GPU
    saved_cost: Cost
    saved_cap: ArchCapability
    restored, saved_cost, saved_cap = pickle.loads(payload)
    assert restored == machine and restored.vram_gb == 12
    assert saved_cost == cost and saved_cost.dtype == "fp32"
    assert saved_cap == architecture
    assert saved_cap.mma_atom("custom") == ("custom.variant", 8, 8, 2)
    legacy: dict[str, Any] = saved_cap.__getstate__()
    for key in ("mma_aliases", "dequant_order", "sfu_fp32_ratio", "pipeline_note"):
        del legacy[key]
    restored_cap: ArchCapability = object.__new__(ArchCapability)
    restored_cap.__setstate__(legacy)
    assert restored_cap.mma_atom("bf16") == ("custom.variant", 8, 8, 2)
    assert restored_cap.mma_atom_info("w4a16")["status"] == "emulated_dequant"
