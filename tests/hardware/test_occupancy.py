"""ISA policy and native occupancy share the same per-snapshot device limits."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from proofline.arch_specs import ARCHITECTURES, ArchCapability, _occupancy_limits
from proofline.devices import GPU

from proofline import (
    GPU_PRESETS,
    compute_sm_occupancy,
    get_arch_capability,
    recommend_async_pipeline_note,
)
from proofline.config import ConfigError, use_config


def test_architecture_override_reaches_both_limits_and_isa() -> None:
    dev: GPU = GPU_PRESETS["h100"]
    original: ArchCapability = get_arch_capability(dev)
    preset: dict[str, Any] = {
        "max_ctas_per_sm": 3,
        "max_smem_per_cta_kb": 64,
        "mma_atoms": {"bf16": ["custom_mma", 32, 16, 8]},
        "pipeline_note": "$arch: $stages stages, $bf16",
    }
    with use_config({"catalogs": {"architectures": {"sm90": preset}}}):
        assert compute_sm_occupancy(1, 32, 0, dev)["resident_ctas_per_sm"] == 3
        assert compute_sm_occupancy(1, 32, 65537, dev)["infeasible"]
        assert get_arch_capability(dev).mma_atom("bf16") == ("custom_mma", 32, 16, 8)
        assert recommend_async_pipeline_note(dev, 3) == "sm90: 3 stages, custom_mma"
        assert get_arch_capability(replace(dev, arch="sm90a")).max_ctas_per_sm == 3
        assert get_arch_capability(dev).mma_atom_info("fp16")["status"] == "native"
    assert get_arch_capability(dev) is original
    assert compute_sm_occupancy(1, 32, 0, dev)["resident_ctas_per_sm"] == 32


def test_new_architecture_with_odd_partition_count() -> None:
    dev: GPU = replace(GPU_PRESETS["h100"], vendor="example", arch="demo")
    row: dict[str, Any] = {
        "extends": "generic",
        "vendor": "example",
        "sm_subpartitions": 3,
        "occupancy_model_supported": True,
        "mma_atoms": {"custom": ["example_mma", 1, 8, 8]},
        "mma_aliases": {"packed": "custom"},
    }
    with use_config({"catalogs": {"architectures": {"demo": row}}}):
        assert get_arch_capability(dev).mma_atom("packed") == ("example_mma", 1, 8, 8)
        # 65 regs/thread rounds up to 2304 words/warp. 3 partitions of 21845
        # words hold 27 warps, or 6 blocks of 4 warps.
        report: dict[str, Any] = compute_sm_occupancy(65, 128, 0, dev)
        assert report["resident_ctas_per_sm"] == 6
        assert report["next_reg_cliff_down"] == 64
        assert compute_sm_occupancy(64, 128, 0, dev)["resident_ctas_per_sm"] == 7


def test_every_builtin_device_resolves_consistently() -> None:
    dev: GPU
    for dev in GPU_PRESETS.values():
        cap: ArchCapability = get_arch_capability(dev)
        _occupancy_limits(dev)
        if dev.vendor == "huawei":
            assert cap.vendor == "huawei"
            assert "davinci" in cap.mma_atom("bf16")[0]


@pytest.mark.parametrize(
    "change",
    [
        {"warp_size": 0},
        {"sm_subpartitions": False},
        {"mma_atoms": {"fp16": ["broken", 1, -1, 1]}},
        {"pipeline_note": "$missing"},
        {"occupancy_model_supported": "false"},
        {"warps_per_smm": 70},
    ],
)
def test_malformed_architecture_reports_source(change: dict[str, Any]) -> None:
    with (
        use_config({"catalogs": {"architectures": {"sm90": change}}}),
        pytest.raises(ConfigError, match="architectures.sm90"),
    ):
        _ = ARCHITECTURES["sm90"]
