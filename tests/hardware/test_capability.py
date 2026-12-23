"""One ISA snapshot drives occupancy and instruction legality in both APIs."""

from __future__ import annotations

import pickle
from dataclasses import replace
from typing import Any

import pytest

from proofline import GPU_PRESETS, compute_sm_occupancy, get_arch_capability
from proofline._native import capability, occupancy
from proofline.config import use_config
from proofline.hardware.arch_specs import ArchCapability, native_architecture
from proofline.hardware.devices import GPU


def test_native_scope_and_legacy_snapshot() -> None:
    device: GPU = replace(GPU_PRESETS["h100"], smem_per_sm_kb=32, cluster_max_sms=1)
    original: capability.EffectiveArchitecture = native_architecture(device)
    overlay: dict[str, Any] = {
        "catalogs": {
            "architectures": {
                "sm90": {
                    "sfu_fp32_ratio": 0.125,
                    "mma_atoms": {"fp16": ["test.f16", 4, 16, 8]},
                    "mma_aliases": {"alias": "fp16"},
                }
            }
        }
    }
    with use_config(overlay):
        native: capability.EffectiveArchitecture = native_architecture(device)
        assert not native.has_cluster_dsm
        assert native.sfu_fp32_ratio == 0.125
        assert native.smem_per_sm_kb == native.max_smem_per_cta_kb == 32
        assert (
            native.isa.lookup(native.arch, "alias", "fp32")["instruction_family"]
            == "test.f16"
        )
        limits: occupancy.Limits = native.limits(device.regfile_per_sm_kb)
        row: dict[str, Any] = compute_sm_occupancy(32, 128, 8192, device)
        assert (
            occupancy.evaluate(limits, 32, 128, 8192)[7] == row["resident_ctas_per_sm"]
        )
        cap: ArchCapability = get_arch_capability(device)
        assert "_isa" not in cap.__getstate__()
        payload: bytes = pickle.dumps(cap)
    assert native_architecture(device) is original
    assert native is not original
    assert pickle.loads(payload).mma_atom("alias") == ("test.f16", 4, 16, 8)
    with pytest.raises(ValueError, match="regfile_per_sm_kb"):
        native.limits(257)


def test_matrix_unit_shape_is_bound_to_each_device() -> None:
    family: GPU = GPU(
        "Test", 1e15, 2e12, 1e-6, arch="tpu_v42", vendor="tpu", mxu_dim=256
    )
    wide: GPU = replace(family, mxu_dim=512)
    cap: ArchCapability = get_arch_capability(family)
    assert cap.arch == "tpu_v42" and cap.vendor == "google"
    assert get_arch_capability(wide).mma_atom("bf16")[1:] == (512, 512, 512)
    assert cap.mma_atom("bf16")[1:] == (256, 256, 256)
    assert native_architecture(wide).mma_atoms["bf16"] == get_arch_capability(
        wide
    ).mma_atom("bf16")
