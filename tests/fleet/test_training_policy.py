"""Conservation and configuration properties across the training native boundary."""

from __future__ import annotations

from typing import Any

import pytest

from proofline import (
    GPU_PRESETS,
    ConcurrentWorkloadSpec,
    analyze_concurrent_workloads,
    analyze_training_saturation,
    prove_concurrent_makespan_z3,
    sweep_optimal_job_packing,
)
from proofline.config import ConfigError, use_config
from proofline.fleet.training_policy import optimizers, saturation


@pytest.mark.parametrize("phase", ["train", "forward"])
def test_sweep_matches_each_standalone_plan_across_cliffs(phase: str) -> None:
    device = GPU_PRESETS["rtx5090_measured"]
    job: ConcurrentWorkloadSpec = ConcurrentWorkloadSpec(
        name="decoder",
        phase=phase,
        batch_size=3,
        W_tc_flops=12e9,
        W_sfu_flops=100e6,
        Q_hbm_cold_bytes=75e6,
        Q_l2_reused_bytes=320e6,
        Q_shared_weight_bytes=67e6,
        Q_pcie_bytes=1e6,
        l2_working_set_bytes=24e6,
        peak_vram_bytes=6 * 1024**3,
        shared_static_vram_bytes=5 * 1024**3,
        T_crit_solo_s=0.25e-3,
        n_kernels=45,
    )
    sweep: dict[str, Any] = sweep_optimal_job_packing(job, device, max_jobs=9)
    rows: list[dict[str, Any]] = sweep["curve"]
    assert not rows[0]["l2_thrashing"] and rows[-1]["l2_thrashing"]
    assert not rows[0]["multiprocess_vram_spill"] and rows[-1]["multiprocess_vram_spill"]
    for count, point in enumerate(rows, start=1):
        mp: dict[str, Any] = analyze_concurrent_workloads([job] * count, device)
        packed: dict[str, Any] = analyze_concurrent_workloads(
            [job] * count, device, mode="shared_process_packed"
        )
        assert point["multiprocess_bottleneck"] == mp["dominant_shared_bottleneck"]
        assert point["multiprocess_floor_us"] == mp["T_concurrent_floor_us"]
        assert point["multiprocess_samples_per_s"] == mp["aggregate_samples_per_sec_ceiling"]
        assert point["multiprocess_vram_spill"] == mp["vram_spill_cliff_triggered"]
        assert point["l2_thrashing"] == mp["l2_thrashing_cliff_triggered"]
        assert point["packed_vmap_floor_us"] == packed["T_concurrent_floor_us"]
        assert point["packed_vram_GiB"] == packed["total_peak_vram_GiB"]


def test_catalogs_change_sharing_and_recommendations_only_in_scope() -> None:
    jobs: list[ConcurrentWorkloadSpec] = [
        ConcurrentWorkloadSpec("j", Q_l2_reused_bytes=320e6, l2_working_set_bytes=20e6)
    ] * 2
    device = GPU_PRESETS["rtx5090_measured"]
    before: dict[str, Any] = analyze_concurrent_workloads(jobs, device)
    assert not before["l2_thrashing_cliff_triggered"]
    with use_config(
        {
            "defaults": {"stages": {"recurrent_l2_fraction": 0.1}},
            "catalogs": {
                "training": {"concurrency": {"context_mib": 1024}},
                "optimizers": {"custom": {"extends": "adamw", "state_bytes": 6}},
            },
        }
    ):
        result: dict[str, Any] = analyze_concurrent_workloads(jobs, device)
        assert result["total_peak_vram_GiB"] == 1
        assert result["l2_thrashing_cliff_triggered"]
        assert result["T_concurrent_floor_us"] > before["T_concurrent_floor_us"]
        assert optimizers["custom"].costs(2.0, True) == (10.0, 24.0, 12.0)
    assert "custom" not in optimizers
    assert analyze_concurrent_workloads(jobs, device) == before


def test_saturation_runs_custom_search_space_and_optimizer() -> None:
    from torch import nn

    model: nn.Module = nn.Linear(512, 512, bias=False)
    plan: dict[str, Any] = analyze_training_saturation(model, (2, 512))
    with use_config(
        {
            "catalogs": {
                "training": {
                    "saturation": {
                        "candidate_batches": [17],
                        "packing_max_jobs": 3,
                        "default_optimizer": "custom",
                    }
                },
                "optimizers": {"custom": {"extends": "adamw", "state_bytes": 128}},
            }
        }
    ):
        custom: dict[str, Any] = analyze_training_saturation(model, (2, 512))
        assert custom["B_saturation"] == 17
        assert len(custom["multi_job_packing"]["curve"]) == 3
        assert custom["vram_static_weights_grads_opt_GiB"] > plan["vram_static_weights_grads_opt_GiB"]
    with (
        pytest.raises(ConfigError, match="candidate_batches"),
        use_config({"catalogs": {"training": {"saturation": {"candidate_batches": [8, 2]}}}}),
    ):
        saturation()


def test_proof_uses_unrounded_spill_bytes() -> None:
    pytest.importorskip("z3")
    device = GPU_PRESETS["rtx5090_measured"]
    workload: ConcurrentWorkloadSpec = ConcurrentWorkloadSpec(
        name="almost fits", peak_vram_bytes=device.usable_vram_bytes(1.5) + 32_000
    )
    report: dict[str, Any] = prove_concurrent_makespan_z3([workload], device)
    assert report["vram_spill_cliff_triggered"] and report["vram_spill_GiB"] == 0.0
    assert report["dominant_shared_bottleneck"] == "pcie_and_vram_spill"
    assert report["proven"]
