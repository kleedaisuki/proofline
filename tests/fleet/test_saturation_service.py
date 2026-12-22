"""Replay the same scheduling decision through training and packed-job entry points."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from proofline import (
    GPU_PRESETS,
    ConcurrentWorkloadSpec,
    analyze_concurrent_workloads,
    analyze_training_saturation,
    sweep_optimal_job_packing,
    workload_from_module,
)
from proofline.config import use_config
from proofline.hardware.devices import GPU


def test_packed_group_requires_the_same_immutable_weights() -> None:
    device: GPU = GPU_PRESETS["h100"]
    gib: int = 1024**3
    job: ConcurrentWorkloadSpec = ConcurrentWorkloadSpec(
        name="decoder",
        phase="forward",
        batch_size=3,
        peak_vram_bytes=4 * gib,
        shared_static_vram_bytes=3 * gib,
        T_crit_solo_s=0.1,
    )
    second: ConcurrentWorkloadSpec = replace(job, batch_size=7)

    def packed(other: ConcurrentWorkloadSpec) -> dict[str, Any]:
        return analyze_concurrent_workloads(
            [job, other], device, mode="shared_process_packed"
        )

    result: dict[str, Any] = packed(second)
    assert result["total_samples_per_round"] == 10
    assert result["total_peak_vram_GiB"] == 5
    assert packed(replace(second, phase="train"))["total_peak_vram_GiB"] == 8
    assert packed(replace(second, name="different"))["total_peak_vram_GiB"] == 8


def test_locked_step_and_standalone_packing_choose_the_same_curve() -> None:
    from torch import nn

    model: nn.Module = nn.Sequential(nn.Linear(32, 128), nn.GELU(), nn.Linear(128, 16))
    device: GPU = GPU_PRESETS["rtx5090_measured"]
    shape: tuple[int, int] = (5, 32)
    with use_config(
        {"catalogs": {"training": {"saturation": {"packing_max_jobs": 7}}}}
    ):
        study: dict[str, Any] = analyze_training_saturation(
            model,
            shape,
            device,
            dtype="bf16",
            optimizer="adamw",
            grad_accum_steps=3,
            lock_batch_size=True,
            vram_reserve_gib=1.5,
            per_step_item_sync=True,
        )
        seed: ConcurrentWorkloadSpec = workload_from_module(
            model,
            shape,
            device,
            dtype="bf16",
            optimizer="adamw",
            grad_accum_steps=3,
            phase="train",
            fused_optimizer=True,
        )
    assert study["multi_job_packing"] == sweep_optimal_job_packing(
        seed, device, max_jobs=7, vram_reserve_gib=1.5
    )
    actions: set[str] = {row["action"] for row in study["prescriptions"]}
    assert "eliminate_per_step_host_sync" in actions
    assert "increase_micro_batch_to_saturate" not in actions
