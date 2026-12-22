"""Resolve process-sharing policies and project native capacity bounds into reports."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from proofline._compat import publish_records
from proofline._native import saturation as native
from proofline._native import training
from proofline.config import settings
from proofline.fleet.training_policy import (
    Concurrency,
    concurrency,
    default_packing_mode,
)
from proofline.hardware.devices import GPU, parse_device_spec

_GIB: int = 1024**3
_MIB: int = 1024**2
_ROOFS: tuple[str, ...] = (
    "critical_path",
    "tensor_core",
    "fp32_alu",
    "sfu",
    "hbm_bandwidth",
    "pcie_and_vram_spill",
)


@dataclass(frozen=True)
class ConcurrentWorkloadSpec:
    """Hardware resource profile of a single job/stream invocation on shared accelerator hardware."""

    name: str
    dtype: str = field(default_factory=lambda: settings("analysis")["dtype"])
    phase: str = "train"
    batch_size: int = 1
    W_tc_flops: float = 0.0
    W_alu_flops: float = 0.0
    W_sfu_flops: float = 0.0
    Q_hbm_cold_bytes: float = 0.0
    Q_l2_reused_bytes: float = 0.0
    Q_shared_weight_bytes: float = 0.0
    Q_pcie_bytes: float = 0.0
    l2_working_set_bytes: float = 0.0
    peak_vram_bytes: float = 0.0
    shared_static_vram_bytes: float = 0.0
    T_crit_solo_s: float = 0.0
    T_eager_solo_s: float = 0.0
    n_kernels: int = 1
    mean_sm_occupancy: float = 1.0


def default_device() -> GPU:
    return parse_device_spec(settings("analysis")["gpu"])[0]


def packing_options(mode: str | None, reserve: float | None) -> tuple[str, float]:
    """Keep certificates and the corresponding numeric bound on the same assumptions."""
    if mode is None:
        mode = default_packing_mode()
    if reserve is None:
        reserve = settings("fleet_api")["packing_reserve_gib"]
    return mode, reserve


def host_bw_gbs(device: GPU) -> float:
    return float(device.host_bw_gbs) if device.host_bw_gbs > 0 else concurrency().fallback_host_gbs


def spill_bw_gbs(device: GPU) -> float:
    bandwidth: float = host_bw_gbs(device)
    return min(bandwidth, concurrency().unified_spill_gbs) if device.unified_memory else bandwidth


def _resources(device: GPU, reserve: float, context_mib: float | None = None) -> training.Resources:
    policy: Concurrency = concurrency()
    if context_mib is None:
        context_mib = policy.unified_context_mib if device.unified_memory else policy.context_mib
    return training.Resources(
        device.peak_flops("bf16"),
        device.peak_flops("fp32"),
        device.sfu_flops(),
        device.BW,
        (device.l2_bw_gbs or 0.0) * 1e9,
        max(1e9, spill_bw_gbs(device) * 1e9),
        device.sram_bytes * settings("stages")["recurrent_l2_fraction"],
        device.usable_vram_bytes(reserve_gib=reserve),
        context_mib * _MIB,
        device.tau_graph,
        device.eager_tau,
    )


def _job(w: ConcurrentWorkloadSpec) -> training.Job:
    return training.Job(
        w.W_tc_flops,
        w.W_alu_flops,
        w.W_sfu_flops,
        w.Q_hbm_cold_bytes,
        w.Q_l2_reused_bytes,
        w.Q_shared_weight_bytes,
        w.Q_pcie_bytes,
        w.l2_working_set_bytes,
        w.peak_vram_bytes,
        w.shared_static_vram_bytes,
        w.T_crit_solo_s,
        w.n_kernels,
    )


def plan_workloads(
    workloads: Sequence[ConcurrentWorkloadSpec],
    device: GPU,
    mode: str,
    reserve: float,
    context_mib: float | None = None,
) -> native.CoSchedule:
    return native.co_schedule(
        _resources(device, reserve, context_mib),
        [native.Workload(w.name, w.phase == "forward", int(w.batch_size), _job(w)) for w in workloads],
        mode == "shared_process_packed",
        concurrency().serial_tolerance,
    )


def analyze_concurrent_workloads(
    workloads: Sequence[ConcurrentWorkloadSpec],
    gpu: GPU | None = None,
    *,
    mode: str | None = None,
    vram_reserve_gib: float | None = None,
    cuda_context_mib_per_extra_proc: float | None = None,
) -> dict[str, Any]:
    """Compute exact 5-unit conservation + L2/VRAM capacity-cliff lower bounds for `P` concurrent jobs.

    `mode`:
      - `"multiprocess"`: `P` OS processes (separate weights/VRAM, `+(P-1)*context` MiB, no cross-process weight sharing).
      - `"shared_process_packed"`: Single process (`vmap` / grouped multi-seed / continuous batching:
        1 CUDA context, coalesced kernel launches, shared static weights for same-model inference).
    """
    device: GPU = gpu or default_device()
    mode, vram_reserve_gib = packing_options(mode, vram_reserve_gib)
    plan: native.CoSchedule = plan_workloads(
        workloads, device, mode, vram_reserve_gib, cuda_context_mib_per_extra_proc
    )
    return format_bound(plan, workloads, device, mode, vram_reserve_gib)


def format_bound(
    plan: native.CoSchedule,
    workloads: Sequence[ConcurrentWorkloadSpec],
    device: GPU,
    mode: str,
    reserve: float,
) -> dict[str, Any]:
    bound: training.Bound = plan.bound
    roofs_us: dict[str, float] = {key: value * 1e6 for key, value in zip(_ROOFS, bound.ceilings)}
    total_samples: int = sum(int(w.batch_size) for w in workloads)
    summary: native.ConcurrentSummary = plan.summary
    usable_vram_b: float = device.usable_vram_bytes(reserve_gib=reserve)
    return {
        "device": device.name,
        "mode": mode,
        "n_workloads": len(workloads),
        "total_samples_per_round": total_samples,
        "T_serial_queue_us": round(bound.serial * 1e6, 3),
        "T_concurrent_floor_us": round(summary.seconds * 1e6, 3),
        "T_eager_concurrent_est_us": round(summary.eager * 1e6, 3),
        "speedup_vs_serial_x": round(summary.speedup, 3),
        "slower_than_serial": summary.slower,
        "dominant_shared_bottleneck": _ROOFS[summary.bottleneck],
        "l2_thrashing_cliff_triggered": bound.evicted,
        "vram_spill_cliff_triggered": bound.spill > 0,
        "total_peak_vram_GiB": round(bound.peak / _GIB, 3),
        "usable_vram_GiB": round(usable_vram_b / _GIB, 3),
        "vram_spill_GiB": round(bound.spill / _GIB, 3),
        "aggregate_samples_per_sec_ceiling": round(summary.throughput, 2),
        "aggregate_samples_per_sec_eager_est": round(summary.eager_throughput, 2),
        "unit_roofs_us": {k: round(v, 3) for k, v in roofs_us.items()},
    }


def sweep_optimal_job_packing(
    single_job: ConcurrentWorkloadSpec,
    gpu: GPU | None = None,
    *,
    max_jobs: int | None = None,
    vram_reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Sweep `P = 1 .. max_jobs` identical locked-hyperparameter jobs (e.g. multi-seed FP32 runs)
    comparing sequential queueing, multi-process co-scheduling, and single-process `vmap` packing.
    """
    device: GPU = gpu or default_device()
    if max_jobs is None:
        max_jobs = settings("fleet_api")["packing_max_jobs"]
    if vram_reserve_gib is None:
        vram_reserve_gib = settings("fleet_api")["packing_reserve_gib"]
    plan: native.PackingPlan = native.pack(
        _resources(device, vram_reserve_gib),
        _job(single_job),
        int(single_job.batch_size),
        single_job.phase == "forward",
        native.PackingPolicy(max(1, int(max_jobs)), concurrency().packing_min_gain),
    )
    return format_packing(plan, single_job, device)


def format_packing(
    plan: native.PackingPlan, single_job: ConcurrentWorkloadSpec, device: GPU
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for p, row in enumerate(plan.rows, start=1):
        mp_us, mp_rate, mp_gib, spill, roof, packed_us, packed_rate, packed_gib, evicted = row
        rows.append(
            {
                "concurrency_P": p,
                "multiprocess_floor_us": mp_us,
                "multiprocess_samples_per_s": mp_rate,
                "multiprocess_vram_GiB": mp_gib,
                "multiprocess_vram_spill": spill,
                "multiprocess_bottleneck": _ROOFS[roof],
                "packed_vmap_floor_us": packed_us,
                "packed_vmap_samples_per_s": packed_rate,
                "packed_vram_GiB": packed_gib,
                "l2_thrashing": evicted,
            }
        )
    best_mp_tps: float = plan.independent.samples_per_second
    best_pack_tps: float = plan.packed.samples_per_second
    solo_tps: float = rows[0]["multiprocess_samples_per_s"]
    return {
        "job": single_job.name,
        "device": device.name,
        "dtype": single_job.dtype,
        "locked_batch_size": single_job.batch_size,
        "solo_samples_per_sec_ceiling": solo_tps,
        "optimal_multiprocess_P": plan.independent.jobs,
        "optimal_multiprocess_samples_per_sec": round(best_mp_tps, 2),
        "multiprocess_gain_vs_solo_x": round(best_mp_tps / max(solo_tps, 1e-9), 2),
        "optimal_packed_vmap_P": plan.packed.jobs,
        "optimal_packed_vmap_samples_per_sec": round(best_pack_tps, 2),
        "packed_gain_vs_solo_x": round(best_pack_tps / max(solo_tps, 1e-9), 2),
        "curve": rows,
    }


publish_records("proofline.training_and_concurrency", ConcurrentWorkloadSpec)
