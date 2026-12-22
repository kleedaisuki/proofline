"""Resolve process-sharing policies and project native capacity bounds into reports."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from proofline._compat import publish_records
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


def share_weights(workloads: Sequence[ConcurrentWorkloadSpec], mode: str) -> bool:
    return mode == "shared_process_packed" and all(
        w.phase == "forward" and w.name == workloads[0].name for w in workloads
    )


def evaluate(
    workloads: Sequence[ConcurrentWorkloadSpec],
    device: GPU,
    mode: str,
    reserve: float,
    context_mib: float | None = None,
) -> training.Bound:
    if not workloads:
        raise ValueError("workloads must be non-empty")
    return training.concurrent(
        _resources(device, reserve, context_mib),
        [_job(w) for w in workloads],
        mode == "shared_process_packed",
        share_weights(workloads, mode),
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
    bound: training.Bound = evaluate(workloads, device, mode, vram_reserve_gib, cuda_context_mib_per_extra_proc)
    return format_bound(bound, workloads, device, mode, vram_reserve_gib)


def format_bound(
    bound: training.Bound,
    workloads: Sequence[ConcurrentWorkloadSpec],
    device: GPU,
    mode: str,
    reserve: float,
) -> dict[str, Any]:
    roofs_us: dict[str, float] = {key: value * 1e6 for key, value in zip(_ROOFS, bound.ceilings)}
    dominant_bottleneck: str = max(roofs_us, key=roofs_us.__getitem__)
    t_conc_us: float = roofs_us[dominant_bottleneck]
    t_serial_sum_us: float = bound.serial * 1e6
    speedup_vs_serial: float = t_serial_sum_us / max(t_conc_us, 1e-12)
    slower_than_serial: bool = t_conc_us > t_serial_sum_us * (1.0 + concurrency().serial_tolerance)
    total_samples: int = sum(int(w.batch_size) for w in workloads)
    t_eager_conc_est_us: float = t_conc_us + bound.launch * 1e6
    usable_vram_b: float = device.usable_vram_bytes(reserve_gib=reserve)
    return {
        "device": device.name,
        "mode": mode,
        "n_workloads": len(workloads),
        "total_samples_per_round": total_samples,
        "T_serial_queue_us": round(t_serial_sum_us, 3),
        "T_concurrent_floor_us": round(t_conc_us, 3),
        "T_eager_concurrent_est_us": round(t_eager_conc_est_us, 3),
        "speedup_vs_serial_x": round(speedup_vs_serial, 3),
        "slower_than_serial": slower_than_serial,
        "dominant_shared_bottleneck": dominant_bottleneck,
        "l2_thrashing_cliff_triggered": bound.evicted,
        "vram_spill_cliff_triggered": bound.spill > 0,
        "total_peak_vram_GiB": round(bound.peak / _GIB, 3),
        "usable_vram_GiB": round(usable_vram_b / _GIB, 3),
        "vram_spill_GiB": round(bound.spill / _GIB, 3),
        "aggregate_samples_per_sec_ceiling": round(1e6 * float(total_samples) / max(t_conc_us, 1e-9), 2),
        "aggregate_samples_per_sec_eager_est": round(
            1e6 * float(total_samples) / max(t_eager_conc_est_us, 1e-9), 2
        ),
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
    rows: list[dict[str, Any]] = []
    best_mp_p: int = 1
    best_mp_tps: float = 0.0
    best_pack_p: int = 1
    best_pack_tps: float = 0.0
    min_gain: float = 1.0 + concurrency().packing_min_gain
    points: list[tuple[training._Point, training._Point]] = training.sweep(
        _resources(device, vram_reserve_gib),
        _job(single_job),
        max(1, int(max_jobs)),
        single_job.phase == "forward",
    )
    for p, (independent, packed) in enumerate(points, start=1):
        mp_s, roof, mp_peak, mp_spill, evicted = independent
        pack_s, _, pack_peak, pack_spill, _ = packed
        samples: int = int(single_job.batch_size) * p
        mp_tps: float = round(1e6 * samples / max(mp_s * 1e6, 1e-9), 2)
        pk_tps: float = round(1e6 * samples / max(pack_s * 1e6, 1e-9), 2)
        if not mp_spill and mp_tps > best_mp_tps * min_gain:
            best_mp_tps = mp_tps
            best_mp_p = p
        if not pack_spill and pk_tps > best_pack_tps * min_gain:
            best_pack_tps = pk_tps
            best_pack_p = p
        rows.append(
            {
                "concurrency_P": p,
                "multiprocess_floor_us": round(mp_s * 1e6, 3),
                "multiprocess_samples_per_s": mp_tps,
                "multiprocess_vram_GiB": round(mp_peak / _GIB, 3),
                "multiprocess_vram_spill": mp_spill,
                "multiprocess_bottleneck": _ROOFS[roof],
                "packed_vmap_floor_us": round(pack_s * 1e6, 3),
                "packed_vmap_samples_per_s": pk_tps,
                "packed_vram_GiB": round(pack_peak / _GIB, 3),
                "l2_thrashing": evicted,
            }
        )

    solo_tps: float = rows[0]["multiprocess_samples_per_s"]
    return {
        "job": single_job.name,
        "device": device.name,
        "dtype": single_job.dtype,
        "locked_batch_size": single_job.batch_size,
        "solo_samples_per_sec_ceiling": solo_tps,
        "optimal_multiprocess_P": best_mp_p,
        "optimal_multiprocess_samples_per_sec": round(best_mp_tps, 2),
        "multiprocess_gain_vs_solo_x": round(best_mp_tps / max(solo_tps, 1e-9), 2),
        "optimal_packed_vmap_P": best_pack_p,
        "optimal_packed_vmap_samples_per_sec": round(best_pack_tps, 2),
        "packed_gain_vs_solo_x": round(best_pack_tps / max(solo_tps, 1e-9), 2),
        "curve": rows,
    }


publish_records("proofline.training_and_concurrency", ConcurrentWorkloadSpec)
