"""
microarch -- Microarchitecture-Aware Multi-Hardware Formal Roofline (Proofline v4).

Models five physical hardware walls on a unified stage-fused ComputeDAG:
  Wall 1 (SM Wave Quantization): CTA grid count N_cta bounded by SMEM+TMEM/RegFile,
      wave efficiency eta_wave = N_cta / (ceil(N_cta / N_sm) * N_sm).
  Wall 2 (Three-Unit Execution Roofs): Splits FLOPs into Tensor Core (W_tc / F_tc),
      FP32 ALU (W_alu / F_alu), and SFU (W_sfu / F_sfu).
  Wall 3 (Three-Level Memory + SM Occupancy Tiling): On-chip SMEM+TMEM tile capacity,
      L2 residency check (working_set <= l2_bytes), and HBM / L2 bandwidth roofs.
  Wall 4 (Inter-SM Grid Sync vs. Cluster DSM Ceiling): Stages exceeding
      onchip_capacity * cluster_max_sms pay tau_grid_sync_us; cluster-resident
      stages pay tau_cluster_sync_us (when cluster_max_sms > 1); CTA-resident pay 0.
  Wall 5 (Memory Capacity): overflow incurs host transfers or extra fabric traffic.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from proofline._native import microarch as native
from proofline._native import silicon
from proofline.config import Configuration, current_config, settings, use_config
from proofline.graph.bounds import _PHASES, CompiledDAG, compile_dag
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.l1_contracts import ScheduleSpec
from proofline.graph.output_mapping import remap_outputs
from proofline.graph.phase import Phase
from proofline.graph.trace import require_complete_dag
from proofline.hardware.arch_specs import native_architecture
from proofline.hardware.devices import GPU, _dtype_key, parse_device_spec
from proofline.hardware.memory_tier import CacheRegime
from proofline.hardware.microarch_policy import MicroarchPolicy, Mix, current_policy

if TYPE_CHECKING:
    import torch


_GIB: float = float(1024**3)


def spill_bandwidth_bps(device: GPU) -> float:
    """Host link or, for unified RAM, backing storage bandwidth [B/s]."""
    return device.resource_profile().spill_bandwidth(current_policy().unified_spill_gbs * 1e9)


def _compile_policy() -> silicon.Policy:
    return silicon.Policy(current_policy())


def _raw_unit_flops(node: OpNode, policy: MicroarchPolicy | None = None) -> Mix:
    compiled: silicon.Policy = (
        current_config().memoize(_compile_policy) if policy is None else silicon.Policy(policy)
    )
    return compiled.classify(node)


def _project(dag: ComputeDAG) -> tuple[ComputeDAG, silicon.Demand]:
    require_complete_dag(dag)
    already_fused: bool = bool(dag.notes.get("is_stage_fused"))
    policy: silicon.Policy = current_config().memoize(_compile_policy)
    stages, stage_of, demand = policy.project(dag.nodes, OpNode, already_fused)
    if already_fused:
        return dag, demand
    return replace(
        dag,
        nodes=stages,
        notes={
            **remap_outputs(dag.notes, stage_of),
            "stage_by_raw_id": stage_of,
            "is_stage_fused": True,
            "raw_nodes": len(dag.nodes),
            "fused_stages": len(stages),
        },
    ), demand


def fuse_stage_dag(dag: ComputeDAG) -> ComputeDAG:
    """Fold elementwise chains into producers and project observable output identities."""
    if dag.notes.get("is_stage_fused"):
        require_complete_dag(dag)
        return dag
    return _project(dag)[0]


def _effective_tc_dtype(device: GPU, dtype: str) -> str:
    return (
        current_config()
        .memoize(_compile_policy)
        .effective_format(device.resource_profile(), _dtype_key(dtype))
    )


@dataclass(frozen=True, slots=True)
class CompiledMicroarch:
    """Stage demands and fusion policy pinned at compile time.

    Sweep compute capacity or cache pressure without walking the Python nodes.
    Re-trace when tensor shapes, fusion, or a tracing-time tile budget change.
    """

    graph: CompiledDAG
    raw_ops: int
    params: float
    inputs: float
    outputs: float
    _plan: silicon.Demand = field(repr=False)
    _config: Configuration = field(repr=False)

    def evaluate(
        self,
        device: GPU,
        phase: str = "fwd",
        dtype: str | None = None,
        kv_cache_gb: float = 0.0,
        *,
        cache_regime: CacheRegime = "cold",
        schedule: ScheduleSpec | None = None,
    ) -> dict[str, Any]:
        if self._config is current_config():
            return self._evaluate(
                device, phase, dtype, kv_cache_gb, cache_regime=cache_regime, schedule=schedule
            )
        with use_config(self._config):
            return self._evaluate(
                device, phase, dtype, kv_cache_gb, cache_regime=cache_regime, schedule=schedule
            )

    def _evaluate(
        self,
        device: GPU,
        phase: str,
        dtype: str | None,
        kv_cache_gb: float,
        *,
        cache_regime: CacheRegime = "cold",
        schedule: ScheduleSpec | None = None,
    ) -> dict[str, Any]:
        dt: str = _dtype_key(dtype if dtype is not None else self.graph.dtype)
        compiled_policy = self._config.memoize(_compile_policy)
        req = self._request(device)
        phase_id = _PHASES[Phase.parse(phase)]
        result: silicon.Result = compiled_policy.evaluate(
            req,
            phase_id,
            dt,
            float(kv_cache_gb) * _GIB,
        )
        sched_cost: native.Estimate | None = None
        if schedule is not None and hasattr(compiled_policy, "evaluate_schedule") and hasattr(native, "ScheduleConfig"):
            t_m, t_n, t_k = schedule.default_tile or (0, 0, 0)
            smem_req = max(schedule.smem_per_cta_bytes.values(), default=0)
            cfg = native.ScheduleConfig(
                tile_m=float(t_m),
                tile_n=float(t_n),
                tile_k=float(t_k),
                split_k=int(schedule.default_split_k),
                stream_k=bool(schedule.stream_k),
                smem_per_cta_bytes=float(smem_req),
                regs_per_cta_bytes=0.0,
                allow_sfu_emulation=bool(schedule.allow_sfu_emulation),
                cross_stage_concurrent=bool(schedule.cross_stage_concurrent),
                apply_mxu_padding=bool(schedule.apply_mxu_padding),
            )
            sched_cost = compiled_policy.evaluate_schedule(
                req, phase_id, dt, float(kv_cache_gb) * _GIB, cfg
            )
        return self._report(
            device, phase, dt, result, cache_regime=cache_regime, sched_cost=sched_cost
        )

    def _request(self, device: GPU) -> silicon.Row:
        return (
            self.graph._plan,
            self._plan,
            self.inputs,
            self.params,
            self.outputs,
            device.resource_profile(),
            native_architecture(device).sfu_fp32_ratio if device.F_sfu is None else 0.0,
            _dtype_key(self.graph.dtype),
        )

    def sweep(
        self,
        devices: Sequence[GPU],
        phase: str = "fwd",
        dtype: str | None = None,
        kv_cache_gb: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Evaluate a fixed cost snapshot across multiple resource profiles in one batch."""
        with use_config(self._config):
            dt: str = _dtype_key(dtype if dtype is not None else self.graph.dtype)
            return _compare([(self, device) for device in devices], phase, dt, kv_cache_gb)

    def _report(
        self,
        device: GPU,
        phase: str,
        dt: str,
        result: silicon.Result,
        *,
        cache_regime: CacheRegime = "cold",
        sched_cost: native.Estimate | None = None,
    ) -> dict[str, Any]:
        policy: MicroarchPolicy = current_policy()
        cost: native.Estimate = result.cost
        sync_us: float = cost.serial_us + cost.sync_us
        usable_vram_bytes: float = result.usable_bytes
        uncond_cold: float = float(getattr(cost, "uncond_cold_floor_us", result.floor_us))
        uncond_warm: float = float(getattr(cost, "uncond_warm_floor_us", uncond_cold))
        uncond_floor: float = uncond_warm if cache_regime == "warm" else uncond_cold
        alu_sfu_farkas: float = float(
            getattr(cost, "alu_sfu_farkas_us", max(cost.alu_us, cost.sfu_us))
        )
        ktier_cold: float = float(getattr(cost, "ktier_cold_us", cost.memory_us))
        ktier_warm: float = float(getattr(cost, "ktier_warm_us", cost.l2_us))
        sched_est: native.Estimate = sched_cost if sched_cost is not None else cost
        sched_floor: float = float(getattr(sched_est, "sched_floor_us", result.floor_us))
        floor: float = uncond_floor
        if cache_regime == "warm":
            walls = [
                ("tensor_core", float(getattr(cost, "mixed_tc_us", cost.tensor_us))),
                ("sfu" if alu_sfu_farkas > float(getattr(cost, "mixed_alu_us", cost.alu_us)) + 1e-12 else "alu", alu_sfu_farkas),
                ("memory", ktier_warm),
                ("serial", cost.serial_us),
                ("pcie_offload", cost.spill_us),
            ]
            dom_wall = max(walls, key=lambda kv: kv[1])[0]
        else:
            dom_wall = result.dominant_wall
        return {
            "model": self.graph.name,
            "device": device.name,
            "arch": device.arch,
            "dtype": dt,
            "effective_tc_dtype": result.effective_format,
            "phase": phase,
            "cache_regime": cache_regime,
            "n_stages": self.graph.n_nodes,
            "raw_ops": self.raw_ops,
            "T_microarch_floor_us": floor,
            "T_uncond_floor_us": uncond_floor,
            "T_uncond_cold_floor_us": uncond_cold,
            "T_uncond_warm_floor_us": uncond_warm,
            "T_sched_floor_us": sched_floor,
            "T_schedule_floor_us": sched_floor,
            "T_sched_wave_us": sched_est.wave_us,
            "T_abs_roofline_us": result.absolute_seconds * 1e6,
            "T_three_unit_us": max(float(getattr(cost, "mixed_tc_us", cost.tensor_us)), alu_sfu_farkas),
            "T_alu_sfu_farkas_us": alu_sfu_farkas,
            "T_wave_compute_us": sched_est.wave_us,
            "T_tc_us": cost.tensor_us,
            "T_alu_us": cost.alu_us,
            "T_sfu_us": cost.sfu_us,
            "T_mem_us": cost.memory_us,
            "T_mem_l2_us": cost.l2_us,
            "T_ktier_cold_us": ktier_cold,
            "T_ktier_warm_us": ktier_warm,
            "T_serial_us": cost.serial_us,
            "T_sync_us": sched_est.sync_us,
            "T_sync_and_serial_us": sync_us,
            "T_offload_us": cost.spill_us,
            "T_uncond_spill_us": float(getattr(cost, "uncond_spill_us", cost.spill_us)),
            "T_multichip_comm_us": cost.fabric_us,
            "vram_gb": float(device.vram_gb),
            "usable_vram_gb": usable_vram_bytes / _GIB,
            "required_mem_gb": cost.required / _GIB,
            "fits_in_vram": cost.spill == 0,
            "spill_gb": cost.spill / _GIB,
            "spill_transfers": 1 if Phase.parse(phase) is Phase.FORWARD else result.spill_transfers,
            "min_chips_no_offload": int(cost.chips),
            "dominant_wall": dom_wall,
            "wave_efficiency": sched_est.wave_efficiency,
            "mxu_ws_efficiency": float(getattr(cost, "mxu_ws_efficiency", cost.wave_efficiency)),
            "schedule_feasible": bool(getattr(sched_est, "schedule_feasible", True)),
            "sm_count": max(1, int(device.sm_count)),
            "onchip_sm_kb": result.on_chip_bytes / 1024.0,
            "l2_mb": device.l2_bytes / 1e6,
            "l2_resident": cost.l2_resident,
            "working_set_mb": cost.working_set / 1e6,
            "unique_param_bytes": self.params,
            "total_param_bytes": cost.total_params,
            "param_reuse_factor": cost.total_params / max(self.params, 1.0),
            "grid_sync_stages": cost.grid_syncs,
            "cluster_dsm_stages": cost.cluster_syncs,
            "W_tc_GFLOP": cost.tensor / 1e9,
            "W_alu_GFLOP": cost.alu / 1e9,
            "W_sfu_GFLOP": cost.sfu / 1e9,
            "advice": _advice(cost, device, policy, dt, usable_vram_bytes, floor),
        }


def compile_microarch(dag: ComputeDAG) -> CompiledMicroarch:
    """Lower once; subsequent evaluations use two native immutable plans."""
    fused, demand = _project(dag)
    return CompiledMicroarch(
        compile_dag(fused),
        int(fused.notes.get("raw_nodes", len(fused.nodes))),
        float(fused.param_bytes),
        float(fused.input_bytes),
        float(fused.output_bytes),
        demand,
        current_config(),
    )


def evaluate_microarch_dag(
    dag: ComputeDAG,
    device: GPU,
    phase: str = "fwd",
    dtype: str | None = None,
    kv_cache_gb: float = 0.0,
    *,
    cache_regime: CacheRegime = "cold",
    schedule: ScheduleSpec | None = None,
) -> dict[str, Any]:
    """Evaluate once. For repeated hardware or phase sweeps, use compile_microarch."""
    return compile_microarch(dag).evaluate(
        device, phase, dtype, kv_cache_gb, cache_regime=cache_regime, schedule=schedule
    )


def _advice(
    cost: native.Estimate,
    device: GPU,
    policy: MicroarchPolicy,
    dt: str,
    usable_vram_bytes: float,
    t_microarch_floor_us: float,
) -> list[str]:
    advice: list[str] = []
    if cost.spill > 0:
        if getattr(device, "unified_memory", False):
            advice.append(
                f"Unified memory overflow ({cost.required / _GIB:.2f} GiB > {usable_vram_bytes / _GIB:.2f} GiB usable on "
                f"{device.vram_gb:.1f} GiB); NVMe swap adds {cost.spill_us / 1e3:.2f} ms/step or shard across "
                f">={int(cost.chips)} nodes."
            )
        else:
            advice.append(
                f"VRAM overflow ({cost.required / _GIB:.2f} GiB > {usable_vram_bytes / _GIB:.2f} GiB usable on "
                f"{device.vram_gb:.1f} GiB); host offload adds {cost.spill_us / 1e3:.2f} ms/step or shard across "
                f">={int(cost.chips)} chips (interconnect comm ~{cost.fabric_us:.1f} us)."
            )
    if cost.wave_efficiency < policy.wave_advice:
        advice.append(
            f"SM wave quantization efficiency={cost.wave_efficiency:.2f} on {device.sm_count} SMs; "
            "pad/increase batch or hidden dim to fill full SM waves."
        )
    if cost.sfu_us >= policy.sfu_advice * t_microarch_floor_us and cost.sfu_us > 0.0:
        advice.append("SFU-bound (exp/rsqrt/softmax/gelu); fuse or approximate activations.")
    if cost.grid_syncs > 0:
        advice.append(
            f"{cost.grid_syncs} stage(s) exceed cluster DSM ({cost.cluster_capacity / 1024:.0f} KB) "
            f"and require cross-SM grid sync ({device.tau_grid_sync_us:.2f} us/stage)."
        )
    if cost.l2_resident:
        advice.append(
            f"Working set ({cost.working_set / 1e6:.2f} MB) fits in L2 ({device.l2_bytes / 1e6:.1f} MB); "
            "persistent L2-resident kernels can avoid HBM traffic."
        )
    if dt == "bf16" and not device.supports_bf16:
        advice.append(
            f"{device.name} ({device.arch}) lacks native BF16 tensor cores; falls back to FP16/FP32."
        )
    if device.supports_fp4:
        advice.append(
            f"{device.name} ({device.arch}) supports FP4 tensor cores for further weight/compute compression."
        )

    return advice


def microarch_report(
    model_or_dag: torch.nn.Module | ComputeDAG,
    sample_input: Any = None,
    gpu: GPU | None = None,
    dtype: str | None = None,
    phase: str = "fwd",
    kv_cache_gb: float = 0.0,
    *,
    cache_regime: CacheRegime = "cold",
    schedule: ScheduleSpec | None = None,
) -> dict[str, Any]:
    """Compute microarchitecture-aware latency report (unconditional + schedule-conditioned)."""
    dev: GPU = gpu or parse_device_spec(settings("analysis")["gpu"])[0]
    dtype = dtype or settings("analysis")["dtype"]
    if isinstance(model_or_dag, ComputeDAG):
        dag = model_or_dag
    else:
        if sample_input is None:
            raise ValueError("sample_input is required when passing a torch.nn.Module")
        from proofline.graph.autodiff_bounds import dag_from_torch_module

        dag = dag_from_torch_module(model_or_dag, sample_input, dtype=dtype, gpu=dev)
    return evaluate_microarch_dag(
        dag,
        dev,
        phase=phase,
        dtype=dtype,
        kv_cache_gb=kv_cache_gb,
        cache_regime=cache_regime,
        schedule=schedule,
    )


def compare_hardware(
    model: torch.nn.Module,
    sample_input: Any,
    gpus: Sequence[str | GPU] | None = None,
    dtype: str | None = None,
    phase: str = "fwd",
    kv_cache_gb: float = 0.0,
) -> list[dict[str, Any]]:
    """Compare microarchitecture-aware lower bounds across multiple hardware targets."""
    from proofline.graph.autodiff_bounds import dag_from_torch_module

    dtype = dtype or settings("analysis")["dtype"]
    specs: Sequence[str | GPU] = gpus if gpus is not None else current_policy().comparison
    gpu_list: list[GPU] = []
    for spec in specs:
        try:
            dev, count = parse_device_spec(spec)
        except KeyError as exc:
            raise ValueError(f"Unknown GPU preset {spec!r}") from exc
        if count != 1:
            raise ValueError(f"compare_hardware expects individual devices, received {spec!r}")
        gpu_list.append(dev)

    # Tracing is a host operation; the tiled-traffic bound can depend on the
    # device used for capture. Preserve one plan per target in request order.
    batch: list[tuple[CompiledMicroarch, GPU]] = [
        (
            compile_microarch(dag_from_torch_module(model, sample_input, dtype=dtype, gpu=dev)),
            dev,
        )
        for dev in gpu_list
    ]
    return _compare(batch, phase, _dtype_key(dtype), kv_cache_gb)


def _compare(
    batch: list[tuple[CompiledMicroarch, GPU]],
    phase: str,
    dtype: str,
    kv_cache_gb: float,
) -> list[dict[str, Any]]:
    if not batch:
        return []
    requests: list[silicon.Row] = [plan._request(device) for plan, device in batch]
    results: list[silicon.Result] = (
        current_config()
        .memoize(_compile_policy)
        .compare(requests, _PHASES[Phase.parse(phase)], dtype, float(kv_cache_gb) * _GIB)
    )
    return [
        plan._report(device, phase, dtype, result)
        for (plan, device), result in zip(batch, results, strict=True)
    ]


def print_hardware_compare(
    rows: Sequence[dict[str, Any]],
    title: str | None = None,
    show_advice: bool = False,
) -> None:
    """Pretty-print cross-hardware microarchitecture comparison table."""
    if title:
        print(title)
    print(
        f"{'Device':17} {'Arch':7} {'SMs':>4} {'VRAM':>6} {'Fit?':>4} {'Offload(ms)':>11} "
        f"{'T_uArch(us)':>10} {'T_wave(us)':>10} {'T_mem(us)':>10} {'WaveEff':>7} "
        f"{'L2?':>4} {'Chips':>5} {'DominantWall':13}"
    )
    print("-" * 120)
    row: dict[str, Any]
    for row in rows:
        fit: str = "yes" if row["fits_in_vram"] else "NO"
        l2: str = "yes" if row["l2_resident"] else "no"
        print(
            f"{row['device']:17} {row['arch']:7} {row['sm_count']:4d} {row['vram_gb']:5.0f}G "
            f"{fit:4} {row['T_offload_us'] / 1e3:11.2f} {row['T_microarch_floor_us']:10.2f} "
            f"{row['T_wave_compute_us']:10.2f} {row['T_mem_us']:10.2f} "
            f"{row['wave_efficiency'] * 100:6.1f}% {l2:4} {row['min_chips_no_offload']:5d} "
            f"{row['dominant_wall']:13}"
        )
        if show_advice:
            for advice in row.get("advice") or ():
                print(f"    -> {advice}")
