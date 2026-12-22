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

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from proofline._native import microarch as native
from proofline.config import Configuration, current_config, settings, use_config
from proofline.graph.bounds import CompiledDAG, compile_dag
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.phase import Phase
from proofline.graph.trace import require_complete_dag
from proofline.hardware.devices import GPU, _dtype_key, dtype_bytes, parse_device_spec
from proofline.hardware.microarch_policy import MicroarchPolicy, Mix, current_policy

if TYPE_CHECKING:
    import torch

    from proofline._native.graph import Estimate

_GIB: float = float(1024**3)


def spill_bandwidth_bps(device: GPU) -> float:
    """Host link or, for unified RAM, backing storage bandwidth [B/s]."""
    host: float = max(device.host_bw_gbs * 1e9, 1.0)
    return min(host, current_policy().unified_spill_gbs * 1e9) if device.unified_memory else host


def _raw_unit_flops(node: OpNode, policy: MicroarchPolicy | None = None) -> Mix:
    """Classify work by tensor, ALU and SFU units. Node-local costs take priority."""
    if "unit_flops" in node.attrs:
        u: dict[str, float] = node.attrs["unit_flops"]
        return float(u.get("tensor", 0.0)), float(u.get("alu", 0.0)), float(u.get("sfu", 0.0))

    w: float = float(node.W_fwd)
    if w <= 0.0:
        return 0.0, 0.0, 0.0
    policy = policy or current_policy()
    low: str = node.name.lower()
    mix: Mix
    if node.kind in policy.kind_mix:
        mix = policy.kind_mix[node.kind]
    elif node.attrs.get("is_complex"):
        if not (any(tok in low for tok in policy.pure_sfu) or low in ("polar", "angle")):
            return 0.0, w, 0.0
        mix = policy.mix["complex_sfu"]
    elif node.kind in ("gemm", "conv"):
        if "sdpa" not in low and "scaled_dot" not in low:
            return w, 0.0, 0.0
        m: float = float(node.attrs.get("m", 0.0))
        n: float = float(node.attrs.get("n", 0.0))
        if m > 0 and n > 0:
            b_h: float = float(node.attrs.get("b_heads", 1.0))
            softmax: float = min(
                w * policy.attention_softmax_cap, policy.attention_softmax_flops * b_h * m * n
            )
            tc, alu, sfu = policy.mix["softmax"]
            return w - softmax + tc * softmax, alu * softmax, sfu * softmax
        mix = policy.mix["attention"]
    elif "softmax" in low:
        mix = policy.mix["softmax"]
    elif any(tok in low for tok in policy.pure_sfu):
        return 0.0, 0.0, w
    elif any(tok in low for tok in policy.mixed_sfu):
        mix = policy.mix["mixed_sfu"]
    elif node.kind == "reduce" and "norm" in low:
        mix = policy.mix["norm"]
    else:
        return 0.0, w, 0.0
    return mix[0] * w, mix[1] * w, mix[2] * w


def fuse_stage_dag(dag: ComputeDAG) -> ComputeDAG:
    """Fold elementwise chains into producers; preserve the immutable cost inputs."""
    require_complete_dag(dag)
    if dag.notes.get("is_stage_fused"):
        return dag
    policy: MicroarchPolicy = current_policy()
    stage_of: dict[int, int] = {}
    stages: list[OpNode] = []
    operators: list[list[str]] = []
    node: OpNode
    for node in dag.nodes:
        if node.id in stage_of:
            raise ValueError(f"Duplicate DAG node {node.id} in {dag.name!r}")
        try:
            parents: set[int] = {stage_of[p] for p in node.parents}
        except KeyError as exc:
            raise ValueError(
                f"Node {node.id} has missing or forward dependency {exc.args[0]}"
            ) from exc
        low: str = node.name.lower()
        tc, alu, sfu = _raw_unit_flops(node, policy)
        fusible: bool = node.kind == "pointwise" or (
            low in policy.pointwise and node.kind not in ("gemm", "conv", "reduce")
        )
        input_bytes: float = float(node.attrs.get("act_in_bytes", 0.0))
        output_bytes: float = float(node.attrs.get("out_bytes", 0.0))
        stage: OpNode
        if fusible and parents:
            stage = stages[max(parents)]
            stage.W_fwd += node.W_fwd
            stage.W_bwd_dx += node.W_bwd_dx
            stage.W_bwd_dw += node.W_bwd_dw
            stage.remat_flops += node.remat_flops
            units: dict[str, float] = stage.attrs["unit_flops"]
            units["tensor"] += tc
            units["alu"] += alu
            units["sfu"] += sfu
            # A residual consumes other producers, but reads this producer on chip.
            if len(parents) > 1:
                parents.remove(stage.id)
                stage.parents = tuple(sorted(parents.union(stage.parents)))
                stage.attrs["has_fused_ext_merge"] = True
                external: float = max(0.0, input_bytes - stage.attrs["out_bytes"])
                stage.Q_fwd += external
                stage.Q_bwd_store += external
                stage.Q_bwd_remat += external
                stage.attrs["act_in_bytes"] += external
            if output_bytes > 0:
                stage.attrs["out_bytes"] = output_bytes
                stage.act_save_bytes = max(stage.act_save_bytes, node.act_save_bytes)
            stage.requires_grad_in |= node.requires_grad_in
            stage.requires_grad_param |= node.requires_grad_param
        else:
            attrs: dict[str, Any] = dict(node.attrs)
            attrs["unit_flops"] = {"tensor": tc, "alu": alu, "sfu": sfu}
            attrs["act_in_bytes"] = input_bytes
            attrs["out_bytes"] = output_bytes
            stage = OpNode(
                id=len(stages),
                name=node.name,
                kind=node.kind,
                W_fwd=node.W_fwd,
                W_bwd_dx=node.W_bwd_dx,
                W_bwd_dw=node.W_bwd_dw,
                Q_fwd=node.Q_fwd,
                Q_bwd_store=node.Q_bwd_store,
                Q_bwd_remat=node.Q_bwd_remat,
                Q_hk_fwd=node.Q_hk_fwd,
                Q_hk_bwd=node.Q_hk_bwd,
                act_save_bytes=node.act_save_bytes,
                remat_flops=node.remat_flops,
                tau_fwd=node.tau_fwd,
                tau_bwd=node.tau_bwd,
                parents=tuple(sorted(parents)),
                requires_grad_in=node.requires_grad_in,
                requires_grad_param=node.requires_grad_param,
                attrs=attrs,
            )
            stages.append(stage)
            operators.append([])
        stage_of[node.id] = stage.id
        operators[stage.id].append(node.name)
        if low in policy.nonlinear:
            stage.attrs["has_fused_nonlinearity"] = True
    for stage in stages:
        stage.attrs["fused_ops"] = tuple(operators[stage.id])
    return replace(
        dag,
        nodes=stages,
        notes={
            **dag.notes,
            "is_stage_fused": True,
            "raw_nodes": len(dag.nodes),
            "fused_stages": len(stages),
        },
    )


def _stage_row(node: OpNode, policy: MicroarchPolicy) -> native.StageRow:
    """Lower classification and layout once, outside the numeric solve."""
    attrs: dict[str, Any] = node.attrs
    batch: int = 1
    m: int = 0
    n: int = 0
    k: int = 0
    if node.kind == "gemm":
        k = int(attrs.get("k", 0) or 0)
        if "m" in attrs and "n" in attrs:
            batch = max(1, int(attrs.get("batch", 1)))
            m, n = max(1, int(attrs["m"])), max(1, int(attrs["n"]))
    elif node.kind == "conv" and all(key in attrs for key in ("batch", "h_out", "w_out", "c_out")):
        m = max(1, int(attrs["batch"]) * int(attrs["h_out"]) * int(attrs["w_out"]))
        n = max(1, int(attrs["c_out"]))
    params: float = float(attrs.get("param_bytes", 0.0))
    act: float = float(attrs.get("act_in_bytes", 0.0))
    out: float = float(attrs.get("out_bytes", 0.0))
    working_set: float = act + out + params
    if working_set <= 0:
        working_set = max(node.Q_fwd, node.Q_hk_fwd)
    barrier: bool = node.kind in policy.barriers
    if node.kind == "reduce" and out >= policy.local_output_fraction * act:
        low: str = node.name.lower()
        if any(tok in low for tok in policy.local_reductions):
            barrier = False
    tc, alu, sfu = _raw_unit_flops(node, policy)
    return (
        tc,
        alu,
        sfu,
        params,
        working_set,
        node.act_save_bytes,
        batch,
        m,
        n,
        k,
        node.kind in ("gemm", "conv"),
        barrier,
    )


def _effective_tc_dtype(device: GPU, dtype: str) -> str:
    policy: MicroarchPolicy = current_policy()
    k: str = _dtype_key(dtype)
    fallback: str = "fp16" if device.arch in policy.fp16_fallback_arches else "fp32"
    if k == "bf16" and not device.supports_bf16:
        return fallback
    if (k in policy.fp8_formats and not device.supports_fp8) or (
        k in policy.fp4_formats and not device.supports_fp4
    ):
        return "bf16" if device.supports_bf16 else fallback
    return k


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
    _plan: native.Plan = field(repr=False)
    _config: Configuration = field(repr=False)

    def evaluate(
        self, device: GPU, phase: str = "fwd", dtype: str | None = None, kv_cache_gb: float = 0.0
    ) -> dict[str, Any]:
        if self._config is current_config():
            return self._evaluate(device, phase, dtype, kv_cache_gb)
        with use_config(self._config):
            return self._evaluate(device, phase, dtype, kv_cache_gb)

    def _evaluate(
        self, device: GPU, phase: str, dtype: str | None, kv_cache_gb: float
    ) -> dict[str, Any]:
        scope: Phase = Phase.parse(phase)
        forward: bool = scope is Phase.FORWARD
        policy: MicroarchPolicy = current_policy()
        dt: str = _dtype_key(dtype if dtype is not None else self.graph.dtype)
        eff_dt: str = _effective_tc_dtype(device, dt)
        element_bytes: int = max(1, math.ceil(dtype_bytes(eff_dt)))
        n_sm: int = max(1, int(device.sm_count))
        on_chip: float = max((device.smem_per_sm_kb + device.tmem_per_sm_kb) * 1024, 1024.0)
        usable_vram_bytes: float = max(
            device.usable_vram_bytes(frac_cap=policy.usable_fraction), 1.0
        )
        ev: Estimate = self.graph.estimate(device, scope)
        machine: native.Machine = native.Machine(
            tensor_rate=device.peak_flops(eff_dt),
            alu_rate=device.peak_flops("fp32"),
            sfu_rate=device.sfu_flops(),
            bandwidth=device.BW,
            l2_bandwidth=(device.l2_bw_gbs or 0.0) * 1e9,
            spill_bandwidth=spill_bandwidth_bps(device),
            fabric_bandwidth=max(1.0, (device.interconnect_bw_gbs or device.host_bw_gbs) * 1e9),
            usable_bytes=usable_vram_bytes,
            l2_bytes=device.l2_bytes,
            on_chip_bytes=on_chip,
            sms=n_sm,
            cluster_size=max(1, device.cluster_max_sms),
            array_width=device.mxu_dim,
            launch_us=device.tau_graph * 1e6,
            grid_sync_us=device.tau_grid_sync_us,
            cluster_sync_us=device.tau_cluster_sync_us,
        )
        workload: native.Scenario = native.Scenario(
            traffic=ev.minimum_io,
            serial_steps=ev.steps,
            params=self.params,
            inputs=self.inputs,
            outputs=self.outputs,
            cache=max(0.0, float(kv_cache_gb)) * _GIB,
            work_scale=1 if forward else policy.training_work,
            sync_scale=1 if forward else policy.training_syncs,
            param_copies=1 if forward else policy.training_param_copies,
            spill_transfers=1 if forward else policy.training_spill_transfers,
            tile_side=policy.tile_side(on_chip, element_bytes),
            split_depth=policy.split_depth,
            split_occupancy=policy.split_occupancy,
        )
        cost: native.Estimate = self._plan.evaluate(machine, workload)
        sync_us: float = cost.serial_us + cost.sync_us
        walls: dict[str, float] = {
            "wave_compute": cost.wave_us,
            "tensor_core": cost.tensor_us,
            "alu": cost.alu_us,
            "sfu": cost.sfu_us,
            "memory": cost.memory_us,
            "grid_sync" if cost.sync_us > 0 else "serial": sync_us,
            "pcie_offload": cost.spill_us,
        }
        dominant_wall: str = max(walls, key=walls.__getitem__)
        floor: float = walls[dominant_wall]
        return {
            "model": self.graph.name,
            "device": device.name,
            "arch": device.arch,
            "dtype": dt,
            "effective_tc_dtype": eff_dt,
            "phase": phase,
            "n_stages": self.graph.n_nodes,
            "raw_ops": self.raw_ops,
            "T_microarch_floor_us": floor,
            "T_abs_roofline_us": ev.floor * 1e6,
            "T_three_unit_us": max(cost.tensor_us, cost.alu_us, cost.sfu_us),
            "T_wave_compute_us": cost.wave_us,
            "T_tc_us": cost.tensor_us,
            "T_alu_us": cost.alu_us,
            "T_sfu_us": cost.sfu_us,
            "T_mem_us": cost.memory_us,
            "T_mem_l2_us": cost.l2_us,
            "T_serial_us": cost.serial_us,
            "T_sync_us": cost.sync_us,
            "T_sync_and_serial_us": sync_us,
            "T_offload_us": cost.spill_us,
            "T_multichip_comm_us": cost.fabric_us,
            "vram_gb": float(device.vram_gb),
            "usable_vram_gb": usable_vram_bytes / _GIB,
            "required_mem_gb": cost.required / _GIB,
            "fits_in_vram": cost.spill == 0,
            "spill_gb": cost.spill / _GIB,
            "spill_transfers": 1 if forward else policy.training_spill_transfers,
            "min_chips_no_offload": int(cost.chips),
            "dominant_wall": dominant_wall,
            "wave_efficiency": cost.wave_efficiency,
            "sm_count": n_sm,
            "onchip_sm_kb": on_chip / 1024.0,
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
    fused: ComputeDAG = fuse_stage_dag(dag)
    policy: MicroarchPolicy = current_policy()
    return CompiledMicroarch(
        compile_dag(fused),
        int(fused.notes.get("raw_nodes", len(fused.nodes))),
        float(fused.param_bytes),
        float(fused.input_bytes),
        float(fused.output_bytes),
        native.Plan([_stage_row(node, policy) for node in fused.nodes]),
        current_config(),
    )


def evaluate_microarch_dag(
    dag: ComputeDAG,
    device: GPU,
    phase: str = "fwd",
    dtype: str | None = None,
    kv_cache_gb: float = 0.0,
) -> dict[str, Any]:
    """Evaluate once. For repeated hardware or phase sweeps, use compile_microarch."""
    return compile_microarch(dag).evaluate(device, phase, dtype, kv_cache_gb)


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
) -> dict[str, Any]:
    """Compute microarchitecture-aware 5-wall latency report for a model or ComputeDAG."""
    dev: GPU = gpu or parse_device_spec(settings("analysis")["gpu"])[0]
    dtype = dtype or settings("analysis")["dtype"]
    if isinstance(model_or_dag, ComputeDAG):
        dag = model_or_dag
    else:
        if sample_input is None:
            raise ValueError("sample_input is required when passing a torch.nn.Module")
        from proofline.graph.autodiff_bounds import dag_from_torch_module

        dag = dag_from_torch_module(model_or_dag, sample_input, dtype=dtype, gpu=dev)
    return evaluate_microarch_dag(dag, dev, phase=phase, dtype=dtype, kv_cache_gb=kv_cache_gb)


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

    rows: list[dict[str, Any]] = []
    for dev in gpu_list:
        dag = dag_from_torch_module(model, sample_input, dtype=dtype, gpu=dev)
        rows.append(
            evaluate_microarch_dag(dag, dev, phase=phase, dtype=dtype, kv_cache_gb=kv_cache_gb)
        )
    return rows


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
