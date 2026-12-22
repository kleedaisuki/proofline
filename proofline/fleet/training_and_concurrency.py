"""
training_and_concurrency -- Full 6-Stage Training Step Saturation Planner, Multi-Program /
                            Multi-Seed Concurrent Roofline Lower Bounds, Residual GPU Envelopes,
                            and Formal Z3 + Lean 4 Multi-Stream Conservation Proofs.

Addresses two coupled real-world questions under an explicit idealized roofline/scheduling model:
  1. Single-Job Training Saturation (`analyze_training_saturation`):
     - Full 6-stage training step model: Forward + Backward (dX/dW) + Saved-Activation/Remat +
       Gradient Clipping + Optimizer State Update (`AdamW` fused vs unfused, 8-bit, SGD) +
       Host-to-Device (`H2D`) Data Pipeline overlap.
     - Exact linear VRAM budget `V_static(params, grads, master_fp32, opt_states) + B * A_sample`:
       computes maximum safe micro-batch `B_max_vram_store` / `B_max_vram_remat` (avoiding WDDM
       shared-memory PCIe paging), compute-saturating micro-batch `B_saturation`, net throughput
       gain/loss of activation checkpointing, optimal `grad_accum_steps`, and minimum DataLoader
       throughput required to prevent GPU starvation.
  2. Multi-Program / Multi-Seed Concurrent Execution (`analyze_concurrent_workloads`,
     `sweep_optimal_job_packing`, `residual_gpu_envelope`, `prove_concurrent_makespan_z3`,
     `emit_concurrent_lean4_certificate`):
     - Models `P` homogeneous or heterogeneous workloads sharing one GPU's Tensor Cores, FP32 ALUs,
       SFUs, HBM bandwidth, L2 cache capacity, VRAM capacity, and PCIe link.
     - Captures orthogonal compute+memory overlap (`T_conc < sum T_solo`), same-unit contention,
       L2 cache co-residency vs cross-job eviction cliff, VRAM sum-overflow PCIe paging cliff
       (`concurrent_slower_than_serial`), and multi-process vs single-process `vmap` / shared-weight
       packing (`P*` optimal concurrency when scientific fairness locks single-job `batch_size`).
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

from proofline._native import training
from proofline.config import settings
from proofline.fleet.batch import infer_leading_batch
from proofline.fleet.concurrent_certificates import (
    emit_concurrent_lean4_certificate,
    prove_concurrent_makespan_z3,
)
from proofline.fleet.packing import (
    ConcurrentWorkloadSpec,
    analyze_concurrent_workloads,
    default_device,
    sweep_optimal_job_packing,
)
from proofline.fleet.packing import host_bw_gbs as _host_bw_gbs
from proofline.fleet.post_training import (
    analyze_diffusion_generation,
    analyze_grpo_step,
    analyze_lora_training,
)
from proofline.fleet.training_policy import (
    Concurrency,
    Optimizer,
    Saturation,
    concurrency,
    optimizers,
    plan_devices,
    plan_dtype,
    saturation,
)
from proofline.graph.phase import Phase
from proofline.graph.trace import require_complete_report
from proofline.hardware.devices import GPU, dtype_bytes
from proofline.serving.llm_moe import LLMConfig, LLMQuantSpec, analyze_llm_generation

__all__ = [
    "ConcurrentWorkloadSpec", "analyze_concurrent_workloads", "analyze_diffusion_generation",
    "analyze_grpo_step", "analyze_lora_training", "analyze_training_saturation",
    "emit_concurrent_lean4_certificate", "prove_concurrent_makespan_z3",
    "residual_gpu_envelope", "sweep_optimal_job_packing", "workload_from_llm", "workload_from_module",
]

if TYPE_CHECKING:
    from torch import nn


def _dag_saved_act_bytes(dag: Any, phase: str = "train") -> float:
    if phase == "forward":
        return max(
            (float(n.act_save_bytes) + float(n.attrs.get("out_bytes", 0.0)) for n in dag.nodes),
            default=float(dag.input_bytes + dag.output_bytes),
        )
    return sum(float(n.act_save_bytes) for n in dag.nodes if (n.requires_grad_in or n.requires_grad_param))


def _dag_train_eager_s(dag: Any, ev_store: dict[str, Any], device: GPU) -> float:
    n_bwd_launches = sum(
        (1 if n.requires_grad_in else 0) + (1 if n.requires_grad_param else 0)
        for n in dag.nodes
    )
    return float(ev_store["T_stage_floor_us"]) * 1e-6 + float(len(dag.nodes) + n_bwd_launches) * float(device.eager_tau)


def _opt_bytes_and_traffic_per_param(
    optimizer: str,
    elem_bytes: float,
    mixed_precision_master_fp32: bool,
) -> tuple[float, float, float]:
    """Return `(opt_state_vram_B_per_param, compulsory_step_hbm_B_per_param, alu_flops_per_param)`."""
    name: str = optimizer.lower().strip()
    rule: Optimizer = optimizers[name] if name in optimizers else optimizers["default"]
    return rule.costs(elem_bytes, mixed_precision_master_fp32)


def workload_from_module(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | None = None,
    *,
    name: str | None = None,
    dtype: Any = None,
    phase: str = "train",
    optimizer: str | None = None,
    fused_optimizer: bool | None = None,
    grad_accum_steps: int | None = None,
    mixed_precision_master_fp32: bool | None = None,
) -> ConcurrentWorkloadSpec:
    """Build a zero-GPU `ConcurrentWorkloadSpec` directly from a PyTorch `nn.Module`."""

    from proofline.graph.autodiff_bounds import (
        dag_from_torch_module,
        evaluate_dag_bounds,
    )
    from proofline.graph.meter import _parse_dtype, report_from_dag
    from proofline.hardware.microarch import _raw_unit_flops

    device = gpu or default_device()
    if dtype is None:
        dtype = settings("analysis")["dtype"]
    if fused_optimizer is None:
        fused_optimizer = settings("fleet_api")["workload_fused_optimizer"]
    if grad_accum_steps is None:
        grad_accum_steps = settings("legacy")["grad_accum"]
    if mixed_precision_master_fp32 is None:
        mixed_precision_master_fp32 = settings("fleet_api")["mixed_precision_master_fp32"]
    tdt = _parse_dtype(dtype)
    dt_str = str(tdt).replace("torch.", "")
    b_elem = float(dtype_bytes(dt_str))
    is_fp32_compute = dt_str in ("float32", "fp32", "float64", "fp64")


    policy: Concurrency = concurrency()
    selected: Phase = Phase.parse(phase)
    if selected is Phase.FORWARD:
        phase = "forward"
    dag = dag_from_torch_module(
        model, example_input, dtype=tdt, gpu=device, input_requires_grad=(phase != "forward")
    )
    m_rep: dict[str, Any] = report_from_dag(dag, device, dtype=tdt)
    require_complete_report(m_rep)
    ev = evaluate_dag_bounds(dag, device, phase=selected.value)

    b_sz: int = infer_leading_batch(example_input)

    # 3-unit FLOP split across forward (+ backward if training)
    w_tc = 0.0
    w_alu = 0.0
    w_sfu = 0.0
    occ_sum = 0.0
    occ_cnt = 0
    n_sm = max(1, int(device.sm_count))

    for node in dag.nodes:
        ntc, nalu, nsfu = _raw_unit_flops(node)
        mult = 1.0
        if phase != "forward" and node.W_fwd > 0:
            bwd_w = (node.W_bwd_dx if node.requires_grad_in else 0.0) + node.W_bwd_dw
            mult = 1.0 + (bwd_w / max(node.W_fwd, 1e-12))
        if is_fp32_compute:
            # Pure IEEE FP32 GEMM/Conv executes on FP32 SIMT/ALU pipelines (`F_fp32`), not BF16 Tensor Cores
            w_alu += (ntc + nalu) * mult
            w_sfu += nsfu * mult
        else:
            w_tc += ntc * mult
            w_alu += nalu * mult
            w_sfu += nsfu * mult

        if node.kind == "gemm" and all(k in node.attrs for k in ("m", "n")):
            ctas = math.ceil(int(node.attrs["m"]) / policy.gemm_tile) * math.ceil(int(node.attrs["n"]) / policy.gemm_tile) * int(node.attrs.get("batch", 1))
            occ_sum += min(1.0, float(ctas) / float(n_sm))
            occ_cnt += 1

    mean_occ = (occ_sum / occ_cnt) if occ_cnt > 0 else 1.0

    p_trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    p_total = sum(int(p.numel()) for p in model.parameters())
    buf_bytes = sum(int(b.numel()) * int(b.element_size()) for b in model.buffers())
    n_param_tensors = sum(1 for p in model.parameters() if p.requires_grad)

    q_fwd_total = float(m_rep["Q_fused_MB"]) * 1e6
    q_l2_hit = float(m_rep["repeated_param_MB"]) * 1e6 if bool(m_rep["l2_recurrent_resident"]) else 0.0
    q_fwd_cold = max(0.0, q_fwd_total - q_l2_hit)
    l2_ws = float(p_total) * b_elem + max(0.0, q_fwd_cold * policy.activation_fraction)

    if phase == "forward":
        q_hbm_cold = q_fwd_cold
        q_l2_reused = q_l2_hit
        q_shared_w = float(p_total) * b_elem
        peak_vram = float(p_total) * b_elem + float(buf_bytes) + _dag_saved_act_bytes(dag, "forward")
        shared_static_vram = float(p_total) * b_elem + float(buf_bytes)
        q_pcie = 0.0 if getattr(device, "unified_memory", False) else float(dag.input_bytes)
        t_solo_s = float(m_rep["T_stage_l2_recurrent_us"]) * 1e-6
        t_eager_s = float(m_rep["T_eager_us"]) * 1e-6
        n_kern = int(m_rep["n_kernels"])
    else:
        updates: Saturation = saturation()
        optimizer = updates.default_optimizer if optimizer is None else optimizer
        g_acc = max(1, int(grad_accum_steps))
        b_grad = max(2.0, b_elem)
        opt_vram_per_p, opt_rw_per_p, opt_flops_per_p = _opt_bytes_and_traffic_per_param(
            optimizer, b_elem, mixed_precision_master_fp32
        )
        # Grad clip + Optimizer amortized by 1 / g_acc
        opt_hbm = float(p_trainable) * (opt_rw_per_p + 2.0 * b_grad) / float(g_acc)
        if not fused_optimizer:
            opt_hbm *= policy.unfused_update_factor
        w_alu += float(p_trainable) * (opt_flops_per_p + policy.clip_flops) / float(g_acc)

        q_bwd_store = sum(float(n.Q_bwd_store) for n in dag.nodes)
        q_hbm_cold = q_fwd_cold + max(0.0, q_bwd_store - q_l2_hit) + opt_hbm
        q_l2_reused = 2.0 * q_l2_hit
        q_shared_w = 0.0  # Independent training seeds update separate weights/gradients
        static_vram = float(p_total) * b_elem + float(buf_bytes) + float(p_trainable) * (b_grad + opt_vram_per_p)
        act_vram = _dag_saved_act_bytes(dag, "train")
        peak_vram = static_vram + act_vram
        shared_static_vram = 0.0
        q_pcie = 0.0 if getattr(device, "unified_memory", False) else float(dag.input_bytes)
        # A fused run adds one clipping launch to its update launches.
        n_updates: int = (updates.fused_update_launches + 1 if fused_optimizer
                          else updates.eager_update_launches * max(1, n_param_tensors))
        step_s: float = device.tau_graph if fused_optimizer else device.eager_tau
        opt_t_s: float = opt_hbm / device.BW + step_s * n_updates / g_acc
        t_solo_s = float(ev["T_stage_floor_us"]) * 1e-6 + opt_t_s
        n_kern = int(m_rep["n_kernels"]) * 3 + n_updates
        t_eager_s = _dag_train_eager_s(dag, ev, device) + opt_t_s

    return ConcurrentWorkloadSpec(
        name=name or model.__class__.__name__,
        dtype=dt_str,
        phase=phase,
        batch_size=b_sz,
        W_tc_flops=w_tc,
        W_alu_flops=w_alu,
        W_sfu_flops=w_sfu,
        Q_hbm_cold_bytes=q_hbm_cold,
        Q_l2_reused_bytes=q_l2_reused,
        Q_shared_weight_bytes=q_shared_w,
        Q_pcie_bytes=q_pcie,
        l2_working_set_bytes=l2_ws,
        peak_vram_bytes=peak_vram,
        shared_static_vram_bytes=shared_static_vram,
        T_crit_solo_s=t_solo_s,
        T_eager_solo_s=t_eager_s,
        n_kernels=max(1, n_kern),
        mean_sm_occupancy=mean_occ,
    )


def workload_from_llm(
    cfg: LLMConfig,
    gpu: GPU | None = None,
    *,
    quant: LLMQuantSpec | str | None = None,
    phase: str = "decode",
    prompt_len: int | None = None,
    gen_len: int | None = None,
    batch_size: int | None = None,
) -> ConcurrentWorkloadSpec:
    """Build a `ConcurrentWorkloadSpec` for an LLM Prefill or single-step Decode stream."""
    if quant is None:
        quant = settings("legacy")["quant"]
    if prompt_len is None:
        prompt_len = settings("legacy")["prompt_len"]
    if gen_len is None:
        gen_len = settings("fleet_api")["workload_gen_len"]
    if batch_size is None:
        batch_size = settings("legacy")["batch_size"]
    device = gpu or default_device()
    policy: Concurrency = concurrency()
    rep = analyze_llm_generation(
        cfg, device, prompt_len=prompt_len, gen_len=max(1, gen_len), batch_size=batch_size, quant=quant
    )
    vram_b = float(rep["vram_total_min_GB"]) * 1e9
    w_bytes = float(rep["vram_weights_GB"]) * 1e9
    if phase == "prefill":
        w_tc = float(rep["W_prefill_GFLOP"]) * 1e9
        q_hbm = float(rep["Q_prefill_MB"]) * 1e6
        t_s = float(rep["TTFT_ms"]) * 1e-3
    else:
        steps = max(1, int(gen_len))
        w_tc = (float(rep["W_decode_total_GFLOP"]) * 1e9) / steps
        q_hbm = (float(rep["Q_decode_total_MB"]) * 1e6) / steps
        t_s = float(rep["TPOT_mean_ms"]) * 1e-3
    return ConcurrentWorkloadSpec(
        name=f"{cfg.name}:{phase}",
        # Packing and its certificates express tensor work against one BF16 roof.
        # Weight quantization already enters the stream's traffic and solo bound.
        dtype="bf16",
        phase="forward",
        batch_size=batch_size,
        W_tc_flops=w_tc * policy.llm_unit_fractions[0],
        W_alu_flops=w_tc * policy.llm_unit_fractions[1],
        W_sfu_flops=w_tc * policy.llm_unit_fractions[2],
        Q_hbm_cold_bytes=q_hbm,
        Q_l2_reused_bytes=0.0,
        Q_shared_weight_bytes=float(rep["Q_weights_per_step_MB"]) * 1e6,
        Q_pcie_bytes=0.0,
        l2_working_set_bytes=q_hbm,
        peak_vram_bytes=vram_b,
        shared_static_vram_bytes=w_bytes,
        T_crit_solo_s=t_s,
        T_eager_solo_s=t_s * policy.llm_eager_factor,
        n_kernels=2 * int(cfg.n_layers) + 1,
        mean_sm_occupancy=policy.small_occupancy if (phase != "prefill" and batch_size <= policy.decode_small_batch) else policy.full_occupancy,
    )


def residual_gpu_envelope(
    gpu: GPU | None = None,
    *,
    used_vram_gb: float | None = None,
    tc_util_pct: float | None = None,
    alu_util_pct: float | None = None,
    sfu_util_pct: float = 0.0,
    bw_util_pct: float | None = None,
    pcie_util_pct: float = 0.0,
    l2_clobbered: bool = False,
) -> GPU:
    """Compute the remaining effective `GPU` envelope when background processes occupy
    a fraction of compute/bandwidth and `used_vram_gb` of device memory.
    """
    base = gpu or default_device()
    if used_vram_gb is None:
        used_vram_gb = settings("legacy")["bg_vram_gb"]
    if tc_util_pct is None:
        tc_util_pct = settings("legacy")["bg_tc_util_pct"]
    if bw_util_pct is None:
        bw_util_pct = settings("legacy")["bg_bw_util_pct"]
    policy: Concurrency = concurrency()
    alu_u = tc_util_pct if alu_util_pct is None else alu_util_pct

    def _rem(pct: float) -> float:
        return max(policy.min_residual_fraction, 1.0 - max(0.0, float(pct)) / 100.0)

    rem_vram = max(policy.min_residual_gib, float(base.vram_gb) - max(0.0, float(used_vram_gb)))
    rem_usable = (
        max(policy.min_residual_gib, float(base.usable_vram_gb) - max(0.0, float(used_vram_gb)))
        if base.usable_vram_gb is not None
        else None
    )
    base_l2_gbs = float(base.l2_bw_gbs) if base.l2_bw_gbs is not None else (float(base.BW) / 1e9)
    return dataclasses.replace(
        base,
        name=f"{base.name}-residual({rem_vram:.1f}GB)",
        F=float(base.F) * _rem(tc_util_pct),
        F_fp32=float(base.peak_flops("fp32")) * _rem(alu_u),
        F_sfu=float(base.sfu_flops()) * _rem(sfu_util_pct),
        BW=float(base.BW) * _rem(bw_util_pct),
        l2_bw_gbs=(float(base.BW) / 1e9 * _rem(bw_util_pct)) if l2_clobbered else base_l2_gbs * _rem(bw_util_pct * policy.l2_contention_ratio),
        sram_bytes=0.0 if l2_clobbered else float(base.sram_bytes),
        vram_gb=rem_vram,
        usable_vram_gb=rem_usable,
        host_bw_gbs=_host_bw_gbs(base) * _rem(pcie_util_pct),
    )


def analyze_training_saturation(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | None = None,
    *,
    dtype: Any = None,
    optimizer: str | None = None,
    fused_optimizer: bool | None = None,
    grad_clip: bool | None = None,
    sync_free_grad_clip: bool | None = None,
    grad_accum_steps: int | None = None,
    mixed_precision_master_fp32: bool | None = None,
    host_pinned_h2d: bool | None = None,
    per_step_item_sync: bool | None = None,
    cpu_data_ms_per_sample: float = 0.0,
    lock_batch_size: bool | None = None,
    vram_reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Diagnose why a PyTorch training loop under-utilizes the GPU and compute exact prescriptions
    (`B_max_vram`, `B_saturation`, activation checkpointing net throughput test, `AdamW(fused=True)`,
    `grad_accum_steps`, DataLoader floor, and multi-seed concurrency `P*` when `batch_size` is locked).
    """

    from proofline.evidence.recurrent_and_gap import _scale_batch_spec
    from proofline.graph.autodiff_bounds import (
        dag_from_torch_module,
        evaluate_dag_bounds,
    )
    from proofline.graph.meter import _parse_dtype, report_from_dag

    device: GPU = plan_devices(gpu)[0]
    if dtype is None:
        dtype = plan_dtype()
    if grad_accum_steps is None:
        grad_accum_steps = settings("legacy")["grad_accum"]
    if vram_reserve_gib is None:
        vram_reserve_gib = settings("fleet_api")["training_reserve_gib"]
    if fused_optimizer is None:
        fused_optimizer = settings("fleet_api")["training_fused_optimizer"]
    if grad_clip is None:
        grad_clip = settings("fleet_api")["grad_clip"]
    if sync_free_grad_clip is None:
        sync_free_grad_clip = settings("fleet_api")["sync_free_grad_clip"]
    if mixed_precision_master_fp32 is None:
        mixed_precision_master_fp32 = settings("fleet_api")["mixed_precision_master_fp32"]
    if host_pinned_h2d is None:
        host_pinned_h2d = settings("fleet_api")["host_pinned_h2d"]
    if per_step_item_sync is None:
        per_step_item_sync = settings("fleet_api")["per_step_item_sync"]
    if lock_batch_size is None:
        lock_batch_size = settings("fleet_api")["lock_batch_size"]
    tdt = _parse_dtype(dtype)
    dt_str = str(tdt).replace("torch.", "")
    b_elem = float(dtype_bytes(dt_str))
    gib = float(1024**3)

    policy: Saturation = saturation()
    optimizer = policy.default_optimizer if optimizer is None else optimizer
    b_cur: int = infer_leading_batch(example_input)
    spec_b1 = _scale_batch_spec(example_input, 1)
    spec_b2 = _scale_batch_spec(example_input, 2)

    dag_b1 = dag_from_torch_module(model, spec_b1, dtype=tdt, gpu=device, input_requires_grad=False)
    dag_b2 = dag_from_torch_module(model, spec_b2, dtype=tdt, gpu=device, input_requires_grad=False)
    ev_b1_s = evaluate_dag_bounds(dag_b1, device, phase="train_store")
    ev_b2_s = evaluate_dag_bounds(dag_b2, device, phase="train_store")

    dag_cur = dag_from_torch_module(model, example_input, dtype=tdt, gpu=device, input_requires_grad=False)
    ev_cur_store = evaluate_dag_bounds(dag_cur, device, phase="train_store")
    m_cur: dict[str, Any] = report_from_dag(dag_cur, device, dtype=tdt)

    p_trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    p_total = sum(int(p.numel()) for p in model.parameters())
    n_param_tensors = max(1, sum(1 for p in model.parameters() if p.requires_grad))
    buf_bytes = sum(int(b.numel()) * int(b.element_size()) for b in model.buffers())

    b_grad = max(2.0, b_elem)
    opt_vram_per_p, opt_rw_per_p, opt_flops_per_p = _opt_bytes_and_traffic_per_param(
        optimizer, b_elem, mixed_precision_master_fp32
    )
    v_static_bytes = float(p_total) * b_elem + float(buf_bytes) + float(p_trainable) * (b_grad + opt_vram_per_p)

    require_complete_report(m_cur)
    n_stages: int = max(1, int(m_cur["n_stages"]))
    remat_keep_frac: float = max(policy.remat_min_keep, min(policy.remat_max_keep, 1.0 / math.sqrt(max(2, n_stages))))
    usable_vram_bytes: float = device.usable_vram_bytes(reserve_gib=vram_reserve_gib)

    f_eff = float(device.peak_flops(tdt))
    f_alu = float(device.peak_flops("fp32"))
    bw = float(device.BW)
    bw_pcie = max(1e9, _host_bw_gbs(device) * 1e9)
    tau_g = float(device.tau_graph)
    tau_e = float(device.eager_tau)
    tau_sync_s: float = policy.sync_us * 1e-6  # Typical PCIe/driver stream-synchronize scalar readback bubble
    g_acc = max(1, int(grad_accum_steps))

    # Current 6-stage breakdown (per micro-batch step, with optimizer/clip amortized by 1 / g_acc)
    t_fwd_fused_s = float(m_cur["T_stage_l2_recurrent_us"]) * 1e-6
    t_bwd_fused_s = max(0.0, float(ev_cur_store["T_stage_floor_us"]) * 1e-6 - float(ev_cur_store["T_fwd_stage_us"]) * 1e-6)

    clip_hbm_bytes = (3.0 * float(p_trainable) * b_grad) if grad_clip else 0.0
    t_clip_fused_s = ((clip_hbm_bytes / bw) + (2.0 * tau_g if grad_clip else 0.0)) / float(g_acc)
    t_clip_unopt_s = (
        ((clip_hbm_bytes * policy.clip_traffic_ratio / bw) + float(n_param_tensors) * tau_e + (0.0 if sync_free_grad_clip else tau_sync_s))
        / float(g_acc)
        if grad_clip
        else 0.0
    )

    opt_compulsory_bytes = float(p_trainable) * opt_rw_per_p
    t_opt_fused_s = (
        max(opt_compulsory_bytes / bw, float(p_trainable) * opt_flops_per_p / f_alu, policy.fused_update_launches * tau_g) / float(g_acc)
    )
    t_opt_unopt_s = (
        (max(policy.optimizer_traffic_ratio * opt_compulsory_bytes / bw, float(p_trainable) * opt_flops_per_p / f_alu) + policy.eager_update_launches * float(n_param_tensors) * tau_e)
        / float(g_acc)
    )

    is_unified = bool(getattr(device, "unified_memory", False))
    q_h2d_cur = 0.0 if is_unified else float(dag_cur.input_bytes)
    t_h2d_pinned_s = 0.0 if is_unified else (q_h2d_cur / bw_pcie)
    t_h2d_unpinned_s = 0.0 if is_unified else (q_h2d_cur / (policy.pageable_bandwidth_fraction * bw_pcie) + policy.pageable_overhead_us * 1e-6)
    t_cpu_data_s = float(b_cur) * max(0.0, float(cpu_data_ms_per_sample)) * 1e-3

    # Eager / unoptimized user config step time vs fully fused/compiled step time at `b_cur`
    t_fwd_bwd_eager_s = _dag_train_eager_s(dag_cur, ev_cur_store, device)
    t_clip_cur_s = t_clip_fused_s if sync_free_grad_clip else t_clip_unopt_s
    t_opt_cur_s = t_opt_fused_s if fused_optimizer else t_opt_unopt_s
    t_sync_log_s = tau_sync_s if per_step_item_sync else 0.0
    if (host_pinned_h2d or is_unified) and not per_step_item_sync:
        t_step_current_s = max(t_fwd_bwd_eager_s + t_clip_cur_s + t_opt_cur_s, t_h2d_pinned_s, t_cpu_data_s)
    else:
        t_step_current_s = t_fwd_bwd_eager_s + t_clip_cur_s + t_opt_cur_s + t_sync_log_s + max(t_h2d_unpinned_s, t_cpu_data_s)

    t_gpu_ideal_bcur_s = t_fwd_fused_s + t_bwd_fused_s + t_clip_fused_s + t_opt_fused_s
    t_step_compiled_bcur_s = max(t_gpu_ideal_bcur_s, t_h2d_pinned_s, t_cpu_data_s)

    w_train_bcur = float(ev_cur_store["W_tot_GFLOP"]) * 1e9
    achieved_mfu_cur_pct = 100.0 * (w_train_bcur / max(t_step_current_s, 1e-12)) / max(f_eff, 1e-12)
    ceiling_mfu_bcur_pct = 100.0 * (w_train_bcur / max(t_gpu_ideal_bcur_s, 1e-12)) / max(f_eff, 1e-12)

    # Parametric micro-batch scaling model calibrated from exact `b=1` and `b=2` DAG traces
    def _probe(dag: Any, estimate: dict[str, Any]) -> training.Probe:
        return training.Probe(
            float(estimate["W_tot_GFLOP"]) * 1e9,
            sum(float(n.Q_fwd + n.Q_bwd_store) for n in dag.nodes),
            _dag_saved_act_bytes(dag, "train"),
        )

    fit: training.BatchFit = training.fit_batches(
        _probe(dag_b1, ev_b1_s), _probe(dag_b2, ev_b2_s),
        compute_rate=f_eff, bandwidth=bw, serial=float(ev_b1_s["S_crit_tot"]) * tau_g,
        clip=t_clip_fused_s, optimizer=t_opt_fused_s,
        free_bytes=usable_vram_bytes - v_static_bytes, keep_fraction=remat_keep_frac,
        remat_work_ratio=policy.remat_work_ratio, remat_extra_traffic=policy.remat_extra_traffic,
        candidates=policy.candidate_batches,
        reference_batch=max(policy.candidate_batches[-1], b_cur * policy.reference_ratio),
        target_fraction=policy.target_fraction, current_batch=b_cur, probe_ratio=policy.probe_ratio,
    )
    act_per_sample_store: float = fit.activation_slope
    act_const_store: float = fit.activation_intercept
    b_max_store: int = int(fit.store_limit)
    b_max_remat: int = int(fit.remat_limit)
    b_sat: int = int(fit.saturation)
    tps_best_store: float = fit.store_rate
    tps_best_remat: float = fit.remat_rate
    recommend_remat: bool = b_cur > b_max_store or (
        b_max_store < b_sat and tps_best_remat > tps_best_store * (1.0 + policy.remat_min_gain)
    )

    # Minimum grad_accum_steps so fused optimizer + grad clip takes <= 5% of step time
    raw_opt_1step_s = (t_clip_fused_s + t_opt_fused_s) * float(g_acc)
    min_g_acc = max(1, math.ceil(raw_opt_1step_s / max(0.05 * (t_fwd_fused_s + t_bwd_fused_s), 1e-12)))
    min_dataloader_sps = float(b_cur) / max(t_gpu_ideal_bcur_s, 1e-12)

    # Multi-seed / multi-job packing check for scientifically locked `batch_size`
    wl_cur = workload_from_module(
        model,
        example_input,
        device,
        dtype=tdt,
        phase="train",
        optimizer=optimizer,
        fused_optimizer=True,
        grad_accum_steps=g_acc,
        mixed_precision_master_fp32=mixed_precision_master_fp32,
    )
    pack_plan = sweep_optimal_job_packing(wl_cur, device, max_jobs=policy.packing_max_jobs, vram_reserve_gib=vram_reserve_gib)

    # Build ranked saturation prescriptions
    prescriptions: list[dict[str, Any]] = []
    compile_save_us = max(0.0, (t_fwd_bwd_eager_s - (t_fwd_fused_s + t_bwd_fused_s)) * 1e6)
    if compile_save_us > policy.compile_threshold_us:
        graph_note = (
            ""
            if is_unified
            else " (and `CUDAGraph` with `capture_error_mode='thread_local'` if static shapes; keep `DataLoader(pin_memory=False)` during capture to avoid multi-thread capture errors)"
        )
        prescriptions.append(
            {
                "action": "torch_compile_and_cudagraph",
                "saved_us_per_step": round(compile_save_us, 2),
                "detail": f"Wrap forward+backward in `torch.compile`{graph_note} to cut eager launch & unfused activation spills by {compile_save_us:.1f} us/step.",
            }
        )
    if not fused_optimizer and (t_opt_unopt_s - t_opt_fused_s) * 1e6 > policy.optimizer_threshold_us:
        opt_save_us = (t_opt_unopt_s - t_opt_fused_s) * 1e6
        prescriptions.append(
            {
                "action": "fused_optimizer_step",
                "saved_us_per_step": round(opt_save_us, 2),
                "detail": f"Use a fused implementation of `{optimizer}` to collapse {policy.eager_update_launches * n_param_tensors} per-parameter kernels into a single-pass multi-tensor update (-{opt_save_us:.1f} us/step).",
            }
        )
    if (grad_clip and not sync_free_grad_clip) or per_step_item_sync:
        sync_save_us = ((t_clip_unopt_s - t_clip_fused_s) + t_sync_log_s) * 1e6
        prescriptions.append(
            {
                "action": "eliminate_per_step_host_sync",
                "saved_us_per_step": round(sync_save_us, 2),
                "detail": "Avoid `.item()` loss printing every step (log every 50-100 steps on detached GPU tensor) and use tensor-clamped `foreach=True` grad clipping.",
            }
        )
    if not lock_batch_size and b_cur < b_sat and b_max_store > b_cur:
        target_b = min(b_max_store, b_sat)
        prescriptions.append(
            {
                "action": "increase_micro_batch_to_saturate",
                "saved_us_per_step": 0.0,
                "detail": f"Current batch B={b_cur} is below saturation B_sat={b_sat} (ceiling MFU={ceiling_mfu_bcur_pct:.1f}%); scale micro-batch to B={target_b} (safe <= B_max={b_max_store}).",
            }
        )
    if recommend_remat and not lock_batch_size:
        prescriptions.append(
            {
                "action": "enable_activation_checkpointing_for_larger_batch",
                "saved_us_per_step": 0.0,
                "detail": f"Store-all caps batch at B_max={b_max_store} < B_sat={b_sat}; activation checkpointing raises B_max to {b_max_remat} for higher net samples/s ({tps_best_remat:.1f} vs {tps_best_store:.1f}).",
            }
        )
    if pack_plan["optimal_packed_vmap_P"] > 1 and (lock_batch_size or ceiling_mfu_bcur_pct < policy.packing_threshold_pct):
        prescriptions.append(
            {
                "action": "pack_concurrent_seeds_or_ablations",
                "saved_us_per_step": 0.0,
                "detail": (
                    f"Single job at locked B={b_cur} leaves GPU under-utilized (ceiling MFU={ceiling_mfu_bcur_pct:.1f}%); "
                    f"co-running P={pack_plan['optimal_multiprocess_P']} processes ({pack_plan['multiprocess_gain_vs_solo_x']:.2f}x total throughput) "
                    f"or `vmap`-packing P={pack_plan['optimal_packed_vmap_P']} seeds ({pack_plan['packed_gain_vs_solo_x']:.2f}x) saturates the card safely."
                ),
            }
        )

    v_cur_total_gib = (v_static_bytes + act_const_store + b_cur * act_per_sample_store) / gib
    return {
        "model": model.__class__.__name__,
        "device": device.name,
        "dtype": dt_str,
        "trainable_params": p_trainable,
        "batch_size_current": b_cur,
        "B_saturation": b_sat,
        "B_max_vram_store": b_max_store,
        "B_max_vram_remat": b_max_remat,
        "recommend_activation_checkpointing": recommend_remat,
        "min_grad_accum_for_5pct_opt_overhead": min_g_acc,
        "min_dataloader_samples_per_sec": round(min_dataloader_sps, 1),
        "vram_static_weights_grads_opt_GiB": round(v_static_bytes / gib, 3),
        "vram_saved_act_per_sample_MB": round(act_per_sample_store / 1e6, 3),
        "vram_current_total_GiB": round(v_cur_total_gib, 3),
        "fits_vram_without_wddm_spill": (v_cur_total_gib * gib) <= usable_vram_bytes,
        "T_step_current_eager_us": round(t_step_current_s * 1e6, 2),
        "T_step_compiled_fused_us": round(t_step_compiled_bcur_s * 1e6, 2),
        "samples_per_sec_current_ceiling": round(float(b_cur) / max(t_step_current_s, 1e-12), 2),
        "samples_per_sec_compiled_fused_ceiling": round(float(b_cur) / max(t_step_compiled_bcur_s, 1e-12), 2),
        "mfu_current_ceiling_pct": round(achieved_mfu_cur_pct, 2),
        "mfu_compiled_fused_ceiling_pct": round(ceiling_mfu_bcur_pct, 2),
        "step_breakdown_fused_us": {
            "1_fwd_us": round(t_fwd_fused_s * 1e6, 3),
            "2_bwd_us": round(t_bwd_fused_s * 1e6, 3),
            "3_grad_clip_amortized_us": round(t_clip_fused_s * 1e6, 3),
            "4_optimizer_amortized_us": round(t_opt_fused_s * 1e6, 3),
            "5_pinned_h2d_us": round(t_h2d_pinned_s * 1e6, 3),
        },
        "multi_job_packing": pack_plan,
        "prescriptions": prescriptions,
    }
