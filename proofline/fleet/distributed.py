"""Zero-GPU collective, parallelism, and distributed step bounds."""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline._native import distributed as _kernel
from proofline.config import settings
from proofline.fleet.communication import (
    _PROTOCOLS,
    _STANDARD,
    _SYMMETRIC,
    ParallelStrategy,
    _Communication,
    analyze_collective,
)
from proofline.fleet.interconnect import (
    INTERCONNECT_PRESETS,
    PARALLEL_POLICY,
    InterconnectSpec,
    ParallelPolicy,
    infer_interconnect,
)
from proofline.fleet.training_and_concurrency import _opt_bytes_and_traffic_per_param
from proofline.fleet.training_policy import plan_devices, plan_dtype
from proofline.graph.phase import Phase
from proofline.hardware.devices import GPU, dtype_bytes
from proofline.serving.generation import SERVING, ServingPolicy, prefill_metrics
from proofline.serving.llm_moe import (
    LLMConfig,
    LLMQuantSpec,
    _coerce_quant_spec,
    _layer_param_breakdown,
)

if TYPE_CHECKING:
    from torch import nn


__all__ = [
    "INTERCONNECT_PRESETS",
    "InterconnectSpec",
    "ParallelStrategy",
    "analyze_collective",
    "analyze_distributed_llm",
    "analyze_distributed_module",
    "emit_distributed_lean4_certificate",
    "infer_interconnect",
    "prove_distributed_step_z3",
    "recommend_optimal_parallelism",
]

_GIB = 1024**3


def _is_pos_int(v: Any) -> bool:
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _shape_of(value: Any) -> tuple[int, ...]:
    """Recover the leading tensor shape from a supported input specification."""
    if hasattr(value, "shape") and hasattr(value, "dtype") and hasattr(value, "numel"):
        return tuple(int(d) for d in value.shape)
    if isinstance(value, dict):
        children = value.values()
    elif isinstance(value, (tuple, list)):
        if value and all(_is_pos_int(dim) for dim in value):
            return tuple(int(dim) for dim in value)
        children = value
    else:
        return ()
    return next((shape for child in children if (shape := _shape_of(child))), ())


@dataclass(frozen=True)
class _ModuleProfile:
    work: float
    hbm: float
    saved: float
    act_payload: float
    parameters: int
    trainable: int
    max_param_elems: int
    buffers: int
    blocks: int
    attention_blocks: int
    attention_work: float
    kv_payload: float
    batch: int
    elem_bytes: float
    dtype: str


def _module_profile(model: nn.Module, example_input: Any, gpu: GPU, dtype: Any, train: bool) -> _ModuleProfile:
    from torch import nn

    from proofline.fleet.training_and_concurrency import _dag_saved_act_bytes
    from proofline.graph.autodiff_bounds import (
        dag_from_torch_module,
        evaluate_dag_bounds,
    )

    dag = dag_from_torch_module(model, example_input, gpu=gpu, dtype=dtype, input_requires_grad=train)
    if dag.notes.get("trace_error"):
        raise RuntimeError(f"distributed meta trace failed: {dag.notes['trace_error']}")
    bounds = evaluate_dag_bounds(dag, gpu, phase=Phase.TRAIN_STORE if train else Phase.FORWARD)
    gemms = [node for node in dag.nodes if node.kind == "gemm"]
    compute_ops = [
        node for node in dag.nodes
        if node.kind in ("gemm", "conv", "deform_conv", "sdpa", "recurrent_step", "local_prop")
    ]
    # Paired projections usually end at the hidden size and pass through a wider interior.
    payload = min((node.attrs["out_bytes"] for node in compute_ops if node.attrs.get("out_bytes")), default=0.0)
    attention = [node for node in dag.nodes if node.kind == "sdpa"]
    attention_work = sum(node.W_fwd + (node.W_bwd_dx + node.W_bwd_dw if train else 0.0) for node in attention)
    kv_payload = max((node.Q_fwd - 2 * node.attrs.get("out_bytes", 0.0) for node in attention), default=0.0)
    shape = _shape_of(example_input)
    container_blocks = max(
        (
            len(m) for m in model.modules()
            if (isinstance(m, nn.ModuleList) or (m is model and isinstance(m, nn.Sequential))) and len(m) >= 2
        ),
        default=0,
    )
    inferred_blocks = container_blocks or max(1, (len(gemms) // 2) if len(gemms) >= 2 else len(compute_ops))
    return _ModuleProfile(
        bounds["W_tot_GFLOP"] * 1e9,
        bounds["Q_min_io_MB"] * 1e6,
        _dag_saved_act_bytes(dag, "train" if train else "forward"),
        payload or max(dag.input_bytes, dag.output_bytes),
        sum(p.numel() for p in model.parameters()),
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        max((p.numel() for p in model.parameters()), default=0),
        sum(b.numel() * b.element_size() for b in model.buffers()),
        inferred_blocks,
        len(attention), attention_work, max(0.0, kv_payload),
        max(1, shape[0]) if shape else 1, float(dtype_bytes(dag.dtype)), dag.dtype,
    )


def _add_data_parallel(
    comm: _Communication, strategy: ParallelStrategy, weights: float, grads: float, blocks: int,
) -> None:
    dp, zero, micro = strategy.dp, strategy.zero_stage, strategy.num_microbatches
    if dp <= 1:
        return
    if zero == 0:
        comm.add("dp_fsdp", "all_reduce", grads, dp, 1, overlap=comm.policy.gradient_overlap)
    elif zero in (1, 2):
        comm.add("dp_fsdp", "reduce_scatter", grads, dp, 1, overlap=comm.policy.gradient_overlap)
        comm.add("dp_fsdp", "all_gather", weights, dp, 1)
    else:
        # Reshard after each forward and backward use. Reduce each accumulated gradient once.
        comm.add("dp_fsdp", "all_gather", weights / blocks, dp, 2 * micro)
        comm.add("dp_fsdp", "all_gather", weights / blocks, dp, 2 * (blocks - 1) * micro, overlap=1.0)
        comm.add("dp_fsdp", "reduce_scatter", grads / blocks, dp, 1)
        comm.add("dp_fsdp", "reduce_scatter", grads / blocks, dp, blocks - 1, overlap=1.0)


def _vram_result(static: float, activations: float, reserve_gib: float, gpu: GPU) -> dict[str, Any]:
    if not math.isfinite(reserve_gib) or reserve_gib < 0:
        raise ValueError("vram_reserve_gib must be finite and nonnegative")
    peak = static + activations
    usable = gpu.usable_vram_bytes(reserve_gib=reserve_gib) / _GIB
    return {
        "vram_static_per_gpu_GiB": static / _GIB,
        "vram_act_per_gpu_GiB": activations / _GIB,
        "peak_vram_per_gpu_GiB": peak / _GIB,
        "usable_vram_per_gpu_GiB": usable,
        "fits_vram_per_gpu": peak / _GIB <= usable,
    }


def _sm_avail_ratio(gpu: GPU, comm_sms: int) -> float:
    """Fraction of compute SMs/CUs left for overlapped kernels (dedicated TPU ICI / Apple DMA steals 0)."""
    policy: ParallelPolicy = PARALLEL_POLICY["default"]
    if comm_sms <= 0 or gpu.vendor not in policy.shared_compute_vendors or gpu.sm_count < policy.min_shared_sms:
        return 1.0
    return max(policy.min_compute_fraction, (gpu.sm_count - comm_sms) / gpu.sm_count)


def _module_result(
    profile: _ModuleProfile, gpu: GPU, s: ParallelStrategy, ic: InterconnectSpec,
    train: bool, optimizer: str, reserve: float,
) -> dict[str, Any]:
    if s.ep != 1:
        raise ValueError("expert parallelism requires an LLMConfig with routed experts")
    dp, tp, pp, cp, micro = s.dp, s.tp, s.pp, s.cp, s.num_microbatches
    b = profile.elem_bytes
    blocks = max(1, math.ceil(profile.blocks / pp))
    param_bytes = profile.parameters * b
    grad_bytes = profile.trainable * max(2.0, b) if train else 0.0
    opt_bytes, opt_hbm, opt_work = _opt_bytes_and_traffic_per_param(optimizer if train else "none", b, True)
    p_shards = dp if s.zero_stage == 3 else 1
    g_shards = dp if s.zero_stage >= 2 else 1
    o_shards = dp if s.zero_stage >= 1 else 1
    fsdp_unit_bytes = (
        param_bytes / profile.blocks if profile.blocks > 1 else min(param_bytes, profile.max_param_elems * b)
    )
    policy: ParallelPolicy = PARALLEL_POLICY["default"]
    plan: _kernel.Placement = _kernel.Placement(
        dp=dp, tp=tp, pp=pp, cp=cp, microbatches=micro,
        weight_shards=p_shards, gradient_shards=g_shards, optimizer_shards=o_shards,
        shardable_fraction=1.0 if s.sequence_parallel else policy.sharded_activation_fraction,
        training=train,
    )
    module: _kernel.Module = _kernel.Module(
        work=profile.work, traffic=profile.hbm, activations=profile.saved,
        weights=param_bytes, gradients=grad_bytes, buffers=profile.buffers, gather_unit=fsdp_unit_bytes,
        optimizer_bytes=profile.trainable * opt_bytes, optimizer_traffic=profile.trainable * opt_hbm,
        optimizer_work=profile.trainable * opt_work,
    )
    rank: _kernel.Partition = _kernel.partition(module, plan)
    model_work: float = rank.model_work
    opt_work_gpu: float = rank.optimizer_work
    work: float = model_work + opt_work_gpu

    peak_flops_per_us = gpu.peak_flops(profile.dtype) / 1e6
    alu_peak_per_us = gpu.peak_flops("fp32") / 1e6
    compute_us = model_work / peak_flops_per_us + opt_work_gpu / alu_peak_per_us
    comm = _Communication(ic, s.comm_protocol)
    comm.add_tp(profile.act_payload / cp, (4 if train else 2) * blocks * micro, s, compute_us)
    comm.add_context(
        profile.kv_payload / (tp * cp),
        math.ceil(profile.attention_blocks / pp) * micro * (2 if train else 1),
        s, profile.attention_work * micro / (tp * pp * cp * peak_flops_per_us),
    )
    comm.add(
        "pp", "p2p", profile.act_payload / cp, 2, (pp - 1) * micro * (2 if train else 1),
        cross_node=tp * cp * pp > ic.ranks_per_node,
    )
    if train:
        _add_data_parallel(comm, s, param_bytes / (tp * pp), grad_bytes / (tp * pp), blocks)
        # Context ranks hold replicated parameter shards and contribute gradients from different tokens.
        comm.add("cp_grad", "all_reduce", grad_bytes / (tp * pp * g_shards), cp, 1,
                 cross_node=tp * cp > ic.ranks_per_node)
    elif p_shards > 1:
        comm.add("dp_fsdp", "all_gather", param_bytes / (tp * pp * blocks), dp, micro)
        comm.add("dp_fsdp", "all_gather", param_bytes / (tp * pp * blocks), dp, (blocks - 1) * micro, overlap=1.0)

    sm_ratio = _sm_avail_ratio(gpu, comm.sms)
    flops_per_us = peak_flops_per_us * sm_ratio
    alu_flops_per_us = alu_peak_per_us * sm_ratio
    bw_per_us = gpu.BW / 1e6
    hbm: float = rank.traffic + comm.hbm_bytes
    exposed: float = sum(comm.exposed.values())
    overlapped: float = sum(comm.overlapped.values())
    result: _kernel.Step = _kernel.price(
        rank=rank, plan=plan, matrix_rate=peak_flops_per_us, alu_rate=alu_peak_per_us,
        available_share=sm_ratio, bandwidth=bw_per_us, communication_bytes=comm.hbm_bytes,
        hidden_us=overlapped, exposed_us=exposed,
    )
    step: float = result.elapsed_us
    components: dict[str, float] = {"compute": result.compute_us, "hbm_memory": result.hbm_us}
    components.update({f"overlapped_{name}_comm": time for name, time in comm.overlapped.items()})
    components.update({f"exposed_{name}_comm": time for name, time in comm.exposed.items()})
    components["pipeline_bubble"] = step * result.bubble_fraction
    global_batch = profile.batch * dp * micro
    return {
        "strategy": s.to_dict(),
        "world_size": s.world_size,
        "interconnect": asdict(ic),
        "phase": "train" if train else "forward",
        "global_batch_size": global_batch,
        "batch_per_dp_microbatch": profile.batch,
        **_vram_result(rank.static_bytes, rank.activation_bytes, reserve, gpu),
        "W_per_gpu_GFLOP": work / 1e9,
        "Q_hbm_per_gpu_MB": hbm / 1e6,
        "work_flops_per_gpu": work,
        "model_work_flops_per_gpu": model_work,
        "opt_work_flops_per_gpu": opt_work_gpu,
        "hbm_bytes_per_gpu": hbm,
        "flops_available_per_us": flops_per_us,
        "alu_flops_available_per_us": alu_flops_per_us,
        "hbm_bytes_per_us": bw_per_us,
        "comm_sms_used": comm.sms,
        "sm_avail_ratio": sm_ratio,
        "comm_exposed_us": exposed,
        "comm_overlapped_us": overlapped,
        "comm_exposed_by_axis_us": comm.exposed,
        "comm_overlapped_by_axis_us": comm.overlapped,
        "comm_total_MB": comm.link_bytes / 1e6,
        "hbm_comm_bytes": comm.hbm_bytes,
        "pipeline_bubble_fraction": result.bubble_fraction,
        "T_overlapped_us": result.busy_us,
        "T_step_floor_us": step,
        "global_samples_per_sec": global_batch * 1e6 / step if step else 0.0,
        "scaling_efficiency_pct": 100 * result.solo_us / (s.world_size * step) if step else 0.0,
        "bottleneck": max(components, key=components.__getitem__),
    }


def _module_phase(value: str) -> Phase:
    phase: Phase = Phase.parse(value)
    if phase is Phase.TRAIN_REMAT:
        raise ValueError("module phase must be train, forward, or both (training step)")
    return phase


def analyze_distributed_module(
    model: nn.Module, example_input: Any, gpu: GPU | None = None, strategy: ParallelStrategy | None = None,
    *, interconnect: InterconnectSpec | str | None = None, dtype: Any = None,
    phase: str = "train", optimizer: str | None = None, vram_reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Trace one per-replica microbatch on meta and evaluate a distributed step."""
    if dtype is None:
        dtype = plan_dtype()
    module_phase: Phase = _module_phase(phase)
    policy: ParallelPolicy = PARALLEL_POLICY["default"]
    if optimizer is None:
        optimizer = policy.optimizer
    if vram_reserve_gib is None:
        vram_reserve_gib = policy.reserve_gib
    if gpu is None:
        gpu = plan_devices(None)[0]
    train: bool = module_phase is Phase.TRAIN_STORE
    profile = _module_profile(model, example_input, gpu, dtype, train)
    return _module_result(profile, gpu, strategy or ParallelStrategy(), infer_interconnect(gpu, interconnect),
                          train, optimizer, vram_reserve_gib)


def _expert_partition(s: ParallelStrategy) -> tuple[int, int]:
    ranks = s.dp * s.tp * s.cp
    # The TP lanes inside an expert must partition the ranks left after forming EP groups.
    expert_tp = math.gcd(s.tp, ranks // s.ep)
    expert_degree = s.ep * expert_tp
    zero_shards = math.gcd(s.dp, ranks // expert_degree) if s.zero_stage == 3 else 1
    return expert_degree, expert_degree * zero_shards


def _llm_trajectory(
    cfg: LLMConfig, q: LLMQuantSpec, gpu: GPU, s: ParallelStrategy, ic: InterconnectSpec,
    batch: int, query_len: int, context_len: int, micro: int, prefill: bool, steps: int = 1,
) -> _kernel.Trajectory:
    """Lower one prefill or autoregressive sequence to context-dependent demands.

    Shapes, routed expert counts and link transfers stay fixed over decode. Only
    attention work, KV reads and overlap windows vary with the token position.
    """
    costs: ServingPolicy = SERVING["inference"]
    tp, cp, pp = s.tp, s.cp, s.pp
    layers = math.ceil(cfg.n_layers / pp)
    full_layers = math.ceil((cfg.n_layers // max(1, cfg.full_attention_interval)) / pp)
    ssm_layers = max(0, layers - full_layers)
    local_queries = math.ceil(query_len / cp) if prefill else 1
    tokens = batch * local_queries
    kv_lanes = min(tp, cfg.kv_heads)
    head_width = cfg.head_dim + cfg.value_head_dim
    b_w, b_a, b_kv = q.weight_bytes_per_elem(), q.act_bytes_per_elem(), q.kv_bytes_per_elem()
    expert_degree, expert_storage_shards = _expert_partition(s)
    expert_params = cfg.d_model * (cfg.d_expert or cfg.d_ff) * cfg.mlp_matrix_count if cfg.is_moe else 0
    active_expert_params = min(cfg.top_k, cfg.n_routed_experts) * expert_params
    active, _, stored, ff_width = _layer_param_breakdown(cfg, tokens, "balanced_uniform")
    # Pool the tokens served by the EP group before counting distinct expert reads.
    pooled_tokens = tokens * (expert_degree // tp)
    hot_experts = min(cfg.n_routed_experts, max(0, pooled_tokens * cfg.top_k)) if cfg.is_moe else 0
    expert_skew = min(s.ep, max(1.0, s.moe_skew_factor))
    routed_reads = min(cfg.n_routed_experts / expert_degree, hot_experts / expert_degree * expert_skew)
    backbone = active - active_expert_params
    head_weights = cfg.vocab_size * cfg.d_model
    logits_tokens = tokens if prefill and cfg.prefill_full_logits else batch
    kv_budget = cfg.sparse_attn_kv_budget
    attend = min(context_len, kv_budget) if kv_budget > 0 else context_len
    attn_share = tp * (1 if prefill else cp)
    attn_per_row: int = full_layers * tokens * cfg.n_q_heads * head_width * (1 if prefill else 2)
    work = (
        2 * layers * tokens * (backbone + active_expert_params * expert_skew) / tp
        + 2 * logits_tokens * head_weights / tp
    )
    element_work = (
        (2 * layers + 1) * costs.norm_flops * tokens * cfg.d_model / (tp if s.sequence_parallel else 1)
        + layers * costs.activation_flops * tokens * ff_width / tp
        + ssm_layers * costs.scan_flops * tokens * cfg.ssm_inner_size * cfg.ssm_state_size / tp
    )
    peak = q.tensor_core_flops(gpu) / 1e6
    alu_peak = gpu.peak_flops("fp32") / 1e6
    kv_unit = batch * math.ceil(cfg.kv_heads / kv_lanes) * head_width * b_kv
    kv_write = kv_unit * local_queries / (1 if prefill else cp)
    ssm_bytes = batch * ssm_layers * cfg.ssm_inner_size * cfg.ssm_state_size * costs.ssm_state_bytes / tp
    hbm = (
        (layers * (backbone / tp + routed_reads * expert_params) + head_weights / tp) * b_w
        + full_layers * kv_write
        + ssm_bytes * (1 if prefill else 2)
        + (tokens * cfg.d_model + logits_tokens * cfg.vocab_size) * b_a / tp
    )

    comm = _Communication(ic, s.comm_protocol)
    hidden = tokens * cfg.d_model * b_a
    expert_tp = math.gcd(tp, (s.dp * tp * cp) // s.ep)
    tp_ep_share = max(1, s.ep // math.gcd(s.ep, s.dp * cp))
    comm.add_tp(hidden, layers * micro, s)
    if not cfg.is_moe or s.ep == 1:
        comm.add_tp(hidden, layers * micro, s)
    elif expert_tp > 1:
        s_exp_tp = replace(s, tp=expert_tp, ep=1, sequence_parallel=False)
        comm.add_tp(hidden / tp_ep_share, layers * micro, s_exp_tp)
    if cfg.is_moe and s.ep > 1:
        ep_hidden = hidden / tp_ep_share
        comm.add("ep", "all_to_all", ep_hidden * cfg.top_k, s.ep, 2 * layers * micro,
                 skew=s.moe_skew_factor, cross_node=s.ep > ic.ranks_per_node)
    if prefill:
        comm.add_context(kv_unit * local_queries, full_layers * micro, s, attn_per_row * attend * micro / (tp * peak))
    elif full_layers:
        # Decode queries are shared across CP ranks. Combine their partial attention outputs.
        comm.add("cp", "all_reduce", hidden / tp, cp, full_layers * micro)
    if s.zero_stage == 3:
        backbone_bytes = (stored - cfg.n_routed_experts * expert_params) * b_w / tp
        comm.add("dp_fsdp", "all_gather", backbone_bytes, s.dp, micro)
        comm.add("dp_fsdp", "all_gather", backbone_bytes, s.dp, (layers - 1) * micro, overlap=1.0)
        expert_dp = expert_storage_shards // expert_degree
        expert_bytes = cfg.n_routed_experts * expert_params * b_w / expert_degree
        comm.add("dp_fsdp", "all_gather", expert_bytes, expert_dp, micro)
        comm.add("dp_fsdp", "all_gather", expert_bytes, expert_dp, (layers - 1) * micro, overlap=1.0)
    # Separately account for the pp - 1 sequential pipeline boundaries.
    comm.add("pp", "p2p", hidden, 2, (pp - 1) * micro,
             cross_node=tp * cp * pp > ic.ranks_per_node)
    sm_ratio = _sm_avail_ratio(gpu, comm.sms)
    wave: _kernel.Wave = _kernel.Wave(
        work=work, work_per_row=attn_per_row / attn_share,
        element_work=element_work,
        element_per_row=full_layers * costs.softmax_flops * (0.5 if prefill else 1) * tokens * cfg.n_q_heads / attn_share,
        bytes=hbm, bytes_per_kv_row=0.0 if prefill else kv_unit * full_layers,
        kv_shards=cp, row_budget=max(0, kv_budget), index_stride=costs.compressed_kv_stride,
    )
    capacity: _kernel.Capacity = _kernel.Capacity(
        matrix_per_us=peak, elements_per_us=alu_peak, bytes_per_us=gpu.BW / 1e6,
        serial_us=(2 * layers + 1) * gpu.tau_graph * 1e6 * micro,
        available_fraction=sm_ratio, microbatches=micro, stages=pp,
    )
    links: _kernel.Communication = _kernel.Communication(
        exposed=list(comm.exposed.items()), hidden=list(comm.overlapped.items()),
        tp_windows=comm.tp_windows,
        bytes=comm.hbm_bytes,
    )
    return _kernel.trajectory(wave, capacity, links, context_len, steps)


def analyze_distributed_llm(
    cfg: LLMConfig, gpu: GPU | None = None, strategy: ParallelStrategy | None = None,
    *, interconnect: InterconnectSpec | str | None = None, prompt_len: int | None = None,
    gen_len: int | None = None, batch_size: int | None = None, quant: LLMQuantSpec | str | None = None,
    phase: str = "both", vram_reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Model prefill and autoregressive generation for a global serving batch."""
    if prompt_len is None:
        prompt_len = settings("legacy")["prompt_len"]
    if batch_size is None:
        batch_size = settings("legacy")["batch_size"]
    if gen_len is None:
        gen_len = settings("fleet_api")["parallel_gen_len"]
    if phase not in ("both", "prefill", "decode", "forward"):
        raise ValueError("LLM serving phase must be prefill, decode, forward, or both")
    if min(prompt_len, batch_size) < 1 or gen_len < 0:
        raise ValueError("batch_size and prompt_len must be positive and gen_len nonnegative")
    if cfg.n_layers < 1 or cfg.kv_heads < 1 or cfg.n_q_heads < 1:
        raise ValueError("LLM layer and head counts must be positive")
    if gpu is None:
        gpu = plan_devices(None)[0]
    s = strategy or ParallelStrategy()
    if s.ep > 1 and (not cfg.is_moe or cfg.n_routed_experts % s.ep):
        raise ValueError("ep must divide the routed expert count")
    ic = infer_interconnect(gpu, interconnect)
    if vram_reserve_gib is None:
        vram_reserve_gib = PARALLEL_POLICY["default"].reserve_gib
    q: LLMQuantSpec = _coerce_quant_spec(plan_dtype() if quant is None else quant)
    steps: int = 0 if phase in ("prefill", "forward") else gen_len
    b_dp = math.ceil(batch_size / s.dp)
    micro = min(s.num_microbatches, b_dp)
    batch = math.ceil(b_dp / micro)
    tp, pp, cp = s.tp, s.pp, s.cp
    _, _, stored, _ = _layer_param_breakdown(cfg, 1, "balanced_uniform")
    expert_params = (cfg.n_routed_experts * cfg.d_model * (cfg.d_expert or cfg.d_ff) * cfg.mlp_matrix_count
                     if cfg.is_moe else 0)
    backbone_params = (
        cfg.n_layers * (stored - expert_params) + cfg.vocab_size * cfg.d_model * (1 if cfg.tie_word_embeddings else 2)
    )
    expert_degree, expert_storage_shards = _expert_partition(s)
    dp_shard = s.dp if s.zero_stage == 3 else 1
    b_w = q.weight_bytes_per_elem()
    weights = (backbone_params / (tp * dp_shard) + cfg.n_layers * expert_params / expert_storage_shards) * b_w / pp
    # The N-gram table is host-offloaded by the LLM preset, and the optional MTP head is inactive here.
    if dp_shard > 1:
        weights += b_w * (stored - expert_params) / tp
        if expert_storage_shards > expert_degree:
            weights += b_w * expert_params / expert_degree
    full_layers = cfg.n_layers // max(1, cfg.full_attention_interval)
    kv_cache = (
        full_layers * b_dp * (prompt_len + steps) * cfg.kv_heads * (cfg.head_dim + cfg.value_head_dim)
        * q.kv_bytes_per_elem() / (min(tp, cfg.kv_heads) * cp * pp)
    )
    ssm_cache = b_dp * (cfg.n_layers - full_layers) * cfg.ssm_inner_size * cfg.ssm_state_size * SERVING["inference"].ssm_state_bytes / (tp * pp)
    workspace = batch * math.ceil(prompt_len / cp) * cfg.d_model * q.act_bytes_per_elem()
    if s.sequence_parallel:
        workspace /= tp

    prefill: _kernel.Trajectory = _llm_trajectory(
        cfg, q, gpu, s, ic, batch, prompt_len, prompt_len, micro, True
    )
    decode: _kernel.Trajectory | None = (
        _llm_trajectory(cfg, q, gpu, s, ic, batch, 1, prompt_len + 1, micro, False, steps)
        if steps else None
    )
    decode_us: float = decode.elapsed_us if decode else 0.0
    ttft: float = prefill.elapsed_us / 1000
    tpot = decode_us / (1000 * steps) if steps else 0.0
    aggregate = batch_size * steps * 1e6 / decode_us if decode_us else 0.0
    saving_ms = 0.0
    if steps and ic.supports_symmetric_mem and s.comm_protocol == _STANDARD:
        # Protocol changes preserve the tensor shapes and routing. Reprice the same decode waves.
        upgraded = replace(s, comm_protocol=_SYMMETRIC)
        symmetric_us: float = _llm_trajectory(
            cfg, q, gpu, upgraded, ic, batch, 1, prompt_len + 1, micro, False, steps
        ).elapsed_us
        saving_ms = max(0.0, (decode_us - symmetric_us) / (1000 * steps))

    return {
        "model": cfg.name,
        "phase": phase if steps else "prefill",
        "strategy": s.to_dict(),
        "interconnect": asdict(ic),
        "world_size": s.world_size,
        "global_batch_size": batch_size,
        "batch_per_dp_microbatch": batch,
        "effective_num_microbatches": micro,
        "expert_shard_way": expert_degree,
        "vram_weights_per_gpu_GiB": weights / _GIB,
        "vram_kv_cache_per_gpu_GiB": kv_cache / _GIB,
        **_vram_result(weights + kv_cache + ssm_cache, workspace, vram_reserve_gib, gpu),
        "TTFT_ms": ttft,
        **prefill_metrics(steps, batch_size * prompt_len, ttft / 1e3),
        "TPOT_mean_ms": tpot,
        "T_e2e_total_ms": ttft + decode_us / 1000,
        "decode_tokens_per_sec_per_gpu": aggregate / s.world_size,
        "aggregate_decode_tokens_per_sec": aggregate,
        "tp_comm_per_tok_ms": decode.tensor_us / (1000 * steps) if decode else 0.0,
        "ep_comm_per_tok_ms": decode.expert_us / (1000 * steps) if decode else 0.0,
        "comm_exposed_us": decode.exposed_us / steps if decode else prefill.exposed_us,
        "protocol_saving_possible_ms": saving_ms,
        "bottleneck": decode.bottleneck if decode else prefill.bottleneck,
    }


def _parallel_candidates(
    world: int, batch: int, protocols: Sequence[str],
    *, cfg: LLMConfig | None, train: bool, blocks: int, allow_cp: bool,
) -> Sequence[ParallelStrategy]:
    # The kernel owns legal factorizations; policy chooses strategies and tie order.
    policy: ParallelPolicy = PARALLEL_POLICY["default"]
    layouts: list[list[int]] = _kernel.layouts(
        world, batch, blocks, cfg.n_q_heads if cfg else 0, cfg.kv_heads if cfg else 0,
        cfg.n_routed_experts if cfg and cfg.is_moe else 0, allow_cp,
    )
    candidates: list[ParallelStrategy] = []
    for degrees, rows in groupby(layouts, key=lambda row: row[:-1]):
        dp, tp, pp, cp, ep = degrees
        micros: list[int] = [row[-1] for row in rows]
        for zero in policy.zero_stages if train and dp > 1 else (0,):
            for micro in micros:
                for sp in policy.sequence_parallel if tp > 1 else (False,):
                    for protocol in protocols:
                        candidates.append(ParallelStrategy(
                            dp=dp, tp=tp, pp=pp, cp=cp, ep=ep, zero_stage=zero,
                            sequence_parallel=sp, num_microbatches=micro, comm_protocol=protocol,
                        ))
    return candidates


def _candidate_metrics(report: dict[str, Any]) -> tuple[float, float, float]:
    return report["latency_us"], -report["throughput_per_sec"], report["peak_vram_per_gpu_GiB"]


def _pareto_frontier(fitting: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from proofline._native.pareto import frontier as _frontier_indices

    if not fitting:
        return []
    ordered: list[dict[str, Any]] = sorted(fitting, key=_candidate_metrics)
    indices: list[int] = _frontier_indices([_candidate_metrics(row) for row in ordered])
    return [ordered[i] for i in indices]


def recommend_optimal_parallelism(
    *, world_size: int | None = None, gpu: GPU | str | None = None, interconnect: InterconnectSpec | str | None = None,
    model: nn.Module | None = None, example_input: Any = None, llm_config: LLMConfig | None = None,
    dtype: Any = None, phase: str = "train", global_batch_size: int | None = None, prompt_len: int | None = None,
    gen_len: int | None = None, objective: str = "max_throughput", allow_protocols: Sequence[str] = _PROTOCOLS,
) -> dict[str, Any]:
    """Rank VRAM-fitting configurations at a fixed global batch."""
    device_count: int
    gpu, device_count = plan_devices(gpu)
    if world_size is None:
        world_size = device_count if device_count > 1 else settings("plan_parallel")["world_size"]
    if global_batch_size is None:
        global_batch_size = settings("fleet_api")["parallel_global_batch_size"]
    if prompt_len is None:
        prompt_len = settings("legacy")["prompt_len"]
    if gen_len is None:
        gen_len = settings("fleet_api")["parallel_gen_len"]
    if not _is_pos_int(world_size) or not _is_pos_int(global_batch_size) or min(int(world_size), int(global_batch_size)) < 1:
        raise ValueError("world_size and global_batch_size must be positive integers")
    if dtype is None:
        dtype = plan_dtype()
    world_size = int(world_size)
    global_batch_size = int(global_batch_size)
    if (model is None) == (llm_config is None) or (model is not None and example_input is None):
        raise ValueError("provide either llm_config or both model and example_input")
    if objective not in ("max_throughput", "min_latency", "pareto"):
        raise ValueError("objective must be max_throughput, min_latency, or pareto")
    if not allow_protocols or any(protocol not in _PROTOCOLS for protocol in allow_protocols):
        raise ValueError("allow_protocols must contain known communication protocols")
    ic = infer_interconnect(gpu, interconnect)
    protocols = tuple(p for p in _PROTOCOLS if p in allow_protocols and (p == _STANDARD or ic.supports_symmetric_mem))
    if not protocols:
        raise ValueError("none of the allowed protocols are supported by the interconnect")

    policy: ParallelPolicy = PARALLEL_POLICY["default"]
    profiles: dict[int, _ModuleProfile] = {}
    train: bool = model is not None and _module_phase(phase) is Phase.TRAIN_STORE
    if model is not None:
        from proofline.evidence.recurrent_and_gap import _scale_batch_spec

        # A one-sample probe determines graph depth and whether sequence partitioning has an attention ring.
        profiles[1] = _module_profile(model, _scale_batch_spec(example_input, 1), gpu, dtype, train)
        blocks = profiles[1].blocks
        allow_cp = profiles[1].attention_blocks > 0

        def evaluate(s: ParallelStrategy) -> dict[str, Any]:
            per_replica: int = math.ceil(global_batch_size / s.dp)
            batch: int = max(1, math.ceil(per_replica / s.num_microbatches))
            if batch not in profiles:
                scaled = _scale_batch_spec(example_input, batch)
                profiles[batch] = _module_profile(model, scaled, gpu, dtype, train)
            result = _module_result(profiles[batch], gpu, s, ic, train, policy.optimizer, policy.reserve_gib)
            latency: float = result["T_step_floor_us"]
            throughput: float = global_batch_size * 1e6 / latency if latency else 0.0
            return {
                **result,
                "global_batch_size": global_batch_size,
                "global_samples_per_sec": throughput,
                "latency_us": latency,
                "throughput_per_sec": throughput,
            }

    else:
        # The mutually exclusive target check above establishes this invariant.
        assert llm_config is not None
        blocks = llm_config.n_layers
        allow_cp = llm_config.n_layers >= max(1, llm_config.full_attention_interval)
        # The default module phase maps to the full generation trajectory for LLMConfig inputs.
        phase = "both" if phase == "train" else phase

        def evaluate(s: ParallelStrategy) -> dict[str, Any]:
            result = analyze_distributed_llm(
                llm_config, gpu, s, interconnect=ic, prompt_len=prompt_len, gen_len=gen_len,
                batch_size=global_batch_size, quant=dtype, phase=phase, vram_reserve_gib=policy.reserve_gib,
            )
            latency: float
            throughput: float
            if result["phase"] == "prefill":
                latency = result["TTFT_ms"] * 1000
                throughput = result["input_tokens_per_sec"]
            elif result["phase"] == "decode":
                latency = result["TPOT_mean_ms"] * 1000
                throughput = result["aggregate_decode_tokens_per_sec"]
            else:
                latency = result["T_e2e_total_ms"] * 1000
                throughput = global_batch_size * gen_len * 1e6 / latency if latency else 0.0
            return {**result, "latency_us": latency, "throughput_per_sec": throughput}

    candidates = _parallel_candidates(
        world_size, global_batch_size, protocols,
        cfg=llm_config, train=train, blocks=blocks, allow_cp=allow_cp,
    )
    results = [evaluate(candidate) for candidate in candidates]
    fitting = [result for result in results if result["fits_vram_per_gpu"]]
    frontier = _pareto_frontier(fitting)
    if not frontier:
        if not results:
            advice = [
                (f"No valid parallel factorization of world_size={world_size} matched head/layer counts and "
                f"global_batch_size={global_batch_size} (increase global_batch_size or adjust world_size).")
            ]
        else:
            advice = [f"None of the {len(results)} valid layouts fit the per-GPU VRAM budget."]
            lightest = min(results, key=lambda result: result["peak_vram_per_gpu_GiB"])
            advice.append(f"The lightest layout needs {lightest['peak_vram_per_gpu_GiB']:.2f} GiB per GPU.")
        return {"best": None, "pareto_frontier": [], "advice": advice, "world_size": world_size,
                "num_candidates": len(results), "num_fitting_candidates": 0, "symmetric_sol_upgrade_gain": None}

    def objective_key(result: dict[str, Any]) -> tuple[float, ...]:
        latency, negative_throughput, vram = _candidate_metrics(result)
        strategy = result["strategy"]
        preference = (strategy["tp"] > ic.ranks_per_node, not strategy["sequence_parallel"])
        if objective == "min_latency":
            return latency, negative_throughput, vram, *preference
        if objective == "pareto":
            tps = max(1e-9, -negative_throughput)
            return latency / tps, latency, vram, *preference
        return negative_throughput, latency, vram, *preference

    best = min(frontier, key=objective_key)
    s = ParallelStrategy(**best["strategy"])
    advice = [
        (f"DP={s.dp}, TP={s.tp}, PP={s.pp}, CP={s.cp}, EP={s.ep}, ZeRO-{s.zero_stage} gives "
        f"{best['latency_us']:.2f} us and {best['throughput_per_sec']:.1f} "
        f"{'samples' if model is not None else 'tokens'}/s at {best['peak_vram_per_gpu_GiB']:.2f} GiB per GPU "
        f"for a global batch of {global_batch_size}.")
    ]
    alternatives = [result for result in fitting if result["strategy"] != best["strategy"] and
                    result["strategy"]["comm_protocol"] == s.comm_protocol]
    comparison = min(alternatives, key=objective_key) if alternatives else None
    if model is not None and s.tp == 1 and ic.topology == "pcie_p2p":
        tp_options = [result for result in alternatives if result["strategy"]["tp"] > 1]
        if tp_options:
            comparison = min(tp_options, key=objective_key)
    if comparison:
        other = comparison["strategy"]
        advice.append(
            f"DP={other['dp']}, TP={other['tp']}, PP={other['pp']}, CP={other['cp']}, EP={other['ep']}, "
            f"ZeRO-{other['zero_stage']} and {other['num_microbatches']} microbatches take {comparison['latency_us']:.2f} us "
            f"with {comparison['comm_exposed_us']:.2f} us exposed communication on {ic.bw_uni_gbs:g} GB/s links."
        )
    else:
        advice.append(f"{len(fitting)} of {len(results)} candidates fit. The selected layout is limited by "
                      f"{best['bottleneck'].replace('_', ' ')} in the model.")
    gain = None
    if ic.supports_symmetric_mem:
        standard = best if s.comm_protocol == _STANDARD else evaluate(replace(s, comm_protocol=_STANDARD))
        symmetric = best if s.comm_protocol == _SYMMETRIC else evaluate(replace(s, comm_protocol=_SYMMETRIC))
        saved = standard["latency_us"] - symmetric["latency_us"]
        fraction = saved / standard["latency_us"] if standard["latency_us"] else 0.0
        gain = {"latency_saved_us": saved, "latency_reduction_pct": 100 * fraction}
        advice.append(
            f"On the same layout, symmetric_sol changes the modeled latency from {standard['latency_us']:.2f} to "
            f"{symmetric['latency_us']:.2f} us ({100 * fraction:+.1f}% latency reduction). "
            "NCCL 2.27/2.28 support depends on the selected path and hardware (arXiv:2607.16100)."
        )
    if s.tp > 1:
        toggled = evaluate(replace(s, sequence_parallel=not s.sequence_parallel))
        saved = abs(toggled["peak_vram_per_gpu_GiB"] - best["peak_vram_per_gpu_GiB"])
        advice.append(f"Sequence parallelism frees {saved:.3f} GiB per GPU here. "
                      f"With SP {'disabled' if s.sequence_parallel else 'enabled'}, the estimate is {toggled['latency_us']:.2f} us.")
    if s.pp > 1:
        b_dp_cur = math.ceil(global_batch_size / s.dp)
        next_micro = next((m for m in _kernel.divisors(b_dp_cur) if m > s.num_microbatches), None)
        if next_micro is not None:
            larger = evaluate(replace(s, num_microbatches=next_micro))
            advice.append(f"Using {next_micro} microbatches at the same global batch gives "
                          f"{larger['latency_us']:.2f} us and {larger['peak_vram_per_gpu_GiB']:.2f} GiB per GPU.")
        else:
            bubble = (s.pp - 1) / (s.num_microbatches + s.pp - 1)
            advice.append(f"The fixed batch allows at most {s.num_microbatches} microbatches per DP replica. "
                          f"The pipeline bubble is {100 * bubble:.1f}%.")
    return {
        "best": best, "pareto_frontier": frontier, "advice": advice, "world_size": world_size,
        "num_candidates": len(results), "num_fitting_candidates": len(fitting),
        "symmetric_sol_upgrade_gain": gain,
    }


def prove_distributed_step_z3(
    model: nn.Module, example_input: Any, gpu: GPU | None = None, strategy: ParallelStrategy | None = None,
    *, interconnect: InterconnectSpec | str | None = None, dtype: Any = None,
    phase: str = "train", eps_rel: float = 1e-7,
) -> dict[str, Any]:
    """Prove the distributed step inequality in the modeled schedule."""
    if not 0 < eps_rel < 1:
        raise ValueError("eps_rel must be between zero and one")
    import z3

    report = analyze_distributed_module(model, example_input, gpu, strategy,
                                        interconnect=interconnect, dtype=dtype, phase=phase)

    def qval(val: float) -> Any:
        frac = Fraction(max(0.0, float(val)))
        return z3.Q(frac.numerator, frac.denominator)

    exposed, overlap, step = z3.Reals("T_exposed T_overlapped T_step")
    s = report["strategy"]
    micro, pp = s["num_microbatches"], s["pp"]
    solver = z3.Solver()
    solver.set(unsat_core=True)
    tc_us = qval(report["model_work_flops_per_gpu"]) / qval(max(1e-9, report["flops_available_per_us"]))
    alu_us = qval(report["opt_work_flops_per_gpu"]) / qval(max(1e-9, report["alu_flops_available_per_us"]))
    constraints = {
        "nonnegative_step": step >= 0,
        "exposed_collectives": exposed >= qval(report["comm_exposed_us"]),
        "compute_capacity": overlap >= tc_us + alu_us,
        "hbm_capacity": overlap * qval(max(1e-9, report["hbm_bytes_per_us"])) >= qval(report["hbm_bytes_per_gpu"]),
        "overlapped_collectives": overlap >= qval(report["comm_overlapped_us"]),
        "pipeline_schedule": micro * step >= (micro + pp - 1) * (overlap + exposed),
    }
    for label, constraint in constraints.items():
        solver.assert_and_track(constraint, label)

    bound = qval(report["T_step_floor_us"])
    eps_q = qval(eps_rel)
    solver.push()
    if float(report["T_step_floor_us"]) > 0.0:
        solver.assert_and_track(step < bound * (1 - eps_q), "faster_step")
    else:
        solver.assert_and_track(step < 0, "faster_step")
    lower_status = solver.check()
    core = [str(label) for label in solver.unsat_core()] if lower_status == z3.unsat else []
    solver.pop()
    solver.add(step <= bound * z3.Q(100001, 100000) + z3.Q(1, 1000000))
    witness_status = solver.check()
    return {
        "proven": lower_status == z3.unsat and witness_status == z3.sat,
        "unsat_core": core,
        "lower_status": str(lower_status),
        "witness_status": str(witness_status),
        "T_step_floor_us": report["T_step_floor_us"],
        "strategy": report["strategy"],
    }


from proofline.graph.lean_utils import safe_lean_ident as _safe_lean_ns
from proofline.graph.lean_utils import write_and_verify_lean


def _lean_certificate_source(report: dict[str, Any], model_name: str = "Model") -> tuple[str, int]:
    flops_rate = max(1, math.ceil(report["flops_available_per_us"]))
    alu_rate = max(1, math.ceil(report["alu_flops_available_per_us"]))
    hbm_rate = max(1, math.ceil(report["hbm_bytes_per_us"]))
    model_flops = max(0, math.floor(report["model_work_flops_per_gpu"]))
    opt_flops = max(0, math.floor(report["opt_work_flops_per_gpu"]))
    hbm = max(0, math.floor(report["hbm_bytes_per_gpu"]))
    exposed = max(0, math.floor(Fraction(max(0.0, float(report["comm_exposed_us"]))) * 1000))
    comm = max(0, math.floor(Fraction(max(0.0, float(report["comm_overlapped_us"]))) * 1000))
    s = report["strategy"]
    micro = max(1, int(s["num_microbatches"]))
    slots = micro + int(s["pp"]) - 1
    tc_ns = (1000 * model_flops) // flops_rate
    alu_ns = (1000 * opt_flops) // alu_rate
    compute_ns = tc_ns + alu_ns
    hbm_ns = (1000 * hbm) // hbm_rate
    busy_ns = max(compute_ns, hbm_ns, comm)
    certified_ns = slots * (exposed + busy_ns) // micro
    ns = _safe_lean_ns(f"DistStep_{model_name}_dp{s['dp']}_tp{s['tp']}_pp{s['pp']}")
    source = f"""import Std

namespace {ns}

def flopsPerUs : Nat := {flops_rate}
def aluFlopsPerUs : Nat := {alu_rate}
def hbmBytesPerUs : Nat := {hbm_rate}
def modelWorkFlops : Nat := {model_flops}
def optWorkFlops : Nat := {opt_flops}
def hbmBytes : Nat := {hbm}
def exposedNs : Nat := {exposed}
def collectiveOverlapNs : Nat := {comm}
def overlapFloorNs : Nat := {busy_ns}
def microbatches : Nat := {micro}
def pipelineSlots : Nat := {slots}
def certifiedNs : Nat := {certified_ns}

structure ValidSchedule where
  stepNs : Nat
  exposedTimeNs : Nat
  tcTimeNs : Nat
  aluTimeNs : Nat
  overlappedTimeNs : Nat
  exposed_ok : exposedNs ≤ exposedTimeNs
  tc_ok : 1000 * modelWorkFlops ≤ flopsPerUs * tcTimeNs
  alu_ok : 1000 * optWorkFlops ≤ aluFlopsPerUs * aluTimeNs
  compute_split_ok : tcTimeNs + aluTimeNs ≤ overlappedTimeNs
  hbm_ok : 1000 * hbmBytes ≤ hbmBytesPerUs * overlappedTimeNs
  comm_ok : collectiveOverlapNs ≤ overlappedTimeNs
  pipeline_ok : pipelineSlots * (exposedTimeNs + overlappedTimeNs) ≤ microbatches * stepNs

theorem distributed_step_lower_bound (s : ValidSchedule) : certifiedNs ≤ s.stepNs := by
  have htc : {tc_ns} ≤ s.tcTimeNs :=
    Nat.le_of_mul_le_mul_left (Nat.le_trans (by decide : flopsPerUs * {tc_ns} ≤ 1000 * modelWorkFlops)
      s.tc_ok) (by decide)
  have halu : {alu_ns} ≤ s.aluTimeNs :=
    Nat.le_of_mul_le_mul_left (Nat.le_trans (by decide : aluFlopsPerUs * {alu_ns} ≤ 1000 * optWorkFlops)
      s.alu_ok) (by decide)
  have compute : {compute_ns} ≤ s.overlappedTimeNs :=
    Nat.le_trans (Nat.add_le_add htc halu) s.compute_split_ok
  have hbm : {hbm_ns} ≤ s.overlappedTimeNs :=
    Nat.le_of_mul_le_mul_left (Nat.le_trans (by decide : hbmBytesPerUs * {hbm_ns} ≤ 1000 * hbmBytes)
      s.hbm_ok) (by decide)
  have overlap : overlapFloorNs ≤ s.overlappedTimeNs := by
    have which : overlapFloorNs ≤ {compute_ns} ∨ overlapFloorNs ≤ {hbm_ns} ∨
        overlapFloorNs ≤ collectiveOverlapNs := by decide
    rcases which with h | h | h
    · exact Nat.le_trans h compute
    · exact Nat.le_trans h hbm
    · exact Nat.le_trans h s.comm_ok
  have time : exposedNs + overlapFloorNs ≤ s.exposedTimeNs + s.overlappedTimeNs :=
    Nat.add_le_add s.exposed_ok overlap
  have rounded : microbatches * certifiedNs ≤ pipelineSlots * (exposedNs + overlapFloorNs) := by decide
  exact Nat.le_of_mul_le_mul_left
    (Nat.le_trans rounded (Nat.le_trans (Nat.mul_le_mul_left pipelineSlots time) s.pipeline_ok)) (by decide)

#print axioms distributed_step_lower_bound

end {ns}
"""
    return source, certified_ns


def emit_distributed_lean4_certificate(
    model: nn.Module, example_input: Any, gpu: GPU | None = None, strategy: ParallelStrategy | None = None,
    out_path: str | Path = "DistStepCert.lean", *, interconnect: InterconnectSpec | str | None = None,
    dtype: Any = None, phase: str = "train", verify: bool = False,
) -> dict[str, Any]:
    """Write a standalone Lean certificate with conservatively rounded inputs."""
    report = analyze_distributed_module(model, example_input, gpu, strategy,
                                        interconnect=interconnect, dtype=dtype, phase=phase)
    source, certified_ns = _lean_certificate_source(report, model.__class__.__name__)
    lv = write_and_verify_lean(source, out_path, verify=verify, timeout_s=60)
    return {
        "lean_file": str(Path(out_path)),
        "certified_ns": certified_ns,
        "T_step_floor_us": report["T_step_floor_us"],
        "verified": lv["verified"],
        "exit_code": lv["exit_code"],
        "stdout": lv["stdout"],
    }
