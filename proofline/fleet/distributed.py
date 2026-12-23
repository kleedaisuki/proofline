"""Zero-GPU collective, parallelism, and distributed step bounds."""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline._native import distributed as _kernel
from proofline._native import parallel as _parallel
from proofline.config import settings
from proofline.fleet.communication import (
    _PROTOCOLS,
    _STANDARD,
    _SYMMETRIC,
    ParallelStrategy,
    _fabric,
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
from proofline.serving.generation import SERVING, architecture, prefill_metrics
from proofline.serving.llm_moe import (
    LLMConfig,
    LLMQuantSpec,
    _coerce_quant_spec,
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
    children: Iterable[Any]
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


def _module_profile(
    model: nn.Module, example_input: Any, gpu: GPU, dtype: Any, train: bool
) -> _ModuleProfile:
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
        node
        for node in dag.nodes
        if node.kind in ("gemm", "conv", "deform_conv", "sdpa", "recurrent_step", "local_prop")
    ]
    # Paired projections usually end at the hidden size and pass through a wider interior.
    payload = min(
        (node.attrs["out_bytes"] for node in compute_ops if node.attrs.get("out_bytes")), default=0.0
    )
    attention = [node for node in dag.nodes if node.kind == "sdpa"]
    attention_work = sum(node.W_fwd + (node.W_bwd_dx + node.W_bwd_dw if train else 0.0) for node in attention)
    kv_payload = max((node.Q_fwd - 2 * node.attrs.get("out_bytes", 0.0) for node in attention), default=0.0)
    shape = _shape_of(example_input)
    container_blocks = max(
        (
            len(m)
            for m in model.modules()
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
        len(attention),
        attention_work,
        max(0.0, kv_payload),
        max(1, shape[0]) if shape else 1,
        float(dtype_bytes(dag.dtype)),
        dag.dtype,
    )


def _target(
    gpu: GPU,
    ic: InterconnectSpec,
    matrix_rate: float,
    reserve: float,
) -> _parallel.Target:
    if not math.isfinite(reserve) or reserve < 0:
        raise ValueError("vram_reserve_gib must be finite and nonnegative")
    policy: ParallelPolicy = PARALLEL_POLICY["default"]
    shared: bool = gpu.vendor in policy.shared_compute_vendors and gpu.sm_count >= policy.min_shared_sms
    return _parallel.Target(
        _fabric(ic, ic.topology in policy.switched_topologies),
        matrix_rate / 1e6,
        gpu.peak_flops("fp32") / 1e6,
        gpu.BW / 1e6,
        gpu.tau_graph * 1e6,
        gpu.usable_vram_bytes(reserve_gib=reserve),
        gpu.sm_count if shared else 0,
        ic.comm_sms_standard,
        ic.comm_sms_symmetric,
        ic.topology == "pcie_p2p",
        policy.min_compute_fraction,
        policy.async_tp_fraction,
        policy.gradient_overlap,
        policy.sharded_activation_fraction,
    )


def _strategy(s: ParallelStrategy) -> _parallel.Strategy:
    return _parallel.Strategy(
        s.dp,
        s.tp,
        s.pp,
        s.cp,
        s.ep,
        s.num_microbatches,
        s.zero_stage,
        s.sequence_parallel,
        s.comm_protocol == _SYMMETRIC,
        s.async_tp_overlap,
        s.moe_skew_factor,
    )


def _degrees(s: _parallel.Strategy) -> ParallelStrategy:
    return ParallelStrategy(
        dp=s.dp,
        tp=s.tp,
        pp=s.pp,
        cp=s.cp,
        ep=s.ep,
        num_microbatches=s.microbatches,
        zero_stage=s.zero,
        sequence_parallel=s.sequence,
        comm_protocol=_SYMMETRIC if s.symmetric else _STANDARD,
        async_tp_overlap=s.async_tp,
        moe_skew_factor=s.skew,
    )


def _vram_result(row: _parallel.Estimate, target: _parallel.Target) -> dict[str, Any]:
    return {
        "vram_static_per_gpu_GiB": row.static_bytes / _GIB,
        "vram_act_per_gpu_GiB": row.activation_bytes / _GIB,
        "peak_vram_per_gpu_GiB": (row.static_bytes + row.activation_bytes) / _GIB,
        "usable_vram_per_gpu_GiB": target.usable / _GIB,
        "fits_vram_per_gpu": row.fits,
    }


def _microbatch(
    profile: _ModuleProfile, train: bool, optimizer: str, *, requested_batch: int | None = None
) -> _parallel.Microbatch:
    b: float = profile.elem_bytes
    param_bytes: float = profile.parameters * b
    grad_bytes: float = profile.trainable * max(2.0, b) if train else 0.0
    opt_bytes, opt_hbm, opt_work = _opt_bytes_and_traffic_per_param(optimizer if train else "none", b, True)
    fsdp_unit_bytes: float = (
        param_bytes / profile.blocks if profile.blocks > 1 else min(param_bytes, profile.max_param_elems * b)
    )
    module: _kernel.Module = _kernel.Module(
        work=profile.work,
        traffic=profile.hbm,
        activations=profile.saved,
        weights=param_bytes,
        gradients=grad_bytes,
        buffers=profile.buffers,
        gather_unit=fsdp_unit_bytes,
        optimizer_bytes=profile.trainable * opt_bytes,
        optimizer_traffic=profile.trainable * opt_hbm,
        optimizer_work=profile.trainable * opt_work,
    )
    return _parallel.Microbatch(
        # A scalar or a captured constant can precede the batched input.
        requested_batch if requested_batch is not None else profile.batch,
        profile.blocks,
        profile.attention_blocks,
        profile.act_payload,
        profile.kv_payload,
        profile.attention_work,
        module,
    )


def _module_report(
    row: _parallel.Estimate, target: _parallel.Target, ic: InterconnectSpec, train: bool, global_batch: int
) -> dict[str, Any]:
    s: ParallelStrategy = _degrees(row.strategy)
    comm = row.cost
    assert isinstance(comm, _parallel.ModuleCost)
    rank: _kernel.Partition = comm.rank
    result: _kernel.Step = comm.step
    step: float = row.latency_us
    sm_ratio: float = comm.available_share
    model_work: float = rank.model_work
    opt_work_gpu: float = rank.optimizer_work
    work: float = model_work + opt_work_gpu
    hbm: float = rank.traffic + 2 * comm.link_bytes
    return {
        "strategy": s.to_dict(),
        "world_size": s.world_size,
        "interconnect": asdict(ic),
        "phase": "train" if train else "forward",
        "global_batch_size": global_batch,
        "batch_per_dp_microbatch": row.local_batch,
        **_vram_result(row, target),
        "W_per_gpu_GFLOP": work / 1e9,
        "Q_hbm_per_gpu_MB": hbm / 1e6,
        "work_flops_per_gpu": work,
        "model_work_flops_per_gpu": model_work,
        "opt_work_flops_per_gpu": opt_work_gpu,
        "hbm_bytes_per_gpu": hbm,
        "flops_available_per_us": target.matrix_rate * sm_ratio,
        "alu_flops_available_per_us": target.scalar_rate * sm_ratio,
        "hbm_bytes_per_us": target.bandwidth,
        "comm_sms_used": comm.sms,
        "sm_avail_ratio": sm_ratio,
        "comm_exposed_us": comm.exposed,
        "comm_overlapped_us": comm.hidden,
        "comm_exposed_by_axis_us": dict(comm.exposed_axes),
        "comm_overlapped_by_axis_us": dict(comm.hidden_axes),
        "comm_total_MB": comm.link_bytes / 1e6,
        "hbm_comm_bytes": 2 * comm.link_bytes,
        "pipeline_bubble_fraction": result.bubble_fraction,
        "T_overlapped_us": result.busy_us,
        "T_step_floor_us": step,
        "global_samples_per_sec": row.throughput,
        "scaling_efficiency_pct": 100 * result.solo_us / (s.world_size * step) if step else 0.0,
        "bottleneck": row.bottleneck,
    }


def _module_phase(value: str) -> Phase:
    phase: Phase = Phase.parse(value)
    if phase is Phase.TRAIN_REMAT:
        raise ValueError("module phase must be train, forward, or both (training step)")
    return phase


def analyze_distributed_module(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | None = None,
    strategy: ParallelStrategy | None = None,
    *,
    interconnect: InterconnectSpec | str | None = None,
    dtype: Any = None,
    phase: str = "train",
    optimizer: str | None = None,
    vram_reserve_gib: float | None = None,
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
    ic: InterconnectSpec = infer_interconnect(gpu, interconnect)
    target: _parallel.Target = _target(gpu, ic, gpu.peak_flops(profile.dtype), vram_reserve_gib)
    s: ParallelStrategy = strategy or ParallelStrategy()
    workload: _parallel.Training = _parallel.Training(train, [_microbatch(profile, train, optimizer)])
    row: _parallel.Estimate = _parallel.evaluate(target, workload, _strategy(s))
    return _module_report(row, target, ic, train, profile.batch * s.dp * s.num_microbatches)


def _generation(
    cfg: LLMConfig,
    q: LLMQuantSpec,
    prompt_len: int,
    gen_len: int,
    batch_size: int,
    phase: str,
) -> _parallel.Generation:
    modes: dict[str, _parallel.Phase] = {
        "prefill": _parallel.Phase.PREFILL,
        "forward": _parallel.Phase.PREFILL,
        "decode": _parallel.Phase.DECODE,
        "both": _parallel.Phase.BOTH,
    }
    if phase not in modes:
        raise ValueError("LLM serving phase must be prefill, decode, forward, or both")
    if min(prompt_len, batch_size) < 1 or gen_len < 0:
        raise ValueError("batch_size and prompt_len must be positive and gen_len nonnegative")
    if cfg.n_layers < 1 or cfg.kv_heads < 1 or cfg.n_q_heads < 1:
        raise ValueError("LLM layer and head counts must be positive")
    return _parallel.Generation(
        architecture(cfg),
        SERVING["inference"].coefficients(),
        q.weight_bytes_per_elem(),
        q.act_bytes_per_elem(),
        q.kv_bytes_per_elem(),
        cfg.ssm_inner_size * cfg.ssm_state_size,
        cfg.top_k,
        prompt_len,
        gen_len,
        batch_size,
        modes[phase],
    )


def _generation_report(
    row: _parallel.Estimate,
    target: _parallel.Target,
    ic: InterconnectSpec,
    cfg: LLMConfig,
    prompt_len: int,
    gen_len: int,
    batch_size: int,
    phase: str,
) -> dict[str, Any]:
    s: ParallelStrategy = _degrees(row.strategy)
    cost = row.cost
    assert isinstance(cost, _parallel.GenerationCost)
    steps: int = 0 if phase in ("prefill", "forward") else gen_len
    prefill: _kernel.Trajectory = cost.prefill
    decode: _kernel.Trajectory | None = cost.decode if steps else None
    decode_us: float = decode.elapsed_us if decode else 0.0
    ttft: float = prefill.elapsed_us / 1000
    tpot: float = decode_us / (1000 * steps) if steps else 0.0
    aggregate: float = batch_size * steps * 1e6 / decode_us if decode_us else 0.0
    return {
        "model": cfg.name,
        "phase": phase if steps else "prefill",
        "strategy": s.to_dict(),
        "interconnect": asdict(ic),
        "world_size": s.world_size,
        "global_batch_size": batch_size,
        "batch_per_dp_microbatch": row.local_batch,
        "effective_num_microbatches": cost.microbatches,
        "expert_shard_way": cost.expert_degree,
        "vram_weights_per_gpu_GiB": cost.weights / _GIB,
        "vram_kv_cache_per_gpu_GiB": cost.cache / _GIB,
        **_vram_result(row, target),
        "TTFT_ms": ttft,
        **prefill_metrics(steps, batch_size * prompt_len, ttft / 1e3),
        "TPOT_mean_ms": tpot,
        "T_e2e_total_ms": ttft + decode_us / 1000,
        "decode_tokens_per_sec_per_gpu": aggregate / s.world_size,
        "aggregate_decode_tokens_per_sec": aggregate,
        "tp_comm_per_tok_ms": decode.tensor_us / (1000 * steps) if decode else 0.0,
        "ep_comm_per_tok_ms": decode.expert_us / (1000 * steps) if decode else 0.0,
        "comm_exposed_us": decode.exposed_us / steps if decode else prefill.exposed_us,
        "protocol_saving_possible_ms": cost.saving_ms,
        "bottleneck": decode.bottleneck if decode else prefill.bottleneck,
    }


def analyze_distributed_llm(
    cfg: LLMConfig,
    gpu: GPU | None = None,
    strategy: ParallelStrategy | None = None,
    *,
    interconnect: InterconnectSpec | str | None = None,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    batch_size: int | None = None,
    quant: LLMQuantSpec | str | None = None,
    phase: str = "both",
    vram_reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Model prefill and autoregressive generation for a global serving batch."""
    if prompt_len is None:
        prompt_len = settings("legacy")["prompt_len"]
    if batch_size is None:
        batch_size = settings("legacy")["batch_size"]
    if gen_len is None:
        gen_len = settings("fleet_api")["parallel_gen_len"]
    if gpu is None:
        gpu = plan_devices(None)[0]
    s = strategy or ParallelStrategy()
    ic = infer_interconnect(gpu, interconnect)
    if vram_reserve_gib is None:
        vram_reserve_gib = PARALLEL_POLICY["default"].reserve_gib
    q: LLMQuantSpec = _coerce_quant_spec(plan_dtype() if quant is None else quant)
    workload: _parallel.Generation = _generation(cfg, q, prompt_len, gen_len, batch_size, phase)
    target: _parallel.Target = _target(gpu, ic, q.tensor_core_flops(gpu), vram_reserve_gib)
    row: _parallel.Estimate = _parallel.evaluate(target, workload, _strategy(s))
    return _generation_report(row, target, ic, cfg, prompt_len, gen_len, batch_size, phase)


def recommend_optimal_parallelism(
    *,
    world_size: int | None = None,
    gpu: GPU | str | None = None,
    interconnect: InterconnectSpec | str | None = None,
    model: nn.Module | None = None,
    example_input: Any = None,
    llm_config: LLMConfig | None = None,
    dtype: Any = None,
    phase: str = "train",
    global_batch_size: int | None = None,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    objective: str = "max_throughput",
    allow_protocols: Sequence[str] = _PROTOCOLS,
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
    if (
        not _is_pos_int(world_size)
        or not _is_pos_int(global_batch_size)
        or min(int(world_size), int(global_batch_size)) < 1
    ):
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
    protocols = tuple(
        p for p in _PROTOCOLS if p in allow_protocols and (p == _STANDARD or ic.supports_symmetric_mem)
    )
    if not protocols:
        raise ValueError("none of the allowed protocols are supported by the interconnect")

    policy: ParallelPolicy = PARALLEL_POLICY["default"]
    search: _parallel.Search = _parallel.Search(
        world_size,
        global_batch_size,
        policy.zero_stages,
        policy.sequence_parallel,
        [p == _SYMMETRIC for p in protocols],
        policy.moe_skew_factor,
        {
            "max_throughput": _parallel.Objective.THROUGHPUT,
            "min_latency": _parallel.Objective.LATENCY,
            "pareto": _parallel.Objective.PARETO,
        }[objective],
    )
    workload: _parallel.Training | _parallel.Generation
    target: _parallel.Target
    train: bool = model is not None and _module_phase(phase) is Phase.TRAIN_STORE
    if model is not None:
        from proofline.evidence.recurrent_and_gap import _scale_batch_spec

        # The host only captures requested shapes. Search and what-if alternatives run natively.
        probe: _ModuleProfile = _module_profile(model, _scale_batch_spec(example_input, 1), gpu, dtype, train)
        profiles: list[_parallel.Microbatch] = [_microbatch(probe, train, policy.optimizer)]
        for batch in _parallel.required_batches(search, probe.blocks, probe.attention_blocks > 0):
            if batch != 1:
                profile: _ModuleProfile = _module_profile(
                    model, _scale_batch_spec(example_input, batch), gpu, dtype, train
                )
                profiles.append(_microbatch(profile, train, policy.optimizer, requested_batch=batch))
        workload = _parallel.Training(train, profiles)
        target = _target(gpu, ic, gpu.peak_flops(probe.dtype), policy.reserve_gib)
    else:
        assert llm_config is not None
        phase = "both" if phase == "train" else phase
        q: LLMQuantSpec = _coerce_quant_spec(dtype)
        workload = _generation(llm_config, q, prompt_len, gen_len, global_batch_size, phase)
        target = _target(gpu, ic, q.tensor_core_flops(gpu), policy.reserve_gib)

    selection: _parallel.Recommendation = _parallel.recommend(target, workload, search)

    def report(row: _parallel.Estimate) -> dict[str, Any]:
        result: dict[str, Any]
        if llm_config is not None:
            result = _generation_report(
                row, target, ic, llm_config, prompt_len, gen_len, global_batch_size, phase
            )
        else:
            result = _module_report(row, target, ic, train, global_batch_size)
        return {**result, "latency_us": row.latency_us, "throughput_per_sec": row.throughput}

    frontier: list[dict[str, Any]] = [report(row) for row in selection.frontier]
    if not frontier:
        if not selection.candidates:
            advice = [
                (
                    f"No valid parallel factorization of world_size={world_size} matched head/layer counts and "
                    f"global_batch_size={global_batch_size} (increase global_batch_size or adjust world_size)."
                )
            ]
        else:
            advice = [f"None of the {selection.candidates} valid layouts fit the per-GPU VRAM budget."]
            assert selection.least_bytes is not None
            advice.append(f"The lightest layout needs {selection.least_bytes / _GIB:.2f} GiB per GPU.")
        return {
            "best": None,
            "pareto_frontier": [],
            "advice": advice,
            "world_size": world_size,
            "num_candidates": selection.candidates,
            "num_fitting_candidates": 0,
            "symmetric_sol_upgrade_gain": None,
        }

    assert selection.best is not None
    best: dict[str, Any] = report(selection.best)
    s: ParallelStrategy = _degrees(selection.best.strategy)
    advice = [
        (
            f"DP={s.dp}, TP={s.tp}, PP={s.pp}, CP={s.cp}, EP={s.ep}, ZeRO-{s.zero_stage} gives "
            f"{best['latency_us']:.2f} us and {best['throughput_per_sec']:.1f} "
            f"{'samples' if model is not None else 'tokens'}/s at {best['peak_vram_per_gpu_GiB']:.2f} GiB per GPU "
            f"for a global batch of {global_batch_size}."
        )
    ]
    comparison: dict[str, Any] | None = report(selection.comparison) if selection.comparison else None
    if comparison:
        other = comparison["strategy"]
        advice.append(
            f"DP={other['dp']}, TP={other['tp']}, PP={other['pp']}, CP={other['cp']}, EP={other['ep']}, "
            f"ZeRO-{other['zero_stage']} and {other['num_microbatches']} microbatches take {comparison['latency_us']:.2f} us "
            f"with {comparison['comm_exposed_us']:.2f} us exposed communication on {ic.bw_uni_gbs:g} GB/s links."
        )
    else:
        advice.append(
            f"{selection.fitting} of {selection.candidates} candidates fit. The selected layout is limited by "
            f"{best['bottleneck'].replace('_', ' ')} in the model."
        )
    gain = None
    if selection.protocol_us is not None:
        standard, symmetric = selection.protocol_us
        saved = standard - symmetric
        fraction = saved / standard if standard else 0.0
        gain = {"latency_saved_us": saved, "latency_reduction_pct": 100 * fraction}
        advice.append(
            f"On the same layout, symmetric_sol changes the modeled latency from {standard:.2f} to "
            f"{symmetric:.2f} us ({100 * fraction:+.1f}% latency reduction). "
            "NCCL 2.27/2.28 support depends on the selected path and hardware (arXiv:2607.16100)."
        )
    if selection.toggled:
        toggled = report(selection.toggled)
        saved = abs(toggled["peak_vram_per_gpu_GiB"] - best["peak_vram_per_gpu_GiB"])
        advice.append(
            f"Sequence parallelism frees {saved:.3f} GiB per GPU here. "
            f"With SP {'disabled' if s.sequence_parallel else 'enabled'}, the estimate is {toggled['latency_us']:.2f} us."
        )
    if s.pp > 1:
        if selection.larger:
            next_micro = selection.larger.strategy.microbatches
            larger = report(selection.larger)
            advice.append(
                f"Using {next_micro} microbatches at the same global batch gives "
                f"{larger['latency_us']:.2f} us and {larger['peak_vram_per_gpu_GiB']:.2f} GiB per GPU."
            )
        else:
            bubble = (s.pp - 1) / (s.num_microbatches + s.pp - 1)
            advice.append(
                f"The fixed batch allows at most {s.num_microbatches} microbatches per DP replica. "
                f"The pipeline bubble is {100 * bubble:.1f}%."
            )
    return {
        "best": best,
        "pareto_frontier": frontier,
        "advice": advice,
        "world_size": world_size,
        "num_candidates": selection.candidates,
        "num_fitting_candidates": selection.fitting,
        "symmetric_sol_upgrade_gain": gain,
    }


def prove_distributed_step_z3(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | None = None,
    strategy: ParallelStrategy | None = None,
    *,
    interconnect: InterconnectSpec | str | None = None,
    dtype: Any = None,
    phase: str = "train",
    eps_rel: float = 1e-7,
) -> dict[str, Any]:
    """Prove the distributed step inequality in the modeled schedule."""
    if not 0 < eps_rel < 1:
        raise ValueError("eps_rel must be between zero and one")
    import z3

    report = analyze_distributed_module(
        model, example_input, gpu, strategy, interconnect=interconnect, dtype=dtype, phase=phase
    )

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
        "hbm_capacity": overlap * qval(max(1e-9, report["hbm_bytes_per_us"]))
        >= qval(report["hbm_bytes_per_gpu"]),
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
    model: nn.Module,
    example_input: Any,
    gpu: GPU | None = None,
    strategy: ParallelStrategy | None = None,
    out_path: str | Path = "DistStepCert.lean",
    *,
    interconnect: InterconnectSpec | str | None = None,
    dtype: Any = None,
    phase: str = "train",
    verify: bool = False,
) -> dict[str, Any]:
    """Write a standalone Lean certificate with conservatively rounded inputs."""
    report = analyze_distributed_module(
        model, example_input, gpu, strategy, interconnect=interconnect, dtype=dtype, phase=phase
    )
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
