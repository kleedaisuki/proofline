"""Project LoRA, GRPO and diffusion jobs into model and hardware cost estimates."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from proofline._native import inference
from proofline._native import post_training as native
from proofline.config import settings
from proofline.fleet.training_policy import Adapter, adapter, plan_devices, plan_dtype
from proofline.hardware.devices import GPU, dtype_bytes

if TYPE_CHECKING:
    from torch import nn


def _policy(row: Adapter) -> native.Policy:
    return native.Policy(
        row.quantized_threshold,
        row.fallback_adapter_fraction,
        row.remat_activation_fraction,
        row.remat_streams_per_layer,
        row.scratch_streams,
        row.saved_streams_per_layer,
        row.full_update_ratio,
        row.rollout_threshold_pct,
    )


def _device(device: GPU, dtype: str, usable: float) -> native.Device:
    return native.Device(device.peak_flops(dtype), device.BW, device.tau_graph, usable)


def analyze_lora_training(
    cfg_or_model: Any,
    gpu: GPU | str | None = None,
    *,
    example_input: Any = None,
    dtype: str | None = None,
    base_quant: str | None = None,
    rank: int | None = None,
    target_modules: int | None = None,
    batch_size: int | None = None,
    seq_len: int | None = None,
    grad_accum_steps: int | None = None,
    activation_checkpointing: bool | None = None,
    vram_reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Model LoRA / QLoRA fine-tuning VRAM, step latency floor, and savings vs. full fine-tuning.

    Accepts either an `LLMConfig` (zero-RAM analytical model for 7B-671B LLMs) or a `torch.nn.Module`
    (with `example_input`). Frozen base weights are stored at `base_quant` (`nf4`~0.55 B/param, `fp8`=1 B,
    `bf16`=2 B) and never require gradient or AdamW optimizer states; only the low-rank `(A, B)` adapters
    carry FP32 master weights + AdamW `(m, v)` states (16 B/trainable param).
    """
    from proofline.serving.generation import architecture
    from proofline.serving.models import LLMConfig

    device: GPU = plan_devices(gpu)[0]
    if dtype is None:
        dtype = plan_dtype()
    if base_quant is None:
        base_quant = settings("plan_lora")["base_quant"]
    if rank is None:
        rank = settings("plan_lora")["lora_rank"]
    if batch_size is None:
        batch_size = settings("plan_lora")["batch_size"]
    if seq_len is None:
        seq_len = settings("plan_lora")["seq_len"]
    if grad_accum_steps is None:
        grad_accum_steps = settings("legacy")["grad_accum"]
    if target_modules is None:
        target_modules = settings("fleet_api")["lora_target_modules"]
    if activation_checkpointing is None:
        activation_checkpointing = settings("fleet_api")["lora_checkpointing"]
    if vram_reserve_gib is None:
        vram_reserve_gib = settings("fleet_api")["post_training_reserve_gib"]

    gib = float(1024**3)
    bq_key = str(base_quant).lower().strip()
    policy: Adapter = adapter()
    b_base: float = policy.base_bytes.get(bq_key, policy.base_bytes["bf16"])
    b_act = float(dtype_bytes(dtype))
    r_lora = max(1, int(rank))
    b_sz = max(1, int(batch_size))
    s_len = max(1, int(seq_len))
    g_acc = max(1, int(grad_accum_steps))
    usable_vram_b = device.usable_vram_bytes(reserve_gib=vram_reserve_gib)

    base: inference.Architecture | native.Module
    if isinstance(cfg_or_model, LLMConfig):
        name: str = cfg_or_model.name
        base = architecture(cfg_or_model)
    else:
        if example_input is None:
            raise ValueError("analyze_lora_training requires example_input when passing a torch.nn.Module")
        from torch import nn

        from proofline.graph.autodiff_bounds import (
            dag_from_torch_module,
            evaluate_dag_bounds,
        )

        name = cfg_or_model.__class__.__name__
        dag = dag_from_torch_module(cfg_or_model, example_input, dtype=dtype, gpu=device)
        bounds = evaluate_dag_bounds(dag, device, phase="forward")
        base = native.Module(
            sum(p.numel() for p in cfg_or_model.parameters()),
            sum(
                mod.in_features + mod.out_features
                for mod in cfg_or_model.modules()
                if isinstance(mod, nn.Linear)
            ),
            bounds["W_tot_GFLOP"] * 1e9,
            bounds["Q_min_io_MB"] * 1e6,
            sum(nd.act_save_bytes for nd in dag.nodes),
            int(bounds["S_crit_tot"]),
        )

    update: native.Adapter = native.Adapter(
        r_lora, max(1, int(target_modules)), g_acc, b_base, b_act, activation_checkpointing
    )
    result: native.AdapterEstimate = native.lora(
        base, _policy(policy), update, _device(device, dtype, usable_vram_b), b_sz, s_len
    )
    return {
        "model": name,
        "device": device.name,
        "mode": "QLoRA" if result.quantized else "LoRA",
        "base_quant": bq_key,
        "lora_rank": r_lora,
        "total_params_B": round(result.parameters / 1e9, 4),
        "trainable_params_M": round(result.trainable / 1e6, 3),
        "trainable_ratio_pct": round(100.0 * float(result.trainable) / max(float(result.parameters), 1.0), 4),
        "batch_size": b_sz,
        "seq_len": s_len,
        "activation_checkpointing": bool(activation_checkpointing),
        "vram_frozen_base_GiB": round(result.frozen_bytes / gib, 3),
        "vram_lora_and_opt_GiB": round(result.adapter_bytes / gib, 3),
        "vram_activations_GiB": round(result.activation_bytes / gib, 3),
        "vram_total_GiB": round(result.total_bytes / gib, 3),
        "vram_full_ft_GiB": round(result.full_bytes / gib, 3),
        "vram_savings_vs_full_ft_x": round(result.full_bytes / max(result.total_bytes, 1.0), 2),
        "usable_vram_GiB": round(usable_vram_b / gib, 3),
        "fits_vram": result.fits,
        "T_step_ms": round(result.step_seconds * 1e3, 3),
        "binding": result.binding,
        "tokens_per_sec_ceiling": round(float(b_sz * s_len) / max(result.step_seconds, 1e-12), 1),
    }


def analyze_grpo_step(
    cfg: Any,
    gpu: GPU | str | None = None,
    *,
    num_gpus: int | None = None,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    group_size: int | None = None,
    prompts_per_batch: int | None = None,
    quant_rollout: str | None = None,
    train_dtype: str | None = None,
    ref_model_on_gpu: bool | None = None,
    lora_rank: int | None = None,
    vram_reserve_gib: float | None = None,
) -> dict[str, Any]:
    """Model a complete GRPO / RLVR post-training step (Group Rollout + Ref Logprobs + Policy Update).

    Quantifies the three-phase time split (`1_rollout_gen`, `2_ref_logprob_fwd`, `3_policy_update_train`),
    total cluster VRAM footprint, and actionable bottleneck advice (e.g., FP8 rollout or LoRA policy).
    """
    from proofline.serving.economics import _scale_device_for_tp
    from proofline.serving.generation import lower_target, make_plan, serving_policy
    from proofline.serving.quantization import _coerce_quant_spec

    policy: Adapter = adapter()
    base_gpu: GPU
    parsed_n: int
    base_gpu, parsed_n = plan_devices(gpu, fallback=policy.grpo_gpu)
    n_gpu: int = parsed_n if num_gpus is None else max(1, int(num_gpus))
    if prompt_len is None:
        prompt_len = settings("plan_grpo")["prompt_len"]
    if gen_len is None:
        gen_len = settings("plan_grpo")["gen_len"]
    if group_size is None:
        group_size = settings("plan_grpo")["group_size"]
    if prompts_per_batch is None:
        prompts_per_batch = settings("plan_grpo")["batch_size"]
    if lora_rank is None:
        lora_rank = settings("plan_grpo")["lora_rank"]
    if train_dtype is None:
        train_dtype = plan_dtype()
    if quant_rollout is None:
        quant_rollout = plan_dtype()
    if ref_model_on_gpu is None:
        ref_model_on_gpu = settings("fleet_api")["grpo_ref_on_gpu"]
    if vram_reserve_gib is None:
        vram_reserve_gib = settings("fleet_api")["post_training_reserve_gib"]

    eff_gpu = _scale_device_for_tp(base_gpu, n_gpu)
    g_sz = max(1, int(group_size))
    p_batch = max(1, int(prompts_per_batch))
    hit: float = min(serving_policy().prefix_hit_cap, (g_sz - 1) / g_sz)
    rollout: inference.Plan = make_plan(
        cfg,
        lower_target(eff_gpu, _coerce_quant_spec(quant_rollout)),
        max(1, int(prompt_len)),
        max(0, int(gen_len)),
        hit_rate=hit,
    )
    reference = lower_target(eff_gpu, _coerce_quant_spec(train_dtype))
    base_bytes: float = policy.base_bytes.get(train_dtype.lower().strip(), policy.base_bytes["bf16"])
    update: native.Adapter = native.Adapter(
        max(0, int(lora_rank)),
        max(1, int(settings("fleet_api")["lora_target_modules"])),
        max(1, int(settings("legacy")["grad_accum"])),
        base_bytes,
        float(dtype_bytes(train_dtype)),
        settings("fleet_api")["lora_checkpointing"],
    )
    usable: float = eff_gpu.usable_vram_bytes(reserve_gib=vram_reserve_gib * n_gpu)
    estimate: native.GroupEstimate = native.grpo(
        rollout,
        reference.machine,
        reference.precision,
        _device(eff_gpu, train_dtype, usable),
        _policy(policy),
        native.Group(p_batch, g_sz, ref_model_on_gpu, update),
    )
    t_rollout_ms: float = estimate.rollout_ms
    t_ref_ms: float = estimate.reference_ms
    t_policy_ms: float = estimate.policy_ms
    v_peak_gib: float = estimate.peak_gib
    usable_cluster_gib: float = usable / 1024**3
    total_seqs: int = estimate.sequences

    t_total_ms = t_rollout_ms + t_ref_ms + t_policy_ms
    phases = {
        "rollout_gen_ms": round(t_rollout_ms, 2),
        "ref_logprob_fwd_ms": round(t_ref_ms, 2),
        "policy_train_ms": round(t_policy_ms, 2),
    }
    dom_phase = max(phases.items(), key=lambda kv: kv[1])[0]
    rollout_share_pct = estimate.rollout_share

    advice: list[str] = []
    if estimate.rollout_limited:
        advice.append(
            f"Rollout decode consumes {rollout_share_pct:.1f}% of step time; quantize rollout weights (FP8/W4A16) or raise group_size/batch to move off the decode HBM wall."
        )
    if not estimate.fits:
        suggested_rank: int = settings("plan_lora")["lora_rank"]
        advice.append(
            f"Peak cluster VRAM ({v_peak_gib:.1f} GiB) exceeds usable ({usable_cluster_gib:.1f} GiB); enable LoRA (--lora-rank {suggested_rank}), offload ref model to CPU, or add GPUs."
        )
    if not advice:
        advice.append("Step fits within VRAM and has balanced rollout/training phases.")

    return {
        "model": cfg.name,
        "device": base_gpu.name,
        "num_gpus": n_gpu,
        "prompts_per_batch": p_batch,
        "group_size": g_sz,
        "total_rollout_sequences": total_seqs,
        "prompt_len": int(prompt_len),
        "gen_len": int(gen_len),
        "quant_rollout": quant_rollout,
        "lora_rank": int(lora_rank),
        "T_step_total_ms": round(t_total_ms, 2),
        "phase_breakdown_ms": phases,
        "rollout_share_pct": round(rollout_share_pct, 1),
        "dominant_phase": dom_phase,
        "generated_tokens_per_sec_e2e": round(
            float(total_seqs * int(gen_len)) * 1e3 / max(t_total_ms, 1e-6), 1
        ),
        "vram_peak_cluster_GiB": round(v_peak_gib, 3),
        "usable_vram_cluster_GiB": round(usable_cluster_gib, 3),
        "fits_vram": estimate.fits,
        "advice": advice,
    }


def analyze_diffusion_generation(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | str | None = None,
    *,
    num_steps: int | None = None,
    cfg_scale: float | None = None,
    dtype: str | None = None,
    vae_model: nn.Module | None = None,
    vae_input: Any = None,
) -> dict[str, Any]:
    """Model multi-step Diffusion / Video (DiT / Flux / Wan) generation latency floor on zero-VRAM meta tensors."""
    from proofline.graph.meter import analyze as meter_analyze
    from proofline.graph.trace import require_complete_report

    device: GPU = plan_devices(gpu)[0]
    if num_steps is None:
        num_steps = settings("plan_diffusion")["steps"]
    if cfg_scale is None:
        cfg_scale = settings("fleet_api")["cfg_scale"]
    if dtype is None:
        dtype = plan_dtype()

    steps = max(1, int(num_steps))
    rep_step = meter_analyze(model, example_input, device, dtype=dtype)
    require_complete_report(rep_step)
    decoder_us: float = 0.0
    if vae_model is not None and vae_input is not None:
        rep_vae = meter_analyze(vae_model, vae_input, device, dtype=dtype)
        require_complete_report(rep_vae)
        decoder_us = float(rep_vae["T_stage_fwd_us"])
    projection: native.GenerationEstimate = native.diffusion(
        native.Diffusion(
            rep_step["T_stage_fwd_us"],
            rep_step["T_abs_floor_fwd_us"],
            decoder_us,
            rep_step["W_GFLOP"],
            rep_step["Q_fused_MB"],
        ),
        steps,
        float(cfg_scale),
    )
    return {
        "model": model.__class__.__name__,
        "device": device.name,
        "dtype": dtype,
        "num_steps": steps,
        "cfg_multiplier": projection.multiplier,
        "step_binding": rep_step["binding"],
        "T_per_step_stage_ms": round(projection.step_ms, 3),
        "T_denoise_stage_ms": round(projection.denoise_ms, 3),
        "T_denoise_abs_ms": round(projection.floor_ms, 3),
        "T_vae_stage_ms": round(projection.decoder_ms, 3),
        "T_e2e_stage_ms": round(projection.denoise_ms + projection.decoder_ms, 3),
        "T_e2e_abs_ms": round(projection.floor_ms + projection.decoder_ms, 3),
        "W_total_TFLOP": round(projection.work_tflop, 4),
        "Q_total_GB": round(projection.traffic_gb, 4),
    }
