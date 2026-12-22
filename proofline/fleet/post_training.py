"""Project LoRA, GRPO and diffusion jobs into model and hardware cost estimates."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from proofline.config import settings
from proofline.fleet.training_policy import Adapter, adapter, plan_devices, plan_dtype
from proofline.hardware.devices import GPU, Cost, bound_by, dtype_bytes, score

if TYPE_CHECKING:
    from torch import nn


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
    from proofline.serving.llm_moe import LLMConfig, _layer_param_breakdown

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

    if isinstance(cfg_or_model, LLMConfig):
        cfg = cfg_or_model
        name = cfg.name
        layers = max(1, int(cfg.n_layers))
        d = int(cfg.d_model)
        d_ff = int(cfg.d_ff)
        n_tok = b_sz * s_len
        p_comp_l, p_read_l, p_stored_l, _ = _layer_param_breakdown(cfg, n_tok, "balanced_uniform")
        p_head = int(cfg.vocab_size) * d
        p_total = int(
            layers * p_stored_l + p_head + (0 if cfg.tie_word_embeddings else p_head) + int(cfg.vision_params)
        )
        p_active = int(layers * p_comp_l + p_head)

        # Typical LoRA target modules per layer: q,k,v,o (4) + gate,up,down (3) = 7
        t_mods = max(1, int(target_modules))
        n_attn_mods = min(4, t_mods)
        n_mlp_mods = max(0, t_mods - n_attn_mods)
        lora_per_layer = n_attn_mods * (2 * d * r_lora) + n_mlp_mods * ((d + d_ff) * r_lora)
        p_trainable = int(layers * lora_per_layer)

        # Forward + input-grad backward on frozen base = 2x forward (no weight-grad dW on frozen base!)
        # With activation checkpointing, recompute adds +1x forward = 3x forward total; without = 2x forward.
        w_fwd = float(2 * n_tok * p_active) + float(
            cfg.n_layers * b_sz * int(cfg.n_q_heads) * s_len * s_len * (cfg.head_dim + cfg.value_head_dim)
        )
        w_lora_step = float(6 * n_tok * p_trainable)
        w_total = w_fwd * (3.0 if activation_checkpointing else 2.0) + w_lora_step

        # HBM traffic: read frozen base weights twice (fwd + bwd, or 3x with remat) + LoRA adapters + activations
        q_base_pass = float(layers * p_read_l + p_head) * b_base
        q_act_layer = float(b_sz * s_len * d) * b_act
        q_total = (
            q_base_pass * (3.0 if activation_checkpointing else 2.0)
            + float(layers) * q_act_layer * (4.0 if activation_checkpointing else 8.0)
            + float(p_trainable) * 24.0 / float(g_acc)
        )
        # Saved activations: checkpointing keeps 1 residual stream per layer + 1 recomputed layer scratch
        v_act_bytes = (
            float(b_sz * s_len * d)
            * b_act
            * (
                (float(layers) * policy.remat_streams_per_layer + policy.scratch_streams)
                if activation_checkpointing
                else (float(layers) * policy.saved_streams_per_layer)
            )
        )
        s_stages = float(layers * (6 if activation_checkpointing else 4))
    else:
        # PyTorch nn.Module path (meta trace)
        if example_input is None:
            raise ValueError("analyze_lora_training requires example_input when passing a torch.nn.Module")
        from torch import nn

        from proofline.graph.autodiff_bounds import (
            dag_from_torch_module,
            evaluate_dag_bounds,
        )

        model = cfg_or_model
        name = model.__class__.__name__
        dag = dag_from_torch_module(model, example_input, dtype=dtype, gpu=device)
        bnds_fwd = evaluate_dag_bounds(dag, device, phase="forward")
        p_total = sum(int(p.numel()) for p in model.parameters())
        p_trainable = 0
        for mod in model.modules():
            if isinstance(mod, nn.Linear):
                p_trainable += (int(mod.in_features) + int(mod.out_features)) * r_lora
        if p_trainable == 0:
            p_trainable = max(1, int(p_total * policy.fallback_adapter_fraction))
        w_fwd = float(bnds_fwd["W_tot_GFLOP"]) * 1e9
        w_total = w_fwd * (3.0 if activation_checkpointing else 2.0)
        q_base = float(p_total) * b_base
        q_act = float(bnds_fwd["Q_min_io_MB"]) * 1e6
        q_total = (
            q_base * (3.0 if activation_checkpointing else 2.0)
            + q_act * 2.0
            + float(p_trainable) * 24.0 / float(g_acc)
        )
        raw_act_save = sum(float(nd.act_save_bytes) for nd in dag.nodes)
        v_act_bytes = raw_act_save * (policy.remat_activation_fraction if activation_checkpointing else 1.0)
        s_stages = float(max(1, int(bnds_fwd["S_crit_tot"])) * (3 if activation_checkpointing else 2))
        n_tok = b_sz * s_len

    v_base_bytes = float(p_total) * b_base
    # LoRA adapters: weights (b_act) + grad (b_act) + FP32 master+m+v (12 B) = 12 + 2*b_act bytes
    v_lora_opt_bytes = float(p_trainable) * (12.0 + 2.0 * b_act)
    v_total_lora_bytes = v_base_bytes + v_lora_opt_bytes + v_act_bytes

    # Full fine-tuning reference (BF16 weights+grads + FP32 master+m+v = 16 B/param + activations)
    v_full_ft_bytes = float(p_total) * 16.0 + v_act_bytes

    demand: Cost = Cost(name, w_total, q_total, int(s_stages), dtype)
    t_step_s: float = score(demand, device, use_graph_tau=True)
    binding: str = bound_by(demand, device, use_graph_tau=True)

    return {
        "model": name,
        "device": device.name,
        "mode": "QLoRA" if b_base <= policy.quantized_threshold else "LoRA",
        "base_quant": bq_key,
        "lora_rank": r_lora,
        "total_params_B": round(p_total / 1e9, 4),
        "trainable_params_M": round(p_trainable / 1e6, 3),
        "trainable_ratio_pct": round(100.0 * float(p_trainable) / max(float(p_total), 1.0), 4),
        "batch_size": b_sz,
        "seq_len": s_len,
        "activation_checkpointing": bool(activation_checkpointing),
        "vram_frozen_base_GiB": round(v_base_bytes / gib, 3),
        "vram_lora_and_opt_GiB": round(v_lora_opt_bytes / gib, 3),
        "vram_activations_GiB": round(v_act_bytes / gib, 3),
        "vram_total_GiB": round(v_total_lora_bytes / gib, 3),
        "vram_full_ft_GiB": round(v_full_ft_bytes / gib, 3),
        "vram_savings_vs_full_ft_x": round(v_full_ft_bytes / max(v_total_lora_bytes, 1.0), 2),
        "usable_vram_GiB": round(usable_vram_b / gib, 3),
        "fits_vram": v_total_lora_bytes <= usable_vram_b,
        "T_step_ms": round(t_step_s * 1e3, 3),
        "binding": binding,
        "tokens_per_sec_ceiling": round(float(n_tok) / max(t_step_s, 1e-12), 1),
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
    from proofline.serving.llm_moe import _scale_device_for_tp, analyze_llm_generation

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
    total_seqs = p_batch * g_sz
    total_seq_len = int(prompt_len) + int(gen_len)

    # Phase 1: Group Rollout Generation (`B = prompts_per_batch * group_size`, prefix-shared across group!)
    prefix_hit = (float(g_sz - 1) / float(g_sz)) if g_sz > 1 else 0.0
    rollout = analyze_llm_generation(
        cfg,
        eff_gpu,
        prompt_len=prompt_len,
        gen_len=gen_len,
        batch_size=total_seqs,
        quant=quant_rollout,
        prefix_cache_hit_rate=prefix_hit,
    )
    t_rollout_ms = float(rollout["T_e2e_total_ms"])

    # Phase 2: Reference Model Forward Pass (no grad, full sequence `prompt + gen`)
    ref_fwd = analyze_llm_generation(
        cfg,
        eff_gpu,
        prompt_len=total_seq_len,
        gen_len=0,
        batch_size=total_seqs,
        quant=train_dtype,
    )
    t_ref_ms = float(ref_fwd["TTFT_ms"])

    # Phase 3: Policy Update (LoRA or Full FT)
    if int(lora_rank) > 0:
        pol = analyze_lora_training(
            cfg,
            eff_gpu,
            dtype=train_dtype,
            base_quant=train_dtype,
            rank=int(lora_rank),
            batch_size=total_seqs,
            seq_len=total_seq_len,
            vram_reserve_gib=vram_reserve_gib * n_gpu,
        )
        t_policy_ms = float(pol["T_step_ms"])
        v_policy_gib = float(pol["vram_total_GiB"])
    else:
        # Full-param policy update (remat = 4x forward compute/mem)
        t_policy_ms = t_ref_ms * policy.full_update_ratio
        gib = float(1024**3)
        p_tot_b = float(rollout["backbone_params_B"]) * 1e9
        v_act_gib = (
            float(total_seqs * total_seq_len * int(cfg.d_model))
            * float(dtype_bytes(train_dtype))
            * (float(cfg.n_layers) * policy.remat_streams_per_layer + policy.scratch_streams)
        ) / gib
        v_policy_gib = (p_tot_b * 16.0) / gib + v_act_gib

    v_ref_gib = (
        (float(rollout["backbone_params_B"]) * 1e9 * float(dtype_bytes(train_dtype))) / float(1024**3)
        if ref_model_on_gpu
        else 0.0
    )
    v_rollout_kv_gib = float(rollout["vram_kv_cache_GB"]) * 1e9 / float(1024**3)
    # Peak VRAM: policy state + optional frozen ref copy + max(rollout KV, training activations)
    v_peak_gib = v_policy_gib + v_ref_gib + v_rollout_kv_gib
    usable_cluster_gib = eff_gpu.usable_vram_bytes(reserve_gib=vram_reserve_gib * n_gpu) / float(1024**3)

    t_total_ms = t_rollout_ms + t_ref_ms + t_policy_ms
    phases = {
        "rollout_gen_ms": round(t_rollout_ms, 2),
        "ref_logprob_fwd_ms": round(t_ref_ms, 2),
        "policy_train_ms": round(t_policy_ms, 2),
    }
    dom_phase = max(phases.items(), key=lambda kv: kv[1])[0]
    rollout_share_pct = 100.0 * t_rollout_ms / max(t_total_ms, 1e-9)

    advice: list[str] = []
    if rollout_share_pct >= policy.rollout_threshold_pct:
        advice.append(
            f"Rollout decode consumes {rollout_share_pct:.1f}% of step time; quantize rollout weights (FP8/W4A16) or raise group_size/batch to move off the decode HBM wall."
        )
    if v_peak_gib > usable_cluster_gib:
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
        "fits_vram": v_peak_gib <= usable_cluster_gib,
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
    cfg_mult = 2 if float(cfg_scale) > 1.0 else 1
    rep_step = meter_analyze(model, example_input, device, dtype=dtype)
    require_complete_report(rep_step)
    t_step_stage_ms = float(rep_step["T_stage_fwd_us"]) * cfg_mult / 1e3
    t_step_abs_ms = float(rep_step["T_abs_floor_fwd_us"]) * cfg_mult / 1e3
    t_denoise_stage_ms = t_step_stage_ms * steps
    t_denoise_abs_ms = t_step_abs_ms * steps

    t_vae_ms = 0.0
    if vae_model is not None and vae_input is not None:
        rep_vae = meter_analyze(vae_model, vae_input, device, dtype=dtype)
        require_complete_report(rep_vae)
        t_vae_ms = float(rep_vae["T_stage_fwd_us"]) / 1e3

    return {
        "model": model.__class__.__name__,
        "device": device.name,
        "dtype": dtype,
        "num_steps": steps,
        "cfg_multiplier": cfg_mult,
        "step_binding": rep_step["binding"],
        "T_per_step_stage_ms": round(t_step_stage_ms, 3),
        "T_denoise_stage_ms": round(t_denoise_stage_ms, 3),
        "T_denoise_abs_ms": round(t_denoise_abs_ms, 3),
        "T_vae_stage_ms": round(t_vae_ms, 3),
        "T_e2e_stage_ms": round(t_denoise_stage_ms + t_vae_ms, 3),
        "T_e2e_abs_ms": round(t_denoise_abs_ms + t_vae_ms, 3),
        "W_total_TFLOP": round(float(rep_step["W_GFLOP"]) * cfg_mult * steps / 1e3, 4),
        "Q_total_GB": round(float(rep_step["Q_fused_MB"]) * cfg_mult * steps / 1e3, 4),
    }
