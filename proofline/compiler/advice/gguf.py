"""Analyze weight packing and speculative dispatch in GGUF models."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from proofline._native import gguf_advice as native
from proofline._native import routing
from proofline.compiler.advice.prescriptions import GraphPrescription
from proofline.compiler.plans.policy import GGUF, current_policy
from proofline.config import settings
from proofline.graph.stages import default_gpu
from proofline.hardware.devices import GPU
from proofline.serving.llm_moe import (
    analyze_gguf_generation,
    scan_gguf_file,
)
from proofline.serving.routing import OffloadStudy, prepare_offload


def advise_gguf_graph(
    gguf_path: str | os.PathLike[str],
    gpu: GPU | None = None,
    *,
    prompt_len: int | None = None,
    gen_len: int | None = None,
    kv_dtype: str | None = None,
    batch_size: int | None = None,
    context_capacity: int | None = None,
    draft_gguf_path: str | os.PathLike[str] | None = None,
    spec_tokens: int = 0,
    mean_accept_len: float | None = None,
    measured_cycle_ms: float | None = None,
) -> dict[str, Any]:
    """Inspect every layer/tensor of a `.gguf` model (+ optional speculative draft) and rank
    concrete computation-graph & speculative-dispatch optimizations by `saved_us` per pass/cycle.
    """
    from proofline.serving.gguf import GGML

    names: dict[int, str] = {
        block.id: name.upper() for name, block in GGML.items() if block.id is not None
    }
    nonlinear: set[int] = {
        block.id for block in GGML.values() if block.id is not None and block.nonlinear
    }
    device: GPU = gpu or default_gpu()
    policy: GGUF = current_policy().gguf
    convention: Mapping[str, Any] = settings("serving")
    # The advisor historically uses the general generation horizon. Bind it
    # before dispatch so that the GGUF report and placement use the same job.
    gen_len = convention["gen_len"] if gen_len is None else gen_len
    batch: int = max(1, int(convention["batch_size"] if batch_size is None else batch_size))
    _, tmap, _ = scan_gguf_file(gguf_path)
    base_rep = analyze_gguf_generation(
        gguf_path,
        device,
        prompt_len=prompt_len,
        gen_len=gen_len,
        batch_size=batch,
        kv_dtype=kv_dtype,
        context_capacity=context_capacity,
        draft_gguf_path=draft_gguf_path,
        spec_tokens=spec_tokens,
        expected_accept_tokens=mean_accept_len,
    )
    hdr: dict[str, Any] = base_rep["model_info"]
    prompt_len = int(base_rep["prompt_len"])
    gen_len = int(base_rep["gen_len"])
    spec_tokens = int(base_rep["speculative"]["spec_tokens"]) if base_rep["speculative"] else 0

    study: native.Study = native.Study(
        base_rep, device, policy, batch, draft_gguf_path is not None, measured_cycle_ms
    )
    placement: routing.Placement | None = None
    off_rep: dict[str, Any] = {}
    if study.needs_offload:
        offload: OffloadStudy = prepare_offload(
            gguf_path,
            device,
            gguf_kv_dtype=base_rep["kv_dtype"],
            prompt_len=prompt_len,
            gen_len=gen_len,
            batch_size=batch,
            spec_tokens=spec_tokens,
        )
        placement = offload.request.place()
        off_rep = offload.report(placement)
    advice: native.Advice = study.advise(tmap, nonlinear, placement)
    prescriptions: list[dict[str, Any]] = []
    m_batch: int = advice.verify_batch
    n_sm: int = max(1, int(device.sm_count))
    for rank, item in enumerate(advice.ranked, start=1):
        category: str
        target: str
        action: str
        details: dict[str, Any]
        match item.change:
            case native.Change.LOOKUP:
                nonlinear_share: float = advice.nonlinear_share
                category = "small_batch_lookup_gemv_specialization"
                target = f"{nonlinear_share * 100:.1f}% nonlinear lookup weights (`IQ*`) at verify batch M={m_batch}"
                action = (
                    f"Keep verify batch M <= {policy.mmvq_max_batch} inside register-reused multi-column `MMVQ` (1 superblock load + "
                    f"1 codebook lookup broadcast across all {m_batch} verify columns) instead of padded `MMQ` tiles, "
                    f"and keep `batch_size * (1 + spec_tokens) <= {policy.mmvq_max_batch}` for this path."
                )
                details = {
                    "verify_batch_M": m_batch,
                    "nonlinear_weight_share": round(nonlinear_share, 4),
                    "mmvq_max_batch_cliff": policy.mmvq_max_batch,
                }
            case native.Change.HORIZONTAL:
                ffn_merges: int = advice.pairs
                same_type_merges: int = advice.siblings
                skinny_launches: int = advice.skinny
                total_same_merges: int = same_type_merges + 2 * ffn_merges
                mixed_type_blockers: list[dict[str, Any]] = [
                    {
                        "layer": row.layer,
                        "tensors": {name: names.get(code, str(code)) for name, code in row.formats},
                    }
                    for row in advice.blockers
                ]
                blocker_note: str = (
                    f" Unifying mixed quant types ({mixed_type_blockers[0]['tensors']}) unlocks full single-GEMM QKV/SSM input fusion."
                    if mixed_type_blockers
                    else ""
                )
                category = "horizontal_gguf_tensor_fusion"
                target = f"{ffn_merges} FFN gate+up pairs + {same_type_merges} attn/SSM siblings ({skinny_launches} skinny CTAs<{n_sm // 2})"
                action = (
                    f"Pre-concatenate same-quant sibling tensors (`ffn_gate+ffn_up`, `attn_gate+ssm_alpha+ssm_beta`, `attn_q+attn_k`) "
                    f"offline in GGUF + fuse SwiGLU epilogue to cut {total_same_merges} kernel launches and eliminate {skinny_launches} "
                    f"SM-starved narrow projections (e.g. `N=48` on {n_sm} SMs).{blocker_note}"
                )
                details = {
                    "ffn_gate_up_pairs": ffn_merges,
                    "attn_ssm_same_type_merges": same_type_merges,
                    "skinny_kernel_launches": skinny_launches,
                    "mixed_quant_blockers_sample": mixed_type_blockers,
                }
            case native.Change.PERSISTENT:
                n_ssm: int = int(hdr["n_ssm_layers"])
                bw: float = float(device.BW)
                ssm_state_bytes: float = advice.ssm_state_bytes
                inter_ssm_act_bytes: float = advice.ssm_intermediate_bytes
                category = "hybrid_ssm_persistent_fusion"
                target = f"{n_ssm} recurrent SSM / Gated-DeltaNet layers"
                action = (
                    f"Fuse per-layer `ssm_conv1d + qk_l2norm + decay + delta_state_step + rmsnorm_gate` into 1 persistent CUDA kernel "
                    f"per layer (eliminating {n_ssm * 4} elementwise launches and {inter_ssm_act_bytes / 1e6:.1f} MB intermediate traffic; "
                    f"storing the recurrent state in BF16 saves an additional {(0.5 * ssm_state_bytes / bw) * 1e3:.2f} ms/pass)."
                )
                details = {
                    "n_ssm_layers": n_ssm,
                    "fp32_state_roundtrip_MB": round(ssm_state_bytes / 1e6, 2),
                }
            case native.Change.DRAFT_LENGTH:
                cur_k: int = spec_tokens
                has_empirical: bool = mean_accept_len is not None
                alpha_est: float = advice.alpha
                gain_ratio: float = advice.gain
                sweep_rows: list[dict[str, Any]] = [
                    {
                        "spec_tokens": trial.tokens,
                        "verify_batch_M": trial.verify_batch,
                        "expected_mean_len": trial.expected,
                        "score_tok_s": trial.throughput,
                    }
                    for trial in advice.sweep
                ]
                category = "speculative_draft_schedule_tuning"
                target = f"Draft window K={cur_k} -> K={advice.best_tokens} (step alpha={alpha_est:.2f}, empirical={has_empirical})"
                action = (
                    f"Tune `--spec-draft-n-max {advice.best_tokens}` (verify batch M={advice.best_batch}) "
                    f"with confidence gate `--spec-draft-p-min 0.15..0.30` for an estimated {gain_ratio * 100:.1f}% higher token/s."
                )
                details = {
                    "has_empirical_acceptance": has_empirical,
                    "inferred_step_alpha": round(alpha_est, 3),
                    "best_k_in_sweep": advice.best_tokens,
                    "gain_pct": round(gain_ratio * 100.0, 2),
                    "k_sweep": sweep_rows,
                }
            case native.Change.OFFLOAD:
                naive_tps: float = max(1e-6, float(off_rep["ceiling_naive_layer_swap_tok_per_s"]))
                category = "tiered_moe_and_ngram_offload"
                target = f"{hdr.get('n_routed_experts', 0)} routed experts + {hdr.get('ngram_ple_bytes', 0) / 1e9:.1f} GB N-gram table"
                action = (
                    f"Pin always-active backbone + KV/SSM state ({off_rep['pinned_backbone_and_kv_GiB']:.1f} GiB) and {off_rep['gpu_expert_layers']}/{off_rep['n_layers']} "
                    f'expert layers in GPU VRAM, offloading remaining routed experts (`-ot "exps=CPU"`) and N-gram tables to Host DDR5 RAM '
                    f"({off_rep['ceiling_cpu_expert_hybrid_tok_per_s']:.1f} tok/s vs {naive_tps:.2f} tok/s naive PCIe layer swap)."
                )
                details = off_rep
            case native.Change.STRIP:
                mtp_mb: float = float(hdr["mtp_nextn_bytes"]) / 1e6
                category = "unused_auxiliary_tensor_strip"
                target = f"{hdr['n_mtp_layers']} unused MTP block(s) ({mtp_mb:.1f} MB)"
                action = f"Strip unused `.nextn.` MTP block tensors ({mtp_mb:.1f} MB) from GGUF file to speed cold load and reclaim VRAM."
                details = {"unused_mtp_MB": round(mtp_mb, 2)}

            case _:
                raise ValueError(f"Unknown GGUF recommendation: {item.change}")
        prescription: GraphPrescription = GraphPrescription(
            rank=rank,
            category=category,
            target=target,
            saved_us=round(item.saved_us, 1),
            share_of_headroom_pct=round(item.share_pct, 1),
            lossless=True,
            action=action,
            details=details,
        )
        prescriptions.append(asdict(prescription))
    return {
        "model": hdr["name"],
        "architecture": hdr["architecture"],
        "device": device.name,
        "roofline_floor_ms": round(advice.floor_ms, 3),
        "reference_current_ms": round(advice.reference_ms, 3),
        "optimizable_headroom_ms": round(advice.headroom_ms, 3),
        "prescriptions": prescriptions,
    }
