"""Analyze weight packing and speculative dispatch in GGUF models."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from proofline.compiler.advice.prescriptions import GraphPrescription
from proofline.compiler.plans.policy import GGUF, current_policy
from proofline.config import settings
from proofline.graph.stages import default_gpu
from proofline.hardware.devices import GPU
from proofline.serving.llm_moe import (
    analyze_gguf_generation,
    analyze_moe_offload_placement,
    scan_gguf_file,
)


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

    names: dict[int, str] = {block.id: name.upper() for name, block in GGML.items() if block.id is not None}
    nonlinear: set[int] = {block.id for block in GGML.values() if block.id is not None and block.nonlinear}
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

    n_layers = int(hdr["n_backbone_layers"])
    n_ssm = int(hdr["n_ssm_layers"])
    n_sm = max(1, int(device.sm_count))
    bw = float(device.BW)
    tau_k = max(
        float(device.tau_graph) * policy.dispatch_steps, policy.dispatch_floor_us * 1e-6
    )  # Typical per-node ggml CUDA stream dispatch + barrier step
    m_batch: int = batch * (1 + spec_tokens if gen_len else prompt_len)

    raw_items: list[tuple[str, str, float, bool, str, dict[str, Any]]] = []

    # 1. Analyze per-layer sibling groups & mixed-quantization fusion blockers
    same_type_merges = 0
    mixed_type_blockers: list[dict[str, Any]] = []
    skinny_launches = 0
    skinny_wave_us = 0.0
    ffn_merges = 0
    ffn_inter_bytes = 0
    nonlinear_bytes = 0
    active_bytes = max(1, int(hdr["active_dense_weight_bytes"]))

    for nm, (dims, tt, b_sz) in tmap.items():
        if nm == "token_embd.weight" or ".nextn." in nm:
            continue
        if tt in nonlinear:
            nonlinear_bytes += b_sz
        if len(dims) == 2 and nm.startswith("blk."):
            lay_idx = int(nm.split(".")[1])
            if lay_idx >= n_layers:
                continue
            out_rows = int(dims[1])
            n_ctas = math.ceil(out_rows / policy.rows_per_block)
            if n_ctas < n_sm // 2:
                skinny_launches += 1
                # Tail/under-occupied wave overhead proportional to idle SM fraction on small-N kernel
                idle_frac = 1.0 - (float(n_ctas) / float(n_sm))
                skinny_wave_us += (tau_k * 1e6) * (policy.idle_tax + idle_frac)

    for lay in range(n_layers):
        prefix = f"blk.{lay}."
        # Group A: Input-norm fan-out (`attn_q`, `attn_k`, `attn_v` OR `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`)
        attn_sibs = [
            (k[len(prefix) :], tmap[k][0], tmap[k][1])
            for k in (
                f"{prefix}attn_q.weight",
                f"{prefix}attn_k.weight",
                f"{prefix}attn_v.weight",
                f"{prefix}attn_qkv.weight",
                f"{prefix}attn_gate.weight",
                f"{prefix}ssm_alpha.weight",
                f"{prefix}ssm_beta.weight",
            )
            if k in tmap
        ]
        if len(attn_sibs) >= 2:
            types_present = {tt for _, _, tt in attn_sibs}
            by_tt: dict[int, list[str]] = {}
            for sub_nm, _, tt in attn_sibs:
                by_tt.setdefault(tt, []).append(sub_nm)
            for tt, sub_list in by_tt.items():
                if len(sub_list) >= 2:
                    same_type_merges += len(sub_list) - 1
            if len(types_present) > 1 and len(mixed_type_blockers) < 4:
                mixed_type_blockers.append(
                    {
                        "layer": lay,
                        "tensors": {sub_nm: names.get(tt, str(tt)) for sub_nm, _, tt in attn_sibs},
                    }
                )

        # Group B: FFN post-norm fan-out (`ffn_gate` + `ffn_up`)
        gk, uk = f"{prefix}ffn_gate.weight", f"{prefix}ffn_up.weight"
        if gk in tmap and uk in tmap and tmap[gk][1] == tmap[uk][1]:
            ffn_merges += 1
            d_ff_l = int(tmap[gk][0][1])
            # Eliminates 1 GEMM launch + 1 separate SwiGLU binary kernel + intermediate `(M, 2*d_ff)` FP32/FP16 read+write
            ffn_inter_bytes += m_batch * 3 * d_ff_l * 2

    # Prescription A: Speculative Batch `M = 1 + spec_tokens` Nonlinear Lookup Quant (`IQ4_XS`) Dispatch
    nonlinear_share = float(nonlinear_bytes) / float(active_bytes)
    if spec_tokens > 0 and nonlinear_share > policy.nonlinear_share:
        floor_cycle_ms = float(base_rep["speculative"]["cycle_floor_ms"])
        # Estimate `M > 1` lookup-table dequant + MMQ tile-alignment overhead (or calibrate to measured gap if provided)
        est_mmq_waste_us = (
            floor_cycle_ms
            * 1e3
            * nonlinear_share
            * (policy.small_batch_tax if m_batch <= policy.mmvq_max_batch else policy.large_batch_tax)
        )
        if measured_cycle_ms is not None and measured_cycle_ms > floor_cycle_ms:
            gap_us = (measured_cycle_ms - floor_cycle_ms) * 1e3
            est_mmq_waste_us = min(est_mmq_waste_us, policy.gap_share * gap_us)
        raw_items.append(
            (
                "small_batch_lookup_gemv_specialization",
                f"{nonlinear_share * 100:.1f}% nonlinear lookup weights (`IQ*`) at verify batch M={m_batch}",
                est_mmq_waste_us,
                True,
                f"Keep verify batch M <= {policy.mmvq_max_batch} inside register-reused multi-column `MMVQ` (1 superblock load + "
                f"1 codebook lookup broadcast across all {m_batch} verify columns) instead of padded `MMQ` tiles, "
                f"and keep `batch_size * (1 + spec_tokens) <= {policy.mmvq_max_batch}` for this path.",
                {
                    "verify_batch_M": m_batch,
                    "nonlinear_weight_share": round(nonlinear_share, 4),
                    "mmvq_max_batch_cliff": policy.mmvq_max_batch,
                },
            )
        )

    # Prescription B: Horizontal Sibling Merging (`ffn_gate+up`, `attn_gate+ssm_alpha+ssm_beta`, `attn_q+k`) + Mixed-Type Unification
    total_same_merges = same_type_merges + ffn_merges * 2  # GEMM merge + fused SwiGLU epilogue
    if total_same_merges > 0 or skinny_wave_us > 0:
        act_reload_bytes = (same_type_merges + ffn_merges) * m_batch * int(hdr["d_model"]) * 4 + ffn_inter_bytes
        saved_horiz_us = total_same_merges * (tau_k * 1e6) + skinny_wave_us + (act_reload_bytes / bw) * 1e6
        blocker_note = (
            f" Unifying mixed quant types ({mixed_type_blockers[0]['tensors']}) unlocks full single-GEMM QKV/SSM input fusion."
            if mixed_type_blockers
            else ""
        )
        raw_items.append(
            (
                "horizontal_gguf_tensor_fusion",
                f"{ffn_merges} FFN gate+up pairs + {same_type_merges} attn/SSM siblings ({skinny_launches} skinny CTAs<{n_sm // 2})",
                saved_horiz_us,
                True,
                f"Pre-concatenate same-quant sibling tensors (`ffn_gate+ffn_up`, `attn_gate+ssm_alpha+ssm_beta`, `attn_q+attn_k`) "
                f"offline in GGUF + fuse SwiGLU epilogue to cut {total_same_merges} kernel launches and eliminate {skinny_launches} "
                f"SM-starved narrow projections (e.g. `N=48` on {n_sm} SMs).{blocker_note}",
                {
                    "ffn_gate_up_pairs": ffn_merges,
                    "attn_ssm_same_type_merges": same_type_merges,
                    "skinny_kernel_launches": skinny_launches,
                    "mixed_quant_blockers_sample": mixed_type_blockers,
                },
            )
        )

    # Prescription C: Hybrid SSM / Gated-DeltaNet Persistent Kernel Fusion
    if n_ssm > 0:
        # Each SSM layer currently dispatches ~5 separate ggml ops (conv1d, l2norm, exp/decay, delta state rw, gated norm)
        ssm_state_bytes = 2.0 * float(
            batch
            * n_ssm
            * int(hdr["ssm_heads"])
            * (int(hdr["ssm_inner_size"]) // max(1, int(hdr["ssm_heads"])))
            * int(hdr["ssm_state_size"])
            * 4
        )
        inter_ssm_act_bytes = float(n_ssm * m_batch * int(hdr["ssm_inner_size"]) * 4 * 4)
        # Converting FP32 recurrent state to BF16/FP16 halves the 302 MB state HBM traffic + fusing 5 ops -> 1 kernel
        saved_ssm_fusion_us = (n_ssm * 4 * tau_k + inter_ssm_act_bytes / bw) * 1e6
        raw_items.append(
            (
                "hybrid_ssm_persistent_fusion",
                f"{n_ssm} recurrent SSM / Gated-DeltaNet layers",
                saved_ssm_fusion_us,
                True,
                f"Fuse per-layer `ssm_conv1d + qk_l2norm + decay + delta_state_step + rmsnorm_gate` into 1 persistent CUDA kernel "
                f"per layer (eliminating {n_ssm * 4} elementwise launches and {inter_ssm_act_bytes / 1e6:.1f} MB intermediate traffic; "
                f"storing the recurrent state in BF16 saves an additional {(0.5 * ssm_state_bytes / bw) * 1e3:.2f} ms/pass).",
                {
                    "n_ssm_layers": n_ssm,
                    "fp32_state_roundtrip_MB": round(ssm_state_bytes / 1e6, 2),
                },
            )
        )

    # Prescription D: Speculative Draft Length `K_spec` & Confidence Gate `p_min` Sweep
    if spec_tokens > 0 and base_rep["speculative"] is not None:
        cur_k = int(spec_tokens)
        cur_mean_len = float(base_rep["speculative"]["expected_accept_tokens"])
        has_empirical = mean_accept_len is not None
        lo_a, hi_a = 0.01, 0.99
        for _ in range(32):
            mid_a = 0.5 * (lo_a + hi_a)
            pred_len = (1.0 - (mid_a ** (cur_k + 1))) / (1.0 - mid_a)
            if pred_len < cur_mean_len:
                lo_a = mid_a
            else:
                hi_a = mid_a
        alpha_est = 0.5 * (lo_a + hi_a)

        cand_ks = sorted(set(range(1, policy.max_draft_length + 1)) | {cur_k})
        sweep_rows: list[dict[str, Any]] = []
        is_bd = bool(base_rep["speculative"]["is_block_diffusion_draft"])
        t_tgt_1 = float(base_rep["TPOT_no_draft_floor_ms"])
        t_drf_base = float(base_rep["speculative"]["draft_propose_floor_ms"])
        n_routed_e = int(hdr.get("n_routed_experts", 0) or 0)
        k_routed = int(hdr.get("n_active_routed_experts", 0) or 0)
        routed_share = float(hdr.get("routed_expert_pool_bytes", 0)) / max(
            1.0, float(hdr.get("always_active_weight_bytes", 1) + hdr.get("routed_expert_pool_bytes", 0))
        )

        for cand_k in cand_ks:
            m_cand: int = batch * (1 + cand_k)
            exp_len = (1.0 - (alpha_est ** (cand_k + 1))) / (1.0 - alpha_est)
            if n_routed_e > 0 and k_routed > 0:
                # Normalize expected live experts by this batch's ordinary
                # one-token decode, already priced in TPOT_no_draft_floor_ms.
                miss: float = 1.0 - float(k_routed) / float(n_routed_e)
                act_mult_moe = (1.0 - miss**m_cand) / (1.0 - miss**batch)
                emp_m_scale = (1.0 - routed_share) * (
                    1.0 + policy.moe_scale * float(cand_k)
                ) + routed_share * act_mult_moe
            else:
                emp_m_scale = 1.0 + policy.dense_scale * float(cand_k)
            cyc_ms = t_tgt_1 * emp_m_scale + (t_drf_base if is_bd else t_drf_base * cand_k / max(1, cur_k))
            eff_tok_s = 1000.0 * batch * exp_len / max(cyc_ms, 1e-9)
            sweep_rows.append(
                {
                    "spec_tokens": cand_k,
                    "verify_batch_M": m_cand,
                    "expected_mean_len": round(exp_len, 3),
                    "score_tok_s": round(eff_tok_s, 2),
                }
            )

        best_row = max(sweep_rows, key=lambda r: r["score_tok_s"])
        cur_row = next(r for r in sweep_rows if r["spec_tokens"] == cur_k)
        gain_ratio = best_row["score_tok_s"] / max(cur_row["score_tok_s"], 1e-6) - 1.0
        if best_row["spec_tokens"] != cur_k and gain_ratio > policy.min_gain:
            base_cyc_us = (
                measured_cycle_ms if measured_cycle_ms else float(base_rep["speculative"]["cycle_floor_ms"])
            ) * 1e3
            saved_knob_us = base_cyc_us * gain_ratio
            raw_items.append(
                (
                    "speculative_draft_schedule_tuning",
                    f"Draft window K={cur_k} -> K={best_row['spec_tokens']} (step alpha={alpha_est:.2f}, empirical={has_empirical})",
                    saved_knob_us,
                    True,
                    f"Tune `--spec-draft-n-max {best_row['spec_tokens']}` (verify batch M={best_row['verify_batch_M']}) "
                    f"with confidence gate `--spec-draft-p-min 0.15..0.30` for an estimated {gain_ratio * 100:.1f}% higher token/s.",
                    {
                        "has_empirical_acceptance": has_empirical,
                        "inferred_step_alpha": round(alpha_est, 3),
                        "best_k_in_sweep": best_row["spec_tokens"],
                        "gain_pct": round(gain_ratio * 100.0, 2),
                        "k_sweep": sweep_rows,
                    },
                )
            )

    # Prescription E: Tiered GPU-VRAM + Host-DDR5 Placement for Ultra-Sparse MoE / External N-gram Tables
    if (not bool(base_rep["fits_vram_cleanly"]) and int(hdr.get("n_routed_experts", 0)) > 0) or int(
        hdr.get("ngram_ple_bytes", 0)
    ) > 0:
        off_rep = analyze_moe_offload_placement(
            gguf_path,
            device,
            gguf_kv_dtype=base_rep["kv_dtype"],
            prompt_len=prompt_len,
            gen_len=gen_len,
            batch_size=batch,
            spec_tokens=spec_tokens,
        )
        naive_tps = max(1e-6, float(off_rep["ceiling_naive_layer_swap_tok_per_s"]))
        hyb_tps = max(naive_tps, float(off_rep["ceiling_cpu_expert_hybrid_tok_per_s"]))
        # Placement throughput is in aggregate verified tokens/sec. Convert the
        # difference back to one full cycle, matching the advice waterfall.
        saved_off_us: float = 0.0
        if gen_len:
            saved_off_us = max(10.0, 1e6 * m_batch * (1.0 / naive_tps - 1.0 / hyb_tps)) if hyb_tps > naive_tps else 25.0
        raw_items.append(
            (
                "tiered_moe_and_ngram_offload",
                f"{hdr.get('n_routed_experts', 0)} routed experts + {hdr.get('ngram_ple_bytes', 0) / 1e9:.1f} GB N-gram table",
                saved_off_us,
                True,
                f"Pin always-active backbone + KV/SSM state ({off_rep['pinned_backbone_and_kv_GiB']:.1f} GiB) and {off_rep['gpu_expert_layers']}/{off_rep['n_layers']} "
                f'expert layers in GPU VRAM, offloading remaining routed experts (`-ot "exps=CPU"`) and N-gram tables to Host DDR5 RAM '
                f"({off_rep['ceiling_cpu_expert_hybrid_tok_per_s']:.1f} tok/s vs {naive_tps:.2f} tok/s naive PCIe layer swap).",
                off_rep,
            )
        )

    # Prescription E: Dead Auxiliary Tensor Strip (`blk.64` MTP / unused weights)
    if int(hdr["mtp_nextn_bytes"]) > 0 and (draft_gguf_path is not None or spec_tokens == 0):
        mtp_mb = float(hdr["mtp_nextn_bytes"]) / 1e6
        raw_items.append(
            (
                "unused_auxiliary_tensor_strip",
                f"{hdr['n_mtp_layers']} unused MTP block(s) ({mtp_mb:.1f} MB)",
                5.0,
                True,
                f"Strip unused `.nextn.` MTP block tensors ({mtp_mb:.1f} MB) from GGUF file to speed cold load and reclaim VRAM.",
                {"unused_mtp_MB": round(mtp_mb, 2)},
            )
        )

    raw_items.sort(key=lambda x: x[2], reverse=True)
    floor_ms: float
    if not gen_len:
        floor_ms = float(base_rep["TTFT_floor_s"]) * 1e3
    elif base_rep["speculative"]:
        floor_ms = float(base_rep["speculative"]["cycle_floor_ms"])
    else:
        floor_ms = float(base_rep["TPOT_no_draft_floor_ms"])
    cur_ms = (
        float(measured_cycle_ms) if measured_cycle_ms is not None else (floor_ms + sum(x[2] for x in raw_items) / 1e3)
    )
    headroom_us = max(1.0, (cur_ms - floor_ms) * 1e3)

    prescriptions = [
        GraphPrescription(
            rank=idx + 1,
            category=cat,
            target=tgt,
            saved_us=round(sav, 1),
            share_of_headroom_pct=round(min(100.0, 100.0 * sav / max(headroom_us, sum(x[2] for x in raw_items))), 1),
            lossless=lossless,
            action=act,
            details=det,
        )
        for idx, (cat, tgt, sav, lossless, act, det) in enumerate(raw_items)
    ]

    return {
        "model": hdr["name"],
        "architecture": hdr["architecture"],
        "device": device.name,
        "roofline_floor_ms": round(floor_ms, 3),
        "reference_current_ms": round(cur_ms, 3),
        "optimizable_headroom_ms": round(max(0.0, cur_ms - floor_ms), 3),
        "prescriptions": [asdict(p) for p in prescriptions],
    }
