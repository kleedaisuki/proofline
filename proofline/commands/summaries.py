"""Human-readable summaries shared by legacy and verb entry points."""

from __future__ import annotations

from typing import Any


def _print_train_saturation_summary(name: str, rep: dict[str, Any]) -> None:
    bd = rep["step_breakdown_fused_us"]
    pk = rep["multi_job_packing"]
    print(
        f"\n[Training Saturation] {name} on {rep['device']} ({rep['dtype']}, params={rep['trainable_params']:,})"
    )
    print(
        f"  Batch      : current={rep['batch_size_current']} | B_sat={rep['B_saturation']} | "
        f"B_max(store)={rep['B_max_vram_store']} | B_max(remat)={rep['B_max_vram_remat']} "
        f"(remat={'RECOMMEND' if rep['recommend_activation_checkpointing'] else 'no'})"
    )
    print(
        f"  Step/MFU   : eager={rep['T_step_current_eager_us']:.1f} us ({rep['mfu_current_ceiling_pct']:.1f}% MFU) -> "
        f"fused={rep['T_step_compiled_fused_us']:.1f} us ({rep['mfu_compiled_fused_ceiling_pct']:.1f}% MFU) | "
        f"{rep['samples_per_sec_compiled_fused_ceiling']:.1f} samples/s"
    )
    print(
        f"  Breakdown  : fwd={bd['1_fwd_us']:.1f} | bwd={bd['2_bwd_us']:.1f} | "
        f"clip={bd['3_grad_clip_amortized_us']:.1f} | opt={bd['4_optimizer_amortized_us']:.1f} | "
        f"h2d={bd['5_pinned_h2d_us']:.1f} us"
    )
    print(
        f"  VRAM/Data  : current={rep['vram_current_total_GiB']:.3f} GiB "
        f"(static={rep['vram_static_weights_grads_opt_GiB']:.3f} GiB, act={rep['vram_saved_act_per_sample_MB']:.2f} MB/sample) | "
        f"min_grad_accum={rep['min_grad_accum_for_5pct_opt_overhead']} | min_loader={rep['min_dataloader_samples_per_sec']:.1f} sps"
    )
    print(
        f"  Multi-Seed : multiprocess P*={pk['optimal_multiprocess_P']} ({pk['multiprocess_gain_vs_solo_x']:.2f}x) | "
        f"packed vmap P*={pk['optimal_packed_vmap_P']} ({pk['packed_gain_vs_solo_x']:.2f}x)"
    )
    for i, pr in enumerate(rep["prescriptions"], 1):
        print(f"  #{i} [{pr['action']}] {pr['detail']}")


def _print_pack_jobs_summary(mp_c: dict[str, Any], pk_c: dict[str, Any]) -> None:
    print(f"\n[Concurrent Multi-Program Bounds] on {mp_c['device']} (N={mp_c['n_workloads']} workloads)")
    print(
        "%-22s %11s %11s %8s %10s %15s %8s %18s"
        % ("Mode", "T_serial", "T_conc", "Speedup", "Samples/s", "VRAM(Peak/Use)", "Cliffs", "Bottleneck")
    )
    print("-" * 110)
    for label, r in (("multiprocess", mp_c), ("shared_process_packed", pk_c)):
        cliffs = []
        if r["l2_thrashing_cliff_triggered"]:
            cliffs.append("L2")
        if r["vram_spill_cliff_triggered"]:
            cliffs.append("VRAM")
        c_str = "+".join(cliffs) if cliffs else "none"
        print(
            "%-22s %9.1fus %9.1fus %7.2fx %10.1f %6.2f/%5.2fG %8s %18s"
            % (
                label,
                r["T_serial_queue_us"],
                r["T_concurrent_floor_us"],
                r["speedup_vs_serial_x"],
                r["aggregate_samples_per_sec_ceiling"],
                r["total_peak_vram_GiB"],
                r["usable_vram_GiB"],
                c_str,
                r["dominant_shared_bottleneck"],
            )
        )


def _fmt_strategy(s: dict[str, Any]) -> str:
    parts = [f"DP={s['dp']}", f"TP={s['tp']}", f"PP={s['pp']}"]
    if s.get("cp", 1) > 1:
        parts.append(f"CP={s['cp']}")
    if s.get("ep", 1) > 1:
        parts.append(f"EP={s['ep']}")
    if s.get("zero_stage", 0) > 0:
        parts.append(f"ZeRO-{s['zero_stage']}")
    if s.get("sequence_parallel"):
        parts.append("SP")
    return " ".join(parts)


def _print_distributed_summary(name: str, rep: dict[str, Any], is_recommend: bool) -> None:
    if is_recommend:
        best = rep.get("best")
        print(
            f"\n[Parallelism Recommender] {name} | world_size={rep['world_size']} | "
            f"gpu={rep['device']} | fabric={rep['interconnect']} | candidates={rep['num_candidates']}"
        )
        if best is None:
            print("  No fitting strategy found within per-GPU VRAM budget.")
        else:
            s_str = _fmt_strategy(best["strategy"])
            lat_key = "TPOT_mean_ms" if "TPOT_mean_ms" in best else "T_step_ms"
            lat_lbl = "TPOT" if "TPOT_mean_ms" in best else "T_step"
            tps_key = (
                "decode_tokens_per_sec" if "decode_tokens_per_sec" in best else "throughput_samples_per_sec"
            )
            print(
                f"  Best      : {s_str} ({best['strategy']['comm_protocol']}) | "
                f"{lat_lbl}={best[lat_key]:.3f} ms | throughput={best[tps_key]:.1f}/s | "
                f"VRAM={best['peak_vram_per_gpu_GiB']:.2f}/{best['usable_vram_per_gpu_GiB']:.2f} GiB"
            )
        for adv in rep.get("advice", [])[:5]:
            print(f"  -> {adv}")
        frontier = rep.get("pareto_frontier", [])
        if frontier:
            print("  Pareto frontier:")
            for c in frontier[:6]:
                lat = c.get("TPOT_mean_ms", c.get("T_step_ms", 0.0))
                tps = c.get("decode_tokens_per_sec", c.get("throughput_samples_per_sec", 0.0))
                print(
                    f"    - {_fmt_strategy(c['strategy']):28s} | {lat:8.3f} ms | {tps:9.1f}/s | "
                    f"VRAM {c['peak_vram_per_gpu_GiB']:5.2f} GiB"
                )
        return

    s = rep["strategy"]
    print(
        f"\n[Distributed Bounds] {name} | {_fmt_strategy(s)} | protocol={s['comm_protocol']} | fabric={rep['interconnect']}"
    )
    if "TPOT_mean_ms" in rep:
        print(
            f"  Decode    : TPOT={rep['TPOT_mean_ms']:.3f} ms ({rep['decode_tokens_per_sec']:.1f} tok/s) | "
            f"TTFT={rep['TTFT_ms']:.2f} ms | comm={rep['comm_exposed_per_tok_ms']:.3f} ms/tok"
        )
    else:
        print(
            f"  Step      : T_step={rep['T_step_ms']:.3f} ms ({rep['throughput_samples_per_sec']:.1f} samples/s) | "
            f"comm_exposed={rep['comm_exposed_ms']:.3f} ms | comm_overlapped={rep['comm_overlapped_ms']:.3f} ms | "
            f"bubble={rep['pipeline_bubble_fraction'] * 100:.1f}%"
        )
    print(
        f"  Memory    : peak={rep['peak_vram_per_gpu_GiB']:.2f} GiB / usable={rep['usable_vram_per_gpu_GiB']:.2f} GiB "
        f"({'FIT' if rep['fits_vram_per_gpu'] else 'OOM'}) | SM avail={rep['sm_avail_ratio'] * 100:.1f}%"
    )
    if "z3" in rep:
        z = rep["z3"]
        print(f"  [Z3] proven={z['proven']} core={z['unsat_core']}")
    if "lean" in rep:
        ln = rep["lean"]
        print(f"  [Lean4] certified={ln['certified_ns']}ns verified={ln.get('verified')}")


def print_distributed_llm(name: str, device: str, report: dict[str, Any]) -> None:
    """Fixed and recommended layouts both carry a global batch trajectory."""
    print(f"\n[Distributed LLM] {name} on {report['world_size']}x{device}")

    def show(label: str, row: dict[str, Any]) -> None:
        strategy: dict[str, Any] = row["strategy"]
        phases: str = f"TTFT={row['TTFT_ms']:.3f} ms"
        if row["phase"] == "prefill":
            phases += f" | {row['input_tokens_per_sec']:.1f} input tok/s"
        else:
            phases += (
                f" | TPOT={row['TPOT_mean_ms']:.3f} ms | "
                f"{row['aggregate_decode_tokens_per_sec']:.1f} out tok/s"
            )
        print(
            f"  {label}: {_fmt_strategy(strategy)} ({strategy['comm_protocol']}, {row['interconnect']['name']}) | "
            f"{phases} | VRAM/GPU={row['peak_vram_per_gpu_GiB']:.2f}/{row['usable_vram_per_gpu_GiB']:.2f} GiB "
            f"| fits={row['fits_vram_per_gpu']}"
        )

    if "best" not in report:
        show("Layout", report)
        return
    print(f"  Fitting layouts: {report['num_fitting_candidates']}/{report['num_candidates']}")
    if report["best"] is not None:
        show("Best", report["best"])
        for candidate in report["pareto_frontier"][:6]:
            if candidate != report["best"]:
                show("Pareto", candidate)
    for note in report["advice"]:
        print(f"  -> {note}")


def _print_llm_summary(
    rep: dict[str, Any], offload: dict[str, Any] | None = None, sweep: list[dict[str, Any]] | None = None
) -> None:
    prefill_only: bool = rep["gen_len"] == 0
    phase: str = "Prefill Only" if prefill_only else "Prefill + Decode"
    if "model_info" in rep:
        # GGUF returns context-resident memory and a prefill floor in seconds.
        print(
            f"[GGUF {phase} Floor] {rep['model_info']['name']} on {rep['device']} "
            f"(KV={rep['kv_dtype']}, L0={rep['prompt_len']}, gen={rep['gen_len']})"
        )
        print(f"  Prefill   : TTFT={rep['TTFT_floor_s'] * 1e3:.3f} ms | W={rep['W_prefill_TFLOP']:.3g} TFLOP")
        if prefill_only:
            print(f"  Input     : {rep['input_tokens_per_sec']:.1f} input tok/s")
        else:
            print(
                f"  Decode    : TPOT={rep['TPOT_no_draft_floor_ms']:.3f} ms "
                f"({rep['no_draft_ceiling_tok_per_s']:.1f} tok/s)"
            )
        print(
            f"  VRAM      : model + KV={rep['vram_total_model_kv_GiB']:.2f} GiB / "
            f"usable={rep['device_vram_GiB']:.2f} GiB | fits={rep['fits_vram_cleanly']}"
        )
        return
    print(
        f"\n[LLM {phase} Floor] {rep['model']} on {rep['device']} "
        f"(quant={rep['quant_label']}, B={rep['batch_size']}, L0={rep['prompt_len']}, gen={rep['gen_len']})"
    )
    print(
        f"  Params    : backbone={rep['backbone_params_B']:.2f}B | active/tok={rep['active_params_B']:.2f}B | "
        f"ngram_host={rep['ngram_params_B']:.2f}B | full_attn={rep['n_full_attn_layers']} ssm={rep['n_ssm_layers']}"
    )
    print(
        f"  Prefill   : TTFT={rep['TTFT_ms']:.2f} ms ({rep['prefill_bound_by']}) | W={rep['W_prefill_GFLOP']:.1f} GF"
    )
    if prefill_only:
        print(f"  Input     : {rep['input_tokens_per_sec']:.1f} input tok/s")
    else:
        print(
            f"  Decode    : TPOT_mean={rep['TPOT_mean_ms']:.3f} ms ({rep['decode_tokens_per_sec']:.1f} tok/s, {rep['decode_bound_by']}) | "
            f"weights/step={rep['Q_weights_per_step_MB']:.1f} MB"
        )
    print(
        f"  VRAM      : min={rep['vram_total_min_GiB']:.2f} GiB / usable={rep['usable_vram_GiB']:.2f} GiB "
        f"({'FIT' if rep['fits_vram'] else 'OVERFLOW'})"
    )
    if offload is not None:
        print(
            f"\n[Tiered VRAM + Host Offload] gpu_exp_layers={offload['gpu_expert_layers']}/{offload['n_layers']} | "
            f"pinned={offload['pinned_backbone_and_kv_GiB']:.2f} GiB | host_req={offload['host_ram_required_GiB']:.2f} GiB "
            f"({'FIT' if offload['fits_tiered_vram_plus_host'] else 'OOM'})"
        )
        if not prefill_only:
            print(
                f"  Ceilings  : CPU-expert hybrid={offload['ceiling_cpu_expert_hybrid_tok_per_s']:.2f} tok/s "
                f"(TPOT={offload['TPOT_cpu_expert_hybrid_ms']:.2f} ms) | "
                f"PCIe stream={offload['ceiling_pcie_active_stream_tok_per_s']:.2f} tok/s | "
                f"Naive swap={offload['ceiling_naive_layer_swap_tok_per_s']:.2f} tok/s "
                f"({offload['speedup_hybrid_vs_naive_swap_x']:.1f}x)"
            )
    if sweep:
        print("\n[LLM Quantization Sweep]")
        if prefill_only:
            print("%-18s %10s %14s %10s %6s" % ("Format", "TTFT(ms)", "Input(tok/s)", "VRAM(GiB)", "Fit?"))
            print("-" * 62)
            for row in sweep:
                print(
                    "%-18s %10.2f %14.1f %10.2f %6s"
                    % (
                        row["quant_label"],
                        row["TTFT_ms"],
                        row["input_tokens_per_sec"],
                        row["vram_total_min_GiB"],
                        "yes" if row["fits_vram"] else "NO",
                    )
                )
            return
        print(
            "%-18s %10s %11s %10s %10s %6s" % ("Format", "TTFT(ms)", "TPOT(ms)", "Tok/s", "VRAM(GiB)", "Fit?")
        )
        print("-" * 70)
        for row in sweep:
            print(
                "%-18s %10.2f %11.3f %10.1f %10.2f %6s"
                % (
                    row["quant_label"],
                    row["TTFT_ms"],
                    row["TPOT_mean_ms"],
                    row["decode_tokens_per_sec"],
                    row["vram_total_min_GiB"],
                    "yes" if row["fits_vram"] else "NO",
                )
            )
