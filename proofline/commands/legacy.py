"""Maintain the original flat command line for scripts without a verb."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import sys
from typing import TYPE_CHECKING, Any, TextIO, TypedDict

from proofline.commands.models import (
    _instantiate_model,
    load_source_file,
    load_target,
    parse_input_spec,
)
from proofline.commands.summaries import (
    _print_distributed_summary,
    _print_llm_summary,
    print_distributed_llm,
)
from proofline.commands.targets import resolve_target
from proofline.fleet.batch import infer_leading_batch

if TYPE_CHECKING:
    from proofline.fleet.interconnect import InterconnectSpec
    from proofline.graph.meta_inputs import TensorInputs
    from proofline.hardware.devices import GPU

    class _DistributedOptions(TypedDict):
        interconnect: InterconnectSpec
        phase: str
        dtype: str


def _device(a: argparse.Namespace) -> GPU:
    from proofline.hardware.calibrate import load_profile
    from proofline.hardware.devices import parse_device_spec

    info_stream = sys.stderr if a.json else sys.stdout
    try:
        gpu, _parsed_n = parse_device_spec(a.gpu)
        if a.gpu.endswith(".json") or os.path.isfile(a.gpu):
            print("using calibrated profile: %s" % gpu, file=info_stream)
    except KeyError as exc:
        raise ValueError(
            "unknown gpu %r; pass a preset (--list-gpus) or path to a profile .json" % a.gpu
        ) from exc
    if a.profile:
        gpu, a0, _ = load_profile(a.profile)
        print("using calibrated profile: %s  a0=%.3fms" % (gpu, a0 * 1e3), file=info_stream)
    if a.bg_vram_gb > 0.0 or a.bg_tc_util_pct > 0.0 or a.bg_bw_util_pct > 0.0:
        from proofline.fleet.training_and_concurrency import residual_gpu_envelope

        gpu = residual_gpu_envelope(
            gpu,
            used_vram_gb=a.bg_vram_gb,
            tc_util_pct=a.bg_tc_util_pct,
            bw_util_pct=a.bg_bw_util_pct,
        )
        print("using residual GPU envelope: %s" % gpu, file=info_stream)

    return gpu


def _generation(a: argparse.Namespace, gpu: GPU) -> None:
    from proofline.cli import _resolve_llm_config
    from proofline.serving.llm_moe import (
        analyze_llm_generation,
        analyze_moe_offload_placement,
        llm_quantization_sweep,
    )

    cfg = _resolve_llm_config(a.llm)
    if a.dist or a.recommend_parallel:
        from proofline.fleet.distributed import (
            analyze_distributed_llm,
            infer_interconnect,
            recommend_optimal_parallelism,
        )

        fabric = infer_interconnect(gpu, a.interconnect)
        l_phase: str = a.phase if a.phase in ("decode", "prefill", "train") else "decode"
        if a.recommend_parallel:
            rep_d = recommend_optimal_parallelism(
                world_size=a.recommend_parallel,
                gpu=gpu,
                llm_config=cfg,
                interconnect=fabric,
                dtype=a.quant,
                phase=l_phase,
                global_batch_size=max(1, a.batch_size),
                prompt_len=a.prompt_len,
                gen_len=a.gen_len,
            )
        else:
            rep_d = analyze_distributed_llm(
                cfg,
                gpu,
                a.dist,
                interconnect=fabric,
                prompt_len=a.prompt_len,
                gen_len=a.gen_len,
                batch_size=max(1, a.batch_size),
                quant=a.quant,
                phase="prefill" if a.phase == "prefill" else "both",
            )
        if a.json:
            print(json.dumps(rep_d, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print_distributed_llm(cfg.name, gpu.name, rep_d)
        return

    gen_rep = analyze_llm_generation(
        cfg,
        gpu,
        prompt_len=a.prompt_len,
        gen_len=a.gen_len,
        batch_size=max(1, a.batch_size),
        quant=a.quant,
    )
    off_rep = (
        analyze_moe_offload_placement(
            cfg,
            gpu,
            quant=a.quant,
            prompt_len=a.prompt_len,
            gen_len=a.gen_len,
            batch_size=max(1, a.batch_size),
            host_ram_gb=a.host_ram_gb,
            host_bw_gbs=a.host_bw_gbs,
            spec_tokens=a.spec_tokens,
        )
        if a.moe_offload
        else None
    )
    sw_rep = (
        llm_quantization_sweep(
            cfg, gpu, prompt_len=a.prompt_len, gen_len=a.gen_len, batch_size=max(1, a.batch_size)
        )
        if a.llm_sweep
        else None
    )
    if a.json:
        payload: dict[str, Any] = {"generation": gen_rep}
        if off_rep is not None:
            payload["moe_offload"] = off_rep
        if sw_rep is not None:
            payload["quantization_sweep"] = sw_rep
        print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        _print_llm_summary(gen_rep, offload=off_rep, sweep=sw_rep)


def _register_hooks(hooks: list[str]) -> None:
    for hook_spec in hooks:
        is_file: bool = hook_spec.casefold().endswith(".py")
        if ":" in os.path.basename(hook_spec) or (not is_file and ":" in hook_spec):
            hook_fn: object = load_target(hook_spec)
            if not callable(hook_fn):
                raise ValueError(f"custom op hook {hook_spec!r} must resolve to a callable")
            hook_fn()
        elif is_file:
            load_source_file(hook_spec)
        else:
            importlib.import_module(hook_spec)


def _distributed(
    a: argparse.Namespace, gpu: GPU, models: dict[str, Any], input_spec: TensorInputs, json_out: TextIO
) -> None:
    from proofline.fleet.distributed import (
        analyze_distributed_module,
        emit_distributed_lean4_certificate,
        infer_interconnect,
        prove_distributed_step_z3,
        recommend_optimal_parallelism,
    )

    options: _DistributedOptions = {
        "interconnect": infer_interconnect(gpu, a.interconnect),
        "phase": "forward" if a.phase == "forward" else "train",
        "dtype": a.dtype,
    }
    reports = {}
    for name, model in models.items():
        if a.recommend_parallel:
            report = recommend_optimal_parallelism(
                world_size=a.recommend_parallel,
                gpu=gpu,
                model=model,
                example_input=input_spec,
                global_batch_size=infer_leading_batch(input_spec),
                **options,
            )
        else:
            report = analyze_distributed_module(model, input_spec, gpu, a.dist, **options)
            if a.formal_z3:
                report["z3"] = prove_distributed_step_z3(model, input_spec, gpu, a.dist, **options)
            if a.emit_lean:
                output = a.emit_lean if len(models) == 1 else f"{a.emit_lean}.{name}.lean"
                report["lean"] = emit_distributed_lean4_certificate(
                    model, input_spec, gpu, a.dist, output, verify=True, **options
                )
        reports[name] = report
    if a.json:
        print(
            json.dumps(
                next(iter(reports.values())) if len(reports) == 1 else reports,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            ),
            file=json_out,
        )
    else:
        for name, rep in reports.items():
            _print_distributed_summary(name, rep, is_recommend=bool(a.recommend_parallel))


def run_legacy(raw_argv: list[str]) -> None:
    from proofline.commands.flat_options import parse_args
    from proofline.hardware.devices import GPU_PRESETS

    a: argparse.Namespace = parse_args(raw_argv)
    if a.symbolic:
        from proofline.graph import formal_prover

        print(
            json.dumps(
                formal_prover.derive_symbolic_bounds(a.symbolic),
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return

    if a.list_gpus:
        if a.json:
            print(json.dumps({k: str(v) for k, v in GPU_PRESETS.items()}, indent=2, allow_nan=False))
        else:
            for k, v in GPU_PRESETS.items():
                print("%-22s -> %s" % (k, v))
        return

    gpu: GPU = _device(a)
    if a.advise_gguf:
        from proofline.compiler.advisor import advise_gguf_graph, print_graph_advice

        rep_g = advise_gguf_graph(
            a.advise_gguf,
            gpu,
            prompt_len=a.prompt_len,
            gen_len=a.gen_len,
            batch_size=a.batch_size,
            draft_gguf_path=a.draft_gguf,
            spec_tokens=a.spec_tokens,
        )
        if a.json:
            print(json.dumps(rep_g, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print_graph_advice(rep_g)
        return

    if a.llm:
        _generation(a, gpu)
        return
    if a.model and not a.input:
        defaults: set[str | None] = {resolve_target(spec, None).inputs for spec in a.model}
        if len(defaults) == 1:
            a.input = defaults.pop()
    if a.from_trace and not a.model and not a.input:
        from proofline.evidence.recurrent_and_gap import attribute_from_profiler_trace

        print(
            json.dumps(
                attribute_from_profiler_trace(a.from_trace, gpu=gpu, dtype=a.dtype),
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return
    if a.from_trace and bool(a.model) != bool(a.input):
        raise ValueError(
            "--from-trace requires BOTH --model and --input when providing a model baseline, or NEITHER for trace-only mode"
        )
    if not a.model or not a.input:
        raise ValueError(
            "--model and --input are required (or use --list-gpus / --llm / --symbolic / --advise-gguf / --from-trace)"
        )

    json_out = sys.stdout
    with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
        if a.custom_ops:
            _register_hooks(a.custom_ops)
        input_spec = parse_input_spec(a.input, default_dtype=a.dtype)
        use_meta_init = (not a.no_meta_init) and (not a.profile_gap)

        models: dict[str, Any] = {}
        for spec in a.model:
            name, mod = _instantiate_model(spec, meta_init=use_meta_init)
            uniq = name
            suffix = 2
            while uniq in models:
                uniq = f"{name}#{suffix}"
                suffix += 1
            models[uniq] = mod

        if a.dist or a.recommend_parallel:
            _distributed(a, gpu, models, input_spec, json_out)
            return

        from proofline.commands.flat_reports import run_model_analyses

        run_model_analyses(a, models, input_spec, gpu, json_out)
