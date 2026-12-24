"""Measure complete upstream Stories260K generation after native source export.

Run python -m benchmarks.community.decode --cpu for portable parity or omit
--cpu for FP32 CUDA timing and allocation studies. Use --inventory for an
independent device-activity trace per arm. See docs/decode-benchmark.md.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import math
import os
import shlex
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from types import FrameType, ModuleType
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

import proofline._native
from proofline.source import SourceSession, compile_files

from . import deploy, fixtures, programs, run
from .compare_metrics import ratio

Record = dict[str, Any]
ROOT: Path = run.OUT / "decode"
SHAPES: tuple[str, ...] = ("1x32", "1x128", "1x448", "8x128", "8x448", "32x448")
KIB: int = 1024


@dataclass(frozen=True)
class Request:
    batch: int
    prompt: int
    steps: int

    @property
    def name(self) -> str:
        return f"b{self.batch}-t{self.prompt}-n{self.steps}"

    def options(self, args: argparse.Namespace) -> Record:
        dimensions: Record = deploy.Workload(
            "stories", self.batch, self.prompt
        ).arguments()
        dimensions["inputs"]["tokens"]["shape"] = [self.batch, self.prompt]
        return {
            **dimensions,
            "stage": "optimize",
            "entry": "Transformer",
            "semantics": "numerical",
            "backend": args.backend,
            "frozen": True,
            # Omission asks for runtime-length generation. One token is the
            # explicit prompt-only plan even when we repeat it for a long run.
            "decode_steps": 1 if args.prefix_only else self.steps,
        }


def _publish(
    source: Path,
    folder: Path,
    options: Record,
    profile: Record,
    session: SourceSession | None = None,
) -> Record:
    folder.mkdir(parents=True, exist_ok=True)
    project: Path = folder / "project"
    patch: Path = folder / "optimized.patch"
    doc: Record = compile_files(
        source,
        root=source,
        project_root=source,
        session=session,
        emit_source=project,
        emit_patch=patch,
        profile=profile,
        **options,
    )
    programs._write(folder / "plan.json", doc)
    deploy._verify_patch(source, project, patch)
    deployment: Record = doc["deployment"]
    decisions: list[Record] = deployment["decisions"]
    decode: Record = next((d for d in decisions if d["rule"] == "decode_cache"), {})
    return {
        "project": str(project),
        "reuse": session.stats if session is not None else {},
        "patch": str(patch),
        "patch_sha256": run._digest(patch),
        "tree": programs._tree(project),
        "selected": {
            d["site"]: d["selected"] for d in decisions if d["selected"] != "original"
        },
        "cache": decode.get("selected", "original"),
        "available": [a["name"] for a in decode.get("alternatives", []) if a["legal"]],
        "program": deployment.get("program"),
    }


def _sources(
    source: Path,
    folder: Path,
    options: Record,
    profile: Record,
    session: SourceSession | None = None,
) -> Record:
    if session is None:
        session = SourceSession()
    # Pin only the temporal choice. Ordinary projection packing, row demand
    # and generated kernels compete under the same underlying machine prices.
    sources: Record = {
        "original": {
            "project": str(source),
            "tree": programs._tree(source),
            "patch_sha256": hashlib.sha256(b"").hexdigest(),
            "cache": "original",
            "selected": {},
        }
    }
    aliases: dict[str, str] = {}
    seen: dict[str, str] = {sources["original"]["patch_sha256"]: "original"}

    def publish(name: str, recipe: Record) -> Record:
        chosen: Record = {
            **profile,
            "choices": {**profile.get("choices", {}), **recipe.get("choices", {})},
        }
        opts: Record = {**options, "objective": recipe.get("objective")}
        item: Record = _publish(source, folder / name, opts, chosen, session)
        item["recipe"] = recipe
        owner: str = seen.setdefault(item["patch_sha256"], name)
        aliases[name] = owner
        if owner == name:
            sources[name] = item
        return item

    proposal: Record = publish("prefix", {"choices": {"decode_cache": "original"}})
    if options["decode_steps"] > 1:
        if not proposal["available"]:
            raise RuntimeError(
                f"{folder}: missing native decode alternatives; inspect prefix/plan.json"
            )
        for cache in proposal["available"]:
            if cache == "original":
                continue
            arm: Record = publish(cache, {"choices": {"decode_cache": cache}})
            if arm["cache"] != cache:
                raise RuntimeError(
                    f"{folder}: requested {cache}, selected {arm['cache']}"
                )
        publish("auto", {"objective": "latency"})
        publish("memory", {"objective": "memory"})
        # A request-local cache and a persistent projection snapshot are
        # independent purchases. Price both axes, including the case in
        # which giving up the packed weights makes graph replay affordable.
        for cache in proposal["available"]:
            label: str = "prefix" if cache == "original" else cache
            publish(
                label + "_lean",
                {"objective": "memory", "choices": {"decode_cache": cache}},
            )
        # A cache can change the best FFN cut on a short prompt. Keep
        # a matched prefix control when the two lean policies disagree
        # outside decode, so the memory comparison isolates time reuse.
        if "graph_kv_lean" in aliases:
            prefix: Record = sources[aliases["prefix_lean"]]["selected"]
            graph: Record = sources[aliases["graph_kv_lean"]]["selected"]
            edits: dict[str, str] = {
                site: graph.get(site, "original")
                for site in sorted(prefix.keys() | graph.keys())
                if ":decode_cache:" not in site and graph.get(site) != prefix.get(site)
            }
            if edits:
                publish(
                    "matched_prefix",
                    {
                        "objective": "memory",
                        "choices": {"decode_cache": "original", **edits},
                    },
                )
    return {"sources": sources, "aliases": aliases}


def _prompts(case: Request, device: str) -> list[Tensor]:
    # Even and odd stories keep the held-out prompt separate. At B32
    # the eight stories of a bank cycle four times within the request.
    bank: Tensor = torch.cat(fixtures.inputs(run.ASSETS, "stories", 16, case.prompt))
    return [
        bank[(torch.arange(case.batch) * 2 + offset) % len(bank)].to(device)
        for offset in range(4)
    ]


def _generate(model: nn.Module, x: Tensor, steps: int, sample: bool = False) -> Tensor:
    # No staged indices or harness-side changes to the generation loop.
    return model.generate(
        x, steps, temperature=0.8 if sample else 0.0, top_k=32 if sample else None
    )


def _observe(model: nn.Module, x: Tensor, steps: int) -> tuple[Tensor, Tensor, Record]:
    # Observe Python frames in a separate call. Model hooks can change
    # which exported kernels are eligible and would invalidate this probe.
    generate: Any = inspect.unwrap(model.generate).__code__
    embed: Any = model.tok_embeddings.forward.__code__
    replay: Any = torch.cuda.CUDAGraph.replay.__code__ if x.is_cuda else None
    replays: int = 0
    widths: list[int] = []
    logits: list[Tensor] = []
    latest: Tensor | None = None
    cache: Record = {}

    def trace(frame: FrameType, event: str, arg: Any) -> Any:
        nonlocal latest, replays
        if frame.f_code is replay and event == "call":
            replays += 1
        if frame.f_code is embed and event == "call":
            widths.append(frame.f_locals["input"].shape[1])
        if frame.f_code is not generate:
            return None
        local: Record = frame.f_locals
        if not cache:
            request: Any = local.get("_proofline_request")
            slots: list[tuple[Tensor, Tensor]] = getattr(request, "slots", [])
            if slots:
                cache.update(
                    layers=len(slots),
                    key_shape=list(slots[0][0].shape),
                    value_shape=list(slots[0][1].shape),
                    storage_bytes=sum(
                        t.untyped_storage().nbytes() for pair in slots for t in pair
                    ),
                )
        token: Tensor | None = local.get("idx_next")
        if token is not None and token is not latest:
            latest = token
            logits.append(local["logits"].detach().clone())
        return trace

    previous: Any = sys.gettrace()
    try:
        sys.settrace(trace)
        output: Tensor = _generate(model, x, steps)
    finally:
        sys.settrace(previous)
    if len(logits) != steps:
        raise RuntimeError(f"Expected {steps} greedy draws, observed {len(logits)}")
    return (
        output.cpu(),
        torch.stack(logits, dim=1).cpu(),
        {
            "embedding_widths": widths,
            "graph_replays": replays,
            "cache": cache,
            "logits_shape": list(logits[0].shape),
        },
    )


def _generated_digest(tokens: Tensor, prompt: int) -> str:
    return hashlib.sha256(tokens[:, prompt:].numpy().tobytes()).hexdigest()


def _agreement(expected: Tensor, actual: Tensor, prompt: int) -> Record:
    if not torch.equal(expected[:, :prompt], actual[:, :prompt]):
        raise RuntimeError("Generation altered the supplied prefix")
    same: Tensor = expected[:, prompt:] == actual[:, prompt:]
    first: Tensor = (~same).nonzero()
    return {
        "matched": int(same.sum()),
        "total": same.numel(),
        "sequences_equal": int(same.all(dim=1).sum()),
        "first_difference": first[0].tolist() if len(first) else None,
        "generated_sha256": _generated_digest(actual, prompt),
    }


def _parity(models: dict[str, nn.Module], x: Tensor, steps: int, seed: int) -> Record:
    rows: Record = {}
    expected: Tensor
    sampled: Tensor
    logits: Tensor
    cpu_rng: Tensor
    device_rng: Tensor
    for name, model in models.items():
        output, values, observations = _observe(model, x, steps)
        if not torch.equal(output, _generate(model, x, steps).cpu()):
            raise RuntimeError(f"{name}: traced and ordinary greedy requests disagree")
        torch.manual_seed(seed)
        draw: Tensor = _generate(model, x, steps, sample=True).cpu()
        cpu: Tensor = torch.get_rng_state()
        device: Tensor = torch.cuda.get_rng_state() if x.is_cuda else cpu
        if name == "original":
            expected, logits, sampled, cpu_rng, device_rng = (
                output,
                values,
                draw,
                cpu,
                device,
            )
        same: Tensor = output[:, x.shape[1] :] == expected[:, x.shape[1] :]
        # Once two greedy histories diverge they are different requests.
        # Compare logits through (and including) the first differing draw.
        common: Tensor = torch.ones_like(same)
        common[:, 1:] = same[:, :-1].cumprod(1).bool()
        reference: Tensor = logits[common]
        observed: Tensor = values[common]
        torch.testing.assert_close(observed, reference, rtol=1e-4, atol=1e-4)
        if not (torch.equal(cpu_rng, cpu) and torch.equal(device_rng, device)):
            raise RuntimeError(f"{name}: generation advanced a different random stream")
        rows[name] = {
            **observations,
            "greedy": _agreement(expected, output, x.shape[1]),
            "sampled": _agreement(sampled, draw, x.shape[1]),
            "same_history_predictions": int(common.sum()),
            "max_abs": (reference - observed).abs().max().item(),
            "rng_equal": True,
        }
    return rows


def _memory(model: nn.Module, x: Tensor, steps: int) -> Record:
    def sample() -> Record:
        torch.cuda.synchronize()
        base: int = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        output: Tensor = _generate(model, x, steps)
        torch.cuda.synchronize()
        peak: int = torch.cuda.max_memory_allocated()
        live: int = torch.cuda.memory_allocated()
        del output
        torch.cuda.synchronize()
        end: int = torch.cuda.memory_allocated()
        return {
            "baseline": base,
            "peak": peak,
            "with_output": live,
            "end": end,
            "request": peak - base,
            "output": live - end,
        }

    # Baseline immediately after loading the real checkpoint. Report the
    # first request independently from the warm peak including snapshots.
    first: Record = sample()
    readings: list[Record] = [sample() for _ in range(3)]
    baseline: int = first["baseline"]
    return {
        "first": first,
        "samples": readings,
        "peak_bytes": max(r["peak"] for r in readings) - baseline,
        "persistent_bytes": readings[-1]["end"] - baseline,
        "request_bytes": max(r["request"] for r in readings),
        "warm_samples_equal": all(r == readings[0] for r in readings),
    }


def _residency(project: Path, case: Request, requests: int, out: Path) -> None:
    # A quiet allocated-byte delta can hide a fresh graph-private allocator
    # pool for every capture. Observe the same published model across calls,
    # with no intervening GC or cache flush in the request sequence.
    reference, model, _ = deploy._models(
        deploy.Workload("stories", case.batch, case.prompt), project, "cuda"
    )
    model.load_state_dict(reference.state_dict(), strict=True)
    prompts: list[Tensor] = _prompts(case, "cuda")
    samples: list[Record] = []

    def observe(label: str) -> None:
        torch.cuda.synchronize()
        stats: dict[str, int] = torch.cuda.memory_stats()
        free, total = torch.cuda.mem_get_info()
        segments: list[Record] = torch.cuda.memory_snapshot()
        private: list[Record] = [
            s for s in segments if tuple(s["segment_pool_id"]) != (0, 0)
        ]
        samples.append(
            {
                "after": label,
                "allocated": torch.cuda.memory_allocated(),
                "reserved": torch.cuda.memory_reserved(),
                "active": stats["active_bytes.all.current"],
                "peak": torch.cuda.max_memory_allocated(),
                "driver_used": total - free,
                "private_pools": len({tuple(s["segment_pool_id"]) for s in private}),
                "private_reserved": sum(s["total_size"] for s in private),
                "private_active": sum(s["active_size"] for s in private),
            }
        )
        print(samples[-1], flush=True)

    with torch.inference_mode():
        for x in prompts:
            _generate(model, x, case.steps)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        observe("warm")
        for i in range(1, requests + 1):
            _generate(model, prompts[i % len(prompts)], case.steps)
            if i in (1, 2, 4, 8, 16, requests) or i % 25 == 0:
                observe(str(i))
        gc.collect()
        observe("gc")
        torch.cuda.empty_cache()
        observe("empty_cache")
    programs._write(
        out / "residency.json",
        {
            "command": shlex.join(
                [".venv/bin/python", "-m", "benchmarks.community.decode", *sys.argv[1:]]
            ),
            "environment": run._environment(),
            "project": str(project),
            "tree": programs._tree(project),
            "case": case.name,
            "requests": requests,
            "samples": samples,
        },
    )


def _inventory(model: nn.Module, x: Tensor, steps: int) -> Record:
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as capture:
        _generate(model, x, steps)
        torch.cuda.synchronize()
    events: list[Any] = [
        e for e in capture.events() if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    if not events:
        raise RuntimeError("No CUDA activity observed; check CUPTI")
    return {
        "device_activities": len(events),
        "device_active_us": sum(e.self_device_time_total for e in events),
    }


def _clock(
    case: Request,
    models: dict[str, nn.Module],
    prompts: list[Tensor],
    arms: Record,
    rounds: int,
    seed: int,
    comparisons: tuple[str, ...] = ("original", "prefix"),
) -> Record:
    rng: np.random.Generator = np.random.default_rng(seed)
    labels: list[str] = list(models)
    width: int = len(labels)
    order: list[list[str]] = []
    for name, model in models.items():
        arms[name]["wall_us"] = []
        arms[name]["submit_us"] = []
        for x in prompts:
            _generate(model, x, case.steps)
    torch.cuda.synchronize()
    for i in range(math.ceil(rounds / width) * width):
        if i % width == 0:
            rng.shuffle(labels)
        order.append(labels.copy())
        x: Tensor = prompts[i % len(prompts)]
        for label in labels:
            model = models[label]
            torch.cuda.synchronize()
            start: int = time.perf_counter_ns()
            output: Tensor = _generate(model, x, case.steps)
            submitted: int = time.perf_counter_ns()
            torch.cuda.synchronize()
            elapsed: float = (time.perf_counter_ns() - start) / 1000
            del output
            arms[label]["wall_us"].append(elapsed)
            arms[label]["submit_us"].append((submitted - start) / 1000)
        labels.append(labels.pop(0))
    blocks: int = len(order) // width
    draws: np.ndarray = rng.integers(blocks, size=(5000, blocks))
    for arm in arms.values():
        arm["us"] = median(arm["wall_us"])
        arm["tokens_per_second"] = case.batch * case.steps * 1e6 / arm["us"]
        for base in comparisons:
            # A zero-edit prefix can share the original's timing slot.
            reference: Record = arms[base] if base in arms else arms["original"]
            paired: Record = ratio(reference["wall_us"], arm["wall_us"], draws)
            arm[base] = {
                "ratio": paired["median"],
                "bootstrap_95": paired["ci95"],
                "wins": paired["wins"],
            }
    return {"seed": seed, "order": order}


def _trial(
    case: Request,
    projects: dict[str, Path],
    args: argparse.Namespace,
    held_out: bool = False,
) -> Record:
    seed: int = args.seed + 100_000 * held_out
    torch.manual_seed(seed)
    device: str = "cpu" if args.cpu else "cuda"
    prompts: list[Tensor] = _prompts(case, device)[int(held_out) :: 2]
    reference: nn.Module = fixtures.load(run.ASSETS, "stories")
    models: dict[str, nn.Module] = {}
    arms: Record = {}
    for label, project in projects.items():
        module: ModuleType = deploy._import(project, "model", "_autoregressive")
        # Ordinary parameters (with version counters), tied on the target
        # device, before any use of inference_mode or strict reload.
        with torch.device(device):
            model: nn.Module = module.Transformer(
                module.ModelArgs(**vars(reference.params))
            )
        models[label] = model.eval()
        arms[label] = {}
    with torch.inference_mode():
        for model in models.values():
            _generate(model, prompts[0], case.steps)
    for model in models.values():
        model.load_state_dict(reference.state_dict(), strict=True)
    gc.collect()
    trial: Record = {
        "seed": seed,
        "arms": arms,
        "prompts": [
            hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest() for x in prompts
        ],
    }
    with torch.inference_mode():
        if not args.cpu:
            for label, model in models.items():
                memory: Record = _memory(model, prompts[0], case.steps)
                arms[label].update(memory=memory, peak_bytes=memory["peak_bytes"])
            trial.update(_clock(case, models, prompts, arms, args.rounds, seed))
        parity: Record = _parity(models, prompts[1], case.steps, seed)
        for label, model in models.items():
            arms[label].update(
                parity=parity[label], dispatch_calls=deploy._dispatch_calls(model)
            )
            if not args.cpu and args.inventory and not held_out:
                arms[label]["inventory"] = _inventory(model, prompts[0], case.steps)
        if not held_out and case == Request(1, 32, args.steps):
            # At the first crop the pinned model restarts all rotary offsets;
            # this request straddles the reset, without changing its code.
            trial["rollover"] = _parity(
                models, _prompts(Request(1, 508, 8), device)[1], 8, seed + 1
            )
            trial["one_token"] = _parity(models, prompts[0], 1, seed + 2)
    return trial


def _feedback(
    source: Path, folder: Path, row: Record, machine: Record, session: SourceSession
) -> Record:
    observations: Record = {}
    for label, arm in row["calibration"]["arms"].items():
        observations[label] = {"us": arm["us"], "peak_bytes": arm["peak_bytes"]}
        if label != "original":
            # Preserve the measured program, including FFN and weight
            # choices that can change together with the cache policy.
            arm_source: Record = row["sources"][label]
            plan: Record = programs._read(
                Path(arm_source["patch"]).with_name("plan.json")
            )
            pins: dict[str, str] = {
                d["site"]: d["selected"] for d in plan["deployment"]["decisions"]
            }
            observations[label]["recipe"] = {**arm_source["recipe"], "choices": pins}
    profile: Record = {**machine, "programs": observations}
    programs._write(folder / "profile.json", profile)
    choices: Record = {}
    targets: Record = {
        "latency": {"objective": "latency"},
        "small": {"objective": "memory"},
        "same-peak": {"memory_budget": observations["original"]["peak_bytes"]},
    }
    for policy, query in targets.items():
        opts: Record = {**row["options"], **query}
        reissue: Record = _publish(source, folder / policy, opts, profile, session)
        winner: str = reissue["program"]["selected"]
        measured: Record = row["sources"][winner]
        if (
            reissue["tree"] != measured["tree"]
            or reissue["patch_sha256"] != measured["patch_sha256"]
        ):
            raise RuntimeError(f"{folder}/{policy}: re-export differs from {winner}")
        choices[policy] = {
            **reissue,
            "selected": winner,
            "query": query,
            "verified": True,
        }
    return choices


def _case(
    case: Request,
    folder: Path,
    args: argparse.Namespace,
    profile: Record,
    session: SourceSession,
) -> Record:
    source: Path = fixtures.source(run.ASSETS, "stories").parent
    opts: Record = case.options(args)
    row: Record = {"options": opts, **_sources(source, folder, opts, profile, session)}
    projects: dict[str, Path] = {
        k: Path(v["project"]) for k, v in row["sources"].items()
    }
    print(case.name, row["aliases"], flush=True)
    row["calibration"] = _trial(case, projects, args)
    programs._write(folder / "calibration.json", row)
    if not args.cpu:
        row["choices"] = _feedback(source, folder, row, profile, session)
        for choice in row["choices"].values():
            projects[choice["selected"]] = Path(choice["project"])
        print(
            case.name, {k: v["selected"] for k, v in row["choices"].items()}, flush=True
        )
        row["held_out"] = _trial(case, projects, args, True)
        for name, arm in row["held_out"]["arms"].items():
            print(
                f"  {name}: {arm['us'] / 1000:.2f} ms, {arm['peak_bytes'] / KIB:.1f} KiB; vs original {arm['original']['ratio']:.3f}x, vs prefix {arm['prefix']['ratio']:.3f}x",
                flush=True,
            )
    return row


def _pilot(folder: Path, args: argparse.Namespace, machine: Record) -> Record:
    # Measure the host term on a different shape. The denominator is the
    # launch count in this compiler's decoder cut, not CUPTI kernel events.
    case: Request = Request(1, 96, 16)
    opts: Record = case.options(args)
    source: Path = fixtures.source(run.ASSETS, "stories").parent
    models: dict[str, nn.Module] = {}
    session: SourceSession = SourceSession()
    for label, arm in (("prefix", "original"), ("graph", "graph_kv")):
        profile: Record = {
            **machine,
            "choices": {**machine.get("choices", {}), "decode_cache": arm},
        }
        # Price individual host submissions on the prefix arm. A replayed
        # forward would issue one graph launch for many modeled operators.
        pilot_options: Record = {**opts, "cuda_graphs": arm == "graph_kv"}
        program: Record = _publish(
            source, folder / label, pilot_options, profile, session
        )
        if program["cache"] != arm:
            raise RuntimeError(f"Pilot requested {arm}, selected {program['cache']}")
        model, candidate, _ = deploy._models(
            deploy.Workload("stories", 1, case.prompt), Path(program["project"]), "cuda"
        )
        candidate.load_state_dict(model.state_dict(), strict=True)
        models[label] = candidate
    deployment: Record = programs._read(folder / "prefix/plan.json")["deployment"]
    site: Record = next(
        s for s in deployment["decisions"] if s["rule"] == "decode_cache"
    )
    launches: int = site["alternatives"][0]["cost"]["launches"]
    x: Tensor = _prompts(case, "cuda")[0]
    submit: list[float] = []
    captures: list[float] = []
    start: int = 0

    # Local CPython monitoring events avoid instrumenting the many Python
    # calls made *within* capture. The actual competition runs without them.
    def begin(code: Any, offset: int) -> None:
        nonlocal start
        start = time.perf_counter_ns()

    def end(code: Any, offset: int, value: Any) -> None:
        captures.append((time.perf_counter_ns() - start) / 1000)

    monitor: Any = sys.monitoring
    tool: int = monitor.PROFILER_ID
    open_graph: Any = torch.cuda.CUDAGraph.capture_begin.__code__
    close_graph: Any = torch.cuda.CUDAGraph.capture_end.__code__
    with torch.inference_mode():
        for model in models.values():
            for _ in range(3):
                _generate(model, x, case.steps)
        monitor.use_tool_id(tool, "proofline-decode-pilot")
        try:
            monitor.register_callback(tool, monitor.events.PY_START, begin)
            monitor.register_callback(tool, monitor.events.PY_RETURN, end)
            monitor.set_local_events(tool, open_graph, monitor.events.PY_START)
            monitor.set_local_events(tool, close_graph, monitor.events.PY_RETURN)
            for _ in range(12):
                torch.cuda.synchronize()
                before: int = time.perf_counter_ns()
                _generate(models["prefix"], x, case.steps)
                submit.append((time.perf_counter_ns() - before) / 1000)
                torch.cuda.synchronize()
                _generate(models["graph"], x, case.steps)
            torch.cuda.synchronize()
        finally:
            monitor.set_local_events(tool, open_graph, 0)
            monitor.set_local_events(tool, close_graph, 0)
            monitor.register_callback(tool, monitor.events.PY_START, None)
            monitor.register_callback(tool, monitor.events.PY_RETURN, None)
            monitor.free_tool_id(tool)
    if not captures or not launches:
        raise RuntimeError("Pilot found no graph capture or launch price")
    calibrated: Record = {
        **machine,
        "host_launch_us": median(submit) / launches,
        "graph_capture_us": median(captures),
    }
    programs._write(
        folder / "report.json",
        {
            "options": opts,
            "submit_us": submit,
            "launches": launches,
            "captures_us": captures,
            "profile": calibrated,
        },
    )
    programs._write(folder / "profile.json", calibrated)
    print(
        f"Host per modeled launch: {calibrated['host_launch_us']:.2f} µs, graph capture: {calibrated['graph_capture_us']:.2f} µs",
        flush=True,
    )
    return calibrated


def _summary(report: Record, out: Path) -> None:
    env: Record = report["environment"]
    lines: list[str] = [
        "# Stories260K · complete autoregressive requests",
        "",
        f"{env.get('gpu', 'CPU')} · PyTorch {env['torch']} · FP32 · {report['backend']} · [raw report](report.json)",
        "",
        "Programs with identical patches share one arm. Prefix uses the optimized forward with full-prefix generation. The original model and all exports run the upstream greedy sampling loop. Seeded sampling uses temperature 0.8, top-k 32. Logit deltas compare steps with matching histories.",
        "",
    ]
    if not report["cpu"]:
        prices: Record = report["profile"]
        if "graph_capture_us" in prices and "host_launch_us" in prices:
            lines += [
                f"Host estimate {prices['host_launch_us']:.2f} µs per modeled launch · graph setup {prices['graph_capture_us']:,.2f} µs.",
                "",
            ]
        lines += [
            "## Selected on calibration, replayed on new requests",
            "",
            "Speed is relative to the original. The cap is the original post-load allocation delta observed during calibration. Reported speed and peak use the replay, including the newly published winners.",
            "",
            "| Shape | Original ms | Original KiB | Fastest · speed / KiB | Under cap · speed / KiB | Minimum · speed / KiB |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for key, row in report["cases"].items():
            arms: Record = row["held_out"]["arms"]
            original: Record = arms["original"]
            entries: list[str] = [
                key,
                f"{original['us'] / 1000:.2f}",
                f"{original['peak_bytes'] / KIB:,.1f}",
            ]
            for policy in ("latency", "same-peak", "small"):
                selected: str = row["choices"][policy]["selected"]
                arm: Record = arms[selected]
                entries.append(
                    f"[{selected}]({key}/{policy}/project/model.py) · {arm['original']['ratio']:.3f}× / {arm['peak_bytes'] / KIB:,.1f}"
                )
            lines.append("| " + " | ".join(entries) + " |")
        lines += [
            "",
            "## All candidate programs",
            "",
            "The allocator includes snapshots, cache and returned tokens above the post-reload baseline. Wall time includes prefill, all sampling, cache setup, decode, the Python loop and CUDA completion. Ratios compare programs in the same round. The table shows held-out prompts, with 95% intervals from resampled order blocks.",
            "",
            "| Shape · profile | Plan | Wall ms | Tokens/s | vs original | vs prefix [95%] | Peak KiB | Persistent KiB |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for key, row in report["cases"].items():
            for label, arm in row["held_out"]["arms"].items():
                base: Record = arm["prefix"]
                low, high = base["bootstrap_95"]
                path: str = (
                    f"[{label}]({key}/{label}/plan.json)"
                    if label != "original"
                    else label
                )
                lines.append(
                    f"| [{key}]({key}/profile.json) | {path} | {arm['us'] / 1000:.2f} | {arm['tokens_per_second']:,.1f} | {arm['original']['ratio']:.3f}× | {base['ratio']:.3f}× [{low:.3f}, {high:.3f}] | {arm['peak_bytes'] / KIB:,.1f} | {arm['memory']['persistent_bytes'] / KIB:,.1f} |"
                )
        lines += [
            "",
            "| Request | Cold auto | Fastest | Smallest | Fastest within original peak |",
            "|---|---|---|---|---|",
        ]
        for key, row in report["cases"].items():
            cells: list[str] = [key, row["aliases"].get("auto", "—")]
            for folder, choice in row["choices"].items():
                cells.append(
                    f"[{choice['selected']}]({key}/{folder}/plan.json) · [project]({key}/{folder}/project/) · [patch]({key}/{folder}/optimized.patch)"
                )
            lines.append("| " + " | ".join(cells) + " |")
        if report["inventory"]:
            lines += [
                "",
                "## Dispatch evidence",
                "",
                "Calibration prompts only. Median host time before final synchronization is from the uninstrumented clock. A separate CUDA activity trace sums kernel and copy durations; idle gaps are excluded, and concurrent activities may overlap.",
                "",
                "| Shape | Program | Host submit ms | CUDA activities | Sum of activity ms |",
                "|---|---|---:|---:|---:|",
            ]
            for key, row in report["cases"].items():
                for label, arm in row["calibration"]["arms"].items():
                    activity: Record = arm["inventory"]
                    lines.append(
                        f"| {key} | {label} | {median(arm['submit_us']) / 1000:.2f} | {activity['device_activities']:,} | {activity['device_active_us'] / 1000:.2f} |"
                    )
    lines += [
        "",
        "## Sequence agreement and observed work",
        "",
        "Widths come from a separate Python trace of the actual embedding calls. Captured GPU graph replays bypass the Python embedding module. This instrumentation stays outside timing and allocator measurements.",
        "",
        "| Shape | Program | Embedding calls | Graph replays | Cache KiB | Greedy | Sampled | Max logit error | Same RNG |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key, row in report["cases"].items():
        stage: Record = row.get("held_out", row["calibration"])
        for label, arm in stage["arms"].items():
            p: Record = arm["parity"]
            token_counts: list[str] = [
                f"{p[k]['matched']}/{p[k]['total']}" for k in ("greedy", "sampled")
            ]
            lines.append(
                f"| {key} | {label} | {len(p['embedding_widths'])} | {p['graph_replays']} | {p['cache'].get('storage_bytes', 0) / KIB:,.1f} | {token_counts[0]} | {token_counts[1]} | {p['max_abs']:.3g} | {p['rng_equal']} |"
            )
    lines += [
        "",
        "## Reproduce from the checkout",
        "",
        "~~~sh",
        'export PYTHONPATH="$PWD/.temp/community-deps:$PWD"',
        report["command"],
        "~~~",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="+", default=SHAPES, metavar="BxT")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1223)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--prefix-only",
        action="store_true",
        help="Compile a one-token plan and recompute the prefix for each requested token",
    )
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument(
        "--residency",
        type=Path,
        metavar="PROJECT",
        help="Measure retained allocator pools across calls to an existing CUDA export",
    )
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument(
        "--calibrate-host",
        action="store_true",
        help="Infer host submission and graph setup prices at B1 T96 (CPython 3.12+)",
    )
    parser.add_argument("--profile", type=Path, default=programs.PROFILE)
    parser.add_argument(
        "--backend", choices=("auto", "torch", "triton", "cuda"), default="auto"
    )
    parser.add_argument("--output", type=Path)
    args: argparse.Namespace = parser.parse_args()
    if args.rounds < 1 or args.steps < 1:
        parser.error("--rounds and --steps must be positive")
    if args.calibrate_host and (
        args.cpu or args.prefix_only or not hasattr(sys, "monitoring")
    ):
        parser.error("--calibrate-host uses CUDA graph generation on CPython 3.12+")
    run.configure()
    fixtures.prepare(run.ASSETS, ["stories"])
    out: Path = args.output or (ROOT / "cpu" if args.cpu else ROOT)
    out.mkdir(parents=True, exist_ok=True)
    if args.residency:
        if args.cpu or len(args.shapes) != 1 or args.requests < 1:
            parser.error(
                "--residency requires CUDA, one BxT shape and positive --requests"
            )
        b, t = map(int, args.shapes[0].lower().split("x"))
        _residency(args.residency, Request(b, t, args.steps), args.requests, out)
        return
    profile: Record = programs._read(args.profile)
    if args.calibrate_host:
        profile = _pilot(out / "pilot", args, profile)
    report: Record = {
        "cpu": args.cpu,
        "inventory": args.inventory,
        "command": shlex.join(
            [".venv/bin/python", "-m", "benchmarks.community.decode", *sys.argv[1:]]
        ),
        "backend": args.backend,
        "seed": args.seed,
        "rounds": 0 if args.cpu else args.rounds,
        "steps": args.steps,
        "environment": {
            "torch": str(torch.__version__),
            "python": sys.version,
            "proofline_native_sha256": run._digest(Path(proofline._native.__file__)),
        }
        if args.cpu
        else run._environment(),
        "upstream": fixtures.MODELS["stories"],
        "profile": profile,
        "cases": {},
    }
    if hasattr(os, "sched_getaffinity"):
        report["environment"]["host_affinity"] = sorted(os.sched_getaffinity(0))
    session: SourceSession = SourceSession()
    for shape in args.shapes:
        batch, prompt = map(int, shape.lower().split("x"))
        case: Request = Request(batch, prompt, args.steps)
        report["cases"][case.name] = _case(
            case, out / case.name, args, profile, session
        )
        programs._write(out / "report.json", report)
        _summary(report, out)
    print(out / "summary.md")


if __name__ == "__main__":
    main()
