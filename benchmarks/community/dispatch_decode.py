"""Time the published Stories260K artifacts at the request boundary.

Use --current for a fresh checkout, or restore the historical projects
for the archived studies. The benchmark uses the original generate method, not
a harness-side decoding loop. The one CUDA device is shared during preparation
and leased exclusively during the balanced, paired measurement window.

With the environment in docs/compare-decode.md, run the three commands in order:

    python -m benchmarks.community.dispatch_decode
    python -m benchmarks.community.dispatch_decode --allocators
    python -m benchmarks.community.dispatch_decode --replays

The first writes paired raw timings (rounds.json) and summaries (report.json).
It rounds the sample count up to a complete rotation of the successful arms.
Warmup may reuse compiler disk caches; the one-token request has its own path
and does not estimate first-token latency inside a 32-token request.
The second measures each arm in a fresh process, separating retained graph
pools and workspaces from per-request allocations. The third retains a real
request and measures its final 30 steps separately (replay.json), including
an isolated GPU event clock and a synchronized autoregressive tail clock.

Add --current to each command to use only the upstream checkpoint and
current exports under current/decode. Add --defaults instead to compare
against the archived multiversion baseline under default/decode. Both
publish input options, plans, projects, patches and first-token timings.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import os
import shlex
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from types import FrameType, FunctionType
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from proofline.source import SourceSession, compile_files

from . import compare_decode as duel
from . import decode, deploy, fixtures, programs, run
from .compare_decode_memory import _allocation
from .compare_metrics import Counts, counters, delta, gpu_phase, ratio
from .dispatch_control import fingerprint, stage_control

Record = dict[str, Any]
Models = dict[str, nn.Module]
CASE: decode.Request = decode.Request(8, 448, 32)
LENGTHS: tuple[int, ...] = (1, 16, CASE.steps)
MODES: tuple[str, ...] = ("multiversion", "static", "adaptive", "diagnostic")
OLD: Path = Path("build/live-demo")
DEMO: Path = Path("build/dispatch-demo")
OUTPUT: Path = Path("build/dispatch-bench/decode")
COMPILED: dict[str, duel.Route] = {
    "compile": duel.ROUTES["compile"],
    "reduce": duel.ROUTES["reduce"],
    "default_compile": duel.ROUTES["graph"],
}


def _publish_defaults(demo: Path | None, out: Path) -> dict[str, Path]:
    source: Path
    request: Record
    archive: Path | None = demo / "multiversion/stories" if demo else None
    if archive is None:
        fixtures.prepare(run.ASSETS, ("stories",))
        source = fixtures.source(run.ASSETS, "stories").parent
        request = CASE.options(argparse.Namespace(backend="auto", prefix_only=False))
    else:
        source = archive / "original"
        request = programs._read(archive / "request.json")
    # Omit optional keywords entirely to exercise exactly the public defaults.
    common: Record = {
        k: request[k]
        for k in ("inputs", "bindings", "stage", "entry", "semantics", "frozen")
    }
    projects: dict[str, Path] = dict.fromkeys(("eager", "compile", "reduce"), source)
    variants: dict[str, Record] = {"default": common}
    if archive is not None:
        projects["multiversion"] = archive / "optimized"
        variants["hardware"] = {**common, "profile": programs._read(programs.PROFILE)}
        variants["calibrated"] = request
    variants["graphs_off"] = {**common, "cuda_graphs": False}
    if archive is not None:
        variants["adaptive"] = {**common, "dispatch": "adaptive"}
    session: SourceSession = SourceSession()
    for label, options in variants.items():
        folder: Path = out / "exports" / label
        folder.mkdir(parents=True, exist_ok=True)
        project: Path = folder / "project"
        patch: Path = folder / "model.patch"
        programs._write(folder / "request.json", options)
        plan: Record = compile_files(
            source,
            root=source,
            project_root=source,
            session=session,
            emit_source=project,
            emit_patch=patch,
            **options,
        )
        programs._write(folder / "plan.json", plan)
        deploy._verify_patch(source, project, patch)
        projects[label] = project
    projects["default_compile"] = projects["default"]
    return projects


def _projects(demo: Path, old: Path, controls: Path) -> dict[str, Path]:
    source: Path = demo / "multiversion/stories/original"
    baseline: Path = old / "default" / CASE.name / "proofline/project"
    archive: Path = demo / "previous/stories/optimized"
    if fingerprint(baseline) != fingerprint(archive):
        raise ValueError(f"{archive}: different from the original default export")
    fixed: Path = stage_control(archive, controls / "stories-legacy-1stage")
    return {
        "eager": source,
        "compile": source,
        "reduce": source,
        "old_default": baseline,
        "previous": old / "generation" / CASE.name / "proofline/project",
        "stage1_control": fixed,
        **{mode: demo / mode / "stories/optimized" for mode in MODES},
    }


def _warm(
    model: nn.Module, name: str, prompt: Tensor, held: list[Tensor], repeats: int
) -> Record:
    # Each arm is already loaded. A warm request still creates its own KV
    # state, capture and output. Compiler disk caches may have been populated.
    torch.cuda.synchronize()
    gc.collect()
    loaded: int = torch.cuda.memory_allocated()
    counts: Counts = counters()
    warmup_ms: list[float] = []
    for index in range(repeats):
        start: int = time.perf_counter_ns()
        if not index and name in COMPILED:
            # model.compile() binds __call__ on the object used inside
            # generate. A wrapper's .generate may evade compilation entirely.
            duel._compile(model, COMPILED[name])
        output: Tensor = decode._generate(model, prompt, CASE.steps)
        torch.cuda.synchronize()
        warmup_ms.append((time.perf_counter_ns() - start) / 1e6)
        del output
    prepared: Counts = delta(counts)
    counts = counters()
    for x in held:
        for length in LENGTHS:
            decode._generate(model, x, length)
    torch.cuda.synchronize()
    memory: Record = decode._memory(model, held[0], CASE.steps)
    return {
        "warmup_ms": warmup_ms,
        "compile_counts": prepared,
        "held_warmup_counts": delta(counts),
        "memory": memory,
        "peak_increment_bytes": memory["request_bytes"],
        "peak_above_loaded_bytes": max(r["peak"] for r in memory["samples"]) - loaded,
        "warm_resident_delta_bytes": memory["samples"][-1]["end"] - loaded,
    }


def _clock(models: Models, prompts: list[Tensor], rounds: int, seed: int) -> Record:
    # The decode._clock timing boundary, with lengths interleaved as well
    # as implementations. Rotate a shuffled order through every position in
    # each complete block. Each arm sees both orders of the two long calls.
    rng: np.random.Generator = np.random.default_rng(seed)
    labels: list[str] = list(models)
    width: int = len(labels)
    blocks: int = (rounds + width - 1) // width
    samples: list[Record] = []
    for block in range(blocks):
        rng.shuffle(labels)
        for offset in range(width):
            prompt: int = len(samples) % len(prompts)
            x: Tensor = prompts[prompt]
            order: list[str] = labels[offset:] + labels[:offset]
            record: Record = {"prompt": prompt, "order": order, "arms": {}}
            for position, name in enumerate(order):
                model: nn.Module = models[name]
                # Alternate direction each block. Equalize length position
                # within each route without introducing a second GPU job.
                lengths: tuple[int, ...] = LENGTHS if block % 2 == 0 else LENGTHS[::-1]
                j: int = position % len(lengths)
                lengths = lengths[j:] + lengths[:j]
                calls: Record = {}
                for steps in lengths:
                    torch.cuda.synchronize()
                    start: int = time.perf_counter_ns()
                    tokens: Tensor = decode._generate(model, x, steps)
                    submitted: int = time.perf_counter_ns()
                    torch.cuda.synchronize()
                    stop: int = time.perf_counter_ns()
                    del tokens
                    calls[str(steps)] = {
                        "wall_us": (stop - start) / 1000,
                        "submit_us": (submitted - start) / 1000,
                    }
                record["arms"][name] = {"length_order": list(lengths), "calls": calls}
            samples.append(record)
        print(f"  complete balanced blocks {block + 1}/{blocks}", flush=True)
    return {"seed": seed, "rounds": len(samples), "blocks": blocks, "samples": samples}


def _summarize(clock: Record, arms: Record) -> None:
    blocks: int = clock["blocks"]
    rng: np.random.Generator = np.random.default_rng(clock["seed"])
    draws: np.ndarray = rng.integers(blocks, size=(5000, blocks))
    for steps in LENGTHS:
        values: dict[str, list[float]] = {
            k: [
                row["arms"][k]["calls"][str(steps)]["wall_us"]
                for row in clock["samples"]
            ]
            for k in arms
        }
        for name, result in arms.items():
            wall: list[float] = values[name]
            submit: list[float] = [
                row["arms"][name]["calls"][str(steps)]["submit_us"]
                for row in clock["samples"]
            ]
            us: float = median(wall)
            summary: Record = {
                "median_ms": us / 1000,
                "p95_ms": float(np.quantile(wall, 0.95)) / 1000,
                "submit_ms": median(submit) / 1000,
                "tokens_per_second": CASE.batch * steps * 1e6 / us,
                "speedup": {k: ratio(v, wall, draws) for k, v in values.items()},
            }
            result.setdefault("lengths", {})[str(steps)] = summary
            if steps == CASE.steps:
                result.update(summary)
    for name, result in arms.items():
        tail: list[float] = []
        for sample in clock["samples"]:
            times: Record = sample["arms"][name]["calls"]
            tail.append((times["32"]["wall_us"] - times["16"]["wall_us"]) / 16)
        resampled: np.ndarray = np.asarray(tail).reshape(blocks, -1)[draws]
        estimates: np.ndarray = np.median(resampled.reshape(len(draws), -1), axis=1)
        result["tail_step_us"] = median(tail)
        result["tail_step_ci95_us"] = np.quantile(estimates, [0.025, 0.975]).tolist()
        result["tail_nonpositive_pairs"] = sum(v <= 0 for v in tail)


class _FirstToken:
    """Observe the first append only in the author's own generation loop."""

    def __init__(self, model: nn.Module) -> None:
        body: FunctionType = inspect.unwrap(model.generate)
        # A private globals dict isolates the probe from forward, CUDA graph
        # capture, Dynamo guards and the ordinary, uninstrumented clock.
        self.namespace: Record = body.__globals__.copy()
        self.generate: FunctionType = FunctionType(
            body.__code__,
            self.namespace,
            body.__name__,
            body.__defaults__,
            body.__closure__,
        )
        self.ready: int = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(torch, name)

    def cat(self, *args: Any, **kwargs: Any) -> Tensor:
        result: Tensor = torch.cat(*args, **kwargs)
        if result.shape != (CASE.batch, CASE.prompt + 1):
            raise RuntimeError("The first append no longer produces the first token")
        self.namespace["torch"] = torch
        torch.cuda.synchronize()
        self.ready = time.perf_counter_ns()
        return result

    def measure(self, model: nn.Module, x: Tensor, expected: Tensor) -> Record:
        self.namespace["torch"] = self
        self.ready = 0
        torch.cuda.synchronize()
        start: int = time.perf_counter_ns()
        tokens: Tensor = self.generate(
            model, x, CASE.steps, temperature=0.0, top_k=None
        )
        torch.cuda.synchronize()
        end: int = time.perf_counter_ns()
        if not self.ready or not torch.equal(tokens, expected):
            raise RuntimeError(
                "First-token observation diverged from ordinary generation"
            )
        return {
            "prefill_ms": (self.ready - start) / 1e6,
            "post_ms": (end - self.ready) / 1e6,
        }


def _phases(models: Models, prompts: list[Tensor], arms: Record, seed: int) -> Record:
    labels: list[str] = list(models)
    probes: dict[str, _FirstToken] = {k: _FirstToken(v) for k, v in models.items()}
    expected: dict[str, list[Tensor]] = {
        k: [decode._generate(v, x, CASE.steps) for x in prompts]
        for k, v in models.items()
    }
    rng: np.random.Generator = np.random.default_rng(seed)
    samples: list[Record] = []
    for block in range(2):
        rng.shuffle(labels)
        for offset in range(len(labels)):
            prompt: int = (offset + block) % len(prompts)
            order: list[str] = labels[offset:] + labels[:offset]
            row: Record = {
                name: probes[name].measure(
                    models[name], prompts[prompt], expected[name][prompt]
                )
                for name in order
            }
            samples.append({"prompt": prompt, "order": order, "arms": row})
    for name, result in arms.items():
        result["phases"] = {
            metric: median(s["arms"][name][metric] for s in samples)
            for metric in ("prefill_ms", "post_ms")
        }
    return {"seed": seed, "rounds": len(samples), "samples": samples}


def study(args: argparse.Namespace) -> Record:
    out: Path = args.output
    out.mkdir(parents=True, exist_ok=True)
    projects: dict[str, Path] = (
        _publish_defaults(None if args.defaults == "current" else args.demo, out)
        if args.defaults
        else _projects(args.demo, args.old, args.controls)
    )
    with gpu_phase(timing=False):
        run.configure()
        torch.manual_seed(args.seed)
        reference: nn.Module = fixtures.load(run.ASSETS, "stories")
        prompts: list[Tensor] = decode._prompts(CASE, "cuda")
        held: list[Tensor] = prompts[1::2]
        hashes: list[str] = [duel._prompt_digest(x) for x in held]
        models: Models = {k: duel._module(p, reference) for k, p in projects.items()}
        env: Record = run._environment()
        env["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    arms: Record = {}
    report: Record = {
        "environment": env,
        "command": shlex.join(sys.orig_argv),
        "batch": CASE.batch,
        "prompt": CASE.prompt,
        "steps": CASE.steps,
        "held_prompts": hashes,
        "weights_sha256": run._digest(
            run.ASSETS / fixtures.MODELS["stories"]["weights"]["path"]
        ),
        "sources": {
            name: {"project": str(path), "sha256": fingerprint(path)}
            for name, path in projects.items()
        },
        "method": {
            "clock": "Synchronized GPU-resident greedy generate; one fresh request per sample",
            "tail": "Median paired (32-token minus 16-token request)/16; includes any capacity-dependent costs",
            "one": "One-token generate request; exported KV starts only for multi-token requests",
            "ci": "95% percentile bootstrap of 5000 resamples of complete balanced blocks",
            "memory": "Warm peak allocated bytes minus pre-request allocated bytes; excludes retained caches and weights",
            "old_default": "Unmodified archived packed FFN",
            "previous": "Archived working demo, original FFN",
            "stage1_control": "Archived packed FFN with only num_stages=1",
        },
        "arms": arms,
    }
    if args.defaults:
        for name, path in projects.items():
            origin: Record = report["sources"][name]
            origin["compile_mode"] = COMPILED[name].mode if name in COMPILED else None
            if path != projects["eager"]:
                origin["request"] = programs._read(path.parent / "request.json")
                origin["patch"] = str(path.parent / "model.patch")
                origin["plan"] = str(path.parent / "plan.json")
        for key in ("old_default", "previous", "stage1_control"):
            del report["method"][key]
        if "multiversion" in projects:
            report["method"]["multiversion"] = "Archived calibrated project, unchanged"
        report["method"].update(
            startup="First synchronized request on a loaded model in a shared preparation wave. JIT disk caches can be warm. Isolated first requests run in a fresh process for each route.",
            phases="Independent 32-token requests synchronized after the first token append. Prefill includes KV setup and first sampling. Post includes all 31 remaining draws, warmup and capture.",
        )
    with torch.inference_mode():
        with gpu_phase(timing=False):
            startup_model: nn.Module = (
                duel._module(projects["eager"], reference)
                if args.defaults
                else models["eager"]
            )
            for _ in range(2):
                decode._generate(startup_model, prompts[0], CASE.steps)
            del startup_model
        for name in list(models):
            with gpu_phase(timing=False):
                print("Preparing", name, flush=True)
                try:
                    arms[name] = _warm(
                        models[name], name, prompts[0], held, args.warmup
                    )
                except Exception as exc:
                    if name != "old_default" or type(exc).__name__ != "OutOfResources":
                        raise
                    report["old_default"] = {
                        "error": type(exc).__name__,
                        "detail": str(exc),
                    }
                    print(report["old_default"], flush=True)
                    del models[name]
                programs._write(out / "startup.json", report)
        print("Prepared all routes, acquiring exclusive lease.", flush=True)
        with gpu_phase(timing=True):
            for model in models.values():
                for x in held:
                    decode._generate(model, x, CASE.steps)
            torch.cuda.synchronize()
            before: Counts = counters()
            report["clock_start"] = time.time()
            clock: Record = _clock(models, held, args.rounds, args.seed + 100_000)
            report["clock_end"] = time.time()
            report["timed_counts"] = delta(before)
            programs._write(out / "rounds.json", clock)
            _summarize(clock, arms)
            report.update(
                rounds=clock["rounds"], blocks=clock["blocks"], raw="rounds.json"
            )
            programs._write(out / "report.json", report)
            for name, arm in arms.items():
                print(name, round(arm["median_ms"], 3), "ms", flush=True)
            print("Timed recompilation counters:", report["timed_counts"], flush=True)
            if args.defaults:
                phase_counts: Counts = counters()
                phases: Record = _phases(models, held, arms, args.seed + 200_000)
                phases["timed_counts"] = delta(phase_counts)
                programs._write(out / "phases.json", phases)
                report["phases"] = "phases.json"
                programs._write(out / "report.json", report)
        for name, model in models.items():
            with gpu_phase(timing=False):
                row: Record = arms[name]
                row["agreement"] = duel._parity(
                    model, models["eager"], held, CASE, args.seed, sample=True
                )
                row["dispatch"] = deploy._dispatch_calls(model)
                if args.defaults or name in COMPILED:
                    row["trace"] = duel._trace(model, held[0], CASE.steps)
                    if name in COMPILED and not row["trace"]["compiled_regions"]:
                        raise RuntimeError(f"No compiled region observed on {name}")
                if args.defaults:
                    # The one-draw request bypasses KV. Observe the ordinary
                    # forward decorator separately from nested decode replay.
                    row["one_trace"] = duel._trace(model, held[0], 1)
                if name not in COMPILED and name != "eager":
                    _, _, observations = decode._observe(model, held[0], CASE.steps)
                    row["execution"] = observations
                elif args.defaults:
                    row["execution"] = {"graph_replays": row["trace"]["graph_launches"]}
                print(name, row["agreement"]["greedy"]["matched"], flush=True)
                programs._write(out / "report.json", report)
    return report


def _allocator(out: Path, label: str) -> None:
    report: Record = programs._read(out / "report.json")
    source: Record = report["sources"][label]
    project: Path = Path(source["project"])
    if source["sha256"] != fingerprint(project):
        raise ValueError(f"{label}: measured project has changed")
    if report["weights_sha256"] != run._digest(
        run.ASSETS / fixtures.MODELS["stories"]["weights"]["path"]
    ):
        raise ValueError("Measured checkpoint has changed")
    with gpu_phase(timing=False):
        run.configure()
        reference: nn.Module = fixtures.load(run.ASSETS, "stories")
        model: nn.Module = duel._module(project, reference)
        prompts: list[Tensor] = decode._prompts(CASE, "cuda")[1::2]
        if [duel._prompt_digest(x) for x in prompts] != report["held_prompts"]:
            raise ValueError("Measured prompts have changed")
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        loaded: Record = _allocation()
        with torch.inference_mode():
            initial: Counts = counters()
            started: int = time.perf_counter_ns()
            if label in COMPILED:
                duel._compile(model, COMPILED[label])
            decode._generate(model, prompts[0], CASE.steps)
            torch.cuda.synchronize()
            first_ms: float = (time.perf_counter_ns() - started) / 1e6
            first_counts: Counts = delta(initial)
            for i in range(1, 6):
                decode._generate(model, prompts[i % len(prompts)], CASE.steps)
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            warm: Record = _allocation()
            before: Counts = counters()
            memory: Record = decode._memory(model, prompts[0], CASE.steps)
            hot: Counts = delta(before)
            after: Record = _allocation()
            tokens: Tensor = torch.cat(
                [decode._generate(model, x, CASE.steps).cpu() for x in prompts]
            )
            checksum: str = decode._generated_digest(tokens, CASE.prompt)
            greedy: Record = report["arms"][label]["agreement"]["greedy"]
            if checksum != greedy["generated_sha256"]:
                raise ValueError(f"{label}: output differs from the paired clock")
    peak: int = max(row["peak"] for row in memory["samples"])
    result: Record = {
        "loaded": loaded,
        "first_ms": first_ms,
        "first_counts": first_counts,
        "warm": warm,
        "after": after,
        "samples": memory["samples"],
        "warm_request_bytes": memory["request_bytes"],
        "peak_above_loaded_bytes": peak - loaded["allocated"],
        "resident_above_loaded_bytes": warm["allocated"] - loaded["allocated"],
        "hot_counts": hot,
        "greedy_sha256": checksum,
    }
    programs._write(out / f"allocator-{label}.json", result)


def _allocators(out: Path, workers: int) -> None:
    report: Record = programs._read(out / "report.json")

    def replay(label: str) -> tuple[str, Record]:
        cmd: list[str] = [
            sys.executable,
            "-m",
            "benchmarks.community.dispatch_decode",
            "--output",
            str(out),
            "--isolate",
            label,
        ]
        subprocess.run(cmd, check=True)
        return label, programs._read(out / f"allocator-{label}.json")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for label, allocation in pool.map(replay, report["arms"]):
            report["arms"][label]["isolated"] = allocation
            print(
                label,
                "isolated peak above load",
                allocation["peak_above_loaded_bytes"],
                flush=True,
            )
    report["method"]["isolated"] = (
        "One fresh process per arm; peak above loaded model includes retained workspaces. Private reserved pools reported separately."
    )
    programs._write(out / "report.json", report)


def _retained(model: nn.Module, prompt: Tensor) -> tuple[Any, Tensor]:
    # Keep the actual request alive past generate's return. No model hooks,
    # input substitutions, synthetic attention or alternate cache code.
    code: Any = inspect.unwrap(model.generate).__code__
    request: Any = None

    def profile(frame: FrameType, event: str, arg: Any) -> None:
        nonlocal request
        if frame.f_code is code and event == "return":
            request = frame.f_locals["_proofline_request"]

    prior: Any = sys.getprofile()
    try:
        sys.setprofile(profile)
        tokens: Tensor = decode._generate(model, prompt, CASE.steps)
    finally:
        sys.setprofile(prior)
    torch.cuda.synchronize()
    if request.graph is None or request.position != CASE.prompt + CASE.steps - 1:
        raise RuntimeError("The published request did not reach prepared replay")
    return request, tokens


def _rewind(request: Any) -> None:
    # First draw consumed the prompt. The second consumed token 448 as a
    # warmup. At draw 3 (zero-based output 450), every subsequent cache slot
    # is masked until replay overwrites it with the real next K and V.
    start: int = CASE.prompt + 1
    request.position = start
    request.cursor.fill_(start)
    request.bias[:, start:].fill_(float("-inf"))


def _tail(model: nn.Module, request: Any, tokens: Tensor) -> tuple[float, Tensor]:
    prefix: Tensor = tokens[:, : CASE.prompt + 2].contiguous()
    _rewind(request)
    torch.cuda.synchronize()
    start: int = time.perf_counter_ns()
    for _ in range(CASE.steps - 2):
        logits: Tensor = request.step(model, prefix)
        _, token = torch.topk(logits[:, -1, :], k=1, dim=-1)
        prefix = torch.cat((prefix, token), dim=1)
    torch.cuda.synchronize()
    elapsed: int = time.perf_counter_ns() - start
    return elapsed / (CASE.steps - 2) / 1000, prefix


Events = list[tuple[torch.cuda.Event, torch.cuda.Event]]


def _replay(
    request: Any, tokens: Tensor, marks: Events, verify: bool = False
) -> list[float]:
    predicted: list[Tensor] = []
    torch.cuda.synchronize()
    with torch.cuda.stream(request.stream):
        _rewind(request)
        for position, (begin, end) in enumerate(marks, CASE.prompt + 1):
            request.token.copy_(tokens[:, position : position + 1])
            begin.record()
            request.graph.replay()
            end.record()
            if verify:
                predicted.append(
                    torch.topk(request.logits[:, -1, :], k=1, dim=-1).indices
                )
    torch.cuda.synchronize()
    if verify:
        torch.testing.assert_close(
            torch.cat(predicted, dim=1), tokens[:, CASE.prompt + 2 :]
        )
    return [begin.elapsed_time(end) * 1000 for begin, end in marks]


def _inventory(request: Any, tokens: Tensor) -> Record:
    from torch.profiler import ProfilerActivity, profile

    with torch.cuda.stream(request.stream):
        _rewind(request)
        request.token.copy_(tokens[:, CASE.prompt + 1 : CASE.prompt + 2])
        torch.cuda.synchronize()
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
        ) as capture:
            request.graph.replay()
            torch.cuda.synchronize()
    # PyTorch's generated graph uses keep_graph=False. CUPTI exposes the
    # nodes of the executable directly, including grid and warp geometry.
    scratch: Path = Path(".temp")
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as root:
        path: Path = Path(root) / "decode-replay.json"
        capture.export_chrome_trace(str(path))
        trace: Record = programs._read(path)
    kernels: list[Record] = [
        e for e in trace["traceEvents"] if e.get("cat") == "kernel"
    ]
    generated: Record = {}
    for kernel in kernels:
        name: str = kernel["name"]
        if not name.startswith("_kernel_"):
            continue
        args: Record = kernel["args"]
        metadata: Record = {
            k: v
            for k, v in args.items()
            if k in ("grid", "block", "shared memory", "registers per thread")
        }
        shape: str = f"{name} {metadata.get('grid')} {metadata.get('block')}"
        entry: Record = generated.setdefault(
            shape, {"name": name, "count": 0, **metadata}
        )
        entry["count"] += 1
    return {
        "graph_launches": sum(
            e.get("name", "").startswith("cudaGraphLaunch")
            for e in trace["traceEvents"]
        ),
        "all_kernels": len(kernels),
        "generated": list(generated.values()),
    }


def _replays(out: Path, rounds: int, seed: int) -> None:
    study: Record = programs._read(out / "report.json")
    live: list[str] = [
        k
        for k, data in study["arms"].items()
        if k not in ("compile", "reduce")
        and data.get("execution", {}).get("graph_replays") == CASE.steps - 2
    ]
    if not live:
        raise RuntimeError("Expected complete paired-report observations")
    observations: Record = {
        "case": CASE.name,
        "steps_per_sample": CASE.steps - 2,
        "clock": "Rewind real request cursor and mask to the first replay. GPU events cover each graph only with actual generated input IDs staged beforehand; synchronized tail includes token transfer, sampling and concatenation. Both exclude prefill, warmup and capture.",
        "seed": seed,
        "arms": {k: {"graph_us": [], "tail_us": [], "event_us": []} for k in live},
        "order": [],
    }
    models: Models = {}
    requests: dict[str, Any] = {}
    with gpu_phase(timing=False):
        run.configure()
        ref: nn.Module = fixtures.load(run.ASSETS, "stories")
        prompt: Tensor = decode._prompts(CASE, "cuda")[1]
        if duel._prompt_digest(prompt) != study["held_prompts"][0]:
            raise ValueError("Measured prompt has changed")
        author: nn.Module = duel._module(
            Path(study["sources"]["eager"]["project"]), ref
        )
        for key in live:
            source: Record = study["sources"][key]
            root: Path = Path(source["project"])
            if fingerprint(root) != source["sha256"]:
                raise ValueError(f"{key}: deployed files have changed")
            models[key] = duel._module(root, ref)
            if key in COMPILED:
                duel._compile(models[key], COMPILED[key])
    with torch.inference_mode():
        with gpu_phase(timing=False):
            tokens: Tensor = decode._generate(author, prompt, CASE.steps)
            marks: Events = [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(CASE.steps - 2)
            ]
            for name, model in models.items():
                decode._generate(model, prompt, CASE.steps)
                state, generated = _retained(model, prompt)
                requests[name] = state
                torch.testing.assert_close(generated, tokens)
            # Validate after all captures (including Inductor) have run.
            # A later graph may have cleared process-wide BLAS workspaces.
            for name, model in models.items():
                state = requests[name]
                _replay(state, tokens, marks, verify=True)
                _, draws = _tail(model, state, tokens)
                torch.testing.assert_close(draws, tokens)
                observations["arms"][name]["verified_tail_tokens"] = int(
                    draws[:, CASE.prompt + 2 :].numel()
                )
        width: int = len(live)
        blocks: int = (rounds + width - 1) // width
        rng: np.random.Generator = np.random.default_rng(seed)
        with gpu_phase(timing=True):
            for name in live:
                _replay(requests[name], tokens, marks)
                _tail(models[name], requests[name], tokens)
            for block in range(blocks):
                rng.shuffle(live)
                for offset in range(width):
                    order: list[str] = live[offset:] + live[:offset]
                    observations["order"].append(order)
                    for i, key in enumerate(order):
                        row: Record = observations["arms"][key]
                        if (i + block) % 2:
                            events: list[float] = _replay(requests[key], tokens, marks)
                            elapsed, _ = _tail(models[key], requests[key], tokens)
                        else:
                            elapsed, _ = _tail(models[key], requests[key], tokens)
                            events = _replay(requests[key], tokens, marks)
                        row["event_us"].append(events)
                        row["graph_us"].append(sum(events) / len(events))
                        row["tail_us"].append(elapsed)
            for name in live:
                observations["arms"][name]["inventory"] = _inventory(
                    requests[name], tokens
                )
    samples: np.ndarray = rng.integers(blocks, size=(5000, blocks))
    for label, row in observations["arms"].items():
        for metric in ("graph_us", "tail_us"):
            row[metric + "_p50"] = median(row[metric])
            row[metric + "_speedup"] = {
                k: ratio(arm[metric], row[metric], samples)
                for k, arm in observations["arms"].items()
            }
        print(
            label,
            "graph us",
            round(row["graph_us_p50"], 2),
            "tail us",
            round(row["tail_us_p50"], 2),
            row["inventory"],
            flush=True,
        )
    programs._write(out / "replay.json", observations)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, default=DEMO)
    parser.add_argument("--old", type=Path, default=OLD)
    parser.add_argument("--controls", type=Path, default=OUTPUT.parent / "controls")
    parser.add_argument("--output", type=Path)
    mode: argparse._MutuallyExclusiveGroup = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--current",
        dest="defaults",
        action="store_const",
        const="current",
        help="Compare unprofiled defaults and graphs off with upstream Stories260K",
    )
    mode.add_argument(
        "--defaults",
        action="store_const",
        const="default",
        help="Compare current defaults with the archived multiversion project",
    )
    parser.add_argument("--rounds", type=int, default=72)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1224)
    parser.add_argument(
        "--allocators",
        action="store_true",
        help="Replay a completed paired run in one process per route",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--replays",
        action="store_true",
        help="Isolate the 30 real graph replays from a completed generation run",
    )
    parser.add_argument("--isolate", help=argparse.SUPPRESS)
    args: argparse.Namespace = parser.parse_args()
    if args.output is None:
        args.output = (
            OUTPUT.parent / args.defaults / "decode" if args.defaults else OUTPUT
        )
    if args.rounds <= 0 or args.warmup <= 0:
        parser.error("--rounds and --warmup must be positive")
    if args.isolate:
        _allocator(args.output, args.isolate)
    elif args.replays:
        _replays(args.output, args.rounds, args.seed)
    elif args.allocators:
        _allocators(args.output, args.workers)
    else:
        study(args)


if __name__ == "__main__":
    main()
