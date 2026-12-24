"""Directly compare four complete inference routes on the same CUDA inputs.

Use the environment in benchmarks/community/README.md. The first call of each
route gets its own fresh compiler cache. Timed calls interleave all four
routes. Use --mode reduce-overhead for compiled graph replay and --workers 2
to prepare shapes in parallel without overlapping their timed executions.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import multiprocessing
import os
import shlex
import subprocess
import sys
import tempfile
import time
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from functools import cache
from pathlib import Path
from statistics import geometric_mean, median
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch._inductor.utils import fresh_cache

import proofline._native
from proofline.source import Backend, SourceSession, compile_files

from . import deploy, fixtures, launches, measure, programs, run
from .compare_metrics import Counts, counters, delta, gpu_phase, ratio

Record = dict[str, Any]
Models = dict[str, nn.Module]
ROUTES: tuple[str, ...] = ("original", "proofline", "compile", "combined")
COMPILED: tuple[str, ...] = ("compile", "combined")
ROOT: Path = run.OUT / "compare" / "forward"
SCRATCH: Path = Path(".temp") / "compare-forward"


@cache
def _environment() -> Record:
    # CUDA contexts belong to the processes that actually execute models.
    return {
        **run._environment(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "compiler_threads": os.getenv("TORCHINDUCTOR_COMPILE_THREADS"),
    }


def _export(
    w: deploy.Workload, folder: Path, backend: Backend, profile: Record
) -> Record:
    # Separate analysis from publication and validation (which also runs Git
    # and copies the author's assets). Keep a fresh session per route and shape.
    session: SourceSession = SourceSession()
    start: int = time.perf_counter_ns()
    report: Record = compile_files(
        w.project,
        root=w.project,
        project_root=w.project,
        stage="optimize",
        session=session,
        entry=deploy.ENTRIES[w.key],
        semantics="numerical",
        backend=backend,
        profile=profile,
        frozen=True,
        inference=True,
        **w.arguments(),
    )
    plan_ms: float = (time.perf_counter_ns() - start) / 1e6
    artifact: Record = deploy._export(w, folder, backend, "", profile, session=session)
    actual: Record = programs._read(folder / "plan.json")
    assert report["deployment"]["decisions"] == actual["deployment"]["decisions"]
    return {
        **artifact,
        "backend": backend,
        "profile": profile,
        "plan_ms": plan_ms,
        "model_state": any(
            d.get("state_owner") == "model" for d in actual["deployment"]["decisions"]
        ),
    }


def _call(model: nn.Module, x: Tensor) -> float:
    start: int = time.perf_counter_ns()
    out: Tensor = model(x)
    torch.cuda.synchronize()
    elapsed: int = time.perf_counter_ns() - start
    del out
    return elapsed / 1e3


def _prime(model: nn.Module, x: Tensor) -> Record:
    # A cached tensor produced by a captured forward belongs to the graph
    # tree. Materialize frozen snapshots outside that tree after each load.
    torch.cuda.synchronize()
    before: int = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ms: float = _call(model, x) / 1e3
    return {
        "ms": ms,
        "retained_bytes": torch.cuda.memory_allocated() - before,
        "peak_bytes": torch.cuda.max_memory_allocated() - before,
    }


def _prepare(
    label: str, model: nn.Module, x: Tensor, arm: Record, mode: str
) -> nn.Module:
    # CUDA libraries are warm; each route has fresh disk caches, but an
    # already running interpreter. Include Dynamo wrapping in initial latency.
    with fresh_cache(dir=str(SCRATCH.resolve())):
        if arm.get("prime"):
            arm["snapshot_setup"] = _prime(model, x)
        start_counts: Counts = counters()
        torch.cuda.synchronize()
        started: int = time.perf_counter_ns()
        fn: nn.Module = (
            torch.compile(model, backend="inductor", mode=mode)
            if label in COMPILED
            else model
        )
        initial: Tensor = fn(x)
        torch.cuda.synchronize()
        first_ms: float = (time.perf_counter_ns() - started) / 1e6
        del initial
        # A request preparing model snapshots can have a different graph
        # from a second request reading them. Keep those costs visible.
        second_ms: float = _call(fn, x) / 1e3
        warmup_ms: list[float] = [first_ms, second_ms]
        for _ in range(3):
            warmup_ms.append(_call(fn, x) / 1e3)
        arm.update(
            first_ms=first_ms,
            second_ms=second_ms,
            warmup_ms=warmup_ms,
            compile_counts=delta(start_counts),
        )
        print(
            f"  {label} first {first_ms:.1f} ms, second {second_ms:.1f} ms", flush=True
        )
        return fn


def _stats(data: dict[str, list[float]], seed: int) -> Record:
    blocks: int = len(data["original"]) // len(ROUTES)
    draws: np.ndarray = np.random.default_rng(seed).integers(
        blocks, size=(5000, blocks)
    )
    return {
        label: {
            "us": median(samples),
            "samples_us": samples,
            "vs_eager": ratio(data["original"], samples, draws),
            "vs_compile": ratio(data["compile"], samples, draws),
        }
        for label, samples in data.items()
    }


def _wall(models: Models, inputs: list[Tensor], rounds: int, seed: int) -> Record:
    order: list[list[str]] = []
    rng: np.random.Generator = np.random.default_rng(seed)
    labels: list[str] = list(ROUTES)
    samples: dict[str, list[float]] = {label: [] for label in labels}
    torch.cuda.synchronize()
    start: Counts = counters()
    for i in range(rounds):
        if i % len(labels) == 0:
            rng.shuffle(labels)
        order.append(labels.copy())
        x: Tensor = inputs[i % len(inputs)]
        for label in labels:
            samples[label].append(_call(models[label], x))
        labels.append(labels.pop(0))
    return {
        "order": order,
        "compile_counts": delta(start),
        "arms": _stats(samples, seed),
    }


def _graphs(
    w: deploy.Workload,
    models: Models,
    inputs: list[Tensor],
    expected: Tensor,
    arms: Record,
    rounds: int,
    seed: int,
) -> Record:
    # Keep one graph *per route*, with identical static data and clocks.
    # Only the eager routes need a pre-staged Stories gather for capture.
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    with gpu_phase(timing=False):
        x: Tensor = inputs[0].clone()
        outputs: dict[str, Tensor] = {}
        start: Counts = counters()
        for label, model in models.items():
            if w.key == "stories" and label not in COMPILED:
                deploy._stage_index(model)
            graph, result = measure.capture(model, x, keep_graph=True)
            graphs[label], outputs[label] = graph, result
            checks: list[Tensor] = []
            for batch in inputs:
                x.copy_(batch)
                graph.replay()
                checks.append(result.clone())
            arms[label]["replay_accuracy"] = measure.agreement(
                expected, torch.cat(checks), w.key != "espcn"
            )
            arms[label]["inventory"] = launches.kernel_counts(graph)
    graph_arms: Record = {key: {} for key in ROUTES}
    with gpu_phase(timing=True):
        stats: Record = programs._clock(graphs, x, inputs, graph_arms, rounds, seed)
    return {
        **stats,
        "compile_counts": delta(start),
        "arms": _stats({k: a["samples_us"] for k, a in graph_arms.items()}, seed),
    }


def _profile(model: nn.Module, x: Tensor) -> Record:
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as capture:
        output: Tensor = model(x)
        torch.cuda.synchronize()
        del output
    events: list[Any] = capture.events()
    activity: list[Any] = [
        e for e in events if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    return {
        "graph_launches": sum(e.name.startswith("cudaGraphLaunch") for e in events),
        "compiled_regions": sum(
            e.name.startswith("Torch-Compiled Region") for e in events
        ),
        "device_activities": len(activity),
        "device_active_us": sum(e.self_device_time_total for e in activity),
    }


def _private_pool() -> Record:
    # Inductor may reuse a tree's pool for several top-level calls. A
    # per-route sum would charge the same pages more than once.
    segments: list[Record] = [
        s for s in torch.cuda.memory_snapshot() if tuple(s["segment_pool_id"]) != (0, 0)
    ]
    return {
        "pools": len({tuple(s["segment_pool_id"]) for s in segments}),
        "reserved_bytes": sum(s["total_size"] for s in segments),
        "active_bytes": sum(s["active_size"] for s in segments),
    }


def _case(
    w: deploy.Workload,
    folder: Path,
    profile: Record,
    rounds: int,
    seed: int,
    index: int,
    mode: str,
    cold_snapshots: bool,
) -> Record:
    print(w.name, flush=True)
    standalone: Record = _export(w, folder / "proofline", "auto", profile)
    combined: Record = _export(w, folder / "combined", "inductor", {})
    checkpoint: Path = (
        run.OUT / "cora-42.pt"
        if w.key == "cora"
        else run.ASSETS / "mnist/best.pt"
        if w.key == "mnist"
        else run.ASSETS / fixtures.MODELS[w.key]["weights"]["path"]
    )
    arms: Record = {label: {} for label in ROUTES}
    arms["proofline"]["export"] = standalone
    arms["combined"]["export"] = combined
    arms["combined"]["prime"] = (
        mode == "reduce-overhead" and combined["model_state"] and not cold_snapshots
    )
    order: list[str] = list(ROUTES)
    if index % 2:
        order.reverse()
    with gpu_phase(timing=False):
        run.configure()
        torch.compiler.reset()
        gc.collect()
        torch.cuda.empty_cache()
        original, proofline, inputs = deploy._models(
            w, Path(standalone["project"]), "cuda"
        )
        upstream, rewritten, _ = deploy._models(w, Path(combined["project"]), "cuda")
        native: Models = dict(
            zip(ROUTES, (original, proofline, upstream, rewritten), strict=True)
        )
        state: dict[str, Tensor] = {
            k: v.cpu() for k, v in original.state_dict().items()
        }
        row: Record = {
            "arms": arms,
            "environment": _environment(),
            "checkpoint_sha256": run._digest(checkpoint),
            "input_sha256": hashlib.sha256(
                torch.cat(inputs).cpu().numpy().tobytes()
            ).hexdigest(),
            "shape": list(inputs[0].shape),
            "batches": len(inputs),
            "parameters": sum(p.numel() for p in original.parameters()),
            "prepare_order": order,
            "pid": os.getpid(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
        }
        for model in native.values():
            model.load_state_dict(state, strict=True)
        with torch.inference_mode():
            expected: Tensor = torch.cat([original(batch) for batch in inputs])
    prepared: Models = {}
    for label in order:
        with gpu_phase(timing=False), torch.inference_mode():
            prepared[label] = _prepare(
                label, native[label], inputs[0], arms[label], mode
            )
    models: Models = {label: prepared[label] for label in ROUTES}
    with gpu_phase(timing=False):
        for model in native.values():
            model.load_state_dict(state, strict=True)
        gc.collect()
    with torch.inference_mode():
        for label, model in models.items():
            with gpu_phase(timing=False):
                start: Counts = counters()
                arm: Record = arms[label]
                if arm.get("prime"):
                    arm["snapshot_reload"] = _prime(native[label], inputs[0])
                arm["memory"] = deploy._allocation_arm(model, inputs[0])
                # Copy before subsequent invocations can reuse the output address.
                values: list[Tensor] = [
                    model(x).clone() if mode == "reduce-overhead" else model(x)
                    for x in inputs
                ]
                arm["accuracy"] = measure.agreement(
                    expected, torch.cat(values), w.key != "espcn"
                )
                del values
                arm["reload_counts"] = delta(start)
                for _ in range(12):
                    model(inputs[0])
                if mode == "reduce-overhead":
                    arm["warm"] = deploy._allocation_arm(model, inputs[0])
        if mode == "reduce-overhead":
            with gpu_phase(timing=False):
                row["graph_pool"] = _private_pool()
        with gpu_phase(timing=True):
            row["wall"] = _wall(models, inputs, rounds, seed)
            if mode == "reduce-overhead":
                for label, model in models.items():
                    arms[label]["profile"] = _profile(model, inputs[0])
        if mode == "default":
            row["graph"] = _graphs(w, models, inputs, expected, arms, rounds, seed + 1)
        for label, model in models.items():
            arms[label]["dispatch_calls"] = deploy._dispatch_calls(model)
    return row


def _worker(w: deploy.Workload, index: int, args: argparse.Namespace) -> Record:
    # Fresh process-local defaults also separate any graph-preparation
    # compilations that happen outside the per-arm fresh_cache contexts.
    with tempfile.TemporaryDirectory(dir=SCRATCH.resolve()) as temp:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(Path(temp) / "inductor")
        os.environ["TRITON_CACHE_DIR"] = str(Path(temp) / "triton")
        try:
            row: Record = _case(
                w,
                args.output / w.name,
                programs._read(programs.PROFILE),
                args.rounds,
                args.seed,
                index,
                args.mode,
                args.cold_snapshots,
            )
            programs._write(args.output / w.name / "measurement.json", row)
            return row
        finally:
            with gpu_phase(timing=False):
                torch.compiler.reset()
                gc.collect()
                torch.cuda.empty_cache()


def _rollup(rows: Record, clock: str) -> list[str]:
    lines: list[str] = [
        "",
        "Each shape has equal weight. Sensitivity checks exclude Cora, then also the controls for which both source patches are empty.",
        "",
        "| Route | Geomean vs eager | Geomean vs C | C comparison: faster / overlapping / slower¹ | vs C except Cora | vs C except Cora and controls |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in ROUTES[1:]:
        scores: Record = {name: row[clock]["arms"][label] for name, row in rows.items()}
        gain: float = geometric_mean(v["vs_eager"]["median"] for v in scores.values())
        ratios: Record = {name: v["vs_compile"] for name, v in scores.items()}
        relative: float = geometric_mean(v["median"] for v in ratios.values())
        other: Record = {
            name: v["median"] for name, v in ratios.items() if name != "cora-dense"
        }
        edits: list[float] = [
            ratio_
            for name, ratio_ in other.items()
            if any(
                rows[name]["arms"][k]["export"]["files"]
                for k in ("proofline", "combined")
            )
        ]
        effect: str = f"{geometric_mean(other.values()):.3f}×" if other else "—"
        edited: str = f"{geometric_mean(edits):.3f}×" if edits else "—"
        wins: int = sum(v["ci95"][0] > 1 for v in ratios.values())
        losses: int = sum(v["ci95"][1] < 1 for v in ratios.values())
        counts: str = (
            f"{wins} / {len(ratios) - wins - losses} / {losses}"
            if label != "compile"
            else "—"
        )
        lines.append(
            f"| {label} | {gain:.3f}× | {relative:.3f}× | {counts} | {effect} | {edited} |"
        )
    lines += [
        "",
        "¹ A paired interval above, crossing or below 1×. Empty source patches remain in the comparison.",
    ]
    return lines


def _lifecycle(rows: Record) -> list[str]:
    lines: list[str] = [
        "",
        "## Weight reload and compiler activity",
        "",
        (
            "The main peak is the maximum of calls 2–4 after reload. "
            "The breakdown below shows all four calls above the original post-reload baseline. "
            "This separates a transient compilation or snapshot build from the final repeated allocation. "
            "Dynamo counters cover full preparation, reload plus accuracy checks, timed wall calls, "
            "then graph setup and replay (including warm-up on a static input)."
        ),
        "",
        "| Case | P+C calls 1 / 2 / 3 / 4 (KiB) | New Dynamo graphs at each phase | Graph breaks | Predictions matching |",
        "|---|---:|---|---:|---:|",
    ]
    for name, row in rows.items():
        arms: Record = row["arms"]
        allocation: Record = arms["combined"]["memory"]
        baseline: int = allocation["preparation"]["baseline_bytes"]
        peaks: str = " / ".join(
            f"{(s['peak_bytes'] - baseline) / 1024:,.1f}"
            for s in (allocation["preparation"], *allocation["samples"])
        )
        events: list[list[Counts]] = [
            [arm[k] for arm in arms.values()]
            for k in ("compile_counts", "reload_counts")
        ] + [[row[k]["compile_counts"]] for k in ("wall", "graph")]
        graphs: str = " / ".join(
            str(sum(event.get("stats:unique_graphs", 0) for event in phase))
            for phase in events
        )
        breaks: int = sum(
            value
            for phase in events
            for event in phase
            for key, value in event.items()
            if key.startswith("graph_break:")
        )
        matched: int = 0
        total: int = 0
        for label in ROUTES[1:]:
            for clock in ("accuracy", "replay_accuracy"):
                check: Record = arms[label][clock]
                matched += check.get("top1_matches", 0)
                total += check.get("predictions", 0)
        parity: str = f"{matched:,} / {total:,}" if total else "image"
        lines.append(f"| {name} | {peaks} | {graphs} | {breaks} | {parity} |")
    return lines


def _replay_summary(rows: Record) -> list[str]:
    lines: list[str] = [
        "",
        "## Warm allocation and actual replay",
        "",
        (
            "Peak KiB above each fully warmed call's baseline (including returned result). "
            "Zero means replay used already allocated memory. "
            "Private graph pools can be shared by both compiled routes; reserved KiB is the "
            "process total for the shape. A separate profiler call counts actual cudaGraphLaunch events."
        ),
        "",
        "| Shape | Eager | P | C | P+C | P / C / P+C launches | Private KiB | Max abs | Top-1 matched |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for name, row in rows.items():
        arms: Record = row["arms"]
        peaks: str = " | ".join(
            f"{arms[k]['warm']['increment_bytes'] / 1024:,.1f}" for k in ROUTES
        )
        launches_seen: str = " / ".join(
            str(arms[k]["profile"]["graph_launches"]) for k in ROUTES[1:]
        )
        checks: list[Record] = [arms[k]["accuracy"] for k in ROUTES[1:]]
        error: float = max(r["max_abs"] for r in checks)
        matched: int = sum(r.get("top1_matches", 0) for r in checks)
        total: int = sum(r.get("predictions", 0) for r in checks)
        parity: str = f"{matched:,} / {total:,}" if total else "image"
        lines.append(
            f"| {name} | {peaks} | {launches_seen} | {row['graph_pool']['reserved_bytes'] / 1024:,.1f} | {error:.3g} | {parity} |"
        )
    lines += [
        "",
        "## Model state preparation",
        "",
        (
            "For P+C with model-owned state the eager model prepares snapshots after each weight load, "
            "outside the graph tree. These independent setup calls are additional to the "
            "compiled timings. The warm call allocation above excludes such resident data. "
            "P builds its native state lazily in the first execution. Deltas are net changes in "
            "the process allocator across the preparation call, not tensor payload sizes."
        ),
        "",
        "| Shape | P+C eager setup ms | P+C eager reload ms | P+C reload Δ KiB | P reload Δ KiB | C / P+C graphs on reload |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        arms = row["arms"]
        combined: Record = arms["combined"]
        setup: Record = combined.get("snapshot_setup", {})
        reload: Record = combined.get("snapshot_reload", {})
        setup_ms: str = f"{setup['ms']:.2f}" if setup else "—"
        reload_ms: str = f"{reload['ms']:.2f}" if reload else "—"
        resident: float = reload.get("retained_bytes", 0) / 1024
        prepared: float = arms["proofline"]["memory"]["persistent_bytes"] / 1024
        events: str = " / ".join(
            str(arms[k]["reload_counts"].get("stats:unique_graphs", 0))
            for k in COMPILED
        )
        lines.append(
            f"| {name} | {setup_ms} | {reload_ms} | {resident:,.1f} | {prepared:,.1f} | {events} |"
        )
    return lines


def _summary(report: Record, out: Path) -> None:
    env: Record = report["environment"]
    rows: Record = report["cases"]
    reduce: bool = report.get("mode") == "reduce-overhead"
    lines: list[str] = [
        "# Single forward · four inference routes",
        "",
        f"{env['gpu']} · PyTorch {env['torch']} · FP32 · {report['rounds']} rotated rounds per clock · [samples](report.json)",
        "",
        (
            "P = Proofline auto. C = torch.compile on the upstream model. P+C = "
            "Proofline's Inductor-oriented source export passed to torch.compile. "
            f"Inductor mode: {report.get('mode', 'default')}. Times are median µs, lower is better. Ratios divide C's time by each "
            "alternative in the same round. Above 1× favors the alternative. "
            "Intervals resample full blocks of four rotations."
        ),
    ]
    for key, title in (
        ("wall", "Synchronized call · wall time"),
        ("graph", "Common CUDA graph replay · device time"),
    ):
        if reduce and key == "graph":
            continue
        lines += [
            "",
            f"## {title}",
            "",
            "| Case | Eager | P | C | P+C | P vs C [95%] | P+C vs C [95%] |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, row in rows.items():
            timings: Record = row[key]["arms"]
            times: str = " | ".join(f"{timings[k]['us']:,.2f}" for k in ROUTES)
            paired: list[str] = []
            for label in ("proofline", "combined"):
                item: Record = timings[label]["vs_compile"]
                low, high = item["ci95"]
                paired.append(f"{item['median']:.3f}× [{low:.3f}, {high:.3f}]")
            lines.append(f"| {name} | {times} | {' | '.join(paired)} |")
        if rows:
            lines += _rollup(rows, key)
    if reduce:
        lines += _replay_summary(rows)
    else:
        lines += [
            "",
            "## Allocated peak after reload · KiB",
            "",
            "Includes persistent preparations and result. Excludes reservation and the separate CUDA replay captures. Counts list kernel nodes per replay in Eager / P / C / P+C order.",
            "",
            "| Case | Eager | P | C | P+C | Kernel nodes | Max abs across routes and clocks |",
            "|---|---:|---:|---:|---:|---|---:|",
        ]
        for name, row in rows.items():
            arms: Record = row["arms"]
            peaks: str = " | ".join(
                f"{arms[k]['memory']['inclusive_peak_bytes'] / 1024:,.1f}"
                for k in ROUTES
            )
            nodes: str = " / ".join(
                str(arms[k]["inventory"]["kernels"]) for k in ROUTES
            )
            error: float = max(
                arm[test]["max_abs"]
                for arm in arms.values()
                for test in ("accuracy", "replay_accuracy")
            )
            lines.append(f"| {name} | {peaks} | {nodes} | {error:.3g} |")
    lines += [
        "",
        "## Setup costs · milliseconds",
        "",
        (
            "Links open the actual exported patches. Plan = cold native analysis, excluding publication. "
            "First / second = a separate synchronized call each, including compiler wrapping on first call. "
            "Fresh compiler cache directories; CUDA libraries and process are shared. "
            "C / P+C graphs are unique Dynamo graphs compiled during preparation. "
            "Timed graphs = additional graphs compiled inside the wall clock."
        ),
        "",
        "| Case | P plan | P first / second | C first / second | P+C plan | P+C first / second | C / P+C graphs | Timed graphs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in rows.items():
        arms = row["arms"]
        cols: list[str] = []
        for label in ROUTES[1:]:
            arm: Record = arms[label]
            if label != "compile":
                cols.append(
                    f"[{arm['export']['plan_ms']:.2f}]({name}/{label}/optimized.patch)"
                )
            cols.append(f"{arm['first_ms']:,.2f} / {arm['second_ms']:,.2f}")
        graphs: str = " / ".join(
            str(arms[k]["compile_counts"].get("stats:unique_graphs", 0))
            for k in COMPILED
        )
        timed: int = row["wall"]["compile_counts"].get("stats:unique_graphs", 0)
        lines.append(f"| {name} | {' | '.join(cols)} | {graphs} | {timed} |")
    if not reduce:
        lines += _lifecycle(rows)
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=run.MODELS, default=run.MODELS)
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--seed", type=int, default=1223)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--cold-snapshots",
        action="store_true",
        help="Reproduce lazy graph-created state instead of preparing model snapshots eagerly",
    )
    parser.add_argument(
        "--mode", choices=("default", "reduce-overhead"), default="default"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args: argparse.Namespace = parser.parse_args()
    if args.rounds < 4 or args.rounds % 4:
        parser.error("--rounds must be a positive multiple of four")
    if args.workers < 1:
        parser.error("--workers must be positive")
    out: Path = args.output or (
        ROOT if args.mode == "default" else ROOT.with_name("forward-reduce")
    )
    args.output = out
    path: Path = out / "report.json"
    if args.summary_only:
        _summary(programs._read(path), out)
        return
    out.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    workloads: list[deploy.Workload] = list(deploy._workloads(args.models))
    report: Record = {
        "command": shlex.join(
            [
                sys.executable,
                "-m",
                "benchmarks.community.compare_forward",
                *sys.argv[1:],
            ]
        ),
        "version": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "mode": args.mode,
        "cold_snapshots": args.cold_snapshots,
        "workers": args.workers,
        "seed": args.seed,
        "rounds": args.rounds,
        "cases": {},
    }
    if args.resume and path.is_file():
        prior: Record = programs._read(path)
        if (
            prior.get("mode", "default") != args.mode
            or prior.get("cold_snapshots", False) != args.cold_snapshots
            or any(prior[k] != report[k] for k in ("rounds", "seed"))
            or prior["environment"]["proofline_native_sha256"]
            != run._digest(Path(proofline._native.__file__))
        ):
            parser.error(
                "Use a new output directory when changing the native compiler, rounds or seed"
            )
        report["cases"] = prior["cases"]
        report["environment"] = prior["environment"]

    def save(w: deploy.Workload, row: Record) -> None:
        report.setdefault("environment", row["environment"])
        report["cases"][w.name] = row
        report["cases"] = {
            item.name: report["cases"][item.name]
            for item in workloads
            if item.name in report["cases"]
        }
        programs._write(path, report)
        _summary(report, out)
        for key in ("wall", "graph"):
            if key not in row:
                continue
            timing: Record = row[key]["arms"]
            print(
                w.name,
                key,
                " / ".join(f"{timing[k]['us']:.2f}" for k in ROUTES),
                "µs",
                flush=True,
            )

    pending: list[tuple[int, deploy.Workload]] = [
        (index, w) for index, w in enumerate(workloads) if w.name not in report["cases"]
    ]
    if args.workers == 1:
        for index, w in pending:
            save(w, _worker(w, index, args))
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            jobs: dict[Future[Record], deploy.Workload] = {
                pool.submit(_worker, w, index, args): w for index, w in pending
            }
            for job in as_completed(jobs):
                save(jobs[job], job.result())
    print(out / "summary.md")


if __name__ == "__main__":
    main()
