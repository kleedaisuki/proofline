"""Interleave full, unmodified Stories260K generation calls across compiler routes.

Run as python -m benchmarks.community.compare_decode. Source planning, first
call overhead, stable request latency and allocator peaks have separate clocks.
The optional whole-request compiler routes trace the sampling loop as well.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import multiprocessing
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import Tensor, nn
from torch._inductor.utils import fresh_cache

from proofline.source import Backend, SourceSession, compile_files

from . import decode, deploy, fixtures, programs, run
from .compare_metrics import Counts, counters, delta, gpu_phase

Record = dict[str, Any]
ROOT: Path = run.OUT / "compare" / "decode"
SCRATCH: Path = Path(".temp") / "compare-decode"
DEFAULT: tuple[str, ...] = ("eager", "proofline", "compile", "reduce", "combined")
CASES: tuple[str, ...] = (
    "1x448x32",
    "8x448x32",
    "32x448x32",
    "1x128x2",
    "1x32x32",
    "1x128x32",
)


@dataclass(frozen=True)
class Route:
    description: str
    export: Backend | None = None
    mode: str | None = None
    whole: bool = False
    cache: str | None = None


ROUTES: dict[str, Route] = {
    "eager": Route("Author, eager"),
    "proofline": Route("Proofline auto", "auto"),
    "compile": Route("Author, model.compile()", mode="default"),
    "reduce": Route("Author, model.compile(reduce-overhead)", mode="reduce-overhead"),
    "combined": Route(
        "Proofline Inductor export + model.compile()", "inductor", "default"
    ),
    "generate": Route("Author, torch.compile(generate)", mode="default", whole=True),
    "generate_reduce": Route(
        "Author, torch.compile(generate, reduce-overhead)",
        mode="reduce-overhead",
        whole=True,
    ),
    "compact": Route(
        "Proofline compact KV + model.compile()",
        "inductor",
        "default",
        cache="compact_kv",
    ),
    "previous": Route("Archived compact KV + model.compile()", mode="default"),
    "graph": Route("Proofline auto + model.compile()", "auto", "default"),
    "prefix": Route("Proofline auto, recompute prefix", "auto", cache="original"),
}


def _export(
    case: decode.Request, route: Route, root: Path, folder: Path, machine: Record
) -> Record:
    if route.export is None:
        return {"project": str(root), "cache": "original", "plan_ms": 0.0}
    opts: Record = case.options(
        argparse.Namespace(backend=route.export, prefix_only=False)
    )
    profile: Record = dict(machine)
    if route.cache is not None:
        profile["choices"] = {**machine.get("choices", {}), "decode_cache": route.cache}
    session: SourceSession = SourceSession()
    start: int = time.perf_counter_ns()
    report: Record = compile_files(
        root, root=root, project_root=root, session=session, profile=profile, **opts
    )
    ms: float = (time.perf_counter_ns() - start) / 1e6
    artifact: Record = decode._publish(root, folder, opts, profile, session)
    selected: Record = programs._read(folder / "plan.json")["deployment"]
    if selected["decisions"] != report["deployment"]["decisions"]:
        raise RuntimeError(f"{folder}: publication changed selected implementations")
    return {
        **artifact,
        "plan_ms": ms,
        "options": opts,
        "modeled_memory": selected["memory"],
    }


def _archived_compact(directory: Path, case: decode.Request, source: Path) -> Record:
    """Recompile the actual prior publication, never an edited approximation."""
    location: Path = directory / case.name
    metadata: Record = programs._read(location / "report.json")
    saved: Record = metadata["arms"]["compact"]["export"]
    project: Path = location / "compact" / "project"
    patch: Path = project.with_name("optimized.patch")
    if saved["cache"] != "compact_kv" or saved["tree"] != programs._tree(project):
        raise ValueError(f"{project}: archived compact program changed")
    if saved["patch_sha256"] != run._digest(patch):
        raise ValueError(f"{patch}: archived patch changed")
    deploy._verify_patch(source, project, patch)
    return {
        **saved,
        "project": str(project),
        "patch": str(patch),
        "archived_plan_ms": saved["plan_ms"],
        "plan_ms": None,
    }


def _module(path: Path, reference: nn.Module) -> nn.Module:
    module: ModuleType = deploy._import(path, "model", "_decode_comparison")
    with torch.device("cuda"):
        model: nn.Module = module.Transformer(
            module.ModelArgs(**vars(reference.params))
        )
    model.load_state_dict(reference.state_dict(), strict=True)
    return model.eval()


def _compile(model: nn.Module, route: Route) -> None:
    if route.mode:
        if route.whole:
            # The complete comparison already runs under inference_mode.
            # Trace the identical author function inside that context.
            # In 2.11 a second nested decorator can make AOTAutograd
            # lose the storage identity of the sliced rotary buffers.
            generate: Any = inspect.unwrap(model.generate).__get__(model, type(model))
            model.generate = torch.compile(
                generate, backend="inductor", mode=route.mode
            )
        else:
            # Wrapping the model then reading .generate on the wrapper
            # binds back to the original instance. Compile __call__ in place
            # so the author's self(idx_cond) hits the compiled forward.
            model.compile(backend="inductor", mode=route.mode)


def _prepare(
    model: nn.Module, x: Tensor, steps: int, route: Route, warmup: int
) -> Record:
    # Each route gets fresh compiler caches after CUDA library startup.
    # This is a new shape in a running process, not interpreter startup.
    torch.cuda.synchronize()
    gc.collect()
    baseline: int = torch.cuda.memory_allocated()
    reserved: int = torch.cuda.memory_reserved()
    before: Counts = counters()
    calls: list[float] = []
    with fresh_cache(dir=str(SCRATCH.resolve())):
        for i in range(warmup):
            torch.cuda.synchronize()
            start: int = time.perf_counter_ns()
            if i == 0:
                _compile(model, route)
            y: Tensor = decode._generate(model, x, steps)
            torch.cuda.synchronize()
            calls.append((time.perf_counter_ns() - start) / 1e6)
            del y
            if i < 2:
                print(f"    call {i + 1}: {calls[-1]:,.2f} ms", flush=True)
        memory: Record = decode._memory(model, x, steps)
    counts: Counts = delta(before)
    memory["process_peak_shift_bytes"] = (
        max(s["peak"] for s in memory["samples"]) - baseline
    )
    memory["process_live_shift_bytes"] = memory["samples"][-1]["end"] - baseline
    memory["reserved_delta_bytes"] = torch.cuda.memory_reserved() - reserved
    return {
        "first_ms": calls[0],
        "warmup_ms": calls,
        "compile_counts": counts,
        "memory": memory,
    }


def _trace(
    model: nn.Module, x: Tensor, steps: int, timeline: Path | None = None
) -> Record:
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as capture:
        decode._generate(model, x, steps)
        torch.cuda.synchronize()
    if timeline is not None:
        capture.export_chrome_trace(str(timeline))
    events: list[Any] = capture.events()
    device: list[Any] = [
        e for e in events if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    return {
        "compiled_regions": sum(
            e.name.startswith("Torch-Compiled Region") for e in events
        ),
        "graph_launches": sum(e.name.startswith("cudaGraphLaunch") for e in events),
        "device_activities": len(device),
        "device_active_us": sum(e.self_device_time_total for e in device),
    }


def _prompt_digest(x: Tensor) -> str:
    return hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()


def _parity(
    model: nn.Module,
    reference: nn.Module,
    prompts: list[Tensor],
    case: decode.Request,
    seed: int,
    sample: bool,
) -> Record:
    checks: Record = {}
    for kind in ("greedy", "sampled") if sample else ("greedy",):
        observed: list[Tensor] = []
        expected: list[Tensor] = []
        rng: list[bool] = []
        for i, x in enumerate(prompts):
            torch.manual_seed(seed + i)
            expected.append(
                decode._generate(reference, x, case.steps, kind == "sampled").cpu()
            )
            state: Tensor = torch.cuda.get_rng_state()
            torch.manual_seed(seed + i)
            observed.append(
                decode._generate(model, x, case.steps, kind == "sampled").cpu()
            )
            rng.append(torch.equal(state, torch.cuda.get_rng_state()))
        checks[kind] = {
            **decode._agreement(torch.cat(expected), torch.cat(observed), case.prompt),
            "rng_equal": all(rng),
        }
    return checks


def _case(
    case: decode.Request,
    args: argparse.Namespace,
    folder: Path,
    machine: Record,
    index: int,
) -> Record:
    run.configure()
    started: float = time.time()
    with gpu_phase(timing=False):
        torch.compiler.reset()
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(args.seed)
    source: Path = fixtures.source(run.ASSETS, "stories").parent
    arms: Record = {}
    for name in args.routes:
        artifact: Record = (
            _archived_compact(args.baseline_compact, case, source)
            if name == "previous"
            else _export(case, ROUTES[name], source, folder / name, machine)
        )
        arms[name] = {"export": artifact}
    models: dict[str, nn.Module] = {}
    reference: nn.Module = fixtures.load(run.ASSETS, "stories")
    with gpu_phase(timing=False):
        # Keep ties and ordinary version counters on all imported instances.
        for name, arm in arms.items():
            models[name] = _module(Path(arm["export"]["project"]), reference)
        ref: nn.Module = _module(source, reference)
        prompts: list[Tensor] = decode._prompts(case, "cuda")
        input_ids: list[str] = [_prompt_digest(x) for x in prompts]
    row: Record = {
        "arms": arms,
        "batch": case.batch,
        "workers": args.workers,
        "started": started,
        "compile_threads": os.environ.get("TORCHINDUCTOR_COMPILE_THREADS"),
        "prompt": case.prompt,
        "steps": case.steps,
        "prompts": input_ids,
        "weights": run._digest(
            run.ASSETS / fixtures.MODELS["stories"]["weights"]["path"]
        ),
    }
    folder.mkdir(exist_ok=True, parents=True)
    with torch.inference_mode():
        # Prime CUDA libraries on the author model. The optimizer saw the
        # independent pilot, not these prompts or this run's timing results.
        with gpu_phase(timing=False):
            for _ in range(2):
                decode._generate(ref, prompts[0], case.steps)
        order: list[str] = list(args.routes)
        if index % 2:
            order.reverse()
        row["preparation_order"] = order
        for name in order:
            print(f"{case.name}: {name} ({arms[name]['export']['cache']})", flush=True)
            arm = arms[name]
            with gpu_phase(timing=False):
                arm.update(
                    _prepare(
                        models[name], prompts[0], case.steps, ROUTES[name], args.warmup
                    )
                )
            programs._write(folder / "startup.json", row)
        torch.cuda.synchronize()
        # The previous generation study uses odd story IDs for held-out
        # requests and rotates the execution order within complete blocks.
        held: list[Tensor] = prompts[1::2]
        with gpu_phase(timing=True):
            row["clock_start"] = time.time()
            for name, model in models.items():
                previous: Counts = counters()
                for x in held:
                    decode._generate(model, x, case.steps)
                arms[name]["held_warmup_counts"] = delta(previous)
            torch.cuda.synchronize()
            begin: Counts = counters()
            row.update(
                decode._clock(
                    case,
                    models,
                    held,
                    arms,
                    args.rounds,
                    args.seed + 100_000,
                    tuple(models),
                )
            )
            row["timed_counts"] = delta(begin)
            row["clock_end"] = time.time()
            # Keep the short instrumented replays together, outside the
            # latency distribution. Rejoining the queue once per trace
            # can strand a ready worker behind a whole-loop compilation.
            for name, model in models.items():
                arms[name]["trace"] = _trace(model, held[0], case.steps)
        print(
            case.name,
            {k: round(a["us"] / 1e3, 3) for k, a in arms.items()},
            "ms; hot changes",
            row["timed_counts"],
            flush=True,
        )
        for name, model in models.items():
            arm = arms[name]
            arm["dispatch"] = deploy._dispatch_calls(model)
            with gpu_phase(timing=False):
                arm["agreement"] = _parity(
                    model, ref, held, case, args.seed + 100_000, not ROUTES[name].whole
                )
            if ROUTES[name].mode and not arm["trace"]["compiled_regions"]:
                print(
                    f"  {name}: no compiled regions observed; inspect counters",
                    flush=True,
                )
            print(
                f"  {name}: {arm['trace']} greedy {arm['agreement']['greedy']['matched']}/{arm['agreement']['greedy']['total']}",
                flush=True,
            )
            programs._write(folder / "report.json", row)
    return row


def _summary(report: Record, out: Path) -> None:
    env: Record = report["environment"]
    labels: list[str] = report["routes"]
    lines: list[str] = [
        "# Stories260K · compiler comparison",
        "",
        f"{env['gpu']} · PyTorch {env['torch']} · FP32 · [raw observations](report.json)",
        "",
        (
            "Synchronized milliseconds per complete greedy request, including sampling, "
            "allocation, capture and completion. Medians use the same held-out prompts in each rotation."
        ),
        "",
        *(f"- **{label}**: {ROUTES[label].description}" for label in labels),
        "",
        "| Batch × prompt + new | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(labels),
    ]
    for key, row in report["cases"].items():
        times: str = " | ".join(
            f"{row['arms'][label]['us'] / 1000:.3f}" for label in labels
        )
        lines.append(f"| [{key}]({key}/report.json) | {times} |")
    lines += [
        "",
        "## Pairing, startup and allocation",
        "",
        (
            "Ratios above one favor Proofline. Intervals resample complete order rotations. "
            "First request includes compilation with fresh caches on an initialized CUDA runtime; "
            "compiler preparation may overlap other jobs. Only complete paired clocks are exclusive. "
            "Plan time is a separate, fresh static query. Step KiB is the extra live allocation "
            "during a warm request, including the result. Preallocated graph storage and prepared "
            "weights have a separate lifetime; process-wide startup shifts include changes to "
            "other cuBLAS workspaces and are excluded from this table."
        ),
        "",
        "| Workload | Route | Proofline vs route [95%] | Plan ms | First ms | Step KiB | Compiled regions | Graph launches | Greedy matches | Seeded matches |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, row in report["cases"].items():
        for label in labels:
            arm: Record = row["arms"][label]
            comparison: Record = row["arms"]["proofline"][label]
            lo, hi = comparison["bootstrap_95"]
            greedy: Record = arm["agreement"]["greedy"]
            top: Record | None = arm["agreement"].get("sampled")
            sampled: str = f"{top['matched']}/{top['total']}" if top else "—"
            export: Record = arm["export"]
            title: str = label
            if "patch" in export:
                title = f"[{label}]({os.path.relpath(export['patch'], out)})"
            plan: str = (
                f"{export['plan_ms']:.2f}"
                if export["plan_ms"] is not None
                else "archived"
            )
            lines.append(
                f"| {key} | {title} | {comparison['ratio']:.3f}× [{lo:.3f}, {hi:.3f}] "
                f"| {plan} | {arm['first_ms']:,.2f} "
                f"| {arm['memory']['request_bytes'] / 1024:,.1f} "
                f"| {arm['trace']['compiled_regions']} | {arm['trace']['graph_launches']} "
                f"| {greedy['matched']}/{greedy['total']} | {sampled} |"
            )
    lines += [
        "",
        "## Compilation and execution",
        "",
        (
            "Setup graphs and breaks count Dynamo activity before timing. "
            "Compiled regions above are actual profiler events in one warm request. "
            "A stable clock can still contain many small compiled regions."
        ),
        "",
        "| Request | Route | Setup graphs | Setup breaks | Second call ms | New graphs inside clock | CUDA activities |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, row in report["cases"].items():
        for label in labels:
            arm = row["arms"][label]
            counts: Counts = arm["compile_counts"]
            breaks: int = sum(
                v for k, v in counts.items() if k.startswith("graph_break:")
            )
            warm: list[float] = arm["warmup_ms"]
            second: str = f"{warm[1]:,.2f}" if len(warm) > 1 else "—"
            activities: str = f"{arm['trace']['device_activities']:,}"
            replay: Path = out / key / f"{label}.trace.json.gz"
            if replay.is_file():
                activities += f" · [replay]({key}/{replay.name})"
            lines.append(
                f"| {key} | {label} | {counts.get('stats:unique_graphs', 0)} | {breaks} "
                f"| {second} | {row['timed_counts'].get('stats:unique_graphs', 0)} "
                f"| {activities} |"
            )
    if (out / "allocator.md").is_file():
        lines += [
            "",
            "[Allocation and graph reservation in separate processes](allocator.md)",
        ]
    lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=CASES, metavar="BxTxN")
    parser.add_argument("--routes", nargs="+", choices=ROUTES, default=DEFAULT)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Prepare several request shapes concurrently; timed blocks are exclusive",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1223)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--profile", type=Path)
    parser.add_argument(
        "--baseline-compact",
        type=Path,
        help="Prior comparison directory containing the compact arm for the previous route",
    )
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue a saved run at the next incomplete shape",
    )
    args: argparse.Namespace = parser.parse_args()
    out: Path = args.output
    if args.summary_only:
        _summary(programs._read(out / "report.json"), out)
        return
    if "proofline" not in args.routes or len(set(args.routes)) != len(args.routes):
        parser.error("Choose distinct routes including proofline")
    if "previous" in args.routes:
        if not args.baseline_compact:
            parser.error("The previous route needs --baseline-compact")
        if out.resolve() == args.baseline_compact.resolve():
            parser.error("Use a separate output directory to keep the archived program")
    if args.workers < 1:
        parser.error("Workers must be positive")
    if args.rounds < 1 or args.warmup < 1:
        parser.error("Rounds and warmup must be positive")
    run.configure()
    fixtures.prepare(run.ASSETS, ["stories"])
    out.mkdir(exist_ok=True, parents=True)
    SCRATCH.mkdir(exist_ok=True, parents=True)
    previous: Record | None = (
        programs._read(out / "report.json")
        if args.resume and (out / "report.json").is_file()
        else None
    )
    machine: Record
    if args.profile:
        machine = programs._read(args.profile)
    elif previous is not None:
        machine = previous["profile"]
    else:
        with gpu_phase(timing=True):
            machine = decode._pilot(
                out / "pilot",
                argparse.Namespace(backend="auto", prefix_only=False),
                programs._read(programs.PROFILE),
            )
    report: Record = {
        "command": shlex.join(
            [sys.executable, "-m", "benchmarks.community.compare_decode", *sys.argv[1:]]
        ),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "environment": run._environment(),
        "host_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "rounds": args.rounds,
        "warmup": args.warmup,
        "seed": args.seed,
        "compile_threads": os.environ.get("TORCHINDUCTOR_COMPILE_THREADS"),
        "workers": args.workers,
        "profile": machine,
        "routes": list(args.routes),
        "cases": {},
    }
    if previous is not None:
        for field in ("routes", "seed", "rounds", "warmup", "profile", "host_affinity"):
            if previous[field] != report[field]:
                parser.error(f"Cannot resume {out}: changed {field}")
        for field in ("gpu", "torch", "proofline_native_sha256"):
            if previous["environment"][field] != report["environment"][field]:
                parser.error(f"Cannot resume {out}: changed {field}")
        report = previous
    awaiting: dict[str, tuple[decode.Request, int]] = {}
    for index, shape in enumerate(args.cases):
        b, t, n = map(int, shape.lower().split("x"))
        case: decode.Request = decode.Request(b, t, n)
        if case.name not in report["cases"]:
            awaiting[case.name] = (case, index)

    def store_case(key: str, data: Record) -> None:
        report["cases"][key] = data
        programs._write(out / "report.json", report)
        _summary(report, out)

    if args.workers == 1:
        for key, (case, index) in awaiting.items():
            store_case(key, _case(case, args, out / key, machine, index))
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            jobs: dict[Future[Record], str] = {
                pool.submit(_case, case, args, out / key, machine, index): key
                for key, (case, index) in awaiting.items()
            }
            for future in as_completed(jobs):
                store_case(jobs[future], future.result())
    print(out / "summary.md", flush=True)


if __name__ == "__main__":
    main()
