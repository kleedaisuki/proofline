"""Compare source checkpointing and torch.compile on complete training steps.

Use the same fixtures, gradients, loss, seeds and allocation scope as
benchmarks.community.rematerialize. See docs/compare-training.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch
import torch._functorch.config as partition
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from proofline.source import SourceSession, compile_files

from . import programs, run
from . import rematerialize as train
from . import train_programs as feedback
from .compare_metrics import Counts, counters, delta, gpu_phase, ratio

Record = dict[str, Any]
ROOT: Path = run.OUT / "compare" / "training"
SCRATCH: Path = Path(".temp") / "compare-training"
MIB: int = 1 << 20
BUDGETS: dict[str, int] = {"stories": 70483968, "mlp": 412 * MIB}


@dataclass(frozen=True)
class Route:
    source: str
    compile: bool = False
    fraction: float = 1.0


ROUTES: dict[str, Route] = {
    "original": Route("original"),
    "compile": Route("original", True),
    "proofline": Route("proofline"),
    "combined": Route("combined", True),
    "proofline-memory": Route("proofline-memory"),
    "combined-memory": Route("combined-memory", True),
    "proofline-budget": Route("proofline-budget"),
    "combined-budget": Route("combined-budget", True),
    "compile-0.5": Route("original", True, 0.5),
    "compile-0": Route("original", True, 0.0),
}


def _publish(w: train.Workload, folder: Path, key: str) -> Record:
    # Plan from a fresh native session, then publish the exact decision from
    # the same image. All CLI-equivalent requests are retained in the report.
    sources: Record = {
        "original": {
            "project": str(w.source.parent),
            "tree": programs._tree(w.source.parent),
            "selected": "original",
        }
    }
    for source in dict.fromkeys(r.source for r in ROUTES.values()):
        if source == "original":
            continue
        backend: str = "inductor" if source.startswith("combined") else "torch"
        query: Record = {
            "stage": "optimize",
            "backend": backend,
            "training": True,
            "semantics": "algebraic",
            "dtype": "fp32",
            "objective": "memory" if source.endswith("-memory") else "latency",
            "memory_budget": BUDGETS[key] if source.endswith("-budget") else None,
            "profile": train._profile(programs.PROFILE),
            **w.arguments,
        }
        session: SourceSession = SourceSession()
        start: int = time.perf_counter_ns()
        doc: Record = compile_files(
            w.source, session=session, root=w.source.parent, **query
        )
        plan_ms: float = (time.perf_counter_ns() - start) / 1e6
        path: Path = folder / source
        artifact: Record = feedback._publish(w, path, query, session)
        plan: Record = programs._read(path / "plan.json")["deployment"]
        # Native intervals are tuples. Compare in the publication format.
        assert (
            json.loads(json.dumps(doc["deployment"]["decisions"])) == plan["decisions"]
        )
        selected: str = next(
            d["selected"]
            for d in plan["decisions"]
            if d["rule"] == "activation_checkpoint"
        )
        sources[source] = {
            **artifact,
            "plan_ms": plan_ms,
            "query": query,
            "selected": selected,
            "modeled_bytes": plan["memory"]["checkpoint_peak_bytes"],
        }
    return sources


def _identity(w: train.Workload) -> Record:
    return {
        "inputs": feedback._digest(w.x),
        "targets": feedback._digest(w.target),
        "weights": {k: feedback._digest(v) for k, v in w.original.state_dict().items()},
    }


def _compile(model: nn.Module, cpu: bool, fallback: bool = False) -> None:
    # Module.compile uses torch.compile over __call__ without wrapping the
    # weights in an extra namespace. The fixture still owns last_loss.
    if cpu:
        model.compile(backend="aot_eager_decomp_partition", fullgraph=True)
    elif fallback:
        model.compile(backend="inductor", options={"fallback_random": True})
    else:
        model.compile(backend="inductor")


class _Dropout(nn.Module):
    def __init__(self, replay: bool) -> None:
        super().__init__()
        self.layer: nn.Dropout = nn.Dropout(0.5)
        self.replay: bool = replay

    def forward(self, x: Tensor) -> Tensor:
        if self.replay:
            return (
                checkpoint(self.layer, x, use_reentrant=False, preserve_rng_state=True)
                + 1
            )
        return self.layer(x) + 1


def _dropout(args: argparse.Namespace) -> Record:
    # This identity is internal to one execution. It does not require the
    # eager and compiled RNG implementations to choose the same mask.
    result: Record = {}
    device: str = "cpu" if args.cpu else "cuda"
    state: Callable[[], Tensor] = (
        torch.random.get_rng_state if args.cpu else torch.cuda.get_rng_state
    )
    for label in ("original", "compile", "compile-0.5", "compile-0", "combined-memory"):
        route: Route = ROUTES[label]
        torch.compiler.reset()
        model: nn.Module = _Dropout(label == "combined-memory").to(device)
        with partition.patch(activation_memory_budget=route.fraction):
            if route.compile:
                _compile(model, args.cpu)
            for step in range(2):
                x: Tensor = torch.ones(1024, device=device, requires_grad=True)
                torch.manual_seed(args.seed)
                y: Tensor = model(x)
                rng: Tensor = state()
                y.sum().backward()
                if step:
                    result[label] = {
                        "wrong": int((x.grad != y - 1).sum().item()),
                        "total": x.numel(),
                        "rng_unchanged": torch.equal(state(), rng),
                    }
    return result


def _isolated(args: argparse.Namespace) -> None:
    key, label = args.isolated
    folder: Path = args.output / key
    case: Record = programs._read(folder / "published.json")
    route: Route = ROUTES[label]
    source: Record = case["sources"][route.source]
    # The MLP fixture copies its author file. Concurrent workers each own
    # their staging area; the checked deployment tree stays read-only.
    staging: Path = Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).parent
    w: train.Workload = train._workload(key, staging, args)
    assert case["identity"] == _identity(w)
    project: Path = Path(source["project"])
    assert source["tree"] == programs._tree(project)
    model: nn.Module = w.instantiate(project)
    before: Counts = counters()
    with partition.patch(activation_memory_budget=route.fraction):
        w.reset(model, args.seed)
        torch.cuda.synchronize()
        start: int = time.perf_counter_ns()
        if route.compile:
            _compile(model, False)
        wrapped: int = time.perf_counter_ns()
        output, loss = w.forward(model)
        loss.backward()
        torch.cuda.synchronize()
        end: int = time.perf_counter_ns()
        del output, loss
        warm: list[float] = [train._wall_us(w, model, args.seed + i) for i in range(5)]
        gc.collect()
        samples: list[Record] = [train._peak(w, model, args.seed + i) for i in range(3)]
        metrics: Record = {
            "first_ms": (end - start) / 1e6,
            "wrap_ms": (wrapped - start) / 1e6,
            "warmup_us": warm,
            "counts": delta(before),
            "allocated_samples": samples,
            "peak_bytes": max(s["step_peak"] for s in samples),
            "forward_peak_bytes": max(s["forward_peak"] for s in samples),
            "backward_peak_bytes": max(s["backward_peak"] for s in samples),
            "saved_bytes": train._saved(w, model, args.seed),
            "counts_after_hooks": delta(before),
            "source": route.source,
            "fraction": route.fraction if route.compile else None,
        }
    programs._write(folder / f"{label}.json", metrics)


def _environment(cache: Path) -> dict[str, str]:
    return {
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "CUDA_CACHE_PATH": str(cache / "driver"),
    }


@contextmanager
def _cache_scope() -> Iterator[Path]:
    previous: dict[str, str | None] = {k: os.getenv(k) for k in _environment(SCRATCH)}
    with tempfile.TemporaryDirectory(dir=SCRATCH.resolve()) as workspace:
        cache: Path = Path(workspace)
        try:
            os.environ.update(_environment(cache))
            yield cache
        finally:
            for name, value in previous.items():
                if value is not None:
                    os.environ[name] = value
                else:
                    os.environ.pop(name, None)


def _observe(key: str, label: str, cache: Path, args: argparse.Namespace) -> Record:
    # The worker owns just one model. Keep its caches to prepare the timing
    # copy later; neither another route nor a prior run can warm its first call.
    command: list[str] = [
        sys.executable,
        "-m",
        "benchmarks.community.compare_training",
        "--isolated",
        key,
        label,
        "--output",
        str(args.output),
        "--seed",
        str(args.seed),
    ]
    cache.mkdir(parents=True)
    subprocess.run(command, env={**os.environ, **_environment(cache)}, check=True)
    row: Record = programs._read(args.output / key / f"{label}.json")
    print(
        f"{key}/{label}: first {row['first_ms']:.1f} ms, "
        f"warm-up {row['warmup_us'][-1] / 1e3:.2f} ms, "
        f"peak {row['peak_bytes'] / MIB:.2f} MiB",
        flush=True,
    )
    return row


def _difference(reference: train.Snapshot, actual: train.Snapshot) -> Record:
    # Report the norm of the concatenated parameter gradients. A component
    # close to zero can have an arbitrary percentage error on its own.
    assert reference.keys() == actual.keys()
    fields: Record = {}
    rng: dict[str, bool] = {}
    for name, value in actual.items():
        ref: Tensor = reference[name]
        if name.endswith("_rng"):
            rng[name] = torch.equal(value, ref)
            continue
        assert value.shape == ref.shape
        assert torch.isfinite(value).all()
        group: str = name.partition("/")[0]
        field: Record = fields.setdefault(
            group, {"count": 0, "max_abs": 0.0, "error_sq": 0.0, "norm_sq": 0.0}
        )
        delta: Tensor = value - ref
        field["count"] += 1
        field["max_abs"] = max(field["max_abs"], delta.abs().max().item())
        field["error_sq"] += delta.double().square().sum().item()
        field["norm_sq"] += ref.double().square().sum().item()
    for field in fields.values():
        squared: float = field.pop("error_sq")
        norm: float = field.pop("norm_sq")
        field["relative_l2"] = math.sqrt(squared / norm) if norm else None
    return {"rng": rng, "fields": fields}


def _clock(
    w: train.Workload,
    models: dict[str, nn.Module],
    rows: Record,
    args: argparse.Namespace,
) -> Record:
    # Pair complete steps. Splitting forward and backward with synchronizations
    # here would alter host/device overlap, so the phase peaks use a separate run.
    rng: np.random.Generator = np.random.default_rng(args.seed)
    labels: list[str] = list(models)
    width: int = len(labels)
    blocks: int = math.ceil(args.rounds / width)
    samples: dict[str, list[float]] = {k: [] for k in labels}
    order: list[list[str]] = []
    for i in range(6):
        for model in models.values():
            train._wall_us(w, model, args.seed + i)
    before: Counts = counters()
    for i in range(blocks * width):
        if i % width == 0:
            rng.shuffle(labels)
        order.append(labels.copy())
        for label in labels:
            samples[label].append(train._wall_us(w, models[label], args.seed + i + 6))
        labels.append(labels.pop(0))
    counts: Counts = delta(before)
    draws: np.ndarray = rng.integers(blocks, size=(5000, blocks))
    for label, times in samples.items():
        row: Record = rows[label]
        row.update(samples_us=times, us=median(times))
        for base in ("original", "compile"):
            row["vs_" + base] = ratio(samples[base], times, draws)
    return {"compile_counts": counts, "order": order}


def _audit(
    w: train.Workload,
    models: dict[str, nn.Module],
    case: Record,
    args: argparse.Namespace,
    cache: Path,
) -> Record:
    # Keep real dropout for every arm. Compare within each RNG implementation
    # first. The eager-RNG bridge is a separate numerical experiment.
    with torch.no_grad():
        w.x.copy_(w.x.roll(1, 0))
        w.target.copy_(w.target.roll(1, 0))
    seed: int = args.seed + 100_000
    references: dict[str, train.Snapshot] = {}
    audit: Record = {
        "seed": seed,
        "inputs": feedback._digest(w.x),
        "targets": feedback._digest(w.target),
    }
    for label, model in models.items():
        snapshot: train.Snapshot = train._snapshot(w, model, seed)
        if label in ("original", "compile"):
            references[label] = snapshot
        base: str = "compile" if ROUTES[label].compile else "original"
        row: Record = case["arms"][label]
        row["audit"] = {
            "loss": snapshot["loss"].item(),
            "compared_to": base,
            **_difference(references[base], snapshot),
        }
        if not ROUTES[label].compile:
            # Eager checkpointing preserves dropout draws and gradient order.
            train._parity(references[base], snapshot)
    audit["default_vs_eager"] = _difference(
        references["original"], references["compile"]
    )
    if not args.cpu:
        os.environ.update(_environment(cache / "diagnostic"))
        for label in ("compile", "combined-memory"):
            project: Path = Path(case["sources"][ROUTES[label].source]["project"])
            probe: nn.Module = w.instantiate(project)
            _compile(probe, False, fallback=True)
            result: train.Snapshot = train._snapshot(w, probe, seed)
            audit[label + "_eager_rng_vs_eager"] = _difference(
                references["original"], result
            )
    return audit


def _case(key: str, folder: Path, args: argparse.Namespace, cache: Path) -> Record:
    torch.compiler.reset()
    gc.collect()
    folder.mkdir(exist_ok=True, parents=True)
    with nullcontext() if args.cpu else gpu_phase(timing=False):
        w: train.Workload = train._workload(key, folder, args)
    sources: Record = _publish(w, folder, key)
    with nullcontext() if args.cpu else gpu_phase(timing=False):
        inputs: Record = _identity(w)
    aliases: dict[str, str] = {}
    seen: dict[tuple[str, bool, float], str] = {}
    for label, route in ROUTES.items():
        source: Record = sources[route.source]
        fingerprint: str = json.dumps(source["tree"], sort_keys=True)
        identity: tuple[str, bool, float] = (fingerprint, route.compile, route.fraction)
        aliases[label] = seen.setdefault(identity, label)
    case: Record = {
        "identity": inputs,
        "sources": sources,
        "aliases": aliases,
        "arms": {},
        "input_shape": list(w.x.shape),
        "regional_budget_bytes": BUDGETS[key],
    }
    manifest: Path = folder / "published.json"
    resume: bool = args.resume and manifest.is_file()
    if resume:
        prior: Record = programs._read(manifest)
        if prior["identity"] != case["identity"] or any(
            source["tree"] != prior["sources"][name]["tree"]
            for name, source in sources.items()
        ):
            raise RuntimeError(f"{folder}: training inputs, weights or sources changed")
    programs._write(manifest, case)
    print(f"{key}: {aliases}", flush=True)
    arms: Record = case["arms"]

    def observe(label: str) -> Record:
        sample: Path = folder / f"{label}.json"
        if args.cpu:
            return {}
        elif resume and sample.is_file():
            return programs._read(sample)
        else:
            return _observe(key, label, cache / label, args)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        arms.update(zip(seen.values(), pool.map(observe, seen.values()), strict=True))
    if not args.cpu and not resume:
        programs._write(folder / "wrappers.json", _wrapper_evidence(cache))
    models: dict[str, nn.Module] = {}
    for label, row in arms.items():
        with nullcontext() if args.cpu else gpu_phase(timing=False):
            route = ROUTES[label]
            project: Path = Path(sources[route.source]["project"])
            model: nn.Module = w.instantiate(project)
            if route.compile:
                os.environ.update(_environment(cache / label))
                before: Counts = counters()
                with partition.patch(activation_memory_budget=route.fraction):
                    _compile(model, args.cpu)
                    w.reset(model, args.seed)
                    w.forward(model)[1].backward()
                row["prepare_counts"] = delta(before)
                print(
                    f"{key}/{label}: prepared {row['prepare_counts'].get('stats:unique_graphs', 0)} graphs",
                    flush=True,
                )
            if not args.cpu:
                row["clock_peak"] = train._peak(w, model, args.seed)
                w.reset(model, args.seed)
        models[label] = model
    if not args.cpu:
        with gpu_phase(timing=True):
            case["clock"] = _clock(w, models, arms, args)
        for label, row in arms.items():
            print(
                f"{key}/{label} {row['us'] / 1000:.3f} ms, {row['peak_bytes'] / MIB:.2f} MiB",
                flush=True,
            )
        case["caps"] = {}
        for cap in feedback.BUDGETS_MIB[key]:
            fitting: list[str] = [
                label
                for label, row in arms.items()
                if ROUTES[label].fraction == 1.0 and row["peak_bytes"] <= cap * MIB
            ]
            case["caps"][str(cap)] = {
                "feasible": fitting,
                "fastest": min(
                    fitting, key=lambda label: arms[label]["us"], default=None
                ),
            }
        programs._write(folder / "timing.json", case)
    with nullcontext() if args.cpu else gpu_phase(timing=False):
        case["audit"] = _audit(w, models, case, args, cache)
    return case


def _direction(w: train.Workload, project: Path, label: str, seed: int) -> Record:
    # AOTAutograd clones private CUDA generators for checkpointed attention.
    # Reset those *as well as* the public default generator when perturbing
    # a weight. Only observe creation; keep each backend's actual random ops.
    from unittest.mock import patch

    from torch._functorch._aot_autograd import runtime_wrappers

    generators: list[torch.Generator] = []
    original: Callable[..., None] = runtime_wrappers.initialize_rng_states

    def observe(
        n: int, index: int, fwd: list[torch.Generator], bwd: list[torch.Generator]
    ) -> None:
        original(n, index, fwd, bwd)
        generators.extend((*fwd, *bwd))

    route: Route = ROUTES[label]
    model: nn.Module = w.instantiate(project)
    with patch.object(runtime_wrappers, "initialize_rng_states", observe):
        _compile(model, False)
        train._wall_us(w, model, seed)
    states: list[Tensor] = [g.get_state() for g in generators]
    parameters: list[nn.Parameter] = list(model.layers.parameters())
    initial: list[Tensor] = [p.detach().clone() for p in parameters]

    def step(restore: bool = True) -> tuple[Tensor, float]:
        w.reset(model, seed)
        if restore:
            for g, state in zip(generators, states, strict=True):
                g.set_state(state)
        output, loss = w.forward(model)
        loss.backward()
        return output.detach(), loss.item()

    base, loss = step()
    gradients: list[Tensor] = [p.grad.detach().clone() for p in parameters]
    norm: float = (
        torch.stack([g.double().square().sum() for g in gradients]).sum().sqrt().item()
    )
    directions: list[Tensor] = [g / norm for g in gradients]
    public_only, _ = step(False)
    repeated, _ = step()

    def evaluate(amount: float) -> float:
        with torch.no_grad():
            for p, p0, d in zip(parameters, initial, directions, strict=True):
                p.copy_(p0 + amount * d)
        return step()[1]

    points: list[Record] = []
    for eps in (0.01, 0.003, 0.001, 0.0003, 0.0001):
        plus: float = evaluate(eps)
        minus: float = evaluate(-eps)
        derivative: float = (plus - minus) / (2 * eps)
        points.append(
            {
                "eps": eps,
                "plus": plus,
                "minus": minus,
                "derivative": derivative,
                "relative_error": abs(derivative / norm - 1.0),
            }
        )
    return {
        "seed": seed,
        "fraction": route.fraction,
        "private_generators": len(generators),
        "public_reset_max_abs": (base - public_only).abs().max().item(),
        "full_reset_max_abs": (base - repeated).abs().max().item(),
        "loss": loss,
        "gradient_norm": norm,
        "points": points,
    }


def _derivatives(args: argparse.Namespace) -> None:
    folder: Path = args.output / "stories"
    case: Record = programs._read(folder / "published.json")
    path: Path = folder / "derivatives.json"
    data: Record = programs._read(path) if args.resume and path.is_file() else {}
    pending: list[str] = [
        name
        for name in args.derivatives
        if data.get(name, {}).get("seed") != args.seed + 100_000
    ]
    if not pending:
        return
    with _cache_scope():
        with gpu_phase(timing=False):
            w: train.Workload = train._workload("stories", folder, args)
            assert case["identity"] == _identity(w)
            with torch.no_grad():
                w.x.copy_(w.x.roll(1, 0))
                w.target.copy_(w.target.roll(1, 0))
        for label in pending:
            route: Route = ROUTES[label]
            project: Path = Path(case["sources"][route.source]["project"])
            with (
                gpu_phase(timing=False),
                partition.patch(activation_memory_budget=route.fraction),
            ):
                torch.compiler.reset()
                data[label] = _direction(w, project, label, args.seed + 100_000)
            print(label, data[label], flush=True)
            programs._write(path, data)


def _wrapper_evidence(cache: Path) -> Record:
    # Inspect the two wrappers actually emitted by each isolated worker.
    # These are generated call sites, not hardware launch counts.
    data: Record = {}
    for path in sorted(cache.glob("*/inductor/*/*.py")):
        source: str = path.read_text(encoding="utf-8")
        header: str = source.split("\n", 1)[0]
        if not header.startswith("# AOT ID:"):
            continue
        label: str = path.relative_to(cache).parts[0]
        rows: list[Record] = data.setdefault(label, [])
        lines: list[str] = source.splitlines()
        rows.append(
            {
                "graph": header,
                "sha256": run._digest(path),
                "gemm_sites": sum(
                    source.count("extern_kernels." + op + "(")
                    for op in ("mm", "addmm", "bmm")
                ),
                "seed_generation": [
                    {"line": i, "code": text.strip()}
                    for i, text in enumerate(lines, 1)
                    if "aten.randint.low_out(" in text
                ],
            }
        )
    return data


def _summary(report: Record, out: Path) -> None:
    env: Record = report["environment"]
    cpu: bool = report["cpu"]
    lines: list[str] = [
        "# Training · source checkpointing and torch.compile",
        "",
        f"{env['gpu']} · PyTorch {env['torch']} · FP32 · [raw report](report.json)",
        "",
        (
            "CPU smoke run using AOTAutograd decompositions, full-graph tracing and the actual training programs."
            if cpu
            else "Time covers forward, loss, and backward with real dropout. Ratios divide the upstream compiled time by the candidate time "
            "in each paired round; above 1× favors the candidate. Peak is the largest of three warm steps with a single resident model. "
            "First step includes compiler wrapping and backward in a new interpreter with fresh caches. Preparation shares the device; paired timing holds it exclusively. Native planning is offline."
        ),
        "",
        (
            "The original, Proofline and torch.compile arms use the author's model, a native source export, and the original with Inductor, respectively. "
            "Combined = the Inductor-targeted Proofline export with torch.compile. 0.5 and 0 are AOTAutograd activation budget fractions, not process memory caps."
        ),
    ]
    for key, case in report["cases"].items():
        rows: Record = case["arms"]
        lines += ["", f"## {key} {case['input_shape']}", ""]
        for label, owner in case["aliases"].items():
            if label != owner:
                lines.append(
                    f"- {label} produced the same program as {owner}; they share one timing slot."
                )
        if not cpu:
            clock: Record = case["clock"]
            lines += [
                "",
                f"{len(clock['order'])} rotated rounds · {clock['compile_counts'].get('stats:unique_graphs', 0)} new graphs in the clock. Intervals use block bootstrap.",
                "",
                "| Route | Plan ms | Shared first ms | Exclusive step ms | vs compile [95%] | Peak MiB | Fwd / bwd peak MiB | Autograd saves MiB |",
                "|---|---:|---:|---:|---|---:|---:|---:|",
            ]
            for label, row in rows.items():
                source: Record = case["sources"][ROUTES[label].source]
                link: str = f"[{label}]({key}/{label}.json)"
                plan: str = (
                    f"[{source['plan_ms']:.2f}]({key}/{ROUTES[label].source}/plan.json)"
                    if "plan_ms" in source
                    else "—"
                )
                speed: Record = row["vs_compile"]
                lo, hi = speed["ci95"]
                lines.append(
                    f"| {link} | {plan} | {row['first_ms']:,.2f} | {row['us'] / 1000:.3f} | {speed['median']:.3f}× [{lo:.3f}, {hi:.3f}] "
                    f"| {row['peak_bytes'] / MIB:.2f} | {row['forward_peak_bytes'] / MIB:.2f} / {row['backward_peak_bytes'] / MIB:.2f} | {row['saved_bytes'] / MIB:.2f} |"
                )
            for cap, choices in case["caps"].items():
                lines += [
                    "",
                    f"At {cap} MiB, fastest observed route at the default partition budget: **{choices['fastest']}**. Fitting routes at that setting: {', '.join(choices['feasible'])}.",
                ]
            if (out / key / "wrappers.json").is_file():
                lines += [
                    "",
                    f"[Inductor wrapper digests, matrix multiplication sites and seed generation]({key}/wrappers.json).",
                ]
        lines += [
            "",
            "### Shifted inputs and new dropout seed · SGD parity outside timing",
            "",
            "| Candidate / reference | Public RNG equal | Max output error | Loss error | Parameter gradients | Gradient rel. L2 | Max update error |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        checks: Record = {
            f"{k} / {a['audit']['compared_to']}": a["audit"]
            for k, a in rows.items()
            if k != a["audit"]["compared_to"]
        }
        checks["compile / original (different RNG implementations)"] = case["audit"][
            "default_vs_eager"
        ]
        if not cpu:
            for label in ("compile", "combined-memory"):
                checks[f"{label} with eager RNG / original"] = case["audit"][
                    label + "_eager_rng_vs_eager"
                ]
        for label, diff in checks.items():
            metrics: Record = diff["fields"]
            lines.append(
                f"| {label} | {all(diff['rng'].values())} | {metrics['output']['max_abs']:.3g} | {metrics['loss']['max_abs']:.3g} "
                f"| {metrics['gradient']['count']} | {metrics['gradient']['relative_l2']:.3g} | {metrics['updated']['max_abs']:.3g} |"
            )
    probe_file: Path = out / "stories/derivatives.json"
    if "stories" in report["cases"] and probe_file.is_file():
        lines += [
            "",
            "## Stories · are these gradients for the same dropout draw?",
            "",
            (
                "A public seed alone can leave checkpointed attention's private generators on different draws. "
                "After a full reset, compare a central difference (ε = 0.001) along the unit gradient of all Transformer layers "
                "against the norm of the backward gradient for that very draw. [All perturbations](stories/derivatives.json)."
            ),
            "",
            "| Route | Private generators | Repeat logit error · public / full reset | Backward | Difference | Relative error |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for label, probe in programs._read(probe_file).items():
            point: Record = next(p for p in probe["points"] if p["eps"] == 0.001)
            lines.append(
                f"| {label} | {probe['private_generators']} | {probe['public_reset_max_abs']:.3g} / {probe['full_reset_max_abs']:.3g} "
                f"| {probe['gradient_norm']:.6g} | {point['derivative']:.6g} | {point['relative_error']:.3g} |"
            )
    if "dropout" in report:
        lines += [
            "",
            "## Isolated dropout derivative",
            "",
            "With x = ones, y = Dropout(0.5)(x) + 1, the exact gradient of sum(y) is y − 1. This checks one draw rather than comparing random samples across engines. Combined uses an explicit non-reentrant checkpoint.",
            "",
            "| Route | Gradient mismatches | RNG unchanged across backward |",
            "|---|---:|---|",
        ]
        for label, probe in report["dropout"].items():
            lines.append(
                f"| {label} | {probe['wrong']}/{probe['total']} | {probe['rng_unchanged']} |"
            )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=BUDGETS, default=list(BUDGETS))
    parser.add_argument("--seed", type=int, default=1223)
    parser.add_argument("--rounds", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument(
        "--derivatives", nargs="+", choices=[k for k, v in ROUTES.items() if v.compile]
    )
    parser.add_argument("--isolated", nargs=2, help=argparse.SUPPRESS)
    parser.set_defaults(batch=16, sequence=256, width=256, depth=8, rows=8192)
    args: argparse.Namespace = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    args.output = args.output or (ROOT / "cpu" if args.cpu else ROOT)
    out: Path = args.output
    path: Path = out / "report.json"
    if args.summary_only:
        _summary(programs._read(path), out)
        return
    run.configure()
    if args.isolated:
        with gpu_phase(timing=False):
            _isolated(args)
        return
    out.mkdir(exist_ok=True, parents=True)
    SCRATCH.mkdir(exist_ok=True, parents=True)
    if args.derivatives:
        _derivatives(args)
        _summary(programs._read(path), out)
        return
    with nullcontext() if args.cpu else gpu_phase(timing=False):
        env: Record = (
            {"gpu": "CPU", "torch": str(torch.__version__)}
            if args.cpu
            else run._environment()
        )
    env.update(
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        compiler_threads=os.getenv("TORCHINDUCTOR_COMPILE_THREADS"),
        workers=args.workers,
        benchmark_sha256=run._digest(Path(__file__)),
    )
    report: Record = {
        "environment": env,
        "version": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "command": shlex.join(
            [
                sys.executable,
                "-m",
                "benchmarks.community.compare_training",
                *sys.argv[1:],
            ]
        ),
        "cpu": args.cpu,
        "seed": args.seed,
        "rounds": args.rounds,
        "cases": {},
    }
    if args.resume and path.is_file():
        prior: Record = programs._read(path)
        if any(prior[k] != report[k] for k in ("seed", "rounds", "cpu")) or any(
            prior["environment"].get(k) != env.get(k)
            for k in (
                "torch",
                "gpu",
                "driver",
                "proofline_native_sha256",
                "compiler_threads",
            )
        ):
            parser.error("Use a new --output for a different workload or environment")
        report["cases"] = prior["cases"]
    programs._write(path, report)
    for key in args.models:
        if key in report["cases"]:
            continue
        with _cache_scope() as cache:
            case: Record = _case(key, out / key, args, cache)
            report["cases"][key] = case
            programs._write(path, report)
            _summary(report, out)
    with _cache_scope(), nullcontext() if args.cpu else gpu_phase(timing=False):
        report["dropout"] = _dropout(args)
        programs._write(path, report)
        _summary(report, out)
    print(out / "summary.md")


if __name__ == "__main__":
    main()
