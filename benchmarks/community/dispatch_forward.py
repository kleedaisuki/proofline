"""Time deployed source snapshots against the same resident-input PyTorch calls.

The primary suite loads the exact projects from the source-artifact comparison.
The community catalog supplies other deployment paths without changing clocks.
The fixed target, adaptive specialization and instrumented outputs are separate
projects, not runtime switches. Cold numbers here are process/cache dependent;
the primary results are paired, warmed calls and an independent replay clock.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import shlex
import sys
import time
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from . import (
    compare_decode,
    compare_forward,
    decode,
    deploy,
    fixtures,
    launches,
    measure,
    programs,
    run,
)
from .compare_metrics import Counts, counters, delta, gpu_phase, ratio
from .dispatch_control import fingerprint, stage_control

Record = dict[str, Any]
Models = dict[str, nn.Module]
CUDA = torch.cuda
COMPILED: dict[str, str] = {
    "compile": "default",
    "reduce": "reduce-overhead",
    "combined": "default",
    "combined_reduce": "reduce-overhead",
}
DEMO: tuple[str, ...] = ("projection", "mnist", "cora", "stories")
OUT: Path = Path("build/dispatch-bench")


class ReplayEntry(nn.Module):
    """Fixed-shape measurement control with owned outputs on a single stream."""

    def __init__(self, fn: nn.Module, example: Tensor) -> None:
        super().__init__()
        self.owner: nn.Module = fn
        self.staging: Tensor = example.clone()
        self.graph: torch.cuda.CUDAGraph
        self.result: Tensor
        self.graph, self.result = measure.capture(fn, self.staging, keep_graph=True)

    def forward(self, x: Tensor) -> Tensor:
        self.staging.copy_(x)
        self.graph.replay()
        # A caller retaining one result across two calls must observe both
        # values, not the last contents of the graph's private buffer.
        return self.result.clone()


def catalog(root: Path, previous: Path, control: Path) -> Record:
    result: Record = {}
    for key in DEMO:
        paths: dict[str, Path] = {"original": root / "multiversion" / key / "original"}
        paths["previous"] = root / "previous" / key / "optimized"
        if key == "stories":
            # The old default exceeds SM86 shared memory. The previously
            # executable FFN path and the one-parameter control are distinct.
            paths["stage1_control"] = stage_control(paths["previous"], control)
            paths["previous"] = previous
        for label in ("multiversion", "static", "adaptive", "diagnostic"):
            path: Path = root / label / key
            expected: dict[str, str] = json.loads((path / "export.json").read_text())[
                "sources_sha256"
            ]
            if fingerprint(path / "optimized") != expected:
                raise RuntimeError(f"{path}: published files have changed")
            paths[label] = path / "optimized"
        result[key] = {
            "key": key,
            "batch": 8 if key in ("projection", "stories") else 1,
            "sequence": 448 if key == "stories" else 0,
            "paths": {label: str(folder) for label, folder in paths.items()},
        }
    return result


def _models(case: Record, seed: int) -> tuple[Models, list[Tensor]]:
    key: str = case["key"]
    paths: dict[str, Path] = {k: Path(v) for k, v in case["paths"].items()}
    models: Models = {}
    inputs: list[Tensor]
    if key == "projection":
        torch.manual_seed(seed)
        for label, path in paths.items():
            models[label] = (
                deploy._import(path / "source_ir", "model", "_projection_" + label)
                .Projection()
                .cuda()
                .eval()
            )
        inputs = [torch.randn(8, 16, device="cuda") for _ in range(32)]
    elif key == "stories":
        ref: nn.Module = fixtures.load(run.ASSETS, key)
        for label, path in paths.items():
            models[label] = compare_decode._module(path, ref)
        if case["batch"] == 8:
            inputs = decode._prompts(decode.Request(8, case["sequence"], 32), "cuda")
        else:
            inputs = [
                b.cuda()
                for b in fixtures.inputs(
                    run.ASSETS, key, case["batch"], case["sequence"]
                )
            ]
    else:
        w: deploy.Workload = deploy.Workload(key, case["batch"], case["sequence"])
        reference: nn.Module
        candidate: nn.Module
        # A fresh comparison has only the current exports. Retain the
        # archived load order for studies with a previous publication.
        first: str = "multiversion" if "multiversion" in paths else "default"
        reference, candidate, inputs = deploy._models(w, paths[first], "cuda")
        models["original"] = reference
        known: dict[tuple[tuple[str, str], ...], nn.Module] = {
            tuple(fingerprint(paths[first]).items()): candidate
        }
        for label, path in paths.items():
            if label == "original":
                continue
            if label == first:
                models[label] = candidate
            elif key == "cora":
                # All Cora variants with identical source have identical
                # adjacency normalization, which is outside the clock.
                identity: tuple[tuple[str, str], ...] = tuple(fingerprint(path).items())
                if identity not in known:
                    _, known[identity], _ = deploy._models(w, path, "cuda")
                models[label] = copy.deepcopy(known[identity])
            else:
                _, models[label], _ = deploy._models(w, path, "cuda")
    for label in ("compile", "reduce"):
        models[label] = copy.deepcopy(models["original"])
    state: dict[str, Tensor] = models["original"].state_dict()
    for model in models.values():
        model.load_state_dict(state, strict=True)
    return models, inputs


def _comparison(times: dict[str, list[float]], seed: int) -> Record:
    size: int = len(times)
    rows: int = len(times["original"])
    groups: int = rows // size
    draws: np.ndarray = np.random.default_rng(seed).integers(
        groups, size=(5000, groups)
    )
    refs: tuple[str, ...] = (
        "original",
        "compile",
        "reduce",
        "previous",
        "stage1_control",
        "multiversion",
        "static",
        "default",
        "graphs_off",
        "combined_reduce",
        "original_entry",
        "compile_entry",
        "multiversion_entry",
    )
    results: Record = {}
    for name, values in times.items():
        relative: Record = {
            ref: ratio(times[ref], values, draws)
            for ref in refs
            if ref in times and ref != name
        }
        results[name] = {
            "us": median(values),
            "p95_us": float(np.quantile(values, 0.95)),
            "samples_us": values,
            "vs": relative,
        }
    return results


def _wall(models: Models, inputs: list[Tensor], rounds: int, seed: int) -> Record:
    rng: np.random.Generator = np.random.default_rng(seed)
    labels: list[str] = list(models)
    order: list[list[str]] = []
    times: dict[str, list[float]] = {label: [] for label in labels}
    for _ in range(5):
        for model in models.values():
            model(inputs[0])
    CUDA.synchronize()
    start: Counts = counters()
    for n in range(math.ceil(rounds / len(labels)) * len(labels)):
        if n % len(labels) == 0:
            rng.shuffle(labels)
        order.append(labels.copy())
        x: Tensor = inputs[n % len(inputs)]
        for label in labels:
            times[label].append(compare_forward._call(models[label], x))
        labels.append(labels.pop(0))
    return {
        "seed": seed,
        "order": order,
        "compile_counts": delta(start),
        "arms": _comparison(times, seed + 1),
    }


def _wall_summary(name: str, clock: str, report: Record) -> None:
    print(
        name,
        clock,
        " ".join(f"{key}={row['us']:.2f}" for key, row in report["arms"].items()),
        "us",
        flush=True,
    )


def _replay_entries(
    models: Models,
    inputs: list[Tensor],
    expected: Tensor,
    result: Record,
    classify: bool,
) -> Models:
    entries: Models = {}
    for label in ("original", "multiversion", "compile"):
        if label not in models:
            continue
        fn: nn.Module = models[label]
        if result["case"]["key"] == "stories" and label == "original":
            # Only the captured copy uses a pre-staged device index. Keep
            # the ordinary author call unchanged in the same timing window.
            fn = copy.deepcopy(fn)
            deploy._stage_index(fn)
        CUDA.synchronize()
        start: int = time.perf_counter_ns()
        entry: ReplayEntry = ReplayEntry(fn, inputs[0])
        CUDA.synchronize()
        setup_ms: float = (time.perf_counter_ns() - start) / 1e6
        values: Tensor = torch.cat([entry(x) for x in inputs])
        name: str = label + "_entry"
        entries[name] = entry
        result["routes"][name] = {
            "capture_and_warmup_ms": setup_ms,
            "accuracy": measure.agreement(expected, values, classify),
            "inventory": launches.kernel_counts(entry.graph),
            "execution": "fixed-shape control: copy_ input, replay graph, clone output",
        }
    return entries


def _execute(name: str, case: Record, args: argparse.Namespace, seed: int) -> Record:
    key: str = case["key"]
    classify: bool = key not in ("espcn", "projection")
    with gpu_phase(timing=False):
        run.configure()
        torch.compiler.reset()
        gc.collect()
        CUDA.empty_cache()
        with torch.inference_mode(False):
            models, inputs = _models(case, args.seed)
        # Cora and MNIST train at first load in a fresh checkout. Record
        # their actual checkpoints alongside the timed input identities.
        if "checkpoint" in case:
            checkpoint: Path = Path(case["checkpoint"])
            digest: str = run._digest(checkpoint)
            if case.setdefault("checkpoint_sha256", digest) != digest:
                raise ValueError(f"{checkpoint}: checkpoint changed")
        if args.entry_replay and "combined" in models:
            models["combined_reduce"] = models.pop("combined")
        models = {
            label: m
            for label, m in models.items()
            if not args.routes or label in args.routes
        }
        native: Models = models.copy()
        expected: Tensor = torch.cat([models["original"](x) for x in inputs])
        CUDA.synchronize()
        result: Record = {
            "case": case,
            "environment": compare_forward._environment(),
            "command": shlex.join(sys.orig_argv),
            "data_seed": args.seed,
            "allocation_scope": (
                "increment_bytes: per-warm-call peak over its baseline. "
                "retained_bytes: process-wide change after setup, including any "
                "release of shared CUDA workspaces. inclusive_peak_bytes: that "
                "signed change plus the warm increment, not a model footprint."
            ),
            "name": name,
            "source": {k: fingerprint(Path(v)) for k, v in case["paths"].items()},
            "inputs": [list(x.shape) for x in inputs],
            "input_sha256": compare_decode._prompt_digest(inputs[0]),
            "all_inputs_sha256": compare_decode._prompt_digest(torch.cat(inputs)),
            "parameters": sum(p.numel() for p in models["original"].parameters()),
            "routes": {},
        }
        print("preparing", name, list(inputs[0].shape), list(models), flush=True)

    for label, model in native.items():
        with gpu_phase(timing=False):
            counts: Counts = counters()
            CUDA.synchronize()
            baseline: int = CUDA.memory_allocated()
            CUDA.reset_peak_memory_stats()
            started: int = time.perf_counter_ns()
            if label == "combined_reduce":
                # The archived export stores prepared weights on the module.
                # Give those tensors model lifetime before Inductor records
                # a graph whose intermediate output slots can be overwritten.
                compare_forward._prime(model, inputs[0])
            if label in COMPILED:
                models[label] = torch.compile(
                    model, backend="inductor", mode=COMPILED[label]
                )
            fn: nn.Module = models[label]
            y: Tensor = fn(inputs[0])
            CUDA.synchronize()
            first_ms: float = (time.perf_counter_ns() - started) / 1e6
            del y
            # A native forward uses the first call for warm-up and the
            # second for capture. Record both costs outside the hot window.
            second_ms: float = compare_forward._call(fn, inputs[0]) / 1000
            for _ in range(11):
                fn(inputs[0])
            CUDA.synchronize()
            retained: int = CUDA.memory_allocated() - baseline
            established: int = CUDA.max_memory_allocated() - baseline
            mem: Record = deploy._allocation_sample(fn, inputs[0])
            values: Tensor = torch.cat([fn(x).clone() for x in inputs])
            checks: Record = measure.agreement(expected, values, classify)
            del values
            arm: Record = {
                "first_ms": first_ms,
                "second_ms": second_ms,
                "compile_counts": delta(counts),
                "accuracy": checks,
                "retained_bytes": retained,
                "setup_peak_bytes": established,
                "increment_bytes": mem["increment_bytes"],
                "inclusive_peak_bytes": retained + mem["increment_bytes"],
            }
            result["routes"][label] = arm
            print(
                f"  {label} initialized in {first_ms:.2f}ms; max |Δ|={checks['max_abs']:.3g}",
                flush=True,
            )
    timed: Models = models.copy()
    if args.entry_replay:
        with gpu_phase(timing=False):
            timed.update(_replay_entries(models, inputs, expected, result, classify))
    with gpu_phase(timing=True):
        result["wall"] = _wall(timed, inputs, args.rounds, seed)
        _wall_summary(name, "wall", result["wall"])

    if not (args.wall_only or args.entry_replay):
        graphs: dict[str, torch.cuda.CUDAGraph] = {}
        pins: dict[str, Tensor] = {}
        with gpu_phase(timing=False):
            staging: Tensor = inputs[0].clone()
            for label, fn in models.items():
                if label == "reduce":
                    # This route can already own an internal CUDA graph.
                    continue
                if key == "stories" and label not in COMPILED:
                    deploy._stage_index(fn)
                staging.copy_(inputs[0])
                graph, output = measure.capture(fn, staging, keep_graph=True)
                graphs[label] = graph
                pins[label] = output
                saved: list[Tensor] = []
                for x in inputs:
                    staging.copy_(x)
                    graph.replay()
                    saved.append(output.clone())
                result["routes"][label]["replay_accuracy"] = measure.agreement(
                    expected, torch.cat(saved), classify
                )
                result["routes"][label]["inventory"] = launches.kernel_counts(graph)
                del saved
        with gpu_phase(timing=True):
            arms: Record = {label: {} for label in graphs}
            replay: Record = programs._clock(
                graphs, staging, inputs, arms, args.rounds, seed + 2
            )
            result["graph"] = {
                **replay,
                "arms": _comparison(
                    {k: v["samples_us"] for k, v in arms.items()}, seed + 3
                ),
            }
            _wall_summary(name, "replay", result["graph"])
    with gpu_phase(timing=False):
        for label, fn in models.items():
            result["routes"][label]["dispatch"] = deploy._dispatch_calls(fn)
            if not args.no_profile and (label in COMPILED or "default" in models):
                result["routes"][label]["trace"] = compare_forward._profile(
                    fn, inputs[0]
                )
    return result


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("build/dispatch-demo"))
    parser.add_argument(
        "--previous",
        type=Path,
        default=Path("build/live-demo/generation/b8-t448-n32/proofline/project"),
    )
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--routes", nargs="+")
    parser.add_argument("--rounds", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1224)
    parser.add_argument(
        "--order-seed",
        type=int,
        help="Change rotation order independently of model data",
    )
    parser.add_argument("--wall-only", action="store_true")
    parser.add_argument(
        "--entry-replay",
        action="store_true",
        help="Pair normal calls with fixed-shape graph entries, including both copies",
    )
    parser.add_argument("--no-profile", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args: argparse.Namespace = parser.parse_args()
    if args.out is None:
        args.out = OUT / ("entry" if args.entry_replay else "forward")
    if args.entry_replay and not args.routes:
        args.routes = [
            "original",
            "multiversion",
            "compile",
            "reduce",
            "combined_reduce",
        ]
    cases: Record = (
        programs._read(args.catalog)
        if args.catalog
        else catalog(
            args.root,
            args.previous,
            args.out.parent / "controls" / "stories-legacy-1stage",
        )
    )
    if args.routes and "original" not in args.routes:
        parser.error("--routes must include original for paired comparisons")
    rotation: int = args.seed if args.order_seed is None else args.order_seed
    args.out.mkdir(exist_ok=True, parents=True)
    for name in args.models or list(cases):
        file: Path = args.out / (name + ".json")
        if args.resume and file.is_file():
            continue
        with torch.inference_mode():
            result: Record = _execute(
                name, cases[name], args, rotation + sum(name.encode())
            )
        file.write_text(json.dumps(result, indent=2) + "\n")
        del result
        gc.collect()


if __name__ == "__main__":
    main()
