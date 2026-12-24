"""Measure emitted matrix trees and producer reuse choices on a CUDA device.

Follow the environment setup in benchmarks/community/README.md, then run
`python -m benchmarks.community.hardware` from the checkout. The default
machine describes the measured SM86 laptop. Use --profile to study another
device. Source, patch, plan, calibration and held-out timings are retained
under build/community/hardware. CUDA graph latencies and single eager-call
allocator peaks are sampled separately. This is not an export dependency.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from statistics import median
from types import ModuleType
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from proofline.source import Objective, compile_files

from . import measure

Report = dict[str, Any]
Shape = tuple[int, ...]

# CUDA device properties: SM86, 46 SMs × 128 FP32 lanes × two FLOPs at
# 1485 MHz; 7001 MHz DDR, 256-bit bus. Latency and L2 rate are model inputs,
# separate from the benchmark's actual measured observations. Use the same
# rates as the full-model auto deployment, including its reuse assumption.
SM86: Report = json.loads(
    Path(__file__).with_name("rtx3070ti-laptop.json").read_text(encoding="utf-8")
)

# Deliberate diagnostic cases, not a population-wide speedup estimate.
# Include regular tensor dimensions, narrow GEMV-like outputs, the Cora
# second layer, and adversarial examples where a work-only plan can win.
CASES: dict[str, tuple[Shape, ...]] = {
    "chain": (
        (8, 31, 3072, 16),
        (8, 48, 4096, 15),
        (128, 4096, 1536, 128),
        (32, 4096, 512, 32),
        (16, 4096, 512, 16),
        (2708, 2708, 16, 7),
        # A six-factor chain can expose interior points on the time/storage
        # frontier, beyond the two associations of a triple.
        (1024, 32, 1024, 16, 2048, 16, 64),
    ),
    "fanout": ((128, 512), (256, 1024), (2048, 1024)),
    "tile": (*((256, 1024, n) for n in (16, 32, 64, 1024)), (4096, 4096, 64)),
}
SOURCES: dict[str, str] = {
    "fanout": """    def forward(self, x, y):
        h = torch.relu(x + y)
        t = h * 2.0
        return torch.softmax(t, dim=-1), torch.sigmoid(t - 1.0)
""",
    "tile": """    def forward(self, x, y, z):
        h = torch.relu(x + y)
        return h @ z
""",
}


@dataclass(frozen=True)
class Case:
    family: str
    shape: Shape

    @property
    def name(self) -> str:
        return self.family + "-" + "x".join(map(str, self.shape))

    def operands(self) -> dict[str, Shape]:
        if self.family == "chain":
            return {
                "x" if i == 0 else f"w{i}": shape
                for i, shape in enumerate(pairwise(self.shape))
            }
        m, k, *tail = self.shape
        values: dict[str, Shape] = {"x": (m, k), "y": (m, k)}
        if tail:
            values["z"] = (k, tail[-1])
        return values

    def forward_source(self) -> str:
        if self.family == "chain":
            names: list[str] = list(self.operands())
            return (
                f"    def forward(self, {', '.join(names)}):\n"
                f"        return {' @ '.join(names)}\n"
            )
        return SOURCES[self.family]

    def decision(self, document: Report) -> Report:
        if self.family == "chain":
            return document["optimization"]["functions"][0]["decisions"][0]
        return next(
            row
            for row in document["deployment"]["decisions"]
            if row["rule"] == "gpu_" + self.family
        )

    def export(
        self,
        root: Path,
        label: str,
        profile: Report,
        objective: Objective = "latency",
        memory_budget: int | None = None,
    ) -> Report:
        source: Path = root / "source"
        project: Path = root / label
        document: Report = compile_files(
            source / "model.py",
            stage="optimize",
            entry="Program",
            inputs={
                key: {"shape": list(dims), "device": "cuda", "dtype": "fp32"}
                for key, dims in self.operands().items()
            },
            semantics="numerical",
            inference=True,
            # Capture the repeated operator sequence once in trial(); a
            # model-local replay would change the graph and allocator probe.
            cuda_graphs=False,
            backend="torch" if self.family == "chain" else "triton",
            dtype="fp32",
            profile=profile,
            objective=objective,
            memory_budget=memory_budget,
            project_root=source,
            emit_source=project,
            emit_patch=root / f"{label}.patch",
        )
        (root / f"{label}.json").write_text(json.dumps(document, indent=2) + "\n")
        decision: Report = self.decision(document)
        decision["sibling_choices"] = {
            entry["site"]: entry["selected"]
            for entry in document["deployment"]["decisions"]
            if entry["site"] != decision["site"] and entry["rule"] == "gpu_fusion"
        }
        return decision


def _load(path: Path) -> ModuleType:
    name: str = (
        "_hardware_"
        + path.parent.name.replace("-", "_")
        + "_"
        + path.name.replace(".", "_")
    )
    spec: Any = importlib.util.spec_from_file_location(name, path / "model.py")
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _Repeat(nn.Module):
    """Amortize host replay submission without adding a single tensor op."""

    def __init__(
        self, module: ModuleType, other: tuple[Tensor, ...], repeats: int
    ) -> None:
        super().__init__()
        self.net: nn.Module = module.Program().cuda().eval()
        self.other: tuple[Tensor, ...] = other
        self.repeats: int = repeats

    def forward(self, x: Tensor) -> Any:
        output: Any = None
        for _ in range(self.repeats):
            output = self.net(x, *self.other)
        return output


def _values(output: Any) -> tuple[Tensor, ...]:
    return (output,) if isinstance(output, Tensor) else output


def _peak(call: _Repeat, x: Tensor) -> dict[str, int]:
    # One independent eager forward, before any CUDA graph pools exist.
    # Hold the returned tensors through the last counter read: the allocator
    # rounds odd-sized outputs and a logical numel sum misses that padding.
    for _ in range(3):
        call.net(x, *call.other)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline: int = torch.cuda.memory_allocated()
    output: Any = call.net(x, *call.other)
    torch.cuda.synchronize()
    peak: int = torch.cuda.max_memory_allocated()
    retained: int = torch.cuda.memory_allocated() - baseline
    return {
        "baseline_bytes": baseline,
        "peak_bytes": peak,
        "increment_bytes": peak - baseline,
        "retained_bytes": retained,
        "logical_output_bytes": sum(
            t.numel() * t.element_size() for t in _values(output)
        ),
        "temporary_bytes": peak - baseline - retained,
    }


def _captured_kernels(
    module: ModuleType, inventory: Report, repeats: int, name: str, *, explicit: bool
) -> Report:
    # These straight-line probes execute every emitted kernel once or more
    # per invocation. Inspect the captured device nodes, not a Python counter
    # from a previous warm-up. Library GEMMs and other ATen calls may coexist.
    symbols: set[str] = set()
    counters: Report = {}
    for helper in vars(module).values():
        if not isinstance(helper, ModuleType) or not helper.__name__.startswith(
            module.__name__ + "."
        ):
            continue
        symbols.update(k for k in vars(helper) if k.startswith("_kernel_"))
        stats: Any = vars(helper).get("proofline_dispatch_stats")
        if callable(stats):
            counters.update(stats())  # Archived, instrumented publications.
    missing: list[str] = sorted(
        k for k in symbols if inventory["launches"].get(k, 0) < repeats
    )
    if missing or (explicit and not symbols):
        raise RuntimeError(
            f"{name}: expected Triton launches missing from CUDA graph: "
            f"{missing or 'no emitted kernels'}"
        )
    return counters


@torch.inference_mode()
def trial(case: Case, paths: dict[str, Path], seed: int, rounds: int) -> Report:
    from . import launches

    torch.manual_seed(seed)
    dims: dict[str, Shape] = case.operands()
    x: Tensor = torch.randn(dims["x"], device="cuda")
    other: tuple[Tensor, ...] = tuple(
        torch.randn(shape, device="cuda") / math.sqrt(shape[0])
        if name == "z" or case.family == "chain"
        else torch.randn(shape, device="cuda")
        for name, shape in dims.items()
        if name != "x"
    )
    inner: int = 8
    modules: dict[str, ModuleType] = {k: _load(path) for k, path in paths.items()}
    calls: dict[str, _Repeat] = {
        k: _Repeat(m, other, inner) for k, m in modules.items()
    }
    memory: dict[str, dict[str, int]] = {k: _peak(call, x) for k, call in calls.items()}
    probes: list[Tensor] = [torch.randn_like(x) for _ in range(4)]
    reference: nn.Module = calls["original"].net
    expected: list[tuple[Tensor, ...]] = [
        _values(reference(batch, *other)) for batch in probes
    ]
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    arms: Report = {}
    # Keep outputs and input bindings alive for the lifetime of the graphs.
    live: list[Any] = []
    for label, call in calls.items():
        module: ModuleType = modules[label]
        graph, output = measure.capture(call, x, keep_graph=True)
        live.append(output)
        graphs[label] = graph
        errors: list[Report] = []
        for batch, wanted in zip(probes, expected, strict=True):
            x.copy_(batch)
            graph.replay()
            errors.extend(
                measure.agreement(ref, actual, False)
                for ref, actual in zip(wanted, _values(output), strict=True)
            )
        inventory: Report = launches.kernel_counts(graph)
        dispatch: Report = _captured_kernels(
            module,
            inventory,
            inner,
            f"{case.name}/{label}",
            explicit=label.startswith("triton."),
        )
        arms[label] = {
            "memory": memory[label],
            "saved_temporary_bytes": memory["original"]["temporary_bytes"]
            - memory[label]["temporary_bytes"],
            "max_abs": max(v["max_abs"] for v in errors),
            "relative_l2": max(v["relative_l2"] for v in errors),
            "kernels_per_call": inventory["kernels"] / inner,
            "graph_inventory": inventory,
            "dispatch": dispatch,
        }
    for _ in range(12):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    start: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
    end: torch.cuda.Event = torch.cuda.Event(enable_timing=True)

    def clock(graph: torch.cuda.CUDAGraph, count: int) -> float:
        start.record()
        for _ in range(count):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / (count * inner)

    pilot: float = min(clock(g, 4) for g in graphs.values())
    loops: int = max(1, min(128, math.ceil(1800 / (inner * pilot))))
    rng: np.random.Generator = np.random.default_rng(seed)
    order: list[list[str]] = []
    labels: list[str] = list(paths)
    samples: dict[str, list[float]] = {k: [] for k in labels}
    rounds = math.ceil(rounds / len(labels)) * len(labels)
    for i in range(rounds):
        # Rotate a random order for a complete block: each implementation
        # occupies every position once, seeing the same data within a round.
        if i % len(labels) == 0:
            rng.shuffle(labels)
        order.append(labels.copy())
        for label in labels:
            x.copy_(probes[i % len(probes)])
            samples[label].append(clock(graphs[label], loops))
        labels.append(labels.pop(0))
    for label, readings in samples.items():
        ratios: list[float] = [
            a / b for a, b in zip(samples["original"], readings, strict=True)
        ]
        arms[label].update(
            samples_us=readings,
            median_us=median(readings),
            speedup=median(ratios),
            wins=sum(ratio > 1 for ratio in ratios),
            p90_us=float(np.quantile(readings, 0.9)),
        )
    return {
        "arms": arms,
        "seed": seed,
        "calls_per_replay": inner,
        "replays": loops,
        "rounds": rounds,
        "order": order,
    }


def _feedback(
    case: Case,
    root: Path,
    paths: dict[str, Path],
    profile: Report,
    cold: Report,
    local_choices: dict[str, str],
    arms: Report,
) -> Report:
    times: dict[str, float] = {k: v["median_us"] for k, v in arms.items()}
    peaks: dict[str, int] = {k: v["memory"]["temporary_bytes"] for k, v in arms.items()}
    site: str = cold["site"]
    fastest: str = min(times, key=times.__getitem__)
    smallest: str = min(times, key=lambda k: (peaks[k], times[k]))
    frontier: list[str] = []
    for key in sorted(times, key=lambda k: (peaks[k], times[k])):
        if not frontier or times[key] < times[frontier[-1]]:
            frontier.append(key)

    def replay(
        name: str, objective: Objective, budget: int | None = None
    ) -> tuple[str, str]:
        def rank(k: str) -> tuple[int, float]:
            if objective == "memory" or (budget is not None and peaks[k] > budget):
                return peaks[k], times[k]
            return 0, times[k]

        # A competing local fusion already includes the entire forward.
        # Only use those counters when we actually pin those siblings;
        # otherwise "original" must refer to the unmodified model.
        best: str = min(times, key=rank)
        reference: str = "local" if best == "local" else "original"
        variants: dict[str, str] = {k: k for k in times if k != "local"}
        variants["original"] = reference
        measured: Report = {
            **profile,
            "objective": objective,
            "memory_budget": budget,
            # CUDA replay has one host submission for the entire graph, so
            # the selected alternative incurs no separate Python dispatch.
            "dispatch_us": 0.0,
            "measurements": {site: {k: times[v] for k, v in variants.items()}},
            "peak_measurements": {site: {k: peaks[v] for k, v in variants.items()}},
        }
        if cold["sibling_choices"]:
            measured["choices"] = (
                local_choices
                if best == "local"
                else dict.fromkeys(cold["sibling_choices"], "original")
            )
        filename: str = "profile.json" if name == "measured" else name + "-profile.json"
        (root / filename).write_text(json.dumps(measured, indent=2) + "\n")
        decision: Report = case.export(root, name, measured, objective, budget)
        winner: str = decision["selected"]
        if winner == "original" and any(
            v != "original" for v in decision["sibling_choices"].values()
        ):
            winner = "local"
        if rank(winner) != rank(best):
            raise ValueError(
                f"{case.name}/{name}: expected {best}, got {winner}: {times=}, {peaks=}"
            )
        for path in paths[winner].glob("*.py"):
            if path.read_bytes() != (root / name / path.name).read_bytes():
                raise ValueError(
                    f"{case.name}/{name}: emitted {path.name} differs from {winner}"
                )
        return winner, reference

    latency, reference = replay("measured", "latency")
    memory, memory_reference = replay("memory", "memory")
    # Exercise an interior optimum where one exists. On a two-arm frontier
    # choose a cap between the two peaks, and on a singleton test equality.
    budget: int = (
        peaks[frontier[len(frontier) // 2]]
        if len(frontier) > 2
        else (peaks[smallest] + peaks[fastest]) // 2
    )
    bounded, budget_reference = replay("budget", "latency", budget)
    return {
        "pareto": frontier,
        "selected": latency,
        "memory_selected": memory,
        "memory_budget": budget,
        "budget_selected": bounded,
        "measured_reference": reference,
        "memory_reference": memory_reference,
        "budget_reference": budget_reference,
        "saved_vs_fastest_bytes": peaks[latency] - peaks[memory],
    }


def study(
    case: Case, parent: Path, profile: Report, seed: int, rounds: int, cpu: bool
) -> Report:
    root: Path = parent / case.name
    source: Path = root / "source"
    source.mkdir(parents=True, exist_ok=True)
    (source / "model.py").write_text(
        "import torch\nfrom torch import nn\n\nclass Program(nn.Module):\n"
        + case.forward_source()
    )
    cold: Report = case.export(root, "cold", profile)
    memory_cold: Report = case.export(root, "memory-cold", profile, "memory")
    site: str = cold["site"]
    paths: dict[str, Path] = {"original": source}
    # Ordinary local fusion now has a name inside both joint cuts, so the
    # benchmark and optimizer charge the shared tensor to the same region.
    # Other disjoint siblings can still produce a separate executable.
    local_choices: dict[str, str] = {}
    local_arm: str | None = next(
        (
            row["name"]
            for row in cold["alternatives"]
            if row["name"] in ("triton.library_gemm", "triton.library_consumers")
        ),
        None,
    )
    if cold["sibling_choices"] and local_arm is None:
        local: Report = case.export(
            root, "local", {**profile, "choices": {site: "original"}}
        )
        if any(value != "original" for value in local["sibling_choices"].values()):
            paths["local"] = root / "local"
            local_choices = local["sibling_choices"]
    # A memory query also enumerates the chains with intermediate budgets.
    for choice in memory_cold["alternatives"]:
        name: str = choice["name"]
        if name == "original" or not choice["legal"]:
            continue
        if name == cold["selected"]:
            paths[name] = root / "cold"
        else:
            # Request the alternate implementation before timing. Only real
            # samples enter the separate feedback profile below.
            label: str = "probe-" + name
            probe: Report = case.export(
                root,
                label,
                {
                    **profile,
                    "choices": {site: name},
                },
            )
            if probe["selected"] != name:
                raise ValueError(f"{case.name}: requested {name}, got {probe}")
            paths[name] = root / label
    prediction: str = cold["selected"]
    if prediction == "original" and any(
        name != "original" for name in cold["sibling_choices"].values()
    ):
        prediction = "local" if "local" in paths else local_arm or "original"
    result: Report = {
        "family": case.family,
        "shape": case.shape,
        "cold": cold,
        "memory_cold": memory_cold,
        "prediction": prediction,
    }
    if cpu:
        torch.manual_seed(seed)
        args: list[Tensor] = [
            torch.randn(shape) / math.sqrt(shape[0])
            for shape in case.operands().values()
        ]
        expected: Any = _load(source).Program()(*args)
        for path in paths.values():
            torch.testing.assert_close(
                _load(path).Program()(*args), expected, atol=1e-4, rtol=1e-4
            )
        return result
    calibration: Report = trial(case, paths, seed, rounds)
    result.update(
        _feedback(case, root, paths, profile, cold, local_choices, calibration["arms"])
    )
    heldout_paths: dict[str, Path] = {"original": source, "deployed": root / "measured"}
    labels: dict[str, str] = {result["selected"]: "deployed"}
    for key in ("memory", "budget"):
        variant: str = result[key + "_selected"]
        if variant not in labels:
            labels[variant] = key
            heldout_paths[key] = root / key
        result[key + "_heldout"] = labels[variant]
    result.update(
        calibration=calibration,
        heldout=trial(case, heldout_paths, seed + 1, rounds),
    )
    arms: Report = calibration["arms"]
    heldout: Report = result["heldout"]["arms"]
    fast: Report = heldout["deployed"]
    small: Report = heldout[result["memory_heldout"]]
    result["comparison"] = {
        "cold_vs_fastest_time_ratio": arms[prediction]["median_us"]
        / arms[result["selected"]]["median_us"],
        "cold_vs_original_time_ratio": arms[prediction]["median_us"]
        / arms["original"]["median_us"],
        "heldout_memory_vs_latency_time_ratio": median(
            a / b for a, b in zip(small["samples_us"], fast["samples_us"], strict=True)
        ),
        "heldout_memory_vs_latency_saved_bytes": fast["memory"]["temporary_bytes"]
        - small["memory"]["temporary_bytes"],
    }
    return result


def main() -> None:
    from . import run

    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", choices=CASES, default=tuple(CASES))
    parser.add_argument(
        "--rounds",
        type=int,
        default=48,
        help="Minimum rounds, rounded up to full rotations",
    )
    parser.add_argument("--seed", type=int, default=1223)
    parser.add_argument("--output", type=Path, default=run.OUT / "hardware")
    parser.add_argument(
        "--profile", type=Path, help="JSON device performance parameters"
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Exercise export and CPU reference paths only",
    )
    args: argparse.Namespace = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    profile: Report = json.loads(args.profile.read_text()) if args.profile else SM86
    run.configure()
    report: Report = {
        "profile": profile,
        "cases": {},
        "device": "cpu" if args.cpu else run._environment(),
    }
    for family in args.families:
        for shape in CASES[family]:
            case: Case = Case(family, shape)
            row: Report = study(
                case, args.output, profile, args.seed, args.rounds, args.cpu
            )
            report["cases"][case.name] = row
            (args.output / "report.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
            print(case.name, row["prediction"], end=" ")
            if not args.cpu:
                arms: Report = row["calibration"]["arms"]
                print(
                    {
                        key: (round(v["median_us"], 2), v["memory"]["temporary_bytes"])
                        for key, v in arms.items()
                    },
                    "µs, bytes →",
                    row["selected"],
                    f"{row['heldout']['arms']['deployed']['speedup']:.3f}x",
                    "memory:",
                    row["memory_selected"],
                    "budget:",
                    row["memory_budget"],
                    row["budget_selected"],
                    end="",
                )
            print(flush=True)


if __name__ == "__main__":
    main()
