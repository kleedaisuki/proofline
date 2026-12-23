"""Calibrate complete training programs, publish native winners and replay them.

Run python -m benchmarks.community.train_programs on CUDA. The CPU smoke path
uses the original, budget and memory observations of a prior rematerialize run.
It never substitutes saved tensors or CPU timings for a CUDA allocation peak.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import math
import shlex
import time
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.profiler import ProfilerActivity, profile
from torch.utils.checkpoint import set_checkpoint_early_stop

import proofline._native
from proofline.source import SourceSession, compile_files

from . import deploy, fixtures, programs, run
from . import rematerialize as train

Record = dict[str, Any]
ROOT: Path = run.OUT / "train-programs"
BUDGETS_MIB: dict[str, tuple[int, int]] = {"stories": (112, 128), "mlp": (384, 512)}


def _publish(
    w: train.Workload, folder: Path, request: Record, session: SourceSession
) -> Record:
    folder.mkdir(parents=True, exist_ok=True)
    project: Path = folder / "project"
    patch: Path = folder / "optimized.patch"
    doc: Record = compile_files(
        w.source,
        session=session,
        root=w.source.parent,
        project_root=w.source.parent,
        emit_source=project,
        emit_patch=patch,
        **request,
    )
    programs._write(folder / "plan.json", doc)
    deploy._verify_patch(w.source.parent, project, patch)
    return {
        "project": str(project),
        "patch": str(patch),
        "patch_sha256": run._digest(patch),
        "tree": programs._tree(project),
        "reuse": session.stats,
    }


def _frontier(
    w: train.Workload, folder: Path, request: Record, machine: Record
) -> Record:
    # Discover the site's own identity and alternatives without publishing
    # the default winner twice. Each recipe pins a cut, never a budget.
    session: SourceSession = SourceSession()
    doc: Record = compile_files(
        w.source, root=w.source.parent, profile=machine, session=session, **request
    )
    programs._write(folder / "frontier.json", doc)
    choice: Record
    (choice,) = (
        row
        for row in doc["deployment"]["decisions"]
        if row["rule"] == "activation_checkpoint"
        and row["symbol"].endswith(request["entry"] + ".forward")
    )
    sources: Record = {}
    for arm in choice["alternatives"]:
        if not arm["legal"]:
            continue
        name: str = arm["name"]
        pin: dict[str, str] = {choice["site"]: name}
        profile: Record = {**machine, "choices": {**machine["choices"], **pin}}
        out: Path = folder / "arms" / name
        artifact: Record = _publish(w, out, {**request, "profile": profile}, session)
        plan: Record = programs._read(out / "plan.json")["deployment"]
        actual: str = next(
            d["selected"] for d in plan["decisions"] if d["site"] == choice["site"]
        )
        if actual != name or (
            name == "original" and Path(artifact["patch"]).read_bytes()
        ):
            raise RuntimeError(f"{out}: expected {name}, published {actual}")
        sources[name] = {
            **artifact,
            "region_bytes": arm["cost"]["peak_bytes"],
            "saved_bytes": arm["cost"]["saved_activation_bytes"],
            "recipe": {"choices": pin},
        }
    return sources


def _clock(
    w: train.Workload, paths: dict[str, Path], arms: Record, rounds: int, seed: int
) -> list[list[str]]:
    # The clock shares the GPU between models. The allocator pass measures
    # one resident model and its inputs separately from this paired clock.
    models: dict[str, nn.Module] = {k: w.instantiate(path) for k, path in paths.items()}
    for i in range(4):
        for model in models.values():
            train._wall_us(w, model, seed + i)
    labels: list[str] = list(models)
    width: int = len(labels)
    rng: np.random.Generator = np.random.default_rng(seed)
    order: list[list[str]] = []
    samples: dict[str, list[float]] = {k: [] for k in models}
    # Every arm sees each position once per block and the same dropout seed per round.
    for i in range(math.ceil(rounds / width) * width):
        if i % width == 0:
            rng.shuffle(labels)
        order.append(labels.copy())
        for name in labels:
            samples[name].append(train._wall_us(w, models[name], seed + 4 + i))
        labels.append(labels.pop(0))
    blocks: int = len(order) // width
    draws: np.ndarray = rng.integers(blocks, size=(5000, blocks))
    for name, times in samples.items():
        ratio: np.ndarray = np.asarray(samples["original"]) / np.asarray(times)
        boot: np.ndarray = np.median(
            ratio.reshape(blocks, width)[draws].reshape(len(draws), -1), axis=1
        )
        arms[name].update(
            samples_us=times,
            us=median(times),
            paired_speedup=float(np.median(ratio)),
            bootstrap_95=np.quantile(boot, [0.025, 0.975]).tolist(),
        )
    return order


def _digest(tensor: Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().data).hexdigest()


def _trace(w: train.Workload, model: nn.Module, seed: int, path: Path) -> Record:
    # A host operator can enter autograd's save hook and short-circuit before
    # its GPU kernel is dispatched. Join actual launches to input dimensions.
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True
    ) as profiler:
        train._wall_us(w, model, seed)
    profiler.export_chrome_trace(str(path))
    events: list[Record] = programs._read(path)["traceEvents"]
    ops: dict[int, str] = {}
    for event in events:
        if event.get("cat") == "cpu_op":
            args: Record = event["args"]
            op: str = event["name"]
            if op == "aten::addmm":
                op = "expand" if args["Input Dims"][0] == [1024] else "project"
            ops[args["External id"]] = op
    kernels: list[Record] = [e for e in events if e.get("cat") == "kernel"]
    if not kernels:
        raise RuntimeError(
            f"No CUDA kernel activity in {path}; check CUPTI availability"
        )
    names: list[str] = [ops.get(e["args"].get("External id"), "other") for e in kernels]
    return {
        "trace": str(path),
        "host_entries": dict(Counter(ops.values())),
        "cuda_launches": dict(Counter(names)),
        "cuda_kernel_us": {
            name: sum(e["dur"] for e, n in zip(kernels, names) if n == name)
            for name in set(names)
        },
        "kernels": dict(Counter(e["name"] for e in kernels)),
    }


def _diagnose(out: Path, args: argparse.Namespace) -> None:
    """Separate the number of replayed blocks from the number of GEMM launches."""
    plan: Record = programs._read(out / "report.json")["cases"]["mlp"]
    folder: Path = out / "diagnosis"
    folder.mkdir(parents=True, exist_ok=True)
    environment: Record = run._environment()
    w: train.Workload = train._workload("mlp", folder, args)
    sources: Record = plan["sources"]
    if programs._tree(w.source.parent) != sources["original"]["tree"]:
        raise RuntimeError("The MLP source has changed since calibration")
    paths: dict[str, Path] = {}
    arms: Record = {}
    ref: train.Snapshot = train._snapshot(
        w, w.instantiate(Path(sources["original"]["project"])), args.seed
    )
    for schedule, name in (
        ("pairs", "checkpoint_0_2_2_4_4_6"),
        ("singles", "checkpoint_0_1_1_2_2_3_3_4_4_5_5_6_6_7"),
    ):
        project: Path = Path(sources[name]["project"])
        if programs._tree(project) != sources[name]["tree"]:
            raise RuntimeError(f"Measured source changed: {project}")
        for enabled in (True, False):
            label: str = schedule + ("-early" if enabled else "-full")
            paths[label] = project
            arm: Record = {
                "name": name,
                "early_stop": enabled,
                "wall_us": [],
                "stream_us": [],
                "submit_us": [],
            }
            with set_checkpoint_early_stop(enabled):
                snapshot: train.Snapshot = train._observe(w, project, args.seed, arm)
                arm["parity"] = train._parity(ref, snapshot)
                model: nn.Module = w.instantiate(project)
                for i in range(3):
                    train._wall_us(w, model, args.seed + i)
                arm.update(_trace(w, model, args.seed, folder / f"{label}.json"))
                del model
            arms[label] = arm
            print(label, arm["cuda_launches"], flush=True)
    models: dict[str, nn.Module] = {
        label: w.instantiate(p) for label, p in paths.items()
    }
    start: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
    end: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
    labels: list[str] = list(models)
    order: list[list[str]] = []
    rng: np.random.Generator = np.random.default_rng(args.seed)
    for i in range(-8, math.ceil(args.rounds / 4) * 4):
        if i % 4 == 0:
            rng.shuffle(labels)
        if i >= 0:
            order.append(labels.copy())
        for label in labels:
            arm = arms[label]
            model = models[label]
            w.reset(model, args.seed + i + 8)
            torch.cuda.synchronize()
            with set_checkpoint_early_stop(arm["early_stop"]):
                before: int = time.perf_counter_ns()
                start.record()
                output, loss = w.forward(model)
                loss.backward()
                end.record()
                submit: int = time.perf_counter_ns()
                end.synchronize()
                after: int = time.perf_counter_ns()
                del output, loss
            if i >= 0:
                arm["wall_us"].append((after - before) / 1e3)
                arm["stream_us"].append(start.elapsed_time(end) * 1e3)
                arm["submit_us"].append((submit - before) / 1e3)
        labels.append(labels.pop(0))
    experiments: Record = {}
    blocks: int = len(order) // 4
    draws: np.ndarray = rng.integers(blocks, size=(5000, blocks))
    for mode in ("early", "full"):
        comparison: Record = {}
        for clock in ("wall_us", "stream_us", "submit_us"):
            ratios: np.ndarray = np.asarray(arms["pairs-" + mode][clock]) / np.asarray(
                arms["singles-" + mode][clock]
            )
            bootstrap: np.ndarray = np.median(
                ratios.reshape(blocks, 4)[draws].reshape(len(draws), -1), axis=1
            )
            comparison[clock] = {
                "paired_ratio": float(np.median(ratios)),
                "wins": int((ratios > 1).sum()),
                "bootstrap_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            }
        experiments[mode] = comparison
    programs._write(
        folder / "report.json",
        {
            "arms": arms,
            "order": order,
            "seed": args.seed,
            "environment": environment,
            "pairs_over_singles": experiments,
        },
    )
    print(experiments)


def _trial(w: train.Workload, paths: dict[str, Path], seed: int, rounds: int) -> Record:
    arms: Record = {k: {} for k in paths}
    trial: Record = {
        "seed": seed,
        "arms": arms,
        "input_sha256": _digest(w.x),
        "target_sha256": _digest(w.target),
    }
    reference: train.Snapshot
    for name in ("original", *(label for label in paths if label != "original")):
        arm: Record = arms[name]
        snapshot: train.Snapshot
        if w.x.is_cuda:
            snapshot = train._observe(w, paths[name], seed, arm)
            arm["peak_bytes"] = max(
                s["step_peak"] for s in arm["allocated_samples_bytes"]
            )
        else:
            snapshot = train._snapshot(w, w.instantiate(paths[name]), seed)
        if name == "original":
            reference = snapshot
        else:
            arm["parity"] = train._parity(reference, snapshot)
        arm["loss"] = snapshot["loss"].item()
    if w.x.is_cuda:
        gc.collect()
        trial["order"] = _clock(w, paths, arms, rounds, seed)
    return trial


def _archived(key: str, w: train.Workload, sources: Record) -> Record:
    # Reuse only measured, identical patches. Pool both original baselines.
    archive: Record = programs._read(run.OUT / "rematerialize/cuda/report.json")[
        "cases"
    ][key]
    variants: Record = archive["variants"]
    if archive["source_sha256"] != run._digest(w.source):
        raise RuntimeError(f"{key}: upstream source changed; rerun rematerialize")
    observations: Record = {}
    controls: list[float] = []
    for label in ("memory", "budget"):
        row: Record = variants[label]
        name: str = row["selected"]
        if row["patch_sha256"] != sources[name]["patch_sha256"]:
            raise RuntimeError(f"{key}/{name}: patch changed; rerun rematerialize")
        controls.extend(pair[0] for pair in row["paired_wall"]["pairs_us"])
        observations[name] = {
            "us": row["paired_wall"]["candidate_us"],
            "peak_bytes": max(s["step_peak"] for s in row["allocated_samples_bytes"]),
        }
    observations["original"] = {
        "us": median(controls),
        "peak_bytes": max(
            s["step_peak"] for s in variants["original"]["allocated_samples_bytes"]
        ),
    }
    return observations


def _choices(
    key: str, w: train.Workload, folder: Path, request: Record, sources: Record
) -> Record:
    profile: Record = programs._read(folder / "profile.json")
    minimum: int = min(row["peak_bytes"] for row in profile["programs"].values())
    queries: Record = {
        "latency": {"objective": "latency"},
        "memory": {"objective": "memory"},
    }
    for cap in BUDGETS_MIB[key]:
        queries[f"cap-{cap}"] = {"memory_budget": f"{cap}MiB"}
    queries["below-minimum"] = {"memory_budget": minimum - 1}
    choices: Record = {}
    session: SourceSession = SourceSession()
    for policy, query in queries.items():
        out: Path = folder / policy
        artifact: Record = _publish(
            w, out, {**request, "profile": profile, **query}, session
        )
        decision: Record = programs._read(out / "plan.json")["deployment"]["program"]
        selected: str = decision["selected"]
        source: Record = sources[selected]
        if (
            artifact["tree"] != source["tree"]
            or Path(artifact["patch"]).read_bytes()
            != Path(source["patch"]).read_bytes()
        ):
            raise RuntimeError(
                f"{out}: native re-export differs from measured {selected}"
            )
        choices[policy] = {
            **artifact,
            "query": query,
            "selected": selected,
            "matches_measured": True,
            "program": decision,
        }
    return choices


def _case(key: str, folder: Path, args: argparse.Namespace) -> Record:
    folder.mkdir(parents=True, exist_ok=True)
    w: train.Workload = train._workload(key, folder, args)
    machine: Record = train._profile(programs.PROFILE)
    request: Record = {
        "stage": "optimize",
        "training": True,
        "semantics": "algebraic",
        "backend": "torch",
        "dtype": "fp32",
        **w.arguments,
    }
    sources: Record = _frontier(w, folder, request, machine)
    paths: dict[str, Path] = {
        name: Path(row["project"]) for name, row in sources.items()
    }
    print(f"{key}: {len(sources)} published training programs", flush=True)
    calibration: Record
    if args.cpu:
        calibration = {"arms": _archived(key, w, sources)}
        paths = {name: paths[name] for name in calibration["arms"]}
    else:
        calibration = _trial(w, paths, args.seed, args.rounds)
    measured: Record = {}
    for name, arm in calibration["arms"].items():
        measured[name] = {"us": arm["us"], "peak_bytes": arm["peak_bytes"]}
        if name != "original":
            measured[name]["recipe"] = sources[name]["recipe"]
    programs._write(folder / "profile.json", {**machine, "programs": measured})
    row: Record = {
        "source": str(w.source),
        "request": request,
        "sources": sources,
        "calibration": calibration,
        "weights_sha256": {
            name: _digest(value) for name, value in w.original.state_dict().items()
        },
    }
    programs._write(folder / "calibration.json", row)
    choices: Record = _choices(key, w, folder, request, sources)
    for choice in choices.values():
        paths[choice["selected"]] = Path(choice["project"])
    print(f"{key}: selected {[c['selected'] for c in choices.values()]}", flush=True)
    # Preserve token/target correspondence, model weights, storage and dimensions.
    with torch.no_grad():
        w.x.copy_(w.x.roll(1, 0))
        w.target.copy_(w.target.roll(1, 0))
    held: Record = _trial(w, paths, args.seed + 100_000, args.rounds)
    row.update(choices=choices, held_out=held)
    return row


def _command(row: Record, folder: Path, cap: int) -> str:
    request: Record = row["request"]
    cmd: list[str] = [
        ".venv/bin/proofline",
        "source",
        "optimize",
        row["source"],
        "--entry",
        request["entry"],
        "--training",
        "--backend",
        "torch",
        "--dtype",
        "fp32",
        "--semantics",
        "algebraic",
    ]
    for name, arg in request["inputs"].items():
        cmd += ["--input", f"{name}={','.join(map(str, arg['shape']))}:{arg['dtype']}"]
    for name, value in request["bindings"].items():
        cmd += ["--bind", f"{name}={value}"]
    cmd += [
        "--profile",
        str(folder / "profile.json"),
        "--memory-budget",
        f"{cap}MiB",
        "--emit-source",
        str(folder / "cli/project"),
        "--emit-patch",
        str(folder / "cli/model.patch"),
        "-o",
        str(folder / "cli.json"),
    ]
    return shlex.join(cmd)


def _summary(report: Record, out: Path) -> None:
    cpu: bool = report["cpu"]
    command: list[str] = [
        ".venv/bin/python",
        "-m",
        "benchmarks.community.train_programs",
        "--rounds",
        str(report["rounds"]),
        "--seed",
        str(report["seed"]),
        "--output",
        str(out),
    ]
    if cpu:
        command.append("--cpu")
    if list(report["cases"]) != list(BUDGETS_MIB):
        command += ["--models", *report["cases"]]
    lines: list[str] = [
        "# Whole-step training feedback",
        "",
        "CPU smoke: three archived CUDA observations per model from rematerialize; no CPU numbers enter the profiles."
        if cpu
        else f"{report['environment']['gpu']} · {report['environment']['torch']} · eager FP32, TF32 off.",
        "",
        (
            "Peak is the maximum of three warmed, single-model PyTorch CUDA allocated peaks across forward, loss and backward. "
            "Times are synchronized wall medians in a separate rotating, paired experiment. The static region column excludes "
            "common endpoints, parameters and unrelated layers. Replays use a new dropout seed and shifted batch positions."
        ),
        "",
        (
            "[Raw report](report.json). Each measured source and every republished program is checked against its applied patch. "
            "Each winner also matches its calibrated project and patch byte for byte."
        ),
    ]
    for key, row in report["cases"].items():
        arms: Record = row["calibration"]["arms"]
        held: Record = row["held_out"]["arms"]
        errors: list[float] = [
            value
            for arm in held.values()
            if "parity" in arm
            for value in arm["parity"]["max_abs"].values()
        ]
        lines += [
            "",
            f"## {key}: [machine profile]({key}/profile.json)",
            "",
            f"Replay maximum absolute error across outputs, loss, gradients and SGD updates: {max(errors):.3g}.",
            "",
            "| Program | Region MiB | Step MiB | Step ms | New step MiB | New step ms | Paired speed on replay |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, arm in arms.items():
            replay: Record = held[name]
            replay_text: str = "— | — | —"
            if not cpu:
                replay_text = f"{replay['peak_bytes'] / 2**20:.2f} | {replay['us'] / 1000:.2f} | {replay['paired_speedup']:.3f}×"
            region: float = row["sources"][name]["region_bytes"] / 2**20
            lines.append(
                f"| [{name}]({key}/arms/{name}/plan.json) | {region:.2f} | {arm['peak_bytes'] / 2**20:.2f} | {arm['us'] / 1000:.2f} | {replay_text} |"
            )
        lines += [
            "",
            "| Request | Native choice | Calibrated MiB | Fits | Published artifacts |",
            "|---|---|---:|---|---|",
        ]
        for policy, item in row["choices"].items():
            selected: str = item["selected"]
            path: str = f"{key}/{policy}"
            fits: str = (
                str(item["program"]["feasible"])
                if "memory_budget" in item["query"]
                else "—"
            )
            lines.append(
                f"| [{policy}]({path}/plan.json) | {selected} | {arms[selected]['peak_bytes'] / 2**20:.2f} | {fits} | [project]({path}/project/) · [patch]({path}/optimized.patch) |"
            )
        lines += [
            "",
            "Recompile from the original source at the larger intermediate cap:",
            "",
            "~~~sh",
            _command(row, out / key, BUDGETS_MIB[key][-1]),
            "~~~",
        ]
    lines += [
        "",
        "## Reproduce from the checkout",
        "",
        "~~~sh",
        'export PYTHONPATH="$PWD/.temp/community-deps:$PWD"',
        shlex.join(command),
        "~~~",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", choices=BUDGETS_MIB, default=list(BUDGETS_MIB)
    )
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1223)
    mode: argparse._MutuallyExclusiveGroup = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu", action="store_true")
    mode.add_argument(
        "--summary-only",
        action="store_true",
        help="Render an existing --output/report.json without training or GPU work",
    )
    mode.add_argument(
        "--diagnose",
        action="store_true",
        help="Profile two published MLP plans with and without early stop",
    )
    parser.add_argument("--output", type=Path)
    parser.set_defaults(batch=16, sequence=256, rows=8192, depth=8, width=256)
    args: argparse.Namespace = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    out: Path = args.output or (ROOT / "cpu" if args.cpu else ROOT)
    if args.summary_only:
        _summary(programs._read(out / "report.json"), out)
        print(out / "summary.md")
        return
    run.configure()
    if args.diagnose:
        _diagnose(out, args)
        return
    report: Record = {
        "cpu": args.cpu,
        "rounds": args.rounds,
        "seed": args.seed,
        "environment": {
            "device": "cpu",
            "torch": str(torch.__version__),
            "proofline_native_sha256": run._digest(Path(proofline._native.__file__)),
        }
        if args.cpu
        else run._environment(),
        "upstream": fixtures.MODELS["stories"] if "stories" in args.models else {},
        "cases": {},
    }
    for key in args.models:
        report["cases"][key] = _case(key, out / key, args)
        programs._write(out / "report.json", report)
    _summary(report, out)
    print(out / "summary.md")


if __name__ == "__main__":
    main()
