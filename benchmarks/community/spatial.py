"""Evaluate C++ spatial schedules on the pinned ESPCN ×3 source and photos.

Run python -m benchmarks.community.spatial (--cpu for numerical checks).
The primary metric is synchronized eager latency, including Python tile
dispatch. --graphs additionally measures interleaved CUDA graph replays.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import re
import shlex
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from types import ModuleType
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.profiler import ProfilerActivity, profile

from . import deploy, fixtures, measure, programs, run

Record = dict[str, Any]
MIB: int = 1 << 20


@dataclass(frozen=True)
class Frame(deploy.Workload):
    height: int = 160
    width: int = 160

    @property
    def name(self) -> str:
        return f"{self.key}-b{self.batch}-{self.height}x{self.width}"

    def arguments(self) -> Record:
        return {
            "inputs": {"x": [self.batch, 1, self.height, self.width]},
            "bindings": {"scale_factor": 3, "num_channels": 1},
        }

    @property
    def caps(self) -> tuple[int, ...]:
        return (2, 8) if self == CASES["single"] else (8, 16, 32)

    def inputs(self) -> list[Tensor]:
        if (self.height, self.width) == (160, 160):
            return fixtures.inputs(run.ASSETS, self.key, self.batch)
        photos: list[Tensor] = []
        for image in fixtures.IMAGES:
            if image["label"] is not None:
                continue
            with Image.open(run.ASSETS / image["path"]) as src:
                rgb: Image.Image = src.convert("RGB").resize(
                    (3 * self.width, 3 * self.height), Image.Resampling.BICUBIC
                )
                rgb = rgb.resize((self.width, self.height), Image.Resampling.BICUBIC)
                pixels: Tensor = (
                    torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
                    .view(self.height, self.width, 3)
                    .float()
                )
            # Match the author's RGB -> Y conversion used by fixtures._image.
            r, g, b = pixels.unbind(-1)
            y: Tensor = 16 + (64.738 * r + 129.057 * g + 25.064 * b) / 256
            photos.append(y.unsqueeze(0) / 255)
        return list(torch.stack(photos).split(self.batch))


CASES: dict[str, Frame] = {
    "single": Frame("espcn", 1),
    "batch": Frame("espcn", 8),
    "hd": Frame("espcn", 1, height=360, width=640),
}


def _publish(
    frame: Frame, folder: Path, profile: Record, **query: Any
) -> tuple[Record, Record]:
    # Compare strip schedules against an unchanged source baseline. The
    # optional --graphs pass owns the separate capture and its private pool.
    files: Record = deploy._export(
        frame, folder, "torch", "", profile, cuda_graphs=False, **query
    )
    plan: Record = programs._read(folder / "plan.json")["deployment"]
    return files, plan


def _sources(frame: Frame, folder: Path, machine: Record) -> Record:
    # Let the compiler select representative schedules from local budgets.
    # Pin a pure batch split as a control for redundant halo computation.
    sizes: tuple[int, ...] = (
        (1, 2, 4, 8) if frame == CASES["single"] else (2, 8, 16, 32, 64)
    )
    requests: Record = {"latency": {}, "memory": {"objective": "memory"}}
    requests.update({f"cap-{n}": {"memory_budget": f"{n}MiB"} for n in sizes})
    # A strip can overlap the assembled result. Also sample the region
    # budgets that leave room for that output under each measured cap.
    output: int = frame.batch * frame.height * frame.width * 3**2 * 4
    for cap in frame.caps:
        requests[f"allow-output-{cap}"] = {
            "memory_budget": str(max(0, cap * MIB - output))
        }
    labels: dict[str, str] = {}
    sources: Record = {}
    site: str = ""
    for key, query in requests.items():
        artifact, plan = _publish(frame, folder / key, machine, **query)
        (decision,) = [
            row for row in plan["decisions"] if row["rule"] == "spatial_tile"
        ]
        site = decision["site"]
        label: str = decision["selected"]
        labels[key] = label
        if key == "latency" and (
            label != "original" or Path(artifact["patch"]).read_bytes()
        ):
            raise RuntimeError(f"{frame.name}: expected the unchanged latency baseline")
        if key == "memory" and label == "original":
            raise RuntimeError(f"{frame.name}: no lower-memory plan")
        option: Record = next(v for v in decision["alternatives"] if v["name"] == label)
        sources.setdefault(label, {**artifact, "policy": key, "quote": option})
        if sources[label]["patch_sha256"] != artifact["patch_sha256"]:
            raise RuntimeError(f"{label}: different code for one schedule")
    for option in decision["alternatives"]:
        label = option["name"]
        if label in sources or not label.startswith("batch_") or not option["legal"]:
            continue
        pin: Record = {**machine, "choices": {site: label}}
        artifact, _ = _publish(frame, folder / label, pin)
        sources[label] = {**artifact, "policy": label, "quote": option}
    return {"site": site, "sources": sources, "policies": labels}


def _accuracy(expected: Tensor, actual: Tensor, label: str) -> Record:
    row: Record = measure.agreement(expected, actual, classify=False)
    delta: Tensor = (expected - actual).abs()
    row["rmse"] = delta.square().mean().sqrt().item()
    row["pixels"] = delta.numel()
    match: re.Match[str] | None = re.fullmatch(r"strips_\d+x(\d+)", label)
    if match is not None:
        # Count output rows on both sides of each interior join. PixelShuffle
        # triples the row step; an off-by-one halo need not affect the rest.
        boundaries: Tensor = torch.arange(
            0, delta.size(-2), 3 * int(match[1]), device=delta.device
        )[1:]
        if boundaries.numel():
            indices: Tensor = torch.cat((boundaries - 1, boundaries))
            row["seam_max_abs"] = delta.index_select(-2, indices).max().item()
            row["joins_per_image"] = boundaries.numel()
    return row


def _convolutions(model: nn.Module, x: Tensor) -> Record:
    # Profiling can retain input references. Keep it separate from both
    # the allocator and the clocks, and count only the top-level ATen call.
    with profile(
        activities=[ProfilerActivity.CPU], record_shapes=True, with_flops=True
    ) as trace:
        model(x)
        torch.cuda.synchronize()
    shapes: list[Record] = [
        {
            "input": op.input_shapes[0],
            "weight": op.input_shapes[1],
            "calls": op.count,
            "flops": op.flops,
        }
        for op in trace.key_averages(group_by_input_shape=True)
        if op.key == "aten::conv2d"
    ]
    return {
        "calls": sum(s["calls"] for s in shapes),
        "flops": sum(s["flops"] for s in shapes),
        "shapes": shapes,
    }


def _wall(
    models: dict[str, nn.Module],
    batches: list[Tensor],
    arms: Record,
    pairs: int,
    seed: int,
) -> None:
    clocks: list[float] = []
    for label, model in models.items():
        if label == "original":
            continue
        pair: tuple[nn.Module, nn.Module] = models["original"], model

        def sample(
            side: int, x: Tensor, pair: tuple[nn.Module, nn.Module] = pair
        ) -> float:
            start: int = time.perf_counter_ns()
            output: Tensor = pair[side](x)
            torch.cuda.synchronize()
            elapsed: int = time.perf_counter_ns() - start
            del output
            return elapsed / 1e3

        for _ in range(3):
            sample(0, batches[0])
            sample(1, batches[0])
        timing: Record = measure._pairs(sample, batches, pairs, seed)
        arms[label].update(wall=timing, us=timing["candidate_us"])
        clocks.extend(p[0] for p in timing["pairs_us"])
    arms["original"]["us"] = median(clocks)


def _trial(
    frame: Frame,
    paths: dict[str, Path],
    inputs: list[Tensor],
    args: argparse.Namespace,
    *,
    replay: bool,
) -> Record:
    device: str = "cpu" if args.cpu else "cuda"
    batches: list[Tensor] = [
        x.to(device) for x in programs._batches(frame, inputs, replay)
    ]
    x: Tensor = batches[0]
    reference: nn.Module = fixtures.load(run.ASSETS, frame.key).to(device)
    models: dict[str, nn.Module] = {}
    for label, project in paths.items():
        module: ModuleType = deploy._import(
            project, fixtures.source(run.ASSETS, frame.key).stem, "_spatial"
        )
        models[label] = module.ESPCN(3).to(device).eval()
    with torch.inference_mode():
        for model in models.values():
            model(x)
    for model in models.values():
        model.load_state_dict(reference.state_dict(), strict=True)
    gc.collect()
    arms: Record = {name: {} for name in paths}
    seed: int = args.seed + int(replay)
    trial: Record = {
        "arms": arms,
        "batches": len(batches),
        "first_input_sha256": hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest(),
        "seed": seed,
    }
    with torch.inference_mode():
        if not args.cpu:
            for label, model in models.items():
                memory: Record = deploy._allocation_arm(model, x)
                arms[label].update(
                    memory=memory, peak_bytes=memory["inclusive_peak_bytes"]
                )
        expected: Tensor = torch.cat([reference(batch) for batch in batches])
        for label, model in models.items():
            arms[label]["accuracy"] = _accuracy(
                expected, torch.cat([model(batch) for batch in batches]), label
            )
        if args.cpu:
            return trial
        _wall(models, batches, arms, args.pairs, seed)
        if args.graphs and replay:
            static: Tensor = x.clone()
            graphs: dict[str, torch.cuda.CUDAGraph] = {}
            outputs: dict[str, Tensor] = {}
            graph_times: Record = {name: {} for name in paths}
            for label, model in models.items():
                graph, output = measure.capture(model, static)
                graphs[label], outputs[label] = graph, output
                observed: list[Tensor] = []
                for item in batches:
                    static.copy_(item)
                    graph.replay()
                    observed.append(output.clone())
                arms[label]["graph_accuracy"] = _accuracy(
                    expected, torch.cat(observed), label
                )
            trial["replay"] = programs._clock(
                graphs, static, batches, graph_times, args.pairs, seed
            )
            for label, timing in graph_times.items():
                arms[label]["graph"] = timing
            del graphs, outputs, graph, output
        if replay:
            for label, model in models.items():
                arms[label]["convolution"] = _convolutions(model, x)
    return trial


def _feedback(
    frame: Frame, folder: Path, study: Record, machine: Record, *, graphs: bool = False
) -> Record:
    observations: Record = {}
    phase: str = "held_out" if graphs else "calibration"
    prefix: str = "graph-" if graphs else ""
    for label, arm in study[phase]["arms"].items():
        clock: Record = arm["graph"] if graphs else arm
        observation: Record = {"us": clock["us"], "peak_bytes": arm["peak_bytes"]}
        if label != "original":
            observation["recipe"] = {"choices": {study["site"]: label}}
        observations[label] = observation
    profile: Record = {**machine, "programs": observations}
    programs._write(
        folder / ("profile-graph.json" if graphs else "profile.json"), profile
    )
    requests: Record = {"fast": {}, "small": {"objective": "memory"}}
    requests.update({f"whole-{m}": {"memory_budget": f"{m}MiB"} for m in frame.caps})
    choices: Record = {}
    for key, query in requests.items():
        files, plan = _publish(frame, folder / (prefix + key), profile, **query)
        program: Record = plan["program"]
        selected: str = program["selected"]
        source: Record = study["sources"][selected]
        if Path(files["patch"]).read_bytes() != Path(
            source["patch"]
        ).read_bytes() or programs._tree(Path(files["project"])) != programs._tree(
            Path(source["project"])
        ):
            raise RuntimeError(
                f"{frame.name}/{key}: measured and re-exported programs differ"
            )
        choices[key] = {
            **files,
            "selected": selected,
            "query": query,
            "program": program,
        }
    return choices


def _batch_control(trial: Record) -> Record | None:
    # Compare identical serial batch scheduling. The only extra split is
    # spatial; dividing the two speedups would lose within-round pairing.
    arms: Record = trial["arms"]
    tiled: list[str] = [name for name in arms if name.startswith("strips_1x")]
    if "batch_1" not in arms or not tiled:
        return None
    label: str = min(tiled, key=lambda name: arms[name]["graph"]["us"])
    baseline: np.ndarray = np.asarray(arms["batch_1"]["graph"]["samples_us"])
    candidate: np.ndarray = np.asarray(arms[label]["graph"]["samples_us"])
    ratios: np.ndarray = baseline / candidate
    blocks: np.ndarray = ratios.reshape(-1, len(arms))
    draws: np.ndarray = np.random.default_rng(trial["seed"]).integers(
        len(blocks), size=(5000, len(blocks))
    )
    bootstrap: np.ndarray = np.median(blocks[draws].reshape(len(draws), -1), axis=1)
    return {
        "reference": "batch_1",
        "candidate": label,
        "paired_speedup": float(np.median(ratios)),
        "bootstrap_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "wins": int(np.count_nonzero(ratios > 1)),
        "rounds": len(ratios),
    }


def _case(frame: Frame, folder: Path, args: argparse.Namespace) -> Record:
    machine: Record = programs._read(programs.PROFILE)
    study: Record = _sources(frame, folder, machine)
    study["source"] = str(frame.project)
    paths: dict[str, Path] = {
        name: Path(v["project"]) for name, v in study["sources"].items()
    }
    print(f"{frame.name}: {list(paths)}", flush=True)
    images: list[Tensor] = frame.inputs()
    study["calibration"] = _trial(frame, paths, images, args, replay=False)
    if not args.cpu:
        study["choices"] = _feedback(frame, folder, study, machine)
        for choice in study["choices"].values():
            paths[choice["selected"]] = Path(choice["project"])
        print(
            f"{frame.name}: timed {len(paths)} programs; recompilation matches",
            flush=True,
        )
    study["held_out"] = _trial(frame, paths, images, args, replay=True)
    if args.graphs and not args.cpu:
        study["graph_choices"] = _feedback(frame, folder, study, machine, graphs=True)
        study["batch_control"] = _batch_control(study["held_out"])
    return study


def _command(row: Record, root: Path) -> list[str]:
    request: Record = row["sources"]["original"]["request"]
    dims: str = ",".join(map(str, request["inputs"]["x"]))
    cap: str = next(
        item["query"]["memory_budget"]
        for item in reversed(row["choices"].values())
        if "memory_budget" in item["query"]
    )
    source: str = shlex.quote(row["source"])
    return [
        "",
        f"Reapply the {cap} cap from the checkout:",
        "",
        "```sh",
        (
            f".venv/bin/proofline source optimize {source} --root {source} "
            f"--entry ESPCN --input x={dims} --frozen --backend torch "
            "--semantics numerical --bind scale_factor=3 --bind num_channels=1 "
            f"--profile {shlex.quote(str(root / 'profile.json'))} --memory-budget {cap} "
            f"--emit-source {shlex.quote(str(root / 'cli/project'))} "
            f"--emit-patch {shlex.quote(str(root / 'cli/model.patch'))} "
            f"-o {shlex.quote(str(root / 'cli/plan.json'))}"
        ),
        "```",
    ]


def _summary(report: Record, out: Path) -> None:
    lines: list[str] = [
        "# ESPCN ×3 · whole-image inference",
        "",
        f"{report['environment'].get('gpu', 'CPU parity')} · PyTorch {report['environment']['torch']} · FP32.",
        "",
        "Calibration uses alternating photos. Replays below use the remaining photos, or a horizontal flip for a full eight-image batch. The output remains on-device. Each patch was applied at a fresh project root and compared byte for byte to the direct export.",
        "",
        "Work is the modeled arithmetic ratio to the original. Conv work counts dense FLOPs at the shapes seen by ATen in a separate profiler pass. Eager wall latency includes Python and CUDA completion. Speedups compare matched pairs against their respective original, with 95% block-bootstrap intervals. Peak is the maximum of three warmed single-forward PyTorch allocations above the post-reload baseline, including output. Seam error covers the output rows immediately before and after each strip boundary.",
        "",
        "[Full observations](report.json)",
    ]
    for name, row in report["cases"].items():
        base: float = row["sources"]["original"]["quote"]["cost"]["work"]
        arms: Record = row["held_out"]["arms"]
        lines += [
            "",
            f"## {name}",
            "",
            "| Schedule | Work | Conv work | Conv calls | Eager ms | Paired speed [95%] | Graph ms | Regional estimate MiB | Peak MiB | Output MiB | Peak − output MiB | Max abs | Seam max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for label, arm in arms.items():
            source: Record = row["sources"][label]
            work: float = source["quote"]["cost"]["work"] / base
            trace: str = "— | —"
            if "convolution" in arm:
                ratio: float = (
                    arm["convolution"]["flops"]
                    / arms["original"]["convolution"]["flops"]
                )
                trace = f"{ratio:.3f}× | {arm['convolution']['calls']:,}"
            region: str = f"{source['quote']['peak_bytes'] / MIB:.3f}"
            wall: str = f"— | — | — | {region} | — | — | —"
            if "us" in arm:
                speed: str = "1.000×"
                if "wall" in arm:
                    stats: Record = arm["wall"]
                    lo, hi = stats["bootstrap_95"]
                    speed = f"{stats['paired_speedup']:.3f}× [{lo:.3f}, {hi:.3f}]"
                memory: Record = arm["memory"]
                graph: str = (
                    f"{arm['graph']['us'] / 1000:.3f}" if "graph" in arm else "—"
                )
                wall = f"{arm['us'] / 1000:.3f} | {speed} | {graph} | {region} | {arm['peak_bytes'] / MIB:.3f} | {memory['output_bytes'] / MIB:.3f} | {memory['temporary_bytes'] / MIB:.3f}"
            parity: Record = arm["accuracy"]
            seam: str = (
                f"{parity['seam_max_abs']:.3g}" if "seam_max_abs" in parity else "—"
            )
            lines.append(
                f"| [{label}]({name}/{source['policy']}/plan.json) | {work:.3f}× | {trace} | {wall} | {parity['max_abs']:.3g} | {seam} |"
            )
        if "choices" in row:
            lines += [
                "",
                f"[Reusable profile]({name}/profile.json) · Each native winner reproduced the measured patch and project.",
                "",
                "| Policy | Selected | Calibration MiB | Fits | New inputs MiB | Artifacts |",
                "|---|---|---:|---|---:|---|",
            ]
            for key, choice in row["choices"].items():
                label = choice["selected"]
                selected: Record = choice["program"]
                path: str = f"{name}/{key}"
                fits: str = (
                    str(selected["feasible"])
                    if choice["query"].get("memory_budget")
                    else "—"
                )
                lines.append(
                    f"| {key} | {label} | {selected['peak_bytes'] / MIB:.3f} | {fits} | {arms[label]['peak_bytes'] / MIB:.3f} | [plan]({path}/plan.json) · [project]({path}/project/) · [patch]({path}/optimized.patch) |"
                )
            lines += _command(row, out / name)
        if "graph_choices" in row:
            lines += [
                "",
                f"[Graph profile]({name}/profile-graph.json) · Selection on the replay sample. Times are CUDA graph medians. Peaks use the same eager allocation metric; graph-private pools are separate.",
                "",
                "| Graph policy | Selected | Graph ms | Paired speed [95%] | Peak MiB | Fits | Artifacts |",
                "|---|---|---:|---|---:|---|---|",
            ]
            for key, choice in row["graph_choices"].items():
                label = choice["selected"]
                selected = choice["program"]
                timing: Record = arms[label]["graph"]
                lo, hi = timing["bootstrap_95"]
                path = f"{name}/graph-{key}"
                fits = (
                    str(selected["feasible"])
                    if "memory_budget" in choice["query"]
                    else "—"
                )
                lines.append(
                    f"| {key} | {label} | {timing['us'] / 1000:.3f} | {timing['paired_speedup']:.3f}× [{lo:.3f}, {hi:.3f}] | {selected['peak_bytes'] / MIB:.3f} | {fits} | [plan]({path}/plan.json) · [project]({path}/project/) · [patch]({path}/optimized.patch) |"
                )
            if control := row.get("batch_control"):
                lo, hi = control["bootstrap_95"]
                lines += [
                    "",
                    (
                        f"Same batch cut, adding the fastest sampled spatial split: {control['reference']} → "
                        f"{control['candidate']}, {control['paired_speedup']:.4f}× "
                        f"[{lo:.4f}, {hi:.4f}], {control['wins']}/{control['rounds']} paired graph wins."
                    ),
                ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1223)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--output", type=Path)
    args: argparse.Namespace = parser.parse_args()
    if args.pairs < 4 or args.pairs % 4:
        parser.error("--pairs must be a positive multiple of four")
    run.configure()
    fixtures.prepare(run.ASSETS, ["espcn"])
    out: Path = args.output or run.OUT / ("spatial-cpu" if args.cpu else "spatial")
    report: Record = {
        "cpu": args.cpu,
        "graphs": args.graphs and not args.cpu,
        "pairs": 0 if args.cpu else args.pairs,
        "seed": args.seed,
        "environment": {"torch": str(torch.__version__)}
        if args.cpu
        else run._environment(),
        "upstream": fixtures.MODELS["espcn"],
        "cases": {},
    }
    for key in args.cases:
        frame: Frame = CASES[key]
        report["cases"][frame.name] = _case(frame, out / frame.name, args)
        programs._write(out / "report.json", report)
        _summary(report, out)
    print(out / "summary.md")


if __name__ == "__main__":
    main()
