"""Measure complete source exports, recompile with native feedback and replay on new inputs.

Run python -m benchmarks.community.programs after deploy's auto, auto-memory and
auto-budget runs. --cpu exercises export and numerical parity using their archived
CUDA observations, in a separate directory. Program selection lives in C++.
--phase reissue refreshes a saved run's recipes and exports without timing models.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from proofline.source import SourceSession, compile_files

from . import deploy, fixtures, measure, run
from .deploy import Workload

Record = dict[str, Any]
FOLDERS: dict[str, str] = {
    "fast": "auto",
    "small": "auto-memory",
    "budget": "auto-budget",
}
BUDGET: int = 1 << 20
RECIPES: dict[str, Record] = {
    "fast": {"objective": "latency"},
    "small": {"objective": "memory"},
    "budget": {"memory_budget": BUDGET},
}
PROFILE: Path = Path(__file__).with_name("rtx3070ti-laptop.json")


def _read(path: Path) -> Record:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: Record) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _tree(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): run._digest(path)
        for path in root.rglob("*")
        if path.is_file() and not {".git", "__pycache__"}.intersection(path.parts)
    }


def _sources(w: Workload, reports: Record) -> Record:
    # Canonicalize by the actual unified diff, including helpers. A zero-byte
    # patch really is the original model and gets just one timing slot.
    unique: dict[bytes, str] = {b"": "original"}
    programs: Record = {
        "original": {
            "project": str(w.project),
            "patch_sha256": hashlib.sha256(b"").hexdigest(),
        }
    }
    aliases: dict[str, str] = {}
    checkpoint: Path = (
        run.OUT / "cora-42.pt"
        if w.key == "cora"
        else run.ASSETS / "mnist/best.pt"
        if w.key == "mnist"
        else run.ASSETS / fixtures.MODELS[w.key]["weights"]["path"]
    )
    digest: str = run._digest(checkpoint)
    for name, report in reports.items():
        row: Record = report["cases"][w.name]
        patch: Path = Path(row["patch"])
        data: bytes = patch.read_bytes()
        if row["checkpoint_sha256"] != digest or row["patch_sha256"] != run._digest(
            patch
        ):
            raise RuntimeError(
                f"{name}/{w.name}: checkpoint or patch changed; rerun deploy"
            )
        deploy._verify_patch(w.project, Path(row["project"]), patch)
        aliases[name] = unique.setdefault(data, name)
        if aliases[name] == name:
            programs[name] = {k: row[k] for k in ("project", "patch", "patch_sha256")}
    return {
        "checkpoint_sha256": digest,
        "request": reports["fast"]["cases"][w.name]["request"],
        "sources": programs,
        "aliases": aliases,
    }


def _batches(w: Workload, batches: list[Tensor], held_out: bool) -> list[Tensor]:
    if len(batches) > 1:
        return batches[int(held_out) :: 2]
    if not held_out:
        return batches
    # Full-graph and full-gallery cases have just one batch. Keep the same
    # shape, changing feature assignment or flipping every image horizontally.
    x: Tensor = batches[0]
    return [x.roll(1, 0) if w.key == "cora" else x.flip(-1)]


def _clock(
    graphs: dict[str, torch.cuda.CUDAGraph],
    x: Tensor,
    batches: list[Tensor],
    arms: Record,
    rounds: int,
    seed: int,
) -> Record:
    for _ in range(20):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    start: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
    end: torch.cuda.Event = torch.cuda.Event(enable_timing=True)

    def time_us(label: str, count: int) -> float:
        current: torch.cuda.CUDAGraph = graphs[label]
        start.record()
        for _ in range(count):
            current.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / count

    labels: list[str] = list(graphs)
    pilot: float = min(time_us(label, 5) for label in labels)
    repeats: int = min(128, max(2, math.ceil(2500 / pilot)))
    rng: np.random.Generator = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {label: [] for label in labels}
    order: list[list[str]] = []
    # Within each block every program sees every position once. Rotate a
    # random permutation; all programs in a round consume the very same data.
    width: int = len(labels)
    for i in range(math.ceil(rounds / width) * width):
        if i % width == 0:
            rng.shuffle(labels)
        order.append(labels.copy())
        for label in labels:
            x.copy_(batches[i % len(batches)])
            samples[label].append(time_us(label, repeats))
        labels.append(labels.pop(0))
    blocks: int = len(order) // width
    draws: np.ndarray = rng.integers(blocks, size=(5000, blocks))
    for label, times in samples.items():
        ratios: np.ndarray = np.asarray(samples["original"]) / np.asarray(times)
        grouped: np.ndarray = ratios.reshape(blocks, width)
        boot: np.ndarray = np.median(grouped[draws].reshape(len(draws), -1), axis=1)
        arms[label].update(
            samples_us=times,
            us=median(times),
            paired_speedup=float(np.median(ratios)),
            bootstrap_95=np.quantile(boot, [0.025, 0.975]).tolist(),
        )
    return {"seed": seed, "calls_per_sample": repeats, "order": order}


def _trial(
    w: Workload,
    projects: dict[str, Path],
    *,
    cpu: bool,
    held_out: bool,
    rounds: int,
    seed: int,
) -> Record:
    # Build modules outside inference_mode so checkpoint reloads can update
    # parameters and framework version counters in the ordinary way.
    reference, first, inputs = deploy._models(
        w, projects["original"], "cpu" if cpu else "cuda"
    )
    batches: list[Tensor] = _batches(w, inputs, held_out)
    models: dict[str, nn.Module] = {"original": first}
    for label, project in projects.items():
        if label != "original":
            models[label] = deploy._models(w, project, "cpu" if cpu else "cuda")[1]
    with torch.inference_mode():
        for _ in range(3):
            for model in models.values():
                model(batches[0])
    for model in models.values():
        model.load_state_dict(reference.state_dict(), strict=True)
    gc.collect()
    arms: Record = {label: {} for label in models}
    trial: Record = {
        "arms": arms,
        "input": list(batches[0].shape),
        "batches": len(batches),
        "first_input_sha256": hashlib.sha256(
            batches[0].cpu().numpy().tobytes()
        ).hexdigest(),
    }
    with torch.inference_mode():
        if not cpu:
            # Same post-load baseline and three-sample protocol as deploy._memory,
            # here applied to every arm on the shared, possibly held-out batch.
            for label, model in models.items():
                memory: Record = deploy._allocation_arm(model, batches[0])
                arms[label].update(
                    memory=memory, peak_bytes=memory["inclusive_peak_bytes"]
                )
        expected: Tensor = torch.cat([reference(batch) for batch in batches])
        classify: bool = w.key != "espcn"
        for label, model in models.items():
            arms[label]["accuracy"] = measure.agreement(
                expected, torch.cat([model(b) for b in batches]), classify
            )
        if cpu:
            return trial
        x: Tensor = batches[0].clone()
        graphs: dict[str, torch.cuda.CUDAGraph] = {}
        outputs: dict[str, Tensor] = {}
        for label, model in models.items():
            if w.key == "stories":
                deploy._stage_index(model)
            graph, output = measure.capture(model, x)
            graphs[label], outputs[label] = graph, output
            results: list[Tensor] = []
            for batch in batches:
                x.copy_(batch)
                graph.replay()
                results.append(output.clone())
            arms[label]["replay_accuracy"] = measure.agreement(
                expected, torch.cat(results), classify
            )
            arms[label]["dispatch_calls"] = deploy._dispatch_calls(model)
        trial.update(_clock(graphs, x, batches, arms, rounds, seed))
    return trial


def _profile(w: Workload, calibration: Record, reports: Record, cpu: bool) -> Record:
    programs: Record = {}
    for label, arm in calibration["arms"].items():
        if cpu:
            # CPU is a functional replay of real earlier GPU observations.
            # Its own timings and allocations never enter a CUDA profile.
            source: Record = reports["fast" if label == "original" else label]["cases"][
                w.name
            ]
            side: str = "reference" if label == "original" else "candidate"
            arm.update(
                us=source["graph"][side + "_us"],
                peak_bytes=source["memory"][side]["inclusive_peak_bytes"],
            )
        programs[label] = {"us": arm["us"], "peak_bytes": arm["peak_bytes"]}
    return {**_read(PROFILE), "programs": programs}


def _pin_recipes(
    w: Workload, row: Record, profile: Record, session: SourceSession
) -> None:
    # A policy is a search request, not the identity of the measured program.
    # Replay every old site, including decisions to leave source untouched.
    machine: Record = {k: v for k, v in profile.items() if k != "programs"}
    for label, measured in profile["programs"].items():
        if label == "original":
            continue
        patch: Path = Path(row["sources"][label]["patch"])
        plan: Record = _read(patch.with_name("plan.json"))["deployment"]
        pins: dict[str, str] = {
            entry["site"]: entry["selected"] for entry in plan["decisions"]
        }
        recipe: Record = {"objective": plan["target"]["objective"]}
        if plan["target"]["memory_budget"] is not None:
            recipe["memory_budget"] = int(plan["target"]["memory_budget"])
        # A newer compiler can discover cuts absent at calibration time.
        # Query the same linked workload, suppressing the program selector
        # while discovering these sites, and keep their original code.
        current: Record = compile_files(
            w.project,
            root=w.project,
            project_root=w.project,
            session=session,
            stage="optimize",
            semantics="numerical",
            frozen=True,
            inference=True,
            cuda_graphs=plan.get("cuda_graphs", False),
            backend="auto",
            profile={**machine, "choices": pins},
            **row["request"],
            **recipe,
        )
        for entry in current["deployment"]["decisions"]:
            pins.setdefault(entry["site"], "original")
        measured["recipe"] = {**recipe, "choices": pins}


def _recompile(
    w: Workload,
    folder: Path,
    sources: Record,
    profile: Record,
    session: SourceSession,
    *,
    cuda_graphs: bool,
) -> Record:
    choices: Record = {}
    for policy, request in RECIPES.items():
        out: Path = folder / policy
        artifacts: Record = deploy._export(
            w,
            out,
            "auto",
            "",
            profile,
            objective=request.get("objective"),
            memory_budget=str(BUDGET) if "memory_budget" in request else None,
            session=session,
            cuda_graphs=cuda_graphs,
        )
        decision: Record = _read(out / "plan.json")["deployment"]["program"]
        selected: str = decision["selected"]
        source: Record = sources[selected]
        wanted: bytes = (
            b"" if selected == "original" else Path(source["patch"]).read_bytes()
        )
        if Path(artifacts["patch"]).read_bytes() != wanted or _tree(
            Path(artifacts["project"])
        ) != _tree(Path(source["project"])):
            raise RuntimeError(
                f"{w.name}/{policy}: native export differs from measured {selected}"
            )
        choices[policy] = {
            **artifacts,
            "selected": selected,
            "program": decision,
            "matches_measured": True,
        }
    return choices


def _summary(report: Record, out: Path) -> None:
    cpu: bool = report["cpu"]
    cases: Record = report["cases"]
    decisions: list[Record] = [
        item for row in cases.values() for item in row.get("choices", {}).values()
    ]
    measured: int = sum(len(row["sources"]) for row in cases.values())
    checked: int = sum(item["matches_measured"] for item in decisions)
    arms: list[Record] = [
        arm
        for row in cases.values()
        for phase in ("calibration", "held_out")
        for arm in row.get(phase, {}).get("arms", {}).values()
    ]
    comparisons: list[Record] = [
        arm[key]
        for arm in arms
        for key in ("accuracy", "replay_accuracy")
        if key in arm
    ]
    error_max: float = max(item["max_abs"] for item in comparisons)
    misses: int = sum(
        item.get("predictions", 0) - item.get("top1_matches", 0) for item in comparisons
    )
    observations: str = (
        f"Maximum absolute difference: {error_max:.3g}. Top-1 mismatches: {misses}."
    )
    if not cpu:
        repeated: int = sum(arm["memory"]["reproducible"] for arm in arms)
        observations += (
            f" All three allocation samples agree in {repeated}/{len(arms)} arms."
        )
    budgets: list[Record] = [
        row["choices"]["budget"]["program"]
        for row in cases.values()
        if "choices" in row
    ]
    if budgets:
        fits: int = sum(item["feasible"] is True for item in budgets)
        observations += (
            f" {fits}/{len(budgets)} workloads fit the 1 MiB cap in calibration."
        )
    lines: list[str] = [
        "# Whole-program source feedback",
        "",
        (
            "CPU parity check using archived CUDA readings from deploy."
            if cpu
            else f"{report['environment']['gpu']} · {report['environment']['torch']} · FP32 · {report['rounds']} requested rounds per phase."
        ),
        "",
        (
            "Fast, small and budget denote native latency, memory and 1 MiB policies. "
            "The compiler chooses a complete measured program. Each re-export must match its "
            "measured patch and every published file byte-for-byte. Identical patches share one arm."
        ),
        "",
        (
            f"**{len(cases)} workloads · {measured} distinct programs · "
            f"{checked}/{len(decisions)} matching re-exports.**"
        ),
        "",
        observations,
        "",
        "| Case · profile | Program | Calibration µs | Peak KiB | New inputs µs | New peak KiB | Aliases |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    replay: list[str] = [
        "",
        "## Fresh re-exports on changed inputs",
        "",
        "| Case | Request | Native choice | Peak KiB | Replay µs | Paired speedup [95%] | Max abs | Artifact |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for name, row in cases.items():
        for label, arm in row["calibration"]["arms"].items():
            aliases: str = ", ".join(
                k for k, v in row["aliases"].items() if v == label and k != label
            )
            after: str = "— | —"
            if not cpu and "held_out" in row:
                held: Record = row["held_out"]["arms"][label]
                after = f"{held['us']:.2f} | {held['peak_bytes'] / 1024:,.1f}"
            lines.append(
                f"| [{name}]({name}/profile.json) | {label} | {arm['us']:.2f} | "
                f"{arm['peak_bytes'] / 1024:,.1f} | {after} | {aliases or '—'} |"
            )
        for policy, choice in row.get("choices", {}).items():
            selected: str = choice["selected"]
            arm = row["held_out"]["arms"][selected]
            peak: str = "—" if cpu else f"{arm['peak_bytes'] / 1024:,.1f}"
            us: str = "—" if cpu else f"{arm['us']:.2f}"
            speed: str = "—"
            if not cpu:
                lo, hi = arm["bootstrap_95"]
                speed = f"{arm['paired_speedup']:.3f}× [{lo:.3f}, {hi:.3f}]"
            error: float = max(
                arm["accuracy"]["max_abs"],
                arm.get("replay_accuracy", {}).get("max_abs", 0),
            )
            path: str = f"{name}/{policy}"
            status: str = (
                " (over cap)" if choice["program"]["feasible"] is False else ""
            )
            replay.append(
                f"| {name} | {policy} | {selected}{status} | {peak} | {us} | {speed} | "
                f"{error:.3g} | [plan]({path}/plan.json) · [project]({path}/project/) · [patch]({path}/optimized.patch) |"
            )
    if len(replay) > 5:
        lines.extend(replay)
    lines += [
        "",
        "## Reading the measurements",
        "",
        (
            "Live calibration uses even-numbered batches (starting at zero). "
            "Odd-numbered batches check new imports against the pinned upstream weights. "
            "Each native winner runs from a fresh export alongside the remaining alternatives. "
            "Single-batch images use a horizontal flip; Cora rotates node features by one row "
            "with adjacency fixed. These are output-parity probes, not accuracy estimates."
        ),
        "",
        (
            "Live CUDA runs interleave graph replays on the same batch, rotating a shuffled order "
            "through every position in a block. Times are medians per forward. Speedups compare "
            "each replay with the original in that round; intervals resample complete blocks. "
            "Peak is the maximum of three eager single-forward allocations above the post-reload "
            "baseline, including prepared weights and output. A 1 MiB request can be infeasible "
            "for all programs; ‘over cap’ marks that outcome. An original selected as its own "
            "control has speedup 1 by identity. [Raw observations](report.json)."
        ),
        "",
        "## Reproduce from the repository root",
        "",
        (
            "Each profile pins the site's implementation from the measured deployment plan. "
            "Reissue with `python -m benchmarks.community.programs --phase reissue` to keep "
            "these observations, pin newly discovered sites to original, and regenerate "
            "the matching projects and patches on CPU. For a new measurement, run:"
        ),
        "",
        "```bash",
        "profile=benchmarks/community/rtx3070ti-laptop.json",
        'python -m benchmarks.community.deploy --backend auto --profile "$profile"',
        'python -m benchmarks.community.deploy --backend auto --profile "$profile" --objective memory',
        'python -m benchmarks.community.deploy --backend auto --profile "$profile" --memory-budget 1MiB',
        f"python -m benchmarks.community.programs --rounds {report['rounds']} --seed {report['seed']}"
        + (" --cpu" if cpu else ""),
        "```",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=run.MODELS, default=run.MODELS)
    parser.add_argument("--rounds", type=int, default=48)
    parser.add_argument("--seed", type=int, default=1223)
    parser.add_argument(
        "--phase", choices=("both", "calibrate", "replay", "reissue"), default="both"
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--output", type=Path)
    args: argparse.Namespace = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    reissue: bool = args.phase == "reissue"
    if not reissue:
        run.configure()
    out: Path = args.output or run.OUT / ("programs-cpu" if args.cpu else "programs")
    out.mkdir(parents=True, exist_ok=True)
    reports: Record = {
        k: _read(run.OUT / "deployed" / folder / "report.json")
        for k, folder in FOLDERS.items()
    }
    report: Record
    if args.phase in ("replay", "reissue"):
        report = _read(out / "report.json")
        if not reissue and report["cpu"] != args.cpu:
            parser.error("Replay on the same device type as calibration")
    else:
        report = {
            "cpu": args.cpu,
            "environment": {"device": "cpu"} if args.cpu else run._environment(),
            "rounds": args.rounds,
            "seed": args.seed,
            "cases": {},
            "deployments": FOLDERS,
        }
    for w in deploy._workloads(args.models):
        if reissue and w.name not in report["cases"]:
            continue
        folder: Path = out / w.name
        folder.mkdir(parents=True, exist_ok=True)
        row: Record = _sources(w, reports)
        paths: dict[str, Path] = {
            key: Path(v["project"]) for key, v in row["sources"].items()
        }
        profile: Record
        if args.phase in ("calibrate", "both"):
            calibration: Record = _trial(
                w,
                paths,
                cpu=args.cpu,
                held_out=False,
                rounds=args.rounds,
                seed=args.seed,
            )
            row["calibration"] = calibration
            profile = _profile(w, calibration, reports, args.cpu)
            report["cases"][w.name] = row
            _write(out / "report.json", report)
            print(f"{w.name}: calibrated {list(paths)}", flush=True)
        else:
            previous: Record = report["cases"][w.name]
            if any(row[key] != previous[key] for key in row):
                raise RuntimeError(f"{w.name}: measured sources changed; recalibrate")
            row = previous
            profile = _read(folder / "profile.json")
        session: SourceSession = SourceSession()
        _pin_recipes(w, row, profile, session)
        _write(folder / "profile.json", profile)
        if args.phase != "calibrate":
            # Reissue the measured policy. Publications predating native
            # replay used only the external capture in _trial.
            deployment: Record = reports["fast"]["cases"][w.name]
            choices: Record = _recompile(
                w,
                folder,
                row["sources"],
                profile,
                session,
                cuda_graphs=deployment.get("cuda_graphs", False),
            )
            if reissue:
                for policy, choice in choices.items():
                    if choice["patch_sha256"] != row["choices"][policy]["patch_sha256"]:
                        raise RuntimeError(
                            f"{w.name}/{policy}: historical patch changed"
                        )
                row["choices"] = choices
                print(f"{w.name}: reissued {len(choices)} measured exports", flush=True)
                continue
            # Retain all competing observations on unseen inputs. Replace
            # each winner with a fresh native export of that exact program.
            for choice in choices.values():
                paths[choice["selected"]] = Path(choice["project"])
            trial: Record = _trial(
                w,
                paths,
                cpu=args.cpu,
                held_out=True,
                rounds=args.rounds,
                seed=args.seed + 1,
            )
            if trial["first_input_sha256"] == row["calibration"]["first_input_sha256"]:
                raise RuntimeError(f"{w.name}: held-out input matches calibration")
            row.update(choices=choices, held_out=trial)
            print(
                f"{w.name}: replayed {[v['selected'] for v in choices.values()]}",
                flush=True,
            )
        _write(out / "report.json", report)
        _summary(report, out)
    if reissue:
        _write(out / "report.json", report)
        _summary(report, out)
    print(out / "summary.md")


if __name__ == "__main__":
    main()
