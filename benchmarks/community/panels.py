"""Price full-row inference, then measure its actual activation peak on an MLP or Stories260K."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path
from statistics import median
from typing import Any

import torch
from torch import Tensor, nn

from proofline.source import SourceSession, compile_files

from . import deploy, run
from .hardware import SM86

Record = dict[str, Any]
Arm = tuple[nn.Module, Record]


def _publish(
    source: Path, folder: Path, cap: int | None, session: SourceSession
) -> Arm:
    out: Path = folder / ("original" if cap is None else f"rows-{cap // 9216}")
    project: Path = out / "project"
    patch: Path = out / "optimized.patch"
    doc: Record = compile_files(
        source,
        session=session,
        root=source.parent,
        entry="TrainingStack",
        inputs={"x": [8192, 256]},
        bindings={"depth": 8, "width": 256},
        semantics="algebraic",
        stage="optimize",
        inference=True,
        # Measure live row panels, independent of graph-pool retention.
        cuda_graphs=False,
        backend="torch",
        profile=SM86,
        memory_budget=cap,
        emit_source=project,
        emit_patch=patch,
    )
    deploy._verify_patch(source.parent, project, patch)
    (out / "plan.json").write_text(json.dumps(doc, indent=2) + "\n")
    row: Record = doc["deployment"]
    decision: Record = next(s for s in row["decisions"] if s["rule"] == "row_stream")
    model: nn.Module = deploy._import(
        project, source.stem, f"_panels_{cap}"
    ).TrainingStack(8, 256)
    return model.eval(), {
        "selected": decision["selected"],
        "cap": cap,
        "modeled": row["memory"],
        "folder": str(out),
        "patch_sha256": run._digest(patch),
        "reuse": session.stats,
    }


def _time(model: nn.Module, x: Tensor) -> float:
    torch.cuda.synchronize()
    start: int = time.perf_counter_ns()
    y: Tensor = model(x)
    torch.cuda.synchronize()
    elapsed: int = time.perf_counter_ns() - start
    del y
    return elapsed / 1e6


def _compare(
    arms: list[Arm], x: Tensor, expected: Tensor, rounds: int, rng: random.Random
) -> Record:
    for model, row in arms:
        actual: Tensor = model(x)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=5e-5)
        row["max_abs"] = (actual - expected).abs().max().item()
        row["wall_ms"] = []
        del actual
    order: list[int] = list(range(len(arms)))
    history: list[list[int]] = []
    for i in range(rounds):
        if i % len(arms) == 0:
            rng.shuffle(order)
        history.append(order.copy())
        for index in order:
            model, row = arms[index]
            row["wall_ms"].append(_time(model, x))
        order = order[1:] + order[:1]
    for _, row in arms:
        row["median_ms"] = median(row["wall_ms"])
        row["ratio"] = median(
            a / b for a, b in zip(arms[0][1]["wall_ms"], row["wall_ms"], strict=True)
        )
    return {"cases": {row["selected"]: row for _, row in arms}, "order": history}


def _stack(folder: Path, rounds: int, rng: random.Random) -> Record:
    source: Path = folder / "author" / "source_export.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile("examples/source_export.py", source)
    session: SourceSession = SourceSession()
    arms: list[Arm] = [
        _publish(source, folder, 9216 * rows if rows else None, session)
        for rows in (0, 4096, 2048, 1024, 512, 256)
    ]
    baseline: nn.Module = arms[0][0]
    state: Record = {k: v.clone() for k, v in baseline.state_dict().items()}
    x: Tensor = torch.randn(8192, 256, device="cuda")
    for model, row in arms:
        model.load_state_dict(state, strict=True)
        model.cuda()
        for _ in range(3):
            model(x)
        row["memory"] = deploy._allocation_arm(model, x)
    x.normal_()
    return _compare(arms, x, baseline(x), rounds, rng)


def _prefill(
    folder: Path,
    w: deploy.Workload,
    session: SourceSession,
    rounds: int,
    rng: random.Random,
) -> Record:
    # Hold the objective and workload constant. Include the planner's own
    # choice as an independent export; collapse byte-identical programs.
    widths: tuple[int, ...] = (w.sequence // 2, w.sequence // 4, 8, 1)
    variants: list[str] = ["original", *(f"rows_{n}" for n in widths), "auto"]
    arms: list[Arm] = []
    hashes: dict[str, str] = {}
    selected: str = ""
    for variant in variants:
        # This experiment prices the prompt alone, not a generation request.
        profile: Record = {**SM86, "decode_steps": 1}
        if variant != "auto":
            profile["choices"] = {"row_stream": variant}
        target: Path = folder / f"{w.sequence}-{variant}"
        export: Record = deploy._export(
            w,
            target,
            "auto",
            "",
            profile,
            objective="memory",
            session=session,
            cuda_graphs=False,
        )
        plan: Record = json.loads((target / "plan.json").read_text())["deployment"]
        site: Record = next(d for d in plan["decisions"] if d["rule"] == "row_stream")
        digest: str = export["patch_sha256"]
        if variant == "auto":
            selected = site["selected"]
        if digest in hashes:
            continue
        hashes[digest] = site["selected"]
        reference, model, prompts = deploy._models(w, target / "project", "cuda")
        state: Record = reference.state_dict()
        model.load_state_dict(state, strict=True)
        for _ in range(3):
            model(prompts[0])
        # Include persistent preparations in the above-load peak.
        model.load_state_dict(state, strict=True)
        row: Record = {
            "selected": site["selected"],
            "folder": str(target),
            "modeled": plan["memory"],
            "memory": deploy._allocation_arm(model, prompts[0]),
            "patch_sha256": digest,
            "reuse": session.stats,
        }
        arms.append((model, row))
    x: Tensor = prompts[1]
    return {"auto": selected, **_compare(arms, x, reference(x), rounds, rng)}


def _summary(folder: Path, report: Record) -> None:
    env: Record = report["environment"]
    lines: list[str] = [
        "# Inference panels · complete forward",
        "",
        f"{env['gpu']} · PyTorch {env['torch']} · FP32 · {report['rounds']} rotated rounds · [samples](report.json)",
        "",
        (
            "Original means the ordinary full-width FFN or a competing fusion. "
            "The Stories rows keep all other native choices available. Bold marks "
            "the automatic memory choice. The regional cost excludes the caller's "
            "result. Observed peak is allocated above the post-load baseline, including the result."
        ),
        "",
        "| Input | Panel | Region KiB | Measured KiB | Wall ms | Paired speed | Max abs |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    results: Record = report.get("prefill", {"MLP 8192": report})
    for name, result in results.items():
        for label, row in result["cases"].items():
            ref: str = str(Path(row["folder"]).relative_to(folder))
            link: str = f"[{label}]({ref}/optimized.patch)"
            if label == result.get("auto"):
                link = f"**{link}**"
            lines.append(
                f"| {name} | {link} | {row['modeled']['peak_bytes'] / 1024:,.1f} "
                f"| {row['memory']['inclusive_peak_bytes'] / 1024:,.1f} "
                f"| {row['median_ms']:.3f} | {row['ratio']:.3f}× | {row['max_abs']:.3g} |"
            )
    (folder / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    cli: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rounds", type=int)
    cli.add_argument("--output", type=Path)
    cli.add_argument(
        "--prefill",
        action="store_true",
        help="Use the Stories260K checkpoint and prompts",
    )
    cli.add_argument("--summary-only", action="store_true")
    args: argparse.Namespace = cli.parse_args()
    default: Path = run.OUT / "panels"
    folder: Path = args.output or (default / "prefill" if args.prefill else default)
    path: Path = folder / "report.json"
    if args.summary_only:
        _summary(folder, json.loads(path.read_text(encoding="utf-8")))
        return
    rounds: int = (
        args.rounds if args.rounds is not None else (15 if args.prefill else 24)
    )
    if rounds < 1:
        cli.error("--rounds must be positive")
    run.configure()
    torch.manual_seed(1223)
    rng: random.Random = random.Random(1223)
    report: Record = {"environment": run._environment(), "seed": 1223, "rounds": rounds}
    with torch.inference_mode():
        if args.prefill:
            session: SourceSession = SourceSession()
            report["prefill"] = {
                w.name: _prefill(folder, w, session, rounds, rng)
                for w in deploy._workloads(("stories",))
            }
        else:
            report.update(_stack(folder, rounds, rng))
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _summary(folder, report)


if __name__ == "__main__":
    main()
