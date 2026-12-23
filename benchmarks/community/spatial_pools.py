"""Measure private allocator pools for the captured ESPCN programs.

Run after benchmarks.community.spatial --graphs. This pass records a separate
budget domain: bytes reserved by an isolated CUDA graph's allocator pool.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import Tensor, nn

from . import deploy, fixtures, programs, run, spatial

Record = dict[str, Any]
MIB: int = 1 << 20


def _sample(model: nn.Module, x: Tensor, stream: torch.cuda.Stream) -> Record:
    # Preserve the static input and model, but destroy the preceding graph
    # and release its inactive segments before each independent capture.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    g: torch.cuda.CUDAGraph = torch.cuda.CUDAGraph()
    before: int = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.cuda.graph(g, stream=stream):
        result: Tensor = model(x)
    g.replay()
    torch.cuda.synchronize()
    peak: int = torch.cuda.max_memory_allocated() - before
    token: tuple[int, int] = g.pool()
    segments: list[Record] = torch.cuda.memory_snapshot(
        mempool_id=token, include_traces=False
    )
    if not segments or any(tuple(s["segment_pool_id"]) != token for s in segments):
        raise RuntimeError(f"Expected a private allocator snapshot for graph {token}")
    row: Record = {
        "pool": list(token),
        "baseline_allocated_bytes": before,
        "segment_bytes": [s["total_size"] for s in segments],
        "reserved_bytes": sum(s["total_size"] for s in segments),
        "active_bytes": sum(s["active_size"] for s in segments),
        "output_bytes": result.numel() * result.element_size(),
        "capture_peak_bytes": peak,
    }
    del result, g
    return row


def _observe(frame: spatial.Frame, study: Record, samples: int) -> Record:
    x: Tensor = programs._batches(frame, frame.inputs(), True)[0].cuda()
    ref: nn.Module = fixtures.load(run.ASSETS, frame.key).cuda()
    stream: torch.cuda.Stream = torch.cuda.Stream()
    arms: Record = {}
    for label, item in study["sources"].items():
        project: Path = Path(item["project"])
        if run._digest(Path(item["patch"])) != item["patch_sha256"]:
            raise RuntimeError(f"{label}: rerun spatial --graphs for the current model")
        deploy._verify_patch(frame.project, project, Path(item["patch"]))
        module: ModuleType = deploy._import(project, "models", "_pool")
        model: nn.Module = module.ESPCN(3).cuda().eval()
        model.load_state_dict(ref.state_dict(), strict=True)
        with torch.inference_mode():
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    model(x)
            stream.synchronize()
            trials: list[Record] = [_sample(model, x, stream) for _ in range(samples)]
        arm: Record = study["held_out"]["arms"][label]
        reserved: int = max(row["reserved_bytes"] for row in trials)
        active: int = max(row["active_bytes"] for row in trials)
        capture: int = max(row["capture_peak_bytes"] for row in trials)
        arms[label] = {
            "samples": trials,
            "peak_bytes": reserved,
            "active_bytes": active,
            "capture_peak_bytes": capture,
            "eager_peak_bytes": arm["peak_bytes"],
            "graph_us": arm["graph"]["us"],
            "reproducible": all(
                (t["reserved_bytes"], t["active_bytes"], t["capture_peak_bytes"])
                == (reserved, active, capture)
                for t in trials
            ),
        }
        print(
            f"{frame.name} {label}: {capture / MIB:.3f} MiB allocated, {reserved / MIB:.3f} MiB reserved, {active / MIB:.3f} MiB active",
            flush=True,
        )
    return arms


def _publish(frame: spatial.Frame, folder: Path, study: Record, arms: Record) -> Record:
    profile: Record = programs._read(folder / "profile-graph.json")
    for label, observation in profile["programs"].items():
        observation["peak_bytes"] = arms[label]["peak_bytes"]
    programs._write(folder / "profile-graph-pool.json", profile)
    queries: Record = {"fast": {}, "small": {"objective": "memory"}}
    queries.update(
        {f"cap-{m}": {"memory_budget": f"{m}MiB"} for m in (8, 16, 24, 32, 64)}
    )
    choices: Record = {}
    for key, query in queries.items():
        files, plan = spatial._publish(
            frame, folder / ("pool-" + key), profile, **query
        )
        winner: Record = plan["program"]
        source: Record = study["sources"][winner["selected"]]
        if files["patch_sha256"] != source["patch_sha256"] or programs._tree(
            Path(files["project"])
        ) != programs._tree(Path(source["project"])):
            raise RuntimeError(
                f"{frame.name}/{key}: measured and re-exported programs differ"
            )
        choices[key] = {**files, "program": winner}
    return choices


def _summary(report: Record, out: Path) -> None:
    lines: list[str] = [
        "# ESPCN ×3 · CUDA graph private pools",
        "",
        f"{report['environment']['gpu']} · PyTorch {report['environment']['torch']} · {report['samples']} independent captures per schedule.",
        "",
        "Each graph uses a fresh PyTorch pool. Reserved is the sum of its allocator segments after replay, including reusable inactive blocks. Active bytes are live at that point. Capture peak is the additional allocated high-water mark with the input and model already resident. Timings come from the [separate replay run](summary.md); the [raw pool observations](pools.json) exclude CUDA driver and other external allocations.",
    ]
    for name, row in report["cases"].items():
        lines += [
            "",
            f"## {name} · [pool profile]({name}/profile-graph-pool.json)",
            "",
            "| Schedule | Eager peak MiB | Capture peak MiB | Active MiB | Pool reserved MiB | Stable | Graph µs |",
            "|---|---:|---:|---:|---:|---|---:|",
        ]
        for label, arm in row["arms"].items():
            lines.append(
                f"| {label} | {arm['eager_peak_bytes'] / MIB:.3f} | {arm['capture_peak_bytes'] / MIB:.3f} | {arm['active_bytes'] / MIB:.3f} | {arm['peak_bytes'] / MIB:.3f} | {arm['reproducible']} | {arm['graph_us']:.2f} |"
            )
        lines += [
            "",
            "| Policy | Native choice | Pool MiB | Fits | Published artifacts |",
            "|---|---|---:|---|---|",
        ]
        for key, item in row["choices"].items():
            choice: Record = item["program"]
            path: str = f"{name}/pool-{key}"
            fits: str = "—" if choice["feasible"] is None else str(choice["feasible"])
            lines.append(
                f"| {key} | {choice['selected']} | {choice['peak_bytes'] / MIB:.3f} | {fits} | [plan]({path}/plan.json) · [project]({path}/project/) · [patch]({path}/optimized.patch) |"
            )
    (out / "pools.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=run.OUT / "spatial")
    parser.add_argument("--samples", type=int, default=3)
    args: argparse.Namespace = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    run.configure()
    source: Record = programs._read(args.root / "report.json")
    if not source["graphs"]:
        parser.error("Run python -m benchmarks.community.spatial --graphs first")
    report: Record = {
        "environment": run._environment(),
        "allocator": torch.cuda.get_allocator_backend(),
        "source_sha256": run._digest(args.root / "report.json"),
        "samples": args.samples,
        "cases": {},
    }
    for frame in spatial.CASES.values():
        if frame.name not in source["cases"]:
            continue
        row: Record = source["cases"][frame.name]
        arms: Record = _observe(frame, row, args.samples)
        report["cases"][frame.name] = {
            "arms": arms,
            "choices": _publish(frame, args.root / frame.name, row, arms),
        }
        programs._write(args.root / "pools.json", report)
        _summary(report, args.root)
    print(args.root / "pools.md")


if __name__ == "__main__":
    main()
