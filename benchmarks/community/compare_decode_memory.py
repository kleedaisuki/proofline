"""Measure each published decode route in its own CUDA allocator.

A common clock uses one process to interleave arms. A process-wide change in
cuBLAS workspaces there cannot be attributed to an individual model. This
separate replay starts a fresh process for every (shape, implementation).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

Record = dict[str, Any]
ROOT: Path = Path("build/community/compare/decode")


def _read(path: Path) -> Record:
    return json.loads(path.read_bytes())


def _write(path: Path, value: Record) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _allocation() -> Record:
    import torch

    torch.cuda.synchronize()
    private: list[Record] = [
        s for s in torch.cuda.memory_snapshot() if tuple(s["segment_pool_id"]) != (0, 0)
    ]
    return {
        "allocated": torch.cuda.memory_allocated(),
        "reserved": torch.cuda.memory_reserved(),
        "private_pools": len({tuple(s["segment_pool_id"]) for s in private}),
        "private_reserved": sum(s["total_size"] for s in private),
        "private_active": sum(s["active_size"] for s in private),
    }


def _isolated(folder: Path, key: str, label: str, *, timeline: bool = False) -> None:
    import torch
    from torch import Tensor, nn

    from . import compare_decode as duel
    from . import decode, deploy, fixtures, programs, run
    from .compare_metrics import Counts, counters, delta, gpu_phase

    row: Record = _read(folder / key / "report.json")
    route: duel.Route = duel.ROUTES[label]
    export: Record = row["arms"][label]["export"]
    path: Path = Path(export["project"])
    if "tree" in export and programs._tree(path) != export["tree"]:
        raise RuntimeError(f"Changed deployment: {path}")
    if (
        run._digest(run.ASSETS / fixtures.MODELS["stories"]["weights"]["path"])
        != row["weights"]
    ):
        raise RuntimeError(f"Changed checkpoint: {path}")
    case: decode.Request = decode.Request(row["batch"], row["prompt"], row["steps"])
    run.configure()
    source: nn.Module = fixtures.load(run.ASSETS, "stories")
    before: Counts = counters()
    with gpu_phase(timing=False):
        model: nn.Module = duel._module(path, source)
        prompts: list[Tensor] = decode._prompts(case, "cuda")[1::2]
        inputs: list[str] = [duel._prompt_digest(x) for x in prompts]
        if inputs != row["prompts"][1::2]:
            raise RuntimeError(f"{key}: changed held-out prompts")
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        loaded: Record = _allocation()
        with torch.inference_mode():
            duel._compile(model, route)
            for i in range(6):
                decode._generate(model, prompts[i % 2], case.steps)
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            warm: Record = _allocation()
            start: Counts = counters()
            memory: Record = decode._memory(model, prompts[0], case.steps)
            post: Record = _allocation()
            current: Tensor = torch.cat(
                [decode._generate(model, x, case.steps).cpu() for x in prompts]
            )
            checksum: str = decode._generated_digest(current, case.prompt)
            expected: str = row["arms"][label]["agreement"]["greedy"][
                "generated_sha256"
            ]
            if checksum != expected:
                raise RuntimeError(
                    f"{key} / {label}: different output from the measured program"
                )
        peak: int = max(s["peak"] for s in memory["samples"]) - loaded["allocated"]
        prepared: int = warm["allocated"] - loaded["allocated"]
        result: Record = {
            "loaded": loaded,
            "warm": warm,
            "after": post,
            "memory": memory,
            "peak_above_loaded": peak,
            "resident_above_loaded": prepared,
            "compiler": delta(before),
            "hot": delta(start),
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name(),
            "greedy_sha256": checksum,
            "dispatch": deploy._dispatch_calls(model),
        }
        if not timeline:
            _write(folder / key / f"allocator-{label}.json", result)
    if timeline:
        # Replay an existing publication without replacing any paired
        # observations or allocator samples with instrumented executions.
        trace: Path = folder / key / f"{label}.trace.json.gz"
        with gpu_phase(timing=True), torch.inference_mode():
            result["trace"] = duel._trace(model, prompts[0], case.steps, trace)
        result["input_sha256"] = inputs[0]
        result["checkpoint_sha256"] = row["weights"]
        result["project"] = programs._tree(path)
        _write(trace.with_suffix("").with_suffix(".metadata.json"), result)
        print(trace, result["trace"], flush=True)


def _observe(root: Path, case: str, name: str, cache: Path) -> Record:
    artifact: Path = root / case / f"allocator-{name}.json"
    command: list[str] = [
        sys.executable,
        "-m",
        "benchmarks.community.compare_decode_memory",
        "--root",
        str(root),
        "--isolated",
        case,
        name,
    ]
    env: dict[str, str] = {
        **os.environ,
        "TRITON_CACHE_DIR": str((cache / "triton").resolve()),
        "TORCHINDUCTOR_CACHE_DIR": str((cache / "inductor").resolve()),
    }
    subprocess.run(command, env=env, check=True)
    return _read(artifact)


def _summary(result: Record, root: Path) -> None:
    lines: list[str] = [
        "# Generation memory · isolated allocators",
        "",
        (
            "One newly started CUDA process per cell. All measures are KiB. "
            "Each route loads the same weights and held-out inputs before the first baseline. "
            "After warm-up we release unused segments, then sample three complete calls. "
            "Peak above load includes retained library workspaces and prepared weights. "
            "The request column measures the extra active allocation above a warm process. "
            "Graph-private reservation is included in total reservation, not added to peak allocated."
        ),
        "",
        "| Shape | Route | Request | Resident above load | Peak above load | Graph-private reserved | Total reserved after call |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, case in result["cases"].items():
        for label, arm in case.items():
            lines.append(
                f"| {key} | [{label}]({key}/allocator-{label}.json) "
                f"| {arm['memory']['request_bytes'] / 1024:,.1f} "
                f"| {arm['resident_above_loaded'] / 1024:,.1f} "
                f"| {arm['peak_above_loaded'] / 1024:,.1f} "
                f"| {arm['after']['private_reserved'] / 1024:,.1f} "
                f"| {arm['after']['reserved'] / 1024:,.1f} |"
            )
    (root / "allocator.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--routes", nargs="+")
    parser.add_argument("--isolated", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument(
        "--timeline",
        nargs=2,
        metavar=("CASE", "ROUTE"),
        help="Export a Chrome CUDA trace of one verified publication in a fresh process",
    )
    parser.add_argument("--resume", action="store_true")
    args: argparse.Namespace = parser.parse_args()
    root: Path = args.root
    if args.timeline:
        _isolated(root, *args.timeline, timeline=True)
        return
    if args.isolated:
        _isolated(root, *args.isolated)
        return
    original: Record = _read(root / "report.json")
    keys: list[str] = args.cases or list(original["cases"])
    routes: list[str] = args.routes or original["routes"]
    result: Record = {"workers": args.workers, "cases": {k: {} for k in keys}}
    scratch: Path = Path(".temp")
    scratch.mkdir(exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=scratch) as name,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        jobs: dict[Future[Record], tuple[str, str]] = {}
        for key in keys:
            for label in routes:
                path: Path = root / key / f"allocator-{label}.json"
                if args.resume and path.is_file():
                    existing: Record = _read(path)
                    measured: Record = original["cases"][key]["arms"][label]
                    if (
                        existing["greedy_sha256"]
                        == measured["agreement"]["greedy"]["generated_sha256"]
                    ):
                        result["cases"][key][label] = existing
                        continue
                jobs[pool.submit(_observe, root, key, label, Path(name) / label)] = (
                    key,
                    label,
                )
        for job in as_completed(jobs):
            key, label = jobs[job]
            row: Record = job.result()
            result["cases"][key][label] = row
            print(
                f"{key} {label}: warm step {row['memory']['request_bytes'] / 1024:.1f}, peak above load {row['peak_above_loaded'] / 1024:.1f}, private pools {row['after']['private_reserved'] / 1024:.1f} KiB",
                flush=True,
            )
            _summary(result, root)
    for key in keys:
        case: Record = result["cases"][key]
        result["cases"][key] = {label: case[label] for label in routes}
    _write(root / "allocator.json", result)
    _summary(result, root)


if __name__ == "__main__":
    main()
