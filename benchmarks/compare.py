"""Compare equivalent Proofline workloads in two isolated source or wheel trees."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import platform
import site
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from workloads import Report, select, serving_result

HERE: Path = Path(__file__).resolve().parent
STARTUP: dict[str, list[str]] = {
    "import": ["-c", "import proofline"],
    "target": [
        "-c",
        "from proofline import GPU_PRESETS; print(GPU_PRESETS['h100'].peak_flops('fp16'))",
    ],
    "check_cli": ["-m", "proofline.cli", "check", "llama3-8b", "--json"],
    "fit_cli": [
        "-m",
        "proofline.cli",
        "fit",
        "deepseek-v3",
        "--gpu",
        "8xb200",
        "--quant",
        "fp8",
        "--json",
    ],
}


def startup_result(case: str, raw: bytes) -> Report | None:
    if case == "import":
        return None
    if case == "target":
        return {"peak_flops": float(raw)}
    result: Report = json.loads(raw)
    if case == "fit_cli":
        return serving_result(result)
    return select(
        result,
        "model",
        "device",
        "quant_label",
        "batch_size",
        "prompt_len",
        "gen_len",
        "W_prefill_GFLOP",
        "W_decode_total_GFLOP",
        "TTFT_ms",
        "TPOT_mean_ms",
        "T_e2e_total_ms",
        "vram_total_min_GiB",
        "fits_vram",
    )


CASES: tuple[str, ...] = (
    "import",
    "check_cli",
    "fit_cli",
    "quantization",
    "serving",
    "gemm",
    "gemm_cached",
    "program",
    "cluster",
    "trace",
    "bounds",
    "prepare_sweep",
    "sweep",
)


# Keep the original suite usable for the pre-native historical reference.
DOMAIN_CASES: tuple[str, ...] = (
    "target",
    "program_override",
    "program_offload",
    "fx",
    "blueprint",
    "optimize",
    "discovery",
    "attention",
    "moe",
    "replay",
)
# These solvers cache previous shapes. Each round measures a distinct problem.
DISTINCT_SHAPES: frozenset[str] = frozenset({"gemm", "attention", "moe"})


def environment(tree: Path, cache: Path) -> dict[str, str]:
    # -S plus explicit package directories bypasses editable-install import hooks.
    # Wheel trees still need the same example model as the reference checkout.
    paths: list[str] = [str(tree), *site.getsitepackages(), str(HERE.parent)]
    env: dict[str, str] = os.environ.copy()
    env.pop("PROOFLINE_CONFIG", None)
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env.update(
        PYTHONPATH=os.pathsep.join(paths),
        PYTHONHASHSEED="0",
        PYTHONPYCACHEPREFIX=str(cache),
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    return env


def native_build(tree: Path) -> Report | None:
    """Identify distinct native binaries even if their package versions match."""
    from importlib.machinery import EXTENSION_SUFFIXES

    for suffix in EXTENSION_SUFFIXES:
        library: Path = tree / "proofline" / f"_native{suffix}"
        if library.is_file():
            return {
                "file": library.name,
                "bytes": library.stat().st_size,
                "sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            }
    return None


class Runner:
    def __init__(self, tree: Path, cwd: Path, cache: Path) -> None:
        self.tree: Path = tree
        self.cwd: Path = cwd
        self.env: dict[str, str] = environment(tree, cache)
        self.worker: subprocess.Popen[str] | None = None
        if not (tree / "proofline" / "__init__.py").is_file():
            raise ValueError(f"{tree} must contain proofline/__init__.py")

    @contextlib.contextmanager
    def session(self, cases: list[str]) -> Iterator[Report]:
        warm: list[str] = [name for name in cases if name not in STARTUP]
        command: list[str] = [
            sys.executable,
            "-S",
            str(HERE / "workloads.py"),
            str(self.tree),
            *warm,
        ]
        with subprocess.Popen(
            command,
            text=True,
            env=self.env,
            cwd=self.cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as worker:
            self.worker = worker
            try:
                assert worker.stdout is not None
                ready: str = worker.stdout.readline()
                if not ready:
                    raise RuntimeError(f"Could not initialize {self.tree} worker")
                yield json.loads(ready)
            finally:
                assert worker.stdin is not None
                worker.stdin.close()
                worker.wait(timeout=60)

    def run(self, case: str, index: int, count: int) -> Report:
        if case in STARTUP:
            # Time process creation through exit and output transfer. JSON
            # deserialization belongs to the comparator, not the user command.
            cmd: list[str] = [sys.executable, "-S", *STARTUP[case]]
            start: int = time.perf_counter_ns()
            raw: bytes = subprocess.check_output(cmd, cwd=self.cwd, env=self.env)
            elapsed: int = time.perf_counter_ns() - start
            return {
                "wall_us": elapsed / 1e3,
                "count": 1,
                "witness": startup_result(case, raw),
            }
        worker: subprocess.Popen[str] | None = self.worker
        assert (
            worker is not None
            and worker.stdin is not None
            and worker.stdout is not None
        )
        print(json.dumps([case, index, count]), file=worker.stdin, flush=True)
        response: str = worker.stdout.readline()
        if not response:
            raise RuntimeError(f"{self.tree.name} worker exited during {case}")
        return json.loads(response)


def check(a: Any, b: Any, field: str) -> None:
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        for key in a:
            check(a[key], b[key], f"{field}.{key}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            check(x, y, f"{field}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"{field}: {a!r} vs {b!r}")
    elif a != b:
        raise ValueError(f"{field}: {a!r} vs {b!r}")


def describe(values: list[float]) -> str:
    quartiles: list[float] = statistics.quantiles(values, n=4, method="inclusive")
    return f"{statistics.median(values):10.2f} [{quartiles[0]:.2f}, {quartiles[2]:.2f}]"


def compare(name: str, runners: list[Runner], rounds: int, target_ms: float) -> Report:
    # First call fills caches. A second pilot sets enough iterations to avoid
    # short timer windows; shape-changing searches and process starts run once.
    counts: list[int] = []
    runner: Runner
    for runner in runners:
        runner.run(name, 0, 1)
        loops: int = 1
        if name not in STARTUP and name not in DISTINCT_SHAPES:
            pilot: Report = runner.run(name, 0, 1)
            loops = max(1, round(target_ms * 1e3 / pilot["cpu_us"]))
        counts.append(loops)

    samples: list[list[Report]] = [[] for _ in runners]
    witnesses: list[Any] = []
    for i in range(rounds):
        order: range = range(len(runners))
        for j in order if i % 2 == 0 else reversed(order):
            samples[j].append(runners[j].run(name, i + 1, counts[j]))
        expected: Any = samples[0][-1]["witness"]
        for series in samples:
            check(expected, series[-1].pop("witness"), f"{name}[{i}]")
        if name in DISTINCT_SHAPES or not witnesses:
            witnesses.append(expected)
        else:
            check(witnesses[0], expected, f"{name}[{i}]")

    walls: list[list[float]] = [[s["wall_us"] for s in group] for group in samples]
    line: str = f"{name:15} " + "  ".join(describe(row) for row in walls)
    if len(runners) == 2:
        ratios: list[float] = [a / b for a, b in zip(*walls)]
        line += f"  paired {statistics.median(ratios):.2f}x"
    print(line, flush=True)
    return {"samples": samples, "witnesses": witnesses}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "baseline", type=Path, help="directory containing the reference package"
    )
    parser.add_argument(
        "candidate", type=Path, nargs="?", help="candidate package parent"
    )
    parser.add_argument(
        "--cases", nargs="+", choices=(*CASES, *DOMAIN_CASES), default=list(CASES)
    )
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument(
        "--target-ms", type=float, default=40, help="warm sample calibration target"
    )
    parser.add_argument("--cpu", type=int, help="pin workers to one Linux CPU")
    parser.add_argument(
        "--output", type=Path, help="JSON with raw samples and result witnesses"
    )
    args: argparse.Namespace = parser.parse_args()
    if args.rounds < 2 or not (math.isfinite(args.target_ms) and args.target_ms > 0):
        parser.error("use at least two rounds and a positive finite target")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    trees: list[Path] = [t.resolve() for t in (args.baseline, args.candidate) if t]
    records: Report = {
        "python": sys.version,
        "system": platform.platform(),
        "trees": [str(t) for t in trees],
        "cpu": args.cpu,
        "rounds": args.rounds,
        "target_ms": args.target_ms,
        "native_builds": [native_build(t) for t in trees],
        "results": {},
    }
    print(
        "Wall us per call: median [Q1, Q3]. Baseline first. Ratios = baseline/candidate."
    )
    folder: Path = HERE.parent / ".temp" / "tmp_perf"
    folder.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=folder) as work,
        contextlib.ExitStack() as stack,
    ):
        runners: list[Runner] = [
            Runner(t, Path(work), folder / "pycache") for t in trees
        ]
        # Complete startup sampling before the long-lived workers import PyTorch.
        ordered: list[str] = sorted(args.cases, key=lambda case: case not in STARTUP)
        name: str
        for name in ordered:
            if name not in STARTUP and runners[0].worker is None:
                versions: list[Report] = [
                    stack.enter_context(runner.session(ordered)) for runner in runners
                ]
                records["workers"] = versions
                if len(versions) == 2:
                    for feature in ("program", "sweep"):
                        if feature in ordered and not versions[1][feature]:
                            raise RuntimeError(f"Candidate lacks the {feature} API")
            records["results"][name] = compare(
                name, runners, args.rounds, args.target_ms
            )
            if args.output:
                args.output.parent.mkdir(exist_ok=True, parents=True)
                args.output.write_text(
                    json.dumps(records, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )


if __name__ == "__main__":
    main()
