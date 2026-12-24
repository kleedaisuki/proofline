"""Compare maximum warm training batches under a measured PyTorch CUDA allocation cap.

Run python -m benchmarks.community.capacity --cap-mib 512. The planner still
optimizes its own region; this sweep measures the entire forward/loss/backward.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from statistics import median
from typing import Any

import torch
from torch import Tensor, nn

from . import measure, run
from . import rematerialize as train

Report = dict[str, Any]
ARMS: tuple[str, str] = ("original", "memory")


@dataclass(frozen=True)
class Study:
    key: str
    folder: Path
    args: argparse.Namespace
    profile: Report

    @property
    def cap(self) -> int:
        return int(self.args.cap_mib * 2**20)

    @property
    def quantum(self) -> int:
        return self.args.batch_step if self.key == "stories" else self.args.rows_step

    def workload(self, size: int) -> train.Workload:
        # Reconstruct the one active workload in each timing block. A second
        # model or resident input would count against the same allocator cap.
        gc.collect()
        args: argparse.Namespace = argparse.Namespace(
            **vars(self.args), batch=size, rows=size
        )
        w: train.Workload = train._workload(self.key, self.folder / str(size), args)
        # Input generation consumes a shape-dependent number of random draws.
        # Initialize the CPU weight template from a shape-independent stream.
        torch.manual_seed(args.seed + 1)
        return w

    def point(self, size: int, active: list[str]) -> Report:
        w: train.Workload = self.workload(size)
        export: Report = train._export(
            w, self.folder / str(size) / "memory", self.profile, None
        )
        digest: Any = hashlib.sha256()
        for value in w.original.state_dict().values():
            digest.update(value.detach().contiguous().numpy().data)
        row: Report = {
            "size": size,
            "units": w.x.numel() if w.language_model else size,
            "weights_sha256": digest.hexdigest(),
            "export": export,
            "arms": {},
        }
        for arm in active:
            project: Path = (
                w.source.parent if arm == "original" else Path(export["project"])
            )
            model: nn.Module = w.instantiate(project)
            for i in range(3):
                train._wall_us(w, model, self.args.seed + i)
            peaks: list[Report] = [
                train._peak(w, model, self.args.seed + i) for i in range(3)
            ]
            peak: int = max(sample["step_peak"] for sample in peaks)
            row["arms"][arm] = {
                "samples_bytes": peaks,
                "peak_bytes": peak,
                "fits": peak <= self.cap,
            }
            del model
        return row

    def parity(self, point: Report) -> Report:
        # Same-shape correctness controls are outside the capacity contest:
        # the reference can require more than the cap at the larger batch.
        w: train.Workload = self.workload(point["size"])
        baseline: train.Snapshot = train._snapshot(
            w, w.instantiate(w.source.parent), self.args.seed
        )
        project: Path = Path(point["export"]["project"])
        actual: train.Snapshot = train._snapshot(
            w, w.instantiate(project), self.args.seed
        )
        return train._parity(baseline, actual)

    def throughput(self, winners: dict[str, Report]) -> Report:
        # AB/BA ordering is balanced across blocks. Project import, loading,
        # seeding and warm-up are outside the clock and outside each other.
        blocks: dict[str, list[Report]] = {arm: [] for arm in ARMS}

        def sample(side: int, _: Tensor) -> float:
            arm: str = ARMS[side]
            row: Report = winners[arm]
            w: train.Workload = self.workload(row["size"])
            project: Path = (
                w.source.parent if side == 0 else Path(row["export"]["project"])
            )
            model: nn.Module = w.instantiate(project)
            for i in range(3):
                train._wall_us(w, model, self.args.seed + i)
            seed: int = self.args.seed + 3 + len(blocks[arm]) * self.args.steps
            torch.cuda.reset_peak_memory_stats()
            times: list[float] = [
                train._wall_us(w, model, seed + i) for i in range(self.args.steps)
            ]
            peak: int = torch.cuda.max_memory_allocated()
            if peak > self.cap:
                raise RuntimeError(
                    f"{self.key}/{arm}: timed block used {peak} B, cap {self.cap} B"
                )
            blocks[arm].append({"step_us": times, "peak_bytes": peak})
            return median(times)

        timing: Report = measure._pairs(
            sample, [torch.empty(0)], self.args.pairs, self.args.seed
        )
        ratio: float = winners["memory"]["units"] / winners["original"]["units"]
        return {
            "unit": "tokens" if self.key == "stories" else "rows",
            "per_second": {
                arm: 1e6 * winners[arm]["units"] / timing[field]
                for arm, field in zip(ARMS, ("reference_us", "candidate_us"))
            },
            "capacity_ratio": ratio,
            "paired_throughput_ratio": ratio * timing["paired_speedup"],
            "throughput_ratio_95": [ratio * value for value in timing["bootstrap_95"]],
            "paired_block_latency": timing,
            "blocks": blocks,
        }

    def execute(self) -> Report:
        winners: dict[str, Report] = {}
        active: list[str] = list(ARMS)
        points: list[Report] = []
        for size in count(self.quantum, self.quantum):
            point: Report = self.point(size, active)
            points.append(point)
            if point["weights_sha256"] != points[0]["weights_sha256"]:
                raise RuntimeError(f"{self.key}: weight mismatch at {size}")
            peaks: dict[str, float] = {
                k: round(v["peak_bytes"] / 2**20, 2) for k, v in point["arms"].items()
            }
            print(f"{self.key} {size}: {peaks} MiB", flush=True)
            for arm, allocation in point["arms"].items():
                if allocation["fits"]:
                    winners[arm] = point
                else:
                    active.remove(arm)
            if not active:
                break
        result: Report = {
            "quantum": self.quantum,
            "grid": points,
            "capacity": {arm: row["size"] for arm, row in winners.items()},
        }
        if len(winners) == len(ARMS):
            result["parity"] = {arm: self.parity(row) for arm, row in winners.items()}
            timing: Report = self.throughput(winners)
            result["throughput"] = timing
            print(
                f"{self.key}: {result['capacity']}; {timing['per_second']} {timing['unit']}/s",
                flush=True,
            )
        return result


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("stories", "mlp"),
        default=["stories", "mlp"],
    )
    parser.add_argument("--cap-mib", type=float, default=512)
    parser.add_argument("--batch-step", type=int, default=8)
    parser.add_argument("--rows-step", type=int, default=1024)
    parser.add_argument("--sequence", type=int, default=256)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1223)
    parser.add_argument("--pairs", type=int, default=8, help="Paired timing blocks")
    parser.add_argument("--steps", type=int, default=4, help="Timed steps per block")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--output", type=Path, default=run.OUT / "capacity")
    parser.set_defaults(cpu=False)
    args: argparse.Namespace = parser.parse_args()
    if args.pairs < 4 or args.pairs % 4:
        parser.error("--pairs must be a positive multiple of four")
    if min(args.batch_step, args.rows_step, args.steps) < 1:
        parser.error("Grid increments and timed step counts must be positive")
    run.configure()
    report: Report = {
        "environment": run._environment(),
        "cap_bytes": int(args.cap_mib * 2**20),
        "seed": args.seed,
        "pairs": args.pairs,
        "steps": args.steps,
        "cases": {},
    }
    for key in args.models:
        study: Study = Study(key, args.output / key, args, train._profile(args.profile))
        report["cases"][key] = study.execute()
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(args.output / "report.json")


if __name__ == "__main__":
    main()
