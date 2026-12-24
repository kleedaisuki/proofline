"""A causal ablation on the B8 T448+32 greedy request.

Run python -m benchmarks.community.dispatch_ablation from the repository root.
Copy the multiversion publication into the experiment folder. Change only the
packed projection's cold tile decision to the published adaptive table. A
second contrast also restores triple buffering only for the smallest tile.
Neither control is a stock compiler route.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from statistics import median
from types import FrameType, ModuleType
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from benchmarks.community import decode, run
from benchmarks.community.compare_metrics import gpu_phase, ratio
from benchmarks.community.dispatch_control import fingerprint
from benchmarks.community.dispatch_regions import Routes, _load, _orders, _ReuseCompiled

Record = dict[str, Any]
Module = tuple[ModuleType, nn.Module]
CASE: decode.Request = decode.Request(8, 448, 32)


def _variant(out: Path, stages: bool) -> Path:
    multi: Path = Routes["multiversion"]
    (gpu,) = multi.glob("_proofline_gpu_*.py")
    name: str = gpu.name
    before: str = gpu.read_text(encoding="utf-8")
    adaptive: str = (Routes["adaptive"] / name).read_text(encoding="utf-8")
    (tile,) = re.findall(
        r"^    block0, warps0 = \(\(16, 2\), \(32, 4\), \(64, 4\)\).*?$",
        adaptive,
        re.MULTILINE,
    )
    (invocation,) = re.findall(
        r"^        v0, launch0 = _launch_k\d+\(\(x0, x1\), 64, 4\)$",
        before,
        re.MULTILINE,
    )
    adjusted: str = before.replace(
        invocation,
        "    " + tile + "\n" + invocation.replace("64, 4)", "block0, warps0)"),
    )
    if stages:
        assert adjusted.count("num_stages=1,") == 1
        adjusted = adjusted.replace(
            "num_stages=1,", "num_stages=(3 if block == 16 else 1),"
        )
    folder: Path = out / ("tile_stage" if stages else "tile_only")
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(multi / "model.py", folder / "model.py")
    (folder / name).write_text(adjusted, encoding="utf-8")
    (folder / "control.patch").write_text(
        "".join(
            difflib.unified_diff(
                before.splitlines(keepends=True),
                adjusted.splitlines(keepends=True),
                fromfile=f"a/{name}",
                tofile=f"b/{name}",
            )
        ),
        encoding="utf-8",
    )
    return folder


def _observe(
    module: ModuleType, model: nn.Module, prompt: Tensor
) -> tuple[Tensor, Record]:
    # The first prefill includes a single-row tail at the final layer.
    # Trace the actual calls (including cached closures) outside the clock.
    forward: Any = model.forward.__code__
    replay: Any = torch.cuda.CUDAGraph.replay.__code__
    widths: list[int] = []
    events: list[Record] = []
    replays: int = 0
    sidecar: ModuleType = module._proofline_gpu
    file: str = sidecar.__file__
    choices: dict[tuple[int, int], Record] = {}

    def profile(frame: FrameType, event: str, result: Any) -> None:
        nonlocal replays
        code: Any = frame.f_code
        if code is forward and event == "call":
            widths.append(frame.f_locals["tokens"].shape[1])
            return
        if code is replay and event == "call":
            replays += 1
            return
        if code.co_filename != file:
            return
        if not (code.co_name.startswith("_launch_") or code.co_name == "warmed"):
            return
        local: Record = frame.f_locals
        args: tuple[Any, ...] = local.get("args", ())
        if len(args) != 2 or args[0].shape[-1] != 344:
            return
        rows: int = args[0].numel() // 344
        tile: int = local["block"]
        if event == "call":
            if "warps" in local:
                choices[rows, tile] = {
                    "rows": rows,
                    "tile": tile,
                    "warps": local["warps"],
                }
            events.append(
                {
                    "forward": len(widths),
                    "tokens": widths[-1],
                    "rows": rows,
                    "tile": tile,
                    "binding": code.co_name,
                }
            )
        if event == "return" and (compiled := local.get("compiled")) is not None:
            metadata: Any = compiled.metadata
            choices[rows, tile].update(
                shared_bytes=metadata.shared,
                num_stages=metadata.num_stages,
                registers=compiled.n_regs,
                warps=metadata.num_warps,
            )

    previous: Any = sys.getprofile()
    try:
        sys.setprofile(profile)
        result: Tensor = decode._generate(model, prompt, CASE.steps)
    finally:
        sys.setprofile(previous)
    return result, {
        "widths": widths,
        "graph_replays": replays,
        "choices": list(choices.values()),
        "calls": events,
    }


def _clock(
    models: dict[str, Module],
    prompts: list[Tensor],
    reference: list[Tensor],
    blocks: int,
    seed: int,
) -> Record:
    order: list[list[str]] = _orders(list(models), blocks, seed)
    data: dict[str, list[float]] = {k: [] for k in models}
    submit: dict[str, list[float]] = {k: [] for k in models}
    outputs: dict[str, list[Tensor]] = {k: [] for k in models}
    torch.cuda.synchronize()
    for i, row in enumerate(order):
        x: Tensor = prompts[i % len(prompts)]
        for label in row:
            model: nn.Module = models[label][1]
            started: int = time.perf_counter_ns()
            output: Tensor = decode._generate(model, x, CASE.steps)
            sent: int = time.perf_counter_ns()
            torch.cuda.synchronize()
            finished: int = time.perf_counter_ns()
            outputs[label].append(output)
            data[label].append((finished - started) / 1000)
            submit[label].append((sent - started) / 1000)
        if (i + 1) % len(models) == 0:
            print("balanced block", (i + 1) // len(models), "of", blocks, flush=True)
    expected: Tensor = torch.stack(
        [reference[i % len(prompts)] for i in range(len(order))]
    )
    draws: np.ndarray = np.random.default_rng(seed + 1).integers(
        blocks, size=(5000, blocks)
    )
    arms: Record = {}
    for name, samples in data.items():
        observed: Tensor = torch.stack(outputs[name])
        if not torch.equal(expected, observed):
            raise RuntimeError(f"{name}: actual request outputs diverged")
        arms[name] = {
            "wall_us": median(samples),
            "wall_p90_us": float(np.quantile(samples, 0.9)),
            "submit_us": median(submit[name]),
            "wall_samples_us": samples,
            "submit_samples_us": submit[name],
            "throughput_tokens_s": CASE.batch * CASE.steps * 1e6 / median(samples),
            "matched_generated_ids": len(samples) * CASE.batch * CASE.steps,
            **{
                "vs_" + base: ratio(values, samples, draws)
                for base, values in data.items()
            },
        }
        print(
            f"{name:>15}: {median(samples) / 1000:.3f} ms; vs multi {arms[name]['vs_multiversion']}",
            flush=True,
        )
    return {"order": order, "arms": arms, "rounds": len(order), "blocks": blocks}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("build/dispatch-bench/ablation")
    )
    parser.add_argument("--blocks", type=int, default=7)
    parser.add_argument("--seed", type=int, default=1224)
    args: argparse.Namespace = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if Path(__file__).resolve() != (args.out / "reproduce.py").resolve():
        shutil.copyfile(__file__, args.out / "reproduce.py")
    paths: dict[str, Path] = {
        "multiversion": Routes["multiversion"],
        "tile_only": _variant(args.out, False),
        "tile_stage": _variant(args.out, True),
        "adaptive": Routes["adaptive"],
        "static": Routes["static"],
        "bound_static": Routes["static"],
        "previous": Routes["old"],
    }
    run.configure()
    weights: Path = Routes["eager"] / "stories260K.pt"
    state: Record = torch.load(weights, map_location="cpu", weights_only=True)
    with gpu_phase(timing=False), torch.inference_mode():
        report: Record = {
            "environment": {
                **run._environment(),
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
            },
            "sources": {
                k: {"path": str(v), "sha256": fingerprint(v)} for k, v in paths.items()
            },
            "method": {
                "seed": args.seed,
                "case": CASE.name,
                "weights": run._digest(weights),
                "tile_only": "multiversion with the packed FFN cold tile selected by M using the adaptive table",
                "tile_stage": "tile_only with num_stages=3 only at block=16",
                "bound_static": "isolated copy of static reusing the Triton launch runner for this fixed geometry",
                "previous": "archived runnable export, packed FFN disabled",
                "clock": "one fresh full upstream greedy request, warm processes, synchronized, launch and per-request graph capture included",
                "order": "rotating permutations of shuffled routes; same held-out prompt for each paired round; 5000 whole-block bootstrap draws; ratios baseline/arm",
            },
            "probes": {},
        }
        prompts: list[Tensor] = decode._prompts(CASE, "cuda")
        train: Tensor = prompts[0]
        held: list[Tensor] = [prompts[1], prompts[3]]
        original: nn.Module = _load(Routes["eager"], state, "cuda")[1]
        warm_expected: Tensor = decode._generate(original, train, CASE.steps)
        reference: list[Tensor] = [
            decode._generate(original, p, CASE.steps) for p in held
        ]
        report["held_digests"] = [
            decode._generated_digest(t.cpu(), CASE.prompt) for t in reference
        ]
        models: dict[str, Module] = {
            k: _load(v, state, "cuda") for k, v in paths.items()
        }
        static: ModuleType = models["bound_static"][0]._proofline_gpu
        prepare: Any = models["multiversion"][0]._proofline_gpu._triton_runner
        for key, value in list(vars(static).items()):
            if key.startswith("_kernel_"):
                setattr(static, key, _ReuseCompiled(value, prepare))
        for label, (module, model) in models.items():
            value, probe = _observe(module, model, train)
            report["probes"][label] = probe
            print(
                label,
                probe["choices"],
                probe["widths"],
                probe["graph_replays"],
                flush=True,
            )
            assert torch.equal(value, warm_expected), label
            assert probe["graph_replays"] == 30
            for x, expected in zip(held, reference, strict=True):
                assert torch.equal(decode._generate(model, x, CASE.steps), expected), (
                    label
                )
        for label in ("multiversion", "tile_only", "tile_stage", "adaptive", "static"):
            cases: dict[int, int] = {
                r["rows"]: r["tile"] for r in report["probes"][label]["choices"]
            }
            assert cases == {
                3584: 64,
                8: 16 if label in ("tile_only", "tile_stage", "adaptive") else 64,
            }, (label, cases)
        (args.out / "probes.json").write_text(json.dumps(report, indent=2) + "\n")
    with gpu_phase(timing=True), torch.inference_mode():
        for _, model in models.values():
            decode._generate(model, train, CASE.steps)
        report.update(_clock(models, held, reference, args.blocks, args.seed))
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
