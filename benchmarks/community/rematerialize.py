"""Measure the training trade-off of native source exports.

Run python -m benchmarks.community.rematerialize for CUDA or add --cpu for
small parity and saved-storage runs. The budget is the planner's activation
peak in bytes; by default it is halfway between its two extreme schedules.
The CUDA peak is measured separately for a whole forward, loss and backward.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from statistics import median
from types import ModuleType
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

import proofline._native
from proofline.source import compile_files

from . import deploy, fixtures, measure, run
from .hardware import SM86

Report = dict[str, Any]
Snapshot = dict[str, Tensor]


@dataclass(frozen=True)
class Workload:
    source: Path
    arguments: Report
    x: Tensor
    target: Tensor

    @property
    def language_model(self) -> bool:
        return "tokens" in self.arguments["inputs"]

    @cached_property
    def original(self) -> nn.Module:
        # Both exports are produced before importing any model code.
        if self.language_model:
            return fixtures.load(run.ASSETS, "stories")
        module: ModuleType = deploy._import(
            self.source.parent, self.source.stem, "_stack"
        )
        return module.TrainingStack(**self.arguments["bindings"])

    def instantiate(self, project: Path) -> nn.Module:
        template: nn.Module = self.original
        module: ModuleType = deploy._import(project, self.source.stem, "_training")
        model: nn.Module
        # Construct in place so the upstream embedding and output stay tied
        # even on torch versions that replace parameters during a transfer.
        with torch.device(self.x.device):
            if self.language_model:
                model = module.Transformer(module.ModelArgs(**vars(template.params)))
            else:
                model = module.TrainingStack(**self.arguments["bindings"])
        model.load_state_dict(template.state_dict(), strict=True)
        return model.train()

    def reset(self, model: nn.Module, seed: int) -> None:
        model.zero_grad(set_to_none=True)
        self.x.grad = None
        if self.language_model:
            model.last_loss = None
        torch.manual_seed(seed)

    def forward(self, model: nn.Module) -> tuple[Tensor, Tensor]:
        if self.language_model:
            logits: Tensor = model(self.x, self.target)
            return logits, model.last_loss
        output: Tensor = model(self.x)
        return output, F.mse_loss(output, self.target)


def _workload(key: str, folder: Path, args: argparse.Namespace) -> Workload:
    device: str = "cpu" if args.cpu else "cuda"
    torch.manual_seed(args.seed)
    if key == "stories":
        fixtures.prepare(run.ASSETS, [key])
        story: deploy.Workload = deploy.Workload(key, args.batch, args.sequence)
        arguments: Report = story.arguments()
        arguments["bindings"]["params.dropout"] = (
            0.05  # Pinned stories260K.pt model_args.
        )
        samples: Tensor = fixtures.inputs(
            run.ASSETS, key, args.batch, args.sequence + 1
        )[0]
        if args.batch > len(samples):
            samples = samples[torch.arange(args.batch) % len(samples)]
        tokens: Tensor = samples[:, :-1].contiguous().to(device)
        arguments["inputs"] = {
            name: {"shape": list(tokens.shape), "dtype": "int64", "device": device}
            for name in ("tokens", "targets")
        }
        return Workload(
            fixtures.source(run.ASSETS, key),
            {"entry": deploy.ENTRIES[key], **arguments},
            tokens,
            samples[:, 1:].contiguous().to(device),
        )
    source: Path = folder / "author" / "source_export.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile("examples/source_export.py", source)
    x: Tensor = torch.randn(args.rows, args.width)
    return Workload(
        source,
        {
            "entry": "TrainingStack",
            "bindings": {"depth": args.depth, "width": args.width},
            "inputs": {
                "x": {"shape": list(x.shape), "dtype": "fp32", "device": device}
            },
        },
        x.to(device).requires_grad_(),
        torch.randn_like(x).to(device),
    )


def _profile(path: Path | None) -> Report:
    profile: Report = json.loads(path.read_text()) if path else SM86
    # Keep upstream normalization on both sides. A simultaneous RMSNorm
    # substitution changes the forward numerics and its own saved tensors.
    return {
        **profile,
        "choices": {"rms_norm": "original", **profile.get("choices", {})},
    }


def _export(w: Workload, folder: Path, profile: Report, budget: int | None) -> Report:
    folder.mkdir(parents=True, exist_ok=True)
    project: Path = folder / "project"
    patch: Path = folder / "optimized.patch"
    request: Report = {
        "stage": "optimize",
        "training": True,
        "semantics": "algebraic",
        "backend": "torch",
        "profile": profile,
        "dtype": "fp32",
        "objective": "memory" if budget is None else "latency",
        "memory_budget": budget,
        **w.arguments,
    }
    doc: Report = compile_files(
        w.source,
        root=w.source.parent,
        project_root=w.source.parent,
        emit_source=project,
        emit_patch=patch,
        **request,
    )
    (folder / "plan.json").write_text(json.dumps(doc, indent=2) + "\n")
    deploy._verify_patch(w.source.parent, project, patch)
    decisions: list[Report] = doc["deployment"]["decisions"]
    choice: Report = next(
        (
            row
            for row in decisions
            if row["rule"] == "activation_checkpoint"
            and row["symbol"].endswith(w.arguments["entry"] + ".forward")
        ),
        {},
    )
    if not choice or (budget is None and choice["selected"] == "original"):
        raise RuntimeError(
            f"No rematerialization plan for {w.source}: {folder}/plan.json"
        )
    return {
        "request": request,
        "project": str(project),
        "patch_sha256": run._digest(patch),
        "patch_matches_export": True,
        "selected": choice["selected"],
        "reason": choice["reason"],
        "alternatives": {row["name"]: row for row in choice["alternatives"]},
    }


def _saved(w: Workload, model: nn.Module, seed: int) -> int:
    """Audit autograd's distinct private forward saves outside allocator/timing runs."""
    w.reset(model, seed)
    kept: set[torch.UntypedStorage] = set()

    def pack(t: Tensor) -> Tensor:
        kept.add(t.untyped_storage())
        return t.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        output, loss = w.forward(model)
    common: set[torch.UntypedStorage] = {
        t.untyped_storage()
        for t in (w.x, w.target, output, loss, *model.parameters(), *model.buffers())
    }
    loss.backward()
    return sum(s.nbytes() for s in kept - common)


def _snapshot(w: Workload, model: nn.Module, seed: int) -> Snapshot:
    """Perform a real SGD step on a disposable instance; keep every comparison on CPU."""
    optimizer: torch.optim.SGD = torch.optim.SGD(model.parameters(), lr=0.01)
    w.reset(model, seed)
    output, loss = w.forward(model)
    loss.backward()
    result: Snapshot = {
        "output": output.detach().cpu(),
        "loss": loss.detach().cpu(),
        "cpu_rng": torch.random.get_rng_state(),
    }
    if w.x.is_cuda:
        result["cuda_rng"] = torch.cuda.get_rng_state()
    if w.x.requires_grad:
        assert w.x.grad is not None
        result["input_gradient"] = w.x.grad.cpu()
    for name, param in model.named_parameters():
        if param.grad is None:
            raise RuntimeError(f"Missing gradient for {name}")
        result[f"gradient/{name}"] = param.grad.cpu()
    optimizer.step()
    for name, param in model.named_parameters():
        result[f"updated/{name}"] = param.detach().cpu()
    w.reset(model, seed)
    return result


def _parity(reference: Snapshot, actual: Snapshot) -> Report:
    torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-6)
    errors: dict[str, float] = {}
    for key, tensor in actual.items():
        if key.endswith("_rng"):
            continue
        field: str = key.partition("/")[0]
        delta: float = (tensor - reference[key]).abs().max().item()
        errors[field] = max(errors.get(field, 0.0), delta)
    return {
        "max_abs": errors,
        "parameter_gradients": sum(k.startswith("gradient/") for k in actual),
        "rng_equal": all(
            torch.equal(actual[k], reference[k]) for k in actual if k.endswith("_rng")
        ),
    }


def _peak(w: Workload, model: nn.Module, seed: int) -> Report:
    # One resident model. Separate forward and backward high-water marks
    # include visible outputs, gradients, replay and transient allocations.
    # Neither peak is a sum of storage sizes or the allocator's reserved pool.
    w.reset(model, seed)
    torch.cuda.synchronize()
    base: int = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output, loss = w.forward(model)
    torch.cuda.synchronize()
    forward: int = torch.cuda.memory_allocated()
    f_peak: int = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    loss.backward()
    torch.cuda.synchronize()
    b_peak: int = torch.cuda.max_memory_allocated()
    del output, loss
    if w.language_model:
        model.last_loss = None
    return {
        "baseline": base,
        "forward_end": forward,
        "forward_peak": f_peak,
        "backward_peak": b_peak,
        "step_peak": max(f_peak, b_peak),
        "step_peak_above_baseline": max(f_peak, b_peak) - base,
        "end_with_grads": torch.cuda.memory_allocated(),
    }


def _observe(w: Workload, project: Path, seed: int, row: Report) -> Snapshot:
    gc.collect()
    model: nn.Module = w.instantiate(project)
    row["saved_private_bytes"] = _saved(w, model, seed)
    if w.x.is_cuda:
        for i in range(5):
            w.reset(model, seed + i)
            w.forward(model)[1].backward()
        samples: list[Report] = [_peak(w, model, seed + i) for i in range(3)]
        row["allocated_samples_bytes"] = samples
        row["allocated_bytes"] = {
            field: median(s[field] for s in samples) for field in samples[0]
        }
    return _snapshot(w, model, seed)


def _wall_us(w: Workload, model: nn.Module, seed: int) -> float:
    w.reset(model, seed)
    torch.cuda.synchronize()
    start: int = time.perf_counter_ns()
    output, loss = w.forward(model)
    loss.backward()
    torch.cuda.synchronize()
    elapsed: int = time.perf_counter_ns() - start
    del output, loss
    return elapsed / 1e3


def _time(w: Workload, project: Path, args: argparse.Namespace) -> Report:
    models: tuple[nn.Module, nn.Module] = (
        w.instantiate(w.source.parent),
        w.instantiate(project),
    )
    counts: list[int] = [0, 0]

    def sample(side: int, _: Tensor) -> float:
        counts[side] += 1
        return _wall_us(w, models[side], args.seed + counts[side])

    for _ in range(8):
        sample(0, w.x)
        sample(1, w.x)
    timing: Report = measure._pairs(sample, [w.x], args.pairs, args.seed)
    units: int = w.x.numel() if w.language_model else w.x.size(0)
    timing["unit"] = "tokens" if w.language_model else "rows"
    for side in ("reference", "candidate"):
        timing[side + "_per_second"] = 1e6 * units / timing[side + "_us"]
    return timing


def _study(
    w: Workload, folder: Path, args: argparse.Namespace, profile: Report
) -> Report:
    memory: Report = _export(w, folder / "memory", profile, None)
    peaks: dict[str, int] = {
        name: int(row["peak_bytes"]) for name, row in memory["alternatives"].items()
    }
    budget: int = (
        args.memory_budget
        if args.memory_budget is not None
        else (peaks["original"] + peaks[memory["selected"]]) // 2
    )
    variants: Report = {
        "original": {"project": str(w.source.parent)},
        "memory": memory,
        "budget": _export(w, folder / "budget", profile, budget),
    }
    reference: Snapshot = _observe(w, w.source.parent, args.seed, variants["original"])
    for name in ("memory", "budget"):
        result: Report = variants[name]
        project: Path = Path(result["project"])
        result["parity"] = _parity(reference, _observe(w, project, args.seed, result))
        print(
            f"{folder.name}/{name}: {result['selected']}, "
            f"private saves {variants['original']['saved_private_bytes']} → "
            f"{result['saved_private_bytes']} B",
            flush=True,
        )
        if w.x.is_cuda:
            timing: Report = _time(w, project, args)
            result["paired_wall"] = timing
            original: int = variants["original"]["allocated_bytes"]["step_peak"]
            current: int = result["allocated_bytes"]["step_peak"]
            result["peak_reduction_fraction"] = 1 - current / original
            print(
                f"  CUDA peak {original / 2**20:.2f} → {current / 2**20:.2f} MiB; "
                f"forward + backward {timing['reference_us'] / 1e3:.3f} → "
                f"{timing['candidate_us'] / 1e3:.3f} ms",
                flush=True,
            )
    return {
        "source_sha256": run._digest(w.source),
        "parameters": sum(p.numel() for p in w.original.parameters()),
        "loss": reference["loss"].item(),
        "variants": variants,
    }


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", choices=("stories", "mlp"), default=["stories", "mlp"]
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=1223)
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--rows", type=int)
    parser.add_argument(
        "--batch", type=int, help="Stories batch, cycling through the 16 prompts"
    )
    parser.add_argument("--sequence", type=int)
    parser.add_argument(
        "--memory-budget", type=int, help="Activation bytes for the budget arm"
    )
    parser.add_argument(
        "--profile", type=Path, help="Override the SM86 planning profile"
    )
    parser.add_argument("--output", type=Path)
    args: argparse.Namespace = parser.parse_args()
    if args.pairs < 4 or args.pairs % 4:
        parser.error("--pairs must be a positive multiple of four")
    args.rows = args.rows or (128 if args.cpu else 8192)
    args.batch = args.batch or (2 if args.cpu else 16)
    args.sequence = args.sequence or (64 if args.cpu else 256)
    run.configure()
    profile: Report = _profile(args.profile)
    out: Path = args.output or run.OUT / "rematerialize" / (
        "cpu" if args.cpu else "cuda"
    )
    report: Report = {
        "seed": args.seed,
        "pairs": 0 if args.cpu else args.pairs,
        "environment": {
            "device": "cpu",
            "torch": str(torch.__version__),
            "python": sys.version,
            "proofline_native_sha256": run._digest(Path(proofline._native.__file__)),
        }
        if args.cpu
        else run._environment(),
        "upstream": fixtures.MODELS["stories"] if "stories" in args.models else {},
        "cases": {},
    }
    for key in args.models:
        folder: Path = out / key
        workload: Workload = _workload(key, folder, args)
        report["cases"][key] = _study(workload, folder, args, profile)
        del workload
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(out / "report.json")


if __name__ == "__main__":
    main()
