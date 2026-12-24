"""Export the seven pinned projects, apply their patches and run their real entry points.

Run `python -m benchmarks.community.deploy --cpu` for the portable deployment
journey. Omit --cpu for CUDA timings, or add --inductor to compile both sides.
Each shape has its own project, patch and complete native optimization report.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import importlib.util
import inspect
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

import proofline._native
from proofline.source import Backend, Objective, SourceSession, compile_files

from . import activation, cora, fixtures, measure, mnist, run

Report = dict[str, Any]
ENTRIES: dict[str, str] = {
    "cora": "GCN_Module",
    "mnist": "MNIST_MLP_LoRA",
    "stories": "Transformer",
    "v2": "MobileNetV2",
    "v3": "MobileNetV3",
    # The ResNet factory passes its BasicBlock class to the constructor.
    # Select both definitions instead of following just the outer forward.
    "resnet": "",
    "espcn": "ESPCN",
}


@dataclass(frozen=True)
class Workload:
    key: str
    batch: int
    sequence: int = 0

    @property
    def name(self) -> str:
        if self.key == "cora":
            return "cora-dense"
        return (
            f"stories-t{self.sequence}"
            if self.sequence
            else f"{self.key}-b{self.batch}"
        )

    @property
    def project(self) -> Path:
        if self.key in ("cora", "mnist"):
            return run.ASSETS / self.key
        return fixtures.source(run.ASSETS, self.key).parent

    def arguments(self) -> Report:
        # All dimensions are workload facts. The compiler sees only these
        # and the original files, never a constructed model or a trace.
        if self.key == "cora":
            return {
                "inputs": {"X": [2708, 1433]},
                "members": {"GCN_Layer.A_hat": [2708, 2708]},
                "bindings": {"nfeat": 1433, "nhid": 16, "nout": 7},
            }
        if self.key == "stories":
            return {
                "inputs": {"tokens": {"shape": [1, self.sequence], "dtype": "int64"}},
                "bindings": {
                    "params.dim": 64,
                    "params.n_layers": 5,
                    "params.n_heads": 8,
                    "params.n_kv_heads": 4,
                    "params.hidden_dim": 172,
                    "params.vocab_size": 512,
                    "params.multiple_of": 4,
                    "params.max_seq_len": 512,
                },
            }
        if self.key == "mnist":
            return {"inputs": {"x": [self.batch, 1, 28, 28]}}
        if self.key == "resnet":
            return {}
        if self.key == "espcn":
            return {
                "inputs": {"x": [self.batch, *fixtures.MODELS[self.key]["input"][1:]]},
                "bindings": {"scale_factor": 3},
            }
        return {"inputs": {"x": [self.batch, *fixtures.MODELS[self.key]["input"][1:]]}}


def _workloads(keys: Sequence[str]) -> Iterator[Workload]:
    fixtures.prepare(run.ASSETS, keys)
    for key in keys:
        if key == "cora":
            cora.fetch()
            yield Workload(key, 1)
        elif key == "stories":
            for length in (128, 512):
                yield Workload(key, 1, length)
        else:
            if key == "mnist":
                mnist.fetch()
            for batch in (1, 128 if key == "mnist" else 8):
                yield Workload(key, batch)


def _verify_patch(original: Path, exported: Path, patch: Path) -> None:
    """Apply at a fresh project root, even when running under this checkout's Git."""
    scratch: Path = Path(".temp")
    scratch.mkdir(exist_ok=True)

    def tree(root: Path) -> dict[Path, str]:
        return {
            path.relative_to(root): run._digest(path)
            for path in root.rglob("*")
            if path.is_file() and not {".git", "__pycache__"}.intersection(path.parts)
        }

    with tempfile.TemporaryDirectory(dir=scratch) as name:
        checkout: Path = Path(name)
        shutil.copytree(original, checkout, dirs_exist_ok=True)
        if patch.stat().st_size:
            subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
            subprocess.run(
                ["git", "apply", str(patch.resolve())], cwd=checkout, check=True
            )
        expected, actual = tree(checkout), tree(exported)
        if actual != expected:
            changed: list[Path] = sorted(
                path
                for path in expected.keys() | actual.keys()
                if expected.get(path) != actual.get(path)
            )
            raise RuntimeError(
                f"{patch}: patch and exported project differ at {changed}"
            )


def _export(
    w: Workload,
    folder: Path,
    backend: Backend,
    gpu: str,
    profile: Report,
    objective: Objective | None = None,
    memory_budget: str | None = None,
    session: SourceSession | None = None,
    *,
    instrument_dispatch: bool = False,
    cuda_graphs: bool = True,
) -> Report:
    folder.mkdir(parents=True, exist_ok=True)
    project: Path = folder / "project"
    patch: Path = folder / "optimized.patch"
    doc: Report = compile_files(
        w.project,
        session=session,
        root=w.project,
        project_root=w.project,
        stage="optimize",
        entry=ENTRIES[w.key],
        semantics="numerical",
        backend=backend,
        gpu=gpu,
        profile=profile,
        objective=objective,
        memory_budget=memory_budget,
        instrument_dispatch=instrument_dispatch,
        cuda_graphs=cuda_graphs,
        frozen=True,
        inference=True,
        emit_source=project,
        emit_patch=patch,
        **w.arguments(),
    )
    (folder / "plan.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _verify_patch(w.project, project, patch)
    deployment: Report = doc["deployment"]
    selected: list[str] = [
        row["rule"] for row in deployment["decisions"] if row["selected"] != "original"
    ]
    return {
        "request": {"entry": ENTRIES[w.key], **w.arguments()},
        "project": str(project),
        "patch": str(patch),
        "patch_sha256": run._digest(patch),
        "patch_matches_export": True,
        "files": deployment["files"],
        "cuda_graphs": deployment.get("cuda_graphs", False),
        "replay_entries": deployment.get("replay_entries", []),
        "rules": selected,
        "implementations": {
            entry["site"]: entry["selected"] for entry in deployment["decisions"]
        },
        "reuse": session.stats if session is not None else {},
    }


@contextmanager
def _alias(name: str, module: ModuleType) -> Iterator[None]:
    prior: ModuleType | None = sys.modules.get(name)
    sys.modules[name] = module
    try:
        yield
    finally:
        if prior is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = prior


def _import(root: Path, module: str, name: str) -> ModuleType:
    # Separate package identities make relative imports (notably .lora)
    # resolve within the correct tree even with multiple exported revisions
    # of the same workload in one process. Sidecar counters are per revision.
    while name in sys.modules:
        name += "_"
    package: ModuleType = ModuleType(name)
    package.__path__ = [str(root.resolve())]
    package.__spec__ = ModuleSpec(name, loader=None, is_package=True)
    sys.modules[name] = package
    if module != "GNN_model":
        return importlib.import_module(f"{name}.{module}")

    def load_gcn() -> ModuleType:
        with _alias("utils_load", importlib.import_module(f"{name}.utils_load")):
            return importlib.import_module(f"{name}.GNN_model")

    if importlib.util.find_spec("matplotlib") is not None:
        return load_gcn()
    # The upstream training script imports pyplot for the optional loss
    # plot. Only that unused dependency is absent on a headless checkout.
    plot: ModuleType = ModuleType("matplotlib")
    plot.pyplot = ModuleType("matplotlib.pyplot")
    with _alias("matplotlib", plot), _alias("matplotlib.pyplot", plot.pyplot):
        return load_gcn()


def _graph(project: Path, device: str) -> tuple[nn.Module, nn.Module, list[Tensor]]:
    source: ModuleType = _import(cora.ROOT, "GNN_model", "_cora_original")
    target: ModuleType = _import(project, "GNN_model", "_cora_export")
    np.random.seed(42)
    f, a, labels, tr, _, _ = source.ut.load_data(
        str(cora.ROOT / "cora.content"), str(cora.ROOT / "cora.cites")
    )
    adj: Tensor = torch.from_numpy(a).float()
    x: Tensor = torch.from_numpy(f / f.sum(1, keepdims=True)).float().to(device)

    def construct(module: ModuleType) -> nn.Module:
        model: nn.Module = module.GCN_Module(
            adj, x.shape[1], 16, source.ut.get_nclass(labels)
        )
        # The author's A_hat fields are ordinary tensors, outside Module.to.
        for layer in (model.conv1, model.conv2):
            layer.A_hat = layer.A_hat.to(device)
        return model.to(device).eval()

    torch.manual_seed(42)
    reference: nn.Module = construct(source)
    checkpoint: Path = run.OUT / "cora-42.pt"
    if not checkpoint.is_file():
        y: Tensor = torch.as_tensor(labels, device=device, dtype=torch.long).flatten()
        cora.train(reference, x, y, torch.as_tensor(tr, device=device))
        torch.save(reference.state_dict(), checkpoint)
    reference.load_state_dict(
        torch.load(checkpoint, weights_only=True, map_location=device)
    )
    return reference, construct(target), [x]


def _models(
    w: Workload, project: Path, device: str
) -> tuple[nn.Module, nn.Module, list[Tensor]]:
    if w.key == "cora":
        return _graph(project, device)
    alias: str = "_export_" + w.name.replace("-", "_")
    reference: nn.Module
    candidate: nn.Module
    batches: list[Tensor]
    if w.key == "mnist":
        source: ModuleType = _import(
            mnist.ROOT / "src", "models", "_mnist_original_" + str(w.batch)
        )
        target: ModuleType = _import(project / "src", "models", alias)
        torch.manual_seed(42)
        reference = source.MNIST_MLP_LoRA()
        x, y = mnist._split(mnist.ROOT, "t10k")
        checkpoint: Path = mnist.ROOT / "best.pt"
        if not checkpoint.is_file():
            mnist._train(reference, x, y, mnist.ROOT)
        reference.load_state_dict(
            torch.load(checkpoint, weights_only=True, map_location="cpu")
        )
        candidate = target.MNIST_MLP_LoRA()
        batches = list((x[::79] if w.batch == 1 else x[:9984]).split(w.batch))
    else:
        reference = fixtures.load(run.ASSETS, w.key)
        module: ModuleType = _import(
            project, fixtures.source(run.ASSETS, w.key).stem, alias
        )
        if w.key == "stories":
            candidate = module.Transformer(module.ModelArgs(**vars(reference.params)))
        elif w.key == "v2":
            candidate = module.mobilenet_v2(False)
        elif w.key == "v3":
            candidate = module.mobilenetv3_small()
        elif w.key == "resnet":
            candidate = module.cifar10_resnet20()
        else:
            candidate = module.ESPCN(3)
        batches = fixtures.inputs(run.ASSETS, w.key, w.batch, w.sequence)
    return (
        reference.to(device).eval(),
        candidate.to(device).eval(),
        [b.to(device) for b in batches],
    )


def _stage_index(model: nn.Module) -> None:
    if "h[:, [-1], :]" in inspect.getsource(model.forward):
        activation.stage_last_index(model)


def _dispatch_calls(model: nn.Module) -> Report:
    # Sidecar counters record actual Python dispatches, including capture
    # and fallback. Graph replay executes its recorded kernels directly.
    owners: set[str] = {type(layer).__module__ for layer in model.modules()}
    calls: Report = {}
    for name, module in tuple(sys.modules.items()):
        if name.rpartition(".")[0] in owners and isinstance(module, ModuleType):
            stats: Any = vars(module).get("proofline_dispatch_stats")
            if callable(stats):
                calls[name] = stats()
    return calls


def _diagnose(w: Workload, row: Report, diagnostic: Report, device: str) -> Report:
    # Keep counters out of the measured program. Compare the chosen
    # implementations, since the two patches necessarily differ in telemetry.
    if (
        diagnostic["implementations"] != row["implementations"]
        or diagnostic["replay_entries"] != row["replay_entries"]
    ):
        raise RuntimeError(f"{w.name}: the instrumented deployment changed the plan")
    reference, candidate, inputs = _models(w, Path(diagnostic["project"]), device)
    candidate.load_state_dict(reference.state_dict(), strict=True)
    with torch.inference_mode():
        expected: Tensor = torch.cat([reference(x) for x in inputs])
        actual: Tensor = torch.cat([candidate(x) for x in inputs])
        return {
            **diagnostic,
            "phase": "separate host calls",
            "batches": len(inputs),
            "accuracy": measure.agreement(expected, actual, w.key != "espcn"),
            "dispatch_calls": _dispatch_calls(candidate),
        }


def _allocation_sample(model: nn.Module, x: Tensor) -> dict[str, int]:
    # Read the allocator while the result is live and again after release.
    # Logical tensor sizes omit rounding and may describe views of larger storage.
    torch.cuda.synchronize()
    baseline: int = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output: Tensor = model(x)
    torch.cuda.synchronize()
    peak: int = torch.cuda.max_memory_allocated()
    live: int = torch.cuda.memory_allocated()
    logical: int = output.numel() * output.element_size()
    del output
    torch.cuda.synchronize()
    end: int = torch.cuda.memory_allocated()
    return {
        "baseline_bytes": baseline,
        "peak_bytes": peak,
        "live_bytes": live,
        "end_bytes": end,
        "logical_output_bytes": logical,
        "increment_bytes": peak - baseline,
        "output_bytes": live - end,
        "temporary_bytes": peak - live,
    }


def _allocation_arm(model: nn.Module, x: Tensor) -> Report:
    preparation: dict[str, int] = _allocation_sample(model, x)
    baseline: int = preparation["baseline_bytes"]
    samples: list[dict[str, int]] = [_allocation_sample(model, x) for _ in range(3)]
    # Compare absolute peaks to the same post-load baseline. Prepared weights
    # stay resident across calls and are invisible to a per-call delta alone.
    return {
        "persistent_bytes": preparation["end_bytes"] - baseline,
        "preparation_peak_bytes": preparation["increment_bytes"],
        "inclusive_peak_bytes": max(s["peak_bytes"] for s in samples) - baseline,
        "increment_bytes": max(s["increment_bytes"] for s in samples),
        "output_bytes": max(s["output_bytes"] for s in samples),
        "temporary_bytes": max(s["temporary_bytes"] for s in samples),
        "reproducible": all(s == samples[0] for s in samples[1:]),
        "preparation": preparation,
        "samples": samples,
    }


def _memory(w: Workload, project: Path) -> Report:
    # Fresh imports isolate counters and the original eager code from the
    # capture-only Stories index staging. Warm libraries and generated kernels
    # before reloading, so the baseline excludes snapshots of the old weights.
    reference, candidate, inputs = _models(w, project, "cuda")
    x: Tensor = inputs[0]
    checkpoint: dict[str, Tensor] = {
        key: value.cpu() for key, value in reference.state_dict().items()
    }
    with torch.inference_mode():
        for _ in range(3):
            reference(x)
            candidate(x)
    reference.load_state_dict(checkpoint, strict=True)
    candidate.load_state_dict(checkpoint, strict=True)
    gc.collect()
    with torch.inference_mode():
        return {
            "reference": _allocation_arm(reference, x),
            "candidate": _allocation_arm(candidate, x),
        }


def _run(w: Workload, project: Path, args: argparse.Namespace) -> Report:
    reference, candidate, inputs = _models(w, project, "cpu" if args.cpu else "cuda")
    classify: bool = w.key != "espcn"
    # Populate every lazy cache using different parameters. A real user can
    # load an ordinary upstream checkpoint into an already warmed deployment.
    with torch.inference_mode():
        candidate(inputs[0])
    candidate.load_state_dict(reference.state_dict(), strict=True)
    with torch.inference_mode():
        warm: Report = measure.agreement(
            reference(inputs[0]), candidate(inputs[0]), classify
        )
        if candidate.state_dict().keys() != reference.state_dict().keys():
            raise RuntimeError(
                f"{w.name}: exported checkpoint keys changed after warm-up"
            )
        if args.cpu:
            expected: Tensor = torch.cat([reference(b) for b in inputs])
            if args.inductor:
                reference, candidate = measure.compile_pair(reference, candidate)
                measure.agreement(
                    expected, torch.cat([reference(b) for b in inputs]), classify
                )
            actual: Tensor = torch.cat([candidate(b) for b in inputs])
            return {
                "input": list(inputs[0].shape),
                "batches": len(inputs),
                "parameters": sum(p.numel() for p in reference.parameters()),
                "reload": warm,
                "accuracy": measure.agreement(expected, actual, classify),
                "dispatch_calls": _dispatch_calls(candidate),
            }
    inventory: Callable[[torch.cuda.CUDAGraph], Report] | None = None
    if args.inventory:
        from .launches import kernel_counts

        inventory = kernel_counts
    return {
        "reload": warm,
        **measure.compare(
            reference,
            candidate,
            inputs,
            classify=classify,
            pairs=args.pairs,
            seed=args.seed,
            inductor=args.inductor,
            graph_inventory=inventory,
            prepare_graph=_stage_index if w.key == "stories" else None,
        ),
        "dispatch_calls": _dispatch_calls(candidate),
    }


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=run.MODELS, default=run.MODELS)
    parser.add_argument("--pairs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=1223)
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Exercise loading and numerical parity on CPU instead of timing CUDA",
    )
    parser.add_argument(
        "--inductor", action="store_true", help="Compile both sides with Inductor"
    )
    parser.add_argument(
        "--inventory",
        action="store_true",
        help="Inspect both captured CUDA graphs with cuda-bindings after timing",
    )
    parser.add_argument(
        "--instrument-dispatch",
        action="store_true",
        help="After measurements, export an instrumented copy for separate host calls",
    )
    parser.add_argument(
        "--backend", choices=("auto", "torch", "inductor", "triton", "cuda")
    )
    parser.add_argument(
        "--gpu", default="", help="Optional native source cost profile preset"
    )
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--objective", choices=("latency", "memory"))
    parser.add_argument(
        "--memory-budget", help="Native planner budget in bytes or a size such as 1MiB"
    )
    parser.add_argument("--output", type=Path)
    args: argparse.Namespace = parser.parse_args()
    if args.pairs < 4 or args.pairs % 4:
        parser.error("--pairs must be a positive multiple of four")
    run.configure()
    backend: Backend = args.backend or ("inductor" if args.inductor else "torch")
    name: str = backend
    if args.memory_budget is not None:
        name += "-budget"
    elif args.objective == "memory":
        name += "-memory"
    if args.inductor and backend != "inductor":
        name += "-inductor"
    if args.cpu:
        name += "-cpu"
    out: Path = args.output or run.OUT / "deployed" / name
    out.mkdir(parents=True, exist_ok=True)
    profile: Report = json.loads(args.profile.read_text()) if args.profile else {}
    workloads: list[Workload] = list(_workloads(args.models))
    # Publish every project before importing its original or optimized modules.
    cases: Report = {}
    session: SourceSession = SourceSession()

    def publish(w: Workload, folder: Path, *, instrument: bool = False) -> Report:
        return _export(
            w,
            folder,
            backend,
            args.gpu,
            profile,
            args.objective,
            args.memory_budget,
            session=session,
            instrument_dispatch=instrument,
            # --inductor can also wrap a non-Inductor export. In this
            # comparison the harness owns capture on both compiled routes.
            cuda_graphs=not args.inductor,
        )

    for w in workloads:
        info: Report = publish(w, out / w.name)
        cases[w.name] = info
        print(
            f"{w.name}: patched {info['files']}; selected {info['rules']}", flush=True
        )
    session.clear()
    report: Report = {
        "backend": backend,
        "gpu": args.gpu,
        "profile": profile,
        "objective": args.objective,
        "memory_budget": args.memory_budget,
        "inductor": args.inductor,
        "dispatch_diagnostics": args.instrument_dispatch,
        "environment": {
            "device": "cpu",
            "torch": str(torch.__version__),
            "python": sys.version,
            "proofline_native_sha256": run._digest(Path(proofline._native.__file__)),
            "threads": torch.get_num_threads(),
        }
        if args.cpu
        else run._environment(),
        "upstream": {
            "cora": cora.REV,
            "mnist": mnist.REV,
            **{name: model["link"] for name, model in fixtures.MODELS.items()},
        },
        "pairs": 0 if args.cpu else args.pairs,
        "seed": args.seed,
        "cases": cases,
    }
    for w in workloads:
        row: Report = cases[w.name]
        row.update(_run(w, Path(row["project"]), args))
        checkpoint: Path = (
            run.OUT / "cora-42.pt"
            if w.key == "cora"
            else mnist.ROOT / "best.pt"
            if w.key == "mnist"
            else run.ASSETS / fixtures.MODELS[w.key]["weights"]["path"]
        )
        row["checkpoint_sha256"] = run._digest(checkpoint)
        summary: str = f"{w.name:20} max_abs={row['accuracy']['max_abs']:.3g}"
        if not args.cpu:
            for clock in ("compiled" if args.inductor else "eager", "graph"):
                times: Report = row[clock]
                summary += (
                    f"  {clock}: {times['reference_us']:.2f} → {times['candidate_us']:.2f} µs "
                    f"({times['paired_speedup']:.3f}x)"
                )
            if args.inventory:
                summary += (
                    f"  kernels: {[s['kernels'] for s in row['graph']['inventory']]}"
                )
        print(summary, flush=True)
        (out / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    if not args.cpu and not args.inductor:
        # Complete every latency pair before allocator or diagnostic replays.
        for w in workloads:
            row = cases[w.name]
            memory: Report = _memory(w, Path(row["project"]))
            row["memory"] = memory
            peaks: list[int] = [
                memory[arm]["inclusive_peak_bytes"]
                for arm in ("reference", "candidate")
            ]
            print(f"{w.name:20} warm + persistent: {peaks[0]:,} → {peaks[1]:,} bytes")
            (out / "report.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
    if args.instrument_dispatch:
        for w in workloads:
            row = cases[w.name]
            diagnostic: Report = publish(
                w, out / w.name / "diagnostic", instrument=True
            )
            row["diagnostic"] = _diagnose(
                w, row, diagnostic, "cpu" if args.cpu else "cuda"
            )
            (out / "report.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
    print(out / "report.json")


if __name__ == "__main__":
    main()
