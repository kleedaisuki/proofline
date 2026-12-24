"""Run with python -m benchmarks.community.run from the repository root."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import triton
from torch import Tensor, fx, nn

import proofline._native
from proofline.compiler.fx_rewrites import optimize_fx_module
from proofline.source import compile_files

from . import activation, cora, fixtures, measure, mnist

OUT: Path = Path("build/community")
ASSETS: Path = OUT / "assets"
IR: Path = OUT / "ir"
MODELS: tuple[str, ...] = ("cora", "mnist", "v2", "v3", "resnet", "espcn", "stories")
Report = dict[str, Any]


@dataclass
class Case:
    name: str
    reference: nn.Module
    candidate: nn.Module
    batches: list[Tensor]
    method: str
    details: Report


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _environment() -> Report:
    smi: str | None = shutil.which("nvidia-smi")
    if not smi and Path("/usr/lib/wsl/lib/nvidia-smi").is_file():
        smi = "/usr/lib/wsl/lib/nvidia-smi"
    device: Any = torch.cuda.get_device_properties(0)
    return {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "system": platform.platform(),
        "python": sys.version,
        "gpu": device.name,
        "memory_bytes": device.total_memory,
        "sm": [device.major, device.minor],
        "driver": subprocess.check_output(
            [smi, "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip()
        if smi
        else None,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "triton": triton.__version__,
        "proofline_native_sha256": _digest(Path(proofline._native.__file__)),
        "dtype": "fp32",
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "threads": torch.get_num_threads(),
    }


def _chains(files: list[Path]) -> Report:
    edits: list[Report] = []
    for path in files:
        doc: Report = json.loads(path.read_text())
        fn: Report = doc["optimization"]["functions"][0]
        edits.extend(
            {"ir": str(path), **e} for e in fn["edits"] if e["action"] == "reassociate"
        )
    return {"edits": edits}


def _graph_cases(*, dense_only: bool) -> Iterator[Case]:
    model, x, y, tr, va, te = cora.load("cuda")
    checkpoint: Path = OUT / "cora-42.pt"
    if checkpoint.is_file():
        model.load_state_dict(
            torch.load(checkpoint, weights_only=True, map_location="cuda")
        )
    else:
        cora.train(model, x, y, tr)
        torch.save(model.state_dict(), checkpoint)
    candidate: nn.Module = cora.optimize(model.eval(), x)
    details: Report = _chains(
        [IR / f"cora-{name}.json" for name in ("first", "second")]
    )
    details.update(
        revision=cora.REV,
        checkpoint_sha256=_digest(checkpoint),
        split=[int(mask.sum()) for mask in (tr, va, te)],
        seed=42,
        epochs=200,
        adjacency_nnz=int(torch.count_nonzero(model.conv1.A_hat)),
    )
    with torch.inference_mode():
        original: Tensor = model(x)
        details["test_correct"] = int((original[te].argmax(1) == y[te]).sum())
    yield Case("cora-dense", model, candidate, [x], "source-ssa", details)
    if dense_only:
        return
    # Apply the same product trees with *both* adjacency operands in CSR.
    # This is a layout sensitivity experiment, not a Proofline sparsification.
    for slot in ("conv1", "conv2"):
        layer: nn.Module = getattr(model, slot)
        layer.A_hat = layer.A_hat.to_sparse_csr()
        getattr(candidate, slot).A_hat = layer.A_hat
    with torch.inference_mode():
        torch.testing.assert_close(model(x), original, rtol=1e-4, atol=1e-4)
    yield Case("cora-csr", model, candidate, [x], "source-ssa/CSR-control", details)


def _mnist_cases() -> Iterator[Case]:
    model, x, y = mnist.load()
    model.cuda()
    x, y = x.cuda(), y.cuda()
    merged: nn.Module = mnist.merged(model)
    for batch in (1, 128):
        samples: list[Tensor] = (
            list(x[::79].split(1)) if batch == 1 else list(x[:9984].split(batch))
        )
        selected: nn.Module = mnist.optimize(model, samples[0])
        chains: Report = _chains(
            [IR / f"mnist-b{batch}-{slot}.json" for slot in mnist.SLOTS]
        )
        for variant, candidate, method in (
            ("ssa", selected, "source-ssa"),
            ("merged", merged, "manual-fixed-weight-control"),
        ):
            details: Report = {
                "revision": mnist.REV,
                "checkpoint_sha256": _digest(mnist.ROOT / "best.pt"),
                **(chains if variant == "ssa" else {}),
            }
            if batch == 128:
                # Include the partial last batch in the test-set comparison;
                # only full-sized batches participate in the latency pairs.
                with torch.inference_mode():
                    base: Tensor = torch.cat([model(b) for b in x.split(batch)])
                    changed: Tensor = torch.cat([candidate(b) for b in x.split(batch)])
                    details["test_set"] = measure.agreement(base, changed, True)
                    details["test_correct"] = int((changed.argmax(1) == y).sum())
            yield Case(
                f"mnist-{variant}-b{batch}", model, candidate, samples, method, details
            )


def _pretrained_cases(key: str) -> Iterator[Case]:
    source: Path = fixtures.source(ASSETS, key)
    doc: Report = compile_files(source, stage="optimize", semantics="algebraic")
    (IR / f"{key}.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    for batch, sequence in (
        [(1, 128), (1, 512)] if key == "stories" else [(1, 0), (8, 0)]
    ):
        model: nn.Module = fixtures.load(ASSETS, key)
        cpu: list[Tensor] = fixtures.inputs(ASSETS, key, batch, sequence)
        example: Tensor = cpu[0]
        batches: list[Tensor] = [t.cuda() for t in cpu]
        candidate: nn.Module
        details: Report
        if key == "stories":
            candidate, details = activation.stories(model, example, source, OUT)
            yield Case(
                f"stories-t{sequence}",
                model.cuda(),
                candidate.cuda(),
                batches,
                "source-triton/RMSNorm-adapter",
                details,
            )
            continue
        folded: fx.GraphModule
        counters: dict[str, int]
        with torch.no_grad():
            folded, counters = optimize_fx_module(model, example, semantics="algebraic")
        name: str = f"{key}-fx-b{batch}"
        (IR / f"{name}.py").write_text(folded.code, encoding="utf-8")
        if key == "v3":
            candidate, details = activation.optimize(model, example, source, OUT)
        yield Case(name, model.cuda(), folded.cuda(), batches, "fx", counters)
        if key == "v3":
            yield Case(
                f"v3-activation-b{batch}",
                model,
                candidate.cuda(),
                batches,
                "source-triton/activation-adapter",
                details,
            )
            joint: fx.GraphModule = activation.combine(
                folded, candidate, details["bindings"]
            )
            name = f"v3-joint-b{batch}"
            (IR / f"{name}.py").write_text(joint.code, encoding="utf-8")
            yield Case(
                name, model, joint, batches, "fx+source-triton", {**counters, **details}
            )


def cases_for(key: str, *, dense_only: bool) -> Iterator[Case]:
    if key == "cora":
        yield from _graph_cases(dense_only=dense_only)
    elif key == "mnist":
        yield from _mnist_cases()
    else:
        yield from _pretrained_cases(key)


def configure() -> None:
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    IR.mkdir(parents=True, exist_ok=True)


def _run(case: Case, pairs: int, seed: int, inductor: bool) -> Report:
    result: Report = measure.compare(
        case.reference,
        case.candidate,
        case.batches,
        pairs=pairs,
        seed=seed,
        inductor=inductor,
        classify=not case.name.startswith("espcn"),
        prepare_graph=activation.stage_last_index
        if case.name.startswith("stories")
        else None,
    )
    print(f"{case.name:22} ", end="")
    for name in ("compiled" if inductor else "eager", "graph"):
        times: Report = result[name]
        print(
            f"{name}: {times['reference_us']:8.2f} -> {times['candidate_us']:8.2f} us "
            f"({times['paired_speedup']:5.2f}x)  ",
            end="",
        )
    print(f"max abs: {result['accuracy']['max_abs']:.3g}", flush=True)
    return {"method": case.method, "details": case.details, **result}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--pairs", type=int, default=64, help="Multiple of four")
    parser.add_argument(
        "--seed", type=int, default=33, help="Timing order and bootstrap seed"
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--inductor",
        action="store_true",
        help="Compile both sides of each dense case with torch.compile(fullgraph=True)",
    )
    args: argparse.Namespace = parser.parse_args()
    if args.pairs < 4 or args.pairs % 4:
        parser.error("--pairs must be a positive multiple of four")
    if args.report is None:
        args.report = OUT / ("inductor.json" if args.inductor else "cuda.json")
    configure()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if any(key in fixtures.MODELS for key in args.models):
        fixtures.prepare(ASSETS, args.models)
    report: Report = {
        "environment": _environment(),
        "pairs": args.pairs,
        "seed": args.seed,
        "inductor": args.inductor,
        "upstream": fixtures.MODELS,
        "cases": {},
    }
    print(report["environment"], flush=True)
    for key in args.models:
        for case in cases_for(key, dense_only=args.inductor):
            report["cases"][case.name] = _run(
                case, args.pairs, args.seed, args.inductor
            )
            args.report.write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            del case
    print(args.report)


if __name__ == "__main__":
    main()
