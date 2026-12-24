"""Paired counterfactuals for deciding which optimizations to apply, and when."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from copy import copy, deepcopy
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from proofline.compiler.fx_rewrites import optimize_fx_module

from . import activation, fixtures, launches, lora, measure, projections, run

Report = dict[str, Any]


def graph_cases(inductor: bool) -> Iterator[run.Case]:
    for pair in run.cases_for("cora", dense_only=inductor):
        first: nn.Module = copy(pair.candidate)
        first._modules = pair.candidate._modules.copy()
        first.conv2 = pair.reference.conv2
        yield run.Case(
            pair.name + "-first",
            pair.reference,
            first,
            pair.batches,
            "upstream → first layer reordered",
            pair.details,
        )
        yield run.Case(
            pair.name + "-second",
            first,
            pair.candidate,
            pair.batches,
            "first layer reordered → both layers reordered",
            pair.details,
        )


def _standard_activations(module: nn.Module) -> None:
    # One H-Swish includes a nested hard sigmoid. Replace only the outer site.
    for name, child in module.named_children():
        kind: str = type(child).__name__
        if kind == "h_swish":
            setattr(module, name, nn.Hardswish())
        elif kind == "h_sigmoid":
            setattr(module, name, nn.Hardsigmoid())
        else:
            _standard_activations(child)


def vision_cases() -> Iterator[run.Case]:
    for batch in (1, 8):
        model: nn.Module = fixtures.load(run.ASSETS, "v3")
        cpu: list[Tensor] = fixtures.inputs(run.ASSETS, "v3", batch)
        batches: list[Tensor] = [x.cuda() for x in cpu]
        named: nn.Module = deepcopy(model)
        _standard_activations(named)
        with torch.no_grad():
            native, stats = optimize_fx_module(named.eval(), cpu[0])
            folded, _ = optimize_fx_module(model, cpu[0])
        custom, sites = activation.optimize(
            model, cpu[0], fixtures.source(run.ASSETS, "v3"), run.OUT
        )
        bound: nn.Module = activation.combine(folded, custom, sites["bindings"])
        yield run.Case(
            f"v3-named-b{batch}",
            model.cuda(),
            native.cuda(),
            batches,
            "upstream → folded BN + PyTorch hard activations",
            stats,
        )
        yield run.Case(
            f"v3-vs-bound-b{batch}",
            bound.cuda(),
            native,
            batches,
            "folded BN + explicit kernels → folded BN + PyTorch hard activations",
            stats,
        )


def _standard_norm(model: nn.Module) -> nn.Module:
    norm_type: type[nn.Module] = type(model.norm)
    for path, module in list(model.named_modules()):
        if type(module) is norm_type:
            owner, _, name = path.rpartition(".")
            named: nn.RMSNorm = nn.RMSNorm(module.weight.shape, eps=module.eps)
            named.weight = module.weight
            setattr(model.get_submodule(owner), name, named)
    return model.eval()


def stories_cases() -> Iterator[run.Case]:
    for length in (128, 512):
        model: nn.Module = fixtures.load(run.ASSETS, "stories")
        cpu: list[Tensor] = fixtures.inputs(run.ASSETS, "stories", 1, length)
        batches: list[Tensor] = [x.cuda() for x in cpu]
        packed, stats = projections.pack(model, cpu[0])
        copied, copy_stats = projections.pack(model, cpu[0], copy_qkv=True)
        joint: nn.Module = _standard_norm(deepcopy(packed))
        tail: nn.Module = projections.last_token_only(joint)
        # Fresh outer modules for each pair: eager replay pre-stages the
        # gather index by rebinding the upstream Transformer.forward.
        for variant, baseline, candidate, description, details in (
            (
                "norm",
                model,
                _standard_norm(deepcopy(model)),
                "upstream → nn.RMSNorm",
                {},
            ),
            ("pack", model, packed, "upstream → QKV + FFN packing (views)", stats),
            (
                "copies",
                copied,
                packed,
                "QKV copies → views (both pack QKV + FFN)",
                copy_stats,
            ),
            (
                "joint",
                model,
                joint,
                "upstream → QKV + FFN packing + nn.RMSNorm",
                stats,
            ),
            (
                "tail",
                joint,
                tail,
                "packed + nn.RMSNorm → same model computing only the final attention row in its last block",
                stats,
            ),
            (
                "full",
                model,
                tail,
                "upstream → packing + nn.RMSNorm + last-block demand propagation",
                stats,
            ),
        ):
            yield run.Case(
                f"stories-{variant}-t{length}",
                deepcopy(baseline).cuda(),
                deepcopy(candidate).cuda(),
                batches,
                description,
                details,
            )


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("cora", "v3", "stories", "mnist"),
        default=("cora", "v3", "stories", "mnist"),
    )
    parser.add_argument("--inductor", action="store_true")
    parser.add_argument("--pairs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=1223)
    parser.add_argument("--report", type=Path)
    args: argparse.Namespace = parser.parse_args()
    if args.pairs < 4 or args.pairs % 4:
        parser.error("--pairs must be a positive multiple of four")
    report: Path = args.report or run.OUT / (
        "choices-inductor.json" if args.inductor else "choices-direct.json"
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    run.configure()
    fixtures.prepare(run.ASSETS, args.models)
    results: Report = {
        "environment": run._environment(),
        "inductor": args.inductor,
        "seed": args.seed,
        "pairs": args.pairs,
        "cases": {},
    }
    for key in args.models:
        cases: Iterator[run.Case] = {
            "cora": graph_cases(args.inductor),
            "v3": vision_cases(),
            "stories": stories_cases(),
            "mnist": lora.cases(),
        }[key]
        for case in cases:
            result: Report = measure.compare(
                case.reference,
                case.candidate,
                case.batches,
                pairs=args.pairs,
                seed=args.seed,
                inductor=args.inductor,
                graph_inventory=launches.kernel_counts,
                prepare_graph=activation.stage_last_index if key == "stories" else None,
            )
            device: Report = result["graph"]
            host: Report = result["compiled" if args.inductor else "eager"]
            counts: list[int] = [side["kernels"] for side in device["inventory"]]
            print(
                f"{case.name:28s} {device['reference_us']:8.2f} → {device['candidate_us']:8.2f} µs "
                f"GPU {device['paired_speedup']:.4f}x host {host['paired_speedup']:.3f}x "
                f"kernels {counts} max_abs={result['accuracy']['max_abs']:.3g}",
                flush=True,
            )
            results["cases"][case.name] = {
                "comparison": case.method,
                "details": case.details,
                **result,
            }
            report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            del case


if __name__ == "__main__":
    main()
