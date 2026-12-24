"""Separate numerical changes to one decision from their later autoregressive effects.

CUDA only. Run python -m benchmarks.community.decode_precision from the checkout.
The ordinary generation API and fixed-history probes use identical published models.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
from typing import Any

import torch
from torch import Tensor, nn

from proofline.source import SourceSession

from . import decode, deploy, fixtures, programs, run

Record = dict[str, Any]
DTYPES: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def _difference(reference: Tensor, candidate: Tensor) -> Record:
    # Preserve the author's topk tie-breaking. argmax can choose a different
    # index for the very same pair of equal logits.
    a: Tensor = reference.float()
    b: Tensor = candidate.float()
    top: Tensor = a.topk(2, dim=-1).values
    margin: Tensor = top[..., 0] - top[..., 1]

    def pick(scores: Tensor) -> Tensor:
        return torch.cat(
            [token.contiguous().topk(1, dim=-1).indices for token in scores.unbind(1)],
            dim=1,
        )

    changed: Tensor = pick(reference) != pick(candidate)
    return {
        "max_abs": (a - b).abs().max().item(),
        "relative_l2": ((a - b).norm() / a.norm().clamp_min(1e-30)).item(),
        "decisions": changed.numel(),
        "different": changed.sum().item(),
        "ties": (changed & (margin == 0)).sum().item(),
        "changes": [
            {
                "batch": i,
                "step": j,
                "reference_margin": margin[i, j].item(),
                "reference_top2": a[i, j].topk(2).values.tolist(),
                "candidate_top2": b[i, j].topk(2).values.tolist(),
            }
            for i, j in changed.nonzero().tolist()
        ],
    }


def _teacher(
    model: nn.Module, history: Tensor, steps: int, cache: str | None
) -> tuple[Tensor, Record]:
    prompt: int = history.size(1) - steps
    limit: int = model.params.max_seq_len
    state: Any = None
    if cache is not None:
        # The C++ emitter owns the entire request implementation, including
        # position updates, graph capture, offsets and window eviction.
        cls: type[Any] = type(model).forward.__globals__["_proofline_" + cache]
        state = cls(model, history[:, :prompt], steps, limit)
    scores: list[Tensor] = []
    observed: Record = {}
    for step in range(steps):
        tokens: Tensor = history[:, : prompt + step][:, -limit:]
        output: Tensor = model(tokens) if state is None else state.step(model, tokens)
        scores.append(output[:, -1].clone())
        if getattr(state, "graph", None) is not None:
            observed["captured"] = True
            if getattr(state, "used", None) is not None:
                observed["last_live_lengths"] = state.used.tolist()
    return torch.stack(scores, 1), observed


def _attention(model: nn.Module, batch: int, n: int) -> Record:
    """Compare equivalent one-query layouts using the emitted graph method."""
    from . import launches

    namespace: Record = type(model).forward.__globals__
    request: Any = namespace["_proofline_GraphDecode"](
        model, torch.ones((batch, 1), device="cuda", dtype=torch.long), n, n
    )
    args: Any = model.params
    heads: int = args.n_heads
    groups: int = args.n_kv_heads
    width: int = args.dim // heads
    repeats: int = heads // groups
    q: Tensor = torch.randn(batch, heads, 1, width, device="cuda")
    k: Tensor = torch.randn(batch, groups, n, width, device="cuda")
    v: Tensor = torch.randn_like(k)
    request.bias = q.new_zeros((1, n))
    request.bias[:, -1] = -float("inf")

    def invoke(label: str) -> Tensor:
        if label == "published":
            return request.attend(q, k, v)
        if label == "expanded":
            keys: Tensor = namespace["repeat_kv"](k.transpose(1, 2), repeats).transpose(
                1, 2
            )
            values: Tensor = namespace["repeat_kv"](
                v.transpose(1, 2), repeats
            ).transpose(1, 2)
            return nn.functional.scaled_dot_product_attention(
                q, keys, values, attn_mask=request.bias
            )
        return nn.functional.scaled_dot_product_attention(
            q.reshape(batch, groups, repeats, width), k, v, attn_mask=request.bias
        ).reshape_as(q)

    arms: Record = {}
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    labels: list[str] = ["expanded", "grouped_sdpa", "published"]
    serial: int = 12
    loops: int = 4
    expected: Tensor = invoke("expanded")
    for label in labels:
        for _ in range(3):
            output: Tensor = invoke(label)
        torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-5)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        result: Tensor = invoke(label)
        torch.cuda.synchronize()
        temporary: int = (
            torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()
        )
        graph: torch.cuda.CUDAGraph = torch.cuda.CUDAGraph(keep_graph=True)
        graph.capture_begin()
        for _ in range(serial):
            invoke(label)
        graph.capture_end()
        graph.instantiate()
        graphs[label] = graph
        inventory: Record = launches.kernel_counts(graph)
        arms[label] = {
            "temporary_bytes": temporary,
            "max_abs": (result - expected).abs().max().item(),
            "kernels_per_call": inventory["kernels"] / serial,
            "inventory": inventory,
            "samples_us": [],
        }
        del result, output
    start: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
    stop: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        for graph in graphs.values():
            graph.replay()
    for _ in range(24):
        labels.append(labels.pop(0))
        for label in labels:
            start.record()
            for _ in range(loops):
                graphs[label].replay()
            stop.record()
            stop.synchronize()
            arms[label]["samples_us"].append(
                start.elapsed_time(stop) * 1e3 / (serial * loops)
            )
    for arm in arms.values():
        arm["median_us"] = median(arm["samples_us"])
    return {
        "batch": batch,
        "capacity": n,
        "calls_per_graph": serial,
        "loops": loops,
        "arms": arms,
    }


def _study(args: argparse.Namespace, fmt: str, folder: Path) -> Record:
    workload: deploy.Workload = deploy.Workload("stories", args.batch, args.prompt)
    profile: Record = programs._read(programs.PROFILE)
    profile["element_bytes"] = torch.finfo(DTYPES[fmt]).bits // 8
    request: Record = decode.Request(args.batch, args.prompt, args.steps).options(args)
    request["dtype"] = fmt
    exports: Record = {}
    models: dict[str, nn.Module] = {}
    state: dict[str, str | None] = {
        "original": None,
        "prefix": None,
        "compact_kv": "Decode",
        "graph_kv": "GraphDecode",
        "author_rms": "GraphDecode",
    }
    session: SourceSession = SourceSession()
    for label in ("prefix", "compact_kv", "graph_kv", "author_rms"):
        choice: str = {"prefix": "original", "author_rms": "graph_kv"}.get(label, label)
        pins: dict[str, str] = {"decode_cache": choice}
        if label == "author_rms":
            pins["rms_norm"] = "original"
        record: Record = decode._publish(
            workload.project,
            folder / label,
            request,
            {**profile, "choices": pins},
            session,
        )
        if record["cache"] != choice:
            raise RuntimeError(f"{label}: expected {choice}, got {record['cache']}")
        exports[label] = record
        reference, candidate, batches = deploy._models(
            workload, Path(record["project"]), "cuda"
        )
        candidate.load_state_dict(reference.state_dict(), strict=True)
        models[label] = candidate.to(dtype=DTYPES[fmt])
        if label == "prefix":
            models["original"] = reference.to(dtype=DTYPES[fmt])
    tokens: Tensor = batches[0]
    if tokens.size(0) < args.batch:
        tokens = tokens[torch.arange(args.batch, device=tokens.device) % tokens.size(0)]
    greedy: dict[str, Tensor] = {
        k: decode._generate(m, tokens, args.steps) for k, m in models.items()
    }
    if "_proofline_MaskedDecode" in type(models["graph_kv"]).forward.__globals__:
        # Counterfactual: keep the exact generated graph but select its
        # portable additive-mask implementation instead of variable lengths.
        models["masked"] = models["graph_kv"]
        state["masked"] = "MaskedDecode"
    scores: dict[str, Tensor] = {}
    details: Record = {}
    for k, m in models.items():
        scores[k], details[k] = _teacher(m, greedy["original"], args.steps, state[k])
    comparisons: Record = {}
    for left, right in (
        ("original", "prefix"),
        ("prefix", "compact_kv"),
        ("compact_kv", "graph_kv"),
        ("original", "graph_kv"),
        ("original", "author_rms"),
        ("compact_kv", "masked"),
    ):
        if right not in scores:
            continue
        observed: Record = _difference(scores[left], scores[right])
        if right in greedy:
            observed["free_running_changes"] = (
                (greedy[left] != greedy[right]).sum().item()
            )
        comparisons[left + "/" + right] = observed
    result: Record = {
        "request": request,
        "profile": profile,
        "exports": exports,
        "state": details,
        "comparisons": comparisons,
    }
    if args.attention and fmt == "fp32":
        torch.manual_seed(1223)
        stream: torch.cuda.Stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            result["attention"] = [
                _attention(models["graph_kv"], b, 464) for b in (1, 8, 32)
            ]
        stream.synchronize()
    return result


def _summary(report: Record, out: Path) -> None:
    lines: list[str] = [
        "# Precision at a common decode history",
        "",
        (
            f"{report['environment']['gpu']} · PyTorch {report['environment']['torch']} · backend {report['backend']} · "
            f"{report['batch']} prompts of {report['prompt']} tokens · {report['steps']} decisions each."
        ),
        "",
        (
            "Every arm receives the original greedy history at each step. The final column instead lets "
            "each real generate call feed its own predictions back. Ties count changes where the left "
            "arm's top two scores were equal. Masked uses the same published graph's additive-bias fallback."
        ),
        "Author RMS pins the original root-mean-square normalization and keeps graph decoding enabled.",
        "",
        "| Precision | Comparison | Max abs | Relative L2 | Changed / total | Ties | Free-running changes |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for fmt, row in report["results"].items():
        for label, metric in row["comparisons"].items():
            target: str = label.split("/")[1]
            plan: str = "graph_kv" if target == "masked" else target
            lines.append(
                f"| {fmt} | [{label}]({fmt}/{plan}/plan.json) | {metric['max_abs']:.4g} | "
                f"{metric['relative_l2']:.3g} | {metric['different']}/{metric['decisions']} | "
                f"{metric['ties']} | {metric.get('free_running_changes', '—')} |"
            )
    probe: list[Record] = report["results"].get("fp32", {}).get("attention", [])
    if probe:
        lines += [
            "",
            "## Single-query FP32 attention",
            "",
            "Rotating CUDA graph replays using the model's head dimensions; 464 slots, 463 visible. Temporary allocations exclude the returned tensor.",
            "",
            "| Batch | Variant | Median µs | Kernels | Temporary KiB | Max abs |",
            "|---:|---|---:|---:|---:|---:|",
        ]
        for shape in probe:
            for name, arm in shape["arms"].items():
                lines.append(
                    f"| {shape['batch']} | {name} | {arm['median_us']:.2f} | {arm['kernels_per_call']:g} | {arm['temporary_bytes'] / 1024:g} | {arm['max_abs']:.3g} |"
                )
    lines += ["", "[Decision margins and model identities](report.json)."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "torch"), default="auto")
    parser.add_argument("--dtype", choices=DTYPES, nargs="+", default=list(DTYPES))
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--prompt", type=int, default=128)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument(
        "--attention",
        action="store_true",
        help="Compare the emitted FP32 attention cut with expanded and grouped SDPA (requires cuda-bindings)",
    )
    parser.add_argument("--output", type=Path, default=run.OUT / "decode-precision")
    parser.set_defaults(prefix_only=False)
    args: argparse.Namespace = parser.parse_args()
    run.configure()
    fixtures.prepare(run.ASSETS, ["stories"])
    report: Record = {
        "environment": run._environment(),
        "backend": args.backend,
        "batch": args.batch,
        "prompt": args.prompt,
        "steps": args.steps,
        "upstream": fixtures.MODELS["stories"],
        "results": {},
    }
    with torch.inference_mode():
        for fmt in args.dtype:
            report["results"][fmt] = _study(args, fmt, args.output / fmt)
            programs._write(args.output / "report.json", report)
            _summary(report, args.output)
            print(
                fmt,
                report["results"][fmt]["comparisons"]["compact_kv/graph_kv"],
                flush=True,
            )


if __name__ == "__main__":
    main()
