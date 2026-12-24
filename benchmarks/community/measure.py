"""Paired resident-input inference measurements for complete model forwards."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

Report = dict[str, Any]


def _pairs(
    sample: Callable[[int, Tensor], float],
    batches: list[Tensor],
    pairs: int,
    seed: int,
) -> Report:
    # Randomize order within balanced groups so both sides see a warm and
    # a relatively cold call even during changes in laptop power state.
    rng: np.random.Generator = np.random.default_rng(seed)
    order: np.ndarray = np.tile([0, 0, 1, 1], (pairs // 4, 1))
    for group in order:
        rng.shuffle(group)
    samples: np.ndarray = np.empty((pairs, 2))
    for i, first in enumerate(order.flat):
        x: Tensor = batches[i % len(batches)]
        for side in (int(first), 1 - int(first)):
            samples[i, side] = sample(side, x)
    ratios: np.ndarray = samples[:, 0] / samples[:, 1]
    # Resample consecutive four-pair blocks, keeping order effects paired.
    groups: np.ndarray = ratios.reshape(-1, 4)
    index: np.ndarray = rng.integers(len(groups), size=(5000, len(groups)))
    replicates: np.ndarray = np.median(groups[index].reshape(len(index), -1), axis=1)
    return {
        "reference_us": float(np.median(samples[:, 0])),
        "candidate_us": float(np.median(samples[:, 1])),
        "paired_speedup": float(np.median(ratios)),
        "bootstrap_95": np.quantile(replicates, [0.025, 0.975]).tolist(),
        "paired_wins": int((ratios > 1).sum()),
        "first_side": order.flatten().tolist(),
        "pairs_us": samples.tolist(),
    }


def capture(
    model: nn.Module, x: Tensor, *, keep_graph: bool = False
) -> tuple[torch.cuda.CUDAGraph, Tensor]:
    stream: torch.cuda.Stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(10):
            model(x)
    stream.synchronize()
    graph: torch.cuda.CUDAGraph = (
        torch.cuda.CUDAGraph(keep_graph=True) if keep_graph else torch.cuda.CUDAGraph()
    )
    with torch.cuda.graph(graph, stream=stream):
        result: Tensor = model(x)
    if keep_graph:
        graph.instantiate()
    return graph, result


def agreement(reference: Tensor, result: Tensor, classify: bool) -> Report:
    torch.testing.assert_close(result, reference, rtol=1e-4, atol=1e-4)
    delta: Tensor = result - reference
    report: Report = {
        "max_abs": delta.abs().max().item(),
        "relative_l2": (delta.norm() / reference.norm().clamp_min(1e-30)).item(),
    }
    if classify:
        matches: Tensor = result.argmax(-1) == reference.argmax(-1)
        report.update(top1_matches=int(matches.sum()), predictions=matches.numel())
    return report


def compile_pair(
    reference: nn.Module, candidate: nn.Module
) -> tuple[nn.Module, nn.Module]:
    torch.compiler.reset()

    def lower(model: nn.Module) -> nn.Module:
        return torch.compile(
            model,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
            options={"triton.cudagraphs": False},
        )

    return lower(reference), lower(candidate)


@torch.inference_mode()
def compare(
    reference: nn.Module,
    candidate: nn.Module,
    batches: list[Tensor],
    *,
    pairs: int,
    seed: int,
    inductor: bool = False,
    classify: bool = True,
    prepare_graph: Callable[[nn.Module], None] | None = None,
    graph_inventory: Callable[[torch.cuda.CUDAGraph], Report] | None = None,
) -> Report:
    """Time the original eager entry and a separate, fixed-shape CUDA replay."""
    models: tuple[nn.Module, nn.Module] = reference.eval(), candidate.eval()
    x: Tensor = batches[0].clone()
    expected: Tensor = torch.cat([reference(batch) for batch in batches])
    if inductor:
        # Leave replay to our common harness. Both inputs to Inductor are
        # the same full models as in the direct measurement.
        models = compile_pair(*models)
        agreement(expected, torch.cat([models[0](b) for b in batches]), classify)
    actual: Tensor = torch.cat([models[1](batch) for batch in batches])
    accuracy: Report = agreement(expected, actual, classify)
    for _ in range(12):
        for model in models:
            model(x)
    torch.cuda.synchronize()

    def wall(side: int, batch: Tensor) -> float:
        # A caller waits for one result. Preserve the Python and CUDA launch
        # overhead here; the graph experiment below removes most of both.
        start: int = time.perf_counter_ns()
        output: Tensor = models[side](batch)
        torch.cuda.synchronize()
        elapsed: int = time.perf_counter_ns() - start
        del output
        return elapsed / 1e3

    host: Report = _pairs(wall, batches, pairs, seed)
    if prepare_graph is not None and not inductor:
        for model in models:
            prepare_graph(model)
    captured: list[tuple[torch.cuda.CUDAGraph, Tensor]] = [
        capture(model, x, keep_graph=graph_inventory is not None) for model in models
    ]
    graphs: list[torch.cuda.CUDAGraph] = [item[0] for item in captured]
    # Check each replay against the original eager reference on changing data,
    # including any capture-only changes (e.g. a pre-staged index tensor).
    replayed: list[list[Tensor]] = [[], []]
    for batch in batches:
        x.copy_(batch)
        for side, (graph, output) in enumerate(captured):
            graph.replay()
            replayed[side].append(output.clone())
    graph_outputs: list[Tensor] = [torch.cat(side) for side in replayed]
    agreement(expected, graph_outputs[0], classify)
    replay_accuracy: Report = agreement(expected, graph_outputs[1], classify)
    for _ in range(20):
        for graph in graphs:
            graph.replay()
    torch.cuda.synchronize()
    start: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
    end: torch.cuda.Event = torch.cuda.Event(enable_timing=True)

    def device_time(side: int, batch: Tensor, count: int) -> float:
        graph: torch.cuda.CUDAGraph = graphs[side]
        x.copy_(batch)
        start.record()
        for _ in range(count):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / count

    # Equal numbers of complete forwards in each pair. A longer event
    # interval reduces the timestamp/submit noise of sub-100 us networks.
    pilot: float = min(device_time(side, batches[0], 5) for side in (0, 1))
    count: int = min(128, max(2, math.ceil(2500 / pilot)))
    replay: Report = _pairs(
        lambda side, batch: device_time(side, batch, count), batches, pairs, seed + 1
    )
    replay["calls_per_sample"] = count
    if graph_inventory is not None:
        replay["inventory"] = [graph_inventory(graph) for graph in graphs]
    return {
        "input": list(x.shape),
        "batches": len(batches),
        "parameters": sum(p.numel() for p in reference.parameters()),
        "accuracy": accuracy,
        "replay_accuracy": replay_accuracy,
        "compiled" if inductor else "eager": host,
        "graph": replay,
    }
