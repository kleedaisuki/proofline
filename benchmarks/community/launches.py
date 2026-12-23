"""Inspect kernels in one full captured forward separately from the timing process."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import torch
from cuda.bindings import driver as cu
from torch import nn

from . import activation, fixtures, measure, run

Report = dict[str, Any]


def checked(result: tuple[Any, ...]) -> tuple[Any, ...]:
    if result[0] != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(result[0])
    return result[1:]


def kernel_counts(graph: torch.cuda.CUDAGraph) -> Report:
    raw: cu.CUgraph = cu.CUgraph(graph.raw_cuda_graph())
    _, count = checked(cu.cuGraphGetNodes(raw))
    nodes, _ = checked(cu.cuGraphGetNodes(raw, count))
    types: Counter[str] = Counter()
    names: Counter[str] = Counter()
    for node in nodes:
        (kind,) = checked(cu.cuGraphNodeGetType(node))
        types[kind.name] += 1
        if kind == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            (params,) = checked(cu.cuGraphKernelNodeGetParams(node))
            (name,) = checked(cu.cuFuncGetName(params.func))
            names[name.decode()] += 1
    return {
        "kernels": sum(names.values()),
        "node_types": dict(types),
        "launches": dict(names),
    }


@torch.inference_mode()
def inventory(case: run.Case, compiled: bool) -> Report:
    modules: tuple[nn.Module, nn.Module] = case.reference.eval(), case.candidate.eval()
    if compiled:
        modules = measure.compile_pair(*modules)
    elif case.name.startswith("stories"):
        for module in modules:
            activation.stage_last_index(module)
    result: Report = {}
    for name, module in zip(("reference", "candidate"), modules, strict=True):
        x: torch.Tensor = case.batches[0].clone()
        graph, output = measure.capture(module, x, keep_graph=True)
        graph.replay()
        torch.cuda.synchronize()
        result[name] = kernel_counts(graph)
        del graph, output
    print(
        case.name,
        result["reference"]["kernels"],
        "->",
        result["candidate"]["kernels"],
        flush=True,
    )
    return result


def main() -> None:
    run.configure()
    fixtures.prepare(run.ASSETS)
    data: Report = {}
    for compiled in (False, True):
        key: str = "inductor" if compiled else "direct"
        data[key] = {}
        for network in run.MODELS:
            for case in run.cases_for(network, dense_only=compiled):
                data[key][case.name] = inventory(case, compiled)
                del case
    (run.OUT / "launches.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
