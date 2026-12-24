"""Materialize only the straight-line SSA vocabulary in the two matrix-chain cases."""

from __future__ import annotations

import json
import operator
from collections.abc import Callable
from copy import copy
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, fx, nn

from proofline.source import compile_files, from_ir


def _layer(
    layer: nn.Module, fn: dict[str, Any], matmul: Callable[[Tensor, Tensor], Tensor]
) -> fx.GraphModule:
    """Materialize the chosen product tree once while leaving the outer model intact."""
    graph: fx.Graph = fx.Graph()
    values: dict[int, fx.Node] = {}
    operators: dict[str, Any] = {
        "matmul": matmul,
        "relu": torch.relu,
        "add": operator.add,
        "mul": operator.mul,
    }
    for op in fn["blocks"][0]["instructions"]:
        kind: str = op["op"]
        attrs: dict[str, str] = op["attributes"]
        result: fx.Node
        if kind == "argument":
            if attrs["name"] == "self":
                continue
            result = graph.placeholder(attrs["name"])
        elif kind in ("member", "parameter"):
            result = graph.get_attr(attrs["name"])
        else:
            args: tuple[fx.Node, ...] = tuple(values[i] for i in op["inputs"])
            if kind == "call_method":
                result = graph.call_module(attrs["member"], args)
            elif kind == "view":
                result = graph.call_function(getattr, (args[0], attrs["name"]))
            elif kind == "return":
                graph.output(args[0])
                return fx.GraphModule(layer, graph, f"Compiled{type(layer).__name__}")
            else:
                result = graph.call_function(operators[kind], args)
        values[op["id"]] = result
    raise ValueError(f"Missing return from {fn['symbol']}")


def project(
    model: nn.Module,
    files: list[Path],
    members: tuple[str, ...],
    sites: dict[str, tuple[Path, dict[str, list[int]]]],
    matmul: Callable[[Tensor, Tensor], Tensor] = operator.matmul,
) -> nn.Module:
    """Bind the concrete operands in separate queries against one source definition."""
    doc: dict[str, Any] = compile_files(files)
    candidate: nn.Module = copy(model)
    candidate._modules = model._modules.copy()
    for slot, (artifact, inputs) in sites.items():
        layer: nn.Module = getattr(model, slot)
        entry: str = type(layer).__name__
        owner: dict[str, Any] = next(
            cls
            for cls in doc["program"]["models"]
            if cls["symbol"].endswith("." + entry)
        )
        for member in owner["members"]:
            name: str = member["name"]
            if name in members:
                member["type"]["shape"] = list(getattr(layer, name).shape)
        study: dict[str, Any] = from_ir(
            doc, entry=entry, inputs=inputs, semantics="algebraic", stage="optimize"
        )
        fn: dict[str, Any] = study["optimization"]["functions"][0]
        compiled: fx.GraphModule = _layer(layer, fn, matmul)
        setattr(candidate, slot, compiled)
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.with_suffix(".json").write_text(
            json.dumps(study, indent=2), encoding="utf-8"
        )
        artifact.with_suffix(".py").write_text(compiled.code, encoding="utf-8")
    return candidate.eval()
