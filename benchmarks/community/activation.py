"""Benchmark-only bridges from source SSA to static Proofline Triton launches.

The source projection preserves module calls. This adapter expands the nested
h_sigmoid and the ReLU6 applied to its private addition result. It leaves all
convolutions and normalization in the original model. The TinyLlama bridge
recognizes the row reduction and binds the learned scale from its caller.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import sys
import textwrap
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import MethodType, ModuleType
from typing import Any

import torch
from torch import Tensor, fx, nn

from proofline._native import emission
from proofline.source import compile_files

Instruction = tuple[str, list[int], float | None]
Shape = tuple[int, ...]
Launcher = Callable[[tuple[Tensor, ...], int, int], Tensor]


def _lower(functions: dict[str, Any], symbol: str) -> list[Instruction]:
    """Translate each SSA use into an operand of the one-input pointwise ABI."""
    program: list[Instruction] = []

    def emit(op: str, inputs: list[int], literal: float | None = None) -> int:
        program.append((op, inputs, literal))
        return len(program)  # Operand zero is the activation input.

    def inline(name: str, x: int) -> int:
        values: dict[int, int] = {}
        for inst in functions[name]["blocks"][0]["instructions"]:
            op: str = inst["op"]
            args: list[int] = [values[i] for i in inst["inputs"]]
            result: int
            if op == "argument":
                if inst["attributes"]["name"] == "self":
                    continue
                result = x
            elif op == "constant":
                result = emit(op, [], float(inst["attributes"]["value"]))
            elif op == "call_module":
                if inst["target"] == "torch.nn.ReLU6.forward":
                    positive: int = emit("relu", args)
                    result = emit("minimum", [positive, emit("constant", [], 6.0)])
                else:
                    result = inline(inst["target"], args[0])
            elif op == "return":
                return args[0]
            else:
                result = emit(op, args)
            values[inst["id"]] = result
        raise ValueError(f"Missing return from {name}")

    inline(symbol, 0)
    return program


class _StaticKernel(nn.Module):
    """Bind the tile before capture: the general dispatcher defers during capture."""

    def __init__(
        self, path: Path, shape: Shape, program: emission.KernelProgram, semantics: str
    ) -> None:
        super().__init__()
        artifact: emission.KernelArtifact = emission.emit_kernel(
            program, emission.Backend.TRITON, "fp32", semantics, shape
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(artifact.source, encoding="utf-8")
        spec: Any = importlib.util.spec_from_file_location(path.stem, path)
        kernel: ModuleType = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = kernel
        spec.loader.exec_module(kernel)
        self.launch: Launcher = kernel.run.launcher
        self.tile: tuple[int, int] = kernel.run.static[shape]

    def forward(self, x: Tensor) -> Tensor:
        return self.launch((x,), *self.tile)


@torch.no_grad()
def optimize(
    model: nn.Module, example: Tensor, source: Path, out: Path
) -> tuple[nn.Module, dict[str, Any]]:
    ir: Path = out / "ir" / "v3-activation.json"
    kernels: Path = out / "kernels"
    ir.parent.mkdir(parents=True, exist_ok=True)
    kernels.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = compile_files(
        source, stage="optimize", entry="h_swish", semantics="numerical"
    )
    ir.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    functions: dict[str, Any] = {
        f["symbol"]: f for f in doc["optimization"]["functions"]
    }
    programs: dict[str, list[Instruction]] = {
        symbol.split(".")[-2]: _lower(functions, symbol) for symbol in functions
    }

    # Probe the copied network once. An outer h_swish already contains its
    # h_sigmoid, so replacing both would double-count the very same operations.
    candidate: nn.Module = deepcopy(model).eval()
    sites: dict[str, nn.Module] = {}
    shapes: dict[nn.Module, Shape] = {}

    def observe(module: nn.Module, args: tuple[Tensor, ...]) -> None:
        shapes[module] = tuple(args[0].shape)

    with ExitStack() as stack:
        for name, module in candidate.named_modules():
            if (
                type(module).__name__ in programs
                and name.rpartition(".")[0] not in sites
            ):
                sites[name] = module
                stack.enter_context(module.register_forward_pre_hook(observe))
        candidate(example)

    counts: Counter[str] = Counter()
    compiled: dict[Path, _StaticKernel] = {}
    bindings: dict[str, str] = {}
    for name, module in sites.items():
        kind: str = type(module).__name__
        counts[kind] += 1
        shape: Shape = shapes[module]
        path: Path = kernels / f"v3_{kind}_{'x'.join(map(str, shape))}.py"
        if path not in compiled:
            program: emission.KernelProgram = emission.KernelProgram(
                "pointwise", 1, programs[kind]
            )
            compiled[path] = _StaticKernel(path, shape, program, "numerical")
        parent, _, child = name.rpartition(".")
        setattr(candidate.get_submodule(parent), child, compiled[path])
        bindings[name] = str(path)

    return candidate.eval(), {
        "ir": str(ir),
        "programs": programs,
        "sites": dict(counts),
        "kernels": len(compiled),
        "bindings": bindings,
    }


def combine(
    folded: fx.GraphModule, activated: nn.Module, sites: dict[str, str]
) -> fx.GraphModule:
    """Splice the same 28 activation modules into the already folded FX graph."""
    graph: fx.Graph = folded.graph
    for i, site in enumerate(sites):
        body: list[fx.Node] = [
            node for node in graph.nodes if site in node.meta.get("nn_module_stack", {})
        ]
        name: str = f"_activation_{i}"
        folded.add_submodule(name, activated.get_submodule(site))
        with graph.inserting_before(body[0]):
            fused: fx.Node = graph.call_module(name, (body[0].args[0],))
        body[-1].replace_all_uses_with(fused)
        for node in reversed(body):
            graph.erase_node(node)
    graph.lint()
    folded.recompile()
    return folded.eval()


class _WeightedNorm(nn.Module):
    def __init__(self, kernel: _StaticKernel, weight: nn.Parameter) -> None:
        super().__init__()
        self.weight: nn.Parameter = weight
        self.launch: Launcher = kernel.launch
        self.tile: tuple[int, int] = kernel.tile

    def forward(self, x: Tensor) -> Tensor:
        return self.launch((x, self.weight), *self.tile)


def stories(
    model: nn.Module, example: Tensor, source: Path, out: Path
) -> tuple[nn.Module, dict[str, Any]]:
    """Bind the pinned FP32 _norm + type_as + scale pattern to weighted RMSNorm."""
    shape: Shape = (*example.shape, model.params.dim)
    stem: str = "stories_" + "x".join(map(str, shape))
    ir: Path = out / "ir" / f"{stem}.json"
    ir.parent.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = compile_files(
        source,
        stage="optimize",
        entry="RMSNorm",
        semantics="algebraic",
        inputs={"x": {"shape": list(shape), "dtype": "fp32"}},
    )
    ir.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    bodies: dict[str, Any] = {
        f["symbol"].split(".")[-1]: f["blocks"][0]
        for f in doc["optimization"]["functions"]
    }
    norm: dict[str, Any] = bodies["_norm"]
    ops: dict[int, Any] = {op["id"]: op for op in norm["instructions"]}
    row: dict[str, Any] = next(g for g in norm["launches"] if g["mapping"] == "row")
    sequence: list[str] = [ops[i]["op"] for i in row["members"]]
    caller: list[dict[str, Any]] = bodies["forward"]["instructions"]
    weight: str = next(
        i["attributes"]["name"] for i in caller if i["op"] == "parameter"
    )
    eps: str = next(
        i["attributes"]["name"] for i in ops.values() if i["op"] == "member"
    )
    if sequence != ["mean", "add", "rsqrt", "mul"]:
        raise ValueError(f"Unknown normalization group: {sequence}")
    # This is the model-specific part of the adapter: include pow(2) and
    # the outer learned multiply, beyond the native row group itself.
    candidate: nn.Module = deepcopy(model)
    path: Path = out / "kernels" / f"{stem}.py"
    program: emission.KernelProgram = emission.KernelProgram(
        "rmsnorm", 2, [], epsilon=getattr(model.norm, eps), bias=True
    )
    kernel: _StaticKernel = _StaticKernel(path, shape, program, "algebraic")
    sites: list[str] = []
    for name, module in list(candidate.named_modules()):
        if type(module) is type(candidate.norm):
            owner, _, slot = name.rpartition(".")
            replacement: nn.Module = _WeightedNorm(kernel, getattr(module, weight))
            setattr(candidate.get_submodule(owner), slot, replacement)
            sites.append(name)
    return candidate.eval(), {
        "ir": str(ir),
        "row": sequence,
        "kernel": str(path),
        "sites": sites,
        "tile": list(kernel.tile),
    }


def stage_last_index(model: nn.Module) -> None:
    """Move the identical [-1] gather index to CUDA before, not during, capture."""
    original: str = textwrap.dedent(inspect.getsource(model.forward))
    source: str = original.replace("h[:, [-1], :]", "h[:, self._last_index, :]")
    namespace: dict[str, Any] = {}
    exec(  # noqa: S102 - the pinned upstream forward with a pre-staged index
        compile(source, "<pre-staged gather index>", "exec"),
        model.forward.__globals__,
        namespace,
    )
    model._last_index = torch.tensor([-1], device="cuda")
    model.forward = MethodType(namespace["forward"], model)
