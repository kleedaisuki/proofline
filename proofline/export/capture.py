"""Translate live modules and project entry points into editable source regions."""

from __future__ import annotations

import ast
import importlib
import inspect
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch import nn

from proofline.graph.stage_checks import parse_dtype
from proofline.host.invocation import ModelCall
from proofline.host.models import _split_spec_and_call, instantiate_factory
from proofline.host.project import ProjectModules
from proofline.host.source import forwards, source_root


class SourceUnavailable(ValueError):
    """The host can trace a live object but has no corresponding editable file."""


@dataclass(frozen=True, slots=True)
class Captured:
    call: ModelCall
    model: nn.Module
    path: Path
    symbol: str
    constructor: str
    examples: tuple[torch.Tensor | None, ...]
    inputs: tuple[dict[str, Any], ...]
    owners: dict[Path, dict[str, nn.Module]]
    revisions: Mapping[Path, str]
    instantiate: Callable[[], nn.Module] | None = None
    framework_import: str | None = None


def _construct(
    module: ModuleType, symbol: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[nn.Module, Callable[[], nn.Module] | None]:
    factory: Any = module
    try:
        for part in symbol.split("."):
            factory = getattr(factory, part)
    except AttributeError as exc:
        raise ValueError(f"Factory {symbol!r} not found in {module.__file__}") from exc
    if not callable(factory):
        raise ValueError(f"Expected a PyTorch model factory at {symbol!r}")  # noqa: TRY004 - CLI target error
    create: Callable[[], nn.Module] = partial(factory, *args, **kwargs)
    model: Any
    on_meta: bool
    model, on_meta = instantiate_factory(create, meta_init=True)
    if not isinstance(model, nn.Module):
        raise ValueError(  # noqa: TRY004 - report factory errors to CLI as invalid targets
            f"{symbol} returned {type(model).__name__}; expected torch.nn.Module"
        )
    return model, create if on_meta else None


def _file_model(
    path: Path, symbol: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[nn.Module, Callable[[], nn.Module] | None, Mapping[Path, str]]:
    project: ProjectModules = ProjectModules(path)
    module: ModuleType = project.entry()
    model, create = _construct(module, symbol, args, kwargs)
    revisions: dict[Path, str] = {
        file: sha256(data).hexdigest() for file, data in project.sources.values()
    }
    return model, create, revisions


def _examples(
    call: ModelCall,
) -> tuple[tuple[torch.Tensor | None, ...], tuple[dict[str, Any], ...]]:
    inputs: object = call.inputs
    values: list[torch.Tensor | None] = []
    metadata: list[dict[str, Any]] = []

    def add(name: str | None, value: object) -> None:
        if value is None or type(value) in (bool, int, float, str):
            # The captured value drives replay only. Keep the tensor hint
            # empty so an observed Python control cannot become a constant.
            values.append(None)
            if isinstance(value, float) and not math.isfinite(value):
                metadata.append({"name": name, "float": repr(value)})
            else:
                metadata.append({"name": name, "value": value})
            return
        tensor: torch.Tensor
        if isinstance(value, torch.Tensor):
            tensor = value
        elif isinstance(value, (tuple, list)) and all(type(v) is int for v in value):
            tensor = torch.empty(
                tuple(value), dtype=parse_dtype(call.dtype), device="meta"
            )
        else:
            raise TypeError("Expected a tensor, tensor shape, scalar control or None")
        values.append(tensor)
        metadata.append(
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype).removeprefix("torch."),
            }
        )
        # A typed CLI shape is represented by a meta tensor. Only actual
        # tensor examples specify whether the caller differentiates inputs.
        if not call.from_signature and isinstance(value, torch.Tensor):
            metadata[-1]["requires_grad"] = value.requires_grad

    if isinstance(inputs, Mapping):
        for name, value in inputs.items():
            add(str(name), value)
    elif isinstance(inputs, (tuple, list)) and not (
        inputs and all(type(v) is int for v in inputs)
    ):
        if (
            len(inputs) == 2
            and isinstance(inputs[0], (tuple, list))
            and isinstance(inputs[1], Mapping)
        ):
            for value in inputs[0]:
                add(None, value)
            for name, value in inputs[1].items():
                add(str(name), value)
        else:
            for value in inputs:
                add(None, value)
    else:
        add(None, inputs)
    return tuple(values), tuple(metadata)


def forward_path(model: nn.Module) -> Path | None:
    try:
        name: str | None = inspect.getsourcefile(inspect.unwrap(type(model).forward))
    except (TypeError, OSError):
        return None
    return Path(name).resolve() if name and Path(name).is_file() else None


def capture(call: ModelCall) -> Captured:
    """Load a trusted entry point or borrow a live module without executing forward."""
    target: str | nn.Module = call.target
    constructor: str = "((), {})"
    instantiate: Callable[[], nn.Module] | None = None
    path: Path | None
    revisions: Mapping[Path, str] = {}
    framework_import: str | None = None
    if isinstance(target, str):
        location, symbol, args, kwargs, _ = _split_spec_and_call(target)
        constructor = repr((args, kwargs))
        if location.lower().endswith(".py"):
            path = Path(location).resolve()
            model, instantiate, revisions = _file_model(path, symbol, args, kwargs)
        else:
            try:
                module: ModuleType = importlib.import_module(location)
            except ImportError as exc:
                raise ValueError(f"Cannot import target {location!r}: {exc}") from exc
            path = Path(module.__file__).resolve() if module.__file__ else None
            if location.startswith("torch.") or location == "torch":
                framework_import = location
            model, instantiate = _construct(module, symbol, args, kwargs)
    elif isinstance(target, nn.Module):
        model = target
        symbol = type(model).__qualname__
        if type(model).__module__.startswith("torch."):
            import_name: str = type(model).__module__
            if "<locals>" in symbol:
                # FX synthesizes the class in a library file and its forward
                # in an unrelated code object. The library is not the model.
                raise SourceUnavailable(
                    f"Editable Python source required for the generated class {symbol!r}"
                )
            framework_import = import_name
        try:
            filename: str | None = inspect.getsourcefile(type(model))
        except (OSError, TypeError):
            filename = None
        path = (
            Path(filename).resolve()
            if filename and Path(filename).is_file()
            else forward_path(model)
        )
    else:
        raise TypeError("Expected a torch.nn.Module or file.py:factory selector")
    if path is None or path.suffix.lower() != ".py" or not path.is_file():
        raise SourceUnavailable(
            f"Editable Python source required for {symbol!r}; use a file.py:factory selector"
        )
    # Fix the correspondence between live objects and files *before* executing
    # a sample. Reading a newly edited child's forward later could replace an
    # operation with code the captured model has never executed.
    owners: dict[Path, dict[str, nn.Module]] = _local_classes(model, path)
    pinned: dict[Path, str] = dict(revisions)
    if not pinned and framework_import is None:
        # A live model can import helpers that own no nn.Module. Include those
        # helpers in the export identity, just as a file selector would.
        project: ProjectModules = ProjectModules(path)
        pinned.update(
            (file, sha256(data).hexdigest()) for file, data in project.sources.values()
        )
    for file in owners:
        if file not in pinned:
            pinned[file] = sha256(file.read_bytes()).hexdigest()
    examples, metadata = _examples(call)
    ordered: tuple[torch.Tensor | None, ...] = examples
    if any(item["name"] for item in metadata):
        by_name: dict[str, torch.Tensor | None] = {
            item["name"]: value
            for item, value in zip(metadata, examples, strict=True)
            if item["name"] is not None
        }
        supplied: tuple[torch.Tensor | None, ...] = tuple(
            value
            for item, value in zip(metadata, examples, strict=True)
            if item["name"] is None
        )
        signature: inspect.Signature = inspect.signature(model.forward)
        bound: inspect.BoundArguments = signature.bind_partial(*supplied, **by_name)
        ordered = tuple(bound.arguments.get(name) for name in signature.parameters)
    return Captured(
        call,
        model,
        path,
        symbol,
        constructor,
        ordered,
        metadata,
        owners,
        pinned,
        instantiate,
        framework_import,
    )


def _local_classes(model: nn.Module, entry: Path) -> dict[Path, dict[str, nn.Module]]:
    """One edit per class even when weights or modules are tied."""
    base: Path = source_root(entry)
    result: dict[Path, dict[str, nn.Module]] = {entry: {}}
    entry_root: str = entry.relative_to(base).parts[0]
    for child in model.modules():
        if type(child).__module__.startswith("torch."):
            continue
        path: Path | None = forward_path(child)
        if path is None or not path.is_relative_to(base):
            continue
        if (
            base.name in {"site-packages", "dist-packages"}
            and path.relative_to(base).parts[0] != entry_root
        ):
            continue
        owner: type[nn.Module] = type(child)
        if "forward" not in vars(owner):
            # Editing a base class on behalf of a subclass can alter unrelated instances.
            continue
        result.setdefault(path, {}).setdefault(owner.__qualname__, child)
    return result


def region_samples(
    unit: Captured, sources: Mapping[Path, bytes]
) -> dict[nn.Module, tuple[torch.Tensor | None, ...]]:
    """Propagate shape hints through plain submodule calls without executing forward.

    The first observed signature is a specialization opportunity only. In other
    branches and repeated invocations the emitted shape guard remains authoritative.
    """
    eligible: dict[int, Path] = {
        id(child): path
        for path, owners in unit.owners.items()
        for child in owners.values()
    }
    hints: dict[nn.Module, tuple[torch.Tensor | None, ...]] = {
        unit.model: unit.examples
    }
    if not unit.examples or len(eligible) < 2:
        return hints
    trees: dict[Path, dict[str, list[ast.FunctionDef]]] = {}
    pending: list[nn.Module] = [unit.model]
    while pending:
        parent: nn.Module = pending.pop()
        file: Path | None = eligible.get(id(parent))
        if file is None:
            continue
        if file not in trees:
            trees[file] = forwards(ast.parse(sources[file]))
        methods: list[ast.FunctionDef] = trees[file].get(type(parent).__qualname__, [])
        if len(methods) != 1:
            continue
        method: ast.FunctionDef = methods[0]
        positional: list[ast.arg] = [*method.args.posonlyargs, *method.args.args]
        if not positional:
            continue
        known: dict[str, torch.Tensor | None] = {
            var.arg: value
            for var, value in zip(
                [*positional[1:], *method.args.kwonlyargs], hints[parent]
            )
        }
        for call in ast.walk(method):
            if not isinstance(call, ast.Call) or not isinstance(
                call.func, ast.Attribute
            ):
                continue
            receiver: ast.expr = call.func.value
            if not isinstance(receiver, ast.Name) or receiver.id != positional[0].arg:
                continue
            child: nn.Module | None = parent._modules.get(call.func.attr)
            if (
                child is None
                or id(child) not in eligible
                or child in hints
                or not call.args
            ):
                continue
            values: tuple[torch.Tensor | None, ...] = tuple(
                known.get(arg.id) if isinstance(arg, ast.Name) else None
                for arg in call.args
            )
            if any(value is not None for value in values):
                hints[child] = values
                pending.append(child)
    return hints
