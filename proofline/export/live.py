"""Bind edited source to an existing PyTorch module without re-running user setup."""

from __future__ import annotations

import ast
import copy
import functools
import importlib.util
import inspect
import sys
import weakref
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from types import CellType, CodeType, FunctionType, MethodType, ModuleType
from typing import TYPE_CHECKING, Any, cast

from proofline.host.source import forwards

if TYPE_CHECKING:
    from torch import nn


def _load_kernel(name: str, text: str) -> ModuleType:
    # Triton's JIT consults the kernel source lazily, potentially long after
    # compile() returned. The last bound method owns the module and its file.
    folder: TemporaryDirectory[str] = TemporaryDirectory(prefix="proofline-")
    path: Path = Path(folder.name) / f"{name}.py"
    path.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"{name}_{id(folder):x}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load generated kernel {name}")
    module: ModuleType = importlib.util.module_from_spec(spec)
    weakref.finalize(module, folder.cleanup)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def _bindings(
    before: ast.Module, after: ast.Module, helpers: dict[str, str]
) -> dict[str, Any]:
    # Only the source emitter's new, module-level helper definitions belong
    # here. Original imports, decorators and factory calls have already run.
    def helper(node: ast.stmt) -> bool:
        if isinstance(node, ast.FunctionDef):
            return node.name.startswith("_pl_")
        return isinstance(node, (ast.Import, ast.ImportFrom)) and all(
            (alias.asname or "").startswith("_pl_") for alias in node.names
        )

    existing: set[str] = {ast.dump(node) for node in before.body if helper(node)}
    added: list[ast.stmt] = [
        node for node in after.body if helper(node) and ast.dump(node) not in existing
    ]
    namespace: dict[str, Any] = {}
    if added:
        exec(compile(ast.Module(added, []), "<proofline-helpers>", "exec"), namespace)  # noqa: S102 - generated definitions only
        namespace.pop("__builtins__", None)
    for filename, text in helpers.items():
        name: str = Path(filename).stem
        namespace[name] = _load_kernel(name, text)
    return namespace


def _code(parent: CodeType, name: str) -> CodeType:
    return next(
        obj
        for obj in parent.co_consts
        if isinstance(obj, CodeType) and obj.co_name == name
    )


def _bind(
    method: FunctionType, node: ast.FunctionDef, namespace: dict[str, Any]
) -> FunctionType:
    # Compile a synthetic lexical scope, but never execute its class body.
    # This preserves name mangling, zero-arg super(), live nonlocals and global
    # rebinding, without evaluating defaults, decorators or constructors again.
    wrapped: Any = getattr(method, "__wrapped__", None)
    if isinstance(wrapped, FunctionType):
        # A functools.wraps decorator such as @torch.no_grad closes over
        # the real method; preserve the decorator's own state and behavior.
        captured: tuple[CellType, ...] = method.__closure__ or ()
        target: FunctionType = _bind(wrapped, node, namespace)
        replaced: tuple[CellType, ...] = tuple(
            CellType(target) if cell.cell_contents is wrapped else cell
            for cell in captured
        )
        if all(a is b for a, b in zip(captured, replaced, strict=True)):
            raise ValueError(f"Cannot bind decorator of {method.__qualname__}")
        outer: FunctionType = FunctionType(
            method.__code__,
            method.__globals__,
            method.__name__,
            method.__defaults__,
            replaced,
        )
        outer.__kwdefaults__ = method.__kwdefaults__
        functools.update_wrapper(outer, target)
        return outer
    cells: dict[str, CellType] = dict(
        zip(method.__code__.co_freevars, method.__closure__ or (), strict=True)
    )
    for name, value in namespace.items():
        cells.setdefault(name, CellType(value))
    owner: str = method.__qualname__.split(".")[-2]
    frame: ast.Module = ast.parse(
        f"def _scope({','.join(cells)}):\n    class {owner}: pass"
    )
    scope: ast.FunctionDef = cast(ast.FunctionDef, frame.body[0])
    container: ast.ClassDef = cast(ast.ClassDef, scope.body[0])
    container.body = [node]
    unit: CodeType = compile(frame, method.__code__.co_filename, "exec")
    code: CodeType = _code(_code(_code(unit, "_scope"), owner), "forward")
    closure: tuple[CellType, ...] = tuple(cells[k] for k in code.co_freevars)
    rewritten: FunctionType = FunctionType(
        code, method.__globals__, method.__name__, method.__defaults__, closure
    )
    rewritten.__kwdefaults__ = method.__kwdefaults__
    functools.update_wrapper(rewritten, method, updated=("__dict__",))
    del rewritten.__wrapped__  # type: ignore[attr-defined]
    for var in code.co_freevars:
        helper: Any = namespace.get(var)
        if isinstance(helper, ModuleType) and hasattr(
            helper, "proofline_dispatch_stats"
        ):
            for key in ("proofline_dispatch_stats", "reset_proofline_dispatch_stats"):
                setattr(rewritten, key, getattr(helper, key))
    return rewritten


_Change = tuple[ast.FunctionDef, dict[str, Any]]


def _changes(original: str, source: str, helpers: dict[str, str]) -> dict[str, _Change]:
    if original == source:
        return {}
    before: ast.Module = ast.parse(original)
    after: ast.Module = ast.parse(source)
    old: dict[str, list[ast.FunctionDef]] = forwards(before)
    edits: dict[str, _Change] = {}
    namespace: dict[str, Any] = _bindings(before, after, helpers)
    for owner, methods in forwards(after).items():
        if owner in old and list(map(ast.dump, methods)) != list(
            map(ast.dump, old[owner])
        ):
            if len(methods) != 1 or len(old[owner]) != 1:
                raise ValueError(f"Ambiguous forward definitions for {owner}")
            edits[owner] = methods[0], namespace
    return edits


def materialize(
    model: nn.Module,
    original: str,
    source: str,
    helpers: dict[str, str],
    *,
    path: Path | None,
    extra: Mapping[Path, tuple[str, str, dict[str, str]]] | None = None,
) -> nn.Module:
    """Return a live view with shared parameters and independently bound methods."""
    edits: dict[Path | None, dict[str, _Change]] = {
        path.resolve() if path else None: _changes(original, source, helpers)
    }
    for file, inputs in (extra or {}).items():
        edits[file.resolve()] = _changes(*inputs)
    pending: set[tuple[Path | None, str]] = {
        (file, owner) for file, changes in edits.items() for owner in changes
    }
    if not pending:
        return model
    functions: dict[FunctionType, FunctionType] = {}
    copies: dict[int, nn.Module] = {}

    def clone(current: nn.Module) -> nn.Module:
        if id(current) in copies:
            return copies[id(current)]
        # Keep optimizer references, hook handles and parameter ties valid.
        # Clone the hierarchy so .train() on this view remains local.
        view: nn.Module = copy.copy(current)
        copies[id(current)] = view
        view._modules = {
            key: clone(child) if child is not None else None
            for key, child in current._modules.items()
        }
        bound: Any = current.forward
        func: Any = getattr(bound, "__func__", None)
        if not isinstance(func, FunctionType):
            return view
        owner: str = func.__qualname__.rpartition(".")[0]
        original_func: Any = inspect.unwrap(func)
        if not isinstance(original_func, FunctionType):
            return view
        file: Path | None = Path(original_func.__code__.co_filename).resolve()
        if file not in edits:
            file = None
        change: _Change | None = edits.get(file, {}).get(owner)
        if change is not None:
            if func not in functions:
                functions[func] = _bind(func, *change)
            view.forward = MethodType(functions[func], view)
            pending.discard((file, owner))
        return view

    result: nn.Module = clone(model)
    if pending:
        missing: list[str] = sorted(owner for _, owner in pending)
        raise ValueError(
            f"Cannot bind changed forward method(s) on the live model: {missing}"
        )
    return result
