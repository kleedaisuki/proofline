"""Project-local imports for trusted file selectors, scoped to one captured revision."""

from __future__ import annotations

import builtins
import importlib.util
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

from .source import SourceTree, source_root


def _name(path: Path) -> str:
    if path.name == "__init__.py":
        return ".".join(path.parent.parts)
    # File selectors also accept non-module filenames such as network.v2.py.
    leaf: str = (
        path.stem if "." not in path.stem else f"<entry:{path.stem.encode().hex()}>"
    )
    return ".".join((*path.parent.parts, leaf))


class ProjectModules:
    """Resolve the same local imports as disk export, including in deferred calls.

    Only code in this source tree receives the private import function. Its
    cache lives in the captured functions' globals, so two projects can have
    identically named packages and neither alters process import resolution.
    """

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise ValueError(
                f"cannot load module from file: {str(path)!r} (file not found)"
            )
        self.base: Path = source_root(path)
        entry: Path = path.relative_to(self.base)
        tree: SourceTree = SourceTree(self.base, {entry: path.read_bytes()}, {})
        tree.collect(entry)
        self.sources: dict[str, tuple[Path, bytes]] = {
            _name(file): (self.base / file, data)
            for file, data in tree.originals.items()
        }
        self.packages: set[str] = {
            _name(parent / "__init__.py")
            for file in tree.originals
            for parent in file.parents
        }
        self.module_name: str = _name(entry)
        self.namespace: str = f"_proofline_project_{id(self):x}"
        self.modules: dict[str, ModuleType] = {}
        self.lock: threading.RLock = threading.RLock()

    def entry(self) -> ModuleType:
        return self._load(self.module_name)

    def _load(self, name: str) -> ModuleType:
        if name in self.modules:
            return self.modules[name]
        qualified: str = f"{self.namespace}.{name}" if name else self.namespace
        parent, _, child = name.rpartition(".")
        container: ModuleType | None = self._load(parent) if name else None
        # A package initializer can import its own children.
        if name in self.modules:
            return self.modules[name]
        module: ModuleType
        if name in self.sources:
            path, data = self.sources[name]
            spec = importlib.util.spec_from_file_location(qualified, path)
            if spec is None:
                raise ImportError(f"Cannot load source selector {path}")
            module = importlib.util.module_from_spec(spec)
            module.__dict__["__builtins__"] = dict(
                vars(builtins), __import__=self._import
            )
            self.modules[name] = module
            # Dataclass creation and decorators may resolve annotations via
            # sys.modules during execution. Only publish this private key then.
            sys.modules[qualified] = module
            try:
                exec(compile(data, str(path), "exec", dont_inherit=True), vars(module))  # noqa: S102 - trusted model import
            except BaseException:
                del self.modules[name]
                raise
            finally:
                sys.modules.pop(qualified, None)
        elif name in self.packages:
            module = ModuleType(qualified)
            module.__path__ = [str(self.base.joinpath(*name.split(".")))]
            module.__package__ = qualified
            self.modules[name] = module
        else:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        if container is not None:
            setattr(container, child, module)
        return module

    def _import(
        self,
        name: str,
        globals: dict[str, Any] | None = None,
        locals: dict[str, Any] | None = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> ModuleType:
        if level:
            package: str = (globals or {})["__package__"]
            resolved: str = importlib.util.resolve_name("." * level + name, package)
            name = resolved.removeprefix(self.namespace).lstrip(".")
        elif name not in self.sources and name not in self.packages:
            return builtins.__import__(name, globals, locals, fromlist, level)
        with self.lock:
            module: ModuleType = self._load(name)
            if not fromlist:
                return self._load(name.partition(".")[0])
            for member in fromlist:
                child: str = f"{name}.{member}" if name else member
                if not hasattr(module, member) and (
                    child in self.sources or child in self.packages
                ):
                    self._load(child)
            return module
