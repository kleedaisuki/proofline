"""Python source identity, lexical scope and project-local import closure."""

from __future__ import annotations

import ast
import io
import keyword
import sys
import tokenize
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class SourceEdits:
    """One pass over a source revision, ready for the next pass or publication."""

    source: str
    helpers: dict[str, str]
    decisions: list[dict[str, Any]]


def source_root(source: Path) -> Path:
    """Root for Python imports of a package or a single source file."""
    root: Path = source.resolve().parent
    while root.parent != root and (root / "__init__.py").is_file():
        root = root.parent
    return root


def source_encoding(data: bytes) -> str:
    return tokenize.detect_encoding(io.BytesIO(data).readline)[0]


@dataclass(frozen=True)
class Bundle:
    files: dict[Path, bytes]
    entry: Path
    origins: frozenset[Path]
    dependencies: tuple[str, ...]
    adapted: tuple[str, ...]


def _module(path: Path) -> tuple[str, ...]:
    return (
        path.parent.parts if path.name == "__init__.py" else path.with_suffix("").parts
    )


def _relative_import(alias: ast.alias, prefix: str) -> str:
    name: str = alias.name
    parent, _, child = name.rpartition(".")
    statement: str = f"from {prefix}{parent} import {child}"
    if alias.asname:
        return f"{statement} as {alias.asname}"
    if parent:
        # import p.q binds p, whereas from .p import q binds q.
        root: str = parent.partition(".")[0]
        return f"{statement} as {root}; from {prefix} import {root}"
    return statement


class SourceTree:
    """Discover the transitive closure, including all package initializers."""

    def __init__(
        self,
        base: Path,
        overrides: Mapping[Path, bytes],
        helpers: Mapping[Path, set[Path]],
    ) -> None:
        self.base: Path = base
        self.overrides: Mapping[Path, bytes] = overrides
        self.helpers: Mapping[Path, set[Path]] = helpers
        self.pending: set[Path] = set()
        self.files: dict[Path, bytes] = {}
        self.originals: dict[Path, bytes] = {}
        self.imported: set[tuple[str, ...]] = set()
        self.adapted: set[str] = set()
        self.external: set[str] = set()

    def _enqueue(self, path: Path) -> bool:
        if path not in self.overrides and not (self.base / path).is_file():
            return False
        if path not in self.files:
            self.pending.add(path)
        return True

    def _parents(self, path: Path) -> None:
        for parent in path.parents:
            if parent.parts:
                self._enqueue(parent / "__init__.py")

    def _discover(self, module: tuple[str, ...]) -> bool:
        if not module:
            return False
        path: Path = Path(*module)
        found: bool = self._enqueue(path / "__init__.py") or self._enqueue(
            path.with_suffix(".py")
        )
        # A namespace package may have no initializer of its own.
        if found or (self.base / path).is_dir():
            self.imported.add(module)
            self._parents(path)
            return True
        return False

    def _absolute(self, module: tuple[str, ...]) -> bool:
        # Installed packages share a directory with unrelated distributions.
        local: bool = self.base.name not in {"site-packages", "dist-packages"} or any(
            path.parts[0] == module[0] for path in self.overrides
        )
        if local and self._discover(module):
            return True
        if module[0] not in sys.stdlib_module_names:
            self.external.add(module[0])
        return False

    def _relocate(self, path: Path, data: bytes) -> bytes:
        # ast offsets index UTF-8 bytes even for files with a different coding cookie.
        encoding: str = source_encoding(data)
        utf8: bytes = data.decode(encoding).encode("utf-8")
        starts: list[int] = [0]
        for line in utf8.splitlines(keepends=True):
            starts.append(starts[-1] + len(line))
        prefix: str = "." * len(path.parts)
        edits: list[tuple[int, int, bytes]] = []
        for node in ast.walk(ast.parse(data, filename=str(path))):
            if isinstance(node, ast.ImportFrom):
                mod: tuple[str, ...] = (
                    tuple(node.module.split(".")) if node.module else ()
                )
                if node.level:
                    mod = path.parts[: -node.level] + mod
                    self._discover(mod)
                elif self._absolute(mod):
                    # Insert dots before the first module name; retain aliases,
                    # comments, continuation lines and whitespace.
                    pos: int = starts[node.lineno - 1] + node.col_offset + len("from")
                    while utf8[pos] in b" \t\r\n\\":
                        pos += 1
                    edits.append((pos, pos, prefix.encode()))
                else:
                    continue
                for item in node.names:
                    if item.name != "*":
                        self._discover((*mod, item.name))
            elif isinstance(node, ast.Import):
                statements: list[str] = []
                moved: bool = False
                for alias in node.names:
                    if self._absolute(tuple(alias.name.split("."))):
                        statements.append(_relative_import(alias, prefix))
                        moved = True
                    else:
                        statements.append("import " + ast.unparse(alias))
                if moved:
                    assert (
                        node.end_lineno is not None and node.end_col_offset is not None
                    )
                    begin: int = starts[node.lineno - 1] + node.col_offset
                    end: int = starts[node.end_lineno - 1] + node.end_col_offset
                    edits.append((begin, end, "; ".join(statements).encode()))
        if not edits:
            return data
        self.adapted.add(path.as_posix())
        for begin, end, replacement in sorted(edits, reverse=True):
            utf8 = utf8[:begin] + replacement + utf8[end:]
        return utf8.decode().encode(encoding)

    def _place_entry(self, entry: Path, model_available: bool) -> Path:
        # A back edge (even a deferred import inside forward) binds the
        # entry by its author-defined name. Keep one implementation.
        if (
            len(entry.parts) == 1
            and model_available
            and _module(entry) not in self.imported
        ):
            dest: Path = Path("model.py")
        elif not entry.stem.isidentifier() or keyword.iskeyword(entry.stem):
            # File selectors also accept names like network.v2.py. Stay
            # beside any sibling modules to preserve relative imports.
            dest = entry.with_name("_entry.py")
            while dest in self.files or any(
                dest.with_suffix("") in path.parents for path in self.files
            ):
                dest = dest.with_name("_" + dest.name)
        else:
            return entry
        self.files[dest] = self.files.pop(entry)
        if entry.as_posix() in self.adapted:
            self.adapted.remove(entry.as_posix())
            self.adapted.add(dest.as_posix())
        return dest

    def collect(self, entry: Path) -> None:
        """Read each dependency once, including package initializers and lazy imports."""
        self.pending.add(entry)
        self._parents(entry)
        while self.pending:
            path: Path = self.pending.pop()
            for helper in self.helpers.get(path, set()):
                self._enqueue(helper)
            data: bytes = (
                self.overrides[path]
                if path in self.overrides
                else (self.base / path).read_bytes()
            )
            # Mark as visited before following self references.
            self.originals[path] = data
            self.files[path] = data
            self.files[path] = self._relocate(path, data)
        missing: set[Path] = set(self.overrides) - self.files.keys()
        if missing:
            raise ValueError(
                f"Unreachable extra source files: {sorted(map(str, missing))}"
            )

    def build(self, entry: Path, symbols: tuple[str, ...]) -> Bundle:
        self.collect(entry)
        origins: frozenset[Path] = frozenset(self.base / path for path in self.files)
        # A local model/ package and model.py occupy the same import slot.
        model_available: bool = all(
            path.parts[0] not in {"model", "model.py"} for path in self.files
        )
        entry = self._place_entry(entry, model_available)
        module: str = ".".join(_module(entry))
        names: str = ", ".join(sorted({name.split(".")[0] for name in symbols}))
        statement: bytes = f"from .{module} import {names}\n".encode()
        if model_available and entry != Path("model.py"):
            self.files[Path("model.py")] = statement
        self.files[Path("__init__.py")] = statement
        return Bundle(
            self.files,
            entry,
            origins,
            tuple(sorted(self.external)),
            tuple(sorted(self.adapted)),
        )


def forwards(tree: ast.Module) -> dict[str, list[ast.FunctionDef]]:
    methods: dict[str, list[ast.FunctionDef]] = {}

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                owner: str = prefix + child.name
                methods.setdefault(owner, []).extend(
                    item
                    for item in child.body
                    if isinstance(item, ast.FunctionDef) and item.name == "forward"
                )
                walk(child, owner + ".")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                walk(child, prefix + child.name + ".<locals>.")
            else:
                walk(child, prefix)

    walk(tree, "")
    return methods
