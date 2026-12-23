"""Architectural contracts for the installed SDK and the Python host."""

from __future__ import annotations

import ast
import itertools
import re
from collections.abc import Iterator
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT: Path = Path(__file__).resolve().parents[1]
SOURCE: Path = ROOT / "cpp/src"
PUBLIC: Path = ROOT / "cpp/include/proofline"
INCLUDE: re.Pattern[str] = re.compile(
    r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE
)


def _header_owners() -> dict[str, str]:
    # Legacy flat headers keep their original names for C++ clients. Use the
    # same registration that publishes them rather than a second context map.
    owners: dict[str, str] = {}
    for manifest in SOURCE.glob("*/components.cmake"):
        context: str = manifest.parent.name
        text: str = manifest.read_text(encoding="utf-8")
        for group in re.findall(r"proofline_primitives\(\w+\s+([^)]+)\)", text):
            owners.update({f"{name}.hpp": context for name in group.split()})
        for header in re.findall(r"include/proofline/(\w+\.hpp)", text):
            owners[header] = context
    for path in PUBLIC.glob("*/**/*.hpp"):
        relative: Path = path.relative_to(PUBLIC)
        owners[relative.as_posix()] = relative.parts[0]
    return owners


def test_native_contexts_have_an_acyclic_standalone_sdk() -> None:
    owners: dict[str, str] = _header_owners()
    graph: TopologicalSorter[str] = TopologicalSorter()
    origins: dict[tuple[str, str], str] = {}
    for base in (PUBLIC, SOURCE):
        for path in sorted(base.rglob("*")):
            if path.suffix not in {".hpp", ".cpp"}:
                continue
            relative: Path = path.relative_to(base)
            owner: str = (
                owners[relative.as_posix()] if base == PUBLIC else relative.parts[0]
            )
            for header in INCLUDE.findall(path.read_text(encoding="utf-8")):
                site: str = f"{path.relative_to(ROOT)} includes {header}"
                assert not header.startswith(("pybind11/", "Python.h")), site
                if not header.startswith("proofline/"):
                    continue
                dependency: str = owners[header.removeprefix("proofline/")]
                if dependency == owner:
                    continue
                assert dependency != "application", site
                assert owner != "foundation", site
                graph.add(owner, dependency)
                origins.setdefault((owner, dependency), site)
    try:
        graph.prepare()
    except CycleError as exc:
        # graphlib reports each provider before its consumer.
        cycle: list[str] = exc.args[1]
        pytest.fail("\n".join(origins[b, a] for a, b in itertools.pairwise(cycle)))


def _imports(path: Path) -> Iterator[tuple[int, str]]:
    parent: str = ".".join(path.parent.relative_to(ROOT).parts)
    tree: ast.Module = ast.parse(path.read_bytes(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module: str = resolve_name("." * node.level + (node.module or ""), parent)
            for alias in node.names:
                yield node.lineno, f"{module}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name


def test_python_host_is_independent_of_command_adapters() -> None:
    package: Path = ROOT / "proofline"
    for area in ("host", "compiler", "export", "sdk.py"):
        source: Path = package / area
        paths: list[Path] = (
            [source] if source.is_file() else sorted(source.rglob("*.py"))
        )
        for path in paths:
            for line, name in _imports(path):
                if not name.startswith("proofline."):
                    continue
                dependency: str = name.split(".", 2)[1]
                site: str = f"{path.relative_to(ROOT)}:{line} imports {name}"
                assert dependency not in {"cli", "commands"}, site
                if area == "compiler":
                    assert dependency != "export", site
