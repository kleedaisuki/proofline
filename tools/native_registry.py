"""Generate binding prerequisites from the public cross-module type signatures."""

from __future__ import annotations

import ast
import sys
from graphlib import TopologicalSorter
from pathlib import Path

STUBS: Path = Path(__file__).resolve().parents[1] / "proofline" / "_native"


def prerequisites(name: str) -> set[str]:
    path: Path = STUBS / f"{name}.pyi"
    source: ast.Module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    deps: set[str] = set()
    node: ast.AST
    for node in ast.walk(source):
        if isinstance(node, ast.ImportFrom):
            origin: str = node.module or ""
            if (node.level == 1 and not origin) or origin == "proofline._native":
                deps.update(alias.name for alias in node.names)
            elif node.level == 1 or origin.startswith("proofline._native."):
                deps.add(origin.rsplit(".", 1)[-1])
        elif isinstance(node, ast.Import):
            deps.update(
                alias.name.rsplit(".", 1)[-1]
                for alias in node.names
                if alias.name.startswith("proofline._native.")
            )
    return deps


def registry(names: list[str]) -> str:
    # Preserve the CMake manifest's public order. Only activation follows
    # dependency order, so a return type may live in a later submodule.
    indices: dict[str, int] = {name: i for i, name in enumerate(names)}
    if len(indices) != len(names):
        raise ValueError(f"Duplicate native module in {names}")
    graph: dict[str, set[str]] = {name: prerequisites(name) for name in names}
    # Diagnose a cycle during the build rather than recursing at import.
    TopologicalSorter(graph).prepare()
    lines: list[str] = []
    name: str
    for name in names:
        unknown: set[str] = graph[name] - indices.keys()
        if unknown:
            raise ValueError(
                f"{name}.pyi imports unknown native modules: {sorted(unknown)}"
            )
        args: str = "".join(f", {indices[key]}" for key in sorted(graph[name]))
        lines.append(f"PROOFLINE_BIND({name}{args})")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    output: Path = Path(sys.argv[1])
    # A stub signature can change without altering any binding dependency.
    # Retain the include's timestamp so Ninja can skip module.cpp and the link.
    content: bytes = registry(sys.argv[2:]).encode("utf-8")
    if not output.exists() or output.read_bytes() != content:
        output.write_bytes(content)
