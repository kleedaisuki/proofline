"""Generate a unified Git patch without a checkout, index changes or subprocesses."""

from __future__ import annotations

import difflib
from collections.abc import Mapping
from pathlib import Path

from proofline.host.source import source_root


def project_root(source: Path) -> Path:
    """Git paths start at the checkout root, including for src-layout packages."""
    base: Path = source_root(source)
    if base.name in {"site-packages", "dist-packages"}:
        # Installed packages inside a checkout's venv are separate projects.
        return base
    project: Path | None = None
    for parent in source.parents:
        if (parent / ".git").exists():
            return parent
        if project is None and (parent / "pyproject.toml").is_file():
            project = parent
    if project is not None:
        return project
    return base


def _name(name: str) -> bytes:
    raw: bytes = name.encode("utf-8")
    if all(32 <= c < 127 and c not in b'"\\' for c in raw):
        return raw
    # Git's quote.c accepts C-style octal escapes for arbitrary path bytes.
    return (
        b'"'
        + b"".join(
            bytes([c]) if 32 <= c < 127 and c not in b'"\\' else f"\\{c:03o}".encode()
            for c in raw
        )
        + b'"'
    )


def _lines(data: bytes) -> list[bytes]:
    # Only LF terminates a git line; splitlines also splits on bare CR.
    chunks: list[bytes] = data.split(b"\n")
    return [chunk + b"\n" for chunk in chunks[:-1]] + (
        [chunks[-1]] if chunks[-1] else []
    )


def make_patch(changes: Mapping[Path, tuple[bytes | None, bytes]]) -> bytes:
    """Paths are project relative. None denotes a new (possibly empty) helper."""
    patch: bytearray = bytearray()
    for path, (original, edited) in sorted(changes.items()):
        if original == edited:
            continue
        a: bytes = _name("a/" + path.as_posix())
        b: bytes = _name("b/" + path.as_posix())
        patch += b"diff --git " + a + b" " + b + b"\n"
        if original is None:
            patch += b"new file mode 100644\n"
            a = b"/dev/null"
            if not edited:
                patch += b"index 0000000..e69de29\n"
                continue
        for line in difflib.diff_bytes(
            difflib.unified_diff, _lines(original or b""), _lines(edited), a, b
        ):
            patch += line
            if not line.endswith(b"\n"):
                patch += b"\n\\ No newline at end of file\n"
    return bytes(patch)
