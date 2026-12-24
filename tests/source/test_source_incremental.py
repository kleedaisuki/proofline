"""Reprice one revision, then edit its declarations and reattach locations."""

from __future__ import annotations

import ast
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from proofline.source import SourceSession, compile_files

_PROJECT: Path = Path(__file__).parents[2] / "examples" / "source_ir"


def test_reprice_without_reimport_and_publish_original_preimage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source: Path = tmp_path / "source_ir"
    shutil.copytree(_PROJECT, source)
    model: Path = source / "model.py"
    model.write_bytes(
        b"# coding: latin-1\r\n# caf\xe9\r\n"
        + model.read_bytes().replace(b"\n", b"\r\n")
    )
    opts: dict[str, Any] = {
        "stage": "optimize",
        "entry": "Projection",
        "inputs": {"x": [8, 16]},
        "backend": "torch",
        "semantics": "algebraic",
    }
    session: SourceSession = SourceSession()
    initial: dict[str, Any] = compile_files(source, session=session, **opts)
    assert session.stats["parsed_files"] == 4
    initial["classes"].clear()
    initial["linkage"]["functions"].clear()
    opts["objective"] = "memory"
    patch: Path = tmp_path / "compact.patch"
    opts.update(emit_source=tmp_path / "copy", emit_patch=patch)
    with monkeypatch.context() as m:
        m.setattr(ast, "parse", lambda *a, **k: pytest.fail("warm query parsed Python"))
        warm: dict[str, Any] = compile_files(source, session=session, **opts)
        first: bytes = patch.read_bytes()
        assert first and b"\r\n" in first
        assert compile_files(source, session=session, **opts) == warm
        assert patch.read_bytes() == first
    assert session.stats == {
        "parsed_files": 0,
        "reused_files": 4,
        "reused_image": True,
        "reused_linkage": True,
    }
    assert warm == compile_files(source, **opts)
    assert first == patch.read_bytes()
    assert b"# caf\xe9\r\n" in (tmp_path / "copy" / "model.py").read_bytes()
    opts["inputs"] = {"x": [128, 16]}
    assert compile_files(source, session=session, **opts) == compile_files(
        source, **opts
    )
    assert session.stats["reused_image"] and not session.stats["reused_linkage"]
    session.clear()
    assert not any(session.stats.values())
    compile_files(source, session=session, **opts)
    assert session.stats["parsed_files"] == 4


def test_same_size_edit_rebuilds_dependents_and_moves_locations(tmp_path: Path) -> None:
    session: SourceSession = SourceSession()
    source: Path = tmp_path / "source"
    source.mkdir()
    base: Path = source / "base.py"
    base.write_text("from torch.nn import Module\nclass Base(Module): pass\n")
    (source / "child.py").write_text(
        "from base import Base\nclass Child(Base):\n    def forward(self, x): return x\n"
    )

    def query(**options: Any) -> dict[str, Any]:
        fresh: dict[str, Any] = compile_files(source, **options)
        assert fresh == compile_files(source, session=session, **options)
        return fresh

    first: dict[str, Any] = query()
    assert first["classes"][-1]["symbol"] == "child.Child"
    earlier: Path = source / "a.py"
    earlier.write_text("# shifts file IDs\n")
    moved: dict[str, Any] = query()
    assert session.stats["parsed_files"] == 1
    assert moved["classes"][-1]["location"]["file"] == 2
    earlier.unlink()
    assert query() == first
    assert session.stats["parsed_files"] == 0
    stat: os.stat_result = base.stat()
    original: bytes = base.read_bytes()
    base.write_bytes(original.replace(b"(Module)", b"(object)"))
    os.utime(base, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert query()["classes"] == []
    assert session.stats["parsed_files"] == session.stats["reused_files"] == 1
    assert not session.stats["reused_image"]
    base.write_bytes(original)
    assert query() == first
    base.write_bytes(b"class Incomplete(")
    with pytest.raises(SyntaxError):
        compile_files(source, session=session)
    base.write_bytes(original)
    assert query() == first
    assert session.stats["reused_image"]
    query(root=tmp_path)
    assert session.stats["reused_files"] == 2 and not session.stats["reused_image"]
    query(library=True)
    query(stage="index")
    query(stage="extract")
    assert session.stats["reused_files"] == 2
    assert query() == first


def test_nested_query_can_use_the_same_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session: SourceSession = SourceSession()
    other: Path = tmp_path / "other.py"
    other.write_text("from torch.nn import Module\nclass Other(Module): pass\n")
    parse: Callable[..., ast.AST] = ast.parse
    original: dict[str, Any] = compile_files(_PROJECT)
    nested: dict[str, Any] = compile_files(other)

    def parse_and_reenter(*args: Any, **kwargs: Any) -> ast.AST:
        monkeypatch.setattr(ast, "parse", parse)
        assert compile_files(other, session=session) == nested
        return parse(*args, **kwargs)

    monkeypatch.setattr(ast, "parse", parse_and_reenter)
    assert compile_files(_PROJECT, session=session) == original
    assert compile_files(other, session=session) == nested
    assert session.stats["reused_image"]
