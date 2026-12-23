"""Fresh-interpreter contracts for the native SDK and its optional domain bindings."""

from __future__ import annotations

import importlib
import pickle
import pydoc
import subprocess
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import BuiltinFunctionType, ModuleType


def _exercise_bindings() -> None:
    from proofline import _native

    # A CLI reference resolved by pickle can be the very first touch of a
    # submodule. Loading graph types alone should not load all solver classes.
    assert "Phase" not in vars(_native.graph)
    # CPython can call the module hooks through borrowed references. The
    # installation must keep them alive even after the child is populated.
    hooks: list[weakref.ReferenceType[BuiltinFunctionType]] = [
        weakref.ref(vars(_native.graph)[name]) for name in ("__dir__", "__getattr__")
    ]
    assert pickle.loads(b"cproofline._native.graph\nPhase\n.") is _native.graph.Phase
    assert all(hook() is not None for hook in hooks)
    from proofline._native.profile import builtin_target

    assert builtin_target("h100").bandwidth() > 0
    assert "Engine" not in vars(_native.engine)

    # The first use of a consumer registers prerequisite types independently
    # of manifest order. Concurrent introspection exercises the same paths.
    from proofline._native.engine import Engine

    engine: Engine = Engine(builtin_target("h100"))
    assert engine.target.name == builtin_target("h100").name
    assert "ResourceProfile" in pydoc.render_doc(_native.profile)
    assert importlib.reload(_native) is _native
    assert Engine is _native.engine.Engine

    bridges: list[ModuleType] = [
        m for m in vars(_native).values() if isinstance(m, ModuleType)
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        listings: list[list[str]] = list(pool.map(dir, [*reversed(bridges), *bridges]))
    assert listings == listings[::-1]
    assert all(any(name[0] != "_" for name in attrs) for attrs in listings)


def test_native_imports_and_identity() -> None:
    # sys.modules in the pytest worker already contains most bindings.
    subprocess.run([sys.executable, "-I", str(Path(__file__).resolve())], check=True)


if __name__ == "__main__":
    _exercise_bindings()
