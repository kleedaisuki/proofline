"""Preserve materialized and deferred annotations without evaluating user code."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest
import torch

from proofline.experiments.errors.isolation import _clone_callable_isolated
from proofline.experiments.measurement.annotations import function_annotations


def _clone(fn: types.FunctionType) -> types.FunctionType:
    result, _ = _clone_callable_isolated(fn, torch.device("cpu"), torch.float32, eval_mode=True)
    assert isinstance(result, types.FunctionType)
    return result


def _function(source: str) -> types.FunctionType:
    scope: dict[str, Any] = {}
    exec(compile(source, "<annotation-test>", "exec", dont_inherit=True), scope)
    return scope["f"]


def test_materialized_metadata_survives_clone() -> None:
    f: types.FunctionType = _function("def f(x: int): return x")
    log: list[int] = []
    f.__annotations__["x"] = log
    assert function_annotations(f) is f.__annotations__
    other: types.FunctionType = _clone(f)
    other.__annotations__["x"].append(1)
    assert log == []


@pytest.mark.skipif(sys.version_info < (3, 14), reason="PEP 649")
def test_lazy_annotation_closure_isolated_from_replay() -> None:
    f: types.FunctionType = _function("""
def factory():
    events = []
    def note():
        events.append(1)
        return int
    def inner(x: note()) -> int:
        return x + len(events)
    return inner
f = factory()
""")
    assert function_annotations(f) is None
    other: types.FunctionType = _clone(f)
    assert function_annotations(other) is None
    assert f(3) == other(3) == 3
    assert other.__annotations__["x"] is int
    assert other(3) == 4
    assert f(3) == 3
    assert function_annotations(f) is None


@pytest.mark.skipif(sys.version_info < (3, 14), reason="PEP 649")
def test_resolver_cache_can_alias_other_function_metadata() -> None:
    f: types.FunctionType = _function("def f(x, *, mode=0): return x")
    cache: dict[str, object] = vars(f)
    setattr(f, "__annotate__", lambda fmt: cache)
    assert function_annotations(f) is None
    assert f.__annotations__ is cache
    assert function_annotations(f) is cache


@pytest.mark.skipif(sys.version_info < (3, 14), reason="PEP 649")
def test_unresolved_type_is_deferred_until_inspection() -> None:
    f: types.FunctionType = _function("def f(x: Missing, *, mode=1): return x + mode")
    assert function_annotations(f) is None
    other: types.FunctionType = _clone(f)
    assert other(3) == 4
    assert function_annotations(other) is None
    with pytest.raises(NameError, match="Missing"):
        _ = other.__annotations__


@pytest.mark.skipif(sys.version_info < (3, 14), reason="PEP 649")
def test_hook_binds_names_and_defaults_without_resolving_annotations() -> None:
    from proofline.experiments.errors.capture import _canonicalize_module_inputs

    forward: types.FunctionType = _function("def f(self, x, /, *, scale=3): return x * scale")
    calls: list[int] = []

    def annotate(fmt: int) -> dict[str, object]:
        calls.append(fmt)
        return {"x": int}

    setattr(forward, "__annotate__", annotate)
    module: torch.nn.Module = type("Example", (torch.nn.Module,), {"forward": forward})()
    canonical, raw = _canonicalize_module_inputs(module, (7,), {})
    assert calls == []
    assert not raw
    assert canonical == {"x": 7, "scale": 3}
