"""Fingerprint the reachable annotation state without forcing a lazy evaluation."""

from __future__ import annotations

import sys
from typing import Any

import pytest
import torch
from torch import nn

from proofline.experiments.optimization.buffers import _compute_module_buffer_digest
from proofline.experiments.optimization.identity import _compute_module_code_digest


@pytest.mark.skipif(sys.version_info < (3, 14), reason="PEP 649 requires Python 3.14")
def test_deferred_fingerprint_tracks_thunk_captures_without_running_it() -> None:
    namespace: dict[str, Any] = {"nn": nn, "__name__": "fixture_autoloop_annotations"}
    # Compile without this test module's postponed-strings flag.
    source: str = """
def build(events, gain, metadata):
    def annotate():
        events.append("resolved")
        return (gain, metadata)
    class Step(nn.Module):
        def forward(self, x: annotate()):
            return x
    return Step()
"""
    exec(compile(source, "<annotation-fixture>", "exec", dont_inherit=True), namespace)
    events: list[str] = []
    gain: torch.Tensor = torch.ones(3)
    metadata: list[int] = [1]
    model: nn.Module = namespace["build"](events, gain, metadata)
    code: str = _compute_module_code_digest(model)
    storage: str | None = _compute_module_buffer_digest(model)
    assert events == []
    assert _compute_module_code_digest(model) == code
    assert _compute_module_buffer_digest(model) == storage
    gain.add_(1)
    metadata.append(2)
    assert _compute_module_buffer_digest(model) != storage
    assert _compute_module_code_digest(model) != code
    assert events == []
    # Materialization by a caller changes the traversed state from thunk to cache.
    cached: dict[str, Any] = type(model).forward.__annotations__
    assert events == ["resolved"]
    before: str = _compute_module_code_digest(model)
    cached["other"] = 42
    assert _compute_module_code_digest(model) != before
    assert events == ["resolved"]


def test_explicit_annotations_remain_part_of_both_digests() -> None:
    class Step(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    gain: torch.Tensor = torch.ones(3)
    Step.forward.__annotations__ = {"x": gain, "rank": 1}
    model: Step = Step()
    code: str = _compute_module_code_digest(model)
    storage: str | None = _compute_module_buffer_digest(model)
    gain.mul_(2)
    Step.forward.__annotations__["rank"] = 2
    assert _compute_module_code_digest(model) != code
    assert _compute_module_buffer_digest(model) != storage


@pytest.mark.parametrize("postponed", [True, False])
def test_digest_survives_materializing_inert_annotation_cache(postponed: bool) -> None:
    namespace: dict[str, Any] = {"nn": nn, "torch": torch, "__name__": "fixture_autoloop_cache"}
    source: str = "from __future__ import annotations\n" if postponed else ""
    source += """
class Step(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x
"""
    exec(compile(source, "<cache-fixture>", "exec", dont_inherit=True), namespace)
    model: nn.Module = namespace["Step"]()
    code: str = _compute_module_code_digest(model)
    storage: str | None = _compute_module_buffer_digest(model)
    # Older sessions forced these annotations via ordinary dictionary access.
    assert type(model).forward.__annotations__["x"] == (
        "torch.Tensor" if postponed else torch.Tensor
    )
    assert _compute_module_code_digest(model) == code
    assert _compute_module_buffer_digest(model) == storage
