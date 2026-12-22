"""Preserve Python reads and all user-visible tensor events on guarded misses."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import nn
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from proofline import compile as compile_model
from proofline.compiler.specialization._dispatch import _pl_execution_mode


class _Scale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("scale", torch.ones(16))
        self.reads: int = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x + self.scale).relu() * 2


class _ObservedScale(_Scale):
    def __getattr__(self, name: str) -> Any:
        value: Any = super().__getattr__(name)
        if name == "scale":
            self.reads += 1
            return value * self.reads
        return value


class _Projection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(16, 8)
        self.reads: int = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x).relu()


class _ObservedProjection(_Projection):
    def __getattr__(self, name: str) -> Any:
        if name == "fc":
            self.reads += 1
        return super().__getattr__(name)


class _Sequence(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x.sin()
        return x.cos() + a


class _Dispatch(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[str] = []

    def __torch_dispatch__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        self.events.append(str(func))
        return func(*args, **(kwargs or {}))


class _Functions(TorchFunctionMode):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[str] = []

    def __torch_function__(
        self, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        self.events.append(func.__name__)
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("backend", ["triton", "cuda"])
@pytest.mark.parametrize(
    ("base", "observed"),
    [(_Scale, _ObservedScale), (_Projection, _ObservedProjection)],
)
def test_registered_state_is_not_a_license_to_replay_a_getter(
    backend: str, base: type[nn.Module], observed: type[nn.Module]
) -> None:
    x: torch.Tensor = torch.ones(5, 16, requires_grad=True)
    reference: nn.Module = observed().eval()
    # Check both a custom lookup visible during capture and a new implementation
    # installed after the ordinary object's regions have already been selected.
    for original in (observed(), base()):
        original.load_state_dict(reference.state_dict())
        candidate: nn.Module = compile_model(
            original.eval(),
            x,
            target="h100",
            dtype="fp32",
            backend=backend,
            semantics="algebraic",
        )
        if type(original) is base:
            assert hasattr(candidate.forward, "proofline_dispatch_stats")
            candidate.__class__ = observed
        else:
            # There is no eligible edit on the custom-getter model. The
            # original and candidate handles therefore name a single instance.
            assert candidate is original
        assert candidate.reads == 0
        candidate.reads = reference.reads = 0
        for read in (1, 2):
            expected: torch.Tensor = reference(x)
            actual: torch.Tensor = candidate(x)
            assert reference.reads == candidate.reads == read
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(
                torch.autograd.grad(actual.sum(), x)[0],
                torch.autograd.grad(expected.sum(), x)[0],
            )


def _events(
    model: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, list[str], list[str]]:
    d: _Dispatch = _Dispatch()
    f: _Functions = _Functions()
    with d, f:
        out: torch.Tensor = model(x)
    return out, d.events, f.events


@pytest.mark.parametrize("backend", ["triton", "cuda"])
def test_mode_metadata_and_evaluation_order(backend: str) -> None:
    sample: torch.Tensor = torch.randn(4, 16)
    for model in (_Projection(), _Scale(), _Sequence()):
        compiled: nn.Module = compile_model(
            model,
            sample,
            target="h100",
            dtype="fp32",
            backend=backend,
            semantics="numerical",
        )
        expected, calls, properties = _events(model, sample)
        actual, seen, observed = _events(compiled, sample)
        assert calls == seen
        assert observed == properties
        torch.testing.assert_close(actual, expected)
        with torch.no_grad(), torch.autograd.forward_ad.dual_level():
            assert _pl_execution_mode()
            dual: torch.Tensor = torch.autograd.forward_ad.make_dual(
                sample, torch.ones_like(sample)
            )
            result = torch.autograd.forward_ad.unpack_dual(compiled(dual))
            baseline = torch.autograd.forward_ad.unpack_dual(model(dual))
            torch.testing.assert_close(result.tangent, baseline.tangent)
    with torch.autocast("cpu"):
        assert _pl_execution_mode()
    with _Functions():
        assert _pl_execution_mode()
