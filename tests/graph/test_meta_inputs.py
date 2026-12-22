"""Private execution state must reach the trace without touching the caller."""

from __future__ import annotations

import functools
import sys
from types import ModuleType
from typing import Any

import pytest
import torch
from proofline.custom_ops import cast_module_for_meta
from torch import nn

from proofline import GPU_PRESETS, analyze


def _trace(model: nn.Module) -> dict[str, Any]:
    result: dict[str, Any] = analyze(model, (2, 4), GPU_PRESETS["h100"], dtype="fp32")
    assert result["ok"], result["error"]
    return result


def test_module_slots_share_clone_memo() -> None:
    class Base(nn.Module):
        __slots__ = ("__scale", "unused")

        def __init__(self) -> None:
            super().__init__()
            self.__scale = 3.0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.__scale

    class Slotted(Base):
        __slots__ = ("bias",)

        def __init__(self) -> None:
            super().__init__()
            self.bias = torch.ones(2, 4)
            self.state = {"snapshots": [self.bias]}

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return super().forward(x) + self.bias

    source: Slotted = Slotted()
    clone: nn.Module = cast_module_for_meta(source, torch.bfloat16)
    assert clone.bias.is_meta and clone.bias.dtype == torch.bfloat16
    assert clone.bias is clone.state["snapshots"][0]
    assert not hasattr(clone, "unused")
    assert _trace(source)["n_ops"] == 2
    assert source.training and source.bias.device.type == "cpu"


def test_partial_hook_operands_are_meta_before_dispatch() -> None:
    gain: torch.Tensor = torch.ones(1)

    def hook(
        module: nn.Module, inputs: Any, out: torch.Tensor, *, scale: torch.Tensor
    ) -> torch.Tensor:
        assert scale.is_meta
        return out * scale

    model: nn.Module = nn.Linear(4, 4, bias=False)
    model.register_forward_hook(functools.partial(hook, scale=gain))
    assert ("mul", 1) in _trace(model)["top_ops"]
    assert gain.device.type == "cpu"


def test_tensor_in_local_import(monkeypatch: pytest.MonkeyPatch) -> None:
    constants: ModuleType = ModuleType("_proofline_test_constants")
    constants.offset = torch.ones(2, 4)
    monkeypatch.setitem(sys.modules, constants.__name__, constants)

    class Imported(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            import _proofline_test_constants as helper

            return (x + helper.offset) * helper.offset

    result: dict[str, Any] = _trace(Imported())
    assert result["n_ops"] == 2
    assert result["Q_min_io_MB"] == (2 * 4 * 4 * 3) / 1e6
    assert constants.offset.device.type == "cpu"


def test_tensor_in_attached_module_closure() -> None:
    helper: ModuleType = ModuleType("_proofline_test_attached")
    helper.weight = torch.ones(2, 4)

    def scale(x: torch.Tensor) -> torch.Tensor:
        return x * helper.weight

    helper.scale = scale

    class Attached(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.module = helper

        def __deepcopy__(self, memo: dict[int, Any]) -> Attached:
            result: Attached = Attached()
            memo[id(self)] = result
            return result

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.module.scale(x)

    assert _trace(Attached())["top_ops"] == [("mul", 1)]
    assert helper.weight.device.type == "cpu"


def test_sliced_transposed_input_preserves_copy_path_and_origin() -> None:
    from proofline import ComputeDAG, dag_from_torch_module

    class CopyOnDemand(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.contiguous().relu()

    source: torch.Tensor = torch.arange(64, dtype=torch.float32).reshape(8, 8)[2:, ::2].T
    captured: ComputeDAG = dag_from_torch_module(CopyOnDemand(), source, dtype="bf16")
    assert captured.notes["trace_error"] is None
    assert captured.nodes[0].name == "clone"
    assert captured.nodes[0].attrs["in_strides"] == (source.stride(),)
    assert captured.nodes[0].attrs["in_storage_offsets"] == (source.storage_offset(),)
    contiguous: ComputeDAG = dag_from_torch_module(
        CopyOnDemand(), source.contiguous(), dtype="bf16"
    )
    assert [n.name for n in contiguous.nodes] == ["relu"]


def test_repeated_reads_of_an_offset_weight_count_the_logical_slice() -> None:
    class Slice(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight: nn.Parameter = nn.Parameter(torch.rand(12, 4)[8:])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            narrow: torch.Tensor = self.weight[:2]
            return (x @ narrow.T) @ narrow

    result: dict[str, Any] = _trace(Slice())
    assert result["repeated_param_MB"] * 1e6 == pytest.approx(2 * 4 * 4)
