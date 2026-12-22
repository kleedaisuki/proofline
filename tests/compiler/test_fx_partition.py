"""Exercise the native FX contract through the live capture and backend adapters."""

from __future__ import annotations

from typing import Any

import torch
from torch import fx, nn
from torch.fx.passes.shape_prop import ShapeProp

from proofline.compiler.fx_triton_codegen import lower_fx_module_to_triton
from proofline.compiler.lowering.partition import _partition_fx_graph


def _groups(model: nn.Module) -> list[dict[str, Any]]:
    gm: fx.GraphModule = fx.symbolic_trace(model)
    ShapeProp(gm).propagate(torch.randn(4, 8))
    return _partition_fx_graph(gm)


def test_branch_exits_and_cycle_with_fallback() -> None:
    class Branch(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a: torch.Tensor = x.relu()
            c: torch.Tensor = a.sin()
            b: torch.Tensor = x * x
            return a + b + c, a

    groups: list[dict[str, Any]] = _groups(Branch())
    assert [g["pattern"] for g in groups] == [
        "fused_pointwise_dag",
        "unfused_fallback",
        "fused_pointwise_dag",
    ]
    assert [n.name for n in groups[0]["out_nodes"]] == ["relu", "add"]
    assert [n.name for n, _ in groups[-1]["ext_inputs"]] == ["add", "sin"]


def test_reduction_cannot_request_its_own_residual_as_launcher_input() -> None:
    class Residual(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            residual: torch.Tensor = x + x
            return torch.softmax(residual, dim=-1) + residual

    groups: list[dict[str, Any]] = _groups(Residual())
    assert groups[0]["save_residual"]
    assert groups[0]["epilogue"] == []
    assert len(groups) == 2
    report: dict[str, Any] = lower_fx_module_to_triton(
        Residual(), torch.randn(4, 8), "h100", dtype="fp32"
    )
    assert report["cpu_semantic_parity"]["verified"]
    assert report["summary"]["combined_ast_valid"]


def test_mutation_preserves_intervening_observation_order() -> None:
    class Write(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a: torch.Tensor = x.relu()
            x.add_(2.0)
            return a * x

    assert [group["pattern"] for group in _groups(Write())] == [
        "fused_pointwise_dag",
        "unfused_fallback",
        "fused_pointwise_dag",
    ]


def test_row_column_and_scalar_inputs_survive_a_shared_exit() -> None:
    class Broadcast(nn.Module):
        def forward(
            self,
            x: torch.Tensor,
            column: torch.Tensor,
            row: torch.Tensor,
            scalar: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            a: torch.Tensor = x.relu() + scalar
            v: torch.Tensor = (a * column + row).tanh()
            return a + v, a

    inputs: tuple[torch.Tensor, ...] = (
        torch.randn(8, 128),
        torch.randn(128),
        torch.randn(8, 1),
        torch.randn(1),
    )
    report: dict[str, Any] = lower_fx_module_to_triton(
        Broadcast(), inputs, "h100", dtype="fp32"
    )
    assert report["summary"]["n_triton_kernels"] == 1
    assert report["summary"]["n_fallback_ops"] == 0
    assert report["cpu_semantic_parity"]["verified"]
