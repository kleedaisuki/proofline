"""Exercise the native FX contract through the live capture and backend adapters."""

from __future__ import annotations

from typing import Any

import pytest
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


def test_fx_codegen_provenance_tracks_cpu_parity_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import proofline.compiler.fx_triton_codegen as codegen

    class Tiny(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.relu() + 1.0

    skipped: dict[str, Any] = lower_fx_module_to_triton(
        Tiny(), torch.randn(4, 8), "h100", dtype="fp32", verify_cpu=False
    )
    assert skipped["provenance"] == "FX_TRITON_CODEGEN"

    monkeypatch.setattr(
        codegen,
        "_verify_cpu_semantic_parity",
        lambda *_args, **_kwargs: {
            "verified": False,
            "max_abs_diff": 0.5,
            "rms_rel_err": 0.5,
            "n_groups_verified": 1,
        },
    )
    failed: dict[str, Any] = lower_fx_module_to_triton(
        Tiny(), torch.randn(4, 8), "h100", dtype="fp32", verify_cpu=True
    )
    assert failed["provenance"] == "FX_TRITON_CODEGEN+CPU_PARITY_FAILED"

    monkeypatch.setattr(
        codegen,
        "_verify_cpu_semantic_parity",
        lambda *_args, **_kwargs: {
            "verified": True,
            "max_abs_diff": 0.0,
            "rms_rel_err": 0.0,
            "n_groups_verified": 1,
        },
    )
    passed: dict[str, Any] = lower_fx_module_to_triton(
        Tiny(), torch.randn(4, 8), "h100", dtype="fp32", verify_cpu=True
    )
    assert passed["provenance"] == "FX_TRITON_CODEGEN+CPU_FP32_VERIFIED"


def test_fx_reduction_avoids_float_cast_on_triton_tensor_dim() -> None:
    class NormBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-6) * self.weight

    report: dict[str, Any] = lower_fx_module_to_triton(
        NormBlock(), torch.randn(4, 64), "h100", dtype="fp32", verify_cpu=True
    )
    assert "float(N)" not in report["combined_code"]
    assert report["cpu_semantic_parity"]["verified"] is True
