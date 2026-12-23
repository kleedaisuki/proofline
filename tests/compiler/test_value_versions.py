"""A captured equivalence is valid only for the corresponding storage revision."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from proofline import trace_canonical_dag


class _ReadTwice(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        before: Tensor = x.sin()
        x.transpose(0, 1).add_(2)
        return x.sin() - before


class _ReadOut(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        tmp: Tensor = torch.zeros_like(x)
        torch.add(x, 2, out=tmp)
        return x * tmp


class _RealAndLogicalAliases(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        # The two results have equal values but independent storage.
        a: Tensor = torch.sin(x)
        b: Tensor = torch.sin(x)
        a.zero_()
        return b - a


class _FloorDivide(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return torch.divide(x, 1, rounding_mode="floor")


def test_read_through_original_after_mutating_transpose() -> None:
    dag, stats = trace_canonical_dag(_ReadTwice(), (3, 5))
    assert dag.notes["trace_error"] is None
    assert stats["cse_eliminated_ops"] == 0
    assert stats["zero_identity_eliminated_ops"] == 0
    assert dag.nodes and dag.input_bytes == 60 and dag.output_bytes == 60


def test_out_variant_cannot_reuse_old_zero_constant() -> None:
    dag, stats = trace_canonical_dag(_ReadOut(), (3, 5))
    assert dag.notes["trace_error"] is None
    assert stats["zero_identity_eliminated_ops"] == 0
    assert dag.nodes and dag.input_bytes == 60


def test_equal_outputs_remain_independent_after_write() -> None:
    dag, stats = trace_canonical_dag(_RealAndLogicalAliases(), (3, 5))
    assert dag.notes["trace_error"] is None
    assert stats["cse_eliminated_ops"] == 1
    assert stats["zero_identity_eliminated_ops"] == 0
    assert dag.nodes and dag.input_bytes == 60


def test_division_with_rounding_is_not_a_unit_identity() -> None:
    dag, stats = trace_canonical_dag(_FloorDivide(), (3, 5))
    assert dag.notes["trace_error"] is None
    assert stats["zero_identity_eliminated_ops"] == 0
    assert dag.nodes and dag.input_bytes == 60


def test_external_writes_and_generator_updates_survive_dead_code_elimination() -> None:
    class _Effects(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            y: Tensor = x.sin()
            torch.rand_like(y)
            x.transpose(0, 1).add_(2)
            return y

    dag, stats = trace_canonical_dag(_Effects(), (3, 5))
    assert dag.notes["trace_error"] is None
    assert stats["dce_pruned_ops"] == 0
    assert dag.output_bytes == 60


def test_previous_expression_result_was_overwritten() -> None:
    class _Overwrite(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            y: Tensor = x.sin()
            y.view(-1).zero_()
            return x.sin() - y

    dag, stats = trace_canonical_dag(_Overwrite(), (3, 5))
    assert dag.notes["trace_error"] is None
    assert stats["cse_eliminated_ops"] == 0
    assert dag.nodes and dag.input_bytes == 60
