"""An attention region requires normalized probabilities, not just matching shapes."""

from typing import Any

import pytest
import torch

from proofline import plan_fusion_blueprint, trace_canonical_dag


class _WeightedSum(torch.nn.Module):
    def __init__(self, logarithmic: bool) -> None:
        super().__init__()
        self.logarithmic: bool = logarithmic

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        scores: torch.Tensor = q @ k.transpose(-1, -2)
        weights: torch.Tensor = (
            scores.log_softmax(-1) if self.logarithmic else scores.softmax(-1)
        )
        return weights @ v


@pytest.mark.parametrize(("logarithmic", "expected"), [(False, 1), (True, 0)])
def test_only_probabilities_contract_as_attention(
    logarithmic: bool, expected: int
) -> None:
    inputs: tuple[torch.Tensor, ...] = (
        torch.empty(2, 8, 16),
        torch.empty(2, 12, 16),
        torch.empty(2, 12, 32),
    )
    model: _WeightedSum = _WeightedSum(logarithmic)
    blueprint: dict[str, Any] = plan_fusion_blueprint(model, inputs, "h100")
    _, stats = trace_canonical_dag(model, inputs)
    assert blueprint["n_flash_attention_kernels"] == expected
    assert stats["manual_sdpa_collapsed"] == expected
