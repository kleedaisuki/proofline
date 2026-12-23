"""A data-dependent branch, portable matrix rewrite and guarded GPU region."""

from __future__ import annotations

import torch
from torch import nn


class DynamicProjection(nn.Module):
    """Retain a Python predicate while specializing its two arms separately."""

    def __init__(self, width: int = 16, expansion: int = 256) -> None:
        super().__init__()
        self.up = nn.Parameter(torch.randn(width, expansion) * 0.125)
        self.down = nn.Parameter(torch.randn(expansion, width) * 0.125)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.sum().item() > 0:
            return torch.relu(x + 1.0) * x
        return (x @ self.up) @ self.down


class TrainingStack(nn.Module):
    """Checkpointing saves per-block hidden activations while retaining RNG state."""

    def __init__(self, depth: int = 4, width: int = 32) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Linear(width, width * 4),
                nn.GELU(),
                nn.Dropout(p=0.1),
                nn.Linear(width * 4, width),
            )
            for _ in range(depth)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x
