"""Specialize the tensor expressions, keeping the caller's routing and loop live."""

from __future__ import annotations

import torch
from torch import nn


class RoutedActivation(nn.Module):
    def forward(
        self,
        x: torch.Tensor,
        *,
        enabled: bool = True,
        route: str = "positive",
        repeat: int = 1,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if enabled:
            for _ in range(repeat):
                if route == "positive":
                    x = torch.relu(x + 1.0) * x
                else:
                    x = torch.relu(-x) * x
        if residual is not None:
            x = x + residual
        return x
