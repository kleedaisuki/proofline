"""Shared model state and an alias for the framework base."""

import torch
from torch import nn


class ProjectionBase(nn.Module):
    def __init__(self, width: int = 16, expansion: int = 256) -> None:
        super().__init__()
        self.up = nn.Parameter(torch.randn(width, expansion) * 0.125)
        self.down = nn.Parameter(torch.randn(expansion, width) * 0.125)
