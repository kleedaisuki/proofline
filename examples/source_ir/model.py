"""The two products live on opposite sides of a Python call."""

import torch

from .layers import ProjectionBase as Base
from .ops import project


class Projection(Base):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return project(x, self.up) @ self.down
