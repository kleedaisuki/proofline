"""A standalone tensor helper, compilable as a library."""

import torch


def project(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x @ weight
