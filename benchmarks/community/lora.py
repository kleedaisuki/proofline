"""Expose the same frozen MNIST adapter through two algebraically equivalent spellings."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from typing import Any

import torch
from torch import Tensor, nn

from proofline.discovery.egraph import discover_egraph_from_expr
from proofline.discovery.fx import discover_fx_rewrites

from . import mnist, run


class _Branches(nn.Module):
    """Keep A, B and the biased base separate. Discovery owns the actual merge."""

    def __init__(self, layer: nn.Module) -> None:
        super().__init__()
        self.base: nn.Linear = layer.base
        self.a: nn.Linear = nn.Linear(layer.base.in_features, layer.rank, bias=False)
        self.b: nn.Linear = nn.Linear(layer.rank, layer.base.out_features, bias=False)
        self.a.weight = nn.Parameter(layer.lora_A.detach(), requires_grad=False)
        self.b.weight = nn.Parameter(
            layer.lora_B.detach() * layer.scaling, requires_grad=False
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + self.b(self.a(x))


def _expressions(layer: nn.Module, batch: int) -> dict[str, str]:
    # Separate diagnostic: use the same analytic extraction profile across
    # equivalent fc1 expressions. The common trailing bias is factored out.
    tensors: dict[str, dict[str, Any]] = {
        "X": {"shape": [batch, layer.base.in_features], "const": False},
        "W": {"shape": list(layer.base.weight.shape), "const": True},
        "A": {"shape": list(layer.lora_A.shape), "const": True},
        "B": {"shape": list(layer.lora_B.shape), "const": True},
        "s": {"shape": [1], "const": True},
    }
    return {
        expr: discover_egraph_from_expr(
            expr,
            tensors,
            gpu="h100",
            eval_mode=True,
            verify_numeric=False,
            dtype="fp32",
        )["discovered"]["expression"]
        for expr in (
            "(X @ W.T) + (s * (((B @ A) @ X.T).T))",
            "(X @ W.T) + (s * (X.T.T @ (B @ A).T))",
            "(X @ W.T) + (s * (X @ (B @ A).T))",
        )
    }


def cases() -> Iterator[run.Case]:
    model, x, _ = mnist.load()
    normalized: nn.Module = deepcopy(model)
    for slot in mnist.SLOTS:
        setattr(normalized, slot, _Branches(getattr(normalized, slot)))
    normalized.eval()
    for batch in (1, 128):
        details: dict[str, Any] = {"expressions": _expressions(model.fc1, batch)}
        choices: list[nn.Module] = []
        with torch.no_grad():
            expected: Tensor = model(x)
            for name, network in (("upstream", model), ("linear_form", normalized)):
                # The profile affects discovery only. Both chosen graphs are
                # executed on the local CUDA device by the paired driver.
                selected, report = discover_fx_rewrites(
                    network, x[:batch], gpu="h100", dtype="fp32", verify_numeric=True
                )
                actual: Tensor = (
                    torch.cat([selected(b) for b in x.split(batch)])
                    if batch == 128
                    else selected(x)
                )
                details[name] = {
                    "counts": report["counts"],
                    "promoted": report["promoted"],
                    "matches": int((actual.argmax(1) == expected.argmax(1)).sum()),
                    "max_abs": (actual - expected).abs().max().item(),
                    "code": selected.code,
                }
                choices.append(selected.cuda())
        batches: list[Tensor] = [
            b.cuda() for b in (x[::79] if batch == 1 else x[:9984]).split(batch)
        ]
        yield run.Case(
            f"mnist-spelling-b{batch}",
            choices[0],
            choices[1],
            batches,
            "discovery on upstream → same discovery on scaled linear branches",
            details,
        )
