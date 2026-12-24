"""The dense two-layer Cora example from renH2/GCN-GateGCN-model.

Only the two original model declarations execute. We reproduce utils_load.py's
split and feature preparation here, so plotting and the training script remain
outside the benchmark. Both sides use the author's dense adjacency layout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from proofline.source import compile_files

from .chains import project
from .fixtures import download

ROOT: Path = Path("build/community/assets/cora")
REV: str = "146a77010f75d4921c12dc3f601d070e3299af40"
FILES: dict[str, str] = {
    "GNN_model.py": "bffdd31097521b67dc0c969087dda292ac34bd099743a99f382590df016190b2",
    "cora.content": "b8ebed0fd45e53995abafd1b70cf6a9fcc8f86abc5826d69b97fe6ca46e9c8ee",
    "cora.cites": "ec1a372391b7f0f60a6aff0084e8abd8f19f0faa7e1f2441a41c492042d5945e",
    "utils_load.py": "08231405cd09fe79f0d55f6c12697b28911065cc52afc33d6e0abf4a05db0ae4",
}


def fetch(root: Path = ROOT) -> None:
    for name, digest in FILES.items():
        url: str = (
            f"https://raw.githubusercontent.com/renH2/GCN-GateGCN-model/{REV}/{name}"
        )
        download(root / name, url, digest)


def load(
    device: str | torch.device = "cpu", seed: int = 42, root: Path = ROOT
) -> tuple[nn.Module, Tensor, Tensor, Tensor, Tensor, Tensor]:
    fetch(root)
    source: Path = root / "GNN_model.py"
    doc: dict[str, Any] = compile_files([source], stage="extract")
    classes: dict[str, str] = {c["name"]: c["source"] for c in doc["classes"]}
    ns: dict[str, Any] = {"torch": torch, "nn": nn, "init": nn.init}
    code: str = classes["GCN_Layer"] + "\n" + classes["GCN_Module"]
    exec(compile(code, str(source), "exec"), ns)  # noqa: S102 - two pinned upstream class declarations

    # The upstream loader uses first-seen node and label IDs, reciprocal
    # row sums in float64, and an undirected binary citation adjacency.
    rows: list[list[str]] = [
        line.split() for line in (root / "cora.content").read_text().splitlines()
    ]
    n: int = len(rows)
    ids: dict[str, int] = {row[0]: i for i, row in enumerate(rows)}
    labels: dict[str, int] = {}
    y: Tensor = torch.tensor(
        [labels.setdefault(row[-1], len(labels)) for row in rows],
        dtype=torch.long,
        device=device,
    )
    features: np.ndarray = np.asarray([row[1:-1] for row in rows], dtype=np.float64)
    x: Tensor = torch.from_numpy(features / features.sum(1, keepdims=True)).to(
        device=device, dtype=torch.float32
    )
    adj: Tensor = torch.zeros(n, n, dtype=torch.float32)
    for line in (root / "cora.cites").read_text().splitlines():
        a, b = [ids[key] for key in line.split()]
        adj[a, b] = adj[b, a] = 1.0
    adj.diagonal()[adj.sum(1) == 0] = 1.0

    # Preserve the two gaps in dataset_split's slices and its NumPy
    # RandomState sequence; default_rng would produce another partition.
    permutation: np.ndarray = np.random.RandomState(seed).permutation(n)
    first: int = int(n / 10 * 6)
    last: int = int(n / 10 * 9)

    def mask(indices: np.ndarray) -> Tensor:
        values: np.ndarray = np.zeros(n, dtype=bool)
        values[indices] = True
        return torch.from_numpy(values).to(device)

    torch.manual_seed(seed)
    # The constructor creates torch.eye on CPU. A_hat is an unregistered
    # tensor, so nn.Module.to alone would leave it on the host.
    model: nn.Module = ns["GCN_Module"](adj, x.shape[1], 16, len(labels)).to(device)
    for layer in (model.conv1, model.conv2):
        layer.A_hat = layer.A_hat.to(device)
    return (
        model,
        x,
        y,
        mask(permutation[:first]),
        mask(permutation[first + 1 : last]),
        mask(permutation[last + 1 :]),
    )


def train(
    model: nn.Module, x: Tensor, y: Tensor, tr: Tensor, epochs: int = 200
) -> None:
    """Train the original forward with the author's Adam and cross-entropy settings."""
    opt: torch.optim.Adam = torch.optim.Adam(
        model.parameters(), lr=0.1, weight_decay=5e-4
    )
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss: Tensor = nn.functional.cross_entropy(model(x)[tr], y[tr])
        loss.backward()
        opt.step()
    model.eval()


def optimize(
    model: nn.Module,
    x: Tensor,
    root: Path = ROOT,
    ir: Path = Path("build/community/ir"),
) -> nn.Module:
    """Retain the original GCN_Module.forward, sharing both learned weights by identity."""
    # A_hat is constructed by the module, so it is absent from state_dict().
    return project(
        model,
        [root / "GNN_model.py"],
        ("A_hat", "W"),
        {
            slot: (
                ir / f"cora-{name}",
                {"input": [x.shape[0], getattr(model, slot).W.shape[0]]},
            )
            for name, slot in (("first", "conv1"), ("second", "conv2"))
        },
        torch.mm,
    )
