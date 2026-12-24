"""biondiLeo/kd-lora-mnist: three unmerged rank-eight adapters on MNIST."""

from __future__ import annotations

import gzip
import json
import math
from copy import copy, deepcopy
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from proofline.source import compile_files

from .chains import project
from .fixtures import download

ROOT: Path = Path("build/community/assets/mnist")
REV: str = "6e0deaa7fcea040404783c37d1c62e2c4041c9a2"
FILES: dict[str, str] = {
    "src/lora.py": "10a5b218d87c02e46f2767b33b6ed6319facc15b6a7b29da232f34a08335c024",
    "src/models.py": "8216dc5d9d69f7177e1fdeccc05837b420ae2ef4e4800936fe1eba310eb9217c",
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
SLOTS: tuple[str, ...] = ("fc1", "fc2", "fc3")


def fetch(root: Path = ROOT) -> None:
    for name, digest in FILES.items():
        base: str = (
            f"https://raw.githubusercontent.com/biondiLeo/kd-lora-mnist/{REV}"
            if name.startswith("src/")
            else "https://ossci-datasets.s3.amazonaws.com/mnist"
        )
        download(root / name, f"{base}/{name}", digest)


def _split(root: Path, name: str) -> tuple[Tensor, Tensor]:
    def read(suffix: str, offset: int) -> Tensor:
        with gzip.open(root / f"{name}-{suffix}.gz", "rb") as stream:
            return torch.frombuffer(
                bytearray(stream.read()), dtype=torch.uint8, offset=offset
            )

    x: Tensor = read("images-idx3-ubyte", 16).view(-1, 1, 28, 28).float()
    # The upstream src/data.py uses ToTensor followed by Normalize.
    return x.div_(255).sub_(0.1307).div_(0.3081), read("labels-idx1-ubyte", 8).long()


def _train(model: nn.Module, x: Tensor, y: Tensor, root: Path) -> None:
    """Follow scripts/train_lora.py defaults, including its best test-accuracy selection."""
    train: DataLoader = DataLoader(
        TensorDataset(*_split(root, "train")), batch_size=128, shuffle=True
    )
    test: DataLoader = DataLoader(TensorDataset(x, y), batch_size=128)
    optimizer: torch.optim.AdamW = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0
    )
    correct: list[int] = []
    best: int = 0
    for epoch in range(10):
        model.train()
        for images, labels in train:
            loss: Tensor = nn.functional.cross_entropy(model(images), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            correct.append(
                sum(
                    (model(images).argmax(1) == labels).sum().item()
                    for images, labels in test
                )
            )
        if correct[epoch] > best:
            best = correct[epoch]
            # Save the frozen base too: replay must not rely on the current RNG.
            torch.save(model.state_dict(), root / "best.pt")
    record: dict[str, Any] = {
        "source": f"https://github.com/biondiLeo/kd-lora-mnist/blob/{REV}/scripts/train_lora.py",
        "torch": str(torch.__version__),
        "device": "cpu",
        "seed": 42,
        "batch": 128,
        "optimizer": "AdamW",
        "lr": 1e-3,
        "weight_decay": 0.0,
        "rank": 8,
        "alpha": 1.0,
        "dropout": 0.1,
        "from_baseline": False,
        "test_size": len(y),
        "correct_by_epoch": correct,
        "selected_epoch": correct.index(best) + 1,
    }
    (root / "training.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def _sources(root: Path) -> list[Path]:
    return [root / "src/lora.py", root / "src/models.py"]


def load(root: Path = ROOT) -> tuple[nn.Module, Tensor, Tensor]:
    """Reuse a locally trained checkpoint or train the original complete MLP on 60k digits."""
    fetch(root)
    doc: dict[str, Any] = compile_files(_sources(root), stage="extract")
    classes: dict[str, str] = {c["name"]: c["source"] for c in doc["classes"]}
    ns: dict[str, Any] = {"torch": torch, "nn": nn, "math": math, "F": nn.functional}
    for path, name in zip(
        _sources(root), ("LinearLoRA", "MNIST_MLP_LoRA"), strict=True
    ):
        exec(compile(classes[name], str(path), "exec"), ns)  # noqa: S102 - pinned upstream classes
    x, y = _split(root, "t10k")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model: nn.Module = ns["MNIST_MLP_LoRA"]()
        if not (root / "best.pt").is_file() or not (root / "training.json").is_file():
            _train(model, x, y, root)
    model.load_state_dict(
        torch.load(root / "best.pt", map_location="cpu", weights_only=True)
    )
    return model.eval(), x, y


def optimize(
    model: nn.Module,
    example: Tensor,
    root: Path = ROOT,
    ir: Path = Path("build/community/ir"),
) -> nn.Module:
    """Bind the physical adapter shapes and replay the C++ optimizer's decisions."""
    batch: int = example.shape[0]
    return project(
        model,
        _sources(root),
        ("lora_A", "lora_B"),
        {
            slot: (
                ir / f"mnist-b{batch}-{slot}",
                {"x": [batch, getattr(model, slot).base.in_features]},
            )
            for slot in SLOTS
        },
    )


@torch.no_grad()
def merged(model: nn.Module) -> nn.Module:
    """Separate fixed-adapter baseline: pay one merge per deployment, not per input."""
    candidate: nn.Module = copy(model)
    candidate._modules = model._modules.copy()
    for slot in SLOTS:
        layer: nn.Module = getattr(model, slot)
        linear: nn.Linear = deepcopy(layer.base)
        linear.weight.add_((layer.lora_B @ layer.lora_A) * layer.scaling)
        setattr(candidate, slot, linear)
    return candidate.eval()
