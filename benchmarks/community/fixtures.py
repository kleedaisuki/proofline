"""Pinned upstream CPU models and representative inputs for the community benchmark."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.request import urlopen

import sentencepiece as spm
import torch
from PIL import Image
from torch import Tensor, nn

_MANIFEST: dict[str, Any] = json.loads(
    Path(__file__).with_name("assets.json").read_text(encoding="utf-8")
)
MODELS: dict[str, dict[str, Any]] = _MANIFEST["models"]
IMAGES: list[dict[str, Any]] = _MANIFEST["images"]


def download(path: Path, url: str, expected: str) -> None:
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return
    with urlopen(url, timeout=60) as response:
        data: bytes = response.read()
    digest: str = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise ValueError(f"{url}: expected SHA-256 {expected}, received {digest}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def prepare(root: Path, keys: Collection[str] = tuple(MODELS)) -> None:
    """Download only the selected models and their inputs, or reuse the local cache."""

    def fetch(asset: dict[str, Any]) -> None:
        download(root / asset["path"], asset["url"], asset["sha256"])

    assets: list[dict[str, Any]] = [
        model[field]
        for key, model in MODELS.items()
        if key in keys
        for field in ("source", "weights", "tokenizer")
        if field in model
    ]
    photos: bool = bool({"v2", "v3", "espcn"}.intersection(keys))
    for image in IMAGES:
        wanted: bool = photos if image["label"] is None else "resnet" in keys
        if wanted:
            assets.append(image)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, assets))


def source(root: Path, key: str) -> Path:
    return root / MODELS[key]["source"]["path"]


def load(root: Path, key: str) -> nn.Module:
    """Instantiate a fresh upstream model with its published state dict."""
    name: str = f"_community_{key}"
    path: Path = source(root, key)
    spec: Any = importlib.util.spec_from_file_location(name, path)
    module: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    state: dict[str, Any] = torch.load(
        root / MODELS[key]["weights"]["path"], map_location="cpu", weights_only=True
    )
    model: nn.Module
    if key == "stories":
        model = module.Transformer(module.ModelArgs(**state["model_args"]))
        state = {k.removeprefix("_orig_mod."): v for k, v in state["model"].items()}
    elif key == "v2":
        model = module.mobilenet_v2(False)
    elif key == "v3":
        model = module.mobilenetv3_small()
    elif key == "resnet":
        model = module.cifar10_resnet20()
    else:
        model = module.ESPCN(3)
    model.load_state_dict(state)
    return model.eval()


def _image(path: Path, key: str) -> Tensor:
    with Image.open(path) as src:
        image: Image.Image = src.convert("RGB")
    if key == "espcn":
        image = image.resize((480, 480), Image.Resampling.BICUBIC).resize(
            (160, 160), Image.Resampling.BICUBIC
        )
    elif key != "resnet":
        w, h = image.size
        image = image.resize(
            (w * 256 // min(w, h), h * 256 // min(w, h)), Image.Resampling.BILINEAR
        )
        x: int = round((image.width - 224) / 2)
        y: int = round((image.height - 224) / 2)
        image = image.crop((x, y, x + 224, y + 224))
    rgb: Tensor = (
        torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        .reshape(image.height, image.width, 3)
        .permute(2, 0, 1)
        .float()
    )
    if key == "espcn":
        # Match convert_rgb_to_y from ESPCN-pytorch/utils.py on byte-scale RGB.
        luma: Tensor = 16 + (64.738 * rgb[0] + 129.057 * rgb[1] + 25.064 * rgb[2]) / 256
        return luma.unsqueeze(0) / 255
    mean: Tensor = torch.tensor(
        [0.4914, 0.4822, 0.4465] if key == "resnet" else [0.485, 0.456, 0.406]
    )
    std: Tensor = torch.tensor(
        [0.2023, 0.1994, 0.2010] if key == "resnet" else [0.229, 0.224, 0.225]
    )
    return (rgb / 255 - mean[:, None, None]) / std[:, None, None]


def inputs(root: Path, key: str, batch: int, sequence: int = 0) -> list[Tensor]:
    """Preserve manifest order for paired measurements, including all 40 CIFAR labels."""
    samples: Tensor
    if key == "stories":
        tokenizer: spm.SentencePieceProcessor = spm.SentencePieceProcessor(
            model_file=str(root / MODELS[key]["tokenizer"]["path"])
        )
        samples = torch.tensor(
            [
                [tokenizer.bos_id(), *tokenizer.encode(story(i))][: sequence or 512]
                for i in range(len(NAMES))
            ],
            dtype=torch.long,
        )
    else:
        samples = torch.stack(
            [
                _image(root / row["path"], key)
                for row in IMAGES
                if (row["label"] is not None) == (key == "resnet")
            ]
        )
    return list(samples.contiguous().split(batch))


# Synthetic English stories, varied deterministically and truncated after tokenization.
NAMES: tuple[str, ...] = (
    "Lily",
    "Tom",
    "Lucy",
    "Sam",
    "Jane",
    "Max",
    "Mary",
    "Ben",
    "Anna",
    "Dan",
    "Kit",
    "Sue",
    "May",
    "Alex",
    "Jack",
    "Rose",
)
PLACES: tuple[str, ...] = (
    "pond",
    "lake",
    "river",
    "park",
    "farm",
    "forest",
    "garden",
    "hill",
)
ANIMALS: tuple[str, ...] = (
    "duck",
    "frog",
    "kitten",
    "puppy",
    "bird",
    "bunny",
    "squirrel",
    "mouse",
)
COLORS: tuple[str, ...] = ("blue", "red", "yellow", "pink", "green", "purple")


def story(i: int) -> str:
    child: str = NAMES[i]
    friend: str = NAMES[(i + 5) % len(NAMES)]
    animal: str = ANIMALS[(i * 3 + i // 8) % len(ANIMALS)]
    place: str = PLACES[i % len(PLACES)]
    color: str = COLORS[i % len(COLORS)]
    return f"""Once upon a time there was a child named {child} who lived near a {place}. Every morning after breakfast, {child} would take a little {color} bag and go outside to play. One day there was a funny sound behind a tree. A tiny {animal} was sitting on a leaf. It was very cold and very wet. Its eyes were big and bright.

"Are you lost?" asked {child}. The little {animal} took one step closer. Just then a friend named {friend} came along. Together they made a soft bed with a clean towel and found a little bowl of water. They put the bed under a bush where it was warm and dry.

"I think we should find its family," said {friend}. "What a good idea!" said {child}. They looked behind the big red gate and under the old wooden bridge. They looked beside the little shop where a kind old man sold apples. Then they asked the children who were playing with a ball near the {place}. Nobody knew where the little {animal} lived. By now the sun was high in the sky and it was time to go home for lunch.

After lunch the children went back to the bush. The little {animal} was fast asleep on the towel. A soft sound came from the other side of the tree. The children were very quiet. They watched and waited. At last a big {animal} peeked out from behind the tree. It was the mother! She had been looking for her baby all morning. The baby woke up and ran to meet her. The children clapped their hands and smiled.

"I am so glad we could help," said {child}. "So am I," said {friend}. They walked all the way home together and told their parents what had happened. That night {child} had a happy dream about the little {animal} and its family."""
