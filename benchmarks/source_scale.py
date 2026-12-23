"""Time a complete static source query on a chain of distinct projection blocks."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from proofline import _native
from proofline.source import compile_files

_BLOCK: str = """class Block{index}(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(16, 8, bias=False)
        self.k=nn.Linear(16, 8, bias=False)
    def forward(self, x):
        return torch.cat([self.q(x),self.k(x)],dim=-1)
"""


def project(layers: int) -> str:
    # Each call consumes the previous result. A repeated class would hide
    # the cost of propagating facts across distinct function definitions.
    return (
        "import torch\nfrom torch import nn\n"
        + "".join(_BLOCK.format(index=i) for i in range(layers))
        + "class Net(nn.Module):\n    def __init__(self):\n        super().__init__()\n"
        + "".join(f"        self.b{i}=Block{i}()\n" for i in range(layers))
        + "    def forward(self, x):\n"
        + "".join(f"        x=self.b{i}(x)\n" for i in range(layers))
        + "        return x\n"
    )


def measure(root: Path, layers: int, mode: str, repeats: int) -> dict[str, Any]:
    (root / "model.py").write_text(project(layers), encoding="utf-8")

    def run() -> dict[str, Any]:
        return compile_files(
            root,
            stage="optimize",
            entry="Net",
            inputs={"x": [2048, 16]},
            frozen=True,
            semantics="algebraic",
            backend="torch",
            profile={"launch_us": 3.0, "peak_flops": 20e12, "bandwidth": 600e9},
            objective="memory" if mode == "memory" else "latency",
            memory_budget="156KiB" if mode == "budget" else None,
        )

    run()
    elapsed: list[float] = []
    report: dict[str, Any] = {}
    for _ in range(repeats):
        report.clear()
        gc.collect()
        start: int = time.perf_counter_ns()
        report = run()
        elapsed.append((time.perf_counter_ns() - start) * 1e-6)
    deployment: dict[str, Any] = report["deployment"]
    return {
        "layers": layers,
        "mode": mode,
        "milliseconds": elapsed,
        "median_ms": statistics.median(elapsed),
        "selected": sum(
            row["selected"] != "original" for row in deployment["decisions"]
        ),
        "storage": deployment["memory"],
        "document_sha256": hashlib.sha256(
            json.dumps(report, sort_keys=True).encode()
        ).hexdigest(),
    }


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", nargs="+", type=int, default=[16, 64, 128, 256])
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=("latency", "memory", "budget"),
        default=["latency"],
    )
    parser.add_argument("--repeats", type=int, default=3)
    args: argparse.Namespace = parser.parse_args()
    if min(args.layers) < 1 or args.repeats < 1:
        parser.error("Use positive layer and sample counts")
    scratch: Path = Path(".temp")
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        results: list[dict[str, Any]] = [
            measure(Path(directory), depth, mode, args.repeats)
            for depth in args.layers
            for mode in args.mode
        ]
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "native_sha256": hashlib.sha256(
                    Path(_native.__file__).read_bytes()
                ).hexdigest(),
                "queries": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
