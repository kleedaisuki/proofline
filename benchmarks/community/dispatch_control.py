"""A clearly separated, one-parameter control for the archived packed FFN."""

from __future__ import annotations

import difflib
import hashlib
from pathlib import Path


def stage_control(archive: Path, destination: Path) -> Path:
    """Preserve old dispatch, math, packing and counters; change the pipeline depth only."""
    destination.mkdir(parents=True, exist_ok=True)
    (source,) = archive.glob("_proofline_gpu_*.py")
    text: str = source.read_text(encoding="utf-8")
    selector: str = "(*args, out, m, n, k, BLOCK=block, num_warps=warps,"
    if text.count(selector) != 1:
        raise ValueError(f"{source}: expected the archived single packed GEMM")
    adjusted: str = text.replace(selector, selector + " num_stages=1,")
    (destination / "model.py").write_bytes((archive / "model.py").read_bytes())
    (destination / source.name).write_text(adjusted, encoding="utf-8")
    proof: str = "".join(
        difflib.unified_diff(
            text.splitlines(keepends=True),
            adjusted.splitlines(keepends=True),
            fromfile=f"a/{source.name}",
            tofile=f"b/{source.name}",
        )
    )
    (destination / "stage-only.patch").write_text(proof, encoding="utf-8")
    return destination


def fingerprint(folder: Path) -> dict[str, str]:
    return {
        str(file.relative_to(folder)): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted(folder.rglob("*.py"))
    }


if __name__ == "__main__":
    print(
        stage_control(
            Path("build/dispatch-demo/previous/stories/optimized"),
            Path("build/dispatch-bench/controls/stories-legacy-1stage"),
        )
    )
