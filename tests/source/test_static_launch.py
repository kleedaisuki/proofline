"""A static Triton site binds the driver once while its operands stay live."""

from __future__ import annotations

import os
import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files


def test_direct_norm_reuses_grid_with_live_scale_and_epsilon(tmp_path: Path) -> None:
    torch: Any = pytest.importorskip("torch")
    if (
        not torch.cuda.is_available()
        or torch.version.hip
        or os.getenv("TRITON_INTERPRET") == "1"
    ):
        pytest.skip("direct NVIDIA GPU launch required")
    pytest.importorskip("triton", minversion="3.3")
    source: Path = tmp_path / "source"
    source.mkdir()
    (source / "model.py").write_text(
        """import torch
class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(37))
        self.eps = 0

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight
""",
        encoding="utf-8",
    )
    target: Path = tmp_path / "export"
    plan: dict[str, Any] = compile_files(
        source,
        project_root=source,
        stage="optimize",
        entry="Layer",
        inputs={"x": [5, 37]},
        backend="triton",
        dispatch="static",
        cuda_graphs=False,
        inference=True,
        semantics="algebraic",
        emit_source=target,
    )["deployment"]
    module: dict[str, Any] = runpy.run_path(str(target / "model.py"))
    layer: Any = module["Layer"]().cuda().eval()
    (region,) = plan["device_regions"]
    (kernel,) = region["kernels"]
    runtime: Any = module["_proofline_gpu"]
    entry: Any = getattr(runtime, "_kernel_" + kernel)
    calls: list[int] = []

    def cold(x: Any, *args: Any, **kwargs: Any) -> None:
        calls.append(x.shape[0])

    entry.add_pre_run_hook(cold)
    saved: list[tuple[Any, Any]] = []
    with torch.inference_mode():
        # A contiguous, offset view has the same shape and a different
        # Triton pointer specialization. The next aligned call hits again.
        for rows, shift, eps in [
            (5, 0, 0),
            (5, 0, 0.125),
            (1, 0, 0.1),
            (5, 1, 0.25),
            (5, 0, 0.4),
        ]:
            x: Any = torch.randn(rows * 37 + shift, device="cuda")[shift:].view(
                rows, 37
            )
            layer.weight = torch.nn.Parameter(torch.randn(37, device="cuda"))
            layer.eps = eps
            expected: Any = (
                x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * layer.weight
            )
            saved.append((layer(x), expected))
        for actual, expected in saved:
            torch.testing.assert_close(actual, expected)
    assert calls == [5, 1, 5]
