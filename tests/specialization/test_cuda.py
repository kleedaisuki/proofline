"""Generate individual CUDA kernels on any host; exercise NVRTC and actual launches where available."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from proofline._native import emission
from proofline.compiler.specialization.contract import Instruction, Kernel

_CASES: tuple[Kernel, ...] = (
    Kernel(
        "pointwise",
        ("x", "y"),
        (
            Instruction("constant", literal=1.0),
            Instruction("add", (0, 2)),
            Instruction("relu", (3,)),
            Instruction("mul", (4, 1)),
        ),
    ),
    Kernel(
        "pointwise",
        ("x", "y"),
        (
            Instruction("lt", (0, 1)),
            Instruction("neg", (0,)),
            Instruction("where", (2, 3, 1)),
        ),
    ),
    Kernel("softmax", ("x",), ()),
    Kernel(
        "rmsnorm",
        ("x", "y", "w"),
        (Instruction("add", (0, 1)),),
        epsilon=1e-5,
        bias=True,
    ),
    Kernel(
        "gemm",
        ("x", "b", "c"),
        (Instruction("relu", (0,)),),
        transpose_b=True,
        bias=True,
    ),
    Kernel("gemm", ("x", "b"), ()),
)


def _artifact() -> dict[str, Any]:
    source: str = emission.kernel_preamble(emission.Backend.CUDA) + "".join(
        emission.emit_launcher(kernel.native(), emission.Backend.CUDA, f"k{i}")
        for i, kernel in enumerate(_CASES)
    )
    ns: dict[str, Any] = {}
    exec(compile(source, "kernels.py", "exec"), ns)  # noqa: S102 - the exported artifact is the test subject.
    return ns


def test_standalone_launcher_shapes() -> None:
    ns: dict[str, Any] = _artifact()
    ns["_cuda_run"] = lambda *args, **kwargs: (args[2:], kwargs)
    x: torch.Tensor = torch.randn(19, 127)
    y: torch.Tensor = torch.randn_like(x)
    w: torch.Tensor = torch.randn(127)
    assert ns["_launch_k0"]((x, y), 256, 4) == (((19, 127), (2413,), 10, 256), {})
    assert ns["_launch_k3"]((x, y, w), 128, 4) == (
        ((19, 127), (127,), 19, 128),
        {"shared_bytes": 508},
    )
    b: torch.Tensor = torch.randn(33, 127)
    c: torch.Tensor = torch.randn(33)
    for i, a in [(4, (x, b, c)), (5, (x, b.T.contiguous()))]:
        assert ns[f"_launch_k{i}"](a, 16, 4) == (
            ((19, 33), (19, 33, 127), 6, 128),
            {"tile": 16},
        )


def test_dispatch_requires_a_successful_architecture_query() -> None:
    # A failed NVRTC call can leave a stale or unset output parameter.
    ns: dict[str, Any] = _artifact()
    runtime: SimpleNamespace = SimpleNamespace(nvrtcGetSupportedArchs=lambda: (1, [90]))
    ns["import_module"] = lambda name: runtime
    assert not ns["_available"]("cuda", 90)
    runtime.nvrtcGetSupportedArchs = lambda: (1, None)
    assert not ns["_available"]("cuda", 80)
    runtime.nvrtcGetSupportedArchs = lambda: (0, [89])
    assert ns["_available"]("cuda", 89)
    assert not ns["_available"]("cuda", 70)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_nvrtc_compilation(dtype: torch.dtype) -> None:
    nvrtc: Any = pytest.importorskip("cuda.bindings.nvrtc")
    try:
        nvrtc.nvrtcVersion()
    except (ImportError, RuntimeError, OSError) as exc:
        pytest.skip(str(exc))
    ns: dict[str, Any] = _artifact()
    for i, kernel in enumerate(_CASES):
        for tile in (16, 32) if kernel.family == "gemm" else (0,):
            image: bytearray = ns["_cuda_image"](ns[f"_cuda_k{i}"], 80, dtype, tile)
            assert image.startswith(b"\x7fELF")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_launch_on_user_stream() -> None:
    pytest.importorskip("cuda.bindings.driver")
    ns: dict[str, Any] = _artifact()
    stream: torch.cuda.Stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x: torch.Tensor = torch.randn(19, 127, device="cuda")
        y: torch.Tensor = torch.randn_like(x)
        w: torch.Tensor = torch.randn(127, device="cuda")
        b: torch.Tensor = torch.randn(33, 127, device="cuda")
        c: torch.Tensor = torch.randn(33, device="cuda")
        r: torch.Tensor = x + y
        references: list[torch.Tensor] = [
            (x + 1).relu() * y,
            torch.where(x < y, -x, y),
            x.softmax(-1),
            r * torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-5) * w,
            (x @ b.T + c).relu(),
            x @ b.T,
        ]
        for i, args in enumerate(
            [(x, y), (x, y), (x,), (x, y, w), (x, b, c), (x, b.T.contiguous())]
        ):
            actual: torch.Tensor = ns[f"_launch_k{i}"](args, 16 if i >= 4 else 128, 4)
            torch.testing.assert_close(actual, references[i], atol=2e-5, rtol=2e-5)
    stream.synchronize()
