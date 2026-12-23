"""Execute generated standalone kernels with CPU Triton and compile them for SM80."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from proofline._native import emission
from proofline.compiler.specialization.contract import Instruction as Op
from proofline.compiler.specialization.contract import Kernel

_PROGRAMS: dict[str, Kernel] = {
    "pointwise": Kernel(
        "pointwise",
        ("x",),
        (
            Op("constant", literal=1.0),
            Op("add", (0, 1)),
            Op("relu", (2,)),
            Op("mul", (0, 3)),
        ),
    ),
    "tanh": Kernel("pointwise", ("x",), (Op("tanh", (0,)), Op("add", (1, 0)))),
    "select": Kernel(
        "pointwise",
        ("x", "y"),
        (Op("gt", (0, 1)), Op("square", (0,)), Op("sin", (1,)), Op("where", (2, 3, 4))),
    ),
    "rms": Kernel(
        "rmsnorm",
        ("x", "y", "w"),
        (Op("add", (0, 1)),),
        epsilon=1e-6,
        bias=True,
    ),
    "max": Kernel("softmax", ("x",), (Op("sigmoid", (0,)),)),
    "mm": Kernel("gemm", ("x", "w"), ()),
    "linear": Kernel(
        "gemm",
        ("x", "w", "b"),
        (Op("relu", (0,)),),
        transpose_b=True,
        bias=True,
    ),
}


def _source() -> str:
    return "import torch\n" + "\n".join(
        emission.emit_launcher(kernel.native(), emission.Backend.TRITON, key)
        for key, kernel in _PROGRAMS.items()
    )


def test_generated_kernels_are_importable_without_triton(tmp_path: Path) -> None:
    script: Path = tmp_path / "regions.py"
    script.write_text(
        "import torch, sys\nsys.modules['triton'] = None\n"
        + _source()
        + "\nassert triton is None and callable(_launch_pointwise)\n",
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(script)], check=True)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_triton_masks_and_epilogues(tmp_path: Path, device: str) -> None:
    import torch

    if device == "cuda" and (
        not torch.cuda.is_available() or torch.version.hip is not None
    ):
        pytest.skip("CUDA hardware required for direct Triton launches")
    pytest.importorskip("triton", minversion="3.3")
    script: Path = tmp_path / "regions.py"
    script.write_text(
        _source()
        + f"\ntorch.set_default_device({device!r})\n"
        + """
torch.manual_seed(7)
x: torch.Tensor = torch.randn(19,31)
y: torch.Tensor = torch.randn_like(x)
w: torch.Tensor = torch.randn(31)
a: torch.Tensor = torch.randn(31,17)
b: torch.Tensor = torch.randn(17)
u: torch.Tensor = torch.cat((x.flatten(), torch.tensor([0.,-0.,1e-12,-1e-12,0.24999,0.25,-0.25,100.,-100.,float("nan"),float("inf"),-float("inf")])))
torch.testing.assert_close(_launch_tanh((u,),64,4), u.tanh() + u, equal_nan=True)
torch.testing.assert_close(_launch_pointwise((x,),64,4), x * torch.relu(x + 1.0))
torch.testing.assert_close(_launch_select((x,y),64,4), torch.where(x>y,x.square(),y.sin()))
torch.testing.assert_close(_launch_max((x,),32,4), torch.softmax(torch.sigmoid(x), dim=-1))
r: torch.Tensor = x + y
expected: torch.Tensor = r * torch.rsqrt(r.square().mean(dim=-1, keepdim=True) + 1e-6) * w
torch.testing.assert_close(_launch_rms((x,y,w),32,4), expected)
torch.testing.assert_close(_launch_mm((x,a),16,2), x @ a)
torch.testing.assert_close(_launch_linear((x,a.T.contiguous(),b),16,2), torch.relu(x @ a + b))
""",
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, str(script)],
        check=True,
        env={**os.environ, "TRITON_INTERPRET": "1" if device == "cpu" else "0"},
    )


def test_triton_offline_ptx(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.4")
    script: Path = tmp_path / "regions.py"
    script.write_text(
        _source()
        + """
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from proofline._native.codegen import KernelSpec, plan_kernel
from proofline.ptx_verify import parse_ptx_kernels, verify_ptx_kernel

for key, kernel in list(globals().items()):
    if not key.startswith("_kernel_"):
        continue
    for dtype in ("fp32", "bf16", "fp16"):
        signature: dict[str,str] = {
            arg: "*" + dtype if arg.startswith("x") or arg == "out" else
            {"BLOCK": "constexpr", "epsilon": "fp32"}.get(arg,"i32") for arg in kernel.arg_names
        }
        source: ASTSource = ASTSource(kernel,signature, constexprs={"BLOCK":32})
        compiled = triton.compile(source,target=GPUTarget("cuda",80,32),options={"enable_fp_fusion":False})
        assert ".entry" in compiled.asm["ptx"], key
        parsed = parse_ptx_kernels(compiled.asm["ptx"])
        assert parsed["n_kernels"] == 1 and not parsed["parse_errors"], (key, parsed["parse_errors"])
        if key in {"_kernel_mm", "_kernel_linear"}:
            spec = KernelSpec("gemm", "triton", dtype, "algebraic", [])
            tile = plan_kernel(spec, [16, 256])
            small = ASTSource(kernel, signature, constexprs={"BLOCK": tile.block})
            candidate = triton.compile(
                small, target=GPUTarget("cuda", 80, 32),
                options={"enable_fp_fusion": False, "num_warps": tile.warps},
            )
            # Use the actual K decision. A four-warp tile duplicates the
            # half-precision output fragment during layout conversion.
            report = verify_ptx_kernel(candidate.asm["ptx"])
            conflicts = [r for r in report["findings"] if r["code"] == "PTX-SMEM-RACE"]
            assert not conflicts, (key, dtype, tile.warps, conflicts)
""",
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, str(script)],
        check=True,
        env={
            **os.environ,
            "TRITON_INTERPRET": "0",
            "TRITON_CACHE_DIR": str(tmp_path / "cache"),
        },
    )
