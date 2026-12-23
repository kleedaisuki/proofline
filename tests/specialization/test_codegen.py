"""Planner and source emitter agree on the selected launch, independent of text reports."""

from __future__ import annotations

from typing import Any

import pytest

from proofline._native.codegen import FxGemmLaunch
from proofline.compiler.lowering.gemm import _choose_gemm_tile
from proofline.hardware.devices import GPU, GPU_PRESETS
from proofline.scheduling.schedule_solver import solve_gemm_schedule


@pytest.mark.parametrize("shape", [(1, 16, 128), (123, 789, 57), (4096, 4096, 128)])
def test_fx_gemm_respects_native_ranking_and_fp8_scale_boundary(
    shape: tuple[int, int, int],
) -> None:
    m: int
    n: int
    k: int
    m, n, k = shape
    device: GPU = GPU_PRESETS["h100"]
    best: dict[str, Any] = solve_gemm_schedule(
        m, n, k, batch=1, dtype="bf16", device=device
    )["best_schedule"]
    launch: FxGemmLaunch = _choose_gemm_tile(m, n, k, "bf16", device, False)
    assert (launch.m, launch.n, launch.k) == tuple(
        max(16, best[field]) for field in ("BLOCK_M", "BLOCK_N", "BLOCK_K")
    )
    fp8: FxGemmLaunch = _choose_gemm_tile(m, n, k, "bf16", device, True)
    assert fp8.n == min(128, max(16, 1 << (n - 1).bit_length()))
    assert (fp8.m, fp8.k) == (launch.m, launch.k)


def test_exact_fp16_portfolio_respects_literal_rounding() -> None:
    from proofline._native.engine import Compilation
    from proofline.compiler.specialization.contract import Instruction, Kernel, Site
    from proofline.compiler.specialization.planning import compile_sites

    def expression(value: float, line: int) -> Site:
        program: tuple[Instruction, ...] = (
            Instruction("constant", literal=value),
            Instruction("add", (0, 1)),
            Instruction("relu", (2,)),
        )
        return Site(Kernel("pointwise", ("x",), program), 0, 1, line, 1, "x")

    rounded: Site = expression(0.1, 4)
    exact: Site = expression(0.125, 6)
    result: Compilation = compile_sites(
        [rounded, exact],
        (1, 128),
        target=GPU_PRESETS["h100"],
        backend="cuda",
        dtype="fp16",
        semantics="exact",
        mode="hybrid",
        dynamic=True,
        profile=None,
    )
    assert f"dispatch_{exact.symbol}" in result.source
    assert f"dispatch_{rounded.symbol}" not in result.source
    assert result.decisions[1].variants
    assert not result.decisions[0].variants
    assert "representable" in result.decisions[0].reason
