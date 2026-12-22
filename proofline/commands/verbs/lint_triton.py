"""Proofline lint-triton command support."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from typing import TYPE_CHECKING, Any

from proofline.commands.application import _parse_single_gpu_spec
from proofline.commands.options import CommandParser
from proofline.evidence.triton_launch import parse_blocks, parse_grid

if TYPE_CHECKING:
    from proofline.hardware.devices import GPU


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p: CommandParser = CommandParser(
        section="lint_triton",
        prog="proofline lint-triton",
        description="Static pre-GPU audit for a @triton.jit kernel.",
    )
    p.add_argument("target", help="'file.py:kernel_fn' or 'module:kernel_fn'")
    p.add_argument("--grid", setting="grid", help="Comma-separated launch grid dims, e.g. '256' or '16,16'")
    p.add_argument(
        "--block", setting="block", help="Comma-separated BLOCK overrides, e.g. 'BLOCK_M=128,BLOCK_N=128,BLOCK_K=32'"
    )
    p.add_argument("--gpu", setting="gpu")
    p.add_argument("--dtype", setting="dtype")
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def _cmd_lint_triton(argv: list[str]) -> None:
    a: argparse.Namespace = _parse_args(argv)
    from proofline.cli import load_target
    from proofline.evidence.triton_lint import lint_triton_kernel

    gpu: GPU = _parse_single_gpu_spec(a.gpu, command="proofline lint-triton")
    grid_t: tuple[int, ...] = parse_grid(a.grid)
    blocks: dict[str, int] = parse_blocks(a.block)
    with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
        fn: Any = load_target(a.target)
        rep: dict[str, Any] = lint_triton_kernel(fn, grid=grid_t, block_sizes=blocks, dtype=a.dtype, gpu=gpu)
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        return
    print(
        f"[Triton Lint] {rep['kernel']} on {rep['device']} ({rep['dtype']}): "
        f"grid={rep['n_programs']} ({rep['waves']} waves, fill={rep['wave_efficiency'] * 100:.1f}%) | "
        f"SMEM={rep['est_smem_kb']:.1f}/{rep['smem_limit_kb']:.0f} KB | "
        f"AI={rep['arithmetic_intensity']:.1f} vs ridge={rep['device_ridge_ai']:.1f} | "
        f"floor={rep['T_floor_us']:.2f} us ({rep['binding']})"
    )
    for w in rep["warnings"]:
        print(f"  [{w['severity'].upper()} {w['code']}] {w['message']}")
