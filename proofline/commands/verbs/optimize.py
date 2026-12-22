"""Proofline optimize command support."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from typing import TYPE_CHECKING, Any

from proofline.commands.application import (
    _parse_single_gpu_spec,
    _suppress_faketensor_logs,
)
from proofline.commands.options import CommandParser
from proofline.commands.targets import Target, resolve_target

if TYPE_CHECKING:
    from proofline.hardware.devices import GPU


def _parse_args(argv: list[str]) -> argparse.Namespace:
    from proofline.compiler.optimizer import VALID_DEPTHS

    p: CommandParser = CommandParser(
        section="optimize",
        prog="proofline optimize",
        description=(
            "Multi-layer zero-GPU low-level optimization planner: tensor layout/coalescing, "
            "SMEM bank-conflict swizzle, competitive tile/Split-K/Stream-K solver, counterfactual "
            "Pareto plans, optional Z3 schedule certificates, and narrowed Triton autotune configs."
        ),
    )
    p.add_argument("target", help="'file.py:Class(k=v)' or 'module:factory' for a PyTorch nn.Module")
    p.add_argument("--input", help="Input shape/spec e.g. '1,256,512' or '2,64,128,128'")
    p.add_argument("--gpu", setting="gpu", help="Target GPU preset or calibrated JSON")
    p.add_argument("--dtype", setting="dtype", help="Element dtype (bf16|fp16|fp32|fp8|tf32)")
    p.add_argument(
        "--depth", choices=VALID_DEPTHS, setting="depth", help="Analysis depth (graph|kernel|warp|instruction)"
    )
    p.add_argument("--top-k", type=int, setting="top_k", help="Top-K candidate schedules per heavy GEMM/Conv")
    p.add_argument("--train", action="store_true", help="Analyze training forward graph (eval_mode=False)")
    p.add_argument(
        "--backward", action="store_true", help="Include joint forward+backward blueprint & rematerialization"
    )
    p.add_argument(
        "--recompute",
        choices=("auto", "store_all", "recompute_cheap"),
        default=None,
        help="Activation rematerialization policy (requires --backward)",
    )
    p.add_argument(
        "--mem-budget-mb", type=float, default=None, help="Activation memory budget in MB (requires --backward)"
    )
    p.add_argument("--max-regs", type=int, setting="max_regs", help="Register pressure guardrail (regs/thread, 1..255)")
    p.add_argument(
        "--emit-triton", action="store_true", help="Emit narrowed @triton.autotune configs & parity/bench harness"
    )
    p.add_argument(
        "--z3",
        "--formal-z3",
        dest="z3",
        action="store_true",
        help="Run Z3 SMT discrete schedule feasibility certificate",
    )
    p.add_argument("--ptx", default=None, help="Optional .ptx file to run static instruction/pipeline audit")
    p.add_argument(
        "--ptxas-log", default=None, help="Optional ptxas --verbose output file for COMPILED register/spill audit"
    )
    p.add_argument("--inductor-code", default=None, help="Optional TorchInductor output_code.py / debug dir")
    p.add_argument(
        "--from-trace", default=None, help="Optional Chrome trace JSON for baseline profiler trace observations"
    )
    p.add_argument(
        "--ncu-csv", default=None, help="Optional Nsight Compute CSV for MEASURED hardware counter reconciliation"
    )
    p.add_argument(
        "--sass", default=None, help="Optional cuobjdump SASS dump for COMPILED spill/vectorization reconciliation"
    )
    p.add_argument("--inductor-cache", default=None, help="Optional TorchInductor / .triton/cache directory")
    p.add_argument(
        "--target-kernel", default=None, help="Optional kernel name to bind identity in NCU/SASS reconciliation"
    )
    p.add_argument("--html", default=None, help="Write standalone interactive HTML optimization report to path")
    p.add_argument("--json", action="store_true", help="Emit strict JSON report")
    return p.parse_args(argv)


def _cmd_optimize(argv: list[str]) -> None:
    a: argparse.Namespace = _parse_args(argv)
    from proofline.commands.models import _instantiate_model, parse_input_spec
    from proofline.compiler.optimizer import (
        format_optimization_plan,
        optimize_module,
    )

    if a.top_k <= 0 or a.top_k > 20:
        raise ValueError(f"--top-k must be in [1, 20], got {a.top_k}")
    if a.max_regs <= 0 or a.max_regs > 255:
        raise ValueError(f"--max-regs must be in [1, 255], got {a.max_regs}")
    if a.recompute is not None and not a.backward:
        raise ValueError("--recompute requires --backward")
    if a.mem_budget_mb is not None:
        if not math.isfinite(a.mem_budget_mb) or a.mem_budget_mb <= 0.0:
            raise ValueError(f"--mem-budget-mb must be finite and > 0, got {a.mem_budget_mb!r}")
        if not a.backward:
            raise ValueError("--mem-budget-mb requires --backward")

    with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
        gpu: GPU = _parse_single_gpu_spec(a.gpu, command="proofline optimize")
        target: Target = resolve_target(a.target, a.input)
        if not target.inputs:
            raise ValueError("--input or an input shape in the target recipe is required")
        inp: Any = parse_input_spec(target.inputs, default_dtype=a.dtype)
        with _suppress_faketensor_logs():
            _lbl, model = _instantiate_model(target.spec, meta_init=True)
            rep: dict[str, Any] = optimize_module(
                model,
                inp,
                gpu=gpu,
                dtype=a.dtype,
                depth=a.depth,
                top_k=a.top_k,
                eval_mode=not (a.train or a.backward),
                include_backward=bool(a.backward),
                recompute_policy=a.recompute or "auto",
                memory_budget_mb=a.mem_budget_mb,
                max_regs_per_thread=a.max_regs,
                emit_triton=bool(a.emit_triton),
                use_z3=bool(a.z3),
                ptx_source=a.ptx,
                ptxas_log=a.ptxas_log,
                inductor_code=a.inductor_code,
                trace_json=a.from_trace,
                ncu_csv=a.ncu_csv,
                sass_dump=a.sass,
                inductor_cache=a.inductor_cache,
                target_kernel_name=a.target_kernel,
            )
    if a.html:
        from proofline.presentation.reporting import render_optimize_html_report

        render_optimize_html_report(rep, out_path=a.html)
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_optimization_plan(rep))
        if a.html:
            print(f"\n[HTML] wrote interactive optimization report to {a.html}")
