"""Proofline blueprint command support."""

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


def _validate_mem_budget_mb(val: float | None) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"--mem-budget-mb must be finite and > 0, got {val}")
    return float(val)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p: CommandParser = CommandParser(
        section="blueprint",
        prog="proofline blueprint",
        description="Zero-GPU Roofline kernel fusion partitioner (2D SRAM Halo, FlashAttention/Decode, Min-Cut L2, Backward & Remat, Mermaid & D2K prompt).",
    )
    p.add_argument("target", help="PyTorch module spec ('file.py:Class(k=v)' or 'module:factory')")
    p.add_argument("--input", help="Input shape/spec, e.g. '2,64,128,128' or '1,1024,512'")
    p.add_argument("--gpu", setting="gpu")
    p.add_argument("--dtype", setting="dtype")
    p.add_argument(
        "--train", action="store_true", help="plan in training mode (disables eval-only static weight cache)"
    )
    p.add_argument(
        "--eval", dest="force_eval", action="store_true", help="force eval_mode=True even when --backward is set"
    )
    p.add_argument(
        "--backward",
        action="store_true",
        help="include joint forward+backward blueprint and activation rematerialization plan",
    )
    p.add_argument(
        "--recompute",
        choices=("auto", "store_all", "recompute_cheap"),
        default=None,
        help="activation rematerialization policy for --backward (default: auto)",
    )
    p.add_argument(
        "--mem-budget-mb",
        type=float,
        default=None,
        help="saved-activation memory budget in MB (> 0) for --backward",
    )
    p.add_argument(
        "--max-regs", type=int, setting="max_regs", help="per-thread register ceiling before cutting a fused kernel"
    )
    p.add_argument("--mermaid", action="store_true", help="print only the Mermaid flowchart")
    p.add_argument("--d2k", action="store_true", help="print the D2K-Bench L1/L2/L3 coding-agent kernel prompt")
    p.add_argument("--emit-tensorlean", action="store_true", help="emit Lean 4 TensorLean-style KernelSpec skeleton")
    p.add_argument("--html", default=None, help="write standalone interactive HTML blueprint report to path")
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def _cmd_blueprint(argv: list[str]) -> None:
    _run_blueprint(_parse_args(argv))


def _run_blueprint(a: argparse.Namespace) -> None:
    from proofline.commands.models import _instantiate_model, parse_input_spec
    from proofline.compiler.fusion_blueprint import plan_fusion_blueprint

    if a.max_regs < 1 or a.max_regs > 255:
        raise ValueError(f"--max-regs must be in [1, 255], got {a.max_regs}")
    mem_budget_mb: float | None = _validate_mem_budget_mb(a.mem_budget_mb)
    if not a.backward and (a.recompute is not None or mem_budget_mb is not None):
        raise ValueError("--recompute and --mem-budget-mb require --backward")
    fmt_flags: list[str] = [nm for nm, flag in (("--json", a.json), ("--mermaid", a.mermaid), ("--d2k", a.d2k)) if flag]
    if len(fmt_flags) > 1:
        raise ValueError(f"conflicting output format flags: {', '.join(fmt_flags)}")
    if a.emit_tensorlean and (a.mermaid or a.d2k):
        which: str = "--mermaid" if a.mermaid else "--d2k"
        raise ValueError(
            f"--emit-tensorlean cannot be combined with {which} (use --json or default human-readable output)"
        )

    if a.train and a.force_eval:
        raise ValueError("--train and --eval cannot be combined")
    eff_bp_eval: bool = True if a.force_eval else (not (a.train or a.backward))
    recompute_policy: str = a.recompute or "auto"
    gpu: GPU = _parse_single_gpu_spec(a.gpu, command="proofline blueprint")
    target: Target = resolve_target(a.target, a.input)
    if not target.inputs:
        raise ValueError("--input or an input shape in the target recipe is required")
    inp: Any = parse_input_spec(target.inputs, default_dtype=a.dtype)
    with contextlib.redirect_stdout(sys.stderr), _suppress_faketensor_logs():
        _lbl, mod = _instantiate_model(target.spec, meta_init=True)
        bp: dict[str, Any] = plan_fusion_blueprint(
            mod,
            inp,
            gpu=gpu,
            dtype=a.dtype,
            eval_mode=eff_bp_eval,
            max_regs_per_thread=a.max_regs,
            include_backward=bool(a.backward),
            recompute_policy=recompute_policy,
            memory_budget_mb=mem_budget_mb,
            emit_tensorlean=bool(a.emit_tensorlean),
        )
    if bp.get("trace_error"):
        print(f"error: fusion blueprint trace failed: {bp['trace_error']}", file=sys.stderr)
        raise SystemExit(2)
    if a.html:
        from proofline.presentation.reporting import render_blueprint_html_report

        render_blueprint_html_report(bp, out_path=a.html)
    if a.json:
        print(json.dumps(bp, indent=2, ensure_ascii=False, allow_nan=False))
        return
    if a.mermaid:
        print(bp["mermaid"])
        return
    if a.d2k:
        print(bp["d2k_agent_prompt"], end="")
        return
    print(
        f"[Fusion Blueprint] {bp['model']} on {bp['device']} ({bp['dtype']}, eval={bp['eval_mode']}): "
        f"{bp['n_ops_unfused']} ops -> {bp['n_kernels_fused']} kernels | "
        f"HBM {bp['HBM_unfused_MB']:.2f} -> {bp['HBM_fused_MB']:.2f} MB ({bp['HBM_reduction_x']:.2f}x) | "
        f"est {bp['T_unfused_est_us']:.1f} -> {bp['T_fused_est_us']:.1f} us ({bp['est_speedup_x']:.2f}x)"
    )
    if bp["eval_cached_subgraphs"]:
        ec: dict[str, Any] = bp["eval_cached_subgraphs"][0]
        print(f"  [Eval Cache] hoist {', '.join(ec['op_names'])} (saves {ec['saved_HBM_MB']:.2f} MB/step)")
    for kc in bp["kernels"]:
        inf_tag: str = " [INFEASIBLE]" if kc.get("infeasible") else ""
        print(
            f"  {kc['kernel_id']:<4} [{kc['backend']:<19}] {kc['title']}{inf_tag} | "
            f"SMEM={kc['est_smem_kb']:.1f}/{kc['smem_limit_kb']:.0f}KB regs~{kc['est_regs_per_thread']} "
            f"occ~{kc['est_occupancy_pct']:.0f}% ({kc['register_spill_risk']}) | {kc['T_fused_us']:.1f} us"
        )
    if a.backward:
        bwd_kernels: list[dict[str, Any]] = bp.get("backward_kernels") or []
        saved_acts: list[dict[str, Any]] = bp.get("saved_activations") or []
        tsum: dict[str, Any] | None = bp.get("training_step_summary")
        acyclic_flag: bool = tsum.get("all_kernels_acyclic", True) if isinstance(tsum, dict) else True
        print(
            f"\n[Backward Blueprint] {len(bwd_kernels)} kernels (recompute={recompute_policy}, acyclic={acyclic_flag})"
        )
        for bk in bwd_kernels:
            role: str = bk.get("bwd_role", "bwd")
            crit: str = "crit" if bk.get("critical_path", True) else "parallel"
            ov: str = f" || {bk['overlappable_with']}" if bk.get("overlappable_with") else ""
            inf_tag = " [INFEASIBLE]" if bk.get("infeasible") else ""
            print(
                f"  {bk['kernel_id']:<10} [{bk['backend']:<22}] {bk['title']} ({role}, {crit}{ov}){inf_tag} | "
                f"SMEM={bk['est_smem_kb']:.1f}/{bk['smem_limit_kb']:.0f}KB regs~{bk['est_regs_per_thread']} "
                f"occ~{bk['est_occupancy_pct']:.0f}% ({bk['register_spill_risk']}) | {bk['T_fused_us']:.1f} us"
            )
        if isinstance(tsum, dict):
            budget_str: str = ""
            b_val: float | None = tsum.get("memory_budget_mb")
            if b_val is not None:
                b_fmt: str = f"{b_val:.2f}" if float(b_val) >= 0.01 else f"{float(b_val):.4g}"
                budget_str = f" | budget={b_fmt} MB (exceeded={tsum.get('memory_budget_exceeded', False)})"
            print(
                f"  [Saved Activations] store_all={tsum['saved_activations_store_all_mb']:.3f} MB -> "
                f"planned={tsum['saved_activations_planned_mb']:.3f} MB "
                f"(saved={tsum['activation_memory_saved_mb']:.3f} MB, extra_recompute={tsum['recompute_extra_gflop']:.4f} GF)"
                f"{budget_str}"
            )
            for sa in saved_acts:
                sh: str = "x".join(str(d) for d in (sa.get("shape") or ())) or "scalar"
                mb: float = float(sa.get("bytes", 0.0)) / 1e6
                print(f"    - {sa['tensor_id']} [{sh}] ({mb:.3f} MB): {sa['decision']} ({sa.get('reason', '')})")
            print(
                f"  [Joint Step Summary] HBM {tsum['total_hbm_unfused_mb']:.2f} -> {tsum['total_hbm_fused_mb']:.2f} MB "
                f"({tsum['total_hbm_reduction_x']:.2f}x) | "
                f"dX_crit={tsum['t_bwd_dx_critical_us']:.1f} us | dW_par={tsum['t_bwd_dw_parallel_us']:.1f} us | "
                f"bwd serial(dX+dW)={tsum['t_bwd_fused_serial_us']:.1f} us | "
                f"overlapped(dX||dW)={tsum['t_bwd_fused_overlapped_us']:.1f} us | "
                f"step {tsum['t_step_unfused_us']:.1f} -> {tsum['t_step_fused_us']:.1f} us ({tsum['est_step_speedup_x']:.2f}x)"
            )
    print("\n```mermaid\n" + bp["mermaid"] + "\n```")
    if a.emit_tensorlean:
        tl: str | None = bp.get("tensorlean_spec") or bp.get("tensorlean")
        if tl:
            print("\n```lean\n" + str(tl).rstrip() + "\n```")
    if a.html:
        print(f"\n[HTML] wrote interactive blueprint report to {a.html}")
