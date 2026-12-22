"""Proofline gap command support."""

from __future__ import annotations

import argparse
import contextlib
import json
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
    p: CommandParser = CommandParser(
        section="gap",
        prog="proofline gap",
        description="Measured-vs-Roofline attribution, TorchInductor fusion diff, or calibration scorecard.",
    )
    p.add_argument(
        "target", nargs="?", default=None, help="Optional PyTorch model spec for Inductor/trace diff"
    )
    p.add_argument("--input", default=None)
    p.add_argument("--gpu", setting="gpu")
    p.add_argument("--dtype", setting="dtype")
    p.add_argument("--from-trace", default=None, help="Offline torch.profiler Chrome trace JSON")
    p.add_argument("--inductor-code", default=None, help="Path to TorchInductor output_code.py or debug dir")
    p.add_argument(
        "--ncu-csv",
        default=None,
        help="Nsight Compute `ncu --csv` export file for MEASURED counter reconciliation",
    )
    p.add_argument(
        "--sass", default=None, help="`cuobjdump --dump-sass` / `nvdisasm` file for COMPILED SASS audit"
    )
    p.add_argument("--inductor-cache", default=None, help="TorchInductor debug dir or `.triton/cache` tree")
    p.add_argument("--ptxas-log", default=None, help="`ptxas --verbose` log file")
    p.add_argument(
        "--target-kernel",
        default=None,
        help="Optional kernel name to bind identity in multi-kernel NCU/SASS dumps",
    )
    p.add_argument(
        "--scorecard", action="store_true", help="Print calibrated Predicted-vs-Measured validation scorecard"
    )
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def _cmd_gap(argv: list[str]) -> None:
    a: argparse.Namespace = _parse_args(argv)
    from proofline.commands.models import _instantiate_model, parse_input_spec

    gpu: GPU = _parse_single_gpu_spec(a.gpu, command="proofline gap")
    if a.target:
        resolved: Target = resolve_target(a.target, a.input)
        a.target, a.input = resolved.spec, resolved.inputs
    for flag_nm, raw_val in (
        ("target", a.target),
        ("--input", a.input),
        ("--from-trace", a.from_trace),
        ("--inductor-code", a.inductor_code),
        ("--ncu-csv", a.ncu_csv),
        ("--sass", a.sass),
        ("--inductor-cache", a.inductor_cache),
        ("--ptxas-log", a.ptxas_log),
        ("--target-kernel", a.target_kernel),
    ):
        if raw_val is not None and not str(raw_val).strip():
            raise ValueError(f"proofline gap {flag_nm} must be a non-empty value")

    has_hw_artifacts: bool = any(x is not None for x in (a.ncu_csv, a.sass, a.inductor_cache, a.ptxas_log))
    if a.target_kernel is not None and not has_hw_artifacts:
        raise ValueError(
            "proofline gap --target-kernel requires at least one hardware artifact "
            "(--ncu-csv, --sass, --inductor-cache, or --ptxas-log)"
        )
    active_modes: list[str] = [
        nm
        for nm, flag in (
            ("--scorecard", bool(a.scorecard)),
            ("--inductor-code", a.inductor_code is not None),
            ("hardware_artifacts(--ncu-csv/--sass/--inductor-cache/--ptxas-log)", has_hw_artifacts),
            ("--from-trace", a.from_trace is not None),
        )
        if flag
    ]
    if len(active_modes) > 1:
        raise ValueError(f"proofline gap modes are mutually exclusive; got: {', '.join(active_modes)}")
    if a.scorecard or not active_modes:
        if a.target is not None or a.input is not None:
            raise ValueError(
                "proofline gap calibration scorecard does not accept <target> or --input; "
                "pass --inductor-code or hardware artifacts (--ncu-csv/--sass/--inductor-cache/--ptxas-log) to analyze a model."
            )
        from proofline.presentation.profiles import get_validation_scorecard

        sc: dict[str, Any] = get_validation_scorecard()
        if a.json:
            print(json.dumps(sc, indent=2, ensure_ascii=False, allow_nan=False))
            return
        print(
            f"[Calibration Validation Scorecard] n={sc['n_benchmarks']} | "
            f"mean datasheet attainment={sc['mean_datasheet_attainment_pct']:.1f}% "
            f"(datasheet gap={sc['mean_datasheet_gap_pct']:.1f}%, closed by 15s calibrate)"
        )
        print(
            "%-30s %-14s %10s %10s %10s %8s"
            % ("Workload", "Device", "Spec(us)", "Cal(us)", "Meas(us)", "Attain")
        )
        print("-" * 88)
        for r in sc["rows"]:
            print(
                "%-30s %-14s %10.1f %10.1f %10.1f %7.1f%%"
                % (
                    r["workload"][:30],
                    r["device"][:14],
                    r["T_spec_floor_us"],
                    r["T_cal_floor_us"],
                    r["T_measured_us"],
                    r["roofline_attainment_pct"],
                )
            )
        return

    if a.inductor_code:
        from proofline.evidence.inductor_gap import analyze_inductor_gap

        if not a.target or not a.input:
            raise ValueError("proofline gap --inductor-code requires <target> and --input")
        with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
            _lbl, mod = _instantiate_model(a.target, meta_init=True)
            inp: Any = parse_input_spec(a.input, default_dtype=a.dtype)
            rep: dict[str, Any] = analyze_inductor_gap(mod, inp, a.inductor_code, gpu=gpu, dtype=a.dtype)
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(
                f"[Inductor Gap] {rep['model']} on {rep['device']}: "
                f"Inductor kernels={rep['inductor_kernels']} vs Canonical G*={rep['canonical_optimal_nodes']} "
                f"(fusion breaks={rep['n_fusion_breaks']}, est gap=+{rep['est_inductor_fusion_gap_us']:.2f} us)"
            )
        return

    if has_hw_artifacts:
        from proofline.evidence.hw_evidence import (
            format_reconciliation_report,
            reconcile_hardware_evidence,
        )

        if bool(a.target) != bool(a.input):
            raise ValueError(
                "proofline gap hardware reconciliation requires both <target> and --input together (or neither)"
            )
        plan_opt: dict[str, Any] | None = None
        if a.target and a.input:
            from proofline.compiler.optimizer import optimize_module

            with (
                contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext(),
                _suppress_faketensor_logs(),
            ):
                _lbl, mod = _instantiate_model(a.target, meta_init=True)
                inp = parse_input_spec(a.input, default_dtype=a.dtype)
                plan_opt = optimize_module(mod, inp, gpu=gpu, dtype=a.dtype, depth="kernel")
        rep = reconcile_hardware_evidence(
            plan_opt,
            ncu_csv=a.ncu_csv,
            sass_dump=a.sass,
            inductor_cache=a.inductor_cache,
            ptxas_log=a.ptxas_log,
            device=gpu,
            target_kernel_name=a.target_kernel,
        )
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(format_reconciliation_report(rep))
        return

    if a.from_trace is not None:
        if a.target is not None or a.input is not None:
            raise ValueError(
                "proofline gap --from-trace does not accept <target> or --input "
                "(use `proofline optimize <target> --input <spec> --from-trace <path>` for model+trace attribution)"
            )
        from proofline.evidence.timeline import attribute_from_profiler_trace

        rep = attribute_from_profiler_trace(a.from_trace, gpu=gpu)
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
