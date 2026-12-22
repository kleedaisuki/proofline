"""Publish an importable source package or patch directly from a PyTorch target."""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline.commands.options import CommandParser
from proofline.config import effective_settings
from proofline.config.domains import numeric_domain
from proofline.config.export import CHOICES

if TYPE_CHECKING:
    from proofline.export.api import SourcePlan


def _memory_budget_mb(text: str) -> float:
    """Accept IEC or SI byte sizes; the application contract uses decimal MB."""
    token: str = text.strip().lower()
    unit: re.Match[str] | None = re.search(r"([kmgt]i?)?b$", token)
    try:
        if unit is None:
            mb: float = float(token)
        else:
            prefix: str = unit[1] or ""
            exponent: int = "kmgt".index(prefix[0]) + 1 if prefix else 0
            scale: int = (1024 if prefix.endswith("i") else 1000) ** exponent
            mb = float(token[: unit.start()]) * scale / 1e6
        numeric_domain("compile", "memory_budget_mb").parse(mb, "memory budget")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a nonnegative memory size such as 24GiB, 8GB, or 256 (MB); got {text!r}"
        ) from exc
    return mb


def add_export_options(parser: CommandParser) -> None:
    group: argparse._ArgumentGroup = parser.add_argument_group("source export")
    group.add_argument(
        "--emit-source",
        "--output",
        metavar="DIR",
        help="Write an importable optimized Python package",
    )
    group.add_argument(
        "--emit-patch",
        metavar="FILE",
        help="Write a unified diff against the input project",
    )
    group.add_argument(
        "--backend", choices=CHOICES["backend"], help="Implementation backend"
    )
    group.add_argument(
        "--mode",
        choices=CHOICES["mode"],
        help="Execution contract for the generated model",
    )
    group.add_argument(
        "--objective",
        choices=CHOICES["objective"],
        help="Training or inference objective",
    )
    budget: argparse._MutuallyExclusiveGroup = group.add_mutually_exclusive_group()
    budget.add_argument(
        "--memory-budget",
        dest="memory_budget_mb",
        type=_memory_budget_mb,
        metavar="SIZE",
        help="Training activation budget, e.g. 24GiB or 24000MB",
    )
    budget.add_argument(
        "--memory-budget-mb",
        type=float,
        metavar="MB",
        help="Training activation budget in decimal MB",
    )
    group.add_argument(
        "--semantics",
        choices=CHOICES["semantics"],
        help="Allowed numerical transformations",
    )
    group.add_argument(
        "--specialize",
        choices=CHOICES["specialize"],
        help="Kernel specialization strategy",
    )
    group.add_argument(
        "--dynamic",
        action=argparse.BooleanOptionalAction,
        help="Dispatch on runtime tensor metadata",
    )
    group.add_argument(
        "--profile",
        metavar="JSON",
        type=Path,
        help="Workload shape distribution and dispatch costs",
    )
    group.add_argument(
        "--atol", type=float, help="Absolute tolerance for numerical comparison"
    )
    group.add_argument(
        "--rtol", type=float, help="Relative tolerance for numerical comparison"
    )
    group.add_argument(
        "--rewrite-policy", help="Named rewrite policy from catalogs.rewrites"
    )


def export_requested(a: argparse.Namespace) -> bool:
    for flag in ("emit_source", "emit_patch"):
        path: str | None = getattr(a, flag)
        if path is not None and not path.strip():
            raise ValueError(f"--{flag.replace('_', '-')} expects a nonempty path")
    if a.emit_source is not None or a.emit_patch is not None:
        return True
    if any(
        getattr(a, key) is not None
        for key in (
            *CHOICES,
            "memory_budget_mb",
            "dynamic",
            "profile",
            "atol",
            "rtol",
            "rewrite_policy",
        )
    ):
        raise ValueError(
            "source export options require --emit-source DIR or --emit-patch FILE"
        )
    return False


def export_mode(a: argparse.Namespace) -> str:
    if a.train or a.backward:
        if a.mode == "inference":
            raise ValueError("--train and --backward require training mode")
        return "training"
    mode: str = a.mode or effective_settings("compile")["mode"]
    return mode


def publish_export(plan: SourcePlan, a: argparse.Namespace) -> dict[str, Any]:
    try:
        report: dict[str, Any] = plan.export(
            a.emit_source, patch=a.emit_patch
        ).as_dict()
        return report
    except (ImportError, OSError, SyntaxError, TypeError) as exc:
        raise ValueError(f"source export for {a.target}: {exc}") from exc


def prepare_export(a: argparse.Namespace, target: str, inputs: object) -> SourcePlan:
    from proofline.export.api import plan_source

    profile: dict[str, Any] | None = None
    if a.profile is not None:
        try:
            profile = json.loads(a.profile.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise ValueError(f"--profile {a.profile}: {exc}") from exc
        if not isinstance(profile, dict):
            raise ValueError(f"--profile {a.profile}: expected a JSON object")
    try:
        plan: SourcePlan = plan_source(
            target,
            inputs,
            gpu=a.gpu,
            dtype=a.dtype,
            backend=a.backend,
            mode=export_mode(a),
            semantics=a.semantics,
            objective=a.objective,
            memory_budget_mb=a.memory_budget_mb,
            dynamic=a.dynamic,
            specialize=a.specialize,
            profile=profile,
            atol=a.atol,
            rtol=a.rtol,
            rewrite_policy=a.rewrite_policy,
        )
        return plan
    except (ImportError, OSError, SyntaxError, TypeError) as exc:
        raise ValueError(f"source export for {a.target}: {exc}") from exc


def print_export(report: dict[str, Any]) -> None:
    applied: int = sum(row["status"] == "applied" for row in report["decisions"])
    print(
        f"[Compile] {report['symbol']} ({report['backend']}, {report['semantics']}) | applied: {applied}"
    )
    if report["output"]:
        print(f"  Package: {report['output']}")
    if report["patch"]:
        print(f"  Patch: {report['patch']}")
    for row in report["decisions"]:
        print(
            f"  {row['status']} {row['kind']} {row['source']}:{row['line']}: {row['reason']}"
        )


def run_export(a: argparse.Namespace) -> None:
    with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
        report: dict[str, Any] = publish_export(prepare_export(a, a.target, a.input), a)
    if a.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print_export(report)


def _cmd_compile(argv: list[str]) -> None:
    parser: CommandParser = CommandParser(
        section="compile",
        prog="proofline compile",
        description="Turn a PyTorch model into editable code. Select a package, a diff, or both.",
        allow_abbrev=False,
    )
    parser.add_target("target", help="file.py:Class, module:factory, or @target recipe")
    parser.add_argument(
        "--input", setting="input", help="Input shape or typed tensor specifications"
    )
    parser.add_argument(
        "--gpu", "--target", setting="gpu", help="GPU preset or calibrated JSON profile"
    )
    parser.add_argument(
        "--dtype",
        help="Target tensor format (otherwise infer from typed inputs or policy)",
    )
    parser.add_argument(
        "--train", "--backward", action="store_true", help="Use training mode"
    )
    parser.set_defaults(backward=False)
    add_export_options(parser)
    parser.add_argument(
        "--json", action="store_true", help="Print the export manifest as JSON"
    )
    a: argparse.Namespace = parser.parse_args(argv)
    if not export_requested(a):
        parser.error("supply --emit-source DIR or --emit-patch FILE")
    run_export(a)
