"""Proofline autoopt command support."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proofline.host.analysis import _parse_single_gpu_spec
from proofline.commands.options import CommandParser
from proofline.commands.verbs.arguments import (
    _parse_cli_float_bounds,
    _parse_cli_ge1_float,
    _parse_cli_pos_float,
    _parse_kv_dims,
)

if TYPE_CHECKING:
    from proofline.hardware.devices import GPU


def _parse_args(argv: list[str]) -> argparse.Namespace:
    from proofline.compiler.op_autoopt import AUTOOPT_MODES

    p: CommandParser = CommandParser(
        section="autoopt",
        prog="proofline autoopt",
        description=(
            "Assisted autonomous operator optimization: discover algorithms, generate & pre-GPU prune "
            "candidate portfolios, emit paired benchmark harnesses, calibrate online from measurements, "
            "and mutate kernels from PTX/ptxas/SASS/NCU/parity evidence."
        ),
    )
    sub: argparse._SubParsersAction[CommandParser] = p.add_subparsers(dest="action", required=True)

    def _add_spec_args(sp: CommandParser) -> None:
        sp.add_argument("--mode", choices=AUTOOPT_MODES, setting="mode")
        sp.add_argument(
            "--spec-json",
            default=None,
            help="Raw JSON spec dict (overrides individual flags)",
        )
        sp.add_argument("--family", setting="family")
        sp.add_argument("--equation", default=None)
        sp.add_argument("--dims", default=None, help="Comma-separated k=int dims for einsum mode")
        sp.add_argument("--preset", setting="preset")
        sp.add_argument("--kind", setting="kind")
        sp.add_argument("--gpu", setting="gpu")
        sp.add_argument("--dtype", setting="dtype")
        sp.add_argument("--target-eff", type=float, setting="target_eff")
        sp.add_argument(
            "--max-rel-error",
            type=_parse_cli_pos_float,
            default=None,
            help="Optional relative error budget for Pareto precision selection",
        )
        sp.add_argument(
            "--min-sqnr-db",
            type=lambda v: _parse_cli_float_bounds(v, min_val=-20.0, max_val=240.0),
            default=None,
            help="Optional minimum SQNR in dB",
        )
        sp.add_argument(
            "--input-bound",
            type=_parse_cli_pos_float,
            setting="input_bound",
            help="Peak input magnitude bound for precision analysis",
        )
        sp.add_argument(
            "--outlier-ratio",
            type=_parse_cli_ge1_float,
            setting="outlier_ratio",
            help="Peak-to-RMS activation outlier ratio",
        )

    pp: CommandParser = sub.add_parser(
        "plan",
        help="One-shot algorithmic discovery + candidate portfolio + 4-gate pre-GPU pruning",
    )
    _add_spec_args(pp)
    pp.add_argument("--max-candidates", type=int, setting="max_candidates")
    pp.add_argument(
        "--harness-out",
        default=None,
        help="Optional path to write runnable benchmark harness script",
    )
    pp.add_argument("--json", action="store_true")

    pi: CommandParser = sub.add_parser("init", help="Create a persistent JSON OperatorOptSession on disk")
    pi.add_argument("--state", required=True, help="Path to session state JSON file")
    _add_spec_args(pi)
    pi.add_argument("--max-rounds", type=int, setting="max_rounds")
    pi.add_argument("--patience", type=int, setting="patience")
    pi.add_argument("--json", action="store_true")

    ppr: CommandParser = sub.add_parser(
        "propose",
        help="Propose next calibrated Top-K candidate batch from an existing session",
    )
    ppr.add_argument("--state", required=True)
    ppr.add_argument("--batch-size", type=int, setting="batch_size")
    ppr.add_argument("--json", action="store_true")

    pnext: CommandParser = sub.add_parser(
        "next", help="Request a keyed batch within the remaining trial budget"
    )
    pnext.add_argument("--state", required=True)
    pnext.add_argument("--batch-size", type=int, setting="batch_size")
    pnext.add_argument("--json", action="store_true")

    observe: CommandParser = sub.add_parser(
        "observe",
        help="Commit a JSON array of keyed observations, accepting exact retries",
    )
    observe.add_argument("--state", required=True)
    observe.add_argument("--observations", required=True, help="Observation file or - for stdin")
    observe.add_argument("--json", action="store_true")

    prc: CommandParser = sub.add_parser(
        "record",
        help="Record measured trial + hardware evidence and spawn mutated next candidate",
    )
    prc.add_argument("--state", required=True)
    prc.add_argument("--candidate-id", required=True)
    prc.add_argument("--measured-us", type=float, required=True)
    prc.add_argument("--parity-failed", action="store_true")
    prc.add_argument("--max-abs-diff", type=float, default=None)
    prc.add_argument("--ptx", default=None)
    prc.add_argument("--ptxas-log", default=None)
    prc.add_argument("--sass", default=None)
    prc.add_argument("--ncu-csv", default=None)
    prc.add_argument("--json", action="store_true")

    ph: CommandParser = sub.add_parser(
        "harness",
        help="Export the runnable paired benchmark & FP32 parity harness from a session",
    )
    ph.add_argument("--state", required=True)
    ph.add_argument("--out", default=None)

    pst: CommandParser = sub.add_parser(
        "status",
        help="Inspect current session status, calibration, and stopping oracle",
    )
    pst.add_argument("--state", required=True)
    pst.add_argument("--json", action="store_true")

    pex: CommandParser = sub.add_parser(
        "export", help="Export winning parity-verified kernel source from a session"
    )
    pex.add_argument("--state", required=True)
    pex.add_argument("--out", required=True)
    pex.add_argument("--json", action="store_true")

    return p.parse_args(argv)


def _cmd_autoopt(argv: list[str]) -> None:
    """Assisted autonomous operator optimization (`proofline autoopt <plan|init|propose|next|observe|record|harness|status|export>`)."""
    a: argparse.Namespace = _parse_args(argv)
    from proofline.compiler.op_autoopt import (
        OperatorOptSession,
        auto_optimize_operator,
        format_autoopt_report,
    )

    def _build_spec() -> dict[str, Any]:
        if a.spec_json:
            obj: Any = json.loads(str(a.spec_json))
            if not isinstance(obj, dict):
                raise ValueError("--spec-json must decode to a JSON object")
            return obj
        if a.mode == "family":
            return {"mode": "family", "family": a.family}
        if a.mode == "einsum":
            if not a.equation or not a.dims:
                raise ValueError("einsum mode requires --equation and --dims (or --spec-json)")
            return {
                "mode": "einsum",
                "equation": a.equation,
                "dim_sizes": _parse_kv_dims(str(a.dims), "dims"),
            }
        if a.mode == "egraph":
            return {"mode": "egraph", "preset": a.preset}
        return {"mode": "semiring", "kind": a.kind}

    if a.action == "plan":
        gpu_o: GPU = _parse_single_gpu_spec(a.gpu, command="autoopt")
        rep: dict[str, Any] = auto_optimize_operator(
            _build_spec(),
            gpu_o,
            dtype=a.dtype,
            target_efficiency=a.target_eff,
            max_candidates=a.max_candidates,
            max_rel_error=a.max_rel_error,
            min_sqnr_db=a.min_sqnr_db,
            input_bound=a.input_bound,
            outlier_ratio=a.outlier_ratio,
        )
        if a.harness_out:
            with open(a.harness_out, "w", encoding="utf-8") as fh:
                fh.write(str(rep["bench_harness_code"]))
    elif a.action == "init":
        gpu_o = _parse_single_gpu_spec(a.gpu, command="autoopt")
        sess: OperatorOptSession = OperatorOptSession.create(
            a.state,
            _build_spec(),
            gpu_o,
            dtype=a.dtype,
            target_efficiency=a.target_eff,
            max_rounds=a.max_rounds,
            patience=a.patience,
            max_rel_error=a.max_rel_error,
            min_sqnr_db=a.min_sqnr_db,
            input_bound=a.input_bound,
            outlier_ratio=a.outlier_ratio,
        )
        rep = sess.status()
    elif a.action == "propose":
        rep = OperatorOptSession.load(a.state).propose_next_batch(batch_size=a.batch_size)
    elif a.action == "next":
        rep = OperatorOptSession.load(a.state).request_batch(batch_size=a.batch_size)
    elif a.action == "observe":
        payload: str = (
            sys.stdin.read() if a.observations == "-" else Path(a.observations).read_text(encoding="utf-8")
        )
        rep = OperatorOptSession.load(a.state).observe(json.loads(payload))
    elif a.action == "record":
        rep = OperatorOptSession.load(a.state).record_trial(
            a.candidate_id,
            a.measured_us,
            parity_passed=not a.parity_failed,
            max_abs_diff=a.max_abs_diff,
            ptx_source=a.ptx,
            ptxas_log=a.ptxas_log,
            sass_dump=a.sass,
            ncu_csv=a.ncu_csv,
        )
    elif a.action == "harness":
        sess = OperatorOptSession.load(a.state)
        code: str = str(sess.state["bench_harness_code"])
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write(code)
            print(f"Wrote paired benchmark harness to {a.out}")
        else:
            print(code)
        return
    elif a.action == "status":
        rep = OperatorOptSession.load(a.state).status()
    else:
        rep = OperatorOptSession.load(a.state).export_winner(a.out)

    if getattr(a, "json", False):
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_autoopt_report(rep))
