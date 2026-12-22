"""Proofline locate-error command support."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from typing import Any

from proofline.commands.options import CommandParser
from proofline.commands.verbs.arguments import (
    _parse_cli_backend_arg,
    _parse_cli_nonempty_raw_str,
    _parse_cli_nonempty_str,
    _parse_cli_nonneg_float,
    _parse_cli_seed_arg,
)
from proofline.commands.verbs.random_state import (
    _isolated_rng_context_for_autoloop,
    _seed_all_rngs_for_init,
)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p: CommandParser = CommandParser(
        section="locate_error",
        prog="proofline locate-error",
        description="Localize which layer/operator and root cause (precision vs formula bug vs race) drives numerical error.",
        allow_abbrev=False,
    )
    p.add_argument("baseline", type=_parse_cli_nonempty_str, help="Baseline PyTorch model/callable spec")
    p.add_argument("candidate", type=_parse_cli_nonempty_str, help="Candidate PyTorch model/callable spec")
    p.add_argument("--input", type=_parse_cli_nonempty_str, required=True, help="Input shape/spec e.g. '4,128,512'")
    p.add_argument("--dtype", setting="dtype")
    p.add_argument("--backend", type=_parse_cli_backend_arg, default=None)
    p.add_argument("--rtol", type=_parse_cli_nonneg_float, default=None)
    p.add_argument("--atol", type=_parse_cli_nonneg_float, default=None)
    p.add_argument("--seed", type=_parse_cli_seed_arg, setting="seed")
    p.add_argument("--train", action="store_true")
    p.add_argument(
        "--ptx",
        type=_parse_cli_nonempty_raw_str,
        default=None,
        help="Optional PTX path/source for static ULP cross-check",
    )
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def _cmd_locate_error(argv: list[str]) -> None:
    a: argparse.Namespace = _parse_args(argv)
    from proofline.commands.models import _instantiate_model, parse_input_spec
    from proofline.experiments.error_locator import (
        format_error_localization_report,
        locate_operator_error,
    )

    with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
        with _isolated_rng_context_for_autoloop(a.seed):
            inp: Any = parse_input_spec(a.input, default_dtype=a.dtype)
            _seed_all_rngs_for_init(a.seed)
            _lb, bmod = _instantiate_model(a.baseline, meta_init=False)
            _seed_all_rngs_for_init(a.seed)
            _lc, cmod = _instantiate_model(a.candidate, meta_init=False)
            rep: dict[str, Any] = locate_operator_error(
                bmod,
                cmod,
                inp,
                dtype=a.dtype,
                backend=a.backend,
                rtol=a.rtol,
                atol=a.atol,
                eval_mode=not a.train,
                seed=a.seed,
                ptx_source=a.ptx,
            )
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_error_localization_report(rep))
    if rep.get("trace_error"):
        sys.exit(1)
