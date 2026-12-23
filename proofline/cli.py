"""CLI entry point. Pin one policy snapshot for parsing, execution and reporting."""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

# These names have long been used directly by callers and by custom operator tools.
from proofline.host.models import _CLI_DTYPE_MAP as _CLI_DTYPE_MAP
from proofline.host.models import _instantiate_model as _instantiate_model
from proofline.commands.models import (
    _parse_parallel_strategy as _parse_parallel_strategy,
)
from proofline.host.models import _split_spec_and_call as _split_spec_and_call
from proofline.host.models import load_target as load_target
from proofline.host.models import parse_input_spec as parse_input_spec
from proofline.commands.summaries import _fmt_strategy as _fmt_strategy
from proofline.commands.summaries import (
    _print_distributed_summary as _print_distributed_summary,
)
from proofline.commands.summaries import _print_llm_summary as _print_llm_summary
from proofline.commands.summaries import (
    _print_pack_jobs_summary as _print_pack_jobs_summary,
)
from proofline.commands.summaries import (
    _print_train_saturation_summary as _print_train_saturation_summary,
)
from proofline.fleet.batch import infer_leading_batch as _infer_leading_batch  # noqa: F401 - legacy API

if TYPE_CHECKING:
    from proofline.serving.llm_moe import LLMConfig


def _resolve_llm_config(spec: str, *, allow_hub: bool = False) -> LLMConfig:
    from proofline.host.targets import resolve_target
    from proofline.serving.models import resolve_llm_config

    return resolve_llm_config(resolve_target(spec, None).spec, allow_hub=allow_hub)


def _main_impl(argv: list[str] | None = None) -> None:
    from proofline.commands.subcommands import run_subcommand
    from proofline.config import invocation_config, use_config

    # parse_known_args leaves verb-specific options untouched. Disabling prefix
    # matching prevents a global flag from capturing an existing local flag.
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="proofline", add_help=False, allow_abbrev=False
    )
    parser.add_argument("--config", metavar="PATH")
    options: argparse.Namespace
    remaining: list[str]
    options, remaining = parser.parse_known_args(argv)
    if remaining and remaining[0].casefold() == "skill":
        # The installed guide must be available even when the agent is
        # diagnosing a broken project configuration.
        run_subcommand(["skill", *remaining[1:]])
        return
    with use_config(invocation_config(options.config)):
        if not run_subcommand(remaining):
            from proofline.commands.legacy import run_legacy

            run_legacy(remaining)


def main(argv: list[str] | None = None) -> None:
    try:
        _main_impl(argv)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
