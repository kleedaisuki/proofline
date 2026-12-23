"""Lazy command router. Each transport imports only the requested handler."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

_VERBS: tuple[str, ...] = (
    "skill",
    "check",
    "fit",
    "diff",
    "gap",
    "plan",
    "cluster",
    "discover",
    "forge",
    "autoopt",
    "pareto",
    "blueprint",
    "optimize",
    "compile",
    "source",
    "schedule",
    "bench",
    "autoloop",
    "locate-error",
    "verify-ptx",
    "calibrate",
    "lint-triton",
    "mcp",
)
_HANDLERS: dict[str, tuple[str, str]] = {
    verb: (f"proofline.commands.verbs.{key}", f"_cmd_{key}")
    for verb in _VERBS
    for key in [verb.replace("-", "_")]
}
_HANDLERS.update(
    {
        "config": ("proofline.config.cli", "main"),
        "solve": ("proofline.engine.cli", "main"),
    }
)
KNOWN_SUBCOMMANDS: frozenset[str] = frozenset(_HANDLERS)


def run_subcommand(argv: list[str]) -> bool:
    if not argv or argv[0] not in KNOWN_SUBCOMMANDS:
        return False
    module: str
    symbol: str
    module, symbol = _HANDLERS[argv[0]]
    handler: Callable[[list[str]], None] = getattr(import_module(module), symbol)
    handler(argv[1:])
    return True


# Retain direct imports of the original command handlers used by extensions.
_HELPERS: dict[str, str] = {
    "_validate_mem_budget_mb": "verbs.blueprint",
    "_materialize_fx_cli_inputs": "verbs.arguments",
    "_parse_kv_dims": "verbs.arguments",
    "_seed_all_rngs_for_init": "verbs.random_state",
    "_isolated_rng_context_for_autoloop": "verbs.random_state",
    "_baseline_spec_source_sha256": "verbs.autoloop",
    "_resolve_autoloop_cli_gpu": "verbs.autoloop",
    "_parse_loop_depth_cli": "verbs.cluster",
    "_discover_monoid": "verbs.discover",
    "_fit_quantization_sweep": "fitting",
    "_is_llm_like": "application",
    "_parse_gpu_spec": "application",
    "_parse_single_gpu_spec": "application",
    "_suppress_faketensor_logs": "application",
}


def __getattr__(name: str) -> Any:
    if name.startswith("_cmd_"):
        verb: str = name[5:].replace("_", "-")
        if verb in _VERBS:
            return getattr(import_module(_HANDLERS[verb][0]), name)
    helper: str | None = (
        "verbs.arguments" if name.startswith("_parse_cli_") else _HELPERS.get(name)
    )
    if helper:
        return getattr(import_module(f"proofline.commands.{helper}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
