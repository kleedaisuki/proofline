"""Explicit full validation: domain imports happen only for this operation."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any

from .documents import ConfigError, Source, Table, catalog_names
from .runtime import Catalog, Configuration, current_config, use_config

# These are trusted adapter modules, not user-provided import targets. Each owns
# its schema via the same Catalog decoder used by ordinary lazy lookup.
_ADAPTERS: tuple[str, ...] = (
    "proofline.hardware.devices",
    "proofline.hardware.formats",
    "proofline.hardware.profiles",
    "proofline.hardware.arch_specs",
    "proofline.hardware.microarch_policy",
    "proofline.commands.targets",
    "proofline.graph.analytical",
    "proofline.graph.operator_policy",
    "proofline.serving.models",
    "proofline.serving.generation",
    "proofline.serving.quantization",
    "proofline.serving.gguf",
    "proofline.serving.routing",
    "proofline.fleet.profiles",
    "proofline.fleet.interconnect",
    "proofline.fleet.training_policy",
    "proofline.scheduling.policies",
    "proofline.scheduling.nongemm_policy",
    "proofline.scheduling.layout_policy",
    "proofline.compiler.rewrite_policy",
    "proofline.compiler.plans.policy",
    "proofline.compiler.fusion.policy",
    "proofline.compiler.forge.policy",
    "proofline.discovery.precision_policy",
    "proofline.discovery.precision_probes",
    "proofline.discovery.policies",
    "proofline.discovery.monoid_policy",
    "proofline.evidence.formats",
    "proofline.evidence.policy",
    "proofline.evidence.ptx_policy",
    "proofline.evidence.ptx.budgets",
    "proofline.evidence.artifacts.policy",
    "proofline.experiments.optimization.policy",
    "proofline.experiments.policy",
    "proofline.experiments.errors.policy",
    "proofline.presentation.profiles",
    "proofline.presentation.comparison",
    "proofline.presentation.launch",
    "proofline.graph.onnx",
    "proofline.evidence.triton_lint",
)


def validate_device_reference(selector: str, *, single: bool = False) -> None:
    """Check a selector; a profile can be mounted later on the execution host."""
    from proofline.hardware.devices import parse_device_spec

    try:
        _, count = parse_device_spec(selector)
    except FileNotFoundError:
        if selector.strip().endswith(".json"):
            return
        raise
    except KeyError as exc:
        raise ValueError(exc.args[0]) from exc
    if single and count != 1:
        raise ValueError(
            f"{selector!r} selects {count} devices; expected a single device"
        )


def _validate_resources(config: Configuration) -> None:
    from proofline.engine.expression import expression_names

    resources: Table = config.settings("solver")["resources"]
    key: str
    value: Any
    for key, value in resources.items():
        # A preset can refer to inputs supplied by a future program. Parse its
        # syntax now and let linking check names against that program's frame.
        expr: Any = (
            value if isinstance(value, (str, int, float)) else value["seconds_per_unit"]
        )
        try:
            expression_names(expr)
        except ValueError as exc:
            source: str = config.setting_source("solver", "resources", key)
            raise ConfigError(
                f"{source}: defaults.solver.resources.{key}: {exc}"
            ) from exc


def validate_config(config: Configuration | Source | None = None) -> None:
    """Validate a snapshot or a scoped file/mapping; default to the active one."""
    checked: set[str] = set()
    with use_config(config if config is not None else current_config()) as snapshot:
        _validate_resources(snapshot)
        prefix: str
        for prefix in _ADAPTERS:
            module: ModuleType = import_module(prefix)
            adapter: Any
            for adapter in tuple(vars(module).values()):
                if isinstance(adapter, Catalog) and adapter.name not in checked:
                    key: str
                    for key in adapter:
                        adapter[key]
                    checked.add(adapter.name)
            validate: Any = getattr(module, "validate_catalogs", None)
            if validate is not None:
                try:
                    validate()
                except ConfigError:
                    raise
                except (ValueError, TypeError, KeyError, OSError, OverflowError) as exc:
                    sources: str = " -> ".join(snapshot.sources)
                    raise ConfigError(f"{sources}: {prefix}: {exc}") from exc
        remaining: set[str] = set(catalog_names()) - checked
        if remaining:
            raise ConfigError(f"missing catalog validators for {sorted(remaining)}")
        if snapshot.program is not None:
            from proofline.engine import compile_program

            compile_program(snapshot.program, config=snapshot)
