"""Inspect or validate precisely the configuration used by the active command."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from typing import Any

from . import (
    ConfigError,
    Configuration,
    current_config,
    to_plain,
    use_config,
    validate_config,
)


def _select(config: Configuration, args: argparse.Namespace) -> Any:
    catalog_name: str | None = args.catalog
    entry_name: str | None = args.entry
    if args.defaults is not None:
        section: Mapping[str, Any] = config.settings(args.defaults)
        resolved: dict[str, Any] = config.effective_settings(args.defaults)
        return _fields(
            {key: resolved[key] for key in section},
            args.field,
            f"defaults.{args.defaults}",
        )
    if catalog_name is None:
        return config.to_dict()
    rows: Mapping[str, Mapping[str, Any]] = config.catalog(catalog_name)
    if entry_name is None:
        return to_plain(rows)
    if entry_name not in rows:
        raise ConfigError(
            f"Unknown entry {entry_name!r} in catalog {catalog_name!r}. "
            f"Inspect available entries with 'proofline config show --catalog {catalog_name}'."
        )
    return _fields(
        rows[entry_name], args.field, f"catalogs.{catalog_name}.{entry_name}"
    )


def _fields(selected: Any, fields: list[str], path: str) -> Any:
    key: str
    for key in fields:
        if not isinstance(selected, Mapping) or key not in selected:
            raise ConfigError(f"unknown field {key!r} in {path}")
        selected = selected[key]
        path += f".{key}"
    return to_plain(selected)


def main(argv: list[str]) -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="proofline config", description=__doc__
    )
    commands: argparse._SubParsersAction = parser.add_subparsers(
        dest="action", required=True
    )
    show: argparse.ArgumentParser = commands.add_parser(
        "show", help="Print effective settings"
    )
    validate: argparse.ArgumentParser = commands.add_parser(
        "validate", help="Check all resolved catalogs and settings"
    )
    command: argparse.ArgumentParser
    for command in (show, validate):
        command.add_argument(
            "path", nargs="?", help="Overlay a TOML or JSON file on active settings"
        )
        command.add_argument(
            "--json", action="store_true", help="Print machine-readable JSON"
        )
    scope: argparse._MutuallyExclusiveGroup = show.add_mutually_exclusive_group()
    scope.add_argument(
        "--defaults", metavar="SECTION", help="Select defaults, e.g. trace or fit"
    )
    scope.add_argument(
        "--catalog", metavar="NAME", help="Select one catalog, e.g. devices"
    )
    show.add_argument(
        "--entry", metavar="NAME", help="Select one entry in --catalog, e.g. h200"
    )
    show.add_argument(
        "--field",
        metavar="KEY",
        action="append",
        default=[],
        help="Inspect a single field and its source; repeat to descend through nested tables",
    )
    args: argparse.Namespace = parser.parse_args(argv)
    if args.action == "show" and args.entry is not None and args.catalog is None:
        show.error("--entry requires --catalog")
    if (
        args.action == "show"
        and args.field
        and args.entry is None
        and args.defaults is None
    ):
        show.error("--field requires --entry or --defaults")

    source: str | Configuration = (
        args.path if args.path is not None else current_config()
    )
    config: Configuration
    with use_config(source) as config:
        payload: Any
        if args.action == "validate":
            validate_config(config)
            payload = {"valid": True, "sources": config.sources}
        else:
            payload = _select(config, args)
        if not args.json:
            if args.action == "validate":
                print("Configuration valid.")
            print("Sources:", " -> ".join(config.sources))
            if args.action == "show" and args.entry is not None:
                label: str = "Field source:" if args.field else "Entry source:"
                print(label, config.source_for(args.catalog, args.entry, *args.field))
            if args.action == "show" and args.defaults is not None and args.field:
                print(
                    "Field source:", config.setting_source(args.defaults, *args.field)
                )
        if args.json or args.action == "show":
            print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
