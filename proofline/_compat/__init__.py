"""Stable serialization names for records shared with the original Python API."""

from __future__ import annotations

import sys
from typing import Any, get_type_hints


def publish_records(module: str, *records: type[Any]) -> None:
    """Keep the original pickle GLOBAL paths while moving implementation files.

    Called at the end of the defining module. Resolve field annotations there,
    before the public module name changes; a facade might re-export the record
    without importing the type names used in its fields.
    """
    record: type[Any]
    for record in records:
        implementation: str = record.__module__
        if implementation.rpartition(".")[2] == module.rpartition(".")[2]:
            # A whole-module rename already has all the required type names.
            sys.modules.setdefault(module, sys.modules[implementation])
        elif record.__annotations__:
            hints: dict[str, Any] = get_type_hints(record, include_extras=True)
            record.__annotations__ = {
                name: hints[name] for name in record.__annotations__
            }
        record.__module__ = module
