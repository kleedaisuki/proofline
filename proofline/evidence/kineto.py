"""Project only the Chrome event fields needed for attribution, including gzip exports."""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from os import PathLike
from pathlib import Path
from typing import Any, TypeAlias

# category, name, thread id, start, duration, optional payload. Kineto exporters
# vary in representation (e.g. numeric strings); normalize in one shared consumer.
EventFields: TypeAlias = tuple[Any, Any, Any, Any, Any, Any]


def _standard_events(data: bytes) -> Iterator[EventFields]:
    raw: Any = json.loads(data.decode("utf-8"))
    if isinstance(raw, dict):
        events: Any = raw.get("traceEvents", [])
    elif isinstance(raw, list):
        events = raw
    else:
        raise ValueError(
            f"Unsupported Chrome trace JSON root type {type(raw).__name__}"
        )
    if not isinstance(events, list):
        return
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "X":
            continue
        args: Any = event.get("args")
        yield (
            event.get("cat", ""),
            event.get("name", "unknown"),
            event.get("tid", ""),
            event.get("ts", 0.0),
            event.get("dur", 0.0),
            args.get("bytes") if isinstance(args, dict) else None,
        )


def read_events(
    path: str | PathLike[str], *, projection_min_bytes: int
) -> Iterator[EventFields]:
    with Path(path).open("rb") as stream:
        if stream.peek(2).startswith(b"\x1f\x8b"):
            with gzip.GzipFile(fileobj=stream) as compressed:
                data: bytes = compressed.read()
        else:
            data = stream.read()
    # Cold decoder import can dominate a short snapshot; large traces benefit
    # from skipping the Python object graph for unneeded arguments and stacks.
    if len(data) < projection_min_bytes:
        return _standard_events(data)
    try:
        from ._projection import DecodeError, project
    except ModuleNotFoundError as exc:
        if exc.name != "msgspec":
            raise
    else:
        try:
            return project(data)
        except DecodeError:
            # Some exporters add unrelated non-object events or unstructured
            # arguments. The compatibility reader handles these records individually.
            pass
    return _standard_events(data)
