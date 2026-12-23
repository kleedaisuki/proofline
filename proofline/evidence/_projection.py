"""Optional schema projection; imports msgspec only when a trace file is opened."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from msgspec import DecodeError as DecodeError
from msgspec import Struct, json

from .kineto import EventFields


# Immutable, acyclic JSON records. Skip unreferenced nested Python stacks and
# tensor shape metadata rather than allocating dictionaries for every sample.
class _Payload(Struct, frozen=True, gc=False):
    bytes: Any = None


class _Event(Struct, frozen=True, gc=False):
    ph: Any = None
    cat: Any = ""
    name: Any = "unknown"
    tid: Any = ""
    ts: Any = 0.0
    dur: Any = 0.0
    args: _Payload | None = None


class _Document(Struct, frozen=True, gc=False):
    traceEvents: list[_Event]


def project(data: bytes) -> Iterator[EventFields]:
    # Decode eagerly so a shape mismatch can fall back before yielding any events.
    decoded: _Document | list[_Event] = json.decode(data, type=_Document | list[_Event])
    events: list[_Event] = (
        decoded.traceEvents if isinstance(decoded, _Document) else decoded
    )
    return (
        (
            e.cat,
            e.name,
            e.tid,
            e.ts,
            e.dur,
            e.args.bytes if e.args is not None else None,
        )
        for e in events
        if e.ph == "X"
    )
