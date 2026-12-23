"""Use the interpreter's native annotation mode and real compiler instruction choices."""

from dataclasses import dataclass, field
from typing import NamedTuple

from proofline.experiments.measurement.code_inspection import (
    _class_has_unisolated_state,
)


def test_initialization_and_local_updates_keep_receiver_identity() -> None:
    class Counter:
        def __init__(self, value: int) -> None:
            self.value = value
            self.calls = 0

        def __call__(self) -> int:
            self.calls += 1
            return getattr(self, "value", 0)

    class Rebound:
        def update(self, other: "Rebound") -> None:
            self = other
            self.value = 1

    class Dynamic:
        def read(self, name: str) -> object:
            return getattr(self, name, None)

    assert not _class_has_unisolated_state(Counter)
    assert _class_has_unisolated_state(Rebound)
    assert _class_has_unisolated_state(Dynamic)


def test_class_and_namedtuple_metadata_are_checked_after_materialization() -> None:
    class Pair(NamedTuple):
        x: int
        scale: int = 2

    @dataclass
    class Output:
        value: int = field(metadata={"role": "prediction"})

    @dataclass
    class Shared:
        value: int = field(metadata={"history": []})

    assert _class_has_unisolated_state(Shared)
    for record in (Pair, Output):
        assert not _class_has_unisolated_state(record)
        annotations: dict[str, object] = record.__annotations__
        assert not _class_has_unisolated_state(record)
        annotations["history"] = []
        assert _class_has_unisolated_state(record)
