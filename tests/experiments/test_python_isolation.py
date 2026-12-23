"""Compatibility of isolated experiment outputs with stdlib dataclass wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, EnumMeta, IntEnum
from types import FunctionType

from proofline.experiments.bench import _class_has_unisolated_state


def test_dataclass_repr_requires_the_original_wrapper_namespace() -> None:
    @dataclass
    class Output:
        value: int

    # Python 3.13 moved this wrapper from dataclasses to reprlib. Its recursion
    # set is standard machinery, distinct from arbitrary mutable user state.
    assert not _class_has_unisolated_state(Output)
    original: FunctionType = vars(Output)["__repr__"]
    copied: FunctionType = FunctionType(
        original.__code__, dict(original.__globals__), closure=original.__closure__
    )
    copied.__dict__.update(original.__dict__)
    setattr(Output, "__repr__", copied)
    assert _class_has_unisolated_state(Output)


def test_enum_defaults_distinguish_stdlib_indexes_from_user_state() -> None:
    class Mode(Enum):
        DENSE = "dense"

    class Scale(IntEnum):
        UNIT = 1

    class UserMeta(EnumMeta):
        pass

    class Stateful(Enum, metaclass=UserMeta):
        DENSE = "dense"

    @dataclass
    class Output:
        mode: Mode = Mode.DENSE
        scale: Scale = Scale.UNIT

    assert not _class_has_unisolated_state(Output)
    setattr(Output, "extra_mode", Stateful.DENSE)
    assert _class_has_unisolated_state(Output)
