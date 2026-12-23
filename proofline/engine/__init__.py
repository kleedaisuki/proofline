"""Compile declarative cost models and execute native solver programs."""

from typing import TYPE_CHECKING, Any

from .expression import Expression, compile_expression, expression_names
from .schema import program_schema

if TYPE_CHECKING:
    from .program import CompiledProgram, compile_program, solve

__all__ = [
    "CompiledProgram",
    "Expression",
    "compile_expression",
    "compile_program",
    "expression_names",
    "program_schema",
    "solve",
]


def __getattr__(name: str) -> Any:
    # Formula users include device and format catalogs. Link the higher-level
    # program frontend only once those policies are actually requested.
    if name in {"CompiledProgram", "compile_program", "solve"}:
        from . import program

        obj: Any = getattr(program, name)
        globals()[name] = obj
        return obj
    raise AttributeError(name)
