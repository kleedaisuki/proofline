"""Preserve materialized session fingerprints without evaluating PEP 649 resolvers."""

from __future__ import annotations

import dis
import types

from proofline.experiments.measurement.annotations import function_annotations


def fingerprint_annotations(fn: types.FunctionType) -> dict[str, object] | None:
    """Recover the same annotation records as legacy Python for inert name loads.

    CPython 3.14+ generates a resolver even for future-annotations strings. Older
    session digests used the resulting dictionary. Recognize constant entries and
    plain namespace references (e.g. torch.Tensor) directly. Custom evaluators,
    expressions, class descriptors and unknown bytecode stay deferred: the
    fingerprint walkers visit the resolver itself and its captured state.
    """
    stored: dict[str, object] | None = function_annotations(fn)
    if stored is not None:
        return stored
    thunk: object = getattr(fn, "__annotate__", None)
    if type(thunk) is not types.FunctionType or thunk.__code__.co_name != "__annotate__":
        return None
    instructions: list[dis.Instruction] = list(dis.get_instructions(thunk))
    # Match the CPython 3.14/3.15 format guard, including the branch target,
    # before interpreting the straight-line dictionary. A replacement resolver
    # named __annotate__ must not hide side effects before the return block.
    if instructions and instructions[0].opname == "COPY_FREE_VARS":
        instructions = instructions[1:]
    guard: tuple[str, ...] = (
        "RESUME",
        "LOAD_FAST_BORROW",
        "LOAD_SMALL_INT",
        "COMPARE_OP",
        "POP_JUMP_IF_FALSE",
        "NOT_TAKEN",
        "LOAD_COMMON_CONSTANT",
        "RAISE_VARARGS",
    )
    branch: int = len(guard)
    if (
        len(instructions) < branch + 2
        or tuple(op.opname for op in instructions[:branch]) != guard
        or instructions[4].argval != instructions[branch].offset
        or instructions[-2].opname != "BUILD_MAP"
        or instructions[-1].opname != "RETURN_VALUE"
    ):
        return None
    if type(thunk.__globals__) is not dict or type(thunk.__builtins__) is not dict:
        return None
    cells: dict[str, types.CellType] = dict(
        zip(thunk.__code__.co_freevars, thunk.__closure__ or ())
    )
    values: list[object] = []
    for op in instructions[branch:-2]:
        if op.opname == "LOAD_CONST" and type(op.argval) is str:
            values.append(op.argval)
        elif op.opname == "LOAD_DEREF" and op.argval == "__classdict__":
            try:
                values.append(cells[op.argval].cell_contents)
            except (KeyError, ValueError):
                return None
        elif op.opname in ("LOAD_GLOBAL", "LOAD_FROM_DICT_OR_GLOBALS"):
            local: object = (
                values.pop() if op.opname == "LOAD_FROM_DICT_OR_GLOBALS" and values else {}
            )
            if type(local) is not dict:
                return None
            for namespace in (local, thunk.__globals__, thunk.__builtins__):
                if op.argval in namespace:
                    values.append(namespace[op.argval])
                    break
            else:
                return None
        elif op.opname == "LOAD_ATTR" and values and type(values[-1]) is types.ModuleType:
            module: object = values.pop()
            attrs: object = object.__getattribute__(module, "__dict__")
            if type(attrs) is not dict or op.argval not in attrs:
                return None
            values.append(attrs[op.argval])
        else:
            return None
    if len(values) != 2 * (instructions[-2].arg or 0):
        return None
    result: dict[str, object] = {}
    for key, value in zip(values[::2], values[1::2]):
        if type(key) is not str:
            return None
        result[key] = value
    return result
