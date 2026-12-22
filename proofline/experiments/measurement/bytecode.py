"""Local-variable provenance and literal access in CPython bytecode (3.10+)."""

from __future__ import annotations

from collections.abc import Sequence
from dis import Instruction

# Borrowed loads differ only in reference ownership. Fused loads keep their
# stack order: for obj.attr = value, obj is the last value pushed.
LOCAL_LOADS: frozenset[str] = frozenset({"LOAD_FAST", "LOAD_FAST_BORROW", "LOAD_FAST_CHECK"})
DOUBLE_LOADS: frozenset[str] = frozenset(
    {"LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW"}
)


def receiver(instruction: Instruction, parameters: set[str]) -> str | None:
    operand: object = instruction.argval
    if instruction.opname in DOUBLE_LOADS or instruction.opname == "STORE_FAST_LOAD_FAST":
        if not isinstance(operand, tuple) or len(operand) != 2:
            return None
        operand = operand[1]
    elif instruction.opname not in LOCAL_LOADS:
        return None
    return operand if isinstance(operand, str) and operand in parameters else None


def assigned_locals(instructions: Sequence[Instruction]) -> set[str]:
    assigned: set[str] = set()
    instruction: Instruction
    for instruction in instructions:
        op: str = instruction.opname
        operand: object = instruction.argval
        if op in ("STORE_FAST", "DELETE_FAST", "LOAD_FAST_AND_CLEAR"):
            if isinstance(operand, str):
                assigned.add(operand)
        elif op in ("STORE_FAST_LOAD_FAST", "STORE_FAST_STORE_FAST") and isinstance(operand, tuple):
            # STORE_FAST_LOAD_FAST assigns only the first local.
            writes: tuple[object, ...] = operand[:1] if op == "STORE_FAST_LOAD_FAST" else operand
            assigned.update(name for name in writes if isinstance(name, str))
    return assigned


def literal_getattr(instructions: Sequence[Instruction], index: int) -> str | None:
    """Recognize getattr(variable, literal[, simple_default]) without evaluating it."""
    if index + 3 >= len(instructions):
        return None
    source: Instruction = instructions[index + 1]
    if source.opname not in LOCAL_LOADS and source.opname not in ("LOAD_DEREF", "LOAD_GLOBAL", "LOAD_NAME"):
        return None
    key: Instruction = instructions[index + 2]
    if key.opname != "LOAD_CONST" or not isinstance(key.argval, str):
        return None
    name: str = key.argval
    if not name or name.startswith("__"):
        return None
    cursor: int = index + 3
    default: Instruction = instructions[cursor]
    argc: int = 2
    if (
        default.opname in LOCAL_LOADS
        or default.opname in ("LOAD_CONST", "LOAD_DEREF", "LOAD_SMALL_INT")
        or (default.opname == "LOAD_COMMON_CONSTANT" and type(default.argval) in (type(None), int, bool, str))
        or (default.opname in ("BUILD_MAP", "BUILD_LIST", "BUILD_TUPLE") and default.arg == 0)
    ):
        cursor += 1
        argc = 3
    if cursor < len(instructions) and instructions[cursor].opname == "PRECALL":
        cursor += 1
    if cursor >= len(instructions):
        return None
    call: Instruction = instructions[cursor]
    return name if call.opname in ("CALL", "CALL_FUNCTION") and call.arg == argc else None
