"""Lower parsed PTX into one native register program for the audit passes."""

from __future__ import annotations

import math
import re
from typing import Any, TypeAlias

from proofline._native.ptx_registers import (
    Instruction,
    Operation,
    RegisterTrace,
    analyze,
)
from proofline.evidence._fp_bounds import _FP_FORMAT_PARAMS
from proofline.evidence.ptx.budgets import BUDGETS, AnalysisBudget
from proofline.evidence.ptx.operands import _extract_dst_regs, _mbar_keys_from_ins
from proofline.evidence.ptx.reader import (
    _decode_ptx_float_literal,
    _decode_ptx_int_literal,
)

_FAMILIES: dict[str, Operation] = {
    "ld_param": Operation.PARAMETER,
    "mov": Operation.MOVE,
    "cvta": Operation.ADDRESS,
    "elect": Operation.ELECTION,
    "vote": Operation.VOTE,
    "fp_testp": Operation.TEST,
    "setp": Operation.COMPARE,
    "mbar_try_wait": Operation.WAIT,
    "mbar_test_wait": Operation.WAIT,
    "selp": Operation.SELECT,
    "bitop": Operation.BIT,
    "int32_mul": Operation.MULTIPLY,
    "int32_add": Operation.ADD,
    "int64_arith": Operation.ARITHMETIC,
    "cvt": Operation.CONVERT,
    "fp_max": Operation.MAXIMUM,
    "fp_sub": Operation.SUBTRACT,
    "fp_add": Operation.FLOAT,
    "fp_mul": Operation.FLOAT,
    "fp_fma": Operation.FLOAT,
    "fp_div": Operation.FLOAT,
    "fp_approx": Operation.FLOAT,
    "fp_rcp": Operation.FLOAT,
    "fp_sqrt": Operation.FLOAT,
    "fp_min": Operation.FLOAT,
}

_PARAMETER = re.compile(
    r"\[\s*([%$A-Za-z_][%$A-Za-z0-9_]*)\s*(?:([+-])\s*(0[xX][0-9a-fA-F]+|\d+))?\s*\]"
)
_NAMES = re.compile(r"[%$A-Za-z_][%$A-Za-z0-9_]*")
_Parsed: TypeAlias = dict[str, Any]


def _pointer(
    family: str, opcode: str, operands: list[str]
) -> tuple[str, int | None] | None:
    if family not in ("ld_param", "ld_global", "ld_shared", "ld_generic"):
        return None
    if not (
        ".u64" in opcode
        or ".b64" in opcode
        or ".s64" in opcode
        or (family == "ld_param" and ".u32" in opcode)
    ):
        return None
    if family == "ld_param" and len(operands) >= 2:
        match: re.Match[str] | None = _PARAMETER.search(operands[1])
        if match:
            magnitude: int = (_decode_ptx_int_literal(match[3]) or 0) if match[3] else 0
            return f"<param:{match[1]}>", -magnitude if match[2] == "-" else magnitude
    return "<unknown_shared>", None


def reaching_definitions(
    cfg: _Parsed,
    known_shared: set[str],
    *,
    maxntid: int | None = None,
    launch_dims: tuple[int, int, int] | None = None,
) -> RegisterTrace:
    """Capture token identities once; the native fixed point owns all transfers and joins."""
    instructions: list[_Parsed] = [
        ins for block in cfg["blocks"] for ins in block["insns"]
    ]
    code: list[Instruction] = []
    integers: dict[str, int] = {}
    floats: dict[str, tuple[float, str]] = {}
    names: dict[str, list[str]] = {}
    for ins in instructions:
        family: str = ins["family"]
        op: Operation = _FAMILIES.get(family, Operation.KILL)
        opcode: str = ins["opcode"].lower()
        operands: list[str] = ins["operands"]
        destinations: list[str] = _extract_dst_regs(ins, known_shared)
        if destinations and op in (Operation.TEST, Operation.COMPARE):
            # Keep suppressed slots: p|_ and _|p represent opposite predicates.
            destinations = [
                "" if d.strip() == "_" else d.strip() for d in operands[0].split("|")
            ]
        sources: list[str] = [token.strip() for token in operands[1:]]
        if op == Operation.COMPARE and len(sources) >= 3 and sources[2].startswith("!"):
            sources[2] = "!" + sources[2][1:].strip()
        pred: str | None = ins["pred"]
        reads: list[str] = [pred] if pred else []
        for token in operands:
            if token not in names:
                names[token] = _NAMES.findall(token)
                if token and token[0] in "0123456789-+.":
                    integer: int | None = _decode_ptx_int_literal(token)
                    if integer is not None:
                        integers[token.strip()] = integer
                    else:
                        value: float | None = _decode_ptx_float_literal(token)
                        if value is not None:
                            floats[token.strip()] = (
                                value,
                                value.hex() if math.isfinite(value) else str(value),
                            )
            reads.extend(names[token])
        code.append(
            Instruction(
                op,
                opcode,
                destinations,
                sources,
                reads,
                pred is not None,
                _pointer(family, opcode, operands),
            )
        )

    budget: AnalysisBudget = BUDGETS["analysis"]
    trace: RegisterTrace = analyze(
        cfg["_program"],
        code,
        [ins["line"] for ins in instructions],
        integers,
        floats,
        known_shared,
        _FP_FORMAT_PARAMS["fp32"]["min_normal"],
        maxntid,
        launch_dims is None or max(launch_dims[1:]) <= 1,
        max(
            budget.reaching_min_steps,
            budget.reaching_steps_per_block * len(cfg["blocks"]),
        ),
        [
            (source, target, predicate, truth)
            for (source, target), (predicate, truth, _) in cfg["edge_conds"].items()
        ]
        if cfg["loops"]
        else [],
    )
    # The predicate points at its defining instruction. Resolve bracket syntax
    # once after convergence, preserving the reporting vocabulary of wait keys.
    for register in trace.ready:
        site: int = register["pred_info"][1]
        wait: _Parsed = instructions[site]
        register["pred_info"] = (
            "mbar_ready",
            _mbar_keys_from_ins(wait, trace.inputs.get(site, {}), known_shared),
            wait["family"],
        )
    return trace
