"""Project PTX sites into a native shared-memory audit and render its witnesses."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

from proofline._native.ptx_memory import (
    LaneCollision,
    LaneFootprint,
    MemoryEvent,
    MemoryFinding,
    MemoryOp,
    MemoryReport,
    MemorySite,
    MemoryTarget,
)
from proofline._native.ptx_memory import check_shared_memory as _audit
from proofline._native.ptx_registers import LaneBits
from proofline._native.ptx_sync import SharedAccess
from proofline.evidence.ptx.audit_context import AuditContext
from proofline.evidence.ptx.budgets import BUDGETS, AnalysisBudget
from proofline.evidence.ptx.guards import (
    _classify_cta_unique_guard,
    _is_statically_dead_guard,
)
from proofline.evidence.ptx.intervals import endpoint_rank
from proofline.evidence.ptx.operands import (
    _COMMUTATIVE_ATOMIC_OPS,
    _access_width_bytes,
    _base_displacement,
    _eval_operand_val,
    _parse_bracket_operand,
)
from proofline.evidence.ptx.reader import _decode_ptx_int_literal

_Target = tuple[str, int | None, bool, int | None]
_Key = tuple[Any, ...]


@dataclass(frozen=True, slots=True)
class _Access:
    instruction: int
    op: MemoryOp
    targets: frozenset[_Target] = frozenset()
    width: int = 0
    single_thread: bool = False
    issuer: int | None = None
    value: int | None = None
    reduction: str | None = None
    arms: tuple[tuple[int, bool], ...] = ()
    footprint: LaneFootprint | None = None

    def project(self, ranks: dict[int, int]) -> MemorySite:
        return MemorySite(
            self.instruction,
            self.op,
            [
                MemoryTarget(
                    SharedAccess(
                        symbol,
                        None
                        if offset is None
                        else (ranks[offset], ranks[offset + self.width]),
                        private,
                    ),
                    stride,
                    self.footprint,
                )
                for symbol, offset, private, stride in self.targets
            ],
            self.width,
            self.single_thread,
            self.issuer,
            self.value,
            self.reduction,
            self.arms,
        )


def _access(
    ctx: AuditContext,
    ins: dict[str, Any],
    issuers: dict[_Key, int],
    values: dict[_Key, int],
) -> _Access | None:
    family: str = ins["family"]
    op: str = ins["opcode"].lower()
    operands: list[str] = ins["operands"]
    index: int = ins["idx"]
    guards: list[dict[str, Any]] = ctx.eff_guards_by_idx[index]
    env: dict[str, dict[str, Any]] = ctx.ins_env_in.get(index, {})
    shared: set[str] = ctx.known_shared
    maximum: int | None = ctx.kernel.get("maxntid")
    dims: tuple[int, int, int] | None = ctx.kernel.get("launch_dims")
    address: str | None
    value: _Key | None = None
    reduction: str | None = None
    kind: MemoryOp
    if family == "ld_shared" and len(operands) >= 2:
        kind, address = MemoryOp.Load, operands[1]
    elif family == "st_shared" and len(operands) >= 2:
        kind, address = MemoryOp.Store, operands[0]
        value = _eval_operand_val(operands[1], env, shared).get("val_sig")
    elif family == "atomic" and ".shared" in op:
        kind = MemoryOp.Atomic
        address = next((token for token in operands if "[" in token), None)
        if any(c in op for c in _COMMUTATIVE_ATOMIC_OPS):
            fields: list[str] = op.split(".")
            reduction = fields[2] if len(fields) > 2 else ""
    else:
        return None

    if not address or _is_statically_dead_guard(guards):
        return None
    targets: frozenset[_Target] = _parse_bracket_operand(
        address, env, shared, maxntid=maximum, launch_dims=dims
    ) or frozenset({("<unknown_shared>", None, False, None)})
    status, issuer = _classify_cta_unique_guard(guards, maximum, dims)
    single: bool = maximum == 1 or status in ("proven", "1d_assumed")
    if maximum == 1:
        issuer = ("singleton_cta",)
    elif single and issuer is None:
        elections: tuple[tuple[str, int], ...] = tuple(
            (guard["pred"], guard["def_id"])
            for guard in guards
            if guard["pred_info"][0] == "warp_elect"
            and guard["truth"]
            and guard["def_id"] is not None
        )
        if elections:
            issuer = ("warp_elect", elections)

    arms: tuple[tuple[int, bool], ...] = tuple(
        (guard["branch_bb"], guard["truth"])
        for guard in guards
        if guard["branch_bb"] is not None
        and guard["pred_info"][0] not in ("cta_uniform", "const_bool")
    )
    footprint: LaneFootprint | None = None
    required: tuple[int, int, int] | None = ctx.kernel.get("req_dims")
    if (
        required is not None
        and required[1:] == (1, 1)
        and 1 <= required[0] <= 1024
        and len(targets) == 1
        and address.startswith("[")
        and address.endswith("]")
        and any("shared_layout" in v for v in env.values())
    ):
        relative: tuple[str, int] | None = _base_displacement(address[1:-1].strip())
        if relative is not None:
            base, displacement = relative
            layout: LaneBits | None = env.get(base, {}).get("shared_layout")
            if layout is not None and -(1 << 31) <= displacement < 1 << 31:
                footprint = LaneFootprint(layout, required[0], displacement)
    return _Access(
        index,
        kind,
        targets,
        _access_width_bytes(op),
        single,
        issuers.setdefault(issuer, len(issuers)) if issuer is not None else None,
        values.setdefault(value, len(values)) if value is not None else None,
        reduction,
        arms,
        footprint,
    )


def _synchronizes(ctx: AuditContext, ins: dict[str, Any]) -> bool:
    family: str = ins["family"]
    if family not in (
        "cluster_wait",
        "bar_sync",
        "bar_warp_sync",
        "mbar_try_wait",
        "mbar_test_wait",
    ):
        return False
    i: int = ins["idx"]
    guards: list[dict[str, Any]] = ctx.eff_guards_by_idx[i]
    if ins["pred"] is not None or _is_statically_dead_guard(guards):
        return False
    if family == "bar_sync":
        return ctx.is_full_barrier(ins)
    if family == "bar_warp_sync":
        # A full-mask warp barrier covers the CTA only on single-warp launches.
        upper: int | None = ctx.kernel.get("maxntid") or ctx.kernel.get("reqntid")
        if upper is None or upper > 32 or not ins["operands"]:
            return False
        if any(g["pred_info"][0] not in ("cta_uniform", "const_bool") for g in guards):
            return False
        operand: str = ins["operands"][0].strip()
        mask: int | None = _decode_ptx_int_literal(operand)
        if mask is None:
            mask = ctx.ins_env_in.get(i, {}).get(operand, {}).get("const_int")
        return mask is not None and mask & 0xFFFFFFFF == 0xFFFFFFFF
    return family == "cluster_wait" or i in ctx.wait_spin_waits


def check_shared_memory(ctx: AuditContext) -> list[dict[str, Any]]:
    rows: list[_Access] = []
    issuers: dict[_Key, int] = {}
    values: dict[_Key, int] = {}
    for ins in ctx.reach_insns:
        if _synchronizes(ctx, ins):
            rows.append(_Access(ins["idx"], MemoryOp.Barrier))
        else:
            access: _Access | None = _access(ctx, ins, issuers, values)
            if access is not None:
                rows.append(access)

    ranks: dict[int, int] = endpoint_rank(
        (offset, row.width) for row in rows for _, offset, _, _ in row.targets
    )
    budget: AnalysisBudget = BUDGETS["analysis"]
    limit: int = max(
        budget.race_min_steps, budget.race_steps_per_block * ctx.program.exit
    )
    result: MemoryReport = _audit(
        ctx.program, [r.project(ranks) for r in rows], min(limit, sys.maxsize)
    )
    kernel: dict[str, Any] = ctx.kernel
    if not result.converged:
        ctx.report.complete = False
        ctx.report.budget_exhausted = True
        ctx.report.add(
            "PTX-ANALYSIS-INCOMPLETE",
            "budget_exhausted",
            "medium",
            kernel["line"],
            "Shared-memory race worklist did not converge within step budget.",
            instr_idx=-1,
            detail_key="smem_worklist",
        )

    exemptions: list[dict[str, Any]] = []
    instructions: list[dict[str, Any]] = kernel["instructions"]
    symbols: dict[int, str] = {
        row.instruction: next(iter(row.targets))[0] for row in rows if row.footprint is not None
    }
    witness: MemoryFinding
    for witness in result.findings:
        ins = instructions[witness.instruction]
        if witness.event == MemoryEvent.Reduction:
            exemptions.append(
                {
                    "pattern": "commutative_atomic_reduction",
                    "line": ins["line"],
                    "detail": f"Commutative atomic '{ins['opcode']}' on shared memory.",
                }
            )
            continue
        if witness.event == MemoryEvent.SameValue:
            exemptions.append(
                {
                    "pattern": "same_value_store",
                    "line": ins["line"],
                    "detail": f"Uniform/constant value store '{ins['opcode']}' on shared memory.",
                }
            )
            continue
        reference: str = "TileOPs #1584/#1727"
        key: str
        message: str
        if witness.previous is None:
            key = "self_waw"
            message = f"Multi-thread WAW data race: '{ins['opcode']}' writes thread-varying values to shared memory without lane-private indexing."
        else:
            prev: dict[str, Any] = instructions[witness.previous]
            direction: str = witness.event.name
            if witness.phase is None:
                key = f"{direction}:{witness.previous}"
                message = f"Unordered {direction} shared-memory data race between line {prev['line']} ('{prev['opcode']}') and line {ins['line']} ('{ins['opcode']}') with no CTA barrier."
            else:
                reference = "PTX-13 / TileOPs #1584"
                key = f"xbranch_{direction}:{witness.previous}"
                message = f"Cross-warp concurrent {direction} shared-memory race across warp-specialized branches (line {prev['line']} vs line {ins['line']}) in CTA phase {witness.phase}."
        hit: LaneCollision | None = witness.collision
        counterexample: dict[str, Any] | None = None
        if hit is not None:
            symbol: str = symbols[witness.instruction]
            counterexample = {
                "solver": "lane_layout",
                "kind": "shared_byte_overlap",
                "symbol": symbol,
                "threads_x": kernel["req_dims"][0],
                "tid_x": [hit.first_thread, hit.second_thread],
                "byte_begin": hit.begin,
                "byte_end_exclusive": hit.end,
            }
            if witness.previous is None:
                message = (
                    f"Multi-thread WAW at '{ins['opcode']}': "
                    "the stored values are not proven equal."
                )
            message += (
                f" Threads {hit.first_thread} and {hit.second_thread} address "
                f"{symbol} bytes [{hit.begin}, {hit.end}) if both execute."
            )
        ctx.report.add(
            "PTX-SMEM-RACE",
            "data_race",
            "high",
            ins["line"],
            message,
            instr_idx=witness.instruction,
            detail_key=key,
            counterexample=counterexample,
            reference=reference,
        )
    return exemptions
