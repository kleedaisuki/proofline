"""Translate PTX operands to transaction facts and render native witnesses."""

from __future__ import annotations

from typing import Any, TypeAlias

from proofline._native import ptx_transactions as native
from proofline._native.ptx_transactions import Issue, Kind, Predicate
from proofline.evidence.ptx.audit_context import AuditContext
from proofline.evidence.ptx.guards import (
    _guard_issuer_multiplicity,
    _is_statically_dead_guard,
)
from proofline.evidence.ptx.operands import _mbar_keys_from_ins
from proofline.evidence.ptx.reader import _decode_ptx_int_literal

_Barrier: TypeAlias = tuple[str, int | None]
_Instruction: TypeAlias = dict[str, Any]
_Guard: TypeAlias = dict[str, Any]

_KINDS: dict[str, Kind] = {
    "mbar_init": Kind.INIT,
    "mbar_expect_tx": Kind.EXPECT,
    "mbar_arrive": Kind.ARRIVE,
    "cp_async_mbar_arrive": Kind.ARRIVE,
    "tcgen_commit": Kind.ARRIVE,
    "tma_load": Kind.DELIVER,
    "mbar_try_wait": Kind.WAIT,
    "mbar_test_wait": Kind.WAIT,
    "bar_sync": Kind.SYNC,
}


def _guard(guard: _Guard) -> native.Guard:
    info: tuple[Any, ...] = guard["pred_info"] or ("unknown",)
    kind: Predicate = Predicate.THREAD
    if info[0] == "cta_uniform":
        kind = Predicate.UNIFORM
    elif info[0] == "const_bool":
        kind = Predicate.CONSTANT
    return native.Guard(
        guard["pred"],
        guard["def_id"],
        guard["branch_bb"],
        bool(guard["truth"]),
        kind,
        info[0] == "const_bool" and bool(info[1]),
    )


def _operand(ctx: AuditContext, ins: _Instruction, kind: Kind) -> int | None:
    operands: list[str] = ins["operands"]
    opcode: str = ins["opcode"].lower()
    if kind == Kind.ARRIVE and (
        ins["family"] != "mbar_arrive" or len(operands) < 3 or "expect_tx" in opcode
    ):
        return 1
    if kind == Kind.DELIVER and (".tensor." in opcode or len(operands) < 4):
        return None
    if kind == Kind.WAIT and ".parity" not in opcode:
        return None
    slot: int = 1 if kind == Kind.INIT else 2
    if len(operands) <= slot:
        return None
    token: str = operands[slot].strip()
    literal: int | None = _decode_ptx_int_literal(token)
    if literal is not None:
        return literal
    return ctx.ins_env_in.get(ins["idx"], {}).get(token, {}).get("const_int")


def _project(ctx: AuditContext) -> tuple[list[native.Site], list[_Barrier]]:
    keys: dict[_Barrier, int] = {}
    sites: list[native.Site] = []
    ins: _Instruction
    for ins in ctx.reach_insns:
        kind: Kind | None = _KINDS.get(ins["family"])
        if kind is None:
            continue
        idx: int = ins["idx"]
        guards: list[_Guard] = ctx.eff_guards_by_idx[idx]
        if _is_statically_dead_guard(guards):
            continue
        if kind == Kind.SYNC:
            if ctx.is_full_barrier(ins):
                sites.append(native.Site(idx, kind, [], None, [], 0, 0))
            continue
        if kind == Kind.WAIT and idx not in ctx.wait_spin_waits:
            continue
        if (
            kind == Kind.DELIVER
            and "mbarrier" not in ins["opcode"].lower()
            and len(ins["operands"]) < 3
        ):
            continue
        barriers: frozenset[_Barrier] = _mbar_keys_from_ins(
            ins, ctx.ins_env_in.get(idx, {}), ctx.known_shared
        )
        ids: list[int] = [keys.setdefault(key, len(keys)) for key in barriers]
        lower: int = 0
        upper: int | None = 0
        if kind in (Kind.EXPECT, Kind.DELIVER, Kind.ARRIVE):
            lower, upper = _guard_issuer_multiplicity(
                guards,
                ctx.kernel.get("maxntid"),
                ctx.kernel.get("reqntid"),
                ctx.kernel.get("launch_dims"),
            )
        sites.append(
            native.Site(
                idx,
                kind,
                ids,
                _operand(ctx, ins, kind),
                [_guard(g) for g in guards],
                lower,
                upper,
            )
        )
    return sites, list(keys)


_PHASE_REF: str = "arXiv:2612.05654 §4.2"
_BYTE_REF: str = "PTX-15 / " + _PHASE_REF


def _render(ctx: AuditContext, keys: list[_Barrier], finding: native.Finding) -> None:
    ins: _Instruction = ctx.kernel["instructions"][finding.instruction]
    index: int | None = finding.barrier
    key: _Barrier = keys[index] if index is not None else ("<mbar>", None)
    label: str = key[0]
    issue: Issue = finding.issue
    code: str = "PTX-DANGLING-TX"
    reference: str = _BYTE_REF
    counterexample: dict[str, Any] | None = None
    message: str
    detail: str

    if issue == Issue.NO_TRANSFER:
        value: int | None = _operand(ctx, ins, Kind.EXPECT)
        message = f"`mbarrier.arrive.expect_tx` on '{label}' expects transaction bytes ({value}) with no reachable matching TMA `complete_tx` load."
        detail = f"no_tma:{key}"
        reference = "FA4 #3258"
    elif issue == Issue.RUNTIME_EXPECTED:
        code = "PTX-TX-UNPROVED"
        message = f"`mbarrier.arrive.expect_tx` on '{label}' uses a runtime expected byte count that cannot be statically matched against TMA completions."
        detail = f"exp_runtime_unproved:{key}"
    elif issue == Issue.RUNTIME_WAIT:
        code = "PTX-TX-UNPROVED"
        message = f"Blocking wait on '{label}' depends on runtime-descriptor TMA tensor load whose delivered byte count cannot be statically proved."
        detail = f"desc_unproved:{key}"
    elif issue == Issue.RUNTIME_DELIVERY:
        code = "PTX-TX-UNPROVED"
        message = f"mbarrier '{label}' expects transaction bytes, but matching TMA tensor descriptor byte count is runtime-dependent and unproved."
        detail = f"desc_unproved_global:{key}"
    elif issue in (Issue.UNPROVED_WAIT, Issue.UNPROVED_TOTAL):
        code = "PTX-TX-UNPROVED"
        message = f"Issuer multiplicity or CTA-uniform branches guarding TMA transactions on '{label}' could not be tightly bounded to prove byte balance."
        detail = (
            f"tx_unproved_wait:{key}"
            if issue == Issue.UNPROVED_WAIT
            else f"tx_unproved_global:{key}"
        )
    elif issue in (Issue.SHORTFALL, Issue.MISMATCH):
        mismatch: tuple[int, int] | None = finding.mismatch
        assert mismatch is not None
        expected, delivered = mismatch
        counterexample = {
            "mbarrier": label,
            "expected_bytes": expected,
            "delivered_bytes": delivered,
            "shortfall_bytes": expected - delivered,
        }
        if issue == Issue.SHORTFALL:
            message = f"mbarrier '{label}' expects {expected} bytes before blocking wait (line {ins['line']}), but a feasible execution path delivers only {delivered} bytes."
            detail = f"wait_shortfall:{key}"
        else:
            message = f"mbarrier '{label}' expects {expected} transaction bytes, but a feasible path delivers {delivered} bytes (shortfall/mismatch)."
            detail = f"byte_mismatch:{key}"
    else:
        reference = _PHASE_REF
        prefix: str = f"Blocking `{ins['opcode']}` on '{label}'"
        if issue == Issue.NO_PRODUCER:
            message = f"{prefix} has zero reachable producer arrivals/transactions (`Fed` violation)."
            detail = f"no_prod:{key}"
        elif issue == Issue.NO_EPOCH_PRODUCER:
            message = f"{prefix} has no reachable producer in or before its CTA epoch (`Fed` violation)."
            detail = f"unfed_wait_epoch:{label}"
        elif issue == Issue.AMBIGUOUS_PHASE:
            code = "PTX-MBAR-PHASE-UNPROVED"
            message = f"Preceding arrivals to '{label}' could not be bounded tightly enough to determine phase parity at `{ins['opcode']}`."
            detail = f"phase_unproved_prior:{label}"
        else:
            progress: tuple[int, int, int] | None = finding.progress
            assert progress is not None
            phase, required, arrived = progress
            if issue == Issue.MISSING_ARRIVALS:
                message = (
                    f"{prefix} (phase {phase}, parity {phase % 2}) requires {required - arrived} additional arrival(s) "
                    f"({arrived}/{required} arrived for this phase; no remaining same-epoch producer can reach it)."
                )
                detail = f"unfed_wait_epoch:{label}"
            elif issue == Issue.INSUFFICIENT_ARRIVALS:
                message = f"{prefix} requires {required} arrivals for phase {phase}, but at most {arrived} arrival(s) can reach it (`Fed` violation)."
                detail = f"unfed_wait_arrivals:{label}"
            elif issue == Issue.INSUFFICIENT_TOTAL:
                message = f"{prefix} requires {required} arrivals, but at most {arrived} can reach it (`Fed` violation)."
                detail = f"unfed_wait_arrivals:{label}"
            else:
                code = "PTX-MBAR-PHASE-UNPROVED"
                message = f"{prefix} requires {required} arrivals for phase {phase}, but static minimum reachable arrivals is {arrived} (conditional or unbounded issuer count)."
                detail = f"phase_unproved_arr:{label}"

    unproved: bool = finding.unproved
    if unproved:
        ctx.report.complete = False
    ctx.report.add(
        code,
        "sync_mbarrier_tx",
        "medium" if unproved else "high",
        ins["line"],
        message,
        instr_idx=finding.instruction,
        detail_key=detail,
        counterexample=counterexample,
        reference=reference,
    )


def check_transactions(ctx: AuditContext) -> dict[str, Any]:
    sites, keys = _project(ctx)
    spin_loops: list[int] = [
        i
        for i, loop in enumerate(ctx.kernel["cfg"]["loops"])
        if loop.get("is_wait_spin")
    ]
    audit: native.Audit = native.check(ctx.program, sites, spin_loops)
    for finding in audit.findings:
        _render(ctx, keys, finding)

    table: list[_Instruction] = ctx.kernel["instructions"]
    nodes: list[int] = audit.instructions
    cycle: int | None = audit.cycle_node
    ranks: dict[str, int] | None = None
    if cycle is None:
        ranks = {
            f"I{idx}_L{table[idx]['line']}:{table[idx]['family']}": rank
            for idx, rank in zip(nodes, audit.ranks, strict=True)
        }
    else:
        ins: _Instruction = table[nodes[cycle]]
        ctx.report.add(
            "PTX-NODE-RANK-CYCLE",
            "deadlock_cycle",
            "high",
            ins["line"],
            "Cyclic producer-consumer wait dependency detected by topological node-rank solver (`NoCycle` violation).",
            instr_idx=ins["idx"],
            detail_key="rank_cycle",
            reference="arXiv:2612.05654 §4.2 Fig. 10",
        )
    return {
        "nodes": len(nodes),
        "po_edges": audit.program_edges,
        "hb_edges": audit.dependency_edges,
        "acyclic": cycle is None,
        "node_ranks": ranks,
    }
