"""Decode stable PTX site facts and render the native synchronization witnesses."""

from __future__ import annotations

from typing import Any

from proofline._native.ptx_sync import (
    GuardedEdge,
    Hazard,
    Leader,
    Predicate,
    SharedAccess,
    SyncFinding,
    SyncOp,
    SyncReport,
    SyncSite,
)
from proofline._native.ptx_sync import check_synchronization as _analyze
from proofline.evidence.ptx.audit_context import AuditContext
from proofline.evidence.ptx.budgets import BUDGETS, AnalysisBudget
from proofline.evidence.ptx.guards import (
    _classify_cta_unique_guard,
    _is_statically_dead_guard,
)
from proofline.evidence.ptx.intervals import endpoint_rank
from proofline.evidence.ptx.operands import (
    _access_width_bytes,
    _extract_dst_regs,
    _extract_reg_tokens,
    _extract_src_regs,
    _mbar_keys_from_ins,
    _parse_bracket_operand,
)
from proofline.evidence.ptx.reader import _decode_ptx_int_literal

_FAMILIES: dict[str, SyncOp] = {
    "mbar_init": SyncOp.MbarInit,
    "mbar_inval": SyncOp.MbarInval,
    "fence_mbar_init": SyncOp.Publish,
    "mbar_arrive": SyncOp.MbarArrive,
    "mbar_expect_tx": SyncOp.MbarArrive,
    "mbar_try_wait": SyncOp.MbarWait,
    "mbar_test_wait": SyncOp.MbarWait,
    "cp_async_mbar_arrive": SyncOp.MbarWait,
    "cluster_arrive": SyncOp.ClusterArrive,
    "cluster_wait": SyncOp.ClusterWait,
    "bar_sync": SyncOp.Barrier,
    "st_shared": SyncOp.Write,
    "cp_async": SyncOp.AsyncCopy,
    "ld_shared": SyncOp.Read,
    "atomic": SyncOp.Read,
    "st_bulk": SyncOp.Bulk,
    "tma_load": SyncOp.TmaLoad,
    "tma_store": SyncOp.TmaStore,
    "fence_proxy_async": SyncOp.SharedFence,
    "wgmma_mma": SyncOp.Wgmma,
    "wgmma_commit": SyncOp.Commit,
    "wgmma_wait": SyncOp.Wait,
    "wgmma_fence": SyncOp.WgmmaFence,
    "tcgen_ld": SyncOp.Load,
    "tcgen_st": SyncOp.Store,
    "tcgen_wait_ld": SyncOp.WaitLoad,
    "tcgen_wait_st": SyncOp.WaitStore,
    "tcgen_commit": SyncOp.TcgenCommit,
    "tcgen_mma": SyncOp.TcgenMma,
}
_LEADERS: dict[str, Leader] = {
    "dead": Leader.Dead,
    "proven": Leader.Proven,
    "violated": Leader.Violated,
    "1d_assumed": Leader.Assumed1D,
}
_Key = tuple[str, int | None]
_Target = tuple[str, int | None, bool, int | None]
_UNKNOWN: _Target = ("<unknown_shared>", None, False, None)


def _shared_accesses(
    ctx: AuditContext, ins: dict[str, Any], env: dict[str, dict[str, Any]]
) -> tuple[set[_Target], int]:
    family: str = ins["family"]
    op: str = ins["opcode"].lower()
    operands: list[str] = ins["operands"]
    width: int = _access_width_bytes(op)
    operand: str | None = None
    if family == "ld_shared" and len(operands) >= 2:
        operand = operands[1]
    elif family in ("st_shared", "cp_async", "st_bulk", "tma_load"):
        if family == "st_bulk":
            size: int | None = (
                _decode_ptx_int_literal(operands[1]) if len(operands) >= 2 else None
            )
            width = size if size and size > 0 else 128
        elif family == "tma_load":
            width = 128
        if not operands:
            return (set() if family == "tma_load" else {_UNKNOWN}), width
        operand = operands[0]
    elif family == "atomic" and ".shared" in op:
        operand = next((o for o in operands if "[" in o), None)
    elif family == "tma_store" and len(operands) >= 2:
        operand = operands[1]
        width = (
            (_decode_ptx_int_literal(operands[2]) or 128) if len(operands) >= 3 else 128
        )
    elif family in ("wgmma_mma", "tcgen_mma", "tma_store"):
        descriptors: set[_Target] = set()
        for value in operands[1:]:
            for reg in _extract_reg_tokens(value, ctx.known_shared):
                descriptors.update(env.get(reg, {}).get("ptr_targets", ()))
        return descriptors or {_UNKNOWN}, 128
    if operand is None:
        return set(), width
    return set(_parse_bracket_operand(operand, env, ctx.known_shared)), max(width, 1)


class _Decoder:
    """Assign compact request-local IDs; the report retains original symbols."""

    def __init__(self, ctx: AuditContext) -> None:
        self.ctx: AuditContext = ctx
        # A plain instruction can only consume a pending async register tuple.
        # Avoid parsing every register operand for kernels with no such producer.
        self.track_registers: bool = any(
            ins["family"] in ("wgmma_mma", "tcgen_ld", "tcgen_st")
            for ins in ctx.reach_insns
        )
        self.other: SyncSite = SyncSite(SyncOp.Other)
        self.predicates: dict[_Key, int] = {}
        self.barriers: dict[_Key, int] = {}
        self.issuers: dict[tuple[Any, ...], int] = {}
        self.accesses: list[tuple[SyncSite, set[_Target], int]] = []

    def predicate(self, index: int, name: str, truth: bool) -> Predicate:
        facts: dict[str, Any] = self.ctx.ins_env_in.get(index, {}).get(name, {})
        key: _Key = (name, facts.get("def_id"))
        return Predicate(
            self.predicates.setdefault(key, len(self.predicates)),
            truth,
            key[1] is not None,
            facts.get("tid_kind") == "cta_uniform",
        )

    def site(self, ins: dict[str, Any]) -> SyncSite:
        ctx: AuditContext = self.ctx
        family: str = ins["family"]
        if not self.track_registers and family not in _FAMILIES:
            return self.other
        i: int = ins["idx"]
        effective: list[dict[str, Any]] = ctx.eff_guards_by_idx.get(i, [])
        if _is_statically_dead_guard(effective):
            return SyncSite(SyncOp.Dead)
        kind: SyncOp = _FAMILIES.get(family, SyncOp.Other)
        if family == "fence_proxy_async":
            op: str = ins["opcode"].lower()
            if ".global" in op and ".shared" not in op:
                kind = SyncOp.Other
        env: dict[str, dict[str, Any]] = ctx.ins_env_in.get(i, {})
        operands: list[str] = ins["operands"]
        site: SyncSite = SyncSite(kind)
        guard: str | None = ins["pred"]
        if guard:
            site.guard = self.predicate(i, guard, not ins["pred_neg"])
        shared: set[str] = ctx.known_shared
        if self.track_registers:
            site.reads = _extract_src_regs(ins, shared)
            site.writes = _extract_dst_regs(ins, shared)

        if family.startswith("mbar_") or family == "cp_async_mbar_arrive":
            site.barriers = [
                self.barriers.setdefault(k, len(self.barriers))
                for k in _mbar_keys_from_ins(ins, env, shared)
            ]
            status, issuer = _classify_cta_unique_guard(
                effective, ctx.kernel.get("maxntid"), ctx.kernel.get("launch_dims")
            )
            site.leader = _LEADERS[status]
            if issuer is not None:
                site.issuer = self.issuers.setdefault(issuer, len(self.issuers))
            if family == "mbar_init":
                site.conditional_leader = any(
                    g["pred_info"][0] == "cta_leader_cond" for g in effective
                )
                if guard:
                    selector: str = env.get(guard, {}).get("pred_info", ("unknown",))[0]
                    site.thread_selector = (
                        selector in ("cta_leader", "warp_elect") and not ins["pred_neg"]
                    )
        elif family == "bar_sync":
            site.full_barrier = ctx.is_full_barrier(ins)
        elif family == "wgmma_wait" and operands:
            # Age saturates at eight; larger immediates retain every age.
            site.keep = min(9, max(0, _decode_ptx_int_literal(operands[0]) or 0))
        elif family == "tcgen_st" and len(operands) >= 2:
            site.pending = _extract_reg_tokens(operands[1], shared)
        elif family in ("wgmma_mma", "tcgen_ld") and operands:
            regs: list[str] = _extract_reg_tokens(operands[0], shared)
            if family == "wgmma_mma" and len(operands) >= 2 and "{" in operands[1]:
                regs.extend(_extract_reg_tokens(operands[1], shared))
            site.pending = regs
        if family in (
            "ld_shared",
            "st_shared",
            "atomic",
            "st_bulk",
            "tma_load",
            "tma_store",
            "wgmma_mma",
            "tcgen_mma",
            "cp_async",
        ):
            targets, width = _shared_accesses(ctx, ins, env)
            if targets:
                self.accesses.append((site, targets, width))
        return site

    def resolve_intervals(self) -> None:
        # Preserve half-open overlap for arbitrarily large PTX integer literals.
        rank: dict[int, int] = endpoint_rank(
            (off, width)
            for _, targets, width in self.accesses
            for _, off, _, _ in targets
        )
        for site, targets, width in self.accesses:
            site.accesses = [
                SharedAccess(
                    name,
                    None if off is None else (rank[off], rank[off + width]),
                    relative,
                )
                for name, off, relative, _ in targets
            ]


def check_synchronization(ctx: AuditContext) -> None:
    decoder: _Decoder = _Decoder(ctx)
    cfg: dict[str, Any] = ctx.kernel["cfg"]
    sites: list[SyncSite] = [decoder.site(ins) for ins in ctx.kernel["instructions"]]
    decoder.resolve_intervals()
    edges: list[GuardedEdge] = [
        GuardedEdge(a, b, decoder.predicate(i, p, bool(truth)))
        for (a, b), (p, truth, i) in cfg.get("edge_conds", {}).items()
    ]
    budget: AnalysisBudget = BUDGETS["analysis"]
    steps: int = max(
        budget.sync_min_steps, budget.sync_steps_per_block * len(cfg["blocks"])
    )
    report: SyncReport = _analyze(
        ctx.program, sites, edges, ctx.kernel.get("maxntid") == 1, steps
    )
    if not report.converged:
        ctx.report.complete = False
        ctx.report.budget_exhausted = True
        ctx.report.add(
            "PTX-ANALYSIS-INCOMPLETE",
            "budget_exhausted",
            "medium",
            ctx.kernel["line"],
            "Synchronization dataflow worklist did not converge within step budget; kernel cannot be certified clean.",
            instr_idx=-1,
            detail_key="sync_worklist",
        )
        return
    keys: list[_Key] = list(decoder.barriers)
    for finding in report.findings:
        _render(ctx, finding, keys)


def _render(ctx: AuditContext, finding: SyncFinding, keys: list[_Key]) -> None:
    insns: list[dict[str, Any]] = ctx.kernel["instructions"]
    idx: int = finding.site
    ins: dict[str, Any] = insns[idx]
    ln: int = ins["line"]
    hazard: Hazard = finding.hazard
    origin: int = finding.origin if finding.origin is not None else -1
    source_line: int | str = insns[origin]["line"] if origin >= 0 else "unknown"
    overlap_r: list[str] = finding.registers
    if finding.barrier is not None:
        mk: _Key = keys[finding.barrier]
    if hazard == Hazard.LoadUse:
        ctx.report.add(
            "PTX-TCGEN05-WAIT",
            "sync_async_hazard",
            "high",
            ln,
            f"Instruction '{ins['opcode']}' accesses tcgen05.ld register(s) {overlap_r} before `tcgen05.wait::ld`.",
            instr_idx=idx,
            detail_key=f"ld_reg:{origin}",
            reference="FA4 #3208/#3261",
        )
    elif hazard == Hazard.LoadSync:
        ctx.report.add(
            "PTX-TCGEN05-WAIT",
            "sync_async_hazard",
            "high",
            ln,
            f"'{ins['opcode']}' executes with pending `tcgen05.ld` (from line {source_line}) without `tcgen05.wait::ld`.",
            instr_idx=idx,
            detail_key=f"ld_sync:{origin}",
            reference="FA4 #3208/#3261",
        )
    elif hazard == Hazard.StoreClobber:
        ctx.report.add(
            "PTX-TCGEN05-WAIT",
            "sync_async_hazard",
            "high",
            ln,
            f"Instruction '{ins['opcode']}' overwrites tcgen05.st source register(s) {overlap_r} before `tcgen05.wait::st`.",
            instr_idx=idx,
            detail_key=f"st_clob:{origin}",
            reference="FA4 #3262",
        )
    elif hazard == Hazard.StoreSync:
        ctx.report.add(
            "PTX-TCGEN05-WAIT",
            "sync_async_hazard",
            "high",
            ln,
            f"'{ins['opcode']}' executes with pending `tcgen05.st` (from line {source_line}) without `tcgen05.wait::st`.",
            instr_idx=idx,
            detail_key=f"st_sync:{origin}",
            reference="FA4 #3262",
        )
    elif hazard == Hazard.WgmmaUse:
        ctx.report.add(
            "PTX-WGMMA-WAIT",
            "sync_async_hazard",
            "high",
            ln,
            f"Instruction '{ins['opcode']}' accesses in-flight `wgmma.mma_async` operand register(s) {overlap_r} without `wgmma.commit_group` + `wgmma.wait_group`.",
            instr_idx=idx,
            detail_key=f"wgmma_reg:{origin}",
            reference="arXiv:2612.05654 §4.1",
        )
    elif hazard == Hazard.WgmmaSync:
        ctx.report.add(
            "PTX-WGMMA-WAIT",
            "sync_async_hazard",
            "high",
            ln,
            f"Barrier/release '{ins['opcode']}' executes while `wgmma.mma_async` (line {source_line}) is still in flight.",
            instr_idx=idx,
            detail_key=f"wgmma_sync:{origin}",
            reference="arXiv:2612.05654 §4.1",
        )
    elif hazard == Hazard.Bulk:
        ctx.report.add(
            "PTX-STBULK-SYNC",
            "sync_async_hazard",
            "high",
            ln,
            f"'{ins['opcode']}' accesses shared region overlapping pending `st.bulk` (line {source_line}) without intervening barrier/fence.",
            instr_idx=idx,
            detail_key=f"stbulk:{origin}",
            reference="TileLang #2699/#2703",
        )
    elif hazard == Hazard.NonUnique:
        ctx.report.add(
            "PTX-MBAR-INIT",
            "sync_mbarrier",
            "high",
            ln,
            "`mbarrier.init` is not guarded by a CTA-unique leader over all CTA dimensions (x,y,z).",
            instr_idx=idx,
            detail_key="not_cta_unique",
            reference="FA4 #3197",
        )
    elif hazard == Hazard.DeadInit:
        ctx.report.add(
            "PTX-MBAR-INIT",
            "sync_mbarrier",
            "high",
            ln,
            "`mbarrier.init` guard evaluates statically to False (zero threads initialize the mbarrier).",
            instr_idx=idx,
            detail_key="dead_init",
            reference="FA4 #3197",
        )
    elif hazard == Hazard.Assumed1D:
        ctx.report.complete = False
        ctx.report.add(
            "PTX-MBAR-LAUNCH-ASSUMPTION",
            "sync_mbarrier",
            "medium",
            ln,
            "`mbarrier.init` guards only 1D `tid.x==0` / warp-0 without `.reqntid`/`.maxntid`; CTA-uniqueness requires a 1D launch (`ntid.y == ntid.z == 1`).",
            instr_idx=idx,
            detail_key="1d_launch_assumption",
            reference="FA4 #3197",
        )
    elif hazard == Hazard.Reinit:
        ctx.report.add(
            "PTX-MBAR-INIT",
            "sync_mbarrier",
            "high",
            ln,
            f"`mbarrier.init` re-initializes already active mbarrier {mk[0]} without intervening `mbarrier.inval`.",
            instr_idx=idx,
            detail_key=f"reinit:{mk}",
            reference="FA4 #3197",
        )
    elif hazard == Hazard.Uninitialized:
        ctx.report.add(
            "PTX-MBAR-INIT",
            "sync_mbarrier",
            "high",
            ln,
            f"'{ins['opcode']}' uses mbarrier '{mk[0]}' on a path without guaranteed prior `mbarrier.init`.",
            instr_idx=idx,
            detail_key=f"uninit:{mk}",
            reference="PTX-05 / FA4 #3197",
        )
    elif hazard == Hazard.Unpublished:
        ctx.report.add(
            "PTX-MBAR-INIT",
            "sync_mbarrier",
            "high",
            ln,
            f"'{ins['opcode']}' uses mbarrier '{mk[0]}' across non-initializer threads without CTA publication (`bar.sync` / `fence.mbarrier_init`).",
            instr_idx=idx,
            detail_key=f"unpub:{mk}",
            reference="PTX-05 / FA4 #3197",
        )
    elif hazard == Hazard.Nested:
        ctx.report.add(
            "PTX-CLUSTER-NESTED",
            "sync_cluster",
            "high",
            ln,
            "Nested `barrier.cluster.arrive` reached before a matching `barrier.cluster.wait`.",
            instr_idx=idx,
            detail_key="nested",
            reference="FA4 #3264",
        )
    elif hazard == Hazard.Proxy:
        ctx.report.add(
            "PTX-FENCE-PROXY",
            "sync_proxy_fence",
            "high",
            ln,
            f"Async engine op '{ins['opcode']}' consumes generic shared write from line {source_line} without shared-space `fence.proxy.async`.",
            instr_idx=idx,
            detail_key=f"proxy:{origin}",
            reference="FA4 #3260",
        )
