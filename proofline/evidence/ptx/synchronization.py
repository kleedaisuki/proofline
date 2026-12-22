from __future__ import annotations

from collections import deque
from typing import Any

from proofline.evidence.ptx.audit_context import AuditContext
from proofline.evidence.ptx.budgets import BUDGETS, AnalysisBudget
from proofline.evidence.ptx.guards import (
    _add_lit_bounded,
    _classify_cta_unique_guard,
    _guard_lit_for_ins,
    _is_statically_dead_guard,
    _lits_consistent,
)
from proofline.evidence.ptx.operands import (
    _access_width_bytes,
    _extract_dst_regs,
    _extract_reg_tokens,
    _extract_src_regs,
    _mbar_keys_from_ins,
    _parse_bracket_operand,
    _target_sets_overlap,
)
from proofline.evidence.ptx.reader import _decode_ptx_int_literal


def check_synchronization(ctx: AuditContext) -> None:
    known_shared: set[str] = ctx.known_shared
    ins_env_in: dict[int, dict[str, dict[str, Any]]] = ctx.ins_env_in
    eff_guards_by_idx: dict[int, list[dict[str, Any]]] = ctx.eff_guards_by_idx
    kernel: dict[str, Any] = ctx.kernel
    insns: list[dict[str, Any]] = kernel["instructions"]
    cfg = kernel["cfg"]
    blocks = cfg["blocks"]
    succs = cfg["succs"]
    reachable: set[int] = cfg["reachable"]
    exit_id: int = cfg["exit_id"]
    maxntid: int | None = kernel.get("maxntid")
    launch_dims: tuple[int, int, int] | None = kernel.get("launch_dims")

    def _has_init_unpub(st_set: frozenset[Any]) -> bool:
        return any(isinstance(x, tuple) and x[0] == "init_unpub" for x in st_set)

    def _has_active_or_init(st_set: frozenset[Any]) -> bool:
        return ("published" in st_set) or ("active" in st_set) or _has_init_unpub(st_set)

    def _publish_mbar_set(st_set: frozenset[Any]) -> frozenset[Any]:
        if not _has_init_unpub(st_set):
            return st_set
        return frozenset(x for x in st_set if not (isinstance(x, tuple) and x[0] == "init_unpub")) | {"published"}

    # -----------------------------------------------------------------------
    # 2. Worklist-to-Fixpoint Predicate-Split Sync/Async Dataflow
    #    Covers: PTX-MBAR-INIT, PTX-FENCE-PROXY, PTX-TCGEN05-WAIT,
    #            PTX-WGMMA-WAIT, PTX-CLUSTER-NESTED, PTX-STBULK-SYNC
    # -----------------------------------------------------------------------

    def _empty_sync_state() -> dict[str, Any]:
        return {
            # cluster_pending: frozenset of (count in {0,1,2}, guard_lits)
            "cluster": frozenset({(0, frozenset())}),
            # dirty_smem: frozenset of (sym, off, width, guard_lits, ins_idx)
            "dirty_smem": frozenset(),
            # tcgen_ld: frozenset of (ins_idx, frozenset[dst_regs], guard_lits)
            "tcgen_ld": frozenset(),
            # tcgen_st: frozenset of (ins_idx, frozenset[src_regs], guard_lits)
            "tcgen_st": frozenset(),
            # wgmma_uncomm: frozenset of (ins_idx, frozenset[regs], guard_lits)
            "wgmma_uncomm": frozenset(),
            # wgmma_comm: frozenset of (age_capped_8, ins_idx, frozenset[regs], guard_lits)
            "wgmma_comm": frozenset(),
            # stbulk: frozenset of (sym, off, size_bytes, guard_lits, ins_idx)
            "stbulk": frozenset(),
            # mbar_life: dict[mbar_key, frozenset[{"uninit", "init", "active"}]]
            "mbar_life": {},
        }

    def _join_sync_state(s1: dict[str, Any], s2: dict[str, Any]) -> dict[str, Any]:
        cl = s1["cluster"] | s2["cluster"]
        if len(cl) > 24:
            # Sound widening: preserve max count without dropping pending arrival!
            cl = frozenset({(max(c for c, _ in cl), frozenset())})
        ds = s1["dirty_smem"] | s2["dirty_smem"]
        if len(ds) > 64:
            ds = frozenset({("<unknown_shared>", None, 1, frozenset(), -1)})
        sb = s1["stbulk"] | s2["stbulk"]
        if len(sb) > 64:
            sb = frozenset({("<unknown_shared>", None, 128, frozenset(), -1)})
        ml = dict(s1["mbar_life"])
        for mk, vs in s2["mbar_life"].items():
            ml[mk] = ml.get(mk, frozenset({"uninit"})) | vs
        # Ensure keys only in s1 also record `"uninit"` from s2!
        for mk in list(ml.keys()):
            if mk not in s2["mbar_life"]:
                ml[mk] = ml[mk] | {"uninit"}
        return {
            "cluster": cl,
            "dirty_smem": ds,
            "tcgen_ld": s1["tcgen_ld"] | s2["tcgen_ld"],
            "tcgen_st": s1["tcgen_st"] | s2["tcgen_st"],
            "wgmma_uncomm": s1["wgmma_uncomm"] | s2["wgmma_uncomm"],
            "wgmma_comm": s1["wgmma_comm"] | s2["wgmma_comm"],
            "stbulk": sb,
            "mbar_life": ml,
        }

    def _step_sync_ins(ins: dict[str, Any], st: dict[str, Any], *, report: bool) -> dict[str, Any]:
        fam = ins["family"]
        op = ins["opcode"].lower()
        ops = ins["operands"]
        idx = ins["idx"]
        ln = ins["line"]
        env = ins_env_in.get(idx, {})
        eff_g = eff_guards_by_idx.get(idx, [])
        # Skip ALL instruction effects and diagnostics when effective guard is statically dead (0 active threads)! (#83 P1)
        if _is_statically_dead_guard(eff_g):
            return st
        lit = _guard_lit_for_ins(ins, env)
        neg_lit = (lit[0], lit[1], not lit[2]) if lit is not None else None
        # Only CTA-uniform predicates denote mutually exclusive CTA executions for CTA-wide shared/st.bulk hazards! (#73 #13)
        lit_is_cta_uniform = (lit is not None) and (env.get(lit[0], {}).get("tid_kind") == "cta_uniform")
        cta_lit = lit if lit_is_cta_uniform else None
        neg_cta_lit = neg_lit if lit_is_cta_uniform else None

        cl = st["cluster"]
        ds = st["dirty_smem"]
        tld = st["tcgen_ld"]
        tst = st["tcgen_st"]
        wu = st["wgmma_uncomm"]
        wc = st["wgmma_comm"]
        sb = st["stbulk"]
        ml = dict(st["mbar_life"])

        def _lit_ok(existing_lits: frozenset[tuple[str, int | None, bool]]) -> bool:
            return lit is None or _lits_consistent(existing_lits, lit)

        def _cta_lit_ok(existing_lits: frozenset[tuple[str, int | None, bool]]) -> bool:
            return cta_lit is None or _lits_consistent(existing_lits, cta_lit)

        # ---- Check live TCGEN05.ld / TCGEN05.st hazards on EVERY instruction (PTX-09) ----
        src_regs = set(_extract_src_regs(ins, known_shared))
        dst_regs = set(_extract_dst_regs(ins, known_shared))
        all_touched_regs = src_regs | dst_regs

        if report and tld and fam != "tcgen_wait_ld":
            for t_idx, t_regs, t_lits in tld:
                if not _lit_ok(t_lits):
                    continue
                overlap_r = sorted(t_regs & all_touched_regs)
                if overlap_r:
                    ctx.report.add(
                        "PTX-TCGEN05-WAIT", "sync_async_hazard", "high", ln,
                        f"Instruction '{ins['opcode']}' accesses tcgen05.ld register(s) {overlap_r} before `tcgen05.wait::ld`.",
                        instr_idx=idx, detail_key=f"ld_reg:{t_idx}", reference="FA4 #3208/#3261",
                    )
                elif fam in ("bar_sync", "mbar_arrive", "mbar_expect_tx", "tcgen_commit", "tcgen_mma", "cluster_arrive"):
                    ctx.report.add(
                        "PTX-TCGEN05-WAIT", "sync_async_hazard", "high", ln,
                        f"'{ins['opcode']}' executes with pending `tcgen05.ld` (from line {insns[t_idx]['line']}) without `tcgen05.wait::ld`.",
                        instr_idx=idx, detail_key=f"ld_sync:{t_idx}", reference="FA4 #3208/#3261",
                    )

        if report and tst and fam != "tcgen_wait_st":
            for t_idx, t_regs, t_lits in tst:
                if not _lit_ok(t_lits):
                    continue
                # Same-warp `tcgen05.st` -> `tcgen05.ld` with disjoint register tuples is ISA-pipelined! (PTX-09)
                if fam == "tcgen_ld" and not (t_regs & all_touched_regs):
                    continue
                clobber_r = sorted(t_regs & dst_regs)
                if clobber_r:
                    ctx.report.add(
                        "PTX-TCGEN05-WAIT", "sync_async_hazard", "high", ln,
                        f"Instruction '{ins['opcode']}' overwrites tcgen05.st source register(s) {clobber_r} before `tcgen05.wait::st`.",
                        instr_idx=idx, detail_key=f"st_clob:{t_idx}", reference="FA4 #3262",
                    )
                elif fam in ("bar_sync", "mbar_arrive", "mbar_expect_tx", "tcgen_commit", "tcgen_mma", "cluster_arrive"):
                    ctx.report.add(
                        "PTX-TCGEN05-WAIT", "sync_async_hazard", "high", ln,
                        f"'{ins['opcode']}' executes with pending `tcgen05.st` (from line {insns[t_idx]['line']}) without `tcgen05.wait::st`.",
                        instr_idx=idx, detail_key=f"st_sync:{t_idx}", reference="FA4 #3262",
                    )

        # ---- Check live WGMMA accumulator & regA hazards on EVERY instruction (PTX-10) ----
        if report and (wu or wc) and fam not in ("wgmma_mma", "wgmma_commit", "wgmma_wait", "wgmma_fence"):
            live_wgmma: list[tuple[int, frozenset[str], frozenset[tuple[str, int | None, bool]]]] = (
                [(w_i, w_r, w_l) for w_i, w_r, w_l in wu]
                + [(w_i, w_r, w_l) for _, w_i, w_r, w_l in wc]
            )
            for w_idx, w_regs, w_lits in live_wgmma:
                if not _lit_ok(w_lits):
                    continue
                overlap_r = sorted(w_regs & all_touched_regs)
                if overlap_r:
                    ctx.report.add(
                        "PTX-WGMMA-WAIT", "sync_async_hazard", "high", ln,
                        f"Instruction '{ins['opcode']}' accesses in-flight `wgmma.mma_async` operand register(s) {overlap_r} without `wgmma.commit_group` + `wgmma.wait_group`.",
                        instr_idx=idx, detail_key=f"wgmma_reg:{w_idx}", reference="arXiv:2612.05654 §4.1",
                    )
                    break
                if fam in ("bar_sync", "mbar_arrive", "mbar_expect_tx", "cluster_arrive"):
                    ctx.report.add(
                        "PTX-WGMMA-WAIT", "sync_async_hazard", "high", ln,
                        f"Barrier/release '{ins['opcode']}' executes while `wgmma.mma_async` (line {insns[w_idx]['line']}) is still in flight.",
                        instr_idx=idx, detail_key=f"wgmma_sync:{w_idx}", reference="arXiv:2612.05654 §4.1",
                    )
                    break

        # ---- Check pending `st.bulk` against ALL overlapping accesses (PTX-12, #73 #13) ----
        if report and sb and fam in ("ld_shared", "st_shared", "tma_store", "tma_load", "wgmma_mma", "st_bulk", "atomic"):
            c_tgts: frozenset[tuple[str, int | None, bool, int | None]] = frozenset()
            c_w = _access_width_bytes(op)
            if fam == "ld_shared" and len(ops) >= 2:
                c_tgts = _parse_bracket_operand(ops[1], env, known_shared)
            elif fam in ("st_shared", "st_bulk") and ops:
                c_tgts = _parse_bracket_operand(ops[0], env, known_shared)
                if fam == "st_bulk" and len(ops) >= 2:
                    c_w = _decode_ptx_int_literal(ops[1]) or 128
            elif fam == "tma_store" and len(ops) >= 2:
                c_tgts = _parse_bracket_operand(ops[1], env, known_shared)
                c_w = _decode_ptx_int_literal(ops[2]) if len(ops) >= 3 else 128
                c_w = c_w or 128
            elif fam == "tma_load" and ops:
                c_tgts = _parse_bracket_operand(ops[0], env, known_shared)
                c_w = 128
            elif fam == "atomic" and ".shared" in op:
                for o in ops:
                    if "[" in o:
                        c_tgts = _parse_bracket_operand(o, env, known_shared)
                        break
            elif fam == "wgmma_mma":
                c_tgts = frozenset({("<unknown_shared>", None, False, None)})
            if c_tgts:
                for b_sym, b_off, b_sz, b_lits, b_idx in sb:
                    if b_idx == idx or not _cta_lit_ok(b_lits):
                        continue
                    if _target_sets_overlap(frozenset({(b_sym, b_off, False, None)}), b_sz, c_tgts, c_w):
                        ctx.report.add(
                            "PTX-STBULK-SYNC", "sync_async_hazard", "high", ln,
                            f"'{ins['opcode']}' accesses shared region overlapping pending `st.bulk` (line {insns[b_idx]['line']}) without intervening barrier/fence.",
                            instr_idx=idx, detail_key=f"stbulk:{b_idx}", reference="TileLang #2699/#2703",
                        )
                        break

        # ---- State transitions (with predicate splitting for PTX-06 & launch/issuer/param precision #73 #10/#11!) ----
        if fam == "mbar_init":
            mkeys = _mbar_keys_from_ins(ins, env, known_shared)
            uniq_status, init_sig = _classify_cta_unique_guard(eff_g, maxntid, launch_dims)
            has_cond_leader = any(g["pred_info"][0] == "cta_leader_cond" for g in eff_g)
            # Check whether direct `@p` predicate is solely an unconditional leader/elect thread-selector
            direct_is_thread_selector = False
            if lit is not None and not has_cond_leader:
                p_info = env.get(lit[0], {}).get("pred_info", ("unknown",))
                if p_info[0] in ("cta_leader", "warp_elect") and lit[2]:
                    direct_is_thread_selector = True
            if report:
                if uniq_status == "violated":
                    ctx.report.add(
                        "PTX-MBAR-INIT", "sync_mbarrier", "high", ln,
                        "`mbarrier.init` is not guarded by a CTA-unique leader over all CTA dimensions (x,y,z).",
                        instr_idx=idx, detail_key="not_cta_unique", reference="FA4 #3197",
                    )
                elif uniq_status == "dead":
                    ctx.report.add(
                        "PTX-MBAR-INIT", "sync_mbarrier", "high", ln,
                        "`mbarrier.init` guard evaluates statically to False (zero threads initialize the mbarrier).",
                        instr_idx=idx, detail_key="dead_init", reference="FA4 #3197",
                    )
                elif uniq_status == "1d_assumed":
                    ctx.report.complete = False
                    ctx.report.add(
                        "PTX-MBAR-LAUNCH-ASSUMPTION", "sync_mbarrier", "medium", ln,
                        "`mbarrier.init` guards only 1D `tid.x==0` / warp-0 without `.reqntid`/`.maxntid`; CTA-uniqueness requires a 1D launch (`ntid.y == ntid.z == 1`).",
                        instr_idx=idx, detail_key="1d_launch_assumption", reference="FA4 #3197",
                    )
                if uniq_status != "dead":
                    for mk in mkeys:
                        cur_l = ml.get(mk, frozenset({"uninit"}))
                        if _has_active_or_init(cur_l):
                            ctx.report.add(
                                "PTX-MBAR-INIT", "sync_mbarrier", "high", ln,
                                f"`mbarrier.init` re-initializes already active mbarrier {mk[0]} without intervening `mbarrier.inval`.",
                                instr_idx=idx, detail_key=f"reinit:{mk}", reference="FA4 #3197",
                            )
            if uniq_status != "dead":
                init_st: Any = "published" if (maxntid is not None and maxntid == 1) else ("init_unpub", init_sig)
                for mk in mkeys:
                    if (lit is None or direct_is_thread_selector) and not has_cond_leader:
                        ml[mk] = frozenset({init_st})
                    else:
                        ml[mk] = ml.get(mk, frozenset({"uninit"})) | {init_st}

        elif fam == "mbar_inval":
            mkeys = _mbar_keys_from_ins(ins, env, known_shared)
            for mk in mkeys:
                if lit is None:
                    ml[mk] = frozenset({"uninit"})
                else:
                    ml[mk] = ml.get(mk, frozenset({"uninit"})) | {"uninit"}

        elif fam == "fence_mbar_init":
            # `fence.mbarrier_init.release.cluster` publishes initialized mbarriers
            for mk in list(ml.keys()):
                ml[mk] = _publish_mbar_set(ml[mk])

        elif fam in ("mbar_arrive", "mbar_expect_tx", "mbar_try_wait", "mbar_test_wait", "cp_async_mbar_arrive"):
            mkeys = _mbar_keys_from_ins(ins, env, known_shared)
            _, cons_sig = _classify_cta_unique_guard(eff_g, maxntid, launch_dims)
            for mk in mkeys:
                cur_l = ml.get(mk, frozenset({"uninit"}))
                if report and "uninit" in cur_l:
                    ctx.report.add(
                        "PTX-MBAR-INIT", "sync_mbarrier", "high", ln,
                        f"'{ins['opcode']}' uses mbarrier '{mk[0]}' on a path without guaranteed prior `mbarrier.init`.",
                        instr_idx=idx, detail_key=f"uninit:{mk}", reference="PTX-05 / FA4 #3197",
                    )
                if report and _has_init_unpub(cur_l):
                    # Exempt ONLY when consumer is provably the EXACT SAME deterministic initializer thread! (#73 #10)
                    unpub_mismatch = any(
                        isinstance(st_i, tuple)
                        and st_i[0] == "init_unpub"
                        and (st_i[1] is None or cons_sig is None or st_i[1] != cons_sig)
                        for st_i in cur_l
                    )
                    if unpub_mismatch:
                        ctx.report.add(
                            "PTX-MBAR-INIT", "sync_mbarrier", "high", ln,
                            f"'{ins['opcode']}' uses mbarrier '{mk[0]}' across non-initializer threads without CTA publication (`bar.sync` / `fence.mbarrier_init`).",
                            instr_idx=idx, detail_key=f"unpub:{mk}", reference="PTX-05 / FA4 #3197",
                        )
                if "published" in cur_l:
                    ml[mk] = (cur_l - {"published"}) | {"active"}

        elif fam == "cluster_arrive":
            new_cl: set[tuple[int, frozenset[tuple[str, int | None, bool]]]] = set()
            for cnt, g_lits in cl:
                if lit is None:
                    if report and cnt >= 1:
                        ctx.report.add(
                            "PTX-CLUSTER-NESTED", "sync_cluster", "high", ln,
                            "Nested `barrier.cluster.arrive` reached before a matching `barrier.cluster.wait`.",
                            instr_idx=idx, detail_key="nested", reference="FA4 #3264",
                        )
                    new_cl.add((min(2, cnt + 1), g_lits))
                else:
                    # Taken path (predicate true)
                    if _lits_consistent(g_lits, lit):
                        if report and cnt >= 1:
                            ctx.report.add(
                                "PTX-CLUSTER-NESTED", "sync_cluster", "high", ln,
                                "Nested `barrier.cluster.arrive` reached before a matching `barrier.cluster.wait`.",
                                instr_idx=idx, detail_key="nested", reference="FA4 #3264",
                            )
                        new_cl.add((min(2, cnt + 1), _add_lit_bounded(g_lits, lit)))
                    # Skipped path (predicate false)
                    assert neg_lit is not None
                    if _lits_consistent(g_lits, neg_lit):
                        new_cl.add((cnt, _add_lit_bounded(g_lits, neg_lit)))
            cl = frozenset(new_cl) if new_cl else cl

        elif fam == "cluster_wait":
            new_cl = set()
            for cnt, g_lits in cl:
                if lit is None:
                    new_cl.add((0, g_lits))
                else:
                    if _lits_consistent(g_lits, lit):
                        new_cl.add((0, _add_lit_bounded(g_lits, lit)))
                    assert neg_lit is not None
                    if _lits_consistent(g_lits, neg_lit):
                        # Skipped wait preserves pending arrival! (PTX-06)
                        new_cl.add((cnt, _add_lit_bounded(g_lits, neg_lit)))
            cl = frozenset(new_cl) if new_cl else cl

        elif fam in ("st_shared", "cp_async"):
            tgts = _parse_bracket_operand(ops[0], env, known_shared) if ops else frozenset({("<unknown_shared>", None, False, None)})
            w = _access_width_bytes(op)
            added = set(ds)
            l_set = frozenset({cta_lit}) if cta_lit is not None else frozenset()
            for sym, off, _, _ in tgts:
                added.add((sym, off, w, l_set, idx))
            ds = frozenset(added)

        elif fam == "fence_proxy_async":
            # ONLY shared-space `fence.proxy.async` (NOT `.global`!) clears shared proxy obligations! (PTX-08)
            is_global_only = ".global" in op and ".shared" not in op
            if not is_global_only:
                if lit is None:
                    ds = frozenset()
                    sb = frozenset()
                elif neg_cta_lit is not None:
                    # CTA-uniform predicated fence keeps uncleared dirty entries on `!pred` CTA path (PTX-06)
                    kept_ds = set()
                    for sym, off, w, g_lits, d_i in ds:
                        if _lits_consistent(g_lits, neg_cta_lit):
                            kept_ds.add((sym, off, w, _add_lit_bounded(g_lits, neg_cta_lit), d_i))
                    ds = frozenset(kept_ds)
                    kept_sb = set()
                    for sym, off, sz, g_lits, b_i in sb:
                        if _lits_consistent(g_lits, neg_cta_lit):
                            kept_sb.add((sym, off, sz, _add_lit_bounded(g_lits, neg_cta_lit), b_i))
                    sb = frozenset(kept_sb)

        elif fam in ("wgmma_mma", "tcgen_mma", "tma_store"):
            # Check dirty_smem overlap for PTX-FENCE-PROXY (PTX-08, #73 #13!)
            if report and ds:
                if fam == "tma_store" and len(ops) >= 2:
                    c_tgts = _parse_bracket_operand(ops[1], env, known_shared)
                    c_w = _decode_ptx_int_literal(ops[2]) if len(ops) >= 3 else 128
                    c_w = c_w or 128
                else:
                    # wgmma / tcgen05 descriptor regs: use tracked ptr_targets if known, else unknown shared
                    c_set: set[tuple[str, int | None, bool, int | None]] = set()
                    for o in ops[1:]:
                        for r in _extract_reg_tokens(o, known_shared):
                            c_set.update(env.get(r, {}).get("ptr_targets", set()))
                    c_tgts = frozenset(c_set) if c_set else frozenset({("<unknown_shared>", None, False, None)})
                    c_w = 128
                for d_sym, d_off, d_w, d_lits, d_idx in ds:
                    if not _cta_lit_ok(d_lits):
                        continue
                    if _target_sets_overlap(frozenset({(d_sym, d_off, False, None)}), d_w, c_tgts, c_w):
                        ctx.report.add(
                            "PTX-FENCE-PROXY", "sync_proxy_fence", "high", ln,
                            f"Async engine op '{ins['opcode']}' consumes generic shared write from line {insns[d_idx]['line']} without shared-space `fence.proxy.async`.",
                            instr_idx=idx, detail_key=f"proxy:{d_idx}", reference="FA4 #3260",
                        )
                        break

            if fam == "wgmma_mma":
                # Track accumulator tuple (ops[0]) AND any register-sourced matrix-A tuple (ops[1] if `{...}`) (PTX-10!)
                live_regs: set[str] = set(_extract_reg_tokens(ops[0], known_shared)) if ops else set()
                if len(ops) >= 2 and "{" in ops[1]:
                    live_regs.update(_extract_reg_tokens(ops[1], known_shared))
                l_set = frozenset({lit}) if lit is not None else frozenset()
                wu = wu | {(idx, frozenset(live_regs), l_set)}

        elif fam == "wgmma_commit":
            promoted = {(min(8, age + 1), w_i, w_r, w_l) for age, w_i, w_r, w_l in wc}
            for w_i, w_r, w_l in wu:
                promoted.add((0, w_i, w_r, w_l))
            if lit is None:
                wu = frozenset()
                wc = frozenset(promoted)
            else:
                wc = wc | frozenset(promoted)

        elif fam == "wgmma_wait":
            n_keep = _decode_ptx_int_literal(ops[0]) if ops else 0
            n_keep = max(0, n_keep) if n_keep is not None else 0
            if lit is None:
                wc = frozenset((age, w_i, w_r, w_l) for age, w_i, w_r, w_l in wc if age < n_keep)
            else:
                assert neg_lit is not None
                kept_wc = set()
                for age, w_i, w_r, w_l in wc:
                    if age < n_keep and _lits_consistent(w_l, lit):
                        kept_wc.add((age, w_i, w_r, _add_lit_bounded(w_l, lit)))
                    if _lits_consistent(w_l, neg_lit):
                        kept_wc.add((age, w_i, w_r, _add_lit_bounded(w_l, neg_lit)))
                wc = frozenset(kept_wc)

        elif fam == "tcgen_ld":
            l_regs = frozenset(_extract_reg_tokens(ops[0], known_shared)) if ops else frozenset()
            l_set = frozenset({lit}) if lit is not None else frozenset()
            tld = tld | {(idx, l_regs, l_set)}

        elif fam == "tcgen_st":
            s_regs = frozenset(_extract_reg_tokens(ops[1], known_shared)) if len(ops) >= 2 else frozenset()
            l_set = frozenset({lit}) if lit is not None else frozenset()
            tst = tst | {(idx, s_regs, l_set)}

        elif fam == "tcgen_wait_ld":
            if lit is None:
                tld = frozenset()
            else:
                assert neg_lit is not None
                tld = frozenset(
                    (t_i, t_r, _add_lit_bounded(t_l, neg_lit))
                    for t_i, t_r, t_l in tld
                    if _lits_consistent(t_l, neg_lit)
                )

        elif fam == "tcgen_wait_st":
            if lit is None:
                tst = frozenset()
            else:
                assert neg_lit is not None
                tst = frozenset(
                    (t_i, t_r, _add_lit_bounded(t_l, neg_lit))
                    for t_i, t_r, t_l in tst
                    if _lits_consistent(t_l, neg_lit)
                )

        elif fam == "st_bulk":
            tgts = _parse_bracket_operand(ops[0], env, known_shared) if ops else frozenset({("<unknown_shared>", None, False, None)})
            sz = _decode_ptx_int_literal(ops[1]) if len(ops) >= 2 else 128
            sz = sz if (sz is not None and sz > 0) else 128
            added_sb = set(sb)
            l_set = frozenset({cta_lit}) if cta_lit is not None else frozenset()
            for sym, off, _, _ in tgts:
                added_sb.add((sym, off, sz, l_set, idx))
            sb = frozenset(added_sb)

        elif fam == "bar_sync":
            # Full-CTA barrier:
            # 1) Publishes initialized mbarriers to all CTA threads (PTX-05).
            # 2) Propagates generic shared writes across threads -> clears per-thread `d_lits` on `dirty_smem`
            #    so opposite-predicate async consumers STILL require `fence.proxy.async`! (PTX-08!)
            # 3) Clears `st.bulk` hazards ONLY on full-CTA barrier (`membar.cta` NEVER clears cross-thread `st.bulk`! PTX-12!)
            if ctx.is_full_barrier(ins):
                sb = frozenset()
                for mk in list(ml.keys()):
                    ml[mk] = _publish_mbar_set(ml[mk])
                if ds:
                    ds = frozenset((sym, off, w, frozenset(), d_i) for sym, off, w, _gl, d_i in ds)
            elif neg_cta_lit is not None:
                sb = frozenset(
                    (sym, off, sz, _add_lit_bounded(g_lits, neg_cta_lit), b_i)
                    for sym, off, sz, g_lits, b_i in sb
                    if _lits_consistent(g_lits, neg_cta_lit)
                )

        return {
            "cluster": cl,
            "dirty_smem": ds,
            "tcgen_ld": tld,
            "tcgen_st": tst,
            "wgmma_uncomm": wu,
            "wgmma_comm": wc,
            "stbulk": sb,
            "mbar_life": ml,
        }

    def _refine_sync_state_by_edge(
        st: dict[str, Any],
        edge_lit: tuple[str, int | None, bool],
        *,
        is_cta_uniform: bool = False,
    ) -> dict[str, Any]:
        """Refine outgoing sync state by conditional CFG branch literal before joining (PTX-06, #73 #13!)."""
        cl_r = frozenset(
            (cnt, _add_lit_bounded(gl, edge_lit))
            for cnt, gl in st["cluster"]
            if _lits_consistent(gl, edge_lit)
        )
        # Only CTA-uniform branch edges filter CTA-wide `dirty_smem` / `stbulk`! (#73 #13)
        if is_cta_uniform:
            ds_r = frozenset(
                (sym, off, w, _add_lit_bounded(gl, edge_lit), d_i)
                for sym, off, w, gl, d_i in st["dirty_smem"]
                if _lits_consistent(gl, edge_lit)
            )
            sb_r = frozenset(
                (sym, off, sz, _add_lit_bounded(gl, edge_lit), b_i)
                for sym, off, sz, gl, b_i in st["stbulk"]
                if _lits_consistent(gl, edge_lit)
            )
        else:
            ds_r = st["dirty_smem"]
            sb_r = st["stbulk"]
        tld_r = frozenset(
            (ti, tr, _add_lit_bounded(gl, edge_lit))
            for ti, tr, gl in st["tcgen_ld"]
            if _lits_consistent(gl, edge_lit)
        )
        tst_r = frozenset(
            (ti, tr, _add_lit_bounded(gl, edge_lit))
            for ti, tr, gl in st["tcgen_st"]
            if _lits_consistent(gl, edge_lit)
        )
        wu_r = frozenset(
            (wi, wr, _add_lit_bounded(gl, edge_lit))
            for wi, wr, gl in st["wgmma_uncomm"]
            if _lits_consistent(gl, edge_lit)
        )
        wc_r = frozenset(
            (age, wi, wr, _add_lit_bounded(gl, edge_lit))
            for age, wi, wr, gl in st["wgmma_comm"]
            if _lits_consistent(gl, edge_lit)
        )
        return {
            "cluster": cl_r,
            "dirty_smem": ds_r,
            "tcgen_ld": tld_r,
            "tcgen_st": tst_r,
            "wgmma_uncomm": wu_r,
            "wgmma_comm": wc_r,
            "stbulk": sb_r,
            "mbar_life": st["mbar_life"],
        }

    # Run worklist to fixpoint with edge-predicate refinement (PTX-06, PTX-07, #73 #13!)
    edge_conds = cfg.get("edge_conds", {})
    sync_in: dict[int, dict[str, Any]] = {0: _empty_sync_state()}
    wq = deque([0])
    in_wq = {0}
    sync_steps = 0
    budget: AnalysisBudget = BUDGETS["analysis"]
    max_sync_steps: int = max(budget.sync_min_steps, budget.sync_steps_per_block * len(blocks))
    while wq and sync_steps < max_sync_steps:
        sync_steps += 1
        bid = wq.popleft()
        in_wq.discard(bid)
        if bid == exit_id or bid not in reachable:
            continue
        cur_st = sync_in[bid]
        for ins in blocks[bid]["insns"]:
            cur_st = _step_sync_ins(ins, cur_st, report=False)
        for nb in succs[bid]:
            if nb == exit_id or nb not in reachable:
                continue
            out_st = cur_st
            ec = edge_conds.get((bid, nb))
            if ec is not None:
                e_pred, e_truth, e_tidx = ec
                e_rv = ins_env_in.get(e_tidx, {}).get(e_pred, {})
                e_def = e_rv.get("def_id")
                if e_def is not None:
                    out_st = _refine_sync_state_by_edge(
                        cur_st,
                        (e_pred, e_def, bool(e_truth)),
                        is_cta_uniform=(e_rv.get("tid_kind") == "cta_uniform"),
                    )
            if nb not in sync_in:
                sync_in[nb] = out_st
                if nb not in in_wq:
                    wq.append(nb)
                    in_wq.add(nb)
            else:
                merged = _join_sync_state(sync_in[nb], out_st)
                if merged != sync_in[nb]:
                    sync_in[nb] = merged
                    if nb not in in_wq:
                        wq.append(nb)
                        in_wq.add(nb)

    if wq:
        ctx.report.complete = False
        ctx.report.budget_exhausted = True
        ctx.report.add(
            "PTX-ANALYSIS-INCOMPLETE", "budget_exhausted", "medium", kernel["line"],
            "Synchronization dataflow worklist did not converge within step budget; kernel cannot be certified clean.",
            instr_idx=-1, detail_key="sync_worklist",
        )
    else:
        # Single clean reporting pass over converged fixpoint states
        for bid in sorted(b for b in reachable if b != exit_id):
            cur_st = sync_in[bid]
            for ins in blocks[bid]["insns"]:
                cur_st = _step_sync_ins(ins, cur_st, report=True)
