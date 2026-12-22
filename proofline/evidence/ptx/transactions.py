from __future__ import annotations

from collections import deque
from typing import Any

from proofline._native import ptx
from proofline.evidence.ptx.audit_context import AuditContext
from proofline.evidence.ptx.guards import (
    _guard_issuer_multiplicity,
    _guards_disjoint,
    _is_statically_dead_guard,
)
from proofline.evidence.ptx.operands import _mbar_keys_from_ins
from proofline.evidence.ptx.reader import _decode_ptx_int_literal


def check_transactions(ctx: AuditContext) -> dict[str, Any]:
    known_shared: set[str] = ctx.known_shared
    reach_insns: list[dict[str, Any]] = ctx.reach_insns
    ins_env_in: dict[int, dict[str, dict[str, Any]]] = ctx.ins_env_in
    eff_guards_by_idx: dict[int, list[dict[str, Any]]] = ctx.eff_guards_by_idx
    wait_spin_waits: set[int] = ctx.wait_spin_waits
    kernel: dict[str, Any] = ctx.kernel
    cfg = kernel["cfg"]
    blocks = cfg["blocks"]
    succs = cfg["succs"]
    reachable: set[int] = cfg["reachable"]
    exit_id: int = cfg["exit_id"]
    ins_to_bb: dict[int, int] = cfg.get("ins_to_bb", {})
    loops: list[dict[str, Any]] = cfg["loops"]
    maxntid: int | None = kernel.get("maxntid")
    launch_dims: tuple[int, int, int] | None = kernel.get("launch_dims")
    reqntid: int | None = kernel.get("reqntid")

    # Precompute acyclic CFG reachability (used by both Section 6 phase-ordered TX check & Section 7 HB graph)
    back_edges: set[tuple[int, int]] = set()
    for lp in loops:
        h_set = set(lp.get("headers", [lp["header"]]))
        for lt in lp["latches"]:
            for h in h_set:
                if h in succs.get(lt, []):
                    back_edges.add((lt, h))

    # A barrier event participates in many order comparisons. Traverse each
    # queried source once, and discard this index with the current kernel.
    forward: dict[int, set[int]] = {}

    def _bb_reaches_acyclic(b_from: int, b_to: int) -> bool:
        if b_from not in forward:
            visited: set[int] = {b_from}
            queue: deque[int] = deque([b_from])
            while queue:
                current: int = queue.popleft()
                for target in succs[current]:
                    if (current, target) in back_edges or target == exit_id or target in visited:
                        continue
                    visited.add(target)
                    queue.append(target)
            forward[b_from] = visited
        return b_to in forward[b_from]

    non_spin_loop_sets = [set(lp["blocks"]) for lp in loops if not lp.get("is_wait_spin")]

    def _can_precede_or_concurrent(ins_a: dict[str, Any], ins_b: dict[str, Any]) -> bool:
        """True iff `ins_a` can execute before (or concurrently on a disjoint warp with) `ins_b`."""
        if _guards_disjoint(eff_guards_by_idx.get(ins_a["idx"], []), eff_guards_by_idx.get(ins_b["idx"], [])):
            return True
        ba = ins_to_bb[ins_a["idx"]]
        bb = ins_to_bb[ins_b["idx"]]
        if ba == bb:
            if ins_a["idx"] < ins_b["idx"]:
                return True
            return any(ba in lset for lset in non_spin_loop_sets)
        if _bb_reaches_acyclic(ba, bb):
            return True
        return any(ba in lset and bb in lset for lset in non_spin_loop_sets)

    # -----------------------------------------------------------------------
    # 6. PTX-DANGLING-TX (PTX-15, #73 #15, #83 #2 & P1: Phase-ordered Exact-Bytes
    #    with Issuer Multiplicity, Constant-Bool Path Binding & Blocking Wait Fed)
    # -----------------------------------------------------------------------
    mbar_expects: dict[tuple[str, int | None], list[tuple[dict[str, Any], int | None]]] = {}
    mbar_tma_loads: dict[tuple[str, int | None], list[tuple[dict[str, Any], int | None]]] = {}
    mbar_producers: dict[tuple[str, int | None], list[dict[str, Any]]] = {}
    mbar_blocking_waits: dict[tuple[str, int | None], list[dict[str, Any]]] = {}
    mbar_init_count: dict[tuple[str, int | None], int | None] = {}
    mbar_init_seen: set[tuple[str, int | None]] = set()

    for ins in reach_insns:
        fam = ins["family"]
        eff_g_i = eff_guards_by_idx.get(ins["idx"], [])
        if _is_statically_dead_guard(eff_g_i):
            continue
        env = ins_env_in.get(ins["idx"], {})
        mkeys = _mbar_keys_from_ins(ins, env, known_shared)
        if not mkeys:
            continue
        if fam == "mbar_init":
            icnt: int | None = None
            if len(ins["operands"]) >= 2:
                icnt = _decode_ptx_int_literal(ins["operands"][1])
                if icnt is None:
                    icnt = env.get(ins["operands"][1].strip(), {}).get("const_int")
            if icnt is not None and icnt <= 0:
                icnt = None
            for mk in mkeys:
                if mk not in mbar_init_seen:
                    mbar_init_seen.add(mk)
                    mbar_init_count[mk] = icnt
                elif mbar_init_count.get(mk) != icnt:
                    mbar_init_count[mk] = None
        elif fam == "mbar_expect_tx":
            tx_bytes: int | None = None
            if len(ins["operands"]) >= 3:
                tx_bytes = _decode_ptx_int_literal(ins["operands"][2])
                if tx_bytes is None:
                    tx_bytes = env.get(ins["operands"][2].strip(), {}).get("const_int")
            for mk in mkeys:
                mbar_expects.setdefault(mk, []).append((ins, tx_bytes))
                mbar_producers.setdefault(mk, []).append(ins)
        elif fam == "tma_load":
            op = ins["opcode"].lower()
            if "mbarrier" in op or len(ins["operands"]) >= 3:
                deliv_bytes: int | None = None
                if ".tensor." not in op and len(ins["operands"]) >= 4:
                    # 1D `cp.async.bulk [dst], [src], size, [mbar]`
                    deliv_bytes = _decode_ptx_int_literal(ins["operands"][2])
                    if deliv_bytes is None:
                        deliv_bytes = env.get(ins["operands"][2].strip(), {}).get("const_int")
                for mk in mkeys:
                    mbar_tma_loads.setdefault(mk, []).append((ins, deliv_bytes))
        elif fam in ("mbar_arrive", "cp_async_mbar_arrive", "tcgen_commit"):
            for mk in mkeys:
                mbar_producers.setdefault(mk, []).append(ins)
        elif fam in ("mbar_try_wait", "mbar_test_wait") and ins["idx"] in wait_spin_waits:
            # ONLY blocking spin-waits (`try_wait` OR `test_wait` spin loop); NEVER nonblocking single polls! (PTX-15/16)
            for mk in mkeys:
                mbar_blocking_waits.setdefault(mk, []).append(ins)

    def _cta_uniform_lits_for_ins(ii_idx: int) -> tuple[frozenset[tuple[str, int | None, bool]], dict[tuple[str, int | None], bool]]:
        out_u: set[tuple[str, int | None, bool]] = set()
        fixed_c: dict[tuple[str, int | None], bool] = {}
        for g in eff_guards_by_idx.get(ii_idx, []):
            pi = g["pred_info"] if g["pred_info"] else ("unknown",)
            if pi[0] == "const_bool":
                fixed_c[(g["pred"], g["def_id"])] = bool(pi[1])
                out_u.add((g["pred"], g["def_id"], bool(g["truth"])))
            elif pi[0] == "cta_uniform":
                out_u.add((g["pred"], g["def_id"], bool(g["truth"])))
        return frozenset(out_u), fixed_c

    def _find_tx_path_mismatch(
        exp_items: list[tuple[dict[str, Any], int | None]],
        tma_items: list[tuple[dict[str, Any], int | None]],
        *,
        wait_ins: dict[str, Any] | None = None,
        require_exact: bool = False,
    ) -> tuple[str, tuple[int, int] | None]:
        """Evaluate expected vs delivered TMA bytes across feasible CTA-uniform paths with issuer multiplicity (#73 #15, #83 #2 & P1).

        Returns `(status, (expected, delivered) or None)` where status in `{'ok', 'mismatch', 'unproved'}`.
        """
        w_lits, fixed_consts = _cta_uniform_lits_for_ins(wait_ins["idx"]) if wait_ins is not None else (frozenset(), {})
        fixed_all: dict[tuple[str, int | None], bool] = dict(fixed_consts)
        u_vars_set: set[tuple[str, int | None]] = {(p, d) for p, d, _ in w_lits}
        exp_meta: list[tuple[dict[str, Any], int | None, frozenset[tuple[str, int | None, bool]], int, int | None]] = []
        tma_meta: list[tuple[dict[str, Any], int | None, frozenset[tuple[str, int | None, bool]], int, int | None]] = []
        for ei, eb in exp_items:
            el, ef = _cta_uniform_lits_for_ins(ei["idx"])
            fixed_all.update(ef)
            for p, d, _ in el:
                u_vars_set.add((p, d))
            m_lo, m_hi = _guard_issuer_multiplicity(eff_guards_by_idx.get(ei["idx"], []), maxntid, reqntid, launch_dims)
            exp_meta.append((ei, eb, el, m_lo, m_hi))
        for ti, db in tma_items:
            tl, tf = _cta_uniform_lits_for_ins(ti["idx"])
            fixed_all.update(tf)
            for p, d, _ in tl:
                u_vars_set.add((p, d))
            m_lo, m_hi = _guard_issuer_multiplicity(eff_guards_by_idx.get(ti["idx"], []), maxntid, reqntid, launch_dims)
            tma_meta.append((ti, db, tl, m_lo, m_hi))

        # Bind known constant-Boolean predicates before enumerating remaining free CTA-uniform vars! (#83 P1)
        free_vars = sorted(
            (v for v in u_vars_set if v not in fixed_all),
            key=lambda x: (x[0], -1 if x[1] is None else x[1]),
        )
        if len(free_vars) > 8:
            return "unproved", None

        saw_unproved = False
        for mask in range(1 << len(free_vars)):
            assign = dict(fixed_all)
            for bi, fv in enumerate(free_vars):
                assign[fv] = bool((mask >> bi) & 1)
            if any(assign.get((p, d)) != t for p, d, t in w_lits):
                continue

            exp_min = 0
            exp_max: int | None = 0
            del_min = 0
            del_max: int | None = 0
            act_exp: list[tuple[dict[str, Any], int, int, int | None]] = []
            act_del: list[tuple[dict[str, Any], int, int, int | None]] = []
            for ei, eb, el, m_lo, m_hi in exp_meta:
                if eb is not None and all(assign.get((p, d)) == t for p, d, t in el):
                    act_exp.append((ei, int(eb), m_lo, m_hi))
                    exp_min += int(eb) * m_lo
                    if exp_max is not None:
                        exp_max = None if m_hi is None else (exp_max + int(eb) * m_hi)
            for ti, db, tl, m_lo, m_hi in tma_meta:
                if db is not None and all(assign.get((p, d)) == t for p, d, t in tl):
                    act_del.append((ti, int(db), m_lo, m_hi))
                    del_min += int(db) * m_lo
                    if del_max is not None:
                        del_max = None if m_hi is None else (del_max + int(db) * m_hi)

            if not act_exp:
                continue
            # Definite shortfall on this feasible path (`min_expected > max_delivered`)!
            if del_max is not None and exp_min > del_max:
                return "mismatch", (exp_min, del_max)
            # Definite over-delivery when exact equality is required (`min_delivered > max_expected`)!
            if require_exact and exp_max is not None and del_min > exp_max:
                return "mismatch", (exp_max, del_min)
            # Check whether exact balance is proved
            exact_known = (exp_max is not None and del_max is not None and exp_min == exp_max and del_min == del_max)
            if exact_known:
                if (del_min != exp_min) if require_exact else (del_min < exp_min):
                    return "mismatch", (exp_min, del_min)
                continue
            # When multiplicity isn't fixed to a single integer (e.g. `.maxntid` without `.reqntid`),
            # only provably balanced if every active site shares the exact same non-uniform thread-selector signature and per-thread sums match!
            def _t_guard_sig(ii_idx: int) -> frozenset[tuple[str, int | None, bool]]:
                return frozenset(
                    (g["pred"], g["def_id"], bool(g["truth"]))
                    for g in eff_guards_by_idx.get(ii_idx, [])
                    if g["pred_info"][0] not in ("cta_uniform", "const_bool")
                )
            exp_sigs = {_t_guard_sig(ei["idx"]) for ei, _, _, _ in act_exp}
            del_sigs = {_t_guard_sig(ti["idx"]) for ti, _, _, _ in act_del}
            if len(exp_sigs) == 1 and exp_sigs == del_sigs:
                per_exp = sum(eb for _, eb, _, _ in act_exp)
                per_del = sum(db for _, db, _, _ in act_del)
                if (per_del != per_exp) if require_exact else (per_del < per_exp):
                    return "mismatch", (per_exp, per_del)
                continue
            saw_unproved = True

        return ("unproved", None) if saw_unproved else ("ok", None)

    for mk, exp_list in mbar_expects.items():
        tma_list = mbar_tma_loads.get(mk, [])
        if not tma_list:
            for e_ins, e_bytes in exp_list:
                ctx.report.add(
                    "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", e_ins["line"],
                    f"`mbarrier.arrive.expect_tx` on '{mk[0]}' expects transaction bytes ({e_bytes}) with no reachable matching TMA `complete_tx` load.",
                    instr_idx=e_ins["idx"], detail_key=f"no_tma:{mk}", reference="FA4 #3258",
                )
            continue

        # Runtime expected-byte obligation cannot be proved statically! (#73 #15)
        if any(eb is None for _, eb in exp_list):
            ctx.report.complete = False
            first_u = next(ei for ei, eb in exp_list if eb is None)
            ctx.report.add(
                "PTX-TX-UNPROVED", "sync_mbarrier_tx", "medium", first_u["line"],
                f"`mbarrier.arrive.expect_tx` on '{mk[0]}' uses a runtime expected byte count that cannot be statically matched against TMA completions.",
                instr_idx=first_u["idx"], detail_key=f"exp_runtime_unproved:{mk}", reference="PTX-15 / arXiv:2612.05654 §4.2",
            )

        # Phase-ordered per-path byte obligation check before every blocking wait on `mk` (PTX-15, #73 #15, #83 #2!)
        wait_shortfall_reported = False
        for w_ins in mbar_blocking_waits.get(mk, []):
            exp_before = [(ei, eb) for ei, eb in exp_list if _can_precede_or_concurrent(ei, w_ins)]
            if not exp_before:
                continue
            tma_before = [(ti, db) for ti, db in tma_list if _can_precede_or_concurrent(ti, w_ins)]
            if any(db is None for _, db in tma_before):
                ctx.report.complete = False
                ctx.report.add(
                    "PTX-TX-UNPROVED", "sync_mbarrier_tx", "medium", w_ins["line"],
                    f"Blocking wait on '{mk[0]}' depends on runtime-descriptor TMA tensor load whose delivered byte count cannot be statically proved.",
                    instr_idx=w_ins["idx"], detail_key=f"desc_unproved:{mk}", reference="PTX-15 / arXiv:2612.05654 §4.2",
                )
                continue
            if all(eb is not None for _, eb in exp_before):
                tx_st, mm = _find_tx_path_mismatch(exp_before, tma_before, wait_ins=w_ins, require_exact=False)
                if tx_st == "unproved":
                    ctx.report.complete = False
                    ctx.report.add(
                        "PTX-TX-UNPROVED", "sync_mbarrier_tx", "medium", w_ins["line"],
                        f"Issuer multiplicity or CTA-uniform branches guarding TMA transactions on '{mk[0]}' could not be tightly bounded to prove byte balance.",
                        instr_idx=w_ins["idx"], detail_key=f"tx_unproved_wait:{mk}", reference="PTX-15 / arXiv:2612.05654 §4.2",
                    )
                elif tx_st == "mismatch" and mm is not None:
                    tot_exp_w, tot_del_w = mm
                    wait_shortfall_reported = True
                    ctx.report.add(
                        "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", w_ins["line"],
                        f"mbarrier '{mk[0]}' expects {tot_exp_w} bytes before blocking wait (line {w_ins['line']}), but a feasible execution path delivers only {tot_del_w} bytes.",
                        instr_idx=w_ins["idx"],
                        detail_key=f"wait_shortfall:{mk}",
                        counterexample={
                            "mbarrier": mk[0],
                            "expected_bytes": tot_exp_w,
                            "delivered_bytes": tot_del_w,
                            "shortfall_bytes": tot_exp_w - tot_del_w,
                        },
                        reference="PTX-15 / arXiv:2612.05654 §4.2",
                    )

        # Kernel-wide total check (when no blocking wait already reported a shortfall)
        has_tensor_unknown = any(db is None for _, db in tma_list)
        if has_tensor_unknown:
            ctx.report.complete = False
            first_e = exp_list[0][0]
            ctx.report.add(
                "PTX-TX-UNPROVED", "sync_mbarrier_tx", "medium", first_e["line"],
                f"mbarrier '{mk[0]}' expects transaction bytes, but matching TMA tensor descriptor byte count is runtime-dependent and unproved.",
                instr_idx=first_e["idx"], detail_key=f"desc_unproved_global:{mk}", reference="PTX-15 / arXiv:2612.05654 §4.2",
            )
        elif not wait_shortfall_reported and all(eb is not None for _, eb in exp_list):
            tx_st_g, mm_g = _find_tx_path_mismatch(exp_list, tma_list, wait_ins=None, require_exact=True)
            if tx_st_g == "unproved":
                ctx.report.complete = False
                first_e = exp_list[0][0]
                ctx.report.add(
                    "PTX-TX-UNPROVED", "sync_mbarrier_tx", "medium", first_e["line"],
                    f"Issuer multiplicity or CTA-uniform branches guarding TMA transactions on '{mk[0]}' could not be tightly bounded to prove byte balance.",
                    instr_idx=first_e["idx"], detail_key=f"tx_unproved_global:{mk}", reference="PTX-15 / arXiv:2612.05654 §4.2",
                )
            elif tx_st_g == "mismatch" and mm_g is not None:
                total_exp, total_deliv = mm_g
                first_e = exp_list[0][0]
                ctx.report.add(
                    "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", first_e["line"],
                    f"mbarrier '{mk[0]}' expects {total_exp} transaction bytes, but a feasible path delivers {total_deliv} bytes (shortfall/mismatch).",
                    instr_idx=first_e["idx"],
                    detail_key=f"byte_mismatch:{mk}",
                    counterexample={
                        "mbarrier": mk[0],
                        "expected_bytes": total_exp,
                        "delivered_bytes": total_deliv,
                        "shortfall_bytes": total_exp - total_deliv,
                    },
                    reference="PTX-15 / arXiv:2612.05654 §4.2",
                )

    for mk, w_list in mbar_blocking_waits.items():
        if mk not in mbar_producers:
            for w_ins in w_list:
                ctx.report.add(
                    "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", w_ins["line"],
                    f"Blocking `{w_ins['opcode']}` on '{mk[0]}' has zero reachable producer arrivals/transactions (`Fed` violation).",
                    instr_idx=w_ins["idx"], detail_key=f"no_prod:{mk}", reference="arXiv:2612.05654 §4.2",
                )

    # -----------------------------------------------------------------------
    # 7. PTX-NODE-RANK-CYCLE (PTX-16, #73 #16 & P1, #83 #1 & P1:
    #    Phase-Epoch & Exact Arrival-Count Aware HB Graph)
    # -----------------------------------------------------------------------
    # Compute full-CTA barrier epochs (`bar.sync` only, NEVER mbarrier wait!) so multi-phase protocols
    # (`arrive -> wait(0) -> bar.sync -> arrive -> wait(1)`) stay acyclic while phase-advanced deadlocks
    # (`arrive -> bar.sync -> wait(1) -> arrive`) and unfed waits (`wait(0); bar.sync; arrive`,
    # `init(2); arrive; wait(0)`) are caught!
    bar_epoch_of_bb: dict[int, int] = {0: 0}
    beq = deque([0])
    while beq:
        bid_e = beq.popleft()
        if bid_e == exit_id or bid_e not in reachable:
            continue
        ep_cur = bar_epoch_of_bb[bid_e]
        for ins_e in blocks[bid_e]["insns"]:
            if ctx.is_full_barrier(ins_e) and not _is_statically_dead_guard(eff_guards_by_idx.get(ins_e["idx"], [])):
                ep_cur += 1
        for nb_e in succs[bid_e]:
            if nb_e == exit_id or nb_e not in reachable or (bid_e, nb_e) in back_edges:
                continue
            if nb_e not in bar_epoch_of_bb or ep_cur > bar_epoch_of_bb[nb_e]:
                bar_epoch_of_bb[nb_e] = ep_cur
                beq.append(nb_e)

    def _cta_epoch_of_ins(ins_x: dict[str, Any]) -> int:
        bb_x = ins_to_bb[ins_x["idx"]]
        ep = bar_epoch_of_bb.get(bb_x, 0)
        for bi in blocks[bb_x]["insns"]:
            if bi["idx"] == ins_x["idx"]:
                break
            if ctx.is_full_barrier(bi) and not _is_statically_dead_guard(eff_guards_by_idx.get(bi["idx"], [])):
                ep += 1
        return ep

    hb_nodes: list[dict[str, Any]] = []
    for ins in reach_insns:
        fam = ins["family"]
        eff_g_h = eff_guards_by_idx[ins["idx"]]
        if _is_statically_dead_guard(eff_g_h):
            continue
        if fam in ("mbar_arrive", "mbar_expect_tx", "cp_async_mbar_arrive", "tcgen_commit"):
            role = "prod"
        elif fam in ("mbar_try_wait", "mbar_test_wait") and ins["idx"] in wait_spin_waits:
            # Include BOTH blocking `try_wait` and blocking `test_wait` spin loops! Exclude nonblocking probes! (PTX-16)
            role = "cons"
        else:
            continue
        env = ins_env_in.get(ins["idx"], {})
        mkeys = _mbar_keys_from_ins(ins, env, known_shared)
        parity: int | None = None
        if role == "cons" and ".parity" in ins["opcode"].lower() and len(ins["operands"]) >= 3:
            p_tok = ins["operands"][2].strip()
            parity = _decode_ptx_int_literal(p_tok)
            if parity is None:
                parity = env.get(p_tok, {}).get("const_int")
        arr_lo = 0
        arr_hi: int | None = 0
        if role == "prod":
            m_lo, m_hi = _guard_issuer_multiplicity(eff_g_h, maxntid, reqntid, launch_dims)
            per_cnt: int | None = 1
            if fam == "mbar_arrive" and len(ins["operands"]) >= 3 and "expect_tx" not in ins["opcode"].lower():
                per_cnt = _decode_ptx_int_literal(ins["operands"][2])
                if per_cnt is None:
                    per_cnt = env.get(ins["operands"][2].strip(), {}).get("const_int")
            has_nonconst_cta_u = any(g["pred_info"][0] == "cta_uniform" for g in eff_g_h)
            if per_cnt is None or per_cnt < 0:
                arr_lo, arr_hi = 0, None
            else:
                arr_lo = 0 if has_nonconst_cta_u else (m_lo * per_cnt)
                arr_hi = (m_hi * per_cnt) if m_hi is not None else None
        bb_h = ins_to_bb[ins["idx"]]
        hb_nodes.append({
            "nid": len(hb_nodes),
            "ins": ins,
            "idx": ins["idx"],
            "bb": bb_h,
            "in_loop": any(bb_h in lset for lset in non_spin_loop_sets),
            "cta_epoch": _cta_epoch_of_ins(ins),
            "role": role,
            "mkeys": mkeys,
            "parity": parity,
            "arr_lo": arr_lo,
            "arr_hi": arr_hi,
            "eff_g": eff_g_h,
            "key": f"I{ins['idx']}_L{ins['line']}:{fam}",
        })

    po_edges: list[tuple[int, int]] = []
    hb_edges: list[tuple[int, int]] = []

    # PO edges: connect u -> v if v is reachable after u AND participant guards OVERLAP! (PTX-16!)
    for i_u in range(len(hb_nodes)):
        nu = hb_nodes[i_u]
        for i_v in range(len(hb_nodes)):
            if i_u == i_v:
                continue
            nv = hb_nodes[i_v]
            if _guards_disjoint(nu["eff_g"], nv["eff_g"]):
                continue
            if nu["bb"] == nv["bb"]:
                if nu["idx"] < nv["idx"]:
                    po_edges.append((nu["nid"], nv["nid"]))
            elif _bb_reaches_acyclic(nu["bb"], nv["bb"]):
                po_edges.append((nu["nid"], nv["nid"]))

    flow: ptx.ControlFlow = cfg["_flow"]

    def _node_precedes(na: dict[str, Any], nb: dict[str, Any]) -> bool:
        if na["bb"] == nb["bb"]:
            return na["idx"] < nb["idx"]
        return _bb_reaches_acyclic(na["bb"], nb["bb"])

    def _has_preceding_phase0_wait(nv: dict[str, Any]) -> bool:
        for nw in hb_nodes:
            if nw["nid"] == nv["nid"] or nw["role"] != "cons":
                continue
            if nw["parity"] != 0 or not (nw["mkeys"] & nv["mkeys"]):
                continue
            if _node_precedes(nw, nv):
                return True
        return False

    # Per-wait exact phase-epoch & program-order arrival-count accounting + HB edge construction! (#73 #16, #83 #1 & P1, #91 #1/#2)
    for nv in hb_nodes:
        if nv["role"] != "cons":
            continue
        prior_prods = [
            nu for nu in hb_nodes
            if nu["role"] == "prod" and (nu["mkeys"] & nv["mkeys"]) and nu["cta_epoch"] < nv["cta_epoch"]
        ]
        same_prods = [
            nu for nu in hb_nodes
            if nu["role"] == "prod" and (nu["mkeys"] & nv["mkeys"]) and nu["cta_epoch"] == nv["cta_epoch"]
        ]
        # Partition `same_prods` into dominating PO-before, PO-after, and concurrent/branch producers! (#91 #1/#2)
        before_prods: list[dict[str, Any]] = []
        after_prods: list[dict[str, Any]] = []
        other_same_prods: list[dict[str, Any]] = []
        for nu in same_prods:
            disj = _guards_disjoint(nu["eff_g"], nv["eff_g"])
            if (not disj) and flow.dominates(nu["bb"], nv["bb"]) and (nu["bb"] != nv["bb"] or nu["idx"] < nv["idx"]):
                before_prods.append(nu)
            elif (not disj) and _node_precedes(nv, nu):
                after_prods.append(nu)
            else:
                other_same_prods.append(nu)

        # Resolve exact arrival count `N_arr` when all target mbarriers agree on a known `mbarrier.init` count
        init_cnts = {mbar_init_count.get(mk) for mk in nv["mkeys"]}
        n_arr: int | None = next(iter(init_cnts)) if (len(init_cnts) == 1 and next(iter(init_cnts)) is not None) else None
        mk_lbl = next(iter(nv["mkeys"]))[0] if nv["mkeys"] else "<mbar>"

        prior_has_loop = any(nu["in_loop"] for nu in prior_prods)
        prior_lo = sum(nu["arr_lo"] for nu in prior_prods)
        prior_hi: int | None = None if (prior_has_loop or any(nu["arr_hi"] is None for nu in prior_prods)) else sum(int(nu["arr_hi"]) for nu in prior_prods)

        before_has_loop = any(nu["in_loop"] for nu in before_prods)
        before_lo = sum(nu["arr_lo"] for nu in before_prods)
        before_hi: int | None = None if (before_has_loop or any(nu["arr_hi"] is None for nu in before_prods)) else sum(int(nu["arr_hi"]) for nu in before_prods)

        rem_same = other_same_prods + after_prods
        rem_has_loop = any(nu["in_loop"] for nu in rem_same)
        rem_lo = sum(nu["arr_lo"] for nu in rem_same)
        rem_hi: int | None = None if (rem_has_loop or any(nu["arr_hi"] is None for nu in rem_same)) else sum(int(nu["arr_hi"]) for nu in rem_same)

        same_has_loop = any(nu["in_loop"] for nu in same_prods)
        same_hi: int | None = None if (same_has_loop or any(nu["arr_hi"] is None for nu in same_prods)) else sum(int(nu["arr_hi"]) for nu in same_prods)

        if n_arr is not None and prior_hi is not None and prior_lo == prior_hi and before_hi is not None and before_lo == before_hi:
            # Step phase state through exact earlier-epoch + dominating PO-before arrivals! (#91 #1/#2)
            # For a single `mbar_expect_tx` site whose multi-warp arrivals exceed `n_arr`, cap single-site step to 1 phase
            # because TMA transaction bytes are still pending until `complete_tx`.
            phases_done_before = prior_lo // n_arr
            rem_before = prior_lo % n_arr
            for bp in before_prods:
                cnt_b = int(bp["arr_lo"])
                if bp["ins"]["family"] == "mbar_expect_tx" and cnt_b > n_arr:
                    if rem_before + cnt_b >= n_arr:
                        phases_done_before += 1
                        rem_before = 0
                else:
                    tot_b = rem_before + cnt_b
                    phases_done_before += tot_b // n_arr
                    rem_before = tot_b % n_arr
            cur_phase_parity = phases_done_before % 2

            if nv["parity"] is not None and (nv["parity"] & 1) != cur_phase_parity:
                # Polling the immediately preceding completed parity (`(phases_done_before - 1) % 2`):
                # ALREADY satisfied by earlier-epoch / PO-before arrivals!
                # Connect ONLY same-epoch `before_prods` (NEVER subsequent-phase `after_prods`! Fixes #91 #2 false cycle).
                for nu in before_prods:
                    hb_edges.append((nu["nid"], nv["nid"]))
            else:
                # Blocking on current active phase `phases_done_before` (needs `n_arr - rem_before` MORE arrivals
                # from concurrent/subsequent same-epoch producers `other_same_prods + after_prods`! Fixes #91 #1 deadlock).
                needed = n_arr - rem_before
                if not rem_same:
                    ctx.report.add(
                        "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", nv["ins"]["line"],
                        f"Blocking `{nv['ins']['opcode']}` on '{mk_lbl}' (phase {phases_done_before}, parity {cur_phase_parity}) requires {needed} additional arrival(s) "
                        f"({rem_before}/{n_arr} arrived for this phase; no remaining same-epoch producer can reach it).",
                        instr_idx=nv["idx"], detail_key=f"unfed_wait_epoch:{mk_lbl}", reference="arXiv:2612.05654 §4.2",
                    )
                    continue
                if not nv["in_loop"] and rem_hi is not None and rem_hi < needed:
                    ctx.report.add(
                        "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", nv["ins"]["line"],
                        f"Blocking `{nv['ins']['opcode']}` on '{mk_lbl}' requires {n_arr} arrivals for phase {phases_done_before}, "
                        f"but at most {rem_before + rem_hi} arrival(s) can reach it (`Fed` violation).",
                        instr_idx=nv["idx"], detail_key=f"unfed_wait_arrivals:{mk_lbl}", reference="arXiv:2612.05654 §4.2",
                    )
                elif not nv["in_loop"] and rem_lo < needed:
                    ctx.report.complete = False
                    ctx.report.add(
                        "PTX-MBAR-PHASE-UNPROVED", "sync_mbarrier_tx", "medium", nv["ins"]["line"],
                        f"Blocking `{nv['ins']['opcode']}` on '{mk_lbl}' requires {n_arr} arrivals for phase {phases_done_before}, "
                        f"but static minimum reachable arrivals is {rem_before + rem_lo} (conditional or unbounded issuer count).",
                        instr_idx=nv["idx"], detail_key=f"phase_unproved_arr:{mk_lbl}", reference="arXiv:2612.05654 §4.2",
                    )
                for nu in (before_prods + rem_same):
                    hb_edges.append((nu["nid"], nv["nid"]))
        else:
            # Unknown init count or ambiguous prior/before arrival count
            has_prec0 = _has_preceding_phase0_wait(nv)
            if nv["parity"] == 1 and not prior_prods and not before_prods and not has_prec0:
                continue
            cand_prods = same_prods if (nv["parity"] == 1 and (prior_prods or has_prec0)) else (prior_prods + same_prods)
            if not cand_prods:
                ctx.report.add(
                    "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", nv["ins"]["line"],
                    f"Blocking `{nv['ins']['opcode']}` on '{mk_lbl}' has no reachable producer in or before its CTA epoch (`Fed` violation).",
                    instr_idx=nv["idx"], detail_key=f"unfed_wait_epoch:{mk_lbl}", reference="arXiv:2612.05654 §4.2",
                )
                continue
            if not nv["in_loop"] and n_arr is not None:
                if same_hi is not None and prior_hi is not None and (prior_hi + same_hi) < n_arr and nv["parity"] == 0:
                    ctx.report.add(
                        "PTX-DANGLING-TX", "sync_mbarrier_tx", "high", nv["ins"]["line"],
                        f"Blocking `{nv['ins']['opcode']}` on '{mk_lbl}' requires {n_arr} arrivals, but at most {prior_hi + same_hi} can reach it (`Fed` violation).",
                        instr_idx=nv["idx"], detail_key=f"unfed_wait_arrivals:{mk_lbl}", reference="arXiv:2612.05654 §4.2",
                    )
                else:
                    ctx.report.complete = False
                    ctx.report.add(
                        "PTX-MBAR-PHASE-UNPROVED", "sync_mbarrier_tx", "medium", nv["ins"]["line"],
                        f"Preceding arrivals to '{mk_lbl}' could not be bounded tightly enough to determine phase parity at `{nv['ins']['opcode']}`.",
                        instr_idx=nv["idx"], detail_key=f"phase_unproved_prior:{mk_lbl}", reference="arXiv:2612.05654 §4.2",
                    )
            for nu in cand_prods:
                hb_edges.append((nu["nid"], nv["nid"]))

    all_diff_edges = list(dict.fromkeys(po_edges + hb_edges))
    n_hb = len(hb_nodes)
    ranks, cycle_node = ptx.event_ranks(n_hb, all_diff_edges)
    acyclic: bool = cycle_node is None
    node_ranks: dict[str, int] | None = None
    if cycle_node is None:
        node_ranks = {node["key"]: rank for node, rank in zip(hb_nodes, ranks)}
    else:
        c_ins = hb_nodes[cycle_node]["ins"]
        ctx.report.add(
            "PTX-NODE-RANK-CYCLE", "deadlock_cycle", "high", c_ins["line"],
            "Cyclic producer-consumer wait dependency detected by topological node-rank solver (`NoCycle` violation).",
            instr_idx=c_ins["idx"], detail_key="rank_cycle", reference="arXiv:2612.05654 §4.2 Fig. 10",
        )
    return {
        "nodes": n_hb,
        "po_edges": len(po_edges),
        "hb_edges": len(hb_edges),
        "acyclic": acyclic,
        "node_ranks": node_ranks,
    }
