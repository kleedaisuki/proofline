from __future__ import annotations

from collections import deque
from typing import Any

from proofline.evidence.ptx.audit_context import AuditContext
from proofline.evidence.ptx.budgets import BUDGETS, AnalysisBudget
from proofline.evidence.ptx.guards import (
    _classify_cta_unique_guard,
    _is_statically_dead_guard,
)
from proofline.evidence.ptx.operands import (
    _COMMUTATIVE_ATOMIC_OPS,
    _access_width_bytes,
    _eval_operand_val,
    _parse_bracket_operand,
    _target_sets_overlap,
)
from proofline.evidence.ptx.reader import _decode_ptx_int_literal


def check_shared_memory(ctx: AuditContext) -> list[dict[str, Any]]:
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
    maxntid: int | None = kernel.get("maxntid")
    launch_dims: tuple[int, int, int] | None = kernel.get("launch_dims")
    reqntid: int | None = kernel.get("reqntid")

    # -----------------------------------------------------------------------
    # 4. PTX-SMEM-RACE (PTX-13: RAW, WAR, WAW, Cross-Branch, Loop-Carried,
    #    Disjoint Ranges, Strict Injectivity & Exact Val-Sig Fig. 15 Exemptions)
    # -----------------------------------------------------------------------
    exempted_patterns: list[dict[str, Any]] = []
    seen_exempts: set[tuple[str, int]] = set()

    def _record_exempt(pattern: str, ins: dict[str, Any], detail: str) -> None:
        ek = (pattern, ins["idx"])
        if ek not in seen_exempts:
            seen_exempts.add(ek)
            exempted_patterns.append({"pattern": pattern, "line": ins["line"], "detail": detail})

    def _extract_smem_access(ins: dict[str, Any]) -> dict[str, Any] | None:
        fam = ins["family"]
        op = ins["opcode"].lower()
        ops = ins["operands"]
        env = ins_env_in.get(ins["idx"], {})
        is_write = False
        is_atomic = False
        is_comm_atomic = False
        addr_op: str | None = None
        val_sig: tuple[Any, ...] | None = None

        if fam == "ld_shared" and len(ops) >= 2:
            addr_op = ops[1]
        elif fam == "st_shared" and len(ops) >= 2:
            is_write = True
            addr_op = ops[0]
            vv = _eval_operand_val(ops[1], env, known_shared)
            val_sig = vv.get("val_sig")
        elif fam == "atomic" and ".shared" in op:
            is_write = True
            is_atomic = True
            is_comm_atomic = any(c in op for c in _COMMUTATIVE_ATOMIC_OPS)
            for o in ops:
                if "[" in o:
                    addr_op = o
                    break
        else:
            return None

        if not addr_op:
            return None
        tgts = _parse_bracket_operand(addr_op, env, known_shared, maxntid=maxntid, launch_dims=launch_dims)
        if not tgts:
            tgts = frozenset({("<unknown_shared>", None, False, None)})
        all_priv = all(priv for _, _, priv, _ in tgts)
        eff_g = eff_guards_by_idx[ins["idx"]]
        if _is_statically_dead_guard(eff_g):
            return None
        uniq_st, det_sig = _classify_cta_unique_guard(eff_g, maxntid, launch_dims)
        single_thr = uniq_st in ("proven", "1d_assumed")
        if maxntid is not None and maxntid == 1:
            single_thr = True
            issuer_sig: tuple[Any, ...] | None = ("singleton_cta",)
        elif det_sig is not None:
            issuer_sig = det_sig
        elif single_thr:
            el_gs = tuple(
                (g["pred"], g["def_id"])
                for g in eff_g
                if g["pred_info"][0] == "warp_elect" and bool(g["truth"]) and g["def_id"] is not None
            )
            issuer_sig = ("warp_elect", el_gs) if el_gs else None
        else:
            issuer_sig = None
        # Include ALL thread-varying branch arms (not only warp_subset!) so concurrent thread-divergent arms are checked! (#73 #12)
        warp_arms = frozenset(
            (g["branch_bb"], g["truth"])
            for g in eff_g
            if g["branch_bb"] is not None and g["pred_info"][0] not in ("cta_uniform", "const_bool")
        )
        return {
            "ins": ins,
            "idx": ins["idx"],
            "line": ins["line"],
            "is_write": is_write,
            "is_atomic": is_atomic,
            "is_comm_atomic": is_comm_atomic,
            "atomic_op": op.split(".")[2] if (is_atomic and len(op.split(".")) > 2) else "",
            "tgts": tgts,
            "width": _access_width_bytes(op),
            "is_lane_private": all_priv,
            "single_thread": single_thr,
            "issuer_sig": issuer_sig,
            "val_sig": val_sig,
            "eff_g": eff_g,
            "warp_arms": warp_arms,
        }

    def _pair_is_smem_race(a1: dict[str, Any], a2: dict[str, Any]) -> str | None:
        """Return race direction ('RAW'|'WAR'|'WAW') if accesses `a1` and `a2` conflict, else None."""
        if not a1["is_write"] and not a2["is_write"]:
            return None
        if not _target_sets_overlap(a1["tgts"], a1["width"], a2["tgts"], a2["width"]):
            return None
        if a1["is_comm_atomic"] and a2["is_comm_atomic"] and a1["atomic_op"] == a2["atomic_op"]:
            return None
        if a1["is_lane_private"] and a2["is_lane_private"]:
            # Safe ONLY when every shared object accessed by both uses the EXACT SAME constant displacement
            # AND exact same affine lane stride >= max(w1, w2)! Flags `s+4*tid` vs `s+8*tid`! (PTX-13, #73 #12)
            w_req = max(int(a1["width"]), int(a2["width"]))
            all_same_slot = True
            for s1, o1, p1, st1 in a1["tgts"]:
                for s2, o2, p2, st2 in a2["tgts"]:
                    if s1 == s2 or s1.startswith("<") or s2.startswith("<"):
                        if not (
                            p1 and p2
                            and o1 is not None and o2 is not None and o1 == o2
                            and st1 is not None and st2 is not None and st1 == st2 and abs(st1) >= w_req
                        ):
                            all_same_slot = False
                            break
                if not all_same_slot:
                    break
            if all_same_slot:
                return None
        # Exempt single-thread pairs ONLY when both accesses are proven to run on the EXACT SAME issuer thread! (#83 #3)
        if a1["single_thread"] and a2["single_thread"] and a1["issuer_sig"] is not None and a1["issuer_sig"] == a2["issuer_sig"]:
            return None
        if a1["is_write"] and a2["is_write"]:
            # Fig. 15(1): exempt ONLY when BOTH write the provably identical constant/uniform value! (PTX-13)
            if a1["val_sig"] is not None and a1["val_sig"] == a2["val_sig"]:
                return None
            return "WAW"
        if a1["is_write"] and not a2["is_write"]:
            return "RAW"
        return "WAR"

    def _is_cta_smem_barrier(ins: dict[str, Any]) -> bool:
        fam = ins["family"]
        eff_b = eff_guards_by_idx.get(ins["idx"], [])
        if _is_statically_dead_guard(eff_b):
            return False
        if fam in ("cluster_wait",):
            return ins["pred"] is None
        if fam == "bar_sync":
            return ctx.is_full_barrier(ins)
        if fam == "bar_warp_sync":
            # In a single-warp CTA (`<= 32` threads), an unconditional full-mask `bar.warp.sync 0xffffffff`
            # synchronizes ordinary shared memory across all CTA lanes (proxy fence for async engines stays separate!). (#83 P1)
            cta_ub = maxntid if maxntid is not None else reqntid
            if cta_ub is not None and cta_ub <= 32 and ins["pred"] is None:
                if not any(g["pred_info"][0] not in ("cta_uniform", "const_bool") for g in eff_b):
                    env_b = ins_env_in.get(ins["idx"], {})
                    mask = _decode_ptx_int_literal(ins["operands"][0]) if ins["operands"] else None
                    if mask is None and ins["operands"]:
                        mask = env_b.get(ins["operands"][0].strip(), {}).get("const_int")
                    if mask is not None and (mask & 0xFFFFFFFF) == 0xFFFFFFFF:
                        return True
        if fam in ("mbar_try_wait", "mbar_test_wait") and ins["idx"] in wait_spin_waits:
            return ins["pred"] is None
        return False

    # Sequential + loop-carried shared memory history worklist (tracks BOTH reads and writes!)
    smem_acc_by_idx: dict[int, dict[str, Any]] = {}
    for ins in reach_insns:
        acc = _extract_smem_access(ins)
        if acc is not None:
            smem_acc_by_idx[ins["idx"]] = acc

    # Compact immutable history tuple: (ins_idx,) since all metadata is in smem_acc_by_idx[ins_idx]!
    smem_in: dict[int, frozenset[int]] = {0: frozenset()}
    sq = deque([0])
    in_sq = {0}
    smem_steps = 0
    budget: AnalysisBudget = BUDGETS["analysis"]
    max_smem_steps: int = max(budget.race_min_steps, budget.race_steps_per_block * len(blocks))
    while sq and smem_steps < max_smem_steps:
        smem_steps += 1
        bid = sq.popleft()
        in_sq.discard(bid)
        if bid == exit_id or bid not in reachable:
            continue
        cur_h = set(smem_in[bid])
        for ins in blocks[bid]["insns"]:
            if _is_cta_smem_barrier(ins):
                cur_h.clear()
            elif ins["idx"] in smem_acc_by_idx:
                cur_h.add(ins["idx"])
        cur_hf = frozenset(cur_h)
        for nb in succs[bid]:
            if nb == exit_id or nb not in reachable:
                continue
            if nb not in smem_in:
                smem_in[nb] = cur_hf
                if nb not in in_sq:
                    sq.append(nb)
                    in_sq.add(nb)
            else:
                merged = smem_in[nb] | cur_hf
                if merged != smem_in[nb]:
                    smem_in[nb] = merged
                    if nb not in in_sq:
                        sq.append(nb)
                        in_sq.add(nb)

    if sq:
        ctx.report.complete = False
        ctx.report.budget_exhausted = True
        ctx.report.add(
            "PTX-ANALYSIS-INCOMPLETE", "budget_exhausted", "medium", kernel["line"],
            "Shared-memory race worklist did not converge within step budget.",
            instr_idx=-1, detail_key="smem_worklist",
        )
    else:
        for bid in sorted(b for b in reachable if b != exit_id):
            cur_h = set(smem_in[bid])
            for ins in blocks[bid]["insns"]:
                if _is_cta_smem_barrier(ins):
                    cur_h.clear()
                    continue
                acc = smem_acc_by_idx.get(ins["idx"])
                if acc is None:
                    continue
                # Single-instruction multi-thread WAW (e.g. `st.volatile.shared.u32 [s], %tid_val`)
                if acc["is_write"] and not acc["is_lane_private"] and not acc["single_thread"]:
                    if acc["is_comm_atomic"]:
                        _record_exempt("commutative_atomic_reduction", ins, f"Commutative atomic '{ins['opcode']}' on shared memory.")
                    elif acc["val_sig"] is not None:
                        _record_exempt("same_value_store", ins, f"Uniform/constant value store '{ins['opcode']}' on shared memory.")
                    else:
                        ctx.report.add(
                            "PTX-SMEM-RACE", "data_race", "high", ins["line"],
                            f"Multi-thread WAW data race: '{ins['opcode']}' writes thread-varying values to shared memory without lane-private indexing.",
                            instr_idx=ins["idx"], detail_key="self_waw", reference="TileOPs #1584/#1727",
                        )

                # Sequential / loop-carried RAW, WAR, WAW against incoming history
                for prev_idx in sorted(cur_h):
                    if prev_idx == ins["idx"]:
                        continue
                    prev_acc = smem_acc_by_idx[prev_idx]
                    rdir = _pair_is_smem_race(prev_acc, acc)
                    if rdir is not None:
                        ctx.report.add(
                            "PTX-SMEM-RACE", "data_race", "high", ins["line"],
                            f"Unordered {rdir} shared-memory data race between line {prev_acc['line']} ('{prev_acc['ins']['opcode']}') and line {ins['line']} ('{ins['opcode']}') with no CTA barrier.",
                            instr_idx=ins["idx"], detail_key=f"{rdir}:{prev_idx}", reference="TileOPs #1584/#1727",
                        )
                        break
                cur_h.add(ins["idx"])

    # Cross-branch concurrent warp-specialization RAW/WAR/WAW within the same CTA phase (PTX-13!)
    # Assign CTA phase IDs along CFG (incrementing on CTA barrier)
    phase_of_bb: dict[int, int] = {0: 0}
    pq = deque([0])
    while pq:
        bid = pq.popleft()
        if bid == exit_id or bid not in reachable:
            continue
        p_cur = phase_of_bb[bid]
        for ins in blocks[bid]["insns"]:
            if _is_cta_smem_barrier(ins):
                p_cur += 1
        for nb in succs[bid]:
            if nb == exit_id or nb not in reachable:
                continue
            if nb not in phase_of_bb:
                phase_of_bb[nb] = p_cur
                pq.append(nb)

    accs_by_phase: dict[int, list[dict[str, Any]]] = {}
    for bid in sorted(b for b in reachable if b != exit_id):
        p_cur = phase_of_bb.get(bid, 0)
        for ins in blocks[bid]["insns"]:
            if _is_cta_smem_barrier(ins):
                p_cur += 1
            elif ins["idx"] in smem_acc_by_idx:
                accs_by_phase.setdefault(p_cur, []).append(smem_acc_by_idx[ins["idx"]])

    for phase_id, p_accs in accs_by_phase.items():
        for i_a in range(len(p_accs)):
            a1 = p_accs[i_a]
            if not a1["warp_arms"]:
                continue
            for i_b in range(i_a + 1, len(p_accs)):
                a2 = p_accs[i_b]
                if not a2["warp_arms"]:
                    continue
                # Opposite arms of the same warp-splitting branch execute CONCURRENTLY across warps!
                concurrent_warps = any(
                    b1 == b2 and t1 != t2
                    for (b1, t1) in a1["warp_arms"]
                    for (b2, t2) in a2["warp_arms"]
                )
                if not concurrent_warps:
                    continue
                rdir = _pair_is_smem_race(a1, a2)
                if rdir is not None:
                    ctx.report.add(
                        "PTX-SMEM-RACE", "data_race", "high", a2["line"],
                        f"Cross-warp concurrent {rdir} shared-memory race across warp-specialized branches (line {a1['line']} vs line {a2['line']}) in CTA phase {phase_id}.",
                        instr_idx=a2["idx"], detail_key=f"xbranch_{rdir}:{a1['idx']}", reference="PTX-13 / TileOPs #1584",
                    )

    return exempted_patterns
