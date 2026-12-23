from __future__ import annotations

from collections import deque
from typing import Any

from proofline.evidence.ptx.audit_context import AuditContext
from proofline.evidence.ptx.operands import _extract_dst_regs
from proofline.evidence.ptx.reader import _decode_ptx_int_literal


def check_elections(ctx: AuditContext) -> None:
    known_shared: set[str] = ctx.known_shared
    ins_env_in: dict[int, dict[str, dict[str, Any]]] = ctx.ins_env_in
    eff_guards_by_idx: dict[int, list[dict[str, Any]]] = ctx.eff_guards_by_idx
    kernel: dict[str, Any] = ctx.kernel
    cfg = kernel["cfg"]
    blocks = cfg["blocks"]
    succs = cfg["succs"]
    loops: list[dict[str, Any]] = cfg["loops"]

    # -----------------------------------------------------------------------
    # 5. PTX-WARP-ELECT-SYNC (PTX-14: CFG path-obligation check across latch & next election)
    # -----------------------------------------------------------------------
    for lp in loops:
        if lp.get("is_wait_spin"):
            continue
        lp_bset = set(lp["blocks"])
        elect_defs: set[tuple[str, int]] = set()
        elect_sites: set[tuple[int, int]] = set()  # (bb, pos)
        for bid in lp["blocks"]:
            for pos, ins in enumerate(blocks[bid]["insns"]):
                if ins["family"] == "elect":
                    elect_sites.add((bid, pos))
                    for d in _extract_dst_regs(ins, known_shared):
                        elect_defs.add((d, ins["idx"]))
        if not elect_defs:
            continue

        # Find blocking wait-spin `mbarrier.try_wait`/`test_wait` AND elected TMA/expect_tx
        # (including branch-around `@!%e bra SK; ISSUE; SK:` via `eff_guards_by_idx`! PTX-14)
        wait_bbs: list[tuple[int, int, int]] = []  # (bid, pos_in_bb, ins_idx)
        tma_sites: list[dict[str, Any]] = []
        for bid in lp["blocks"]:
            for pos, ins in enumerate(blocks[bid]["insns"]):
                if ins["family"] in ("mbar_try_wait", "mbar_test_wait"):
                    wait_bbs.append((bid, pos, ins["idx"]))
                if ins["family"] in ("tma_load", "mbar_expect_tx"):
                    is_elected = any(
                        g["pred_info"][0] == "warp_elect" and g["truth"]
                        for g in eff_guards_by_idx.get(ins["idx"], [])
                    )
                    if not is_elected and ins["pred"] and not ins["pred_neg"]:
                        p_def = ins_env_in.get(ins["idx"], {}).get(ins["pred"], {}).get("def_id")
                        is_elected = (ins["pred"], p_def) in elect_defs
                    if is_elected:
                        tma_sites.append({"bid": bid, "pos": pos, "ins": ins})

        if not wait_bbs or not tma_sites:
            continue

        def _is_full_warp_barrier(ins: dict[str, Any]) -> bool:
            if ins["pred"] is not None:
                return False
            # Must not be dominated by an intra-warp / single-thread branch guard!
            for g in eff_guards_by_idx.get(ins["idx"], []):
                if g["pred_info"][0] in ("warp_elect", "thread_divergent", "cta_leader"):
                    return False
            if ins["family"] == "bar_sync":
                return ctx.is_full_barrier(ins)
            if ins["family"] == "bar_warp_sync":
                if not ins["operands"]:
                    return True
                op0 = ins["operands"][0].strip()
                mask = _decode_ptx_int_literal(op0)
                if mask is None:
                    mask = ins_env_in.get(ins["idx"], {}).get(op0, {}).get("const_int")
                # Must PROVE mask == 0xFFFFFFFF (never accept partial or unknown dynamic register masks! PTX-14)
                return mask is not None and (mask & 0xFFFFFFFF) == 0xFFFFFFFF
            return False

        # Exact 2-state CFG obligation check: starting right after every wait-spin exit inside `lp`,
        # does ANY barrier-free path reach the next `elect.sync` (including across loop latches)?
        # Passes BOTH sync-before-issue AND sync-after-issue-before-every-latch; catches missing,
        # bypassable, partial-mask, and branch-around-issue hazards! (PTX-14)
        lp_headers = set(lp.get("headers", [lp["header"]]))
        lp_latches = set(lp["latches"])
        bypassable = False
        for w_bid, w_pos, _ in wait_bbs:
            hit_sync_same_bb = False
            hit_elect_same_bb = False
            for p_i in range(w_pos + 1, len(blocks[w_bid]["insns"])):
                ii = blocks[w_bid]["insns"][p_i]
                if _is_full_warp_barrier(ii):
                    hit_sync_same_bb = True
                    break
                if (w_bid, p_i) in elect_sites:
                    hit_elect_same_bb = True
                    break
            if hit_elect_same_bb:
                bypassable = True
                break
            if hit_sync_same_bb:
                continue

            visited_st: set[tuple[int, bool]] = set()
            q_bfs: deque[tuple[int, bool]] = deque()
            for nb in succs[w_bid]:
                if nb in lp_bset and nb != w_bid:
                    crossed = w_bid in lp_latches and nb in lp_headers
                    q_bfs.append((nb, crossed))
            while q_bfs and not bypassable:
                cb, crossed = q_bfs.popleft()
                if (cb, crossed) in visited_st:
                    continue
                visited_st.add((cb, crossed))
                sync_in_cb = False
                for p_i, ii in enumerate(blocks[cb]["insns"]):
                    if _is_full_warp_barrier(ii):
                        sync_in_cb = True
                        break
                    if (cb, p_i) in elect_sites:
                        bypassable = True
                        break
                if bypassable or sync_in_cb:
                    continue
                for nb in succs[cb]:
                    if nb not in lp_bset:
                        continue
                    is_back = cb in lp_latches and nb in lp_headers
                    if is_back and crossed:
                        # Completed a full second iteration without encountering a full-warp barrier!
                        bypassable = True
                        break
                    nxt_st = (nb, crossed or is_back)
                    if nxt_st not in visited_st:
                        q_bfs.append(nxt_st)
            if bypassable:
                break

        if bypassable:
            t_ins = tma_sites[0]["ins"]
            ctx.report.add(
                "PTX-WARP-ELECT-SYNC", "sync_warp_elect", "high", t_ins["line"],
                f"Loop contains `elect.sync` -> mbarrier wait -> elected '{t_ins['opcode']}' with a CFG path reaching the next `elect.sync` without an unconditional full-warp `bar.warp.sync 0xffffffff`.",
                instr_idx=t_ins["idx"], detail_key=f"lp_{lp['header']}", reference="FA3 Bug 3 Fig. 21",
            )
