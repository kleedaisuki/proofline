from __future__ import annotations

from collections import deque
from typing import Any

from proofline.evidence.ptx.audit_context import AuditContext
from proofline.evidence.ptx.guards import (
    _guard_is_divergent_for_cta_bar,
    _guard_participant_bound,
    _is_statically_dead_guard,
)
from proofline.evidence.ptx.reader import _decode_ptx_int_literal


def check_barriers(ctx: AuditContext) -> None:
    reach_insns: list[dict[str, Any]] = ctx.reach_insns
    ins_env_in: dict[int, dict[str, dict[str, Any]]] = ctx.ins_env_in
    eff_guards_by_idx: dict[int, list[dict[str, Any]]] = ctx.eff_guards_by_idx
    wait_spin_waits: set[int] = ctx.wait_spin_waits
    kernel: dict[str, Any] = ctx.kernel
    cfg = kernel["cfg"]
    succs = cfg["succs"]
    reachable: set[int] = cfg["reachable"]
    exit_id: int = cfg["exit_id"]
    ins_to_bb: dict[int, int] = cfg.get("ins_to_bb", {})
    maxntid: int | None = kernel.get("maxntid")
    launch_dims: tuple[int, int, int] | None = kernel.get("launch_dims")
    reqntid: int | None = kernel.get("reqntid")

    # -----------------------------------------------------------------------
    # 3. PTX-BAR-DIVERGENT (PTX-11, #73 #14: polarity, exact .reqntid vs .maxntid,
    #    runtime count inconclusive, and ABBA ordered barrier sequence check)
    # -----------------------------------------------------------------------
    # BFS block order (for dynamic barrier ordering along warp-specialized arms)
    bb_bfs_rank: dict[int, int] = {0: 0}
    _bq_ord = deque([0])
    while _bq_ord:
        _cb = _bq_ord.popleft()
        for _nb in succs.get(_cb, []):
            if _nb != exit_id and _nb in reachable and _nb not in bb_bfs_rank:
                bb_bfs_rank[_nb] = len(bb_bfs_rank)
                _bq_ord.append(_nb)

    bar_sync_sites: list[dict[str, Any]] = []
    for ins in reach_insns:
        fam = ins["family"]
        if fam not in ("bar_sync", "bar_arrive", "mbar_try_wait", "mbar_test_wait"):
            continue
        if fam in ("mbar_try_wait", "mbar_test_wait") and ins["idx"] not in wait_spin_waits:
            # Non-spinning try_wait/test_wait is nonblocking (never flag nonblocking probes!)
            continue
        eff_g = eff_guards_by_idx[ins["idx"]]
        if _is_statically_dead_guard(eff_g):
            continue
        is_rest, r_kind, prim_g = _guard_is_divergent_for_cta_bar(eff_g)
        bar_id = "0"
        if fam in ("bar_sync", "bar_arrive") and ins["operands"]:
            raw_bid = ins["operands"][0].strip()
            cid = _decode_ptx_int_literal(raw_bid)
            if cid is None:
                cid = ins_env_in.get(ins["idx"], {}).get(raw_bid, {}).get("const_int")
            bar_id = str(cid) if cid is not None else raw_bid
        exp_count = ctx.barrier_count(ins)

        bar_sync_sites.append({
            "ins": ins,
            "fam": fam,
            "bar_id": bar_id,
            "exp_count": exp_count,
            "has_explicit_count_op": bool(fam in ("bar_sync", "bar_arrive") and len(ins["operands"]) >= 2),
            "is_rest": is_rest,
            "r_kind": r_kind,
            "prim_g": prim_g,
            "eff_g": eff_g,
        })

    for site in bar_sync_sites:
        ins = site["ins"]
        fam = site["fam"]
        idx = ins["idx"]
        ln = ins["line"]
        # Check explicit participant count against exact `.reqntid` vs upper-bound `.maxntid` and runtime counts! (#73 #14)
        if site["has_explicit_count_op"]:
            if site["exp_count"] is None:
                ctx.report.complete = False
                ctx.report.add(
                    "PTX-BAR-UNPROVED", "sync_divergence", "medium", ln,
                    f"'{ins['opcode']}' uses a runtime participant count that cannot be statically proved <= CTA launch size.",
                    instr_idx=idx, detail_key="runtime_count", reference="arXiv:2612.05654 §4.1(1)",
                )
            else:
                ec = int(site["exp_count"])
                if maxntid is not None and maxntid < ec:
                    ctx.report.add(
                        "PTX-BAR-DIVERGENT", "sync_divergence", "high", ln,
                        f"'{ins['opcode']}' requires {ec} participants, exceeding CTA launch bound maxntid={maxntid}.",
                        instr_idx=idx, detail_key="exceeds_maxntid", reference="PTX-11 / arXiv:2612.05654 §4.1(1)",
                    )
                elif reqntid is not None and reqntid < ec:
                    ctx.report.add(
                        "PTX-BAR-DIVERGENT", "sync_divergence", "high", ln,
                        f"'{ins['opcode']}' requires {ec} participants, exceeding exact launch reqntid={reqntid}.",
                        instr_idx=idx, detail_key="exceeds_reqntid", reference="PTX-11 / arXiv:2612.05654 §4.1(1)",
                    )
                elif reqntid is None and ec > 1:
                    ctx.report.add(
                        "PTX-BAR-DIVERGENT", "sync_divergence", "high", ln,
                        f"'{ins['opcode']}' requires {ec} participants, but kernel lacks exact `.reqntid >= {ec}` (`.maxntid` is only an upper bound; a smaller launch will deadlock).",
                        instr_idx=idx, detail_key="no_reqntid_for_count", reference="arXiv:2612.05654 §4.1(1)",
                    )
        if not site["is_rest"]:
            continue
        r_kind = site["r_kind"]
        if r_kind in ("thread_divergent", "cta_leader_only", "cta_leader_excluded", "warp_elect"):
            ctx.report.add(
                "PTX-BAR-DIVERGENT", "sync_divergence", "high", ln,
                f"Blocking barrier '{ins['opcode']}' executes under non-uniform guard ({r_kind}); causes warp/CTA deadlock.",
                instr_idx=idx, detail_key=r_kind, reference="arXiv:2612.05654 §4.1(1)",
            )
            continue

        # Warp-subset guard on bar.sync / barrier.sync:
        if fam in ("bar_sync", "bar_arrive"):
            part_bound = _guard_participant_bound(site["eff_g"], launch_dims)
            if site["exp_count"] is not None:
                if part_bound is not None and part_bound < site["exp_count"]:
                    ctx.report.add(
                        "PTX-BAR-DIVERGENT", "sync_divergence", "high", ln,
                        f"'{ins['opcode']}' requires {site['exp_count']} participants, but active guard allows at most {part_bound} threads.",
                        instr_idx=idx, detail_key="short_count", reference="PTX-11 / arXiv:2612.05654 §4.1(1)",
                    )
            elif not site["has_explicit_count_op"]:
                # Full-CTA bar.sync under warp-subset guard requires IDENTICAL ORDERED barrier ID sequences on both arms! (#73 #14)
                pg = site["prim_g"]
                same_arm_sites: list[dict[str, Any]] = []
                comp_arm_sites: list[dict[str, Any]] = []
                if pg is not None and pg["def_id"] is not None:
                    for other in bar_sync_sites:
                        if other["fam"] != fam or other["has_explicit_count_op"]:
                            continue
                        og = other["prim_g"]
                        if og is not None and og["pred"] == pg["pred"] and og["def_id"] == pg["def_id"]:
                            if og["truth"] == pg["truth"]:
                                same_arm_sites.append(other)
                            else:
                                comp_arm_sites.append(other)
                same_seq = [
                    s["bar_id"]
                    for s in sorted(same_arm_sites, key=lambda x: (bb_bfs_rank.get(ins_to_bb[x["ins"]["idx"]], 10**9), x["ins"]["idx"]))
                ]
                comp_seq = [
                    s["bar_id"]
                    for s in sorted(comp_arm_sites, key=lambda x: (bb_bfs_rank.get(ins_to_bb[x["ins"]["idx"]], 10**9), x["ins"]["idx"]))
                ]
                if not comp_seq or len(same_seq) != len(comp_seq):
                    ctx.report.add(
                        "PTX-BAR-DIVERGENT", "sync_divergence", "high", ln,
                        f"Unbalanced warp-specialized '{ins['opcode']} {site['bar_id']}' ({len(same_seq)} barrier site(s) on this arm vs {len(comp_seq)} on complement).",
                        instr_idx=idx, detail_key="unbalanced_warp_spec", reference="arXiv:2612.05654 §4.2",
                    )
                elif same_seq != comp_seq:
                    ctx.report.add(
                        "PTX-BAR-DIVERGENT", "sync_divergence", "high", ln,
                        f"Warp-specialized branches execute CTA barriers in conflicting order ({same_seq} vs {comp_seq}); causes ABBA deadlock.",
                        instr_idx=idx, detail_key="barrier_order_mismatch", reference="arXiv:2612.05654 §4.2",
                    )
