from __future__ import annotations

from typing import TYPE_CHECKING, Any

from proofline._native import ptx

if TYPE_CHECKING:
    class _ClassifiedLoop(ptx.Loop):
        is_wait_spin: bool


def _ancestors(parents: list[int | None]) -> dict[int, set[int]]:
    """Materialize the public CFG's transitive sets from compact native parent links."""
    result: dict[int, set[int]] = {}
    for vertex, parent in enumerate(parents):
        if parent is None or vertex in result:
            continue
        chain: list[int] = []
        cursor: int = vertex
        while cursor not in result:
            chain.append(cursor)
            previous: int | None = parents[cursor]
            if previous is None or previous == cursor:
                break
            cursor = previous
        inherited: set[int] = result.get(cursor, set())
        for node in reversed(chain):
            inherited = inherited | {node}
            result[node] = inherited
    return result


def _build_cfg_and_loops(
    insns: list[dict[str, Any]],
    branchtargets: dict[str, list[str]],
) -> dict[str, Any]:
    """Build basic blocks, CFG with explicit EXIT, dominators, can_exit post-dominators, and reducible/irreducible loops."""
    if not insns:
        return {
            "blocks": [],
            "exit_id": 0,
            "succs": {0: []},
            "preds": {0: []},
            "edge_conds": {},
            "reachable": set(),
            "can_exit": {0},
            "dom": {},
            "pdom": {0: {0}},
            "loops": [],
            "unresolved_branches": [],
        }

    label_to_ins_idx: dict[str, int] = {}
    for ins in insns:
        for lbl in ins["labels"]:
            label_to_ins_idx[lbl] = ins["idx"]

    leaders: set[int] = {0}
    for idx, ins in enumerate(insns):
        if ins["labels"]:
            leaders.add(idx)
        if ins["family"] in ("branch", "branch_indirect", "ret", "exit"):
            if idx + 1 < len(insns):
                leaders.add(idx + 1)
            if ins["family"] == "branch" and ins["operands"]:
                tgt = ins["operands"][0].strip()
                if tgt in label_to_ins_idx:
                    leaders.add(label_to_ins_idx[tgt])
            elif ins["family"] == "branch_indirect" and len(ins["operands"]) >= 2:
                bt_key = ins["operands"][1].strip()
                for tgt in branchtargets.get(bt_key, []):
                    if tgt in label_to_ins_idx:
                        leaders.add(label_to_ins_idx[tgt])

    sorted_leaders = sorted(leaders)
    blocks: list[dict[str, Any]] = []
    ins_to_bb: dict[int, int] = {}
    label_to_bb: dict[str, int] = {}
    for b_id, start in enumerate(sorted_leaders):
        end = sorted_leaders[b_id + 1] if b_id + 1 < len(sorted_leaders) else len(insns)
        b_ins = insns[start:end]
        for ii in b_ins:
            ins_to_bb[ii["idx"]] = b_id
            for lbl in ii["labels"]:
                label_to_bb[lbl] = b_id
        blocks.append({
            "id": b_id,
            "start_idx": start,
            "end_idx": end,
            "insns": b_ins,
            "labels": list(b_ins[0]["labels"]),
        })

    n_b = len(blocks)
    exit_id = n_b
    succs: dict[int, list[int]] = {i: [] for i in range(n_b + 1)}
    preds: dict[int, list[int]] = {i: [] for i in range(n_b + 1)}
    # edge_conds[(u, v)] = (pred_reg, taken_truth, term_ins_idx)
    edge_conds: dict[tuple[int, int], tuple[str, bool, int]] = {}
    unresolved_branches: list[dict[str, Any]] = []

    def _add_edge(u: int, v: int, cond: tuple[str, bool, int] | None = None) -> None:
        if v not in succs[u]:
            succs[u].append(v)
            preds[v].append(u)
            if cond is not None:
                edge_conds[(u, v)] = cond
        elif cond is not None and (u, v) in edge_conds and edge_conds[(u, v)] != cond:
            # Both taken and fallthrough go to same target -> edge is unconditional
            del edge_conds[(u, v)]

    for b in blocks:
        u = b["id"]
        last = b["insns"][-1]
        fam = last["family"]
        p_reg = last["pred"]
        p_neg = bool(last["pred_neg"])
        idx_last = last["idx"]

        if fam in ("ret", "exit"):
            if p_reg:
                # Predicated ret/exit: taken -> EXIT, not-taken -> fallthrough! (Fixes PTX-17)
                _add_edge(u, exit_id, (p_reg, not p_neg, idx_last))
                nxt = u + 1 if u + 1 < n_b else exit_id
                _add_edge(u, nxt, (p_reg, p_neg, idx_last))
            else:
                _add_edge(u, exit_id)
        elif fam == "branch":
            tgt_name = last["operands"][0].strip() if last["operands"] else ""
            tgt_bb = label_to_bb.get(tgt_name)
            if tgt_bb is None:
                unresolved_branches.append({
                    "code": "PTX-UNRESOLVED-CFG",
                    "line": last["line"],
                    "message": f"Branch target {tgt_name!r} could not be resolved.",
                })
                if p_reg and u + 1 < n_b:
                    _add_edge(u, u + 1, (p_reg, p_neg, idx_last))
                else:
                    _add_edge(u, exit_id)
            else:
                if p_reg:
                    _add_edge(u, tgt_bb, (p_reg, not p_neg, idx_last))
                    nxt = u + 1 if u + 1 < n_b else exit_id
                    _add_edge(u, nxt, (p_reg, p_neg, idx_last))
                else:
                    _add_edge(u, tgt_bb)
        elif fam == "branch_indirect":
            bt_key = last["operands"][1].strip() if len(last["operands"]) >= 2 else ""
            t_list = branchtargets.get(bt_key, [])
            if not t_list:
                unresolved_branches.append({
                    "code": "PTX-UNRESOLVED-CFG",
                    "line": last["line"],
                    "instr_idx": idx_last,
                    "message": f"Indirect branch 'brx.idx' target list {bt_key!r} is unresolved.",
                })
                _add_edge(u, exit_id)
            else:
                resolved_any = False
                for tn in t_list:
                    t_bb = label_to_bb.get(tn)
                    if t_bb is not None:
                        _add_edge(u, t_bb)
                        resolved_any = True
                    else:
                        # Record EVERY missing target in `.branchtargets` individually! (PTX-17)
                        unresolved_branches.append({
                            "code": "PTX-UNRESOLVED-CFG",
                            "line": last["line"],
                            "instr_idx": idx_last,
                            "message": f"Indirect branch 'brx.idx' target {tn!r} in {bt_key!r} could not be resolved.",
                        })
                if not resolved_any:
                    _add_edge(u, exit_id)
            if p_reg:
                nxt = u + 1 if u + 1 < n_b else exit_id
                _add_edge(u, nxt, (p_reg, p_neg, idx_last))
        else:
            nxt = u + 1 if u + 1 < n_b else exit_id
            _add_edge(u, nxt)

    flow: ptx.ControlFlow = ptx.analyze_cfg(list(succs.values()))
    loops: list[_ClassifiedLoop] = []
    reachable: set[int] = set(flow.preorder)

    # Classify wait-spin loops strictly: supports BOTH `mbarrier.try_wait` and `mbarrier.test_wait` polling back-edges,
    # INCLUDING predicate copies/inversions (`mov.pred %p2, %p1` / `not.pred %p2, %p1`)! (PTX-16, #73 #16)
    for lp in flow.loops:
        lp_insns = [ii for bid in lp["blocks"] for ii in blocks[bid]["insns"]]
        fams = {ii["family"] for ii in lp_insns}
        poll_pol: dict[str, bool] = {}  # pred_reg -> True iff ready when predicate is True
        for ii in lp_insns:
            if ii["family"] in ("mbar_try_wait", "mbar_test_wait") and ii["operands"]:
                poll_pol[ii["operands"][0].strip()] = True
        # Fixpoint propagate readiness predicates across `mov.pred` and `not.pred`
        # Reassigned predicate registers can form cycles (including self-negation).
        # A conflicting inferred polarity cannot certify a polling back-edge.
        changed_pol = True
        ambiguous: set[str] = set()
        while changed_pol:
            changed_pol = False
            for ii in lp_insns:
                op_l = ii["opcode"].lower()
                ops_i = ii["operands"]
                if len(ops_i) < 2:
                    continue
                if (ii["family"] == "mov" and op_l.startswith("mov.pred")) or op_l.startswith("not.pred"):
                    dst_p = ops_i[0].strip()
                    src_raw = ops_i[1].strip()
                    inv = op_l.startswith("not.pred")
                    if src_raw.startswith("!"):
                        inv = not inv
                        src_raw = src_raw[1:].strip()
                    if dst_p in ambiguous:
                        continue
                    if src_raw in ambiguous:
                        ambiguous.add(dst_p)
                        poll_pol.pop(dst_p, None)
                        changed_pol = True
                    elif src_raw in poll_pol:
                        new_pol = (not poll_pol[src_raw]) if inv else poll_pol[src_raw]
                        if dst_p in poll_pol and poll_pol[dst_p] != new_pol:
                            ambiguous.add(dst_p)
                            del poll_pol[dst_p]
                            changed_pol = True
                        elif dst_p not in poll_pol:
                            poll_pol[dst_p] = new_pol
                            changed_pol = True
        back_edge_polls_ready = False
        lp_bset = set(lp["blocks"])
        for latch in lp["latches"]:
            last = blocks[latch]["insns"][-1]
            if last["family"] == "branch" and last["pred"] in poll_pol:
                ready_when_true = poll_pol[last["pred"]]
                if bool(last["pred_neg"]) == ready_when_true:
                    back_edge_polls_ready = True
        if not back_edge_polls_ready:
            # Also recognize inverted-polarity spin loops: `@%ready bra EXIT; ... bra HEADER;`
            for bid in lp["blocks"]:
                if not blocks[bid]["insns"]:
                    continue
                last = blocks[bid]["insns"][-1]
                if last["family"] == "branch" and last["pred"] in poll_pol and last["operands"]:
                    ready_when_true = poll_pol[last["pred"]]
                    if bool(last["pred_neg"]) != ready_when_true:
                        tgt_b = label_to_bb.get(last["operands"][0].strip())
                        if tgt_b is not None and tgt_b not in lp_bset and any(nb in lp_bset for nb in succs.get(bid, [])):
                            back_edge_polls_ready = True
                            break
        mov_ok = all(ii["opcode"].lower().startswith("mov.pred") for ii in lp_insns if ii["family"] == "mov")
        is_wait_spin: bool = bool(
            back_edge_polls_ready
            and mov_ok
            and fams.issubset({"mbar_try_wait", "mbar_test_wait", "branch", "mov", "other"})
        )
        loops.append({**lp, "is_wait_spin": is_wait_spin})

    return {
        "blocks": blocks,
        "exit_id": exit_id,
        "ins_to_bb": ins_to_bb,
        "label_to_bb": label_to_bb,
        "succs": succs,
        "preds": preds,
        "edge_conds": edge_conds,
        "reachable": reachable,
        "_flow": flow,
        "loops": loops,
        "unresolved_branches": unresolved_branches,
    }


def expand_dominance(cfg: dict[str, Any]) -> None:
    """Materialize transitive sets only for users of the public parser API."""
    flow: ptx.ControlFlow | None = cfg.pop("_flow", None)
    if flow is None:
        return  # Empty kernels already have the public graph representation.
    cfg["dom"] = _ancestors(flow.immediate)
    post: dict[int, set[int]] = _ancestors(flow.post_immediate)
    cfg["can_exit"] = set(post)
    # A non-exiting live block only post-dominates itself.
    for block in cfg["reachable"] - cfg["can_exit"]:
        post[block] = {block}
    cfg["pdom"] = post
