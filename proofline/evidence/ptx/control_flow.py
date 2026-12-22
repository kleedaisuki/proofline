from __future__ import annotations

from typing import TYPE_CHECKING, Any

from proofline._native import ptx, ptx_program
from proofline._native.ptx_program import PollKind, PollSite

if TYPE_CHECKING:
    class _ClassifiedLoop(ptx.Loop):
        is_wait_spin: bool


_POLL: frozenset[str] = frozenset(("mbar_try_wait", "mbar_test_wait"))
_OTHER: PollSite = PollSite(PollKind.OTHER)
_EXCLUDED: PollSite = PollSite(PollKind.EXCLUDED)


def _poll_site(ins: dict[str, Any], labels: dict[str, int]) -> PollSite:
    family: str = ins["family"]
    operands: list[str] = ins["operands"]
    first: str = operands[0].strip() if operands else ""
    if family in _POLL:
        return PollSite(PollKind.WAIT, first) if first else _OTHER
    if family == "branch":
        return PollSite(PollKind.BRANCH, "", ins["pred"] or "", bool(ins["pred_neg"]), labels.get(first))
    opcode: str = ins["opcode"].lower()
    if family == "mov" and opcode.startswith("mov.pred") or family == "other" and opcode.startswith("not.pred"):
        if len(operands) < 2:
            return _OTHER
        src: str = operands[1].strip()
        invert: bool = opcode.startswith("not.pred") != src.startswith("!")
        return PollSite(PollKind.COPY, first, src.removeprefix("!").strip(), invert)
    return _OTHER if family == "other" else _EXCLUDED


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

    program: ptx_program.SiteProgram = ptx_program.SiteProgram(list(succs.values()), [*sorted_leaders, len(insns)])
    flow: ptx.ControlFlow = program.flow
    raw_loops: list[ptx.Loop] = flow.loops
    flags: list[bool] = [False] * len(raw_loops)
    if raw_loops and any(ins["family"] in _POLL for ins in insns):
        flags = program.wait_spins([_poll_site(ins, label_to_bb) for ins in insns])
    loops: list[_ClassifiedLoop] = [
        {**loop, "is_wait_spin": spin}
        for loop, spin in zip(raw_loops, flags, strict=True)
    ]
    reachable: set[int] = set(flow.preorder)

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
        "_program": program,
        "loops": loops,
        "unresolved_branches": unresolved_branches,
    }


def expand_dominance(cfg: dict[str, Any]) -> None:
    """Materialize transitive sets only for users of the public parser API."""
    cfg.pop("_program", None)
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
