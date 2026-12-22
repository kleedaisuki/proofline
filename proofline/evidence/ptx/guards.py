from __future__ import annotations

from typing import Any

from proofline._native import ptx
from proofline.evidence.ptx.operands import _new_reg_val


def _compute_versioned_bb_guards(
    cfg: dict[str, Any],
    ins_env_in: dict[int, dict[str, dict[str, Any]]],
) -> dict[int, list[dict[str, Any]]]:
    """Compute exact versioned control-flow guards per reachable BB via conditional-edge dominance (PTX-17, PTX-21)."""
    reachable = cfg["reachable"]
    edge_conds = cfg["edge_conds"]
    flow: ptx.ControlFlow = cfg["_flow"]
    exit_id = cfg["exit_id"]

    guards: dict[int, list[dict[str, Any]]] = {b: [] for b in reachable if b != exit_id}

    for (u, v), (pred_reg, taken_truth, term_idx) in edge_conds.items():
        if u not in reachable or v not in reachable or v == exit_id:
            continue
        controlled: list[int] = flow.guarded_by(u, v)
        if not controlled:
            continue

        p_val = ins_env_in.get(term_idx, {}).get(pred_reg, _new_reg_val())
        g_rec = {
            "branch_bb": u,
            "target_bb": v,
            "pred": pred_reg,
            "def_id": p_val.get("def_id"),
            "truth": bool(taken_truth),
            "pred_info": p_val.get("pred_info", ("unknown",)),
        }
        for b in controlled:
            if b != exit_id:
                guards[b].append(g_rec)

    return guards


def _effective_guards_for_ins(
    ins: dict[str, Any],
    bb_id: int,
    bb_guards: dict[int, list[dict[str, Any]]],
    env_in: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine dominating versioned CFG guards with the instruction's own `@p` / `@!p` predicate."""
    out = list(bb_guards.get(bb_id, []))
    if ins["pred"]:
        p_reg = ins["pred"]
        p_val = env_in.get(p_reg, _new_reg_val())
        out.append({
            "branch_bb": None,
            "target_bb": None,
            "pred": p_reg,
            "def_id": p_val.get("def_id"),
            "truth": not bool(ins["pred_neg"]),
            "pred_info": p_val.get("pred_info", ("unknown",)),
        })
    return out


def _guards_disjoint(g1: list[dict[str, Any]], g2: list[dict[str, Any]]) -> bool:
    """Return True iff guard lists `g1` and `g2` have provably disjoint participant sets."""
    for a in g1:
        for b in g2:
            if a["pred"] == b["pred"] and a["def_id"] is not None and a["def_id"] == b["def_id"] and a["truth"] != b["truth"]:
                return True
            if a["branch_bb"] is not None and a["branch_bb"] == b["branch_bb"] and a["truth"] != b["truth"]:
                # Same branch opposite arms -> disjoint only if same predicate definition (always true for same branch_bb!)
                return True
    return False


def _classify_cta_unique_guard(
    eff_guards: list[dict[str, Any]],
    maxntid: int | None,
    launch_dims: tuple[int, int, int] | None = None,
) -> tuple[str, tuple[Any, ...] | None]:
    """Classify CTA-uniqueness of `eff_guards` -> `(status, deterministic_leader_sig)`.

    `status` is one of:
      - `"dead"`: statically False guard (0 threads execute)
      - `"proven"`: provably <= 1 thread per CTA for all legal launches matching kernel directives
      - `"1d_assumed"`: <= 1 thread ONLY under an unstated 1D launch assumption (`ntid.y == ntid.z == 1`)
      - `"violated"`: multiple threads can execute concurrently
    `deterministic_leader_sig` is non-None ONLY when the exact same deterministic CTA-leader thread executes
    (never for `elect.sync` or conditional `(tid==0) && %q`!). (#73 #10, #73 #11)
    """
    zero_axes: set[str] = set()
    uncond_zero_axes: set[str] = set()
    has_warp_elect = False
    has_warp0 = False
    has_cond_leader = False
    for g in eff_guards:
        pi = g["pred_info"]
        truth = bool(g["truth"])
        if pi[0] == "const_bool":
            if truth != bool(pi[1]):
                return "dead", None
            continue
        if pi[0] == "cta_leader" and truth == bool(pi[1]):
            axes = pi[2] if len(pi) >= 3 else frozenset({"x"})
            zero_axes.update(axes)
            uncond_zero_axes.update(axes)
        elif pi[0] == "cta_leader_cond" and truth == bool(pi[1]):
            axes = pi[2] if len(pi) >= 3 else frozenset({"x"})
            zero_axes.update(axes)
            has_cond_leader = True
        if pi[0] == "warp_elect" and truth:
            has_warp_elect = True
        if pi[0] == "warp_subset" and truth and bool(pi[2]):  # is_warp0 == True (e.g. tid < 32 or warpid == 0)
            has_warp0 = True

    if launch_dims is not None:
        req_axes = {"x"}
        if launch_dims[1] > 1:
            req_axes.add("y")
        if launch_dims[2] > 1:
            req_axes.add("z")
        if req_axes <= zero_axes:
            det_sig = ("tid_zero", frozenset(req_axes)) if (req_axes <= uncond_zero_axes and not has_cond_leader and not has_warp_elect) else None
            return "proven", det_sig
        if has_warp_elect:
            if maxntid is not None and maxntid <= 32:
                return "proven", None
            if has_warp0 and (req_axes - {"x"} <= zero_axes):
                return "proven", None
        return "violated", None

    # No `.reqntid`/`.maxntid` launch dimensions declared:
    if {"x", "y", "z"} <= zero_axes:
        det_sig = ("tid_zero", frozenset({"x", "y", "z"})) if ({"x", "y", "z"} <= uncond_zero_axes and not has_cond_leader and not has_warp_elect) else None
        return "proven", det_sig
    if "x" in zero_axes:
        det_sig = ("tid_zero", frozenset(zero_axes)) if ("x" in uncond_zero_axes and not has_cond_leader and not has_warp_elect) else None
        return "1d_assumed", det_sig
    if has_warp_elect and has_warp0:
        return "1d_assumed", None
    return "violated", None


def _is_statically_dead_guard(eff_guards: list[dict[str, Any]]) -> bool:
    """Return True iff `eff_guards` is statically unsatisfiable (constant False or contradictory predicates) (#83 P1)."""
    seen_defs: dict[tuple[str, int], bool] = {}
    seen_bbs: dict[int, bool] = {}
    for g in eff_guards:
        pi = g.get("pred_info", ("unknown",))
        truth = bool(g["truth"])
        if pi and pi[0] == "const_bool" and truth != bool(pi[1]):
            return True
        did = g.get("def_id")
        if did is not None:
            k = (g["pred"], did)
            if k in seen_defs and seen_defs[k] != truth:
                return True
            seen_defs[k] = truth
        bbb = g.get("branch_bb")
        if bbb is not None:
            if bbb in seen_bbs and seen_bbs[bbb] != truth:
                return True
            seen_bbs[bbb] = truth
    return False


def _guard_issuer_multiplicity(
    eff_guards: list[dict[str, Any]],
    maxntid: int | None,
    reqntid: int | None,
    launch_dims: tuple[int, int, int] | None = None,
) -> tuple[int, int | None]:
    """Compute `(min_issuers, max_issuers)` active threads within a CTA given CTA-uniform guards hold (#83 #1/#2)."""
    if _is_statically_dead_guard(eff_guards):
        return 0, 0
    cta_min = int(reqntid) if reqntid is not None else 1
    cta_max: int | None = int(reqntid) if reqntid is not None else (int(maxntid) if maxntid is not None else None)

    t_guards = [g for g in eff_guards if g["pred_info"][0] not in ("cta_uniform", "const_bool")]
    if not t_guards:
        return cta_min, cta_max

    uniq_st, det_sig = _classify_cta_unique_guard(eff_guards, maxntid, launch_dims)
    has_cond_leader = any(g["pred_info"][0] == "cta_leader_cond" for g in t_guards)
    has_unknown_div = any(g["pred_info"][0] in ("thread_divergent", "unknown", "warp_uniform") for g in t_guards)
    has_elect = any(g["pred_info"][0] == "warp_elect" and bool(g["truth"]) for g in t_guards)

    if uniq_st == "proven":
        if det_sig is not None and not has_cond_leader and not has_unknown_div:
            return 1, 1
        if has_elect and not has_cond_leader and not has_unknown_div:
            return 1, 1
        return 0, 1
    if uniq_st == "1d_assumed":
        if not has_cond_leader and not has_unknown_div and launch_dims is None:
            return 1, cta_max
        return 0, cta_max

    # Check pure `warp_elect` across all warps in the CTA (e.g. `elect.sync` without `warp0`)
    if has_elect and all(g["pred_info"][0] == "warp_elect" and bool(g["truth"]) for g in t_guards):
        if reqntid is not None:
            nw = max(1, (int(reqntid) + 31) // 32)
            return nw, nw
        if cta_max is not None:
            return 1, max(1, (cta_max + 31) // 32)
        return 1, None

    # Exact 1D single-predicate partition counts when `.reqntid` is declared (e.g. `tid.x < 32` vs `!(tid.x < 32)`)
    is_1d_exact = reqntid is not None and launch_dims is not None and launch_dims[1] == 1 and launch_dims[2] == 1
    if len(t_guards) == 1 and is_1d_exact:
        g0 = t_guards[0]
        pi = g0["pred_info"]
        truth = bool(g0["truth"])
        n_tot = int(reqntid)
        if pi[0] == "warp_subset":
            c = int(pi[1])
            cnt = min(n_tot, c) if truth else max(0, n_tot - c)
            return cnt, cnt
        if pi[0] == "warp_subset_ge":
            c = int(pi[1])
            cnt = max(0, n_tot - c) if truth else min(n_tot, c)
            return cnt, cnt
        if pi[0] == "cta_leader" and truth != bool(pi[1]):
            cnt = max(0, n_tot - 1)
            return cnt, cnt

    # Conservative upper bound from `_guard_participant_bound`
    ub = _guard_participant_bound(t_guards, launch_dims)
    if ub is not None:
        if has_elect:
            ub = max(1, (ub + 31) // 32)
        if cta_max is not None:
            ub = min(ub, cta_max)
        return 0, ub
    if has_elect and cta_max is not None:
        return 0, max(1, (cta_max + 31) // 32)
    return 0, cta_max


def _is_cta_unique_guard(
    eff_guards: list[dict[str, Any]],
    maxntid: int | None,
    launch_dims: tuple[int, int, int] | None = None,
) -> bool:
    """Return True iff `eff_guards` proves (or under 1D assumption implies) at most ONE thread per CTA executes (PTX-05)."""
    st, _ = _classify_cta_unique_guard(eff_guards, maxntid, launch_dims)
    return st in ("proven", "1d_assumed")


def _guard_participant_bound(
    eff_guards: list[dict[str, Any]],
    launch_dims: tuple[int, int, int] | None = None,
) -> int | None:
    """Return upper bound on participating threads implied by `eff_guards`, or None if full CTA / unknown."""
    bound: int | None = None
    if _is_cta_unique_guard(eff_guards, None, launch_dims):
        return 1
    for g in eff_guards:
        pi = g["pred_info"]
        truth = g["truth"]
        if pi[0] == "warp_subset" and truth:
            cnt = int(pi[1])
            if launch_dims is not None and (launch_dims[1] > 1 or launch_dims[2] > 1):
                cnt = cnt * max(1, launch_dims[1]) * max(1, launch_dims[2])
            bound = cnt if bound is None else min(bound, cnt)
    return bound


def _guard_is_divergent_for_cta_bar(eff_guards: list[dict[str, Any]]) -> tuple[bool, str, dict[str, Any] | None]:
    """Check if `eff_guards` restricts a CTA barrier. Returns `(is_restricted, kind, primary_guard)`."""
    for g in eff_guards:
        pi = g["pred_info"]
        truth = g["truth"]
        if pi[0] == "thread_divergent":
            return True, "thread_divergent", g
        if pi[0] in ("cta_leader", "cta_leader_cond"):
            # BOTH positive (`tid == 0`, 1 thread) AND negative (`tid != 0`, N-1 threads) are divergent for CTA bar.sync! (PTX-11)
            return True, ("cta_leader_only" if truth == bool(pi[1]) else "cta_leader_excluded"), g
        if pi[0] == "warp_elect":
            return True, "warp_elect", g
    for g in eff_guards:
        pi = g["pred_info"]
        if pi[0] in ("warp_subset", "warp_subset_ge", "warp_uniform"):
            return True, "warp_subset", g
    return False, "full_cta", None


def _guard_lit_for_ins(ins: dict[str, Any], env_in: dict[str, dict[str, Any]]) -> tuple[str, int | None, bool] | None:
    if not ins["pred"]:
        return None
    p = ins["pred"]
    did = env_in.get(p, {}).get("def_id")
    return (p, did, not bool(ins["pred_neg"]))


def _lits_consistent(lits: frozenset[tuple[str, int | None, bool]], lit: tuple[str, int | None, bool]) -> bool:
    p, d, t = lit
    for p2, d2, t2 in lits:
        if p2 == p and d2 is not None and d2 == d and t2 != t:
            return False
    return True


def _add_lit_bounded(
    lits: frozenset[tuple[str, int | None, bool]],
    lit: tuple[str, int | None, bool],
    cap: int = 6,
) -> frozenset[tuple[str, int | None, bool]]:
    if len(lits) >= cap:
        return lits
    return lits | {lit}
