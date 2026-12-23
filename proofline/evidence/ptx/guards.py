from __future__ import annotations

from typing import Any

from proofline._native import ptx, ptx_issuers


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

        p_val = ins_env_in.get(term_idx, {}).get(pred_reg, {})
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
        p_val = env_in.get(p_reg, {})
        out.append({
            "branch_bb": None,
            "target_bb": None,
            "pred": p_reg,
            "def_id": p_val.get("def_id"),
            "truth": not bool(ins["pred_neg"]),
            "pred_info": p_val.get("pred_info", ("unknown",)),
        })
    return out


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
    facts: ptx_issuers.IssuerFacts = ptx_issuers.classify(eff_guards, maxntid, None, launch_dims)
    if not facts.zero_axes:
        return facts.status, None
    axes: frozenset[str] = frozenset(
        axis for bit, axis in enumerate("xyz") if facts.zero_axes & (1 << bit)
    )
    return facts.status, ("tid_zero", axes)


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
    facts: ptx_issuers.IssuerFacts = ptx_issuers.classify(
        eff_guards, maxntid, reqntid, launch_dims
    )
    return facts.minimum, facts.maximum


def _guard_participant_bound(
    eff_guards: list[dict[str, Any]],
    launch_dims: tuple[int, int, int] | None = None,
) -> int | None:
    """Return upper bound on participating threads implied by `eff_guards`, or None if full CTA / unknown."""
    return ptx_issuers.classify(eff_guards, None, None, launch_dims).participant_limit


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
