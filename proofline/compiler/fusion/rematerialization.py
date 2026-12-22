"""Fusion planning: rematerialization."""
from __future__ import annotations

from typing import Any

from proofline.compiler.fusion.adjoints import (
    _node_primary_out_bytes,
    _op_is_recomputable,
)
from proofline.compiler.fusion.contracts import _fmt_mb, _fmt_shape
from proofline.compiler.fusion.passes import (
    BackwardProblem,
    Liveness,
    Primals,
    Resources,
    Retention,
)
from proofline.compiler.fusion.roles import _is_fft_op


def choose_retention(
    problem: BackwardProblem,
    resources: Resources,
    live: Liveness,
    primals: Primals,
) -> Retention:

    # Helper: recursive replay dependency closure terminating at retained anchors (INPUT / CACHE / saved tensors)
    # Tracks exact deduplicated ops, parameter weights, and buffers required to replay `target_pid`!
    def _collect_replay_closure(
        target_pid: int,
        saved_tids: set[str],
        recomputed_tids: set[str],
    ) -> dict[str, Any]:
        visited_ops: set[int] = set()
        anchors: dict[str, dict[str, Any]] = {}
        param_roots: dict[int, float] = {}
        fallback_p = 0.0
        buf_seen_rep: set[tuple[Any, ...]] = set()
        buf_bytes_rep = 0.0
        buf_labels_rep: list[str] = []
        tot_w = 0.0
        tot_w_tc = 0.0
        tot_w_alu = 0.0
        has_heavy = False
        target_kidx = problem.node_to_out_kidx.get(target_pid)
        stack: list[int] = [target_pid]

        def _fail_closure() -> dict[str, Any]:
            return {
                "ok": False, "anchors": [], "ops": [], "w_tot": 0.0, "w_tc": 0.0, "w_alu": 0.0,
                "eff_f": resources.f_alu, "param_roots": {}, "param_bytes": 0.0, "buf_bytes": 0.0,
                "buf_labels": [], "has_heavy_non_triton": False,
            }

        while stack:
            u = stack.pop()
            if u in visited_ops:
                continue
            und = problem.by_id.get(u)
            if und is None:
                return _fail_closure()
            if not _op_is_recomputable(und):
                if u == target_pid:
                    return _fail_closure()
                u_tid = f"t{u}"
                if u_tid not in anchors:
                    pk, pbk, _, _, _, _ = primals.producer_recompute_profile(u)
                    anchors[u_tid] = {
                        "tensor_id": u_tid,
                        "producer_kernel": pk,
                        "shape": list(und.attrs.get("out_shape", ())),
                        "bytes": int(round(max(0.0, _node_primary_out_bytes(und)))),
                        "is_mandatory": True,
                        "producer_backend": pbk,
                        "is_internal": (u not in live.externalized_pids),
                        "owner_fk_idx": problem.node_to_out_kidx.get(u),
                        "dag_pid": u,
                    }
                continue

            if u != target_pid:
                if u in problem.eval_inv_ids:
                    continue
                u_tid = f"t{u}"
                if u_tid in saved_tids:
                    if u_tid not in anchors:
                        pk, pbk, pmand, _, _, _ = primals.producer_recompute_profile(u)
                        anchors[u_tid] = {
                            "tensor_id": u_tid,
                            "producer_kernel": pk,
                            "shape": list(und.attrs.get("out_shape", ())),
                            "bytes": int(round(max(0.0, _node_primary_out_bytes(und)))),
                            "is_mandatory": pmand,
                            "producer_backend": pbk,
                            "is_internal": (u not in live.externalized_pids),
                            "owner_fk_idx": problem.node_to_out_kidx.get(u),
                            "dag_pid": u,
                        }
                    continue
                u_kidx = problem.node_to_out_kidx.get(u)
                # Stop at a cross-kernel boundary anchor unless that tensor itself is being recomputed!
                if u_kidx is not None and u_kidx != target_kidx and (u_tid not in recomputed_tids):
                    if u_tid not in anchors:
                        pk, pbk, pmand, _, _, _ = primals.producer_recompute_profile(u)
                        anchors[u_tid] = {
                            "tensor_id": u_tid,
                            "producer_kernel": pk,
                            "shape": list(und.attrs.get("out_shape", ())),
                            "bytes": int(round(max(0.0, _node_primary_out_bytes(und)))),
                            "is_mandatory": pmand,
                            "producer_backend": pbk,
                            "is_internal": False,
                            "owner_fk_idx": u_kidx,
                            "dag_pid": u,
                        }
                    continue

            # Recompute node u
            visited_ops.add(u)
            w_u = float(und.W_fwd)
            if w_u <= 0.0:
                w_u = max(1.0, _node_primary_out_bytes(und) / max(problem.b_elem, 1.0))
            tot_w += w_u
            if und.kind in ("gemm", "sdpa", "fft") or _is_fft_op(und) or (und.kind == "conv" and not und.attrs.get("is_depthwise")):
                has_heavy = True
            if und.kind in ("gemm", "sdpa"):
                tot_w_tc += w_u
            else:
                tot_w_alu += w_u

            # Collect parameters read during replay of u!
            prm_u = und.attrs.get("param_root_bytes")
            if isinstance(prm_u, dict) and prm_u:
                for prid_u, pnb_u in prm_u.items():
                    param_roots[int(prid_u)] = max(param_roots.get(int(prid_u), 0.0), float(pnb_u))
            else:
                fallback_p += float(und.attrs.get("param_bytes", 0.0))

            for ext in und.attrs.get("external_inputs") or ():
                if ext.get("is_buffer"):
                    bk_r = (ext.get("root_id"), tuple(int(s) for s in (ext.get("shape") or ())))
                    if bk_r not in buf_seen_rep:
                        buf_seen_rep.add(bk_r)
                        nb_rb = float(ext.get("bytes", 0.0))
                        buf_bytes_rep += nb_rb
                        buf_labels_rep.append(f"buf_replay {_fmt_shape(ext.get('shape'))} ({_fmt_mb(nb_rb)})".replace("  ", " "))
                    continue
                etid = primals.get_ext_tid(ext)
                if etid not in anchors:
                    anchors[etid] = {
                        "tensor_id": etid,
                        "producer_kernel": "INPUT",
                        "shape": list(ext.get("shape", ())),
                        "bytes": int(round(max(0.0, float(ext.get("bytes", 0.0))))),
                        "is_mandatory": True,
                        "producer_backend": "input",
                        "is_internal": False,
                        "owner_fk_idx": None,
                        "dag_pid": None,
                    }
            for p_nid in und.parents:
                if p_nid in problem.eval_inv_ids or p_nid not in problem.by_id:
                    continue
                stack.append(p_nid)

        eff_f = resources.f_tc if (tot_w_tc > 0.0 and tot_w_tc >= tot_w_alu) else resources.f_alu
        return {
            "ok": True,
            "anchors": list(anchors.values()),
            "ops": sorted(visited_ops),
            "w_tot": tot_w,
            "w_tc": tot_w_tc,
            "w_alu": tot_w_alu,
            "eff_f": eff_f,
            "param_roots": param_roots,
            "param_bytes": sum(param_roots.values()) + fallback_p,
            "buf_bytes": buf_bytes_rep,
            "buf_labels": buf_labels_rep,
            "has_heavy_non_triton": has_heavy,
        }

    # Step 3: Checkmate / Min-Cut decision policy + anchor-aware greedy memory_budget_mb demotion
    planned_entries: list[dict[str, Any]] = []
    entry_by_tid: dict[str, dict[str, Any]] = {}
    orig_direct_consumers: dict[str, set[str]] = {}

    for tid in primals.cand_order:
        c = primals.cand_map[tid]
        orig_direct_consumers[tid] = set(c["consumer_bwd_kernels"])
        nb = float(c["bytes"])
        n_cons = max(1, len(c["consumer_bwd_kernels"]))
        # Already-externalized tensors only pay backward reads when saved; internal intermediates pay fwd write + bwd reads
        save_hbm_passes = (1.0 if c["is_internal"] else 0.0) + float(n_cons)
        hbm_sr_us = (save_hbm_passes * nb / resources.bw) * 1e6 if nb > 0.0 else 0.0
        remat_us = (float(n_cons) * c["recompute_w"] / c["recompute_f"]) * 1e6 if c["recompute_w"] > 0.0 else 0.0

        if c["decision_fixed"] == "lse_compact":
            decision = "lse_compact"
            hbm_saved = int(round(2.0 * max(0.0, c["score_matrix_bytes"] - nb))) if c["score_matrix_bytes"] > nb else 0
            extra_gf = 0.0
            reason = c.get("custom_reason") or (
                f"compact fp32 LSE ({_fmt_mb(nb)}) replaces O(N^2) attention matrix "
                f"({_fmt_mb(c['score_matrix_bytes'])}); S,P recomputed inside SRAM"
            )
        elif c["is_mandatory"]:
            decision = "save_to_hbm"
            hbm_saved = 0
            extra_gf = 0.0
            reason = c.get("custom_reason") or "mandatory save (model input or non-deterministic/impure producer)"
        elif problem.recompute_policy == "store_all":
            decision = "save_to_hbm"
            hbm_saved = 0
            extra_gf = 0.0
            reason = "policy=store_all (retain all backward-needed activations in HBM)"
        elif problem.recompute_policy == "recompute_cheap":
            if c["is_cheap"] and c.get("dag_pid") is not None:
                decision = "recompute_in_bwd"
                hbm_saved = int(round(save_hbm_passes * nb))
                extra_gf = round((float(n_cons) * c["recompute_w"]) / 1e9, 6)
                reason = f"policy=recompute_cheap (remat {remat_us:.2f} us vs HBM {_fmt_mb(nb)} {hbm_sr_us:.2f} us)"
            else:
                decision = "save_to_hbm"
                hbm_saved = 0
                extra_gf = 0.0
                reason = c.get("custom_reason") or f"heavy producer ({c['producer_backend']}): keep saved in HBM under recompute_cheap"
        else:  # "auto"
            if c["recompute_w"] > 0.0 and c.get("dag_pid") is not None and remat_us < hbm_sr_us:
                decision = "recompute_in_bwd"
                hbm_saved = int(round(save_hbm_passes * nb))
                extra_gf = round((float(n_cons) * c["recompute_w"]) / 1e9, 6)
                reason = f"auto remat ({remat_us:.2f} us < HBM {hbm_sr_us:.2f} us)"
            else:
                decision = "save_to_hbm"
                hbm_saved = 0
                extra_gf = 0.0
                reason = c.get("custom_reason") or f"auto save (HBM {hbm_sr_us:.2f} us <= remat {remat_us:.2f} us)"

        ent = {
            "tensor_id": c["tensor_id"],
            "producer_kernel": c["producer_kernel"],
            "consumer_bwd_kernels": list(c["consumer_bwd_kernels"]),
            "shape": list(c["shape"]),
            "bytes": int(c["bytes"]),
            "decision": decision,
            "hbm_saved_vs_store_all_bytes": int(hbm_saved),
            "extra_recompute_gflop": float(extra_gf),
            "reason": reason,
            "_is_mandatory": c["is_mandatory"],
            "_is_internal": c["is_internal"],
            "_recompute_w": float(c["recompute_w"]),
            "_recompute_f": float(c["recompute_f"]),
            "_remat_us": remat_us,
            "_owner_fk_idx": c["owner_fk_idx"],
            "_dag_pid": c.get("dag_pid"),
        }
        planned_entries.append(ent)
        entry_by_tid[ent["tensor_id"]] = ent

    def _materialize_replay_anchors() -> None:
        """Ensure EVERY `recompute_in_bwd` entry has all upstream replay anchors saved & wired."""
        changed = True
        while changed:
            changed = False
            saved_tids = {e["tensor_id"] for e in planned_entries if e["decision"] != "recompute_in_bwd"}
            recomp_tids = {e["tensor_id"] for e in planned_entries if e["decision"] == "recompute_in_bwd"}
            for e in list(planned_entries):
                if e["decision"] != "recompute_in_bwd":
                    continue
                dpid = e.get("_dag_pid")
                if dpid is None:
                    e["decision"] = "save_to_hbm"
                    e["hbm_saved_vs_store_all_bytes"] = 0
                    e["extra_recompute_gflop"] = 0.0
                    e["reason"] = "fallback save (no replayable DAG producer)"
                    changed = True
                    continue
                cl = _collect_replay_closure(dpid, saved_tids, recomp_tids)
                if not cl["ok"]:
                    e["decision"] = "save_to_hbm"
                    e["hbm_saved_vs_store_all_bytes"] = 0
                    e["extra_recompute_gflop"] = 0.0
                    e["reason"] = "fallback save (replay path contains non-recomputable op)"
                    changed = True
                    continue
                n_c = max(1, len(e["consumer_bwd_kernels"]))
                e["_recompute_w"] = float(cl["w_tot"])
                e["_recompute_f"] = float(cl["eff_f"])
                e["_remat_us"] = (float(n_c) * float(cl["w_tot"]) / max(cl["eff_f"], 1.0)) * 1e6
                e["extra_recompute_gflop"] = round((float(n_c) * float(cl["w_tot"])) / 1e9, 6)
                for anc in cl["anchors"]:
                    atid = anc["tensor_id"]
                    if atid in entry_by_tid:
                        ae = entry_by_tid[atid]
                        if ae["decision"] == "recompute_in_bwd":
                            ae["decision"] = "save_to_hbm"
                            ae["hbm_saved_vs_store_all_bytes"] = 0
                            ae["extra_recompute_gflop"] = 0.0
                            ae["reason"] = f"retained replay anchor for {e['tensor_id']}"
                            changed = True
                        for cid in e["consumer_bwd_kernels"]:
                            if cid not in ae["consumer_bwd_kernels"]:
                                ae["consumer_bwd_kernels"].append(cid)
                                changed = True
                    else:
                        new_ae = {
                            "tensor_id": atid,
                            "producer_kernel": anc["producer_kernel"],
                            "consumer_bwd_kernels": list(e["consumer_bwd_kernels"]),
                            "shape": list(anc["shape"]),
                            "bytes": int(anc["bytes"]),
                            "decision": "save_to_hbm",
                            "hbm_saved_vs_store_all_bytes": 0,
                            "extra_recompute_gflop": 0.0,
                            "reason": f"retained replay anchor required to recompute {e['tensor_id']}",
                            "_is_mandatory": bool(anc["is_mandatory"]),
                            "_is_internal": bool(anc["is_internal"]),
                            "_recompute_w": 0.0,
                            "_recompute_f": resources.f_alu,
                            "_remat_us": 0.0,
                            "_owner_fk_idx": anc["owner_fk_idx"],
                            "_dag_pid": anc["dag_pid"],
                        }
                        planned_entries.append(new_ae)
                        entry_by_tid[atid] = new_ae
                        saved_tids.add(atid)
                        changed = True

    # Under `auto`, undo any initial remat that would add MORE anchor+param+remat time than saving directly
    if problem.recompute_policy == "auto":
        saved_now = {e["tensor_id"] for e in planned_entries if e["decision"] != "recompute_in_bwd"}
        recomp_now = {e["tensor_id"] for e in planned_entries if e["decision"] == "recompute_in_bwd"}
        for e in planned_entries:
            if e["decision"] != "recompute_in_bwd" or e.get("_dag_pid") is None:
                continue
            cl = _collect_replay_closure(e["_dag_pid"], saved_now, recomp_now)
            if not cl["ok"]:
                e["decision"] = "save_to_hbm"
                e["hbm_saved_vs_store_all_bytes"] = 0
                e["extra_recompute_gflop"] = 0.0
                e["reason"] = "auto save (replay path contains non-recomputable op)"
                saved_now.add(e["tensor_id"])
                recomp_now.discard(e["tensor_id"])
                continue
            n_c = max(1, len(e["consumer_bwd_kernels"]))
            anc_hbm_us = ((cl["param_bytes"] + cl["buf_bytes"]) / resources.bw) * 1e6
            for anc in cl["anchors"]:
                if anc["tensor_id"] not in saved_now:
                    anc_passes = (1.0 if anc["is_internal"] else 0.0) + float(n_c)
                    anc_hbm_us += (anc_passes * float(anc["bytes"]) / resources.bw) * 1e6
                else:
                    ae_ex = entry_by_tid.get(anc["tensor_id"])
                    new_readers = sum(1 for cid in e["consumer_bwd_kernels"] if ae_ex is None or cid not in ae_ex["consumer_bwd_kernels"])
                    anc_hbm_us += (float(new_readers) * float(anc["bytes"]) / resources.bw) * 1e6
            rep_us = (float(n_c) * cl["w_tot"] / max(cl["eff_f"], 1.0)) * 1e6
            save_passes = (1.0 if e["_is_internal"] else 0.0) + float(n_c)
            direct_hbm_us = (save_passes * float(e["bytes"]) / resources.bw) * 1e6
            if rep_us + anc_hbm_us >= direct_hbm_us:
                e["decision"] = "save_to_hbm"
                e["hbm_saved_vs_store_all_bytes"] = 0
                e["extra_recompute_gflop"] = 0.0
                e["reason"] = f"auto save (direct HBM {direct_hbm_us:.2f} us <= anchor+remat {rep_us + anc_hbm_us:.2f} us)"
                saved_now.add(e["tensor_id"])
                recomp_now.discard(e["tensor_id"])

    _materialize_replay_anchors()

    planned_bytes = sum(e["bytes"] for e in planned_entries if e["decision"] != "recompute_in_bwd")
    memory_budget_exceeded = False
    if problem.memory_budget_mb is not None:
        budget_bytes = float(problem.memory_budget_mb) * 1e6
        if problem.recompute_policy == "auto" and planned_bytes > budget_bytes:
            # Greedy anchor-aware Checkmate demotion: demote lowest ((remat + param_read) / net_bytes_freed) first
            while planned_bytes > budget_bytes:
                saved_tids_cur = {e["tensor_id"] for e in planned_entries if e["decision"] != "recompute_in_bwd"}
                recomp_tids_cur = {e["tensor_id"] for e in planned_entries if e["decision"] == "recompute_in_bwd"}
                best_cand: tuple[float, int, dict[str, Any], dict[str, Any]] | None = None
                for e in planned_entries:
                    if e["decision"] != "save_to_hbm" or e["_is_mandatory"] or e["bytes"] <= 0 or e.get("_dag_pid") is None:
                        continue
                    cl = _collect_replay_closure(
                        e["_dag_pid"], saved_tids_cur - {e["tensor_id"]}, recomp_tids_cur | {e["tensor_id"]}
                    )
                    if not cl["ok"]:
                        continue
                    new_anc_b = sum(anc["bytes"] for anc in cl["anchors"] if anc["tensor_id"] not in saved_tids_cur)
                    net_freed = int(e["bytes"]) - int(new_anc_b)
                    if net_freed <= 0:
                        continue
                    n_c = max(1, len(e["consumer_bwd_kernels"]))
                    rep_us = (float(n_c) * cl["w_tot"] / max(cl["eff_f"], 1.0)) * 1e6 + ((cl["param_bytes"] + cl["buf_bytes"]) / resources.bw) * 1e6
                    score = rep_us / float(net_freed)
                    if best_cand is None or (score, -net_freed) < (best_cand[0], best_cand[1]):
                        best_cand = (score, -net_freed, e, cl)
                if best_cand is None:
                    break
                _, neg_nf, chosen, cl_c = best_cand
                n_c = max(1, len(chosen["consumer_bwd_kernels"]))
                rep_us_c = (float(n_c) * cl_c["w_tot"] / max(cl_c["eff_f"], 1.0)) * 1e6
                chosen["decision"] = "recompute_in_bwd"
                chosen["hbm_saved_vs_store_all_bytes"] = int(round(((1.0 if chosen["_is_internal"] else 0.0) + float(n_c)) * float(chosen["bytes"])))
                chosen["extra_recompute_gflop"] = round((float(n_c) * cl_c["w_tot"]) / 1e9, 6)
                chosen["_recompute_w"] = float(cl_c["w_tot"])
                chosen["_recompute_f"] = float(cl_c["eff_f"])
                chosen["_remat_us"] = rep_us_c
                chosen["reason"] = (
                    f"memory_budget_mb={float(problem.memory_budget_mb):g} MB demotion "
                    f"(remat {rep_us_c:.2f} us to net-free {_fmt_mb(float(-neg_nf))})"
                )
                _materialize_replay_anchors()
                planned_bytes = sum(e["bytes"] for e in planned_entries if e["decision"] != "recompute_in_bwd")
        memory_budget_exceeded = bool(planned_bytes > budget_bytes)

    return Retention(
        collect_replay_closure=_collect_replay_closure,
        entry_by_tid=entry_by_tid,
        memory_budget_exceeded=memory_budget_exceeded,
        orig_direct_consumers=orig_direct_consumers,
        planned_entries=planned_entries,
    )
