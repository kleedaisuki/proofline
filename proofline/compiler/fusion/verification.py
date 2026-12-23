"""Fusion planning: verification."""
from __future__ import annotations

from typing import Any


def _verify_joint_graph_acyclic(
    fwd_kernels: list[dict[str, Any]],
    bwd_kernels: list[dict[str, Any]],
    cut_edges: list[dict[str, Any]],
    saved_activations: list[dict[str, Any]],
    bwd_cut_edges: list[dict[str, Any]],
) -> bool:
    """Validate unique non-reserved kernels, explicit external anchors, tensor producer ownership, direction, and Kahn acyclicity."""
    external_anchors = {"INPUT", "CACHE"}
    fwd_ids: set[str] = set()
    bwd_ids: set[str] = set()
    produced_by: dict[str, set[str]] = {}
    bwd_fa_grad_writers: set[str] = set()
    bwd_fa_reducers: set[str] = set()
    bwd_fwd_kid: dict[str, str] = {}
    fa_explicit_cots: dict[str, set[str]] = {}
    fwd_in_cut_tids: dict[str, set[str]] = {}

    def _extract_declared_tokens(k: dict[str, Any], is_bwd: bool) -> set[str]:
        toks: set[str] = set()
        kid_k = str(k.get("kernel_id", ""))
        fwd_kid_k = str(k.get("fwd_kernel_id", ""))
        bk_k = str(k.get("backend", "")).lower()
        if is_bwd and kid_k and fwd_kid_k:
            bwd_fwd_kid[kid_k] = fwd_kid_k
        if is_bwd and kid_k and bk_k in ("triton_dq_reduce", "triton_kv_head_reduce", "triton_mask_grad_reduce"):
            bwd_fa_reducers.add(kid_k)
        outs = k.get("outputs")
        if isinstance(outs, list):
            for o in outs:
                s = str(o).strip()
                if not s:
                    continue
                head = s.split()[0]
                base = head.split("[", 1)[0]
                toks.add(head)
                toks.add(base)
                if not is_bwd:
                    if base == "LSE" and kid_k:
                        toks.add(f"{kid_k}_LSE")
                    elif base == "PhiloxRNG" and kid_k:
                        toks.add(f"{kid_k}_philox_rng")
                    elif base == "O_part":
                        toks.add("O_part + LSE_part")
                else:
                    if fwd_kid_k and base in ("D", "dQ_part", "dK_part", "dV_part", "dMask_part", "dBias_part"):
                        toks.add(f"{base}_{fwd_kid_k}")
                    if bk_k in ("triton_flash_attn_bwd", "triton_dq_reduce", "triton_kv_head_reduce", "triton_mask_grad_reduce"):
                        if base in ("dQ", "dK", "dV", "dQKV", "dMask", "dBias"):
                            bwd_fa_grad_writers.add(kid_k)
        if is_bwd and kid_k:
            tc_k = k.get("tile_config")
            if isinstance(tc_k, dict) and "emitted_cotangent_tids" in tc_k and isinstance(tc_k["emitted_cotangent_tids"], list):
                fa_explicit_cots[kid_k] = {
                    ct.strip() for ct in tc_k["emitted_cotangent_tids"] if isinstance(ct, str) and ct.strip()
                }
        if not is_bwd and bk_k == "flash_attention":
            for oid in k.get("op_ids") or ():
                toks.add(f"t{oid}")
        return toks

    for k in fwd_kernels:
        if not isinstance(k, dict) or "kernel_id" not in k or not isinstance(k["kernel_id"], str):
            return False
        kid = k["kernel_id"]
        if not kid.strip() or kid in external_anchors or kid in fwd_ids:
            return False
        fwd_ids.add(kid)
        produced_by[kid] = _extract_declared_tokens(k, is_bwd=False)
    for bk in bwd_kernels:
        if not isinstance(bk, dict) or "kernel_id" not in bk or not isinstance(bk["kernel_id"], str):
            return False
        kid = bk["kernel_id"]
        if not kid.strip() or kid in external_anchors or kid in fwd_ids or kid in bwd_ids:
            return False
        bwd_ids.add(kid)
        produced_by[kid] = _extract_declared_tokens(bk, is_bwd=True)

    declared_kernels = fwd_ids | bwd_ids
    valid_sources = declared_kernels | external_anchors

    nodes: set[str] = set(declared_kernels)
    adj: dict[str, set[str]] = {nid: set() for nid in nodes}
    indeg: dict[str, int] = {nid: 0 for nid in nodes}

    def _add_edge(u: str, v: str) -> bool:
        if u not in valid_sources or v not in declared_kernels or u == v:
            return False
        if u not in nodes:
            nodes.add(u)
            adj[u] = set()
            indeg[u] = 0
        if v not in adj[u]:
            adj[u].add(v)
            indeg[v] += 1
        return True

    def _tensor_produced_by(src: str, tid: Any, *, is_bwd_edge: bool, require_tid: bool = False) -> bool:
        if require_tid:
            if not isinstance(tid, str) or not tid.strip():
                return False
        elif tid is None:
            return True
        tid_s = tid.strip() if isinstance(tid, str) else str(tid).strip()
        if not tid_s:
            return not require_tid
        if src in external_anchors:
            return True
        ptoks = produced_by.get(src, set())
        if tid_s in ptoks or tid_s.split("[", 1)[0] in ptoks:
            return True
        if is_bwd_edge and src in bwd_fa_grad_writers:
            explicit_cots = fa_explicit_cots.get(src)
            if explicit_cots is not None:
                return tid_s in explicit_cots
            if src in bwd_fa_reducers:
                return False
            fk_src = bwd_fwd_kid.get(src, "")
            valid_in = fwd_in_cut_tids.get(fk_src, set())
            if tid_s.startswith("d_") and tid_s[2:] in valid_in:
                return True
        return False

    for e in cut_edges:
        if not isinstance(e, dict) or not isinstance(e.get("src_kernel"), str) or not isinstance(e.get("dst_kernel"), str):
            return False
        src_k = e["src_kernel"]
        dst_k = e["dst_kernel"]
        if src_k not in (fwd_ids | {"CACHE"}) or dst_k not in fwd_ids:
            return False
        if not _tensor_produced_by(src_k, e.get("tensor_id"), is_bwd_edge=False, require_tid=True):
            return False
        fwd_in_cut_tids.setdefault(dst_k, set()).add(e["tensor_id"].strip())
        if not _add_edge(src_k, dst_k):
            return False

    for sa in saved_activations:
        if not isinstance(sa, dict) or not isinstance(sa.get("producer_kernel"), str):
            return False
        prod = sa["producer_kernel"]
        if prod not in (fwd_ids | external_anchors):
            return False
        sa_tid = sa.get("tensor_id")
        if not isinstance(sa_tid, str) or not sa_tid.strip():
            return False
        if sa.get("decision") != "recompute_in_bwd":
            if not _tensor_produced_by(prod, sa_tid, is_bwd_edge=False, require_tid=True):
                return False
        consumers = sa.get("consumer_bwd_kernels")
        if consumers is not None and not isinstance(consumers, (list, tuple)):
            return False
        for dst in consumers or ():
            if not isinstance(dst, str) or dst not in bwd_ids:
                return False
            if not _add_edge(prod, dst):
                return False

    for be in bwd_cut_edges:
        if not isinstance(be, dict) or not isinstance(be.get("src_kernel"), str) or not isinstance(be.get("dst_kernel"), str):
            return False
        src_b = be["src_kernel"]
        dst_b = be["dst_kernel"]
        if src_b not in bwd_ids or dst_b not in bwd_ids:
            return False
        if not _tensor_produced_by(src_b, be.get("tensor_id"), is_bwd_edge=True, require_tid=True):
            return False
        if not _add_edge(src_b, dst_b):
            return False

    q = [nid for nid, deg in indeg.items() if deg == 0]
    visited = 0
    while q:
        u = q.pop()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return visited == len(nodes)
