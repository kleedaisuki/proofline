"""Fusion planning: primals."""
from __future__ import annotations

import math
from typing import Any, Sequence

from proofline.compiler.fusion.adjoints import (
    _node_primary_out_bytes,
    _op_is_recomputable,
    _op_required_operand_indices,
)
from proofline.compiler.fusion.contracts import KernelContract, _fmt_mb, _fmt_shape
from proofline.compiler.fusion.passes import (
    BackwardProblem,
    Liveness,
    Primals,
    Resources,
)
from proofline.compiler.fusion.roles import _is_fft_op
from proofline.graph.autodiff_bounds import (
    OpNode,
)


def collect_primals(
    problem: BackwardProblem,
    resources: Resources,
    live: Liveness,
) -> Primals:

    # Pre-pass: identify internal/boundary DAG tensors already needed as primals by downstream VJPs
    # so output-sufficient unary ops (`sigmoid(x).square()`) reuse `t0` without redundantly saving `x`!
    retained_by_downstream_pids: set[int] = set()
    for fk_idx_p in range(live.n_fwd):
        g_k_p = str(problem.fwd_meta_list[fk_idx_p]["g_kind"])
        if g_k_p == "flash_attention":
            continue
        dx_p = live.dx_kid_of[fk_idx_p]
        dw_p = live.dw_kid_of[fk_idx_p]
        for nd_p in live.live_knodes_of[fk_idx_p]:
            n_dx_p = bool(dx_p is not None and live.node_live_dx(nd_p))
            n_dw_p = bool(dw_p is not None and live.node_live_dw(nd_p))
            if not n_dx_p and not n_dw_p:
                continue
            r_dx_p = _op_required_operand_indices(nd_p, need_dx=n_dx_p, need_dw=False, output_already_materialized=False)
            r_dw_p = _op_required_operand_indices(nd_p, need_dx=False, need_dw=n_dw_p, output_already_materialized=False)
            in_ps_p = nd_p.attrs.get("input_parents") or ()
            for idx_p in set(r_dx_p["save_operand_indices"]) | set(r_dw_p["save_operand_indices"]):
                if idx_p < len(in_ps_p) and in_ps_p[idx_p] is not None:
                    retained_by_downstream_pids.add(int(in_ps_p[idx_p]))

    # Step 2: Collect backward activation dependencies (Checkmate candidate set) + persistent buffer primals
    cand_order: list[str] = []
    cand_map: dict[str, dict[str, Any]] = {}
    ext_key_to_tid: dict[tuple[Any, ...], str] = {}
    bwd_buf_read_bytes: dict[str, float] = {}
    bwd_buf_input_labels: dict[str, list[str]] = {}
    bwd_buf_seen: dict[str, set[tuple[Any, ...]]] = {}

    def _add_bwd_buffer_primal(cid: str, key: tuple[Any, ...], label: str, nbytes: float) -> None:
        if not cid or nbytes < 0.0:
            return
        seen_s = bwd_buf_seen.setdefault(cid, set())
        if key in seen_s:
            return
        seen_s.add(key)
        bwd_buf_read_bytes[cid] = bwd_buf_read_bytes.get(cid, 0.0) + float(nbytes)
        bwd_buf_input_labels.setdefault(cid, []).append(label)

    def _register_buffer_primal_for_node(nd: OpNode, op_idx: int, cons: list[str]) -> None:
        op_rids = nd.attrs.get("operand_root_ids") or ()
        op_bs = nd.attrs.get("operand_bytes") or ()
        in_shs = nd.attrs.get("in_shapes") or ()
        trid = op_rids[op_idx] if op_idx < len(op_rids) else None
        matched_buf: dict[str, Any] | None = None
        for ext in nd.attrs.get("external_inputs") or ():
            if ext.get("is_buffer") and (trid is None or ext.get("root_id") == trid):
                matched_buf = ext
                break
        b_sh = matched_buf.get("shape", ()) if matched_buf is not None else (in_shs[op_idx] if op_idx < len(in_shs) else ())
        b_nb = float(matched_buf.get("bytes", 0.0)) if matched_buf is not None else (float(op_bs[op_idx]) if op_idx < len(op_bs) else 0.0)
        nm_b = nd.name.lower()
        if nm_b == "where" and op_idx == 0:
            b_tag = "buf_cond"
        elif nm_b in ("masked_fill", "masked_fill_") and op_idx == 1:
            b_tag = "buf_mask"
        elif nm_b in ("index_select", "gather", "take", "embedding"):
            b_tag = "buf_idx"
        else:
            b_tag = f"buf_{op_idx}"
        lbl_b = f"{b_tag} {_fmt_shape(b_sh)} ({_fmt_mb(b_nb)})".replace("  ", " ")
        b_key = ("buf", trid if trid is not None else (nd.id, op_idx), tuple(int(s) for s in b_sh))
        for cid in cons:
            _add_bwd_buffer_primal(cid, b_key, lbl_b, b_nb)

    def _get_ext_tid(ext: dict[str, Any]) -> str:
        ek = (ext.get("root_id"), ext.get("byte_range"), ext.get("view_sig"))
        if ek not in ext_key_to_tid:
            idx_e = len(ext_key_to_tid)
            ext_key_to_tid[ek] = "x" if idx_e == 0 else f"x{idx_e}"
        return ext_key_to_tid[ek]

    # Pre-register external input IDs in deterministic forward order so `x`, `x1`, ... match K1.inputs!
    for fmeta_pre in problem.fwd_meta_list:
        for nd_pre in fmeta_pre["knodes"]:
            for ext_pre in nd_pre.attrs.get("external_inputs") or ():
                if not ext_pre.get("is_buffer"):
                    _get_ext_tid(ext_pre)

    def _register_cand(
        tensor_id: str,
        producer_kernel: str,
        consumer_bwd_ids: list[str],
        shape: Sequence[int],
        nbytes: float,
        *,
        is_mandatory: bool,
        is_cheap: bool,
        producer_backend: str,
        recompute_w: float,
        recompute_f: float,
        decision_fixed: str | None = None,
        score_matrix_bytes: float = 0.0,
        is_internal: bool = False,
        owner_fk_idx: int | None = None,
        dag_pid: int | None = None,
        custom_reason: str | None = None,
    ) -> None:
        nb_clean = max(0.0, float(nbytes))
        valid_consumers = [c for c in consumer_bwd_ids if c]
        if not valid_consumers:
            return
        if tensor_id in cand_map:
            existing = cand_map[tensor_id]
            for cid in valid_consumers:
                if cid not in existing["consumer_bwd_kernels"]:
                    existing["consumer_bwd_kernels"].append(cid)
            if is_mandatory:
                existing["is_mandatory"] = True
            if existing.get("dag_pid") is None and dag_pid is not None:
                existing["dag_pid"] = dag_pid
            return
        cand_order.append(tensor_id)
        cand_map[tensor_id] = {
            "tensor_id": tensor_id,
            "producer_kernel": producer_kernel,
            "consumer_bwd_kernels": list(dict.fromkeys(valid_consumers)),
            "shape": [int(s) for s in shape],
            "bytes": int(round(nb_clean)),
            "is_mandatory": bool(is_mandatory),
            "is_cheap": bool(is_cheap),
            "producer_backend": producer_backend,
            "recompute_w": max(0.0, float(recompute_w)),
            "recompute_f": max(1.0, float(recompute_f)),
            "decision_fixed": decision_fixed,
            "score_matrix_bytes": max(0.0, float(score_matrix_bytes)),
            "is_internal": bool(is_internal),
            "owner_fk_idx": owner_fk_idx,
            "dag_pid": dag_pid,
            "custom_reason": custom_reason,
        }

    def _producer_recompute_profile(pid: int) -> tuple[str, str, bool, bool, float, float]:
        """Return `(producer_kernel, backend, is_mandatory, is_cheap, recompute_w, recompute_f)` for DAG tensor `pid`."""
        pnd = problem.by_id[pid]
        src_k = problem.node_to_out_kidx.get(pid)
        if src_k is None:
            return "INPUT", "input", True, False, 0.0, resources.f_alu
        pkc = problem.contracts[src_k]
        pmeta = problem.fwd_meta_list[src_k]
        p_kind = str(pmeta["g_kind"])
        p_nodes: list[OpNode] = pmeta["knodes"]
        all_pure = all(_op_is_recomputable(x) for x in p_nodes) and _op_is_recomputable(pnd)
        is_mandatory = not all_pure
        is_cheap = (not is_mandatory) and (p_kind in ("triton_fused", "triton_sram_2d_tile"))
        if p_kind == "cublas":
            rw = float(pnd.W_fwd)
            rf = resources.f_tc
        elif p_kind == "flash_attention":
            rw = float(pkc.W_GFLOP) * 1e9
            rf = resources.f_tc
        else:
            rw = float(sum(x.W_fwd for x in p_nodes if x.id <= pid)) or float(pnd.W_fwd)
            if rw <= 0.0:
                rw = max(1.0, float(pnd.attrs.get("out_bytes", 0.0)) / max(problem.b_elem, 1.0))
            rf = resources.f_alu
        return pkc.kernel_id, p_kind, is_mandatory, is_cheap, rw, rf

    def _register_operand_for_node(
        nd: OpNode,
        op_idx: int,
        cons: list[str],
        in_set: set[int],
        fk_idx: int,
        fkc: KernelContract,
        g_kind: str,
    ) -> None:
        in_ps = nd.attrs.get("input_parents") or ()
        if op_idx >= len(in_ps):
            return
        op_ip = nd.attrs.get("operand_is_param") or ()
        op_ib = nd.attrs.get("operand_is_buffer") or ()
        if (op_idx < len(op_ip) and op_ip[op_idx]) or (op_idx < len(op_ib) and op_ib[op_idx]):
            return
        pid = in_ps[op_idx]
        if pid is not None:
            if pid in problem.eval_inv_ids or pid not in problem.by_id:
                return
            pnd = problem.by_id[pid]
            if pid in in_set:
                is_impure_int = not _op_is_recomputable(pnd)
                is_heavy_int = pnd.kind in ("gemm", "sdpa", "fft") or _is_fft_op(pnd)
                rw_int = float(pnd.W_fwd)
                if rw_int <= 0.0:
                    rw_int = max(1.0, _node_primary_out_bytes(pnd) / max(problem.b_elem, 1.0))
                _register_cand(
                    f"t{pid}",
                    fkc.kernel_id,
                    cons,
                    pnd.attrs.get("out_shape", ()),
                    _node_primary_out_bytes(pnd),
                    is_mandatory=is_impure_int,
                    is_cheap=(not is_impure_int) and (not is_heavy_int),
                    producer_backend=g_kind,
                    recompute_w=rw_int,
                    recompute_f=resources.f_tc if pnd.kind == "gemm" else resources.f_alu,
                    is_internal=(pid not in live.externalized_pids),
                    owner_fk_idx=fk_idx,
                    dag_pid=pid,
                )
            else:
                pk, pbk, pmand, pcheap, rw, rf = _producer_recompute_profile(pid)
                _register_cand(
                    f"t{pid}",
                    pk,
                    cons,
                    pnd.attrs.get("out_shape", ()),
                    _node_primary_out_bytes(pnd),
                    is_mandatory=pmand,
                    is_cheap=pcheap,
                    producer_backend=pbk,
                    recompute_w=rw,
                    recompute_f=rf,
                    is_internal=False,
                    owner_fk_idx=problem.node_to_out_kidx.get(pid),
                    dag_pid=pid,
                )
        else:
            # Match external input by root_id
            op_rids = nd.attrs.get("operand_root_ids") or ()
            target_rid = op_rids[op_idx] if op_idx < len(op_rids) else None
            matched_ext: dict[str, Any] | None = None
            for ext in nd.attrs.get("external_inputs") or ():
                if ext.get("is_buffer"):
                    continue
                if target_rid is not None and ext.get("root_id") == target_rid:
                    matched_ext = ext
                    break
            if matched_ext is None:
                # Fallback to non-buffer external inputs by ordinal
                non_buf_exts = [e for e in (nd.attrs.get("external_inputs") or ()) if not e.get("is_buffer")]
                if non_buf_exts:
                    matched_ext = non_buf_exts[min(op_idx, len(non_buf_exts) - 1)]
            if matched_ext is not None:
                etid = _get_ext_tid(matched_ext)
                _register_cand(
                    etid,
                    "INPUT",
                    cons,
                    matched_ext.get("shape", ()),
                    float(matched_ext.get("bytes", 0.0)),
                    is_mandatory=True,
                    is_cheap=False,
                    producer_backend="input",
                    recompute_w=0.0,
                    recompute_f=resources.f_alu,
                    is_internal=False,
                    owner_fk_idx=None,
                    dag_pid=None,
                )

    # Track forward LSE / PhiloxRNG side-output bytes to add to live forward FlashAttention contracts
    fwd_extra_writes: dict[int, list[tuple[str, float]]] = {}

    for fk_idx, fkc in enumerate(problem.contracts):
        fmeta = problem.fwd_meta_list[fk_idx]
        g_kind = str(fmeta["g_kind"])
        knodes = live.live_knodes_of[fk_idx]
        if not knodes:
            continue
        all_knodes: list[OpNode] = fmeta["knodes"]
        in_set = {nd.id for nd in all_knodes}
        dx_kid = live.dx_kid_of[fk_idx]
        prep_kid = live.prep_kid_of[fk_idx]
        dw_kid = live.dw_kid_of[fk_idx]
        if dx_kid is None and dw_kid is None:
            continue

        if g_kind == "flash_attention":
            # The attention adjoint emits dQ/dK/dV together and owns no separate dW.
            if dx_kid is None:
                continue
            attn_m = fmeta.get("meta") or {}
            b_h_a = int(attn_m.get("b_heads", 0))
            n_q_a = int(attn_m.get("n_q", 0))
            n_kv_a = int(attn_m.get("n_kv", 0))
            d_v_a = int(attn_m.get("d_v", 0))
            if b_h_a <= 0 or n_q_a <= 0 or n_kv_a <= 0 or d_v_a <= 0:
                continue
            b_prod_a = max(1, int(attn_m.get("batch", 1)))
            h_q_a = max(1, int(attn_m.get("h_q", b_h_a)))
            o_sh_a = attn_m.get("out_shape") or (b_prod_a, h_q_a, n_q_a, d_v_a)
            lse_sh = [b_prod_a, h_q_a, n_q_a] if (b_prod_a * h_q_a == b_h_a) else [b_h_a, n_q_a]
            lse_b = float(b_h_a * n_q_a) * 4.0
            score_b = float(b_h_a * n_q_a * n_kv_a) * problem.b_elem
            o_b = float(math.prod(int(s) for s in o_sh_a)) * problem.b_elem
            source_fa = str(attn_m.get("source", "manual_unfused_attention"))
            dropout_p_a = float(attn_m.get("dropout_p", 0.0))

            # Charge forward LSE write once on non-split-KV FlashAttention forward contract!
            if not any("LSE" in str(o_lbl) for o_lbl in fkc.outputs):
                fwd_extra_writes.setdefault(fk_idx, []).append(
                    (f"LSE {_fmt_shape(lse_sh)} fp32 ({_fmt_mb(lse_b)})", lse_b)
                )
            if dropout_p_a > 0.0:
                fwd_extra_writes.setdefault(fk_idx, []).append(("PhiloxRNG [2] int64 (16 B)", 16.0))

            # Compact LSE: for manual unfused attention avoids O(N^2) score matrix; native SDPA already saves LSE
            _register_cand(
                f"{fkc.kernel_id}_LSE",
                fkc.kernel_id,
                [dx_kid],
                lse_sh,
                lse_b,
                is_mandatory=True,
                is_cheap=False,
                producer_backend="flash_attention",
                recompute_w=0.0,
                recompute_f=resources.f_tc,
                decision_fixed="lse_compact",
                score_matrix_bytes=(0.0 if source_fa == "native_sdpa" else score_b),
                owner_fk_idx=fk_idx,
                custom_reason=(
                    f"native SDPA retains compact fp32 LSE ({_fmt_mb(lse_b)}); S,P recomputed inside SRAM"
                    if source_fa == "native_sdpa"
                    else None
                ),
            )
            if dropout_p_a > 0.0:
                _register_cand(
                    f"{fkc.kernel_id}_philox_rng",
                    fkc.kernel_id,
                    [dx_kid],
                    [2],
                    16.0,
                    is_mandatory=True,
                    is_cheap=False,
                    producer_backend="flash_attention",
                    recompute_w=0.0,
                    recompute_f=resources.f_alu,
                    owner_fk_idx=fk_idx,
                    custom_reason="mandatory 16-byte Philox (seed, offset) RNG state for exact SDPA dropout replay",
                )

            # Bind O strictly to attention anchor_id (or a direct non-GQA sink descendant of anchor_id — NEVER absorbed GQA K/V clone!)
            anchor_id = int(attn_m.get("anchor_id", all_knodes[0].id if all_knodes else 0))
            internal_p_fa = {pid for nd in all_knodes for pid in nd.parents if pid in in_set}
            non_gqa_sinks = [
                nd for nd in all_knodes
                if nd.id not in internal_p_fa and not nd.attrs.get("gqa_expand_clone")
            ]
            out_oid = anchor_id
            if non_gqa_sinks:
                # Prefer anchor_id if it is a sink; else a sink whose ancestry includes anchor_id (post-attention copy)
                if any(nd.id == anchor_id for nd in non_gqa_sinks):
                    out_oid = anchor_id
                else:
                    out_oid = non_gqa_sinks[-1].id
            out_nd_o = problem.by_id.get(out_oid)
            if out_nd_o is not None and out_nd_o.attrs.get("out_shape"):
                o_sh_a = out_nd_o.attrs["out_shape"]
                o_b = float(out_nd_o.attrs.get("out_bytes", o_b))
            # Keep O mandatory so budget demotion never silently drops O without emitting full FA forward replay!
            _register_cand(
                f"t{out_oid}",
                fkc.kernel_id,
                [c for c in (prep_kid, dx_kid) if c],
                o_sh_a,
                o_b,
                is_mandatory=True,
                is_cheap=False,
                producer_backend="flash_attention",
                recompute_w=float(fkc.W_GFLOP) * 1e9,
                recompute_f=resources.f_tc,
                owner_fk_idx=fk_idx,
                dag_pid=out_oid,
                custom_reason="mandatory FlashAttention output O required by Preprocess D = rowsum(dO * O)",
            )
            # Saved Q, K, V (and non-causal attn_mask) inputs to FlashAttention:
            # MUST remain mandatory because triton_flash_attn_bwd replays S,P only, not upstream Q/K/V producers!
            seen_fa_pids: set[int] = set()
            seen_fa_exts: set[str] = set()
            for nd in all_knodes:
                for pid in nd.parents:
                    if pid in in_set or pid in seen_fa_pids or pid in problem.eval_inv_ids:
                        continue
                    if pid not in problem.by_id:
                        continue
                    pnd = problem.by_id[pid]
                    if attn_m.get("is_causal") and pnd.attrs.get("is_triangular_mask", False):
                        continue
                    seen_fa_pids.add(pid)
                    pk, pbk, _pmand, _pcheap, rw, rf = _producer_recompute_profile(pid)
                    _register_cand(
                        f"t{pid}",
                        pk,
                        [dx_kid],
                        pnd.attrs.get("out_shape", ()),
                        _node_primary_out_bytes(pnd),
                        is_mandatory=True,
                        is_cheap=False,
                        producer_backend=pbk,
                        recompute_w=rw,
                        recompute_f=rf,
                        owner_fk_idx=problem.node_to_out_kidx.get(pid),
                        dag_pid=pid,
                        custom_reason="mandatory FlashAttention input operand (triton_flash_attn_bwd replays S,P only)",
                    )
                for ext in nd.attrs.get("external_inputs") or ():
                    if ext.get("is_buffer"):
                        continue
                    etid = _get_ext_tid(ext)
                    if etid in seen_fa_exts:
                        continue
                    seen_fa_exts.add(etid)
                    _register_cand(
                        etid,
                        "INPUT",
                        [dx_kid],
                        ext.get("shape", ()),
                        float(ext.get("bytes", 0.0)),
                        is_mandatory=True,
                        is_cheap=False,
                        producer_backend="input",
                        recompute_w=0.0,
                        recompute_f=resources.f_alu,
                        owner_fk_idx=None,
                        dag_pid=None,
                    )
            continue

        # General & cuBLAS operand-exact candidate registration (+ buffer primals & eval BN running stats)
        for nd in knodes:
            need_dx_nd = bool(dx_kid is not None and live.node_live_dx(nd))
            need_dw_nd = bool(dw_kid is not None and live.node_live_dw(nd))
            if not need_dx_nd and not need_dw_nd:
                continue
            out_mat = bool(nd.id in live.externalized_pids or nd.id in retained_by_downstream_pids)
            req_dx_info = _op_required_operand_indices(
                nd, need_dx=need_dx_nd, need_dw=False, output_already_materialized=out_mat
            )
            req_dw_info = _op_required_operand_indices(
                nd, need_dx=False, need_dw=need_dw_nd, output_already_materialized=False
            )
            # Combine activation operand indices -> consumers
            op_to_cons: dict[int, list[str]] = {}
            buf_to_cons: dict[int, list[str]] = {}
            if dx_kid is not None:
                for idx_o in req_dx_info["save_operand_indices"]:
                    op_to_cons.setdefault(idx_o, []).append(dx_kid)
                for idx_b in req_dx_info["buffer_primal_indices"]:
                    buf_to_cons.setdefault(idx_b, []).append(dx_kid)
            if dw_kid is not None:
                for idx_o in req_dw_info["save_operand_indices"]:
                    if dw_kid not in op_to_cons.setdefault(idx_o, []):
                        op_to_cons[idx_o].append(dw_kid)
                for idx_b in req_dw_info["buffer_primal_indices"]:
                    if dw_kid not in buf_to_cons.setdefault(idx_b, []):
                        buf_to_cons[idx_b].append(dw_kid)

            for idx_o, c_list in sorted(op_to_cons.items()):
                _register_operand_for_node(nd, idx_o, c_list, in_set, fk_idx, fkc, g_kind)
            for idx_b, c_list in sorted(buf_to_cons.items()):
                _register_buffer_primal_for_node(nd, idx_b, c_list)

            # Eval-mode BatchNorm requires persistent running_var (for dX & dGamma) and running_mean (for dGamma)!
            if nd.name.lower() == "native_batch_norm" and not bool(nd.attrs.get("bn_training", True)):
                rv_b = float(nd.attrs.get("bn_running_var_bytes", 0) or 0)
                rm_b = float(nd.attrs.get("bn_running_mean_bytes", 0) or 0)
                r_sh = nd.attrs.get("bn_running_shape") or ()
                if need_dx_nd and dx_kid is not None and rv_b > 0.0:
                    _add_bwd_buffer_primal(
                        dx_kid,
                        ("bn_rv", nd.id),
                        f"bn_running_var {_fmt_shape(r_sh)} ({_fmt_mb(rv_b)})".replace("  ", " "),
                        rv_b,
                    )
                if need_dw_nd and dw_kid is not None and bool(nd.attrs.get("bn_weight_requires_grad", False)):
                    if rm_b > 0.0:
                        _add_bwd_buffer_primal(
                            dw_kid,
                            ("bn_rm", nd.id),
                            f"bn_running_mean {_fmt_shape(r_sh)} ({_fmt_mb(rm_b)})".replace("  ", " "),
                            rm_b,
                        )
                    if rv_b > 0.0:
                        _add_bwd_buffer_primal(
                            dw_kid,
                            ("bn_rv", nd.id),
                            f"bn_running_var {_fmt_shape(r_sh)} ({_fmt_mb(rv_b)})".replace("  ", " "),
                            rv_b,
                        )

            # Output-sufficient unary op (`sigmoid`, `tanh`, `relu`, `softmax`): reuse output t{nd.id} directly!
            if req_dx_info["use_output_primal"] and dx_kid is not None:
                is_int_primal = nd.id not in live.externalized_pids
                _register_cand(
                    f"t{nd.id}",
                    fkc.kernel_id,
                    [dx_kid],
                    nd.attrs.get("out_shape", ()),
                    _node_primary_out_bytes(nd),
                    is_mandatory=False,
                    is_cheap=_op_is_recomputable(nd),
                    producer_backend=g_kind,
                    recompute_w=max(1.0, float(nd.W_fwd)),
                    recompute_f=resources.f_alu,
                    is_internal=is_int_primal,
                    owner_fk_idx=fk_idx,
                    dag_pid=nd.id,
                    custom_reason=(
                        f"output-sufficient {nd.name} shares retained output t{nd.id} with downstream VJP"
                        if is_int_primal
                        else f"output-sufficient {nd.name} reuses emitted output t{nd.id} (no extra forward HBM write)"
                    ),
                )

            # Extra mandatory saves (native_dropout boolean mask, training native_batch_norm stats)
            all_extra = list(req_dx_info["extra_mandatory_saves"]) + list(req_dw_info["extra_mandatory_saves"])
            seen_ex_tid: set[str] = set()
            for ex_tid, ex_sh, ex_b, ex_reason in all_extra:
                if ex_tid in seen_ex_tid:
                    continue
                seen_ex_tid.add(ex_tid)
                ex_cons = [c for c in (dx_kid if need_dx_nd else None, dw_kid if need_dw_nd else None) if c]
                _register_cand(
                    ex_tid,
                    fkc.kernel_id,
                    ex_cons,
                    ex_sh,
                    ex_b,
                    is_mandatory=True,
                    is_cheap=False,
                    producer_backend=g_kind,
                    recompute_w=0.0,
                    recompute_f=resources.f_alu,
                    is_internal=True,
                    owner_fk_idx=fk_idx,
                    dag_pid=None,
                    custom_reason=ex_reason,
                )

    return Primals(
        add_bwd_buffer_primal=_add_bwd_buffer_primal,
        get_ext_tid=_get_ext_tid,
        producer_recompute_profile=_producer_recompute_profile,
        bwd_buf_input_labels=bwd_buf_input_labels,
        bwd_buf_read_bytes=bwd_buf_read_bytes,
        cand_map=cand_map,
        cand_order=cand_order,
        fwd_extra_writes=fwd_extra_writes,
    )
