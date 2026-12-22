"""Candidate identity and cross-model workload compatibility."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import torch.nn as nn

from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.config import settings
from proofline.experiments.measurement.workload import _module_structure_fingerprint
from proofline.experiments.optimization.runtime import (
    _sanitize_json,
    as_mapping,
    option_values,
)
from proofline.hardware.devices import _dtype_key, dtype_bytes
from proofline.scheduling.non_gemm_solvers import _exact_causal_active_pairs


def _candidate_pattern_signature(cand: Mapping[str, Any], *, dtype: str = "bf16") -> str:
    kind = str(cand.get("kind") or ("module" if "model" in cand else "unknown")).strip().lower()
    cfg = cand.get("config")
    cfg_norm = json.dumps(_sanitize_json(cfg), sort_keys=True) if isinstance(cfg, Mapping) else ""
    prob = cand.get("problem")
    prob_norm = json.dumps(_sanitize_json(prob), sort_keys=True) if isinstance(prob, Mapping) else ""
    mod_sig = ""
    mod = cand.get("model")
    if isinstance(mod, nn.Module):
        try:
            dig, pcnt, ikind = _module_structure_fingerprint(mod, str(dtype))
            mod_sig = f"{type(mod).__qualname__}:{ikind}:{pcnt}:{dig or ''}"
        except Exception:
            mod_sig = f"{type(mod).__qualname__}:{id(mod)}"
    fallback_tags: list[str] = []
    fallback_id = ""
    if not (mod_sig or prob_norm or cfg_norm):
        fallback_tags = sorted(str(t).strip().lower() for t in (cand.get("tags") or ()) if str(t).strip())
        if not fallback_tags:
            fallback_id = str(cand.get("id") or "")
    payload = json.dumps(
        {
            "kind": kind,
            "dtype": str(dtype).strip().lower(),
            "config": cfg_norm,
            "problem": prob_norm,
            "model_sig": mod_sig,
            "fallback_tags": fallback_tags,
            "fallback_id": fallback_id,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _schedule_workload_signature_check(
    baseline: nn.Module | Mapping[str, Any],
    raw_cand: Mapping[str, Any],
    *,
    base_w_gflop: float | None,
    base_q_mb: float | None,
    base_ops: float | None,
    dtype: str,
) -> str | None:
    """Verify a schedule candidate binds to the baseline problem/workload unless `standalone_kernel=True`."""
    if raw_cand.get("standalone_kernel") is True:
        return None
    kind = str(raw_cand.get("kind") or "").strip().lower()
    prob = raw_cand.get("problem")
    if not isinstance(prob, Mapping):
        return None
    cfg: Mapping[str, object] = as_mapping(raw_cand.get("config"))
    family_shape_defaults: Mapping[str, Any] = settings("optimization_shapes")
    dimensions: Mapping[str, Any] = family_shape_defaults.get(kind, {})
    ratios: Mapping[str, Any] = settings("workload_match")
    def _wl_family(k_s: str) -> str:
        return "gemm" if k_s in ("gemm", "triton_config") else k_s

    base_has_op_kind = False
    if isinstance(baseline, Mapping) and isinstance(baseline.get("problem"), Mapping):
        b_kind = str(baseline.get("kind") or "").strip().lower()
        if b_kind and kind and _wl_family(b_kind) != _wl_family(kind):
            return f"Schedule kind={kind!r} differs from baseline kind={b_kind!r}"
        b_prob = baseline["problem"]
        b_cfg: Mapping[str, object] = as_mapping(baseline.get("config"))
        eff_kind = _wl_family(kind or b_kind)
        req_dims_by_family: dict[str, tuple[str, ...]] = {
            "gemm": ("M", "N", "K"),
            "attention": ("num_q_heads", "q_len", "kv_len", "head_dim"),
            "reduction": ("num_rows", "hidden_dim"),
            "moe": ("num_experts", "total_tokens", "top_k_experts", "hidden_dim", "ffn_dim"),
        }
        req_dims = req_dims_by_family.get(eff_kind, ())
        b_has_all_req = bool(req_dims and all(b_prob.get(dk) is not None for dk in req_dims))
        apply_b_dflts = bool(b_kind and (b_has_all_req or base_w_gflop is None))
        apply_b_sem_dflts = bool(apply_b_dflts or b_has_all_req)
        if eff_kind == "reduction" and (
            b_prob.get("op_kind") is not None or b_cfg.get("op_kind") is not None or apply_b_sem_dflts
        ):
            base_has_op_kind = True
        shape_keys = (
            "batch", "M", "N", "K", "num_q_heads", "num_kv_heads", "q_len", "kv_len",
            "head_dim", "num_rows", "hidden_dim", "num_experts",
            "total_tokens", "top_k_experts", "ffn_dim",
        )
        b_fam_dflts = family_shape_defaults.get(b_kind or eff_kind, {}) if apply_b_sem_dflts else {}
        c_fam_dflts = family_shape_defaults.get(kind or eff_kind, family_shape_defaults.get(eff_kind, {}))
        for sk in shape_keys:
            b_val = b_prob.get(sk)
            if b_val is None and sk in b_fam_dflts:
                b_val = b_fam_dflts[sk]
            if b_val is None and sk == "num_kv_heads" and eff_kind == "attention" and apply_b_sem_dflts:
                b_val = b_prob.get("num_q_heads", b_fam_dflts.get("num_q_heads"))
            c_val = prob.get(sk)
            if c_val is None and sk in c_fam_dflts:
                c_val = c_fam_dflts[sk]
            if c_val is None and sk == "num_kv_heads" and eff_kind == "attention":
                c_val = prob.get("num_q_heads", c_fam_dflts.get("num_q_heads"))
            if b_val is not None and b_val != c_val:
                return f"Schedule problem.{sk}={c_val!r} differs from baseline problem.{sk}={b_val!r}"
            if apply_b_sem_dflts and c_val is not None and b_val != c_val:
                return f"Schedule problem.{sk}={c_val!r} differs from baseline problem.{sk}={b_val!r}"
        norm_dt_dflt = _dtype_key(dtype)
        b_eff_hd = b_prob.get("head_dim")
        if b_eff_hd is None and apply_b_sem_dflts:
            b_eff_hd = b_fam_dflts.get("head_dim")
        c_eff_hd = prob.get("head_dim")
        if c_eff_hd is None:
            c_eff_hd = c_fam_dflts.get("head_dim")
        semantic_defaults: dict[str, Any] = {
            "op_kind": family_shape_defaults["reduction"]["op_kind"] if eff_kind == "reduction" else None,
            "causal": family_shape_defaults["attention"]["causal"] if eff_kind == "attention" else None,
            "v_head_dim": b_eff_hd if eff_kind == "attention" else None,
            "kv_dtype": norm_dt_dflt if eff_kind == "attention" else None,
            "weight_dtype": norm_dt_dflt if eff_kind in ("gemm", "moe") else None,
            "gated_mlp": family_shape_defaults["moe"]["gated_mlp"] if eff_kind == "moe" else None,
            "routing_counts": None,
            "skew_factor": family_shape_defaults["moe"]["skew_factor"] if eff_kind == "moe" else None,
            "epilogue_ops": () if eff_kind == "gemm" else None,
            "mla_kv_lora_rank": None,
            "mla_rope_dim": family_shape_defaults["attention"]["mla_rope_dim"] if eff_kind == "attention" else None,
            "paged_kv_block_size": None,
        }
        for sem_k, dflt in semantic_defaults.items():
            b_dflt = c_eff_hd if (sem_k == "v_head_dim" and eff_kind == "attention" and dflt is None) else dflt
            c_dflt = c_eff_hd if (sem_k == "v_head_dim" and eff_kind == "attention") else dflt
            if sem_k == "causal":
                b_sem = b_prob.get(sem_k)
                c_sem = prob.get(sem_k)
            else:
                if (
                    sem_k == "op_kind"
                    and cfg.get("op_kind") is not None
                    and prob.get("op_kind") is not None
                    and str(cfg.get("op_kind")).strip().lower() != str(prob.get("op_kind")).strip().lower()
                ):
                    raise ValueError(
                        f"Conflicting reduction op_kind: problem.op_kind={prob.get('op_kind')!r} != config.op_kind={cfg.get('op_kind')!r}"
                    )
                if (
                    sem_k == "op_kind"
                    and b_cfg.get("op_kind") is not None
                    and b_prob.get("op_kind") is not None
                    and str(b_cfg.get("op_kind")).strip().lower() != str(b_prob.get("op_kind")).strip().lower()
                ):
                    raise ValueError(
                        f"Conflicting baseline reduction op_kind: problem.op_kind={b_prob.get('op_kind')!r} != config.op_kind={b_cfg.get('op_kind')!r}"
                    )
                b_sem = b_cfg.get(sem_k)
                if b_sem is None:
                    b_sem = b_prob.get(sem_k)
                c_sem = cfg.get(sem_k)
                if c_sem is None:
                    c_sem = prob.get(sem_k)
            if b_sem is None and apply_b_sem_dflts:
                b_sem = b_dflt
            if c_sem is None:
                c_sem = c_dflt
            if sem_k in ("epilogue_ops", "routing_counts"):
                b_sem = option_values(b_sem, sem_k) if b_sem is not None else None
                c_sem = option_values(c_sem, sem_k) if c_sem is not None else None
            elif sem_k == "op_kind":
                b_sem = str(b_sem).strip().lower() if b_sem is not None else None
                c_sem = str(c_sem).strip().lower() if c_sem is not None else None
            elif sem_k in ("kv_dtype", "weight_dtype"):
                b_sem = _dtype_key(b_sem) if b_sem is not None else None
                c_sem = _dtype_key(c_sem) if c_sem is not None else None
            if b_sem is not None and b_sem != c_sem:
                return f"Schedule workload semantic field {sem_k}={c_sem!r} differs from baseline {sem_k}={b_sem!r}"
            if apply_b_sem_dflts and c_sem is not None and b_sem != c_sem:
                return f"Schedule workload semantic field {sem_k}={c_sem!r} differs from baseline {sem_k}={b_sem!r}"
        if req_dims and all(
            b_prob.get(dk) is not None and (prob.get(dk) is not None or dk in c_fam_dflts)
            for dk in req_dims
        ):
            return None

    cand_w: float | None = None
    cand_q: float | None = None
    b_elem = float(dtype_bytes(dtype))
    raw_batch = prob.get("batch", dimensions.get("batch"))
    if raw_batch is None:
        batch_v = 1.0
    else:
        batch_opt = _opt_finite_nonneg(raw_batch)
        if batch_opt is None or batch_opt <= 0.0:
            raise ValueError(f"Schedule problem.batch must be a positive finite number, got {raw_batch!r}")
        batch_v = float(batch_opt)
    if kind in ("gemm", "triton_config"):
        raw_epi = cfg.get("epilogue_ops") if cfg.get("epilogue_ops") is not None else prob.get("epilogue_ops")
        if raw_epi:
            return f"Schedule specifies epilogue_ops={raw_epi!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_wd = cfg.get("weight_dtype") if cfg.get("weight_dtype") is not None else prob.get("weight_dtype")
        if raw_wd is not None and _dtype_key(str(raw_wd)) != _dtype_key(str(dtype)):
            return f"Schedule specifies weight_dtype={raw_wd!r} != {dtype!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        m_v = _opt_finite_nonneg(prob.get("M", dimensions["M"] if kind == "triton_config" else None))
        n_v = _opt_finite_nonneg(prob.get("N", dimensions["N"] if kind == "triton_config" else None))
        k_v = _opt_finite_nonneg(prob.get("K", dimensions["K"] if kind == "triton_config" else None))
        if m_v and n_v and k_v:
            cand_w = 2.0 * batch_v * m_v * n_v * k_v / 1e9
    elif kind == "attention":
        qh = _opt_finite_nonneg(prob.get("num_q_heads", dimensions["num_q_heads"]))
        ql = _opt_finite_nonneg(prob.get("q_len", dimensions["q_len"]))
        kvl = _opt_finite_nonneg(prob.get("kv_len", dimensions["kv_len"]))
        hd = _opt_finite_nonneg(prob.get("head_dim", dimensions["head_dim"]))
        raw_kvh = prob.get("num_kv_heads")
        if raw_kvh is not None:
            kvh_v = _opt_finite_nonneg(raw_kvh)
            if kvh_v is None or kvh_v <= 0.0:
                raise ValueError(f"Attention num_kv_heads must be a positive finite number, got {raw_kvh!r}")
            if qh is not None and kvh_v != qh:
                return f"Attention schedule specifies GQA/MQA num_kv_heads={raw_kvh!r} != num_q_heads={qh!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_mla = cfg.get("mla_kv_lora_rank") if cfg.get("mla_kv_lora_rank") is not None else prob.get("mla_kv_lora_rank")
        if raw_mla is not None:
            return f"Attention schedule specifies mla_kv_lora_rank={raw_mla!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_kvd = cfg.get("kv_dtype") if cfg.get("kv_dtype") is not None else prob.get("kv_dtype")
        if raw_kvd is not None and _dtype_key(str(raw_kvd)) != _dtype_key(str(dtype)):
            return f"Attention schedule specifies kv_dtype={raw_kvd!r} != {dtype!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_pg = cfg.get("paged_kv_block_size") if cfg.get("paged_kv_block_size") is not None else prob.get("paged_kv_block_size")
        if raw_pg is not None:
            return f"Attention schedule specifies paged_kv_block_size={raw_pg!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_vhd = cfg.get("v_head_dim")
        if raw_vhd is None:
            raw_vhd = prob.get("v_head_dim")
        if raw_vhd is not None:
            vhd = _opt_finite_nonneg(raw_vhd)
            if vhd is None or vhd <= 0.0:
                raise ValueError(f"Attention v_head_dim must be a positive finite number, got {raw_vhd!r}")
            if hd is not None and vhd != hd:
                return f"Attention schedule specifies asymmetric v_head_dim={raw_vhd!r} != head_dim={hd!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        else:
            vhd = hd
        causal_raw = prob.get("causal", dimensions["causal"])
        causal_b = bool(causal_raw) if isinstance(causal_raw, bool) else True
        if qh and ql and kvl and hd and vhd:
            active_pairs, _ = _exact_causal_active_pairs(max(1, int(round(ql))), max(1, int(round(kvl))), causal_b)
            # QK^T: [Nq, Dqk]@[Dqk, Nkv] => 2*hd per active (i,j) pair; P@V: scalar P_ij * V_j[Dv] => 2*vhd per active pair (standard 4*B*H*N^2*D for full attn)
            cand_w = (2.0 * hd + 2.0 * vhd) * batch_v * qh * float(active_pairs) / 1e9
            cand_q = b_elem * batch_v * qh * (2.0 * ql * hd + 2.0 * kvl * hd) / 1e6
    elif kind == "moe":
        tt = _opt_finite_nonneg(prob.get("total_tokens", dimensions["total_tokens"]))
        tk = _opt_finite_nonneg(prob.get("top_k_experts", dimensions["top_k_experts"]))
        hdim = _opt_finite_nonneg(prob.get("hidden_dim", dimensions["hidden_dim"]))
        fdim = _opt_finite_nonneg(prob.get("ffn_dim", dimensions["ffn_dim"]))
        raw_wd = cfg.get("weight_dtype") if cfg.get("weight_dtype") is not None else prob.get("weight_dtype")
        if raw_wd is not None and _dtype_key(str(raw_wd)) != _dtype_key(str(dtype)):
            return f"MoE schedule specifies weight_dtype={raw_wd!r} != {dtype!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_rc = cfg.get("routing_counts") if cfg.get("routing_counts") is not None else prob.get("routing_counts")
        if raw_rc is not None:
            return "MoE schedule specifies custom routing_counts without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_sk = cfg.get("skew_factor") if cfg.get("skew_factor") is not None else prob.get("skew_factor")
        if raw_sk is not None:
            sk_v = _opt_finite_nonneg(raw_sk)
            if sk_v is not None and abs(sk_v - dimensions["skew_factor"]) > 1e-9:
                return f"MoE schedule specifies skew_factor={raw_sk!r} without a structured baseline problem; supply baseline problem dict or set standalone_kernel=True"
        raw_gated = cfg.get("gated_mlp")
        if raw_gated is None:
            raw_gated = prob.get("gated_mlp")
        gated = dimensions["gated_mlp"] if raw_gated is None else bool(raw_gated)
        if tt and tk and hdim and fdim:
            cand_w = 2.0 * tt * tk * hdim * fdim * (3.0 if gated else 2.0) / 1e9
    elif kind == "reduction":
        if (
            cfg.get("op_kind") is not None
            and prob.get("op_kind") is not None
            and str(cfg.get("op_kind")).strip().lower() != str(prob.get("op_kind")).strip().lower()
        ):
            raise ValueError(
                f"Conflicting reduction op_kind: problem.op_kind={prob.get('op_kind')!r} != config.op_kind={cfg.get('op_kind')!r}"
            )
        raw_opk = cfg.get("op_kind") if cfg.get("op_kind") is not None else prob.get("op_kind")
        if not base_has_op_kind:
            eff_opk_lbl = raw_opk if raw_opk is not None else f"{dimensions['op_kind']} (default)"
            return (
                f"Reduction schedule binds op_kind={eff_opk_lbl!r} without a structured baseline problem.op_kind; "
                "supply baseline problem dict with op_kind or set standalone_kernel=True"
            )
        nr = _opt_finite_nonneg(prob.get("num_rows", dimensions["num_rows"]))
        hdim = _opt_finite_nonneg(prob.get("hidden_dim", dimensions["hidden_dim"]))
        if nr and hdim:
            cand_q = 2.0 * b_elem * nr * hdim / 1e6

    per_op_scale = max(1.0, float(base_ops)) if (base_ops is not None and base_ops > 0.0) else 1.0
    # For single-op or op-count-unspecified unstructured baselines (n_ops <= 1), enforce a tight
    # lower bound so half-FLOP semantic mismatches (e.g. causal=True vs non-causal attention)
    # cannot pass; multi-op baselines (n_ops > 1) keep the per-op scaled floor for single-kernel candidates.
    min_ratio = ratios["min_ratio"] if (base_ops is None or base_ops <= 1.0) else (ratios["min_per_op_ratio"] / per_op_scale)
    max_ratio = ratios["max_ratio"]
    if cand_w is not None:
        if base_w_gflop is None:
            return "Baseline mapping lacks problem/W_GFLOP workload signature to bind compute schedule; supply baseline problem/W_GFLOP or set standalone_kernel=True"
        if base_w_gflop > 0.0:
            ratio = cand_w / base_w_gflop
            if ratio < min_ratio or ratio > max_ratio:
                return f"Schedule FLOPs ({cand_w:.4g} GFLOP) deviate from baseline ({base_w_gflop:.4g} GFLOP across {int(per_op_scale)} ops); set standalone_kernel=True to bypass"
        elif cand_w > ratios["zero_work_gflop"]:
            return f"Compute schedule ({cand_w:.4g} GFLOP) does not match zero-FLOP baseline"
    if kind == "attention" and cand_q is not None:
        if base_q_mb is None:
            return "Baseline mapping lacks problem/Q_MB workload signature to bind attention schedule; supply baseline problem/Q_MB or set standalone_kernel=True"
        if base_q_mb > 0.0:
            if cand_q > base_q_mb * max_ratio:
                return f"Attention minimum HBM traffic ({cand_q:.4g} MB) exceeds baseline ({base_q_mb:.4g} MB); set standalone_kernel=True to bypass"
        elif cand_q > 0.0:
            return f"Attention schedule ({cand_q:.4g} MB) does not match zero-traffic baseline"
    if kind == "reduction" and cand_q is not None:
        if base_q_mb is None:
            return "Baseline mapping lacks problem/Q_MB workload signature to bind reduction schedule; supply baseline problem/Q_MB or set standalone_kernel=True"
        if base_q_mb > 0.0:
            ratio_q = cand_q / base_q_mb
            if ratio_q < min_ratio or ratio_q > max_ratio:
                return f"Reduction traffic ({cand_q:.4g} MB) deviates from baseline ({base_q_mb:.4g} MB); set standalone_kernel=True to bypass"
        elif cand_q > 0.0:
            return f"Reduction schedule ({cand_q:.4g} MB) does not match zero-traffic baseline"
    return None
