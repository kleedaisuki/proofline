"""Fusion planning: fp bounds."""
from __future__ import annotations

import math
from typing import Any

from proofline.compiler.fusion.contracts import KernelContract
from proofline.compiler.fusion.roles import _REDUCE_NAMES, _RESAMPLE_UP_NAMES
from proofline.config import settings
from proofline.graph.autodiff_bounds import (
    OpNode,
)
from proofline.hardware.arch_specs import ARCHITECTURES, ArchCapability


def _extract_contract_reduction_len(knodes: list[OpNode]) -> int | None:
    """Extract actual reduction length `K` from traced OpNode attributes/shapes (exact axis extents, no placeholder!)."""
    for nd in knodes:
        nm = nd.name.lower()
        attrs = nd.attrs or {}
        in_shapes = attrs.get("in_shapes") or []
        if "conv" in nm:
            if attrs.get("c_in") and attrs.get("kh") and attrs.get("kw"):
                groups = max(1, int(attrs.get("groups", 1) or 1))
                c_in_g = max(1, int(attrs["c_in"]) // groups)
                k_conv = c_in_g * int(attrs["kh"]) * int(attrs["kw"])
                if k_conv > 0:
                    return k_conv
            # Fallback to weight tensor shape `(C_out, C_in/groups, kH, kW)`
            if len(in_shapes) >= 2 and isinstance(in_shapes[1], (list, tuple)) and len(in_shapes[1]) >= 3:
                k_w = 1
                for dim in in_shapes[1][1:]:
                    if isinstance(dim, int) and dim > 0:
                        k_w *= dim
                    else:
                        k_w = 0
                        break
                if k_w > 0:
                    return k_w
        if any(tok in nm for tok in ("addmm", "mm", "bmm", "matmul", "linear")):
            k_attr = attrs.get("k")
            if isinstance(k_attr, int) and k_attr > 0:
                return int(k_attr)
            if "addmm" in nm and len(in_shapes) >= 2 and isinstance(in_shapes[1], (list, tuple)) and in_shapes[1]:
                if isinstance(in_shapes[1][-1], int) and in_shapes[1][-1] > 0:
                    return int(in_shapes[1][-1])
            elif in_shapes and isinstance(in_shapes[0], (list, tuple)) and in_shapes[0]:
                if isinstance(in_shapes[0][-1], int) and in_shapes[0][-1] > 0:
                    return int(in_shapes[0][-1])
        if "softmax" in nm:
            if in_shapes and isinstance(in_shapes[0], (list, tuple)) and in_shapes[0]:
                sh0 = in_shapes[0]
                sm_ax = int(attrs.get("softmax_axis", -1))
                norm_ax = sm_ax if sm_ax >= 0 else len(sh0) + sm_ax
                if 0 <= norm_ax < len(sh0) and isinstance(sh0[norm_ax], int) and sh0[norm_ax] > 0:
                    return int(sh0[norm_ax])
        if "layer_norm" in nm or "rms_norm" in nm:
            if in_shapes and isinstance(in_shapes[0], (list, tuple)) and in_shapes[0]:
                sh0 = in_shapes[0]
                nsh_len = max(1, int(attrs.get("normalized_shape_len", 1)))
                if nsh_len <= len(sh0):
                    prod_k = 1
                    for d in sh0[-nsh_len:]:
                        if isinstance(d, int) and d > 0:
                            prod_k *= int(d)
                        else:
                            prod_k = 0
                            break
                    if prod_k > 0:
                        return prod_k
        if nm in _REDUCE_NAMES or nd.kind == "reduce":
            if in_shapes and isinstance(in_shapes[0], (list, tuple)) and in_shapes[0]:
                sh0 = in_shapes[0]
                r_dims = attrs.get("reduce_dims")
                if r_dims is None or len(r_dims) == 0:
                    axes = list(range(len(sh0)))
                else:
                    axes = sorted({
                        (int(d) if int(d) >= 0 else len(sh0) + int(d))
                        for d in r_dims
                        if isinstance(d, int)
                    })
                    axes = [ax for ax in axes if 0 <= ax < len(sh0)]
                if axes:
                    prod_k = 1
                    for ax in axes:
                        if isinstance(sh0[ax], int) and sh0[ax] > 0:
                            prod_k *= int(sh0[ax])
                        else:
                            prod_k = 0
                            break
                    if prod_k > 0:
                        return prod_k
    return None


def _attach_contract_fp_bound(
    kc: KernelContract,
    dtype: str,
    arch: str,
    *,
    knodes: list[OpNode] | None = None,
) -> None:
    """Attach TensorLean Section 4.4 inductive FP round-off bound summary using real contract dimensions & op semantics."""
    from proofline.evidence._fp_bounds import (
        _CANON_DTYPE,
        _FP_FORMAT_PARAMS,
        infer_fp_error_bound,
    )

    input_bound: float = settings("verify_ptx")["input_bound"]
    ops_low = [str(o).lower() for o in kc.op_names]
    tc = kc.tile_config or {}
    backend = str(kc.backend).lower()
    title_low = str(kc.title).lower()

    def _unavailable(reason: str) -> None:
        kc.fp_error_bound = {
            "status": "unavailable",
            "reason": reason,
            "dtype": str(dtype),
        }

    dt_key = str(dtype).lower().strip()
    if dt_key not in _CANON_DTYPE:
        _unavailable(f"unrecognized or non-FP dtype {dtype!r}")
        return
    safe_dt = _CANON_DTYPE[dt_key]

    head_dim: int | None = None
    approx_exp = False
    score_scale: float | None = None
    op_dag_override: list[dict[str, Any]] | None = None
    kind_override_label: str | None = None

    if backend == "flash_attention":
        raw_dqk = tc.get("d_qk")
        raw_nkv = tc.get("n_kv")
        if not isinstance(raw_dqk, int) or raw_dqk <= 0 or not isinstance(raw_nkv, int) or raw_nkv <= 0:
            _unavailable("flash_attention contract lacks positive d_qk and n_kv dimensions")
            return
        if tc.get("softcap") is not None or float(tc.get("dropout_p", 0.0) or 0.0) > 0.0 or tc.get("score_ops"):
            _unavailable("flash_attention contract uses softcap/dropout/custom score modifiers not covered by standard SDPA template")
            return
        head_dim = int(raw_dqk)
        full_nkv = int(raw_nkv)
        split_kv = max(1, int(tc.get("split_kv", 1) or 1))
        raw_scale = tc.get("scale")
        if raw_scale is not None:
            score_scale = float(raw_scale)
        capability: ArchCapability | None = ARCHITECTURES.get(str(arch).lower())
        approx_exp = capability.approximate_exp if capability is not None else False

        if split_kv > 1:
            # FlashDecoding Split-KV kernel writes BOTH `O_part` (fp32) and `LSE` (fp32) over per-split length!
            per_split_nkv = max(1, math.ceil(full_nkv / split_kv))
            has_mask = bool(tc.get("has_attn_mask", False))
            has_causal_empty = False
            if bool(tc.get("is_causal", False)):
                align_c = str(tc.get("causal_alignment", "top_left")).lower()
                nq_c = int(tc.get("n_q", 1) or 1)
                last_split_start = (split_kv - 1) * per_split_nkv
                if align_c == "top_left":
                    has_causal_empty = last_split_start > 0
                else:
                    has_causal_empty = last_split_start > max(0, full_nkv - nq_c)
            has_empty_split = has_mask or has_causal_empty
            o_part_bnd = infer_fp_error_bound(
                "flash_attention",
                dtype=safe_dt,
                accum_dtype="fp32",
                reduction_len=per_split_nkv,
                head_dim=head_dim,
                input_bound=input_bound,
                approx_exp=approx_exp,
                atomic_writers=1,
                score_scale=score_scale,
            )
            eff_sc = abs(score_scale) if score_scale is not None else (1.0 / math.sqrt(float(head_dim)))
            s_mag = float(head_dim) * input_bound * input_bound * eff_sc
            u_f32 = float(_FP_FORMAT_PARAMS["fp32"]["u"])
            score_trace = next((s for s in o_part_bnd.get("trace", []) if s.get("step") == "score_scale"), None)
            if score_trace and score_trace.get("atol") is not None and score_trace.get("rtol") is not None:
                ds_lse = float(score_trace["atol"]) + float(score_trace["rtol"]) * s_mag
            else:
                ds_lse = (float(head_dim) * u_f32) * s_mag
            # Arbitrary `attn_mask` OR causal masking with empty splits can mask ALL keys in a split (LSE = -inf)! (#73 #5, #83 #9)
            lse_domain_issue: str | None = None
            if has_empty_split:
                lse_lo = None
                lse_hi = None
                lse_atol = None
                lse_rtol = None
                lse_max_err = None
                lse_valid = False
                lse_domain_issue = (
                    "arbitrary attn_mask may mask all keys in a split (empty-split LSE = -inf)"
                    if has_mask
                    else "causal mask leaves one or more KV splits empty for query rows (empty-split LSE = -inf)"
                )
            else:
                # LogSumExp is 1-Lipschitz in L_inf wrt scores, plus FP32 exp/sum/log rounding
                lse_lo = -s_mag
                lse_hi = s_mag + math.log(float(per_split_nkv))
                lse_atol = ds_lse + float(per_split_nkv + (4 if approx_exp else 2)) * u_f32
                lse_rtol = 2.0 * u_f32
                lse_max_err = lse_atol + lse_rtol * max(abs(lse_lo), abs(lse_hi))
                lse_valid = bool(o_part_bnd["domain_valid"] and math.isfinite(lse_hi) and math.isfinite(lse_max_err) and lse_hi <= float(_FP_FORMAT_PARAMS["fp32"]["max_val"]))
            o_lo = o_part_bnd["lo"] if not has_empty_split else None
            o_hi = o_part_bnd["hi"] if not has_empty_split else None
            o_valid = bool(o_part_bnd["domain_valid"] and not has_empty_split)
            agg_lo = min(o_lo, lse_lo) if (o_valid and o_lo is not None and lse_valid and lse_lo is not None) else None
            agg_hi = max(o_hi, lse_hi) if (o_valid and o_hi is not None and lse_valid and lse_hi is not None) else None
            agg_atol = max(float(o_part_bnd["atol"]), lse_atol) if (o_valid and o_part_bnd["atol"] is not None and lse_valid and lse_atol is not None) else None
            agg_rtol = max(float(o_part_bnd["rtol"]), lse_rtol) if (o_valid and o_part_bnd["rtol"] is not None and lse_valid and lse_rtol is not None) else None
            agg_max_err = max(float(o_part_bnd["max_total_error"]), lse_max_err) if (o_valid and o_part_bnd["max_total_error"] is not None and lse_valid and lse_max_err is not None) else None
            kc.fp_error_bound = {
                "status": "available" if (o_valid and lse_valid) else "unavailable",
                "kind": "flash_decoding_split_kv",
                "dtype": safe_dt,
                "output_dtype": "fp32",
                "accum_dtype": "fp32",
                "reduction_len": per_split_nkv,
                "full_n_kv": full_nkv,
                "split_kv": split_kv,
                "head_dim": head_dim,
                "score_scale": eff_sc,
                "has_attn_mask": has_mask,
                "is_causal": bool(tc.get("is_causal", False)),
                "input_bound": input_bound,
                "approx_exp": approx_exp,
                "domain_valid": bool(o_valid and lse_valid),
                "may_overflow": bool(o_part_bnd["may_overflow"] or (not has_empty_split and not lse_valid)),
                "domain_issue": lse_domain_issue or o_part_bnd.get("domain_issue"),
                "lo": agg_lo,
                "hi": agg_hi,
                "atol": agg_atol,
                "rtol": agg_rtol,
                "max_total_error": agg_max_err,
                "permutation_invariant": False,
                "outputs": {
                    "O_part": {
                        "dtype": "fp32",
                        "reduction_len": per_split_nkv,
                        "lo": o_lo,
                        "hi": o_hi,
                        "atol": o_part_bnd["atol"] if o_valid else None,
                        "rtol": o_part_bnd["rtol"] if o_valid else None,
                        "max_total_error": o_part_bnd["max_total_error"] if o_valid else None,
                        "domain_valid": o_valid,
                        "domain_issue": lse_domain_issue if has_empty_split else o_part_bnd.get("domain_issue"),
                    },
                    "LSE": {
                        "dtype": "fp32",
                        "reduction_len": per_split_nkv,
                        "lo": lse_lo if lse_valid else None,
                        "hi": lse_hi if lse_valid else None,
                        "atol": lse_atol if lse_valid else None,
                        "rtol": lse_rtol if lse_valid else None,
                        "max_total_error": lse_max_err if lse_valid else None,
                        "domain_valid": lse_valid,
                        "domain_issue": lse_domain_issue,
                    },
                },
            }
            return

        kind = "flash_attention"
        red_len = full_nkv
    elif "lse reduce" in title_low or "flash_decoding_lse_reduce" in ops_low:
        # FlashDecoding split-KV LSE merge outputs weighted O in [-input_bound, input_bound], NOT a [0, 1] probability!
        raw_skv = tc.get("split_kv")
        if not isinstance(raw_skv, int) or raw_skv <= 0:
            _unavailable("lse_reduce contract lacks positive split_kv count")
            return
        if bool(tc.get("has_attn_mask", False)):
            _unavailable("FlashDecoding LSE merge receives split-KV LSE inputs that may be -inf under arbitrary attn_mask")
            return
        if bool(tc.get("is_causal", False)) and raw_skv > 1:
            nkv_r = int(tc.get("n_kv", raw_skv) or raw_skv)
            per_sp_r = max(1, math.ceil(nkv_r / raw_skv))
            align_r = str(tc.get("causal_alignment", "top_left")).lower()
            nq_r = int(tc.get("n_q", 1) or 1)
            last_sp_r = (raw_skv - 1) * per_sp_r
            causal_empty_r = (last_sp_r > 0) if align_r == "top_left" else (last_sp_r > max(0, nkv_r - nq_r))
            if causal_empty_r:
                _unavailable("FlashDecoding LSE merge receives split-KV LSE inputs that are -inf on causally empty splits")
                return
        kind = "lse_reduce"
        red_len = int(raw_skv)
    elif backend == "triton_global_fft":
        _unavailable("FFT round-off is not modeled by scalar reduction templates")
        return
    elif backend == "cublas":
        # Check `addmm`/`baddbmm`: reject non-unit `alpha`/`beta` scaling, and include the bounded bias addend when unit! (#84 #11)
        has_addmm = False
        if knodes:
            for nd_c in knodes:
                if nd_c.name.lower() in ("addmm", "baddbmm"):
                    has_addmm = True
                    at_c = nd_c.attrs or {}
                    ka_c = at_c.get("kw_alpha")
                    kb_c = at_c.get("kw_beta")
                    if (ka_c is not None and float(ka_c) != 1.0) or (kb_c is not None and float(kb_c) != 1.0):
                        _unavailable(f"{nd_c.name} uses non-unit scaling (alpha={ka_c}, beta={kb_c}) not covered by unscaled GEMM template")
                        return
        kind = "conv2d" if any("conv" in o for o in ops_low) else "gemm"
        raw_k = tc.get("K")
        if not isinstance(raw_k, int) or raw_k <= 0:
            _unavailable(f"{kind} contract lacks exact reduction length K")
            return
        red_len = int(raw_k)
        if has_addmm and kind == "gemm":
            gemm_acc = infer_fp_error_bound(
                "gemm",
                dtype="fp32",
                accum_dtype="fp32",
                reduction_len=red_len,
                input_bound=input_bound,
                approx_exp=False,
                atomic_writers=1,
            )
            if not gemm_acc.get("domain_valid") or gemm_acc.get("may_overflow") or gemm_acc.get("lo") is None:
                _unavailable(f"addmm GEMM core invalid/overflow: {gemm_acc.get('domain_issue')}")
                return
            add_ops: list[dict[str, Any]] = [
                {
                    "op": "input",
                    "name": "gemm_acc",
                    "lo": float(gemm_acc["lo"]),
                    "hi": float(gemm_acc["hi"]),
                    "atol": float(gemm_acc["atol"]),
                    "rtol": float(gemm_acc["rtol"]),
                    "dtype": "fp32",
                },
                {"op": "input", "name": "bias", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt},
                {"op": "add", "name": "sum_out", "args": ["gemm_acc", "bias"], "dtype": "fp32"},
            ]
            if safe_dt != "fp32":
                add_ops.append({"op": "cvt", "name": "out", "args": ["sum_out"], "dtype": safe_dt})
            bnd_am = infer_fp_error_bound(
                add_ops,
                dtype=safe_dt,
                accum_dtype="fp32",
                reduction_len=red_len,
                input_bound=input_bound,
                approx_exp=False,
                atomic_writers=1,
            )
            ok_am = bool(bnd_am["domain_valid"]) and not bool(bnd_am["may_overflow"])
            kc.fp_error_bound = {
                "status": "available" if ok_am else "unavailable",
                "kind": "addmm",
                "dtype": bnd_am["dtype"],
                "accum_dtype": bnd_am["accum_dtype"],
                "reduction_len": red_len,
                "head_dim": None,
                "score_scale": None,
                "input_bound": input_bound,
                "approx_exp": False,
                "domain_valid": bnd_am["domain_valid"],
                "may_overflow": bnd_am["may_overflow"],
                "domain_issue": bnd_am.get("domain_issue"),
                "lo": bnd_am["lo"],
                "hi": bnd_am["hi"],
                "atol": bnd_am["atol"],
                "rtol": bnd_am["rtol"],
                "max_total_error": bnd_am["max_total_error"],
                "permutation_invariant": bnd_am["permutation_invariant"],
            }
            return
    elif backend == "triton_sram_2d_tile":
        has_red_or_norm = any(
            ("norm" in o or "softmax" in o or o in _REDUCE_NAMES) for o in ops_low
        )
        has_conv = any("conv" in o for o in ops_low)
        has_upsample = any(any(tok in o for tok in _RESAMPLE_UP_NAMES) for o in ops_low)
        if has_red_or_norm and (has_upsample or has_conv or len(ops_low) > 1):
            _unavailable(f"mixed spatial-tile + reduction/norm contract {kc.op_names} requires composite per-op FP model")
            return
        if has_conv and len(ops_low) == 1:
            kind = "conv2d"
            raw_r = tc.get("reduction_len")
            if not isinstance(raw_r, int) or raw_r <= 0:
                _unavailable("conv2d tile contract lacks exact channel*kernel reduction_len")
                return
            red_len = int(raw_r)
        else:
            _unavailable(f"spatial 2D-tile contract {kc.op_names} is not covered by a single-op scalar template")
            return
    else:
        # Never fabricate a 1-FMA [-42, 42] bound for arbitrary nonlinearities, scaled ops (`x*1000`), or multi-op chains!
        if len(ops_low) != 1:
            _unavailable(f"fused multi-op contract {kc.op_names} requires per-op DAG lowering")
            return
        op0 = ops_low[0]
        nd0 = knodes[0] if (knodes and len(knodes) >= 1) else None
        s_args = list(nd0.attrs.get("scalar_args") or ()) if nd0 is not None else []
        num_scalars = [float(a) for a in s_args if isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(float(a))]

        if "layer_norm" in op0 or "rms_norm" in op0:
            kind = "layernorm"
            raw_r = tc.get("reduction_len")
            if not isinstance(raw_r, int) or raw_r <= 0:
                _unavailable("layernorm contract lacks exact reduction_len")
                return
            red_len = int(raw_r)
        elif "softmax" in op0:
            kind = "online_softmax"
            raw_r = tc.get("reduction_len")
            if not isinstance(raw_r, int) or raw_r <= 0:
                _unavailable("softmax contract lacks exact reduction_len")
                return
            red_len = int(raw_r)
        elif op0 in ("sum", "mean", "amax", "amin"):
            kind = "reduction"
            raw_r = tc.get("reduction_len")
            if not isinstance(raw_r, int) or raw_r <= 0:
                _unavailable("reduction contract lacks exact reduction_len")
                return
            red_len = int(raw_r)
        elif op0 == "exp":
            op_dag_override = [
                {"op": "input", "name": "x", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                {"op": "exp", "name": "y", "args": ["x"], "dtype": "fp32"},
                {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
            ]
            kind_override_label = "exp"
            kind = "op_dag"
            red_len = 1
        elif op0 in ("mul", "add", "sub", "rsub", "div", "true_divide", "maximum", "minimum"):
            attrs0 = (nd0.attrs or {}) if nd0 is not None else {}
            rm0 = attrs0.get("rounding_mode")
            kw_alpha = attrs0.get("kw_alpha")
            n_t_in = attrs0.get("n_tensor_inputs")
            pos_sval = attrs0.get("pos_scalar_val")
            pos_sidx = attrs0.get("pos_scalar_idx")
            ct_pos = attrs0.get("const_tensor_pos")
            ct_val = attrs0.get("const_tensor_val")

            # Reject integer/floor/trunc div rounding modes and unexpected keyword modifiers! (#72 #5)
            if rm0 is not None:
                _unavailable(f"operator '{op0}' with rounding_mode={rm0!r} is not modeled by IEEE float division")
                return
            if kw_alpha is not None and op0 not in ("add", "sub", "rsub"):
                _unavailable(f"operator '{op0}' with alpha={kw_alpha!r} is not modeled")
                return
            if kw_alpha is not None and (not isinstance(kw_alpha, (int, float)) or not math.isfinite(float(kw_alpha))):
                _unavailable(f"operator '{op0}' has non-finite alpha={kw_alpha!r}")
                return
            if pos_sval is not None and not math.isfinite(float(pos_sval)):
                _unavailable(f"operator '{op0}' has non-finite scalar operand {pos_sval!r}")
                return

            dag_op = "div" if op0 == "true_divide" else ("sub" if op0 == "rsub" else (op0[:3] if op0 in ("maximum", "minimum") else op0))
            if n_t_in == 2:
                # Two-tensor op: model `alpha` explicitly (`x +/- alpha * w`) and constant 0-dim tensors accurately! (#72 #5)
                if ct_pos in (0, 1) and ct_val is not None and math.isfinite(float(ct_val)):
                    c_v = float(ct_val)
                    if ct_pos == 0:
                        if op0 in ("add", "sub") and kw_alpha is not None and float(kw_alpha) != 1.0:
                            op_dag_override = [
                                {"op": "input", "name": "x", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                                {"op": "mul", "name": "ax", "args": ["x", float(kw_alpha)], "dtype": "fp32"},
                                {"op": dag_op, "name": "y", "args": [c_v, "ax"], "dtype": "fp32"},
                                {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                            ]
                        else:
                            op_dag_override = [
                                {"op": "input", "name": "x", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                                {"op": dag_op, "name": "y", "args": [c_v, "x"], "dtype": "fp32"},
                                {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                            ]
                    else:
                        c_eff = (c_v * float(kw_alpha)) if (op0 in ("add", "sub") and kw_alpha is not None) else c_v
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                            {"op": dag_op, "name": "y", "args": ["x", c_eff], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                elif op0 in ("add", "sub") and kw_alpha is not None and float(kw_alpha) != 1.0:
                    op_dag_override = [
                        {"op": "input", "name": "x", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                        {"op": "input", "name": "w", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                        {"op": "mul", "name": "w_scaled", "args": ["w", float(kw_alpha)], "dtype": "fp32"},
                        {"op": dag_op, "name": "y", "args": ["x", "w_scaled"], "dtype": "fp32"},
                        {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                    ]
                else:
                    op_dag_override = [
                        {"op": "input", "name": "x", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                        {"op": "input", "name": "w", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                        {"op": dag_op, "name": "y", "args": ["x", "w"], "dtype": "fp32"},
                        {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                    ]
            elif n_t_in == 1 and pos_sval is not None:
                c_raw = float(pos_sval)
                if op0 == "rsub":
                    # `aten.rsub.Scalar(x, other, alpha=1)` computes `other - alpha * x`
                    if kw_alpha is not None and float(kw_alpha) != 1.0:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "mul", "name": "ax", "args": ["x", float(kw_alpha)], "dtype": "fp32"},
                            {"op": "sub", "name": "y", "args": [c_raw, "ax"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                    else:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "sub", "name": "y", "args": [c_raw, "x"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                elif pos_sidx == 0:
                    if op0 in ("add", "sub") and kw_alpha is not None and float(kw_alpha) != 1.0:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "mul", "name": "ax", "args": ["x", float(kw_alpha)], "dtype": "fp32"},
                            {"op": dag_op, "name": "y", "args": [c_raw, "ax"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                    else:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                            {"op": dag_op, "name": "y", "args": [c_raw, "x"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                else:
                    # NEVER pre-multiply `c_raw * kw_alpha` in Python FP64: model ATen cast of `c_raw` to `safe_dt` FIRST! (#84 #10)
                    if op0 in ("add", "sub") and kw_alpha is not None and float(kw_alpha) != 1.0:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "cvt", "name": "s_cast", "args": [c_raw], "dtype": safe_dt},
                            {"op": "cvt", "name": "a_cast", "args": [float(kw_alpha)], "dtype": "fp32"},
                            {"op": "mul", "name": "s_scaled", "args": ["s_cast", "a_cast"], "dtype": "fp32"},
                            {"op": dag_op, "name": "y", "args": ["x", "s_scaled"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                    else:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "cvt", "name": "s_cast", "args": [c_raw], "dtype": safe_dt},
                            {"op": dag_op, "name": "y", "args": ["x", "s_cast"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
            elif n_t_in is None and not num_scalars and kw_alpha is None:
                # Fallback only when OpNode lacks tensor-count metadata AND carries no scalar/alpha modifiers
                op_dag_override = [
                    {"op": "input", "name": "x", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                    {"op": "input", "name": "w", "lo": -input_bound, "hi": input_bound, "dtype": safe_dt, "symbolic_input": True},
                    {"op": dag_op, "name": "y", "args": ["x", "w"], "dtype": "fp32"},
                    {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                ]
            else:
                _unavailable(f"unresolved operand schema for '{op0}' (n_tensor_inputs={n_t_in!r})")
                return
            kind_override_label = op0
            kind = "op_dag"
            red_len = 1
        else:
            _unavailable(f"operator '{op0}' is not modeled by scalar reduction/arithmetic templates")
            return

    bnd = infer_fp_error_bound(
        op_dag_override if op_dag_override is not None else kind,
        dtype=safe_dt,
        accum_dtype="fp32",
        reduction_len=red_len,
        head_dim=head_dim,
        input_bound=input_bound,
        approx_exp=approx_exp,
        atomic_writers=1,
        score_scale=score_scale,
    )
    kc.fp_error_bound = {
        "status": "available" if (bnd["domain_valid"] and not bnd["may_overflow"]) else "unavailable",
        "kind": kind_override_label or bnd["kind"],
        "dtype": bnd["dtype"],
        "accum_dtype": bnd["accum_dtype"],
        "reduction_len": bnd["reduction_len"],
        "head_dim": bnd.get("head_dim"),
        "score_scale": bnd.get("score_scale"),
        "input_bound": bnd["input_bound"],
        "approx_exp": bnd["approx_exp"],
        "domain_valid": bnd["domain_valid"],
        "may_overflow": bnd["may_overflow"],
        "domain_issue": bnd.get("domain_issue"),
        "lo": bnd["lo"],
        "hi": bnd["hi"],
        "atol": bnd["atol"],
        "rtol": bnd["rtol"],
        "max_total_error": bnd["max_total_error"],
        "permutation_invariant": bnd["permutation_invariant"],
    }
    if op_dag_override is not None:
        kc.fp_error_bound["op_dag"] = op_dag_override
