from __future__ import annotations

import math
from collections import deque
from fractions import Fraction
from typing import Any

from proofline.evidence._fp_bounds import (
    _FP_FORMAT_PARAMS,
    _evaluate_spec_tol_detail,
    _fp_input_err_envelope,
    _fp_invalid,
    _fp_step_op,
    _FPFailure,
    _FPResult,
    _FPState,
    _fraction_is_exact_in_dtype,
)
from proofline.evidence.ptx.audit_context import AuditContext
from proofline.evidence.ptx.budgets import BUDGETS
from proofline.evidence.ptx.operands import (
    _eval_fp_operand_val,
    _extract_dst_regs,
    _extract_reg_tokens,
    _extract_src_regs,
)
from proofline.evidence.ptx.reader import _decode_ptx_float_literal


def check_output_error(ctx: AuditContext, *, spec_tol: dict[str, Any] | None, input_bound: float) -> dict[str, Any] | None:
    known_shared: set[str] = ctx.known_shared
    reach_insns: list[dict[str, Any]] = ctx.reach_insns
    ins_env_in: dict[int, dict[str, dict[str, Any]]] = ctx.ins_env_in

    # -----------------------------------------------------------------------
    # 10. Backward-Sliced PTX FP DAG Verification (MATH-09, #61 #1/#2, #64 #1/#2)
    # -----------------------------------------------------------------------
    fp_core_families = {"fp_add", "fp_sub", "fp_mul", "fp_fma", "fp_div", "fp_rcp", "fp_sqrt", "fp_max", "fp_min", "fp_approx"}
    fp_type_map = {"f16": "fp16", "f32": "fp32", "f64": "fp64", "bf16": "bf16"}
    all_ptx_type_toks = set(fp_type_map) | {"s8", "s16", "s32", "s64", "u8", "u16", "u32", "u64", "b8", "b16", "b32", "b64"}

    slice_limit: int = BUDGETS["analysis"].fp_slice_instructions

    def _is_fp_cvt(ins: dict[str, Any]) -> bool:
        if ins["family"] != "cvt":
            return False
        toks = ins["opcode"].lower().split(".")
        return any(t in fp_type_map for t in toks)

    def _ptx_op_to_fp_kind(ins: dict[str, Any]) -> tuple[str | None, str, str, bool, str]:
        """Return `(fp_kind, dst_dt, src_dt, ftz, round_mode)` with exact PTX `cvt.<rnd>.<dst>.<src>` decoding."""
        op = ins["opcode"].lower()
        fam = ins["family"]
        toks = op.split(".")
        ftz = "ftz" in toks
        rm = next((t for t in toks if t in ("rn", "rz", "rm", "rp", "ru", "rd")), "rn")
        ty_toks = [t for t in toks if t in all_ptx_type_toks]
        if fam == "cvt":
            if len(ty_toks) >= 2 and ty_toks[-2] in fp_type_map:
                dst_dt = fp_type_map[ty_toks[-2]]
                if ty_toks[-1] in fp_type_map:
                    return "cvt", dst_dt, fp_type_map[ty_toks[-1]], ftz, rm
                return None, dst_dt, "fp64", ftz, rm
            return None, "fp32", "fp32", ftz, rm
        dt = fp_type_map[ty_toks[-1]] if (ty_toks and ty_toks[-1] in fp_type_map) else "fp32"
        if fam == "mov":
            return "mov", dt, dt, ftz, rm
        if fam == "selp":
            return "selp", dt, dt, ftz, rm
        if fam == "fp_add":
            return "add", dt, dt, ftz, rm
        if fam == "fp_sub":
            return "sub", dt, dt, ftz, rm
        if fam == "fp_mul":
            return "mul", dt, dt, ftz, rm
        if fam == "fp_fma":
            return "fma", dt, dt, ftz, rm
        if fam == "fp_div":
            return "div", dt, dt, ftz, rm
        if fam == "fp_rcp":
            return "rcp", dt, dt, ftz, rm
        if fam == "fp_sqrt":
            return "sqrt", dt, dt, ftz, rm
        if fam == "fp_max":
            return "max", dt, dt, ftz, rm
        if fam == "fp_min":
            return "min", dt, dt, ftz, rm
        if fam == "fp_approx":
            if op.startswith("ex2.approx"):
                return "ex2_approx", dt, dt, ftz, rm
            if op.startswith("rcp.approx"):
                return "rcp_approx", dt, dt, ftz, rm
            if op.startswith("rsqrt.approx"):
                return "rsqrt_approx", dt, dt, ftz, rm
            if op.startswith("sqrt.approx"):
                return "sqrt_approx", dt, dt, ftz, rm
            if op.startswith("sin.approx"):
                return "sin_approx", dt, dt, ftz, rm
            if op.startswith("cos.approx"):
                return "cos_approx", dt, dt, ftz, rm
            if op.startswith("lg2.approx"):
                return "lg2_approx", dt, dt, ftz, rm
            return None, dt, dt, ftz, rm
        return None, dt, dt, ftz, rm

    # Index all FP ops AND forwarding `mov`/`selp` definitions, propagating FP provenance across `.b32`/`.b64` moves/bitops! (#84 #1)
    all_def_by_reg_idx: dict[tuple[str, int], dict[str, Any]] = {}
    fp_reg_names: set[str] = set()
    fp_insns_list: list[dict[str, Any]] = []
    for ins in reach_insns:
        fam = ins["family"]
        is_fp_op = fam in fp_core_families or _is_fp_cvt(ins)
        if is_fp_op:
            fp_insns_list.append(ins)
            for d in _extract_dst_regs(ins, known_shared):
                all_def_by_reg_idx[(d, ins["idx"])] = ins
                fp_reg_names.add(d)
        elif fam in ("mov", "selp"):
            for d in _extract_dst_regs(ins, known_shared):
                all_def_by_reg_idx[(d, ins["idx"])] = ins

    # Fixpoint propagate FP provenance across `mov.b32`/`selp`/`bitop`/`cvt` so `mov.b32 %bits, %bad; st.global.b32` NEVER drops FP audit! (#84 #1)
    changed_fpr = True
    while changed_fpr:
        changed_fpr = False
        for ins in reach_insns:
            if ins["family"] in ("mov", "selp", "bitop", "cvt"):
                if any(sr in fp_reg_names for sr in _extract_src_regs(ins, known_shared)):
                    for d in _extract_dst_regs(ins, known_shared):
                        if d not in fp_reg_names:
                            fp_reg_names.add(d)
                            changed_fpr = True

    def _traces_to_fp(start_ins: dict[str, Any]) -> bool:
        seen_t: set[int] = set()
        stk = [start_ins]
        while stk:
            cur = stk.pop()
            if cur["idx"] in seen_t:
                continue
            seen_t.add(cur["idx"])
            if cur["family"] in fp_core_families or _is_fp_cvt(cur):
                return True
            if cur["family"] in ("mov", "selp"):
                ec = ins_env_in.get(cur["idx"], {})
                for sr in _extract_src_regs(cur, known_shared):
                    did = ec.get(sr, {}).get("def_id")
                    # A copy after a branch still carries the merged value.
                    # The backward slice reports the missing definition at its
                    # consumer instead of silently dropping this store.
                    if did is None and sr in ec and sr in fp_reg_names:
                        return True
                    pi = all_def_by_reg_idx.get((sr, did)) if did is not None else None
                    if pi is not None:
                        stk.append(pi)
        return False

    # Identify ALL observable FP outputs: every global/shared store of an FP-derived value (including multi-def joins! #72 #1, #73 #1)
    output_fp_insns: list[dict[str, Any]] = []
    unresolved_fp_stores: list[tuple[dict[str, Any], str]] = []
    seen_out_idx: set[int] = set()
    for ins in reach_insns:
        if ins["family"] in ("st_global", "st_shared") and len(ins["operands"]) >= 2:
            env = ins_env_in.get(ins["idx"], {})
            op_l = ins["opcode"].lower()
            is_fp_store_op = any(f".{ft}" in op_l for ft in fp_type_map)
            for r in _extract_reg_tokens(ins["operands"][1], known_shared):
                rv = env.get(r)
                d_id = rv.get("def_id") if rv else None
                src_ins = all_def_by_reg_idx.get((r, d_id)) if d_id is not None else None
                if src_ins is not None and _traces_to_fp(src_ins):
                    if src_ins["idx"] not in seen_out_idx:
                        seen_out_idx.add(src_ins["idx"])
                        output_fp_insns.append(src_ins)
                elif (d_id is None and (r in fp_reg_names or (rv is not None and is_fp_store_op))) or (src_ins is None and r in fp_reg_names):
                    # Multi-reaching-def CFG join OR unmodeled bitop feeding a stored FP value: MUST fail closed! (#72 #1, #73 #1, #84 #1)
                    unresolved_fp_stores.append((ins, r))
    if not output_fp_insns and not unresolved_fp_stores and fp_insns_list:
        # Collect ALL sink FP ops (not consumed by another FP op) so no unmodeled op (e.g. tanh.approx) is missed!
        consumed_fp_defs: set[int] = set()
        for ins in reach_insns:
            if ins["family"] in fp_core_families or _is_fp_cvt(ins) or ins["family"] in ("mov", "selp"):
                ec = ins_env_in.get(ins["idx"], {})
                for sr in _extract_src_regs(ins, known_shared):
                    did = ec.get(sr, {}).get("def_id")
                    if did is not None and (sr, did) in all_def_by_reg_idx:
                        consumed_fp_defs.add(did)
        sinks = [fi for fi in fp_insns_list if fi["idx"] not in consumed_fp_defs]
        output_fp_insns = sinks if sinks else [fp_insns_list[-1]]

    def _join_selp_fp_states(a: _FPResult, b: _FPResult, dt: str) -> _FPResult:
        if isinstance(a, _FPFailure):
            return a
        if isinstance(b, _FPFailure):
            return b
        if a == b:
            return a
        return _FPState(
            min(a.lo, b.lo),
            max(a.hi, b.hi),
            max(a.atol, b.atol),
            max(a.rtol, b.rtol),
            dt,
            exact_point=False,
            exact_frac=None,
            proved_inexact=bool(a.proved_inexact or b.proved_inexact),
        )

    fp_bound_report: dict[str, Any] | None = None
    if output_fp_insns or unresolved_fp_stores:
        # Backward slice from ALL observable FP outputs AND all FP defs feeding multi-def joined stores!
        slice_set: dict[int, dict[str, Any]] = {}
        seed_insns: list[dict[str, Any]] = list(output_fp_insns)
        if unresolved_fp_stores:
            unres_regs = {r_u for _, r_u in unresolved_fp_stores}
            for (reg_d, _did), def_ins in all_def_by_reg_idx.items():
                if reg_d in unres_regs and _traces_to_fp(def_ins):
                    seed_insns.append(def_ins)
        bq = deque(seed_insns)
        slice_truncated = False
        while bq:
            cur_i = bq.popleft()
            if cur_i["idx"] in slice_set:
                continue
            if len(slice_set) >= slice_limit:
                slice_truncated = True
                break
            slice_set[cur_i["idx"]] = cur_i
            env_c = ins_env_in.get(cur_i["idx"], {})
            src_list = cur_i["operands"][1:3] if cur_i["family"] == "selp" else cur_i["operands"][1:]
            for op_s in src_list:
                for sr in _extract_reg_tokens(op_s, known_shared):
                    d_id = env_c.get(sr, {}).get("def_id")
                    p_ins = all_def_by_reg_idx.get((sr, d_id)) if d_id is not None else None
                    if p_ins is not None and p_ins["idx"] not in slice_set:
                        bq.append(p_ins)

        ordered_slice = [slice_set[k] for k in sorted(slice_set)]
        fp_state_by_reg: dict[tuple[str, int | None], _FPResult] = {}
        unmodeled_by_reg: dict[tuple[str, int | None], str] = {}
        unmodeled_ops: list[str] = []
        fp_trace: list[dict[str, Any]] = []

        def _fp_input_state_for_tok(tok: str, env_c: dict[str, dict[str, Any]], in_dt: str, opcode: str) -> tuple[_FPResult, str | None]:
            t = tok.strip()
            fv = _decode_ptx_float_literal(t)
            if fv is not None:
                if not math.isfinite(fv):
                    return _fp_invalid(in_dt, f"non-finite FP literal {t!r}", may_overflow=True), None
                lit_f = Fraction(fv)
                if abs(lit_f) > Fraction(_FP_FORMAT_PARAMS[in_dt]["max_val"]):
                    return _fp_invalid(in_dt, f"FP literal {t!r} exceeds {in_dt} max_val", may_overflow=True, lo=fv, hi=fv), None
                ex = _fraction_is_exact_in_dtype(lit_f, in_dt)
                return _FPState(fv, fv, 0.0, 0.0, in_dt, exact_point=ex, exact_frac=lit_f if ex else None), None
            rv = env_c.get(t)
            d_id = rv.get("def_id") if rv else None
            if (t, d_id) in unmodeled_by_reg:
                return _fp_invalid(in_dt, f"depends on unmodeled FP op '{unmodeled_by_reg[(t, d_id)]}'"), unmodeled_by_reg[(t, d_id)]
            prev_st = fp_state_by_reg.get((t, d_id))
            if prev_st is not None:
                return prev_st, None
            # Check for CFG join of multiple FP defs (`d_id is None` on an FP register!)
            if rv is not None and d_id is None and t in fp_reg_names:
                return _fp_invalid(in_dt, f"unresolved CFG join on FP register '{t}'"), f"cfg_join:{t}"
            if rv is not None:
                v_fp = _eval_fp_operand_val(t, env_c, known_shared, opcode)
                if v_fp.get("const_float") is not None:
                    cf = float(v_fp["const_float"])
                    if not math.isfinite(cf):
                        return _fp_invalid(in_dt, f"non-finite constant in {t}", may_overflow=True), None
                    lit_f = Fraction(cf)
                    if abs(lit_f) > Fraction(_FP_FORMAT_PARAMS[in_dt]["max_val"]):
                        return _fp_invalid(in_dt, f"constant in {t} exceeds {in_dt} max_val", may_overflow=True, lo=cf, hi=cf), None
                    ex = _fraction_is_exact_in_dtype(lit_f, in_dt)
                    return _FPState(cf, cf, 0.0, 0.0, in_dt, exact_point=ex, exact_frac=lit_f if ex else None), None
            return _FPState(-input_bound, input_bound, 0.0, 0.0, in_dt), None

        for ins in ordered_slice:
            fp_k, dst_dt, src_dt, op_ftz, op_rm = _ptx_op_to_fp_kind(ins)
            dst_r_list = _extract_dst_regs(ins, known_shared)
            if fp_k is None:
                unmodeled_ops.append(ins["opcode"])
                for d in dst_r_list:
                    unmodeled_by_reg[(d, ins["idx"])] = ins["opcode"]
                continue

            env_c = ins_env_in.get(ins["idx"], {})
            val_ops = ins["operands"][1:3] if fp_k == "selp" else ins["operands"][1:]
            in_sts: list[_FPResult] = []
            dep_unmod: str | None = None
            for tok in val_ops:
                st_in, u_tag = _fp_input_state_for_tok(tok, env_c, src_dt, ins["opcode"])
                if u_tag is not None and dep_unmod is None:
                    dep_unmod = u_tag
                in_sts.append(st_in)

            if dep_unmod is not None:
                for d in dst_r_list:
                    unmodeled_by_reg[(d, ins["idx"])] = dep_unmod
                continue

            if fp_k == "mov":
                out_st = in_sts[0] if in_sts else _FPState(-input_bound, input_bound, 0.0, 0.0, dst_dt)
            elif fp_k == "selp":
                if len(in_sts) >= 2:
                    out_st = _join_selp_fp_states(in_sts[0], in_sts[1], dst_dt)
                else:
                    out_st = in_sts[0] if in_sts else _FPState(-input_bound, input_bound, 0.0, 0.0, dst_dt)
            else:
                try:
                    out_st = _fp_step_op(fp_k, in_sts, dst_dt, ftz=op_ftz, round_mode=op_rm)
                except ValueError:
                    unmodeled_ops.append(ins["opcode"])
                    for d in dst_r_list:
                        unmodeled_by_reg[(d, ins["idx"])] = ins["opcode"]
                    continue

            for d in dst_r_list:
                fp_state_by_reg[(d, ins["idx"])] = out_st
            fp_trace.append({
                "step": f"fp_{ins['idx']}:{fp_k}",
                "line": ins["line"],
                "dtype": out_st.dtype,
                "round_mode": op_rm,
                "lo": out_st.lo,
                "hi": out_st.hi,
                "atol": out_st.atol,
                "rtol": out_st.rtol,
                "domain_valid": out_st.domain_valid,
                "may_overflow": out_st.may_overflow,
            })

            if fp_k not in ("mov", "selp") and (not out_st.domain_valid or out_st.may_overflow):
                f_code = "PTX-FP-OVERFLOW" if out_st.may_overflow and "zero" not in str(out_st.domain_issue) else "PTX-FP-DOMAIN"
                ctx.report.add(
                    f_code, "fp_domain_overflow", "high", ins["line"],
                    f"FP operation '{ins['opcode']}' has invalid domain or overflow: {out_st.domain_issue}.",
                    instr_idx=ins["idx"], detail_key=f"fp_inv:{ins['idx']}", reference="arXiv:2612.05654 §4.4",
                )

        # Evaluate EVERY observable FP output independently (INCLUDING multi-def joined FP stores! #72 #1, #73 #1)
        out_evals: list[dict[str, Any]] = []
        for out_ins in output_fp_insns:
            d_list = _extract_dst_regs(out_ins, known_shared)
            d_key = (d_list[0], out_ins["idx"]) if d_list else ("", out_ins["idx"])
            u_reason = unmodeled_by_reg.get(d_key)
            o_st = fp_state_by_reg.get(d_key)
            if u_reason is not None or o_st is None or slice_truncated:
                o_within: bool | None = False if spec_tol is not None else None
                o_margin: float | None = None
                o_status: str | None = "unproved" if spec_tol is not None else None
                if u_reason is not None and u_reason.startswith("cfg_join:"):
                    # An epilogue may consume a loop-carried accumulator. A
                    # unique *output* definition does not disambiguate its input.
                    # Retain this failure alongside any independently valid
                    # outputs, including when no tolerance has been requested.
                    ctx.report.complete = False
                    unmodeled_ops.append(u_reason)
                    register: str = u_reason.removeprefix("cfg_join:")
                    o_st = _fp_invalid(
                        _ptx_op_to_fp_kind(out_ins)[1],
                        f"unresolved CFG join on FP register '{register}' feeding '{d_key[0]}'",
                    )
                    if spec_tol is None:
                        ctx.report.add(
                            "PTX-FP-JOIN-UNPROVED", "fp_tolerance", "medium", out_ins["line"],
                            f"FP output '{d_key[0]}' depends on merged register '{register}'; "
                            "its numerical bound is unproved.",
                            instr_idx=out_ins["idx"], detail_key=f"fp_join:{out_ins['idx']}:{register}",
                            reference="arXiv:2612.05654 §4.4",
                        )
                if spec_tol is not None:
                    ctx.report.complete = False
                out_evals.append({
                    "ins": out_ins,
                    "state": o_st,
                    "unmodeled": u_reason or ("slice_truncated" if slice_truncated else "unresolved"),
                    "within_tol": o_within,
                    "tol_margin": o_margin,
                    "tol_status": o_status,
                })
            else:
                o_within, o_margin, o_status = _evaluate_spec_tol_detail(o_st, spec_tol, input_bound)
                out_evals.append({
                    "ins": out_ins,
                    "state": o_st,
                    "unmodeled": None,
                    "within_tol": o_within,
                    "tol_margin": o_margin,
                    "tol_status": o_status,
                })

        for st_ins, st_reg in unresolved_fp_stores:
            ctx.report.complete = False
            st_op_toks = st_ins["opcode"].lower().split(".")
            st_dt = next((fp_type_map[t] for t in reversed(st_op_toks) if t in fp_type_map), "fp32")
            unres_st = _fp_invalid(st_dt, f"unresolved CFG join on stored FP register '{st_reg}'")
            unmodeled_ops.append(f"cfg_join_store:{st_reg}")
            out_evals.append({
                "ins": st_ins,
                "state": unres_st,
                "unmodeled": f"cfg_join_store:{st_reg}",
                "within_tol": False if spec_tol is not None else None,
                "tol_margin": None,
                "tol_status": "unproved" if spec_tol is not None else None,
            })
            if spec_tol is None:
                ctx.report.add(
                    "PTX-FP-JOIN-UNPROVED", "fp_tolerance", "medium", st_ins["line"],
                    f"Stored FP register '{st_reg}' at line {st_ins['line']} merges multiple reaching definitions across CFG branches; FP output bound is unproved.",
                    instr_idx=st_ins["idx"], detail_key=f"fp_join:{st_ins['idx']}:{st_reg}", reference="arXiv:2612.05654 §4.4",
                )

        # Emit PTX-FP-TOL for EVERY failing observable output & pick representative worst output
        failing_evals = [oe for oe in out_evals if oe["within_tol"] is False]
        for foe in failing_evals:
            f_ins = foe["ins"]
            f_st = foe["state"]
            assert spec_tol is not None
            if foe["unmodeled"]:
                msg = (
                    f"Kernel FP output at line {f_ins['line']} depends on unmodeled/unresolved FP operation "
                    f"'{foe['unmodeled']}' and cannot be proved within spec_tol ({spec_tol['mode']}; tol_status=unproved)."
                )
            else:
                msg = (
                    f"Kernel FP output at line {f_ins['line']} could not be proved within spec_tol "
                    f"({spec_tol['mode']}; tol_status={foe['tol_status']}, atol={f_st.atol if f_st else None}, rtol={f_st.rtol if f_st else None})."
                )
            ctx.report.add(
                "PTX-FP-TOL", "fp_tolerance", "high", f_ins["line"], msg,
                instr_idx=f_ins["idx"], detail_key=f"fp_tol:{f_ins['idx']}", counterexample=None, reference="arXiv:2612.05654 §4.4 Table 3",
            )

        if failing_evals:
            # Prefer refuted > domain_invalid > unproved as representative report
            failing_evals.sort(key=lambda e: (0 if e["tol_status"] == "refuted" else (1 if (e["state"] and not e["state"].domain_valid) else 2)))
            rep = failing_evals[0]
        else:
            valid_evals = [oe for oe in out_evals if oe["state"] is not None]
            if valid_evals:
                valid_evals.sort(
                    key=lambda e: (
                        0 if not e["state"].domain_valid else 1,
                        -float(_fp_input_err_envelope(e["state"]) or 0.0),
                    )
                )
                rep = valid_evals[0]
            else:
                rep = out_evals[0]

        rep_st: _FPResult | None = rep["state"]
        agg_within: bool | None = (False if failing_evals else (True if spec_tol is not None else None))
        agg_status: str | None = (rep["tol_status"] if failing_evals else ("proved" if spec_tol is not None else None))
        agg_margin: float | None = rep["tol_margin"] if (failing_evals or len(out_evals) == 1) else (
            min((oe["tol_margin"] for oe in out_evals if oe["tol_margin"] is not None), default=None)
        )
        max_err = _fp_input_err_envelope(rep_st) if rep_st is not None else None
        fp_bound_report = {
            "dtype": rep_st.dtype if rep_st is not None else "fp32",
            "input_bound": input_bound,
            "domain_valid": bool(rep_st.domain_valid) if rep_st is not None else False,
            "may_overflow": bool(rep_st.may_overflow) if rep_st is not None else False,
            "domain_issue": rep_st.domain_issue if rep_st is not None else (f"unmodeled: {rep['unmodeled']}" if rep["unmodeled"] else None),
            "lo": rep_st.lo if rep_st is not None else None,
            "hi": rep_st.hi if rep_st is not None else None,
            "atol": rep_st.atol if rep_st is not None else None,
            "rtol": rep_st.rtol if rep_st is not None else None,
            "max_total_error": max_err,
            "spec_tol": spec_tol,
            "within_tol": agg_within,
            "tol_status": agg_status,
            "tol_margin": agg_margin,
            "n_outputs_checked": len(out_evals),
            "unmodeled_ops": sorted(set(unmodeled_ops)),
            "slice_truncated": slice_truncated,
            "trace": fp_trace,
        }

    return fp_bound_report
