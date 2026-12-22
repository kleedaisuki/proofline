from __future__ import annotations

import math
import re
from collections import deque
from typing import Any

from proofline.evidence._fp_bounds import _FP_FORMAT_PARAMS
from proofline.evidence.ptx.budgets import BUDGETS, AnalysisBudget
from proofline.evidence.ptx.operands import (
    _FP_CLASS_UNKNOWN,
    _TID_ORDER,
    _classify_float_val,
    _eval_fp_operand_val,
    _eval_operand_val,
    _extract_dst_regs,
    _join_env,
    _join_reg_val,
    _mbar_keys_from_ins,
    _negate_pred_info,
    _new_reg_val,
    _normalize_modular_lane_affine,
)
from proofline.evidence.ptx.reader import _decode_ptx_int_literal
from proofline.evidence.ptx.witnesses import _signed32


def _step_reaching_ins(
    ins: dict[str, Any],
    env: dict[str, dict[str, Any]],
    known_shared: set[str],
    *,
    maxntid: int | None = None,
    launch_dims: tuple[int, int, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Per-instruction reaching-definition transfer killing old properties on register overwrite (PTX-21)."""
    dsts = _extract_dst_regs(ins, known_shared)
    if not dsts:
        return env
    nxt = dict(env)
    fam = ins["family"]
    op = ins["opcode"].lower()
    ops = ins["operands"]
    idx = ins["idx"]
    is_predicated = ins["pred"] is not None
    cta_is_1d = launch_dims is None or (launch_dims[1] <= 1 and launch_dims[2] <= 1)
    single_warp = maxntid is not None and maxntid <= 32

    def _assign(reg: str, val: dict[str, Any]) -> None:
        if is_predicated:
            if reg in env:
                nxt[reg] = _join_reg_val(env[reg], val)
            else:
                prior = _new_reg_val(
                    ptr_targets=frozenset({("<unknown_shared>", None, False, None)}) if val["ptr_targets"] else frozenset()
                )
                nxt[reg] = _join_reg_val(prior, val)
        else:
            nxt[reg] = val

    if fam == "mov" and len(ops) >= 2:
        src = _eval_operand_val(ops[1], env, known_shared)
        v = dict(src)
        v["def_id"] = idx
        if op.startswith(("mov.b32", "mov.f32")) and src["const_int"] is not None and src["raw_bits32"] is not None:
            v["from_bit_mov"] = True
        if v["val_sig"] is None and v["tid_kind"] == "cta_uniform":
            v["val_sig"] = ("uniform_reg", dsts[0], idx)
        _assign(dsts[0], v)
        return nxt

    if fam == "cvta" and len(ops) >= 2:
        src = _eval_operand_val(ops[1], env, known_shared)
        v = dict(src)
        v["def_id"] = idx
        _assign(dsts[0], v)
        return nxt

    if fam == "elect":
        mask_val = _decode_ptx_int_literal(ops[1]) if len(ops) >= 2 else 0xFFFFFFFF
        for d in dsts:
            _assign(
                d,
                _new_reg_val(
                    def_id=idx,
                    tid_kind="tid_divergent",
                    pred_info=("warp_elect", mask_val if mask_val is not None else 0xFFFFFFFF),
                ),
            )
        return nxt

    if fam == "vote":
        for d in dsts:
            _assign(
                d,
                _new_reg_val(
                    def_id=idx,
                    tid_kind="warp_uniform",
                    pred_info=("warp_uniform",),
                ),
            )
        return nxt

    if fam == "fp_testp" and len(ops) >= 2:
        src_tok = ops[1].strip()
        src_def = env.get(src_tok, {}).get("def_id")
        if ".finite" in op or ".number" in op:
            pinfo: tuple[Any, ...] = ("fp_finite", src_tok, src_def, True)
        elif ".infinite" in op or ".nan" in op or ".notanumber" in op:
            pinfo = ("fp_finite", src_tok, src_def, False)
        else:
            pinfo = ("unknown",)
        raw_slots = [r.strip() for r in ops[0].split("|")]
        for slot_i, d in enumerate(raw_slots):
            if not d or d == "_":
                continue
            slot_pi = pinfo if slot_i == 0 else _negate_pred_info(pinfo)
            _assign(d, _new_reg_val(def_id=idx, tid_kind="tid_divergent", pred_info=slot_pi))
        return nxt

    if fam == "setp" and len(ops) >= 3:
        a_tok, b_tok = ops[1].strip(), ops[2].strip()
        va = _eval_operand_val(a_tok, env, known_shared)
        vb = _eval_operand_val(b_tok, env, known_shared)
        op_parts = op.split(".")
        cmp_op = op_parts[1] if len(op_parts) > 1 else ""
        bool_op = next((tok for tok in op_parts[2:] if tok in ("and", "or", "xor")), None)
        is_fp_setp = ".f32" in op or ".f64" in op or ".f16" in op or ".bf16" in op

        base_cb: bool | None = None
        if not is_fp_setp:
            if va["const_int"] is not None and vb["const_int"] is not None:
                ia, ib = int(va["const_int"]), int(vb["const_int"])
                if ".u32" in op or ".b32" in op:
                    ia, ib = ia & 0xFFFFFFFF, ib & 0xFFFFFFFF
                elif ".u64" in op or ".b64" in op:
                    ia, ib = ia & 0xFFFFFFFFFFFFFFFF, ib & 0xFFFFFFFFFFFFFFFF
                elif ".s32" in op:
                    ia, ib = _signed32(ia), _signed32(ib)
                if cmp_op == "eq":
                    base_cb = ia == ib
                elif cmp_op == "ne":
                    base_cb = ia != ib
                elif cmp_op in ("lt", "lo"):
                    base_cb = ia < ib
                elif cmp_op in ("le", "ls"):
                    base_cb = ia <= ib
                elif cmp_op in ("gt", "hi"):
                    base_cb = ia > ib
                elif cmp_op in ("ge", "hs"):
                    base_cb = ia >= ib
            elif a_tok == b_tok:
                if cmp_op in ("eq", "le", "ls", "ge", "hs"):
                    base_cb = True
                elif cmp_op in ("ne", "lt", "lo", "gt", "hi"):
                    base_cb = False

        if base_cb is not None:
            pinfo: tuple[Any, ...] = ("const_bool", base_cb)
            tk = "cta_uniform"
        elif is_fp_setp and (
            (vb["const_float"] is not None and math.isinf(vb["const_float"]) and vb["const_float"] < 0)
            or (va["const_float"] is not None and math.isinf(va["const_float"]) and va["const_float"] < 0)
        ):
            reg_t = a_tok if (vb["const_float"] is not None and math.isinf(vb["const_float"])) else b_tok
            r_def = env.get(reg_t, {}).get("def_id")
            if cmp_op in ("eq", "equ"):
                pinfo = ("fp_neginf_eq", reg_t, r_def, True)
            elif cmp_op in ("ne", "neu", "gt", "gtu"):
                pinfo = ("fp_neginf_eq", reg_t, r_def, False)
            else:
                pinfo = ("unknown",)
            tk = "tid_divergent"
        elif (va["is_tid_x"] or va["is_tid_y"] or va["is_tid_z"]) and vb["const_int"] is not None:
            axis_tag = "x" if va["is_tid_x"] else ("y" if va["is_tid_y"] else "z")
            c = vb["const_int"]
            if (cmp_op == "eq" and c == 0) or (cmp_op in ("lt", "lo") and c == 1) or (cmp_op in ("le", "ls") and c == 0):
                pinfo = ("cta_leader", True, frozenset({axis_tag}))
                tk = "tid_divergent"
            elif cmp_op in ("ne",) and c == 0:
                pinfo = ("cta_leader", False, frozenset({axis_tag}))
                tk = "tid_divergent"
            elif va["is_tid_x"] and cmp_op in ("lt", "lo") and c >= 32 and c % 32 == 0:
                pinfo = ("warp_subset", c, c == 32)
                tk = "warp_uniform"
            elif va["is_tid_x"] and cmp_op in ("ge", "hs") and c >= 32 and c % 32 == 0:
                pinfo = ("warp_subset_ge", c, False)
                tk = "warp_uniform"
            else:
                pinfo = ("thread_divergent",)
                tk = "tid_divergent"
        elif va["is_warp_id"] and vb["const_int"] is not None:
            c = vb["const_int"]
            if (cmp_op == "eq" and c == 0) or (cmp_op in ("lt", "lo") and c == 1):
                pinfo = ("warp_subset", 32, True)
                tk = "warp_uniform"
            elif cmp_op in ("lt", "lo") and c > 1:
                pinfo = ("warp_subset", c * 32, False)
                tk = "warp_uniform"
            else:
                pinfo = ("warp_uniform",)
                tk = "warp_uniform"
        elif va["tid_kind"] == "cta_uniform" and vb["tid_kind"] == "cta_uniform":
            pinfo = ("cta_uniform",)
            tk = "cta_uniform"
        elif va["tid_kind"] in ("cta_uniform", "warp_uniform") and vb["tid_kind"] in ("cta_uniform", "warp_uniform"):
            pinfo = ("warp_uniform",)
            tk = "warp_uniform"
        else:
            pinfo = ("thread_divergent",)
            tk = "tid_divergent"

        # Resolve optional 4th predicate operand `c` for `setp.<cmp>.<and|or|xor>.<type> p0|p1, a, b, c`
        # PTX ISA exact semantics (#73 #11): `p0 = cmp BOOL c`, `p1 = (!cmp) BOOL c` (NOT `!(cmp BOOL c)`!)
        c_pi: tuple[Any, ...] = ("unknown",)
        c_tk = "tid_divergent"
        c_cb: bool | None = None
        if bool_op is not None and len(ops) >= 4:
            c_raw = ops[3].strip()
            c_neg = c_raw.startswith("!")
            c_reg = c_raw[1:].strip() if c_neg else c_raw
            vc = env.get(c_reg, _new_reg_val())
            c_pi = _negate_pred_info(vc["pred_info"]) if c_neg else vc["pred_info"]
            c_tk = vc["tid_kind"]
            vc_cb = vc.get("const_bool")
            if vc_cb is not None:
                c_cb = (not vc_cb) if c_neg else bool(vc_cb)
            elif c_pi[0] == "const_bool":
                c_cb = bool(c_pi[1])

        def _combine_bool_slot(
            s_pi: tuple[Any, ...],
            s_tk: str,
            s_cb: bool | None,
        ) -> tuple[tuple[Any, ...], str, bool | None]:
            if bool_op is None:
                return s_pi, s_tk, s_cb
            if bool_op == "and":
                if s_cb is False or c_cb is False:
                    return ("const_bool", False), "cta_uniform", False
                if s_cb is True:
                    return c_pi, c_tk, c_cb
                if c_cb is True:
                    return s_pi, s_tk, s_cb
                s_pos = s_pi[0] in ("cta_leader", "cta_leader_cond") and bool(s_pi[1])
                c_pos = c_pi[0] in ("cta_leader", "cta_leader_cond") and bool(c_pi[1])
                if s_pos and c_pos:
                    ax_s = s_pi[2] if len(s_pi) >= 3 else frozenset({"x"})
                    ax_c = c_pi[2] if len(c_pi) >= 3 else frozenset({"x"})
                    tag_out = "cta_leader" if (s_pi[0] == "cta_leader" and c_pi[0] == "cta_leader") else "cta_leader_cond"
                    return (tag_out, True, ax_s | ax_c), "tid_divergent", None
                if s_pos:
                    ax_s = s_pi[2] if len(s_pi) >= 3 else frozenset({"x"})
                    # Conjunction with unknown predicate: at most 1 thread, MAY be 0 threads! (#73 #11)
                    return ("cta_leader_cond", True, ax_s), "tid_divergent", None
                if c_pos:
                    ax_c = c_pi[2] if len(c_pi) >= 3 else frozenset({"x"})
                    return ("cta_leader_cond", True, ax_c), "tid_divergent", None
                if s_pi[0] in ("cta_uniform", "const_bool") and c_pi[0] in ("cta_uniform", "const_bool"):
                    return ("cta_uniform",), "cta_uniform", None
                out_tk = "tid_divergent" if (_TID_ORDER.get(s_tk, 3) >= 2 or _TID_ORDER.get(c_tk, 3) >= 2) else "warp_uniform"
                return ("thread_divergent",), out_tk, None
            if bool_op == "or":
                if s_cb is True or c_cb is True:
                    return ("const_bool", True), "cta_uniform", True
                if s_cb is False:
                    return c_pi, c_tk, c_cb
                if c_cb is False:
                    return s_pi, s_tk, s_cb
                if s_pi[0] in ("cta_uniform", "const_bool") and c_pi[0] in ("cta_uniform", "const_bool"):
                    return ("cta_uniform",), "cta_uniform", None
                return ("thread_divergent",), "tid_divergent", None
            # bool_op == "xor"
            if s_cb is not None and c_cb is not None:
                xr = bool(s_cb) ^ bool(c_cb)
                return ("const_bool", xr), "cta_uniform", xr
            if s_pi[0] in ("cta_uniform", "const_bool") and c_pi[0] in ("cta_uniform", "const_bool"):
                return ("cta_uniform",), "cta_uniform", None
            return ("thread_divergent",), "tid_divergent", None

        # Assign primary (slot 0: `cmp BOOL c`) and secondary (slot 1: `(!cmp) BOOL c`) independently! (#73 #11)
        raw_slots = [r.strip() for r in ops[0].split("|")]
        for slot_i, d in enumerate(raw_slots):
            if not d or d == "_":
                continue
            s_base_pi = pinfo if slot_i == 0 else _negate_pred_info(pinfo)
            s_base_cb = base_cb if slot_i == 0 else ((not base_cb) if base_cb is not None else None)
            slot_pi, slot_tk, slot_cb = _combine_bool_slot(s_base_pi, tk, s_base_cb)
            _assign(d, _new_reg_val(def_id=idx, tid_kind=slot_tk, const_bool=slot_cb, pred_info=slot_pi))
        return nxt

    if fam in ("mbar_try_wait", "mbar_test_wait"):
        mkeys = _mbar_keys_from_ins(ins, env, known_shared)
        for d in dsts:
            _assign(d, _new_reg_val(def_id=idx, tid_kind="warp_uniform", pred_info=("mbar_ready", mkeys, fam)))
        return nxt

    if fam == "selp" and len(ops) >= 4:
        # `selp.type dst, a, b, pred`: if pred is True -> a, else -> b
        va = _eval_fp_operand_val(ops[1], env, known_shared, op)
        vb = _eval_fp_operand_val(ops[2], env, known_shared, op)
        vp = env.get(ops[3].strip(), _new_reg_val())
        pinfo = vp.get("pred_info", ("unknown",))
        joined = _join_reg_val(va, vb)
        joined["def_id"] = idx
        a_id = (ops[1].strip(), env.get(ops[1].strip(), {}).get("def_id"))
        b_id = (ops[2].strip(), env.get(ops[2].strip(), {}).get("def_id"))
        # Check whether `selp` genuinely sanitizes EVERY `-inf - (-inf)` NaN origin! (PTX-18, MATH-15)
        if pinfo[0] in ("fp_neginf_eq", "fp_finite"):
            _, src_r, src_d, flag_b = pinfo
            tested = (src_r, src_d)
            # True means unsafe (`src == -inf` or `not finite(src)`): selects `a` when unsafe, `b` when safe
            true_is_unsafe = bool(flag_b) if pinfo[0] == "fp_neginf_eq" else (not bool(flag_b))
            if true_is_unsafe:
                a_safe = "nan" not in va["fp_class"] and "neg_inf" not in va["fp_class"] and not va["neginf_sub_risk"]
                b_srcs = vb["neginf_srcs"]
                b_covered = (not vb["neginf_sub_risk"]) or (
                    bool(b_srcs) and (all(s == tested for s in b_srcs) or tested == b_id)
                )
                if a_safe and b_covered:
                    joined["neginf_sub_risk"] = False
                    joined["neginf_srcs"] = frozenset()
                    joined["fp_class"] = (va["fp_class"] | vb["fp_class"]) - {"nan", "neg_inf"}
            else:
                # True means safe (`src != -inf` or `finite(src)`): selects `a` when safe, `b` when unsafe
                b_safe = "nan" not in vb["fp_class"] and "neg_inf" not in vb["fp_class"] and not vb["neginf_sub_risk"]
                a_srcs = va["neginf_srcs"]
                a_covered = (not va["neginf_sub_risk"]) or (
                    bool(a_srcs) and (all(s == tested for s in a_srcs) or tested == a_id)
                )
                if b_safe and a_covered:
                    joined["neginf_sub_risk"] = False
                    joined["neginf_srcs"] = frozenset()
                    joined["fp_class"] = (va["fp_class"] | vb["fp_class"]) - {"nan", "neg_inf"}
        _assign(dsts[0], joined)
        return nxt

    if fam == "bitop" and len(ops) >= 3:
        va = _eval_operand_val(ops[1], env, known_shared)
        vb = _eval_operand_val(ops[2], env, known_shared)
        ci: int | None = None
        tk = va["tid_kind"] if _TID_ORDER[va["tid_kind"]] >= _TID_ORDER[vb["tid_kind"]] else vb["tid_kind"]
        is_warp = False
        mul_info = va["int32_mul_info"]
        l_off: int | None = None
        l_stride: int | None = None
        if op.startswith("and.") and (vb["const_int"] == 0 or va["const_int"] == 0):
            # `and.b32 %r1, %tid, 0` collapses to constant 0 -> NOT lane_injective! (PTX-13!)
            ci = 0
            tk = "cta_uniform"
            mul_info = None
        elif op.startswith("and."):
            if va["const_int"] is not None and vb["const_int"] is not None:
                ci = va["const_int"] & vb["const_int"]
                tk = "cta_uniform"
            else:
                tk = "tid_divergent" if tk in ("lane_injective", "warp_lane_injective") else tk
        elif op.startswith("shr."):
            if va["is_tid_x"] and vb["const_int"] == 5:
                tk = "warp_uniform"
                is_warp = True
            elif va["const_int"] is not None and vb["const_int"] is not None:
                # PTX shift count is unsigned 32-bit; negative counts wrap to >= 2^31 -> shift >= width! (#61 P1)
                sh_u = vb["const_int"] & 0xFFFFFFFF
                if ".s32" in op:
                    ci = _signed32(va["const_int"]) >> min(sh_u, 31)
                elif ".s64" in op:
                    ci = va["const_int"] >> min(sh_u, 63)
                elif ".b64" in op or ".u64" in op:
                    ci = ((va["const_int"] & 0xFFFFFFFFFFFFFFFF) >> sh_u) if sh_u < 64 else 0
                else:
                    ci = ((va["const_int"] & 0xFFFFFFFF) >> sh_u) if sh_u < 32 else 0
            elif tk in ("lane_injective", "warp_lane_injective"):
                tk = "tid_divergent"
        elif op.startswith("shl."):
            op_bits = 64 if (".b64" in op or ".u64" in op or ".s64" in op) else 32
            if vb["const_int"] is not None:
                sh_u = vb["const_int"] & 0xFFFFFFFF
                if va["const_int"] is not None:
                    if op_bits == 64:
                        ci = ((va["const_int"] << sh_u) & 0xFFFFFFFFFFFFFFFF) if sh_u < 64 else 0
                    else:
                        ci = _signed32((va["const_int"] << sh_u) & 0xFFFFFFFF) if sh_u < 32 else 0
                if va["int32_mul_info"] and 0 <= sh_u < 32:
                    mi = dict(va["int32_mul_info"])
                    mi["shift_bits"] = mi.get("shift_bits", 0) + int(sh_u)
                    mul_info = mi
                if va["tid_kind"] in ("lane_injective", "warp_lane_injective") and 0 <= sh_u < op_bits:
                    raw_off = (va["lane_const_off"] << sh_u) if va["lane_const_off"] is not None else None
                    raw_st = (va["lane_stride"] << sh_u) if va.get("lane_stride") is not None else None
                    tk, ci_mod, l_off, l_stride = _normalize_modular_lane_affine(
                        raw_off, raw_st, op_bits, maxntid, va["tid_kind"],
                    )
                    if ci_mod is not None:
                        ci = ci_mod
                elif sh_u >= op_bits:
                    ci = 0
                    tk = "cta_uniform"
                    mul_info = None
            elif tk in ("lane_injective", "warp_lane_injective"):
                tk = "tid_divergent"
        _assign(
            dsts[0],
            _new_reg_val(
                def_id=idx,
                tid_kind=tk,
                const_int=ci,
                is_warp_id=is_warp,
                lane_const_off=l_off,
                lane_stride=l_stride,
                ctaid_y_dep=bool(va["ctaid_y_dep"] or vb["ctaid_y_dep"]),
                int32_mul_info=mul_info,
                val_sig=("const_int", ci) if ci is not None else (("uniform_reg", dsts[0], idx) if tk == "cta_uniform" else None),
            ),
        )
        return nxt

    if fam == "int32_mul" and len(ops) >= 3:
        va = _eval_operand_val(ops[1], env, known_shared)
        vb = _eval_operand_val(ops[2], env, known_shared)
        vc = _eval_operand_val(ops[3], env, known_shared) if len(ops) >= 4 else None
        is_mad = op.startswith("mad.")
        ci: int | None = None
        l_off = None
        l_stride: int | None = None
        if va["const_int"] == 0 or vb["const_int"] == 0:
            ci = (vc["const_int"] if (is_mad and vc is not None and vc["const_int"] is not None) else 0)
            tk = "cta_uniform"
            mul_info = None
        else:
            if va["const_int"] is not None and vb["const_int"] is not None:
                prod = va["const_int"] * vb["const_int"]
                if is_mad and vc is not None and vc["const_int"] is not None:
                    ci = _signed32(prod + vc["const_int"])
                elif not is_mad:
                    ci = _signed32(prod)
            # Bijective nonzero-constant scaling preserves lane_injective / warp_lane_injective ONLY if modularly injective! (#73 #12, #83 #4)
            mul_bits = 64 if ("wide" in op or ".s64" in op or ".u64" in op or ".b64" in op) else 32
            if va["tid_kind"] in ("lane_injective", "warp_lane_injective") and vb["const_int"] not in (None, 0):
                raw_off = None
                if va["lane_const_off"] is not None:
                    raw_off = va["lane_const_off"] * int(vb["const_int"])
                    if is_mad and vc is not None and vc["const_int"] is not None:
                        raw_off += int(vc["const_int"])
                    elif is_mad and vc is not None:
                        raw_off = None
                raw_st = (int(va["lane_stride"]) * int(vb["const_int"])) if va.get("lane_stride") is not None else None
                tk, ci_mod, l_off, l_stride = _normalize_modular_lane_affine(raw_off, raw_st, mul_bits, maxntid, va["tid_kind"])
                if ci_mod is not None:
                    ci = ci_mod
            elif vb["tid_kind"] in ("lane_injective", "warp_lane_injective") and va["const_int"] not in (None, 0):
                raw_off = None
                if vb["lane_const_off"] is not None:
                    raw_off = vb["lane_const_off"] * int(va["const_int"])
                    if is_mad and vc is not None and vc["const_int"] is not None:
                        raw_off += int(vc["const_int"])
                    elif is_mad and vc is not None:
                        raw_off = None
                raw_st = (int(vb["lane_stride"]) * int(va["const_int"])) if vb.get("lane_stride") is not None else None
                tk, ci_mod, l_off, l_stride = _normalize_modular_lane_affine(raw_off, raw_st, mul_bits, maxntid, vb["tid_kind"])
                if ci_mod is not None:
                    ci = ci_mod
            else:
                tk = va["tid_kind"] if _TID_ORDER[va["tid_kind"]] >= _TID_ORDER[vb["tid_kind"]] else vb["tid_kind"]
            mul_info = {
                "line": ins["line"],
                "idx": idx,
                "const_idx": va["const_int"],
                "const_stride": vb["const_int"],
                "const_add": (vc["const_int"] if (is_mad and vc is not None and vc["const_int"] is not None) else 0),
                "has_sym_add": bool(is_mad and vc is not None and vc["const_int"] is None),
                "shift_bits": 0,
                "is_wide": "wide" in op,
            }
        _assign(
            dsts[0],
            _new_reg_val(
                def_id=idx,
                tid_kind=tk,
                const_int=ci,
                lane_const_off=l_off,
                lane_stride=l_stride,
                ctaid_y_dep=bool(va["ctaid_y_dep"] or vb["ctaid_y_dep"] or (vc["ctaid_y_dep"] if vc else False)),
                int32_mul_info=mul_info if not ("wide" in op) else None,
                val_sig=("const_int", ci) if ci is not None else (("uniform_reg", dsts[0], idx) if tk == "cta_uniform" else None),
            ),
        )
        return nxt

    if fam in ("int32_add", "int64_arith") and len(ops) >= 3:
        va = _eval_operand_val(ops[1], env, known_shared)
        vb = _eval_operand_val(ops[2], env, known_shared)
        ci: int | None = None
        if va["const_int"] is not None and vb["const_int"] is not None:
            if op.startswith("add."):
                ci = va["const_int"] + vb["const_int"]
            elif op.startswith("sub."):
                ci = va["const_int"] - vb["const_int"]
            elif op.startswith("mul."):
                ci = va["const_int"] * vb["const_int"]
        # Pointer arithmetic: shift `ptr_targets` by constant offset or mark CTA-private ONLY when provably CTA-injective!
        ptrs: set[tuple[str, int | None, bool, int | None]] = set()
        if not op.startswith("mul.") and (va["ptr_targets"] or vb["ptr_targets"]):
            va_conc = any(not s.startswith("<") for s, _, _, _ in va["ptr_targets"])
            vb_conc = any(not s.startswith("<") for s, _, _, _ in vb["ptr_targets"])
            if va_conc and not vb_conc:
                p_src, o_src = va, vb
            elif vb_conc and not va_conc:
                p_src, o_src = vb, va
            else:
                p_src = va if va["ptr_targets"] else vb
                o_src = vb if va["ptr_targets"] else va
            o_is_cta_priv = (
                (o_src["tid_kind"] == "lane_injective" and cta_is_1d)
                or (o_src["tid_kind"] == "warp_lane_injective" and single_warp)
            )
            for sym, boff, priv, bstride in p_src["ptr_targets"]:
                if op.startswith("add.") and o_src["const_int"] is not None:
                    ptrs.add((sym, (boff + o_src["const_int"]) if boff is not None else None, priv, bstride))
                elif op.startswith("sub.") and o_src["const_int"] is not None and p_src is va:
                    ptrs.add((sym, (boff - o_src["const_int"]) if boff is not None else None, priv, bstride))
                elif o_is_cta_priv and not priv:
                    lo_o = o_src.get("lane_const_off")
                    ls_o = o_src.get("lane_stride")
                    comb_off = (boff + lo_o) if (boff is not None and lo_o is not None) else None
                    ptrs.add((sym, comb_off, True, ls_o))
                else:
                    ptrs.add((sym, None, False, None))

        # Track constant displacement AND affine stride on lane-injective offsets (`4*tid + 4`)! (PTX-13, #73 #12)
        l_off = None
        l_stride = None
        if not ptrs:
            if va["tid_kind"] in ("lane_injective", "warp_lane_injective") and vb["const_int"] is not None:
                tk = va["tid_kind"]
                if va["lane_const_off"] is not None:
                    if op.startswith("add."):
                        l_off = va["lane_const_off"] + int(vb["const_int"])
                        l_stride = va.get("lane_stride")
                    elif op.startswith("sub."):
                        l_off = va["lane_const_off"] - int(vb["const_int"])
                        l_stride = va.get("lane_stride")
                    elif op.startswith("mul."):
                        if vb["const_int"] == 0:
                            tk = "cta_uniform"
                            ci = 0
                        else:
                            ar_bits = 64 if (".s64" in op or ".u64" in op or ".b64" in op) else 32
                            raw_off = va["lane_const_off"] * int(vb["const_int"])
                            raw_st = (int(va["lane_stride"]) * int(vb["const_int"])) if va.get("lane_stride") is not None else None
                            tk, ci_mod, l_off, l_stride = _normalize_modular_lane_affine(raw_off, raw_st, ar_bits, maxntid, va["tid_kind"])
                            if ci_mod is not None:
                                ci = ci_mod
            elif vb["tid_kind"] in ("lane_injective", "warp_lane_injective") and va["const_int"] is not None and op.startswith(("add.", "mul.")):
                tk = vb["tid_kind"]
                if vb["lane_const_off"] is not None:
                    if op.startswith("add."):
                        l_off = vb["lane_const_off"] + int(va["const_int"])
                        l_stride = vb.get("lane_stride")
                    elif va["const_int"] == 0:
                        tk = "cta_uniform"
                        ci = 0
                    else:
                        ar_bits = 64 if (".s64" in op or ".u64" in op or ".b64" in op) else 32
                        raw_off = vb["lane_const_off"] * int(va["const_int"])
                        raw_st = (int(vb["lane_stride"]) * int(va["const_int"])) if vb.get("lane_stride") is not None else None
                        tk, ci_mod, l_off, l_stride = _normalize_modular_lane_affine(raw_off, raw_st, ar_bits, maxntid, vb["tid_kind"])
                        if ci_mod is not None:
                            ci = ci_mod
            else:
                tk = va["tid_kind"] if _TID_ORDER[va["tid_kind"]] >= _TID_ORDER[vb["tid_kind"]] else vb["tid_kind"]
        else:
            tk = va["tid_kind"] if _TID_ORDER[va["tid_kind"]] >= _TID_ORDER[vb["tid_kind"]] else vb["tid_kind"]

        # Propagate int32 mul info through `add.s32` (adding const_add or marking has_sym_add) and i64_from_i32_mul
        mul_info = va["int32_mul_info"] or vb["int32_mul_info"]
        if fam == "int32_add" and mul_info and op.startswith("add."):
            other = vb if va["int32_mul_info"] else va
            mi = dict(mul_info)
            if other["const_int"] is not None:
                mi["const_add"] = mi.get("const_add", 0) + int(other["const_int"])
            else:
                mi["has_sym_add"] = True
            mul_info = mi
        i64_mul = va["i64_from_i32_mul"] or vb["i64_from_i32_mul"]
        if fam == "int64_arith" and i64_mul and op.startswith("mul."):
            other = vb if va["i64_from_i32_mul"] else va
            if other["const_int"] in (2, 4, 8, 16):
                mi = dict(i64_mul)
                mi["shift_bits"] = mi.get("shift_bits", 0) + int(round(math.log2(other["const_int"])))
                i64_mul = mi
        _assign(
            dsts[0],
            _new_reg_val(
                def_id=idx,
                tid_kind=tk,
                const_int=ci,
                lane_const_off=l_off,
                lane_stride=l_stride,
                ptr_targets=frozenset(ptrs),
                ctaid_y_dep=bool(va["ctaid_y_dep"] or vb["ctaid_y_dep"]),
                int32_mul_info=mul_info,
                i64_from_i32_mul=i64_mul,
                val_sig=("const_int", ci) if ci is not None else (("uniform_reg", dsts[0], idx) if tk == "cta_uniform" else None),
            ),
        )
        return nxt

    if fam == "cvt" and len(ops) >= 2:
        va = _eval_operand_val(ops[1], env, known_shared)
        i64_mul = va["i64_from_i32_mul"]
        if ("s64.s32" in op or "u64.u32" in op or "u64.s32" in op or "s64.u32" in op) and va["int32_mul_info"]:
            i64_mul = dict(va["int32_mul_info"])
            i64_mul["cvt_line"] = ins["line"]
            i64_mul["cvt_idx"] = idx
        _assign(
            dsts[0],
            _new_reg_val(
                def_id=idx,
                tid_kind=va["tid_kind"],
                const_int=va["const_int"],
                const_bool=va.get("const_bool"),
                const_float=va["const_float"],
                raw_bits32=va["raw_bits32"],
                from_bit_mov=va["from_bit_mov"],
                lane_const_off=va["lane_const_off"],
                lane_stride=va.get("lane_stride"),
                fp_class=va["fp_class"],
                ptr_targets=va["ptr_targets"],
                ctaid_y_dep=va["ctaid_y_dep"],
                i64_from_i32_mul=i64_mul,
                val_sig=va["val_sig"],
            ),
        )
        return nxt

    if fam == "fp_max" and len(ops) >= 3:
        va = _eval_fp_operand_val(ops[1], env, known_shared, op)
        vb = _eval_fp_operand_val(ops[2], env, known_shared, op)
        fc = va["fp_class"] | vb["fp_class"]
        if "neg_inf" not in va["fp_class"] or "neg_inf" not in vb["fp_class"]:
            fc = fc - {"neg_inf"}
        cf = max(va["const_float"], vb["const_float"]) if (va["const_float"] is not None and vb["const_float"] is not None) else None
        _assign(
            dsts[0],
            _new_reg_val(
                def_id=idx,
                const_float=cf,
                fp_class=fc,
                from_max=("neg_inf" in fc),
            ),
        )
        return nxt

    if fam == "fp_sub" and len(ops) >= 3:
        va = _eval_fp_operand_val(ops[1], env, known_shared, op)
        vb = _eval_fp_operand_val(ops[2], env, known_shared, op)
        fc = va["fp_class"] | vb["fp_class"]
        neginf_risk = ("neg_inf" in va["fp_class"] and "neg_inf" in vb["fp_class"])
        if neginf_risk:
            fc = fc | {"nan"}
        nsrcs_set: set[tuple[str, int | None]] = set()
        if neginf_risk:
            t1, t2 = ops[1].strip(), ops[2].strip()
            if t1 == t2:
                nsrcs_set.add((t1, env.get(t1, {}).get("def_id")))
            elif vb["from_max"]:
                nsrcs_set.add((t2, env.get(t2, {}).get("def_id")))
            elif va["from_max"]:
                nsrcs_set.add((t1, env.get(t1, {}).get("def_id")))
            else:
                nsrcs_set.add((t1, env.get(t1, {}).get("def_id")))
                nsrcs_set.add((t2, env.get(t2, {}).get("def_id")))
        cf = (va["const_float"] - vb["const_float"]) if (va["const_float"] is not None and vb["const_float"] is not None) else None
        _assign(
            dsts[0],
            _new_reg_val(
                def_id=idx,
                const_float=cf,
                fp_class=fc,
                neginf_sub_risk=neginf_risk,
                neginf_srcs=frozenset(nsrcs_set),
            ),
        )
        return nxt

    if fam in ("fp_add", "fp_mul", "fp_fma", "fp_div", "fp_approx", "fp_rcp", "fp_sqrt", "fp_min"):
        srcs = [_eval_fp_operand_val(o, env, known_shared, op) for o in ops[1:]]
        fc: set[str] = set()
        for sv in srcs:
            fc.update(sv["fp_class"])
        if not fc:
            fc = set(_FP_CLASS_UNKNOWN)
        cf: float | None = None
        if len(srcs) >= 2 and srcs[0]["const_float"] is not None and srcs[1]["const_float"] is not None:
            a_f, b_f = srcs[0]["const_float"], srcs[1]["const_float"]
            if math.isfinite(a_f) and math.isfinite(b_f):
                if fam == "fp_mul":
                    cf = a_f * b_f
                elif fam == "fp_add":
                    cf = a_f + b_f
                elif fam == "fp_min":
                    cf = min(a_f, b_f)
                elif fam == "fp_div" and b_f != 0.0:
                    cf = a_f / b_f
        if cf is not None and math.isfinite(cf):
            if ".ftz" in op and ".f32" in op and cf != 0.0 and abs(cf) < _FP_FORMAT_PARAMS["fp32"]["min_normal"]:
                cf = 0.0
                fc = {"zero", "subnormal"}
            else:
                fc = set(_classify_float_val(cf))
        from_ftz_ex2 = bool(fam == "fp_approx" and op.startswith("ex2.approx") and ".ftz" in op)
        if from_ftz_ex2:
            fc.add("zero")
            fc.add("subnormal")
        if fam in ("fp_add", "fp_fma") and any(sv["from_ftz_ex2"] for sv in srcs):
            from_ftz_ex2 = True
            fc.add("subnormal")
        _assign(dsts[0], _new_reg_val(def_id=idx, const_float=cf, fp_class=frozenset(fc), from_ftz_ex2=from_ftz_ex2))
        return nxt

    # Default overwrite: kill stale properties on all dst regs with fresh def_id (PTX-21)
    # Preserve distinct `<param:name>` symbolic identities for `.param` pointer loads so initializing `[%p0]`
    # NEVER marks a distinct parameter `[%p1]` initialized! (#73 #10)
    is_ptr_load = fam in ("ld_param", "ld_global", "ld_shared", "ld_generic") and (
        ".u64" in op or ".b64" in op or ".s64" in op or (fam == "ld_param" and ".u32" in op)
    )
    unk_ptrs: frozenset[tuple[str, int | None, bool, int | None]] = frozenset()
    if is_ptr_load:
        if fam == "ld_param" and len(ops) >= 2:
            m_par = re.search(r"\[\s*([%$A-Za-z_][%$A-Za-z0-9_]*)\s*(?:([+-])\s*(0[xX][0-9a-fA-F]+|\d+))?\s*\]", ops[1])
            if m_par:
                p_off = 0
                if m_par.group(2) and m_par.group(3):
                    mag = _decode_ptx_int_literal(m_par.group(3)) or 0
                    p_off = -mag if m_par.group(2) == "-" else mag
                unk_ptrs = frozenset({(f"<param:{m_par.group(1)}>", p_off, False, None)})
            else:
                unk_ptrs = frozenset({("<unknown_shared>", None, False, None)})
        else:
            unk_ptrs = frozenset({("<unknown_shared>", None, False, None)})
    dst_tk = "cta_uniform" if fam == "ld_param" else "tid_divergent"
    for d in dsts:
        _assign(d, _new_reg_val(def_id=idx, tid_kind=dst_tk, fp_class=_FP_CLASS_UNKNOWN, ptr_targets=unk_ptrs))
    return nxt


def _compute_reaching_env(
    cfg: dict[str, Any],
    known_shared: set[str],
    *,
    maxntid: int | None = None,
    launch_dims: tuple[int, int, int] | None = None,
) -> tuple[dict[int, dict[str, dict[str, Any]]], bool]:
    """Forward worklist reaching-definition analysis producing `env_in[ins_idx]` for every reachable instruction."""
    blocks = cfg["blocks"]
    succs = cfg["succs"]
    reachable = cfg["reachable"]
    exit_id = cfg["exit_id"]

    bb_in: dict[int, dict[str, dict[str, Any]]] = {0: {}}
    ins_env_in: dict[int, dict[str, dict[str, Any]]] = {}
    q = deque([0])
    in_q = {0}
    steps = 0
    budget: AnalysisBudget = BUDGETS["analysis"]
    max_steps: int = max(budget.reaching_min_steps, budget.reaching_steps_per_block * len(blocks))

    while q and steps < max_steps:
        steps += 1
        bid = q.popleft()
        in_q.discard(bid)
        if bid == exit_id or bid not in reachable:
            continue
        cur = dict(bb_in.get(bid, {}))
        for ins in blocks[bid]["insns"]:
            ins_env_in[ins["idx"]] = cur
            cur = _step_reaching_ins(ins, cur, known_shared, maxntid=maxntid, launch_dims=launch_dims)
        for nxt_b in succs[bid]:
            if nxt_b == exit_id or nxt_b not in reachable:
                continue
            if nxt_b not in bb_in:
                bb_in[nxt_b] = cur
                if nxt_b not in in_q:
                    q.append(nxt_b)
                    in_q.add(nxt_b)
            else:
                merged = _join_env(bb_in[nxt_b], cur)
                if merged != bb_in[nxt_b]:
                    bb_in[nxt_b] = merged
                    if nxt_b not in in_q:
                        q.append(nxt_b)
                        in_q.add(nxt_b)

    converged = len(q) == 0
    return ins_env_in, converged
