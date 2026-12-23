from __future__ import annotations

import math
from typing import Any

from proofline.evidence._fp_bounds import _FP_FORMAT_PARAMS
from proofline.evidence.ptx.audit_context import AuditContext
from proofline.evidence.ptx.guards import _is_statically_dead_guard
from proofline.evidence.ptx.operands import _eval_fp_operand_val


def check_float_values(ctx: AuditContext) -> None:
    known_shared: set[str] = ctx.known_shared
    reach_insns: list[dict[str, Any]] = ctx.reach_insns
    ins_env_in: dict[int, dict[str, dict[str, Any]]] = ctx.ins_env_in
    eff_guards_by_idx: dict[int, list[dict[str, Any]]] = ctx.eff_guards_by_idx

    # -----------------------------------------------------------------------
    # 8. PTX-NAN-NEGINF (PTX-18, MATH-15) & PTX-FTZ-SUBNORMAL (PTX-19, MATH-16)
    # -----------------------------------------------------------------------
    for ins in reach_insns:
        if _is_statically_dead_guard(eff_guards_by_idx.get(ins["idx"], [])):
            continue
        fam = ins["family"]
        op = ins["opcode"].lower()
        ops = ins["operands"]
        env = ins_env_in.get(ins["idx"], {})

        # PTX-NAN-NEGINF: `ex2.approx` consuming a value with live `neginf_sub_risk` (order-independent `neginf_srcs`!)
        if fam == "fp_approx" and op.startswith("ex2.approx") and len(ops) >= 2:
            sv = _eval_fp_operand_val(ops[1], env, known_shared, op)
            if sv["neginf_sub_risk"]:
                nsrcs = sv["neginf_srcs"]
                val_id = (ops[1].strip(), env.get(ops[1].strip(), {}).get("def_id"))
                # Require dominating CFG guard(s) covering EVERY feasible NaN origin! (PTX-18)
                def _origin_guarded(orig: tuple[str, int | None]) -> bool:
                    for g in eff_guards_by_idx[ins["idx"]]:
                        pi = g["pred_info"]
                        if pi[0] == "fp_finite" and g["truth"] == bool(pi[3]):
                            if (pi[1], pi[2]) == orig or (pi[1], pi[2]) == val_id:
                                return True
                        elif pi[0] == "fp_neginf_eq" and g["truth"] != bool(pi[3]):
                            if (pi[1], pi[2]) == orig or (pi[1], pi[2]) == val_id:
                                return True
                    return False

                cfg_guarded = bool(nsrcs) and all(_origin_guarded(src_t) for src_t in nsrcs)
                if not cfg_guarded:
                    ctx.report.add(
                        "PTX-NAN-NEGINF", "fp_nan_hazard", "high", ins["line"],
                        f"Unguarded `-inf - (-inf) = NaN` flows into `{ins['opcode']}` without a dominating replacement (`selp`/branch guard) covering all risk origins.",
                        instr_idx=ins["idx"], detail_key="neginf_ex2", reference="Liger Bug 2 #1660",
                    )

        # PTX-FTZ-SUBNORMAL: check actual `fp_class` per operand (reinterpreting `mov.b32` bits & output flush!) (PTX-19!)
        if ".ftz" in op:
            if fam in ("fp_approx", "fp_rcp", "fp_div"):
                denom_tok = ops[2] if (fam == "fp_div" and len(ops) >= 3) else (ops[1] if len(ops) >= 2 else None)
                if denom_tok and (op.startswith(("rcp.", "rsqrt.", "div."))):
                    dv = _eval_fp_operand_val(denom_tok, env, known_shared, op)
                    if "subnormal" in dv["fp_class"]:
                        ctx.report.add(
                            "PTX-FTZ-SUBNORMAL", "fp_ftz_hazard", "medium", ins["line"],
                            f"FTZ reciprocal/division `{ins['opcode']}` has a potentially subnormal denominator (flushes to 0 -> +/-inf/NaN).",
                            instr_idx=ins["idx"], detail_key="ftz_denom", reference="PTX-19 / FA2",
                        )
            elif fam in ("fp_mul", "fp_fma") and len(ops) >= 3:
                va = _eval_fp_operand_val(ops[1], env, known_shared, op)
                vb = _eval_fp_operand_val(ops[2], env, known_shared, op)
                sub_inf = (
                    ("subnormal" in va["fp_class"] and bool(vb["fp_class"] & {"neg_inf", "pos_inf"}))
                    or ("subnormal" in vb["fp_class"] and bool(va["fp_class"] & {"neg_inf", "pos_inf"}))
                )
                lit_sub = (
                    (va["const_float"] is not None and "subnormal" in va["fp_class"])
                    or (vb["const_float"] is not None and "subnormal" in vb["fp_class"])
                )
                out_sub = False
                if (
                    ".f32" in op
                    and fam == "fp_mul"
                    and va["const_float"] is not None
                    and vb["const_float"] is not None
                    and math.isfinite(va["const_float"])
                    and math.isfinite(vb["const_float"])
                ):
                    prod_f = va["const_float"] * vb["const_float"]
                    if prod_f != 0.0 and abs(prod_f) < _FP_FORMAT_PARAMS["fp32"]["min_normal"]:
                        out_sub = True
                if sub_inf or lit_sub or out_sub:
                    ctx.report.add(
                        "PTX-FTZ-SUBNORMAL", "fp_ftz_hazard", "medium", ins["line"],
                        f"FTZ multiply `{ins['opcode']}` may flush a subnormal operand or subnormal product to zero.",
                        instr_idx=ins["idx"], detail_key="ftz_mul", reference="PTX-19 / FA2",
                    )
