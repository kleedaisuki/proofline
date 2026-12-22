from __future__ import annotations

from typing import Any

from proofline.evidence.ptx.audit_context import AuditContext
from proofline.evidence.ptx.dataflow import _step_reaching_ins
from proofline.evidence.ptx.operands import _extract_reg_tokens, _extract_src_regs
from proofline.evidence.ptx.reader import _decode_ptx_int_literal
from proofline.evidence.ptx.witnesses import (
    _z3_check_int32_offset,
    _z3_check_loop_nonterm_s32,
    _z3_check_unaligned_tile_overwrite,
)


def check_addresses(ctx: AuditContext, *, max_dim: int, use_z3: bool) -> list[dict[str, Any]]:
    known_shared: set[str] = ctx.known_shared
    reach_insns: list[dict[str, Any]] = ctx.reach_insns
    ins_env_in: dict[int, dict[str, dict[str, Any]]] = ctx.ins_env_in
    kernel: dict[str, Any] = ctx.kernel
    cfg = kernel["cfg"]
    blocks = cfg["blocks"]
    preds = cfg["preds"]
    reachable: set[int] = cfg["reachable"]
    loops: list[dict[str, Any]] = cfg["loops"]

    # -----------------------------------------------------------------------
    # 9. Pillar 2 on PTX: Z3 int32 offset (address-reachable!), loop wrap, TMA overwrite
    # -----------------------------------------------------------------------
    # 9a. Z3-INT32-OFFSET: require `cvt.s64.s32` / `i64_from_i32_mul` to ACTUALLY reach a global address! (MATH-10)
    reported_mul_sites: set[int] = set()
    for ins in reach_insns:
        if ins["family"] not in ("ld_global", "st_global", "tma_load", "tma_store"):
            continue
        env = ins_env_in.get(ins["idx"], {})
        for op_s in ins["operands"]:
            if "[" not in op_s:
                continue
            for r in _extract_reg_tokens(op_s, known_shared):
                rv = env.get(r)
                if not rv:
                    continue
                mi = rv.get("i64_from_i32_mul")
                if mi and mi["idx"] not in reported_mul_sites:
                    reported_mul_sites.add(mi["idx"])
                    add_rng = (-max_dim, max_dim) if mi.get("has_sym_add") else None
                    witness, s_back = _z3_check_int32_offset(
                        max_dim,
                        const_idx=mi.get("const_idx"),
                        const_stride=mi.get("const_stride"),
                        const_add=mi.get("const_add", 0),
                        add_range=add_rng,
                        shift_bits=mi.get("shift_bits", 0),
                        use_z3=use_z3,
                        enforce_dim_bounds=False,
                    )
                    if s_back == "z3_unknown":
                        ctx.report.complete = False
                        ctx.report.add(
                            "Z3-SOLVER-UNKNOWN", "z3_solver", "medium", ins["line"],
                            "Z3 returned 'unknown' while checking signed 32-bit global offset overflow.",
                            instr_idx=mi["idx"], detail_key="z3_unk_off",
                        )
                    elif witness is not None:
                        ctx.report.solver = s_back
                        ctx.report.add(
                            "Z3-INT32-OFFSET", "z3_int32_overflow", "high", mi["line"],
                            f"Signed 32-bit offset arithmetic (line {mi['line']}) feeding global access (line {ins['line']}) overflows int32 "
                            f"(idx={witness['idx']}, stride={witness['stride']}, add={witness['const_add']}, shift={witness['shift_bits']} -> wrapped {witness['wrapped_i32']} vs exact {witness['exact_offset_int']}).",
                            instr_idx=mi["idx"], detail_key="i32_off", counterexample=witness, reference="Liger #1570/#1659 / FA4 #3166",
                        )

    # 9b. Z3-LOOP-NONTERM & Candidate Semiring Loop Invariants (MATH-11, MATH-20)
    loop_invariants: list[dict[str, Any]] = []
    for lp in loops:
        if lp.get("is_wait_spin"):
            continue
        lp_insns = [ins for bid in lp["blocks"] for ins in blocks[bid]["insns"]]
        header_bb = lp["header"]
        # Extract loop induction variable (add.s32 / add.s64 + setp.lt / setp.le)
        ind_reg: str | None = None
        ind_is_s32 = False
        step_const: int | None = None
        bound_const: int | None = None
        init_const = 0
        inclusive = False
        loop_line = lp_insns[0]["line"] if lp_insns else kernel["line"]
        loop_ins_idx = lp_insns[0]["idx"] if lp_insns else -1

        for ins in lp_insns:
            op = ins["opcode"].lower()
            ops = ins["operands"]
            if ins["family"] in ("int32_add", "int64_arith") and op.startswith("add.") and len(ops) >= 3:
                if ops[0].strip() == ops[1].strip():
                    ind_reg = ops[0].strip()
                    ind_is_s32 = ".s32" in op
                    step_const = _decode_ptx_int_literal(ops[2])
                    if step_const is None:
                        step_const = ins_env_in.get(ins["idx"], {}).get(ops[2].strip(), {}).get("const_int")
                    loop_line = ins["line"]
                    loop_ins_idx = ins["idx"]
            elif ins["family"] == "setp" and len(ops) >= 3:
                if ".lt." in op or ".le." in op:
                    inclusive = ".le." in op
                    if ind_reg is None or ops[1].strip() == ind_reg:
                        ind_reg = ops[1].strip()
                        if ".s32" in op:
                            ind_is_s32 = True
                        bound_const = _decode_ptx_int_literal(ops[2])
                        if bound_const is None:
                            bound_const = ins_env_in.get(ins["idx"], {}).get(ops[2].strip(), {}).get("const_int")

        # Resolve initial value of `ind_reg` from pre-header predecessor blocks (MATH-11)
        if ind_reg is not None:
            lp_bset = set(lp["blocks"])
            for p_bb in preds.get(header_bb, []):
                if p_bb in reachable and p_bb not in lp_bset and blocks[p_bb]["insns"]:
                    last_p = blocks[p_bb]["insns"][-1]
                    post_p = _step_reaching_ins(last_p, ins_env_in.get(last_p["idx"], {}), known_shared)
                    if ind_reg in post_p and post_p[ind_reg].get("const_int") is not None:
                        init_const = int(post_p[ind_reg]["const_int"])
                        break

        wrap_risk = False
        if ind_is_s32 and (step_const is None or step_const > 0):
            witness, s_back = _z3_check_loop_nonterm_s32(
                step_const, bound_const, init_const=init_const, inclusive=inclusive, use_z3=use_z3
            )
            if s_back == "z3_unknown":
                ctx.report.complete = False
                ctx.report.add(
                    "Z3-SOLVER-UNKNOWN", "z3_solver", "medium", loop_line,
                    "Z3 returned 'unknown' while checking 32-bit signed tile-loop termination.",
                    instr_idx=loop_ins_idx, detail_key="z3_unk_loop",
                )
            elif witness is not None:
                wrap_risk = True
                ctx.report.solver = s_back
                ctx.report.add(
                    "Z3-LOOP-NONTERM", "z3_loop_nonterm", "high", loop_line,
                    f"Signed 32-bit tile loop can wrap around without terminating "
                    f"(init={witness['init']}, i={witness['i']}, step={witness['step']}, N={witness['N']} -> next={witness['next_i32']}).",
                    instr_idx=loop_ins_idx, detail_key="i32_loop", counterexample=witness, reference="Liger #1573/#1731",
                )

        # Pillar 4: Candidate Semiring Loop Invariants (honestly tagged `"status": "candidate"`, MATH-20!)
        lp_fams = {ins["family"] for ins in lp_insns}
        recurrences: list[dict[str, Any]] = []
        if lp_fams & {"fp_fma", "fp_add", "wgmma_mma", "tcgen_mma"}:
            recurrences.append({
                "semiring": "(+, *)",
                "status": "candidate",
                "closed_form": "acc_k = acc_0 + sum_{j=0}^{k-1} a_j * b_j",
            })
        if "fp_max" in lp_fams:
            recurrences.append({
                "semiring": "(max, +)",
                "status": "candidate",
                "closed_form": "m_k = max(m_0, max_{j=0}^{k-1} s_j)",
            })
        # Require BOTH max/sub/ex2 AND an accumulator update (fma/mul+add) for online-softmax rescale! (MATH-20)
        has_ex2 = any(ins["family"] == "fp_approx" and ins["opcode"].lower().startswith("ex2.") for ins in lp_insns)
        has_accum_upd = bool(lp_fams & {"fp_fma", "fp_add"})
        if "fp_max" in lp_fams and "fp_sub" in lp_fams and has_ex2 and has_accum_upd:
            recurrences.append({
                "semiring": "(+, *) [online_softmax_rescale]",
                "status": "candidate",
                "closed_form": "o_k = exp(m_{k-1} - m_k) * o_{k-1} + exp(s_k - m_k) * v_k",
            })
        # `(overwrite, _)` ring buffer: stage count S > 1 ONLY when a mask `and ..., (S-1)` flows into the ADDRESS of `st.shared`! (MATH-20!)
        smem_stores = [ins for ins in lp_insns if ins["family"] == "st_shared"]
        if smem_stores:
            # Find registers masked by `and.b32 %r, %idx, (S-1)` where S is power of 2 >= 2
            mod_regs: dict[str, int] = {}
            for ins in lp_insns:
                if ins["family"] == "bitop" and ins["opcode"].lower().startswith("and.") and len(ins["operands"]) >= 3:
                    mask_c = _decode_ptx_int_literal(ins["operands"][2])
                    if mask_c is not None and mask_c >= 1 and ((mask_c + 1) & mask_c) == 0:
                        mod_regs[ins["operands"][0].strip()] = mask_c + 1
            # Propagate which pointer registers actually depend on a `mod_reg`
            addr_stages: dict[str, int] = dict(mod_regs)
            for ins in lp_insns:
                if ins["family"] in ("int32_add", "int32_mul", "int64_arith", "bitop", "cvt", "mov") and ins["operands"]:
                    dst_r = ins["operands"][0].strip()
                    for sr in _extract_src_regs(ins, known_shared):
                        if sr in addr_stages:
                            addr_stages[dst_r] = addr_stages[sr]
                            break
            detected_stages = 1
            for st_ins in smem_stores:
                addr_expr = st_ins["operands"][0] if st_ins["operands"] else ""
                for r in _extract_reg_tokens(addr_expr, known_shared):
                    if r in addr_stages:
                        detected_stages = max(detected_stages, addr_stages[r])
            if detected_stages >= 2:
                recurrences.append({
                    "semiring": "(overwrite, _)",
                    "status": "candidate",
                    "stages": detected_stages,
                    "address_indexed": True,
                    "closed_form": f"smem[j % {detected_stages}] := tile_j",
                })
            else:
                recurrences.append({
                    "semiring": "(overwrite, _)",
                    "status": "candidate",
                    "stages": 1,
                    "address_indexed": False,
                    "closed_form": "smem := last_write (constant address; no ring indexing detected)",
                })

        step_lbl = str(step_const) if step_const is not None else "STEP"
        bnd_lbl = str(bound_const) if bound_const is not None else "N"
        loop_invariants.append({
            "header_bb": header_bb,
            "line": loop_line,
            "is_irreducible": bool(lp.get("is_irreducible", False)),
            "status": "candidate",
            "induction_var": ind_reg,
            "step": step_const,
            "bound": bound_const,
            "init": init_const,
            "inclusive": inclusive,
            "int32_wrap_risk": wrap_risk,
            "ranking_function": f"rank_loop(k) = max(0, ceil(({bnd_lbl} - k) / {step_lbl}))",
            "recurrences": recurrences,
        })

    # 9c. Z3-TMA-UNALIGNED-OVERWRITE: require 2D TMA store + `%ctaid.y` (or group id) flowing into coords! (MATH-12)
    for ins in reach_insns:
        if ins["family"] != "tma_store":
            continue
        op_low = ins["opcode"].lower()
        # 3D/4D/5D tensor TMA stores have independent group dimensions with hardware bounds clipping (not packed 2D overlap)
        if any(dim_tag in op_low for dim_tag in (".3d.", ".4d.", ".5d.")):
            continue
        if ".tensor." in op_low and ".2d." not in op_low:
            continue
        env = ins_env_in.get(ins["idx"], {})
        uses_ctaid_y = False
        inferred_bm: int | None = None
        for op_s in ins["operands"]:
            for r in _extract_reg_tokens(op_s, known_shared):
                rv = env.get(r, {})
                if r == "%ctaid.y" or rv.get("ctaid_y_dep"):
                    uses_ctaid_y = True
                mi_r = rv.get("int32_mul_info") or rv.get("i64_from_i32_mul")
                if mi_r and inferred_bm is None:
                    cs = mi_r.get("const_stride") or mi_r.get("const_idx")
                    if isinstance(cs, int) and cs >= 2:
                        inferred_bm = cs
        if uses_ctaid_y:
            bm_val = inferred_bm if inferred_bm is not None else 64
            witness, s_back = _z3_check_unaligned_tile_overwrite(bm_val, max_dim, use_z3=use_z3)
            if s_back == "z3_unknown":
                ctx.report.complete = False
                ctx.report.add(
                    "Z3-SOLVER-UNKNOWN", "z3_solver", "medium", ins["line"],
                    "Z3 returned 'unknown' while checking unaligned 2D TMA store overlap.",
                    instr_idx=ins["idx"], detail_key="z3_unk_tma",
                )
            elif witness is not None:
                ctx.report.solver = s_back
                witness_out = dict(witness)
                witness_out["tile_width_inferred"] = inferred_bm is not None
                cond_tag = "" if inferred_bm is not None else " (conditional on runtime tensor descriptor tile height; checked with representative BLOCK_M=64)"
                ctx.report.add(
                    "Z3-TMA-UNALIGNED-OVERWRITE", "z3_tma_overwrite", "high", ins["line"],
                    f"Grouped 2D TMA store '{ins['opcode']}' can overwrite adjacent group rows when M % BLOCK_M != 0 "
                    f"(witness M={witness['M']}, BLOCK_M={witness['BLOCK_M']} overwrites {witness['overwritten_rows']} row(s)){cond_tag}.",
                    instr_idx=ins["idx"], detail_key="tma_ovw", counterexample=witness_out, reference="DeepGEMM Bug 1",
                )

    return loop_invariants
