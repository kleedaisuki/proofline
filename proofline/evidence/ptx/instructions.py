from __future__ import annotations

import re
from typing import Any

from proofline.evidence.ptx.reader import (
    _LINE_DIRECTIVES,
    _PTX_IDENT_RE,
    _PTX_LABEL_RE,
    _PTX_PRED_RE,
    _parse_shared_decl,
    _split_top_level_commas_strict,
)


def _classify_ptx_instruction(opcode: str) -> str:
    op = opcode.lower()
    if op == "ret" or op.startswith("ret."):
        return "ret"
    if op == "exit" or op.startswith("exit."):
        return "exit"
    if op == "bra" or op.startswith("bra."):
        return "branch"
    if op.startswith("brx."):
        return "branch_indirect"
    if op == "call" or op.startswith("call."):
        return "call"
    if op.startswith("elect.sync"):
        return "elect"
    if op.startswith("vote."):
        return "vote"
    if op.startswith("mbarrier.init"):
        return "mbar_init"
    if op.startswith("mbarrier.inval"):
        return "mbar_inval"
    if op.startswith("mbarrier.arrive.expect_tx") or op.startswith("mbarrier.expect_tx"):
        return "mbar_expect_tx"
    if op.startswith("mbarrier.arrive"):
        return "mbar_arrive"
    if op.startswith("mbarrier.try_wait"):
        return "mbar_try_wait"
    if op.startswith("mbarrier.test_wait"):
        return "mbar_test_wait"
    if op.startswith("barrier.cluster.arrive"):
        return "cluster_arrive"
    if op.startswith("barrier.cluster.wait"):
        return "cluster_wait"
    if op.startswith("bar.warp.sync"):
        return "bar_warp_sync"
    if op.startswith("bar.sync") or op.startswith("barrier.sync"):
        return "bar_sync"
    if op.startswith("bar.arrive") or op.startswith("barrier.arrive"):
        return "bar_arrive"
    if op.startswith("fence.proxy.async"):
        return "fence_proxy_async"
    if op.startswith("fence.mbarrier_init"):
        return "fence_mbar_init"
    if op.startswith("fence.") or op.startswith("membar."):
        return "membar"
    if op.startswith("tcgen05.wait::ld"):
        return "tcgen_wait_ld"
    if op.startswith("tcgen05.wait::st"):
        return "tcgen_wait_st"
    if op.startswith("tcgen05.ld"):
        return "tcgen_ld"
    if op.startswith("tcgen05.st"):
        return "tcgen_st"
    if op.startswith("tcgen05.mma"):
        return "tcgen_mma"
    if op.startswith("tcgen05.commit"):
        return "tcgen_commit"
    if op.startswith("wgmma.mma_async"):
        return "wgmma_mma"
    if op.startswith("wgmma.commit_group"):
        return "wgmma_commit"
    if op.startswith("wgmma.wait_group"):
        return "wgmma_wait"
    if op.startswith("wgmma.fence"):
        return "wgmma_fence"
    if op.startswith("st.bulk"):
        return "st_bulk"
    if op.startswith("cp.async.bulk"):
        if ".global.shared" in op or ".global.cluster" in op:
            return "tma_store"
        return "tma_load"
    if op.startswith("cp.async.commit_group"):
        return "cp_async_commit"
    if op.startswith("cp.async.wait_group") or op.startswith("cp.async.wait_all"):
        return "cp_async_wait"
    if op.startswith("cp.async.mbarrier.arrive"):
        return "cp_async_mbar_arrive"
    if op.startswith("cp.async"):
        return "cp_async"
    if op.startswith("atom.") or op.startswith("red."):
        return "atomic"
    # Match `.shared` anywhere in ld/st modifiers (e.g. `st.volatile.shared.u32`, `ld.acquire.cta.shared::cta.b32`)
    if op.startswith("ld."):
        if ".shared" in op:
            return "ld_shared"
        if ".global" in op:
            return "ld_global"
        if ".param" in op:
            return "ld_param"
        return "ld_generic"
    if op.startswith("st."):
        if ".shared" in op:
            return "st_shared"
        if ".global" in op:
            return "st_global"
        return "st_generic"
    if op.startswith("testp."):
        return "fp_testp"
    if op.startswith("selp."):
        return "selp"
    if op.startswith("setp."):
        return "setp"
    if op.startswith("cvt."):
        return "cvt"
    if op.startswith("cvta."):
        return "cvta"
    if op.startswith("mov."):
        return "mov"
    if op.startswith(("ex2.approx", "rcp.approx", "rsqrt.approx", "sqrt.approx", "lg2.approx", "sin.approx", "cos.approx", "tanh.approx")):
        return "fp_approx"
    if op.startswith("fma.") or op.startswith("mad.f") or op.startswith("mad.rn.f"):
        return "fp_fma"
    if op.startswith("max.") and (".f16" in op or ".f32" in op or ".f64" in op or ".bf16" in op):
        return "fp_max"
    if op.startswith("min.") and (".f16" in op or ".f32" in op or ".f64" in op or ".bf16" in op):
        return "fp_min"
    if op.startswith("sub.") and (".f16" in op or ".f32" in op or ".f64" in op or ".bf16" in op):
        return "fp_sub"
    if op.startswith("add.") and (".f16" in op or ".f32" in op or ".f64" in op or ".bf16" in op):
        return "fp_add"
    if op.startswith("mul.") and (".f16" in op or ".f32" in op or ".f64" in op or ".bf16" in op):
        return "fp_mul"
    if op.startswith("div.") and (".f16" in op or ".f32" in op or ".f64" in op or ".bf16" in op):
        return "fp_div"
    if op.startswith("rcp.") and (".f32" in op or ".f64" in op):
        return "fp_rcp"
    if op.startswith("sqrt.") and (".f32" in op or ".f64" in op):
        return "fp_sqrt"
    if op.startswith(("mul.lo.s32", "mul.lo.u32", "mad.lo.s32", "mad.lo.u32", "mul.wide.s32")):
        return "int32_mul"
    if op.startswith(("add.s32", "add.u32", "sub.s32", "sub.u32")):
        return "int32_add"
    if op.startswith(("shl.", "shr.", "and.", "or.", "xor.")):
        return "bitop"
    if op.startswith(("add.s64", "add.u64", "sub.s64", "sub.u64", "mad.lo.s64", "mad.lo.u64", "mul.lo.s64", "mul.lo.u64")):
        return "int64_arith"
    return "other"


def _tokenize_entry_body(
    body: str,
    start_line: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]], list[dict[str, Any]]]:
    """Tokenize a `.entry`/`.func` body preserving exact per-opcode line numbers, scopes, labels & branchtargets."""
    insns: list[dict[str, Any]] = []
    local_shared: list[dict[str, Any]] = []
    regs: list[dict[str, Any]] = []
    branchtargets: dict[str, list[str]] = {}
    lex_errors: list[dict[str, Any]] = []

    n = len(body)
    i = 0
    line = start_line
    scope_counter = 1
    scope_stack: list[int] = [1]
    # Per-lexical-scope alpha-renaming maps so shadowed `.reg`/`.shared` in `{ ... }` NEVER alias outer names! (PTX-20, #61 #7)
    scope_reg_maps: list[dict[str, str]] = [{}]
    scope_sh_maps: list[dict[str, str]] = [{}]
    pending_labels: list[tuple[str, int]] = []

    def _active_remap() -> dict[str, str]:
        merged: dict[str, str] = {}
        for d in scope_sh_maps:
            merged.update(d)
        for d in scope_reg_maps:
            merged.update(d)
        return merged

    def _apply_ident_remap(expr: str, remap: dict[str, str]) -> str:
        if not remap:
            return expr
        def _rep(m: re.Match[str]) -> str:
            tok = m.group(0)
            return remap.get(tok, tok)
        return re.sub(r"(?<![A-Za-z0-9_%$])[%$A-Za-z_][%$A-Za-z0-9_]*(?![A-Za-z0-9_%$])", _rep, expr)

    def _adv_to(pos: int) -> None:
        nonlocal i, line
        line += body.count("\n", i, pos)
        i = pos

    while i < n:
        # Skip whitespace
        while i < n and body[i].isspace():
            if body[i] == "\n":
                line += 1
            i += 1
        if i >= n:
            break

        ch = body[i]
        if ch == "{":
            scope_counter += 1
            scope_stack.append(scope_counter)
            scope_reg_maps.append({})
            scope_sh_maps.append({})
            i += 1
            continue
        if ch == "}":
            if len(scope_stack) > 1:
                scope_stack.pop()
                scope_reg_maps.pop()
                scope_sh_maps.pop()
            else:
                lex_errors.append({
                    "code": "PTX-PARSE-UNMATCHED-BRACE",
                    "line": line,
                    "message": "Unmatched '}' inside kernel body.",
                })
            i += 1
            continue
        if ch == ";":
            i += 1
            continue

        # Check for label `NAME:` (must not start with `.` or `@`)
        if ch not in ".@":
            m_lbl = _PTX_LABEL_RE.match(body, i)
            if m_lbl:
                pending_labels.append((m_lbl.group(1), line))
                _adv_to(m_lbl.end())
                continue

        # Line-oriented directives (.loc, .file, .section, .dwarf, .pragma) terminate at `\n` or `;`
        tok_start = i
        tok_line = line
        if ch == ".":
            m_dir = re.match(r"\.[A-Za-z_][A-Za-z0-9_]*", body[i:])
            if m_dir and m_dir.group(0).lower() in _LINE_DIRECTIVES:
                # Advance to `\n` or `;` (whichever comes first)
                j = i + len(m_dir.group(0))
                in_str = False
                while j < n:
                    cj = body[j]
                    if in_str:
                        if cj == "\\" and j + 1 < n:
                            j += 2
                            continue
                        if cj == '"':
                            in_str = False
                        j += 1
                        continue
                    if cj == '"':
                        in_str = True
                    elif cj == "\n":
                        break
                    elif cj == ";":
                        j += 1
                        break
                    j += 1
                _adv_to(j)
                continue

        # Read regular statement up to `;` (respecting strings and `{...}` register tuples!)
        j = i
        in_str = False
        delim_depth = 0
        found_semi = False
        while j < n:
            cj = body[j]
            if in_str:
                if cj == "\\" and j + 1 < n:
                    j += 2
                    continue
                if cj == '"':
                    in_str = False
                j += 1
                continue
            if cj == '"':
                in_str = True
            elif cj in "([{":
                delim_depth += 1
            elif cj in ")]}":
                if delim_depth > 0:
                    delim_depth -= 1
                elif cj == "}":
                    # Block closing brace before statement ended
                    break
            elif cj == ";" and delim_depth == 0:
                found_semi = True
                break
            j += 1

        raw_stmt = " ".join(body[tok_start:j].split()).strip()
        _adv_to(j + (1 if found_semi else 0))

        if not raw_stmt:
            continue
        if not found_semi:
            lex_errors.append({
                "code": "PTX-PARSE-MISSING-SEMI",
                "line": tok_line,
                "message": f"Unterminated statement (missing ';'): {raw_stmt[:60]!r}",
            })

        cur_scope = scope_stack[-1]

        # Directives inside body
        if raw_stmt.startswith("."):
            low_stmt = raw_stmt.lower()
            if low_stmt.startswith(".branchtargets"):
                rest_bt = raw_stmt[len(".branchtargets"):].strip()
                targets = [t.strip() for t in rest_bt.split(",") if t.strip()]
                if pending_labels:
                    bt_name = pending_labels[-1][0]
                    branchtargets[bt_name] = targets
                    pending_labels = pending_labels[:-1]
                continue
            if ".shared" in low_stmt:
                sh_decls = _parse_shared_decl(raw_stmt, tok_line, scope_id=cur_scope)
                for sd in sh_decls:
                    if cur_scope > 1:
                        orig_n = sd["name"]
                        scoped_n = f"__sc{cur_scope}_{orig_n}"
                        scope_sh_maps[-1][orig_n] = scoped_n
                        sd["name"] = scoped_n
                    local_shared.append(sd)
                continue
            if low_stmt.startswith(".reg"):
                m_reg = re.match(r"^\.reg\s+(?:\.v\d+\s+)?\.([A-Za-z0-9_]+)\s+(.+)$", raw_stmt, re.IGNORECASE)
                if m_reg:
                    decl_str = m_reg.group(2).strip()
                    regs.append({
                        "type": m_reg.group(1),
                        "decl": decl_str,
                        "scope_id": cur_scope,
                        "line": tok_line,
                    })
                    if cur_scope > 1:
                        # Alpha-rename inner-block `.reg` names (`%l`, `%r<4>`, etc.) so they never shadow/corrupt outer regs!
                        for d_item in decl_str.split(","):
                            d_tok = d_item.strip()
                            m_vec = re.match(r"^([%$A-Za-z_][%$A-Za-z0-9_]*)<(\d+)>$", d_tok)
                            if m_vec:
                                base_r, cnt_r = m_vec.group(1), int(m_vec.group(2))
                                for ri in range(min(cnt_r, 64)):
                                    rn = f"{base_r}{ri}"
                                    scope_reg_maps[-1][rn] = f"%__sc{cur_scope}_{rn.lstrip('%')}"
                            elif _PTX_IDENT_RE.match(d_tok):
                                scope_reg_maps[-1][d_tok] = f"%__sc{cur_scope}_{d_tok.lstrip('%')}"
                continue
            # Other body directives (.param, .local, .const, .align, etc.)
            continue

        # Executable instruction: parse optional `@p` / `@!p` / `@%p0` / `@!%p0` predicate
        pred_reg: str | None = None
        pred_neg = False
        work = raw_stmt
        m_pred = _PTX_PRED_RE.match(work)
        if m_pred:
            pred_neg = m_pred.group(1) == "!"
            pred_reg = m_pred.group(2)
            work = work[m_pred.end():].strip()
        elif re.fullmatch(r"@!?[%$A-Za-z_][%$A-Za-z0-9_]*", work):
            # Standalone predicate `@%p;` with missing opcode -> explicit lexical error! (#61 P1)
            lex_errors.append({
                "code": "PTX-PARSE-MISSING-OPCODE",
                "line": tok_line,
                "message": f"Predicate without opcode: {raw_stmt!r}",
            })
            continue

        parts_ws = work.split(None, 1)
        if not parts_ws:
            if pred_reg is not None:
                lex_errors.append({
                    "code": "PTX-PARSE-MISSING-OPCODE",
                    "line": tok_line,
                    "message": f"Predicate without opcode: {raw_stmt!r}",
                })
            continue
        opcode = parts_ws[0]
        rest = parts_ws[1].strip() if len(parts_ws) > 1 else ""
        operands, balanced, has_empty = _split_top_level_commas_strict(rest) if rest else ([], True, False)
        if not balanced:
            lex_errors.append({
                "code": "PTX-PARSE-UNBALANCED-DELIM",
                "line": tok_line,
                "message": f"Unbalanced delimiter in instruction: {raw_stmt[:80]!r}",
            })
        if has_empty:
            lex_errors.append({
                "code": "PTX-PARSE-EMPTY-OPERAND",
                "line": tok_line,
                "message": f"Missing/empty operand in instruction: {raw_stmt[:80]!r}",
            })

        remap = _active_remap()
        if remap:
            if pred_reg is not None:
                pred_reg = remap.get(pred_reg, pred_reg)
            operands = [_apply_ident_remap(o, remap) for o in operands]

        insns.append({
            "idx": len(insns),
            "line": tok_line,
            "scope_id": cur_scope,
            "labels": [lbl for lbl, _ in pending_labels],
            "label_lines": {lbl: ln for lbl, ln in pending_labels},
            "pred": pred_reg,
            "pred_neg": pred_neg,
            "opcode": opcode,
            "family": _classify_ptx_instruction(opcode),
            "operands": operands,
            "raw": raw_stmt,
            "inlined_from": None,
        })
        pending_labels = []

    if pending_labels:
        # Trailing label before `}` -> attach a synthetic nop/exit anchor so branches targeting it resolve!
        insns.append({
            "idx": len(insns),
            "line": pending_labels[-1][1],
            "scope_id": scope_stack[-1],
            "labels": [lbl for lbl, _ in pending_labels],
            "label_lines": {lbl: ln for lbl, ln in pending_labels},
            "pred": None,
            "pred_neg": False,
            "opcode": "ret",
            "family": "ret",
            "operands": [],
            "raw": "; // implicit trailing label anchor",
            "inlined_from": None,
            "synthetic": True,
        })

    return insns, local_shared, regs, branchtargets, lex_errors


def _extract_call_callee(operands: list[str]) -> str | None:
    """Extract callee function identifier from PTX `call` operands: `[(ret),] callee [, (args)]`."""
    for op in operands:
        s = op.strip()
        if not s or s.startswith("(") or s.startswith("["):
            continue
        # First non-tuple operand is the callee symbol or function-pointer register
        return s.split()[0]
    return None


def _inline_func_calls(
    insns: list[dict[str, Any]],
    local_shared: list[dict[str, Any]],
    branchtargets: dict[str, list[str]],
    func_map: dict[str, dict[str, Any]],
    *,
    max_depth: int = 4,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]], list[dict[str, Any]]]:
    """Inline direct intra-module `.func` calls into an `.entry` body with isolated labels & shared names."""
    opaque_calls: list[dict[str, Any]] = []
    call_counter = 0

    # Reserve ALL existing identifiers across caller & every callee so alpha-renaming NEVER collides! (#73 #9)
    used_idents: set[str] = set()

    def _collect_idents_from_insns(in_list: list[dict[str, Any]], sh_list: list[dict[str, Any]], bt_dict: dict[str, list[str]], reg_list: list[dict[str, Any]] | None = None) -> None:
        for sh_i in sh_list:
            if sh_i.get("name"):
                used_idents.add(str(sh_i["name"]))
        for k_b, v_b in bt_dict.items():
            used_idents.add(str(k_b))
            for t_b in v_b:
                used_idents.add(str(t_b))
        for rd in (reg_list or []):
            for m_id in re.finditer(r"[%$A-Za-z_][%$A-Za-z0-9_]*", str(rd.get("decl", ""))):
                used_idents.add(m_id.group(0))
        for ii in in_list:
            for lb in ii.get("labels", []):
                used_idents.add(str(lb))
            if ii.get("pred"):
                used_idents.add(str(ii["pred"]))
            for o_s in ii.get("operands", []):
                for m_id in re.finditer(r"[%$A-Za-z_][%$A-Za-z0-9_]*", o_s):
                    used_idents.add(m_id.group(0))

    _collect_idents_from_insns(insns, local_shared, branchtargets)
    for f_obj in func_map.values():
        if f_obj.get("insns") is not None:
            _collect_idents_from_insns(f_obj["insns"], f_obj.get("local_shared", []), f_obj.get("branchtargets", {}), f_obj.get("regs", []))

    def _alloc_fresh(prefix: str, stem: str) -> str:
        cand = f"{prefix}{stem}"
        if cand not in used_idents:
            used_idents.add(cand)
            return cand
        u = 1
        while True:
            cand = f"{prefix}u{u}_{stem}"
            if cand not in used_idents:
                used_idents.add(cand)
                return cand
            u += 1

    def _expand(
        cur_insns: list[dict[str, Any]],
        cur_shared: list[dict[str, Any]],
        cur_bt: dict[str, list[str]],
        depth: int,
        call_stack: tuple[str, ...],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]]]:
        nonlocal call_counter
        out_insns: list[dict[str, Any]] = []
        out_shared = list(cur_shared)
        out_bt = dict(cur_bt)

        for ins in cur_insns:
            if ins["family"] != "call":
                out_insns.append(ins)
                continue

            callee = _extract_call_callee(ins["operands"])
            frec = func_map.get(callee) if callee else None
            if (
                callee is None
                or frec is None
                or frec.get("is_declaration")
                or frec.get("insns") is None
                or depth >= max_depth
                or (callee in call_stack)
            ):
                opaque_calls.append({
                    "callee": callee or "<indirect>",
                    "line": ins["line"],
                    "site_obj": ins,
                    "reason": (
                        "recursion_or_depth_limit"
                        if (callee in call_stack or depth >= max_depth)
                        else "unresolved_or_external_callee"
                    ),
                })
                out_insns.append(ins)
                continue

            call_counter += 1
            cid = call_counter
            exit_lbl = _alloc_fresh(f"__call{cid}_", "exit")
            callee_labels = {lb for fi in frec["insns"] for lb in fi.get("labels", [])} | set(frec["branchtargets"].keys())
            lbl_prefix = f"__call{cid}_"
            lu = 1
            while any(f"{lbl_prefix}{lb}" in used_idents for lb in callee_labels):
                lbl_prefix = f"__call{cid}_u{lu}_"
                lu += 1
            for lb in callee_labels:
                used_idents.add(f"{lbl_prefix}{lb}")
            callee_shared_names = {s["name"] for s in frec["local_shared"]}
            shared_remap = {sn: _alloc_fresh(f"__func_{callee}_{cid}__", sn) for sn in sorted(callee_shared_names)}
            # Collision-free alpha-rename of ALL callee local registers against `used_idents`! (#61 #7, #73 #9)
            _special_sregs = frozenset({
                "%tid.x", "%tid.y", "%tid.z", "%ntid.x", "%ntid.y", "%ntid.z",
                "%ctaid.x", "%ctaid.y", "%ctaid.z", "%nctaid.x", "%nctaid.y", "%nctaid.z",
                "%warpid", "%nwarpid", "%laneid", "%gridid", "%clock", "%clock64",
            })
            callee_param_names = {p_rec["name"] for p_rec in frec.get("params", [])}
            callee_reg_remap: dict[str, str] = {}
            for r_decl in frec.get("regs", []):
                for d_item in str(r_decl.get("decl", "")).split(","):
                    d_tok = d_item.strip()
                    m_vec = re.match(r"^([%$A-Za-z_][%$A-Za-z0-9_]*)<(\d+)>$", d_tok)
                    if m_vec:
                        base_r, cnt_r = m_vec.group(1), int(m_vec.group(2))
                        for ri in range(min(cnt_r, 64)):
                            rn = f"{base_r}{ri}"
                            if rn not in callee_reg_remap:
                                callee_reg_remap[rn] = _alloc_fresh(f"%__c{cid}_", rn.lstrip("%"))
                    elif _PTX_IDENT_RE.match(d_tok):
                        if d_tok not in callee_reg_remap:
                            callee_reg_remap[d_tok] = _alloc_fresh(f"%__c{cid}_", d_tok.lstrip("%"))
            for fins in frec["insns"]:
                if fins["pred"] and fins["pred"] not in _special_sregs and fins["pred"] not in callee_reg_remap:
                    callee_reg_remap[fins["pred"]] = _alloc_fresh(f"%__c{cid}_", fins["pred"].lstrip("%"))
                for o in fins["operands"]:
                    for m_tok in re.finditer(r"(?<![A-Za-z0-9_.])(%[A-Za-z_][A-Za-z0-9_]*)", o):
                        rt = m_tok.group(1)
                        # Skip dotted special registers like `%tid.x`
                        end_i = m_tok.end()
                        if end_i < len(o) and o[end_i] == ".":
                            continue
                        if rt not in _special_sregs and rt not in callee_param_names and rt not in callee_shared_names and rt not in callee_reg_remap:
                            callee_reg_remap[rt] = _alloc_fresh(f"%__c{cid}_", rt.lstrip("%"))

            combined_remap = dict(shared_remap)
            combined_remap.update(callee_reg_remap)

            def _remap_toks(s_in: str) -> str:
                if not combined_remap:
                    return s_in
                return re.sub(
                    r"(?<![A-Za-z0-9_%$])[%$A-Za-z_][%$A-Za-z0-9_]*(?![A-Za-z0-9_%$.])",
                    lambda m: combined_remap.get(m.group(0), m.group(0)),
                    s_in,
                )

            for sh in frec["local_shared"]:
                sh_copy = dict(sh)
                sh_copy["name"] = shared_remap[sh["name"]]
                out_shared.append(sh_copy)

            # Build callee instruction copies with prefixed labels, isolated shared names, and alpha-renamed local regs
            f_insns: list[dict[str, Any]] = []
            for fins in frec["insns"]:
                fc = dict(fins)
                fc["labels"] = [f"{lbl_prefix}{l}" for l in fins["labels"]]
                fc["label_lines"] = {f"{lbl_prefix}{k}": v for k, v in fins["label_lines"].items()}
                fc["inlined_from"] = callee
                if fins["pred"] is not None:
                    fc["pred"] = callee_reg_remap.get(fins["pred"], fins["pred"])
                new_ops: list[str] = []
                for o in fins["operands"]:
                    o2 = o
                    if fins["family"] == "branch" and _PTX_IDENT_RE.match(o2.strip()):
                        o2 = f"{lbl_prefix}{o2.strip()}"
                    elif fins["family"] == "branch_indirect" and o2.strip() in frec["branchtargets"]:
                        o2 = f"{lbl_prefix}{o2.strip()}"
                    else:
                        o2 = _remap_toks(o2)
                    new_ops.append(o2)
                fc["operands"] = new_ops
                if fins["family"] == "ret":
                    fc["opcode"] = "bra"
                    fc["family"] = "branch"
                    fc["operands"] = [exit_lbl]
                f_insns.append(fc)

            f_bt = {
                f"{lbl_prefix}{k}": [f"{lbl_prefix}{t}" for t in v]
                for k, v in frec["branchtargets"].items()
            }

            # Recursively inline nested calls inside callee
            f_insns, f_shared_add, f_bt = _expand(f_insns, [], f_bt, depth + 1, call_stack + (callee,))
            out_shared.extend(f_shared_add)
            out_bt.update(f_bt)

            # If call itself is predicated (`@%p call h`), guard inlined region with inverted branch to exit_lbl
            if ins["pred"]:
                out_insns.append({
                    "idx": 0,
                    "line": ins["line"],
                    "scope_id": ins["scope_id"],
                    "labels": list(ins["labels"]),
                    "label_lines": dict(ins["label_lines"]),
                    "pred": ins["pred"],
                    "pred_neg": not ins["pred_neg"],
                    "opcode": "bra",
                    "family": "branch",
                    "operands": [exit_lbl],
                    "raw": f"@{'!' if not ins['pred_neg'] else ''}{ins['pred']} bra {exit_lbl}",
                    "inlined_from": callee,
                    "synthetic": True,
                })
            elif ins["labels"]:
                if f_insns:
                    f_insns[0]["labels"] = list(ins["labels"]) + list(f_insns[0]["labels"])
                    f_insns[0]["label_lines"].update(ins["label_lines"])

            out_insns.extend(f_insns)
            out_insns.append({
                "idx": 0,
                "line": ins["line"],
                "scope_id": ins["scope_id"],
                "labels": [exit_lbl],
                "label_lines": {exit_lbl: ins["line"]},
                "pred": None,
                "pred_neg": False,
                "opcode": "nop",
                "family": "other",
                "operands": [],
                "raw": f"{exit_lbl}: ; // call return",
                "inlined_from": callee,
                "synthetic": True,
            })

        return out_insns, out_shared, out_bt

    final_insns, final_shared, final_bt = _expand(insns, local_shared, branchtargets, 0, ())
    for idx, ins in enumerate(final_insns):
        ins["idx"] = idx
    for oc in opaque_calls:
        so = oc.pop("site_obj", None)
        oc["idx"] = so["idx"] if isinstance(so, dict) else -1
    return final_insns, final_shared, final_bt, opaque_calls
