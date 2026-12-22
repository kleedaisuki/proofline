"""Extract and interpret observations attached to hardware-evidence records."""

from __future__ import annotations

import re


def _split_hw_clauses(text: str) -> list[str]:
    """Split observed HW evidence string on ';', '\\n', or top-level ',' outside (...) / [...]."""
    out: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([":
            depth += 1
            buf.append(ch)
        elif ch in ")]":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in ";\n" or (ch == "," and depth == 0):
            s = "".join(buf).strip()
            if s:
                out.append(s)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


def _has_positive_hw_defect(cname: str, cst: str, pred: str, obs: str) -> bool:
    obs_l = obs.lower()
    pred_l = pred.lower()
    clauses = _split_hw_clauses(obs_l)
    _unk_toks = r"no|none|n/?a|false|absent|clean|ok|disabled|off|inactive|suppressed|bypassed|skipped|unknown|unavailable|unmeasured|unverified|missing|null|undetermined|pending|tbd|not\s+(?:available|measured|applicable|known|enabled)"
    _unrel_pct_re = re.compile(
        r"\b\d+(?:\.\d+)?\s*%\s*(?:occupancy|sm\s+util\w*|util\w*|active\s+warps?|warp\s+occ\w*|reg\w*\s+usage|smem\s+usage|shared\s+mem\w*\s+usage|compute\s+throughput|memory\s+throughput|throughput|peak|bandwidth|bw|cache\s+hit|l[12]\s+hit)\b"
        r"|\b(?:occupancy|sm\s+util\w*|util\w*|active\s+warps?|warp\s+occ\w*|reg\w*\s+usage|smem\s+usage|compute\s+throughput|memory\s+throughput|throughput|bandwidth|cache\s+hit|l[12]\s+hit)\s*(?:[:=]|at|of)?\s*\d+(?:\.\d+)?\s*%"
    )
    _neg_lead_qual = (
        r"(?:not|non|no|without|absence\s+of|lack\s+of|free\s+of|"
        r"unknown|unavailable|unmeasured|unverified|missing|undetermined)"
        r"(?:\s+(?:any|observed|detected|measured|reported|found|significant|measurable))?"
        r"(?:\s+(?:evidence|signs?|indication|trace|instances?|occurrences?|cases?)\s+of)?"
        r"(?:\s+(?:any|observed|detected|measured|reported|found))?"
    )
    _neg_lead = (
        r"(?:not|non|no|zero|without|absence\s+of|lack\s+of|free\s+of|"
        r"unknown|unavailable|unmeasured|unverified|missing|undetermined|0+(?:\.0+)?\s*%?)"
        r"(?:\s+(?:any|observed|detected|measured|reported|found|significant|measurable))?"
        r"(?:\s+(?:evidence|signs?|indication|trace|instances?|occurrences?|cases?)\s+of)?"
        r"(?:\s+(?:any|observed|detected|measured|reported|found))?"
    )
    if cname == "register_spills":
        rel_clauses = []
        for cl in clauses:
            if not any(k in cl for k in ("spill", "local", "lmem", "stl", "ldl")):
                continue
            # Exclude hardware local-memory capacity/limit specs unless explicit spill/store/load activity is also present
            if (
                re.search(
                    r"\b(?:local(?:\s+mem(?:ory)?)?|lmem)\s+(?:capacity|limit|budget|available|max)\b|\b(?:max|total|available)\s+(?:local\s+mem(?:ory)?|lmem)\b",
                    cl,
                ) is not None
                and re.search(r"\bspill|\bstl\b|\bldl\b|\bst\.local\b|\bld\.local\b|\b(?:local|lmem)\s+(?:stores?|loads?|usage|used|traffic)\b", cl) is None
            ):
                continue
            rel_clauses.append(cl)
        if not rel_clauses:
            return False
        has_pos = False
        _zero_spill_re = re.compile(
            r"\b(?:0+(?:\.0+)?|zero)\s*(?:bytes?\s+|b\s+)?(?:register\s+)?spills?(?:\s+(?:stores?|loads?|bytes?))?\b"
            r"|\b(?:0+(?:\.0+)?|zero)\s+(?:bytes?\s+|b\s+)?(?:local(?:\s+mem(?:ory)?)?|lmem|stl|ldl)(?:\s+(?:stores?|loads?|bytes?))?\b"
            r"|\b(?:spill(?:\s+(?:stores?|loads?|bytes?))?|local(?:\s+mem(?:ory)?)?|lmem|stl|ldl)\s*[:=]\s*(?:0+(?:\.0+)?|zero)(?:\s*(?:bytes?|b))?\b"
        )
        _pos_spill_re = re.compile(
            r"(?<![a-z0-9_.-])(?:[1-9]\d*(?:\.\d+)?|0+\.\d*[1-9]\d*)\s*(?:bytes?\s+|b\s+)?(?:register\s+)?"
            r"(?:spills?(?:\s+(?:stores?|loads?|bytes?))?|local(?:\s+mem(?:ory)?)?(?:\s+(?:stores?|loads?|bytes?))?|lmem(?:\s+(?:stores?|loads?|bytes?))?|stl|ldl)\b"
            r"|\b(?:spill(?:\s+(?:stores?|loads?|bytes?))?|local(?:\s+mem(?:ory)?)?(?:\s+(?:stores?|loads?|bytes?))?|lmem(?:\s+(?:stores?|loads?|bytes?))?|stl|ldl)"
            r"\s*[:=]\s*(?:[1-9]\d*(?:\.\d+)?|0+\.\d*[1-9]\d*)(?![a-z0-9_.-])"
        )
        for cl in rel_clauses:
            if re.search(
                rf"\b{_neg_lead_qual}\s+(?:register\s+)?(?:spills?|local)|\bspill-free\b|\brefuted\b"
                r"|\b(?:not|never)\s+(?:detected|observed|present|found|seen|reported)\b"
                rf"|\b(?:spill(?:\s+(?:stores?|loads?|bytes?))?|local(?:\s+mem(?:ory)?)?|lmem|stl|ldl)\s*[:=]\s*(?:{_unk_toks})\b"
                rf"|\b(?:register\s+)?(?:spills?|local(?:\s+mem(?:ory)?)?|lmem|stl|ldl)\s+(?:(?:is|are|was|were)\s+)?(?:{_unk_toks})\b",
                cl,
            ) is not None:
                continue
            if _zero_spill_re.search(cl) is not None:
                cl_rem = _zero_spill_re.sub(" ", cl)
                if _pos_spill_re.search(cl_rem) is not None:
                    has_pos = True
                    break
                continue
            cl_num = re.sub(
                r"\b(?:max\s+|total\s+|available\s+)?(?:(?:local\s+)?(?:mem(?:ory)?\s+)?|lmem\s+)(?:capacity|limit|budget|available)(?:\s*(?:[:=]|is|of|at|equals?))?\s*\d+(?:\.\d+)?\s*(?:[kmgt]?i?b|bytes?)?\b"
                r"|\b\d+(?:\.\d+)?\s*(?:[kmgt]?i?b|bytes?)\s+(?:of\s+)?(?:max\s+|total\s+|available\s+)?(?:local\s+mem(?:ory)?|lmem)\s*(?:capacity|limit|budget|available)?\b",
                "",
                cl,
            )
            nums = [float(m.group(1)) for m in re.finditer(r"(?<![a-z0-9_.-])(\d+(?:\.\d+)?)(?![a-z0-9_.-])(?!\s*-?bit\b)", cl_num)]
            if nums:
                if any(v > 0.0 for v in nums):
                    has_pos = True
                    break
            elif re.search(rf"\b(?:{_unk_toks})\b|\?", cl_num) is None:
                has_pos = True
                break
        if not has_pos:
            return False
        if cst in ("WARN", "CONFIRMED"):
            return True
        if cst == "REFUTED":
            return any(tok in pred_l for tok in ("0 register", "0 spill", "0 local", "zero", "no spill", "no register spill", "spill-free", "without spill"))
        return False
    if cname == "smem_bank_conflicts":
        explicit_kws = (
            "conflict",
            "replay",
            "contention",
            "collision",
            "bank_conflict",
            "bank stall",
        )
        # Split by ';' / '\n' statements first; require explicit bank-conflict/replay keywords so
        # ordinary shared-memory load/store telemetry ("ld=128, st=4, coverage=complete") is never mistaken for conflicts.
        stmts = [s.strip() for s in re.split(r"[;\n]+", obs_l) if s.strip()]
        explicit_stmts: list[str] = []
        for st in stmts:
            st_no_topo = re.sub(
                r"\b\d+\s*-?\s*banks?\b(?!\s*(?:conflicts?|replays?|contention|collisions?|stalls?))",
                "",
                st,
            )
            if any(k in st_no_topo for k in explicit_kws):
                explicit_stmts.append(st_no_topo)
        if not explicit_stmts:
            return False
        _bc_noun = r"(?:smem\s+)?(?:bank(?:[\s_-]+)?)?(?:conflicts?|replays?|contention|collisions?|stalls?)"
        _bc_qual_neg_re = re.compile(
            rf"\b{_neg_lead_qual}\s+{_bc_noun}\b|\bno\s+bank\b|\b{_bc_noun}[\s-]+free\b|\brefuted\b"
            r"|\b(?:not|never)\s+(?:detected|observed|present|found|seen|reported|measured|collected|available|recorded|supported|applicable)\b"
            rf"|\b{_bc_noun}\s*[:=]\s*(?:{_unk_toks})\b"
            rf"|\b{_bc_noun}\s+(?:(?:is|are|was|were)\s+)?(?:{_unk_toks})\b"
        )
        _bc_zero_re = re.compile(
            rf"\b(?:0+(?:\.0+)?|zero)\s*(?:(?:load|store|ld|st)\s+)?{_bc_noun}\b"
            rf"|\b(?:(?:load|store|ld|st)\s+)?{_bc_noun}\s*[:=]\s*(?:0+(?:\.0+)?|zero)\b"
        )
        _bc_pos_re = re.compile(
            rf"(?<![a-z0-9_.-])(?:[1-9]\d*(?:\.\d+)?|0+\.\d*[1-9]\d*)\s*(?:(?:load|store|ld|st)\s+)?{_bc_noun}\b"
            rf"|\b(?:(?:load|store|ld|st)\s+)?{_bc_noun}\s*[:=]\s*(?:[1-9]\d*(?:\.\d+)?|0+\.\d*[1-9]\d*)(?![a-z0-9_.-])"
            r"|\b(?:ld|st)\s*[:=]\s*(?:[1-9]\d*(?:\.\d+)?|0+\.\d*[1-9]\d*)(?![a-z0-9_.-])"
        )
        _bc_explicit_neg_re = re.compile(f"{_bc_qual_neg_re.pattern}|{_bc_zero_re.pattern}")
        has_pos = False
        rel_clauses = []
        for st in explicit_stmts:
            sub_cls = _split_hw_clauses(st)
            if not sub_cls:
                sub_cls = [st]
            stmt_explicitly_negated = any(
                any(k in sc for k in explicit_kws) and _bc_explicit_neg_re.search(sc) is not None
                for sc in sub_cls
            )
            for sc in sub_cls:
                if stmt_explicitly_negated and not any(k in sc for k in explicit_kws):
                    # Ignore trailing load/store/coverage metadata (e.g. "no bank conflicts, ld=128, coverage=100")
                    continue
                rel_clauses.append(sc)
        for cl in rel_clauses:
            cl_clean = re.sub(r"\b(?:coverage|static_sass_smem_ops)\s*[:=]\s*[a-z0-9_.+-]+%?", "", cl).strip()
            had_ldst_unk = re.search(rf"\b(?:ld|st)\s*[:=]\s*(?:{_unk_toks})\b", cl_clean) is not None
            cl_clean = re.sub(rf"\b(?:ld|st)\s*[:=]\s*(?:{_unk_toks})\b", "", cl_clean).strip()
            if not cl_clean or _bc_qual_neg_re.search(cl_clean) is not None:
                continue
            if _bc_zero_re.search(cl_clean) is not None:
                cl_rem = _bc_zero_re.sub(" ", cl_clean)
                if _bc_pos_re.search(cl_rem) is not None:
                    has_pos = True
                    break
                continue
            nums = [
                float(m.group(1))
                for m in re.finditer(
                    r"(?<![a-z0-9_.-])(\d+(?:\.\d+)?)(?![a-z0-9_.-])(?!\s*-?(?:bit|way)\b)(?!\s*-?banks?\b(?!\s*(?:conflicts?|replays?|contention|collisions?|stalls?)))",
                    cl_clean,
                )
            ]
            if nums:
                if any(v > 0.0 for v in nums):
                    has_pos = True
                    break
            elif (
                (not had_ldst_unk)
                and any(k in cl_clean for k in explicit_kws)
                and re.search(rf"\b(?:{_unk_toks})\b|\?", cl_clean) is None
            ):
                has_pos = True
                break
        if not has_pos:
            return False
        if cst in ("WARN", "CONFIRMED"):
            return True
        if cst == "REFUTED":
            return "conflict-free" in pred_l or "0 " in pred_l or "zero" in pred_l
        return False
    if cname == "ncu_gmem_coalescing":
        coal_pct_kws = (
            "coalesc",
            "uncoalesc",
            "load efficiency",
            "store efficiency",
            "gmem_load_efficiency",
            "sector",
            "bytes_per_sector",
            "bytes per sector",
        )
        coal_defect_kws = ("uncoalesc", "not coalesc", "<75%", "strided", "inefficien")
        bare_pct_re = re.compile(r"^\s*[<>~=]*\s*\d+(?:\.\d+)?\s*%\s*$")
        has_pos_uncoalesced_obs = False
        for cl in clauses:
            if re.search(r"\brefuted\b", cl) is not None:
                continue
            cl_pos = re.sub(
                rf"\b{_neg_lead}\s*-?\s*(?:uncoalesc\w*|strided|inefficien\w*)\b",
                "",
                cl,
            )
            cl_pos = re.sub(
                rf"\b(?:not\s+coalesc\w*|uncoalesc\w*|strided|inefficien\w*)(?:\s+[a-z0-9_-]+){{0,3}}\s*[:=]?\s*(?:0+(?:\.0+)?\s*%|0+(?:\.0+)?\b|(?:{_unk_toks})\b|\?)",
                "",
                cl_pos,
            )
            cl_pos = re.sub(
                r"\b(?:not\s+coalesc\w*|uncoalesc\w*|strided|inefficien\w*)(?:\s+[a-z0-9_-]+){0,4}(?:\s*[:=]\s*|\s+)(?:not|never)\s+(?:detected|observed|present|found|seen|reported|applicable|enabled)\b",
                "",
                cl_pos,
            )
            is_coal_metric_cl = any(k in cl for k in coal_pct_kws) or (bare_pct_re.match(cl) is not None)
            cl_pct = _unrel_pct_re.sub("", cl_pos)
            pct_vals = [float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%", cl_pct)] if is_coal_metric_cl else []
            has_lt75 = re.search(r"<\s*75(?:\.0+)?\s*%", cl_pct) is not None
            has_ge75 = re.search(r">=\s*75(?:\.0+)?\s*%", cl) is not None
            if any(tok in cl for tok in ("well-coalesc", "well coalesc")) and not has_lt75 and not (pct_vals and any(pv < 75.0 for pv in pct_vals)):
                continue
            has_defect_phrase = any(tok in cl_pos for tok in coal_defect_kws) or has_lt75
            if (not has_defect_phrase) and has_ge75:
                continue
            sec_m = re.search(r"(\d+(?:\.\d+)?)\s*sectors/req", cl)
            high_sec = (sec_m is not None and float(sec_m.group(1)) > 32.0) and (not pct_vals)
            if has_defect_phrase or high_sec or (pct_vals and any(pv < 75.0 for pv in pct_vals)):
                has_pos_uncoalesced_obs = True
                break
        if not has_pos_uncoalesced_obs:
            return False
        if cst == "WARN":
            return True
        if cst == "CONFIRMED":
            return any(tok in pred_l for tok in ("uncoalesc", "not coalesc", "<75%", "strided", "inefficien", ">32 sector")) or (re.search(r"<\s*75(?:\.0+)?\s*%", pred_l) is not None)
        if cst == "REFUTED":
            return (
                ("coalesc" in pred_l or ">=75%" in pred_l or re.search(r">=\s*75(?:\.0+)?\s*%", pred_l) is not None)
                and not any(tok in pred_l for tok in ("uncoalesc", "not coalesc", "<75%", "strided", "inefficien"))
                and re.search(r"<\s*75(?:\.0+)?\s*%", pred_l) is None
            )
        return False
    if cname == "sass_gmem_vectorization":
        vec_pct_kws = ("vector", "unvector", "128", "sub-128", "scalar", "ldg", "stg", "ld.global", "st.global")
        vec_defect_kws = ("<50%", "sub-128", "scalar", "unvectoriz", "not vectoriz", "non-vectoriz", "non vectoriz")
        bare_pct_re = re.compile(r"^\s*[<>~=]*\s*\d+(?:\.\d+)?\s*%\s*$")
        has_pos_scalar_obs = False
        for cl in clauses:
            if re.search(r"\brefuted\b", cl) is not None:
                continue
            cl_pos = re.sub(
                rf"\b{_neg_lead}\s*-?\s*(?:scalar|sub-128|unvectoriz\w*)\b",
                "",
                cl,
            )
            cl_pos = re.sub(
                rf"\b(?:scalar|sub-128|unvectoriz\w*|non[- ]?vectoriz\w*|not\s+vectoriz\w*)(?:\s+[a-z0-9_-]+){{0,3}}\s*[:=]?\s*(?:0+(?:\.0+)?\s*%|0+(?:\.0+)?\b|(?:{_unk_toks})\b|\?)",
                "",
                cl_pos,
            )
            cl_pos = re.sub(
                r"\b(?:scalar|sub-128|unvectoriz\w*|non[- ]?vectoriz\w*|not\s+vectoriz\w*)(?:\s+[a-z0-9_-]+){0,4}(?:\s*[:=]\s*|\s+)(?:not|never)\s+(?:detected|observed|present|found|seen|reported|applicable|enabled)\b",
                "",
                cl_pos,
            )
            is_vec_metric_cl = any(k in cl for k in vec_pct_kws) or (bare_pct_re.match(cl) is not None)
            cl_pct = _unrel_pct_re.sub("", cl_pos)
            pct_vals = [float(m.group(1)) for m in re.finditer(r"(\d+(?:\.\d+)?)\s*%", cl_pct)] if is_vec_metric_cl else []
            has_lt50 = re.search(r"<\s*50(?:\.0+)?\s*%", cl_pct) is not None
            has_ge50 = re.search(r">=\s*50(?:\.0+)?\s*%", cl) is not None
            has_neg_vec = re.search(r"\b(?:not|non[- ]?)\s*(?:well\s+|128-bit\s+)?vectoriz\w*", cl_pos) is not None
            has_defect_phrase = any(tok in cl_pos for tok in vec_defect_kws) or has_lt50 or has_neg_vec
            if (
                not has_defect_phrase
                and any(re.search(pat, cl) is not None for pat in (r"well\s+vectoriz", r"128-bit\s+vectoriz"))
                and not (pct_vals and any(pv < 50.0 for pv in pct_vals))
            ):
                continue
            if (not has_defect_phrase) and has_ge50:
                continue
            if has_defect_phrase or (pct_vals and any(pv < 50.0 for pv in pct_vals)):
                has_pos_scalar_obs = True
                break
        if not has_pos_scalar_obs:
            return False
        if cst == "WARN":
            return True
        if cst == "CONFIRMED":
            return any(tok in pred_l for tok in ("<50%", "sub-128", "scalar", "unvectoriz", "not vectoriz", "non-vectoriz", "non vectoriz")) or (re.search(r"<\s*50(?:\.0+)?\s*%", pred_l) is not None)
        if cst == "REFUTED":
            return (
                (">=50%" in pred_l or "vectoriz" in pred_l or "128-bit" in pred_l or re.search(r">=\s*50(?:\.0+)?\s*%", pred_l) is not None)
                and not any(tok in pred_l for tok in ("<50%", "sub-128", "scalar", "unvectoriz", "not vectoriz", "non-vectoriz", "non vectoriz"))
                and re.search(r"<\s*50(?:\.0+)?\s*%", pred_l) is None
            )
        return False
    return False
