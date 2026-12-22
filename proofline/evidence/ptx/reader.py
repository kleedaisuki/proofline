from __future__ import annotations

import os
import re
import struct
from pathlib import Path
from typing import Any


def _check_path_chars(path_str: str) -> None:
    if "\x00" in path_str:
        raise ValueError(f"invalid PTX file path (contains NUL): {path_str!r}")
    # Check Windows-illegal path characters; allow drive colon only at index 1 after ASCII letter.
    for idx, ch in enumerate(path_str):
        if ch in '<>"|?*':
            raise ValueError(f"invalid PTX file path (illegal character {ch!r}): {path_str!r}")
        if ch == ":" and not (idx == 1 and path_str[0].isascii() and path_str[0].isalpha()):
            raise ValueError(f"invalid PTX file path (illegal colon): {path_str!r}")


def is_ptx_file_path(ptx_source: str | Path) -> bool:
    """Return True iff `ptx_source` denotes a `.ptx` filesystem path rather than raw PTX source text."""
    if isinstance(ptx_source, Path):
        return True
    if not isinstance(ptx_source, str):
        return False
    stripped = ptx_source.strip()
    if not stripped or "\n" in stripped or "\r" in stripped or "\x00" in stripped:
        return False
    if not stripped.casefold().endswith(".ptx"):
        return False
    # Check existing filesystem path BEFORE syntax heuristics so legal filenames like `safe;copy.ptx` work! (#72 #9)
    try:
        if os.path.isfile(stripped):
            return True
    except OSError:
        pass
    # Raw PTX code on a single line (e.g. `.visible .entry k() { ret; } // from foo.ptx`) is NEVER a file path!
    if any(tok in stripped for tok in ("{", "}", ";", "//", "/*")):
        return False
    if stripped.startswith((".version", ".target", ".entry", ".visible", ".func", ".address_size")):
        return False
    return True


def _read_ptx_source(ptx_source: str | Path) -> tuple[str, str | None]:
    """Unified strict PTX reader. Returns `(ptx_text, source_path_or_none)`."""
    if isinstance(ptx_source, Path):
        p_str = str(ptx_source)
        _check_path_chars(p_str)
        if not ptx_source.is_file():
            raise ValueError(f"PTX file not found: {p_str!r}")
        try:
            text = ptx_source.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"cannot read PTX file {p_str!r}: {exc}") from exc
        if "\x00" in text:
            raise ValueError(f"PTX file {p_str!r} contains NUL bytes")
        return text, p_str

    if not isinstance(ptx_source, str):
        raise ValueError(f"ptx_source must be a str or Path, got {type(ptx_source).__name__}")
    if "\x00" in ptx_source:
        raise ValueError("ptx_source must not contain NUL bytes")

    if is_ptx_file_path(ptx_source):
        stripped = ptx_source.strip()
        _check_path_chars(stripped)
        p = Path(stripped)
        if not p.is_file():
            raise ValueError(f"PTX file not found: {stripped!r}")
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"cannot read PTX file {stripped!r}: {exc}") from exc
        if "\x00" in text:
            raise ValueError(f"PTX file {stripped!r} contains NUL bytes")
        return text, stripped

    return ptx_source, None


_PTX_DIRECTIVE_RE = re.compile(r"^\s*\.(version|target|address_size)\s+([^\r\n;]+)", re.MULTILINE)
_PTX_IDENT_RE = re.compile(r"^[%$A-Za-z_][%$A-Za-z0-9_]*$")
_PTX_LABEL_RE = re.compile(r"([%$A-Za-z_][%$A-Za-z0-9_]*)\s*:\s*")
_PTX_PRED_RE = re.compile(r"^@(!?)([%$A-Za-z_][%$A-Za-z0-9_]*)\s+")
_PTX_QUAL_TOKENS = frozenset({
    ".param", ".ptr", ".align", ".global", ".shared", ".local", ".const", ".generic",
    ".extern", ".visible", ".weak", ".reg", ".sreg", ".tex", ".surf", ".sampler",
    ".v2", ".v4", ".v8", ".b8", ".b16", ".b32", ".b64", ".b128",
    ".u8", ".u16", ".u32", ".u64", ".s8", ".s16", ".s32", ".s64",
    ".f16", ".f16x2", ".f32", ".f64", ".bf16", ".bf16x2", ".pred",
})
_PTX_TYPE_BYTES: dict[str, int] = {
    "b8": 1, "u8": 1, "s8": 1, "pred": 1,
    "b16": 2, "u16": 2, "s16": 2, "f16": 2, "bf16": 2,
    "b32": 4, "u32": 4, "s32": 4, "f32": 4, "f16x2": 4, "bf16x2": 4,
    "b64": 8, "u64": 8, "s64": 8, "f64": 8,
    "b128": 16,
}
_LINE_DIRECTIVES = frozenset({".loc", ".file", ".section", ".dwarf", ".pragma"})


def _strip_ptx_comments_keep_lines(src: str) -> tuple[str, list[dict[str, Any]]]:
    """String-aware PTX comment stripper preserving line numbers and token separation."""
    out: list[str] = []
    errors: list[dict[str, Any]] = []
    n = len(src)
    i = 0
    line = 1
    while i < n:
        ch = src[i]
        if ch == '"':
            start_ln = line
            out.append(ch)
            i += 1
            closed = False
            while i < n:
                c2 = src[i]
                out.append(c2)
                if c2 == "\n":
                    line += 1
                if c2 == "\\" and i + 1 < n:
                    i += 1
                    out.append(src[i])
                    if src[i] == "\n":
                        line += 1
                    i += 1
                    continue
                i += 1
                if c2 == '"':
                    closed = True
                    break
            if not closed:
                errors.append({
                    "code": "PTX-PARSE-UNTERMINATED-STRING",
                    "kernel": "<module>",
                    "line": start_ln,
                    "message": "Unterminated string literal in PTX source.",
                })
            continue

        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            out.append(" ")
            continue

        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            start_ln = line
            i += 2
            closed = False
            saw_nl = False
            while i < n:
                if src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    i += 2
                    closed = True
                    break
                if src[i] == "\n":
                    out.append("\n")
                    line += 1
                    saw_nl = True
                i += 1
            if not saw_nl:
                out.append(" ")
            if not closed:
                errors.append({
                    "code": "PTX-PARSE-UNTERMINATED-COMMENT",
                    "kernel": "<module>",
                    "line": start_ln,
                    "message": "Unterminated block comment '/*' in PTX source.",
                })
            continue

        out.append(ch)
        if ch == "\n":
            line += 1
        i += 1
    return "".join(out), errors


def _decode_ptx_float_literal(tok: str) -> float | None:
    """Decode PTX float literal (`0fXXXXXXXX`, `0dXXXXXXXXXXXXXXXX`, or decimal float)."""
    s = tok.strip()
    if not s:
        return None
    if re.fullmatch(r"0[fF][0-9a-fA-F]{8}", s):
        raw = bytes.fromhex(s[2:])
        return float(struct.unpack(">f", raw)[0])
    if re.fullmatch(r"0[dD][0-9a-fA-F]{16}", s):
        raw = bytes.fromhex(s[2:])
        return float(struct.unpack(">d", raw)[0])
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+", s):
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _decode_ptx_int_literal(tok: str) -> int | None:
    s = tok.strip()
    if not s:
        return None
    if re.fullmatch(r"[+-]?0[xX][0-9a-fA-F]+[uU]?", s):
        try:
            return int(s.rstrip("uU"), 16)
        except ValueError:
            return None
    if re.fullmatch(r"[+-]?\d+[uU]?", s):
        try:
            return int(s.rstrip("uU"), 10)
        except ValueError:
            return None
    return None


def _split_top_level_commas_strict(text: str) -> tuple[list[str], bool, bool]:
    """Split operand list on top-level commas; returns `(parts, delimiters_balanced, has_empty_operand)`."""
    parts: list[str] = []
    buf: list[str] = []
    stack: list[str] = []
    match_close = {"(": ")", "[": "]", "{": "}"}
    in_str = False
    balanced = True
    has_empty = False
    saw_comma = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                i += 1
                buf.append(text[i])
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            buf.append(ch)
        elif ch in "([{":
            stack.append(match_close[ch])
            buf.append(ch)
        elif ch in ")]}":
            if stack and stack[-1] == ch:
                stack.pop()
            else:
                balanced = False
            buf.append(ch)
        elif ch == "," and not stack:
            saw_comma = True
            item = "".join(buf).strip()
            if not item:
                has_empty = True
            else:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
        i += 1
    if stack or in_str:
        balanced = False
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    elif saw_comma:
        has_empty = True
    return parts, balanced, has_empty


def _split_top_level_commas(text: str) -> tuple[list[str], bool]:
    parts, balanced, _ = _split_top_level_commas_strict(text)
    return parts, balanced


def _parse_param_list(param_str: str) -> list[dict[str, Any]]:
    """Parse PTX `.entry`/`.func` parameter list without confusing `.ptr`/space qualifiers for names."""
    params: list[dict[str, Any]] = []
    parts, _ = _split_top_level_commas(param_str)
    for raw in parts:
        toks = raw.split()
        if not toks:
            continue
        ptype = "u64"
        ptr_space: str | None = None
        align: int | None = None
        name: str | None = None
        idx = 0
        while idx < len(toks):
            t = toks[idx]
            tl = t.lower()
            if tl == ".align" and idx + 1 < len(toks):
                align = _decode_ptx_int_literal(toks[idx + 1])
                idx += 2
                continue
            if tl in (".global", ".shared", ".local", ".const", ".generic"):
                ptr_space = tl.lstrip(".")
                idx += 1
                continue
            if tl in _PTX_QUAL_TOKENS:
                base = tl.lstrip(".")
                if base in _PTX_TYPE_BYTES:
                    ptype = base
                idx += 1
                continue
            if tl.startswith("."):
                # Unknown dot-qualifier (e.g. .param::entry)
                idx += 1
                continue
            # Identifier (possibly array declarator like `arr[4]`)
            cand = t.split("[", 1)[0].strip()
            if cand:
                name = cand
            idx += 1
        if name:
            params.append({
                "name": name,
                "type": ptype,
                "ptr_space": ptr_space,
                "align": align,
            })
    return params


def _parse_shared_decl(stmt: str, line: int, *, scope_id: int = 0) -> list[dict[str, Any]]:
    """Parse `.shared` / `.extern .shared` / `.visible .shared` declaration(s) into structured records."""
    s = stmt.strip().rstrip(";").strip()
    if not s:
        return []
    toks = s.split()
    has_shared = any(t.lower() == ".shared" or t.lower().startswith(".shared::") for t in toks)
    if not has_shared:
        return []
    is_extern = any(t.lower() == ".extern" for t in toks)
    align = 1
    elem_type = "b8"
    vec_mult = 1
    decl_start_idx = 0
    idx = 0
    while idx < len(toks):
        t = toks[idx]
        tl = t.lower()
        if tl == ".align" and idx + 1 < len(toks):
            av = _decode_ptx_int_literal(toks[idx + 1])
            if av is not None and av > 0:
                align = av
            idx += 2
            decl_start_idx = idx
            continue
        if tl in (".v2", ".v4", ".v8"):
            vec_mult = int(tl[2:])
            idx += 1
            decl_start_idx = idx
            continue
        if tl.startswith("."):
            base = tl.lstrip(".")
            if base in _PTX_TYPE_BYTES:
                elem_type = base
            idx += 1
            decl_start_idx = idx
            continue
        break

    rest = " ".join(toks[decl_start_idx:]).strip()
    if not rest:
        return []
    elem_sz = _PTX_TYPE_BYTES.get(elem_type, 1) * vec_mult
    items, _ = _split_top_level_commas(rest)
    decls: list[dict[str, Any]] = []
    for item in items:
        # Strip optional `= { ... }` initializer
        lhs = item.split("=", 1)[0].strip()
        m = re.match(r"^([%$A-Za-z_][%$A-Za-z0-9_]*)\s*(?:\[\s*([^\]]*)\s*\])?", lhs)
        if not m:
            continue
        name = m.group(1)
        arr_txt = m.group(2)
        if arr_txt is None:
            count: int | None = 1
            size_bytes: int | None = elem_sz
        elif arr_txt.strip() == "":
            # Dynamic / unsized extern shared array: preserve unknown extent!
            count = None
            size_bytes = None
        else:
            cv = _decode_ptx_int_literal(arr_txt.strip())
            count = cv if (cv is not None and cv >= 0) else None
            size_bytes = (count * elem_sz) if count is not None else None
        decls.append({
            "name": name,
            "type": elem_type,
            "align": align,
            "count": count,
            "elem_bytes": elem_sz,
            "size_bytes": size_bytes,
            "is_extern": is_extern,
            "scope_id": scope_id,
            "line": line,
        })
    return decls


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    return pos


def _line_at(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _find_balanced_delim(text: str, start: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching `close_ch` for `text[start] == open_ch`, or -1 if unterminated."""
    n = len(text)
    depth = 0
    in_str = False
    i = start
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _parse_launch_dims_from_directives(
    dir_text: str,
) -> tuple[int | None, tuple[int, int, int] | None, int | None, tuple[int, int, int] | None]:
    """Return `(maxntid_total, launch_dims, reqntid_total, req_dims)` distinguishing exact `.reqntid` from `.maxntid`."""
    m_req = re.search(r"\.reqntid\s+(\d+)(?:\s*,\s*(\d+)(?:\s*,\s*(\d+))?)?", dir_text)
    m_max = re.search(r"\.maxntid\s+(\d+)(?:\s*,\s*(\d+)(?:\s*,\s*(\d+))?)?", dir_text)
    req_total: int | None = None
    req_dims: tuple[int, int, int] | None = None
    if m_req:
        rx = max(1, int(m_req.group(1)))
        ry = max(1, int(m_req.group(2))) if m_req.group(2) else 1
        rz = max(1, int(m_req.group(3))) if m_req.group(3) else 1
        req_total = rx * ry * rz
        req_dims = (rx, ry, rz)
    max_total: int | None = None
    max_dims: tuple[int, int, int] | None = None
    if m_max:
        mx = max(1, int(m_max.group(1)))
        my = max(1, int(m_max.group(2))) if m_max.group(2) else 1
        mz = max(1, int(m_max.group(3))) if m_max.group(3) else 1
        max_total = mx * my * mz
        max_dims = (mx, my, mz)
    eff_total = req_total if req_total is not None else max_total
    eff_dims = req_dims if req_dims is not None else max_dims
    return eff_total, eff_dims, req_total, req_dims


def _scan_module_toplevel(cleaned: str) -> dict[str, Any]:
    """Brace-balanced top-level PTX module scanner extracting `.entry`, `.func`, and module `.shared`."""
    n = len(cleaned)
    i = 0
    version: str | None = None
    target: str | None = None
    address_size: int | None = None
    shared_globals: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    functions: list[dict[str, Any]] = []
    parse_errors: list[dict[str, Any]] = []

    def _read_word(pos: int) -> tuple[str, int]:
        j = pos
        while j < n and (cleaned[j].isalnum() or cleaned[j] in "._%$"):
            j += 1
        return cleaned[pos:j], j

    while i < n:
        i = _skip_ws(cleaned, i)
        if i >= n:
            break
        stmt_start = i
        stmt_line = _line_at(cleaned, stmt_start)

        # Skip stray semicolons
        if cleaned[i] == ";":
            i += 1
            continue

        # Unexpected stray closing brace at top-level
        if cleaned[i] == "}":
            parse_errors.append({
                "code": "PTX-PARSE-UNMATCHED-BRACE",
                "kernel": "<module>",
                "line": stmt_line,
                "message": "Unexpected '}' at top level.",
            })
            i += 1
            continue

        # Scan leading linkage qualifiers (.visible, .weak, .extern)
        linkages: list[str] = []
        scan_pos = i
        while True:
            scan_pos = _skip_ws(cleaned, scan_pos)
            w, next_pos = _read_word(scan_pos)
            if w.lower() in (".visible", ".weak", ".extern"):
                linkages.append(w.lower())
                scan_pos = next_pos
                continue
            break

        kw, kw_end = _read_word(scan_pos)
        kw_low = kw.lower()

        if kw_low in (".entry", ".func"):
            is_entry = kw_low == ".entry"
            cur = _skip_ws(cleaned, kw_end)
            ret_params_str = ""
            # Optional return parameter tuple for `.func (.param .b32 r) name (...)`
            if not is_entry and cur < n and cleaned[cur] == "(":
                rp_end = _find_balanced_delim(cleaned, cur, "(", ")")
                if rp_end < 0:
                    parse_errors.append({
                        "code": "PTX-PARSE-UNTERMINATED-HEADER",
                        "kernel": "<anonymous_func>",
                        "line": stmt_line,
                        "message": "Unterminated return parameter list in .func declaration.",
                    })
                    break
                ret_params_str = cleaned[cur + 1 : rp_end]
                cur = _skip_ws(cleaned, rp_end + 1)

            name, cur = _read_word(cur)
            if not name or name.startswith("."):
                parse_errors.append({
                    "code": "PTX-PARSE-BAD-HEADER",
                    "kernel": "<unknown>",
                    "line": stmt_line,
                    "message": f"Expected identifier after {kw} at line {stmt_line}.",
                })
                # Advance to next semicolon or brace to recover
                while cur < n and cleaned[cur] not in ";{":
                    cur += 1
                i = cur + 1
                continue

            cur = _skip_ws(cleaned, cur)
            param_str = ""
            if cur < n and cleaned[cur] == "(":
                p_end = _find_balanced_delim(cleaned, cur, "(", ")")
                if p_end < 0:
                    parse_errors.append({
                        "code": "PTX-PARSE-UNTERMINATED-HEADER",
                        "kernel": name,
                        "line": stmt_line,
                        "message": f"Unterminated parameter list for {kw} '{name}'.",
                    })
                    break
                param_str = cleaned[cur + 1 : p_end]
                cur = p_end + 1

            # Collect optional multi-line performance directives (.maxntid, .reqntid, .maxnreg, etc.) until `{` or `;`
            # Reject a new `.entry` / `.func` encountered before `{` so incomplete headers never swallow the next kernel! (#61 #7)
            dir_start = cur
            in_str = False
            found_term = ""
            aborted_at_next_def: int | None = None
            while cur < n:
                ch = cleaned[cur]
                if in_str:
                    if ch == "\\" and cur + 1 < n:
                        cur += 2
                        continue
                    if ch == '"':
                        in_str = False
                    cur += 1
                    continue
                if ch == '"':
                    in_str = True
                    cur += 1
                    continue
                if ch == ".":
                    w_ahead, _ = _read_word(cur)
                    if w_ahead.lower() in (".entry", ".func", ".visible", ".weak", ".extern"):
                        aborted_at_next_def = cur
                        break
                if ch == "{":
                    found_term = "{"
                    break
                if ch == ";":
                    found_term = ";"
                    break
                cur += 1

            dir_text = cleaned[dir_start:cur].strip()
            if aborted_at_next_def is not None:
                parse_errors.append({
                    "code": "PTX-PARSE-UNTERMINATED",
                    "kernel": name,
                    "line": stmt_line,
                    "message": f"Incomplete {kw} '{name}' header before next top-level definition (missing '{{' or ';').",
                })
                i = aborted_at_next_def
                continue

            if found_term == ";":
                # Forward declaration without body (e.g. `.extern .func foo(...);`)
                if not is_entry:
                    functions.append({
                        "name": name,
                        "line": stmt_line,
                        "params": _parse_param_list(param_str),
                        "ret_params": _parse_param_list(ret_params_str),
                        "body": None,
                        "body_start_line": stmt_line,
                        "is_declaration": True,
                        "linkages": linkages,
                    })
                i = cur + 1
                continue

            if found_term != "{":
                parse_errors.append({
                    "code": "PTX-PARSE-UNTERMINATED",
                    "kernel": name,
                    "line": stmt_line,
                    "message": f"Unterminated {kw} '{name}' header (missing '{{').",
                })
                break

            body_end = _find_balanced_delim(cleaned, cur, "{", "}")
            if body_end < 0:
                parse_errors.append({
                    "code": "PTX-PARSE-UNTERMINATED",
                    "kernel": name,
                    "line": stmt_line,
                    "message": f"Unterminated {kw} '{name}' body (missing closing '}}').",
                })
                break

            body_text = cleaned[cur + 1 : body_end]
            body_start_line = _line_at(cleaned, cur + 1)
            maxntid_val, launch_dims_val, reqntid_val, req_dims_val = _parse_launch_dims_from_directives(dir_text)
            rec = {
                "name": name,
                "line": stmt_line,
                "params": _parse_param_list(param_str),
                "ret_params": _parse_param_list(ret_params_str) if not is_entry else [],
                "maxntid": maxntid_val,
                "launch_dims": launch_dims_val,
                "reqntid": reqntid_val,
                "req_dims": req_dims_val,
                "directives": dir_text,
                "body": body_text,
                "body_start_line": body_start_line,
                "is_declaration": False,
                "linkages": linkages,
            }
            if is_entry:
                entries.append(rec)
            else:
                functions.append(rec)
            i = body_end + 1
            continue

        # Token-bounded module header directives (`.version X.Y`, `.target sm_XX[, opt]`, `.address_size N`):
        # NEVER swallow subsequent single-line `.entry` definitions! (#64 #12)
        if kw_low in (".version", ".target", ".address_size"):
            cur = _skip_ws(cleaned, kw_end)
            tok, cur = _read_word(cur)
            if kw_low == ".version" and tok:
                version = tok
            elif kw_low == ".target" and tok:
                target = tok
                # Consume optional comma-separated target options (e.g. `, texmode_independent`)
                while True:
                    c2 = _skip_ws(cleaned, cur)
                    if c2 < n and cleaned[c2] == ",":
                        c2 = _skip_ws(cleaned, c2 + 1)
                        _, cur = _read_word(c2)
                    else:
                        break
            elif kw_low == ".address_size" and tok:
                av = _decode_ptx_int_literal(tok)
                if av is not None:
                    address_size = av
            c_semi = _skip_ws(cleaned, cur)
            if c_semi < n and cleaned[c_semi] == ";":
                cur = c_semi + 1
            i = cur
            continue

        # Token-bounded `.file <idx> "<filename>" [, <ts>, <sz>] [;]` directive:
        # NEVER consume to `\n` so `.file 1 "a;b.cu" .entry bad()` parses `bad` cleanly! (#73 #8)
        if kw_low == ".file":
            cur = _skip_ws(cleaned, kw_end)
            _, cur = _read_word(cur)  # file index
            cur = _skip_ws(cleaned, cur)
            if cur < n and cleaned[cur] == '"':
                cur += 1
                while cur < n:
                    if cleaned[cur] == "\\" and cur + 1 < n:
                        cur += 2
                        continue
                    if cleaned[cur] == '"':
                        cur += 1
                        break
                    cur += 1
            while True:
                c2 = _skip_ws(cleaned, cur)
                if c2 < n and cleaned[c2] == ",":
                    c2 = _skip_ws(cleaned, c2 + 1)
                    if c2 < n and cleaned[c2] == '"':
                        c2 += 1
                        while c2 < n:
                            if cleaned[c2] == "\\" and c2 + 1 < n:
                                c2 += 2
                                continue
                            if cleaned[c2] == '"':
                                c2 += 1
                                break
                            c2 += 1
                        cur = c2
                    else:
                        _, cur = _read_word(c2)
                else:
                    break
            c_semi = _skip_ws(cleaned, cur)
            if c_semi < n and cleaned[c_semi] == ";":
                cur = c_semi + 1
            i = cur
            continue

        # Quote-aware directives (`.loc`, `.section`, `.pragma`): stop before any top-level `.entry`/`.func`!
        if kw_low in (".loc", ".section", ".pragma"):
            # A section is a named block, not a line directive. LLVM NVPTX
            # emits its opening brace on a fresh line (PTX ISA §11.6.2).
            cur = _skip_ws(cleaned, kw_end) if kw_low == ".section" else kw_end
            in_str = False
            while cur < n:
                ch = cleaned[cur]
                if in_str:
                    if ch == "\\" and cur + 1 < n:
                        cur += 2
                        continue
                    if ch == '"':
                        in_str = False
                    cur += 1
                    continue
                if ch == '"':
                    in_str = True
                    cur += 1
                    continue
                if kw_low == ".section" and ch == "{":
                    sec_end = _find_balanced_delim(cleaned, cur, "{", "}")
                    if sec_end < 0:
                        parse_errors.append({
                            "code": "PTX-PARSE-UNTERMINATED",
                            "kernel": "<module>",
                            "line": stmt_line,
                            "message": "Unterminated .section block (missing '}').",
                        })
                        cur = n
                    else:
                        cur = sec_end + 1
                    break
                if ch == ".":
                    w_ahead, _ = _read_word(cur)
                    if w_ahead.lower() in (".entry", ".func", ".visible", ".weak", ".extern"):
                        break
                if ch == "\n":
                    if kw_low == ".section":
                        opening: int = _skip_ws(cleaned, cur + 1)
                        if opening < n and cleaned[opening] == "{":
                            cur = opening
                            continue
                    cur += 1
                    break
                if ch == ";":
                    cur += 1
                    break
                cur += 1
            i = cur
            continue

        # Orphan top-level `{...}` block without an owning `.entry`/`.func`/`.section` must fail closed! (#73 #8)
        if cleaned[stmt_start] == "{":
            b_end = _find_balanced_delim(cleaned, stmt_start, "{", "}")
            parse_errors.append({
                "code": "PTX-PARSE-ORPHAN-BODY",
                "kernel": "<module>",
                "line": stmt_line,
                "message": "Unclaimed top-level '{...}' body without owning .entry/.func header.",
            })
            if b_end < 0:
                break
            i = b_end + 1
            continue

        # General module-level statement (terminated by `;` or initializer `{...}`, e.g. `.shared`, `.global`, `.const`)
        cur = stmt_start
        in_str = False
        brace_depth = 0
        orphan_handled = False
        while cur < n:
            ch = cleaned[cur]
            if in_str:
                if ch == "\\" and cur + 1 < n:
                    cur += 2
                    continue
                if ch == '"':
                    in_str = False
                cur += 1
                continue
            if ch == '"':
                in_str = True
            elif ch == "." and brace_depth == 0 and cur > stmt_start:
                w_ahead, _ = _read_word(cur)
                if w_ahead.lower() in (".entry", ".func", ".visible", ".weak", ".extern"):
                    break
            elif ch == "{":
                if brace_depth == 0 and "=" not in cleaned[stmt_start:cur]:
                    b_end = _find_balanced_delim(cleaned, cur, "{", "}")
                    parse_errors.append({
                        "code": "PTX-PARSE-ORPHAN-BODY",
                        "kernel": "<module>",
                        "line": _line_at(cleaned, cur),
                        "message": "Unclaimed top-level '{...}' body not preceded by variable initializer '='.",
                    })
                    cur = (b_end + 1) if b_end >= 0 else n
                    orphan_handled = True
                    break
                brace_depth += 1
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)
            elif ch == ";" and brace_depth == 0:
                cur += 1
                break
            cur += 1
        if not orphan_handled:
            raw_stmt = cleaned[stmt_start:cur].strip()
            if ".shared" in raw_stmt.lower():
                shared_globals.extend(_parse_shared_decl(raw_stmt, stmt_line, scope_id=0))
        i = cur

    return {
        "version": version,
        "target": target,
        "address_size": address_size,
        "shared_globals": shared_globals,
        "entries": entries,
        "functions": functions,
        "parse_errors": parse_errors,
    }
