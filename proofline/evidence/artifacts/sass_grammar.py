"""SASS instruction and operand grammar shared by disassembly readers."""

from __future__ import annotations

import re

_SASS_FUNC_HDR_RE = re.compile(
    r"^\s*(?:Function\s*:\s*(.*?)\s*$|//[-=]+\s*\.text\.([^\s]+?)(?:\s+[-=]+|[-=]{3,})?\s*$|\.section\s+\.text\.([^\s,]+)(?:\s*,[^\r\n]*)?\s*$)"
)
# Strictly match genuine cuobjdump/nvdisasm architecture header lines with full-line anchors (including multi-arch `.headerflags @"..."`)
_SASS_ARCH_RE = re.compile(
    r"^\s*(?:\.?headerflags\s*(?::|@?\s*\")[^\r\n]*?EF_CUDA_SM(\d+[a-z]?)(?![A-Za-z0-9_])[^\r\n]*$|(?:arch|code)\s*=\s*(sm_\d+[a-z]?)\s*$|code\s+for\s+(sm_\d+[a-z]?)\s*$)",
    re.IGNORECASE,
)
_SASS_HEADERFLAGS_SM_RE = re.compile(r"EF_CUDA_SM(\d+[a-z]?)(?![A-Za-z0-9_])", re.IGNORECASE)
_SASS_ADDR_PREFIX_RE = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s*")
_SASS_INST_RE = re.compile(r"^\s*(?:@!?U?P[T0-7]\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Za-z0-9_]+)*)(?:\s+(.*)|)$")
# Capture full dotted modifier chain on R/UR so `.reuse.64` is ALWAYS detected for 64-bit pair bounds
_SASS_REG_RE = re.compile(r"(?<![A-Za-z0-9_.])R(\d{1,4})((?:\.[A-Za-z0-9_]+)*)\b")
_SASS_UREG_RE = re.compile(r"(?<![A-Za-z0-9_.])UR(\d{1,4})((?:\.[A-Za-z0-9_]+)*)\b")
_SASS_REG_TOKEN_PAT = r"(?<![A-Za-z0-9_.])(?:R\d{1,4}|RZ|UR\d{1,4}|URZ|P[0-7T]|UP[0-7T]|SR_\w+)\b"
_SASS_REG_OR_IMM_RE = re.compile(
    rf"(?:{_SASS_REG_TOKEN_PAT}|(?<![A-Za-z0-9_.])c\[0x[0-9a-fA-F]+\]|\b0x[0-9a-fA-F]+\b)"
)
_SASS_SYNTAX_EVIDENCE_RE = re.compile(
    rf"(?:{_SASS_REG_TOKEN_PAT}|(?<![A-Za-z0-9_.])c\[0x[0-9a-fA-F]+\]|\b0x[0-9a-fA-F]+\b|(?<![A-Za-z0-9_.])desc\[)"
)
_SASS_REG_DST_RE = re.compile(r"^[+-]?(?:!)?(?:R\d{1,4}|RZ|UR\d{1,4}|URZ|P[0-7T]|UP[0-7T])(?:\.[A-Za-z0-9_]+)*$")
_SASS_DATA_REG_RE = re.compile(r"^(?:R\d{1,4}|RZ|UR\d{1,4}|URZ)$")
_SASS_THREAD_DATA_REG_RE = re.compile(r"^(?:R\d{1,4}|RZ)$")
_SASS_UNIFORM_DATA_REG_RE = re.compile(r"^(?:UR\d{1,4}|URZ)$")
_SASS_STORE_REG_RE = re.compile(r"^(?:R\d{1,4}|RZ|UR\d{1,4}|URZ)(?:\.reuse)?$")
_SASS_THREAD_STORE_REG_RE = re.compile(r"^(?:R\d{1,4}|RZ)(?:\.reuse)?$")
_SASS_PRED_REG_RE = re.compile(r"^(?:!)?U?P[0-7T]\b")
_SASS_PRED_FULL_RE = re.compile(r"^(?:!)?U?P[0-7T]$")
_SASS_PLAIN_REG_OR_IMM_TOK_RE = re.compile(
    r"^(?:[+-]?(?:~|!)?(?:\|(?:R\d{1,4}|RZ|UR\d{1,4}|URZ)(?:\.[A-Za-z0-9_]+)*\||(?:R\d{1,4}|RZ|UR\d{1,4}|URZ|P[0-7T]|UP[0-7T]|SR_\w+|SB\d+|B\d+|BAR\d+)(?:\.[A-Za-z0-9_]+)*)|"
    r"[+-]?0x[0-9a-fA-F]+|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:INF|QNAN|SNAN|NAN)|"
    r"`\([^\s)]+\)|`[A-Za-z0-9_.@$+-]+|\.L[A-Za-z0-9_.$]+|\{\s*(?:\d+(?:\s*,\s*\d+)*)?\s*\}|0x[0-9a-fA-F]+)$"
)
_SASS_VALID_INDEX_SCALES = frozenset({1, 2, 4, 8, 16})
_SASS_ADDR_TERM_PAT = r"(?:R\d{1,4}(?:\.(?:64|U32|S32|X(?:1|2|4|8|16)|reuse))*|RZ(?:\.reuse)?|UR\d{1,4}(?:\.(?:64|U32|S32|X(?:1|2|4|8|16)|reuse))*|URZ(?:\.reuse)?|0x[0-9a-fA-F]+|\d+)"
_SASS_ADDR_INNER_RE = re.compile(rf"^[+-]?{_SASS_ADDR_TERM_PAT}(?:\s*[+-]\s*{_SASS_ADDR_TERM_PAT})*$")
_SASS_CONST_ADDR_RE = re.compile(r"^c\[0x[0-9a-fA-F]+\]\[([^\[\]]+)\]$")
_SASS_DESC_PREFIX_PAT = (
    rf"^desc\[(?:UR\d{{1,4}}|R\d{{1,4}}|URZ|RZ|c\[0x[0-9a-fA-F]+\]\[[+-]?{_SASS_ADDR_TERM_PAT}(?:\s*[+-]\s*{_SASS_ADDR_TERM_PAT})*\])"
    r"(?:\.(?:64|U32|S32|reuse))*\]"
)
_SASS_BARE_TMA_DESC_RE = re.compile(rf"{_SASS_DESC_PREFIX_PAT}$")
_SASS_DESC_MEM_ADDR_RE = re.compile(rf"{_SASS_DESC_PREFIX_PAT}\[([^\[\]]+)\]$")
_SASS_ZERO_OP_ROOTS = frozenset({"EXIT", "RET", "NOP", "YIELD", "KILL", "BPT", "MEMBAR", "ERRBAR", "CGAERRBAR"})
_SASS_OPT_ZERO_OP_ROOTS = frozenset(
    {"BAR", "BSYNC", "WARPSYNC", "DEPBAR", "LDGDEPBAR", "FENCE", "SYNCS", "LDSYNC", "ARRIVES", "WAIT", "UTCBAR", "WARPGROUP"}
)
_SASS_MEM_LOAD_ROOTS = frozenset({"LDG", "LDS", "LDL", "LDSM", "LD", "LDC", "LDCU", "ULDC", "LDSU", "LDMATRIX"})
_SASS_MEM_STORE_ROOTS = frozenset({"STG", "STS", "STL", "STSM", "ST", "STASYNC", "STMATRIX"})
_SASS_MEM_ASYNC_ROOTS = frozenset({"LDGSTS", "STGSTS"})
_SASS_MEM_ATOMIC_ROOTS = frozenset({"ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDS", "REDAS"})
_SASS_TMA_DATA_ROOTS = frozenset({"UTMALDG", "UTMASTG", "UTMACP"})

_KNOWN_SASS_ROOTS = frozenset(
    {
        "LDG", "STG", "LDL", "STL", "LDS", "STS", "LDSU", "LDSM", "STSM", "LDMATRIX", "STMATRIX",
        "LDGSTS", "STGSTS", "STASYNC", "LDC", "LDCU", "ULDC", "LD", "ST",
        "UTMALDG", "UTMASTG", "UTMACP", "UTMACCTL", "UTMAPF", "UTCOMMA", "UTCQMMA", "UTCIMMA", "UTCMMA", "UTCHMMA", "UTCSHIFT", "UTCBAR",
        "HMMA", "HGMMA", "IGMMA", "IMMA", "DMMA", "BMMA", "QMMA", "QGMMA", "GMMA", "WGMMA", "OMMA",
        "FFMA", "FFMA32I", "FADD", "FADD32I", "FMUL", "FMUL32I", "FSETP", "FSET", "FSEL", "FMNMX", "FCMP", "FCHK",
        "F2F", "F2FP", "F2I", "F2IP", "I2F", "I2FP", "I2I", "I2IP", "FRND", "HSET", "HSETP",
        "HFMA2", "HFMA2_MMA", "HADD2", "HMUL2", "HSETP2", "HSET2", "HMNMX2", "DFMA", "DADD", "DMUL", "DSETP", "DMNMX",
        "IMAD", "IMAD32I", "IADD", "IADD3", "IADD32I", "IMUL", "ISETP", "ISET", "IMNMX", "ICMP", "IABS", "IDP", "IDP4A", "ISCADD",
        "LEA", "LOP", "LOP3", "LOP32I", "SHF", "SHL", "SHR", "SHFL", "PRMT", "MOV", "MOV32I", "MOVM", "SEL", "CS2R", "S2R", "B2R",
        "MUFU", "BAR", "BSYNC", "BSSY", "WARPSYNC", "DEPBAR", "LDGDEPBAR", "MEMBAR", "ERRBAR", "CGAERRBAR", "FENCE", "SYNCS", "LDSYNC", "ARRIVES", "WAIT",
        "BRA", "BRX", "EXIT", "RET", "CALL", "CAL", "JMP", "JMX", "BREAK", "KILL", "NOP", "YIELD", "NANOSLEEP",
        "ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDS", "REDAS", "REDUX", "CREDUCE", "VOTE", "VOTEU", "ELECT", "MATCH",
        "PLOP3", "UPLOP3", "P2R", "R2P", "R2UR", "S2UR", "BFE", "BFI", "FLO", "POPC", "BREV", "SGXT", "CCTL", "CCTLL", "CCTLT",
        "UIADD3", "UIMAD", "UMOV", "USEL", "ULEA", "ULOP3", "USHF", "UP2UR", "UR2UP", "UISET", "UISETP", "UFLO",
        "UPOPC", "UBREV", "UBFE", "UBFI", "USGX", "UICMP", "UIABS", "UMNMX", "UFADD", "UFMUL", "UFFMA",
        "TEX", "TLD", "TLD4", "TXD", "TXQ", "SULD", "SUST", "SUATOM", "VIADD", "VABSDIFF", "VSHL", "VSHR", "VMAD", "VMNMX",
        "BMOV", "BPT", "SETCTAID", "SETMAXREG", "SETLMEMBASE", "GETLMEMBASE", "AL2P", "IPA", "OUT", "ISBERD", "WARPGROUP", "QSPC",
    }
)
_MMA_ROOTS = frozenset({"HMMA", "HGMMA", "IGMMA", "IMMA", "DMMA", "BMMA", "QMMA", "QGMMA", "GMMA", "WGMMA", "OMMA", "UTCOMMA", "UTCQMMA", "UTCIMMA", "UTCMMA", "UTCHMMA"})
_WARP_MMA_ROOTS = frozenset({"HMMA", "IMMA", "DMMA", "BMMA", "QMMA", "OMMA"})
_ASYNC_DESC_MMA_ROOTS = _MMA_ROOTS - _WARP_MMA_ROOTS
_TMA_CTRL_ROOTS = frozenset({"UTMACCTL", "UTMAPF", "UTCBAR"})
_KNOWN_DEFAULT_32B_MODS = frozenset(
    {
        "E", "SYS", "CTA", "GPU", "CONSTANT", "STRONG", "WEAK", "RELAXED",
        "EF", "LU", "CV", "CI", "CS", "CA", "CG", "ZC", "PRIVATE", "NA", "NOINC",
        "U", "L1NOALLOCATE", "LTC32B", "LTC64B", "LTC128B", "LTC256B", "BYPASS", "ZFILL", "NOL1",
    }
)


_SASS_LTC_SIZE_MODS = frozenset({"LTC32B", "LTC64B", "LTC128B", "LTC256B"})
_SASS_CACHE_POLICY_MODS = frozenset({"EF", "LU", "CV", "CI", "CS", "CA", "CG", "NA", "BYPASS", "NOL1"})


def _sass_vec_width_bytes(opcode: str) -> tuple[int | None, str]:
    """Return `(bytes_or_none, width_kind)` scanning ALL modifiers and flagging conflicting widths, ordering, scopes, cache policies, or cache-line hints cleanly as `'conflict'` vs harmless `'unknown'`."""
    parts = opcode.split(".")
    widths_found: list[int] = []
    mem_orders = 0
    scopes = 0
    ltc_sizes = 0
    cache_pols = 0
    unknown_mod = False
    for tok in parts[1:]:
        if tok in ("256", "B256"):
            widths_found.append(32)
        elif tok in ("128", "B128"):
            widths_found.append(16)
        elif tok in ("64", "B64"):
            widths_found.append(8)
        elif tok in ("U16", "S16", "16", "B16"):
            widths_found.append(2)
        elif tok in ("U8", "S8", "8", "B8"):
            widths_found.append(1)
        elif tok in ("32", "B32", "U32", "S32"):
            widths_found.append(4)
        elif tok in ("STRONG", "WEAK", "RELAXED"):
            mem_orders += 1
        elif tok in ("CTA", "CLUSTER", "GPU", "SYS"):
            scopes += 1
        elif tok in _SASS_LTC_SIZE_MODS:
            ltc_sizes += 1
        elif tok in _SASS_CACHE_POLICY_MODS:
            cache_pols += 1
        elif tok not in _KNOWN_DEFAULT_32B_MODS:
            unknown_mod = True
    if (
        len(widths_found) > 1
        or mem_orders > 1
        or scopes > 1
        or ltc_sizes > 1
        or cache_pols > 1
        or len(parts[1:]) != len(set(parts[1:]))
    ):
        return None, "conflict"
    if len(widths_found) == 1:
        return (None, "unknown") if unknown_mod else (widths_found[0], "explicit")
    if unknown_mod:
        return None, "unknown"
    return 4, "default_32b"


def _sass_ldgsts_width_bytes(opcode: str) -> tuple[int | None, str]:
    """Parse `LDGSTS` per-thread transfer width (4, 8, or 16 bytes; distinguishes conflict vs unknown modifier; kills R9 P1-12, R15 P1-08, R16 P0-06 & R17 P0-04!)."""
    parts = opcode.split(".")
    widths_found: list[int] = []
    mem_orders = 0
    scopes = 0
    ltc_sizes = 0
    cache_pols = 0
    unknown_mod = False
    for tok in parts[1:]:
        if tok in ("128", "B128"):
            widths_found.append(16)
        elif tok in ("64", "B64"):
            widths_found.append(8)
        elif tok in ("32", "B32"):
            widths_found.append(4)
        elif tok in ("STRONG", "WEAK", "RELAXED"):
            mem_orders += 1
        elif tok in ("CTA", "CLUSTER", "GPU", "SYS"):
            scopes += 1
        elif tok in _SASS_LTC_SIZE_MODS:
            ltc_sizes += 1
        elif tok in _SASS_CACHE_POLICY_MODS:
            cache_pols += 1
        elif tok not in _KNOWN_DEFAULT_32B_MODS:
            unknown_mod = True
    if (
        len(widths_found) > 1
        or mem_orders > 1
        or scopes > 1
        or ltc_sizes > 1
        or cache_pols > 1
        or len(parts[1:]) != len(set(parts[1:]))
    ):
        return None, "conflict"
    if unknown_mod:
        return None, "unknown_mod"
    if len(widths_found) == 1:
        return widths_found[0], "explicit"
    return 4, "default_32b"


def _sass_declared_width_bytes_for_bounds(opcode: str) -> int | None:
    """Extract max declared numeric width (bytes) for register-span bounds checking even with unknown modifiers."""
    widths: list[int] = []
    for tok in opcode.split(".")[1:]:
        if tok in ("256", "B256"):
            widths.append(32)
        elif tok in ("128", "B128"):
            widths.append(16)
        elif tok in ("64", "B64"):
            widths.append(8)
        elif tok in ("32", "B32", "U32", "S32"):
            widths.append(4)
    return max(widths) if widths else None


_SASS_TMA_ALLOWED_MODS = frozenset(
    {
        "1D", "2D", "3D", "4D", "5D",
        "E", "MULTICAST", "CLUSTER", "CTA", "GPU", "SYS", "STRONG", "RELAXED", "WEAK",
        "IM2COL", "IM2COL_W", "IM2COL_W_128", "IM2COL_C", "GATHER4", "SCATTER4",
        "TENSOR", "SHARED", "GLOBAL", "SYNC", "ASYNC", "TMA", "NOINC", "DESC",
        "G2S", "S2G", "S2S", "L1", "L2", "EF", "LU", "CV", "CI", "CS", "CA", "CG", "NA",
        "EVICT_FIRST", "EVICT_LAST", "EVICT_NORMAL", "EVICT_UNCHANGED",
        "L2_64B", "L2_128B", "L2_256B", "LTC32B", "LTC64B", "LTC128B", "LTC256B",
        "ZERO_FILL", "ZFILL", "RED", "ADD", "MIN", "MAX", "INC", "DEC", "AND", "OR", "XOR",
        "U32", "S32", "U64", "S64", "F16", "BF16", "F32", "F64", "B32", "B64", "B128", "32", "64", "128",
    }
)
_SASS_MIN_OP_COUNTS: dict[str, int] = {
    "MOV": 2, "MOV32I": 2, "UMOV": 2, "BMOV": 2, "MOVM": 2,
    "S2R": 2, "CS2R": 2, "S2UR": 2, "R2UR": 2, "P2R": 2, "R2P": 2, "UP2UR": 2, "UR2UP": 2,
    "MUFU": 2, "IABS": 2, "UIABS": 2, "POPC": 2, "UPOPC": 2, "BREV": 2, "UBREV": 2,
    "FLO": 2, "UFLO": 2, "SGXT": 2, "USGX": 2, "AL2P": 2, "IPA": 2,
    "F2F": 2, "F2FP": 2, "F2I": 2, "F2IP": 2, "I2F": 2, "I2FP": 2, "I2I": 2, "I2IP": 2, "FRND": 2,
    "FADD": 3, "FADD32I": 3, "FMUL": 3, "FMUL32I": 3, "FFMA": 3, "FFMA32I": 3,
    "HADD2": 3, "HMUL2": 3, "HFMA2": 3, "HFMA2_MMA": 3, "DADD": 3, "DMUL": 3, "DFMA": 3,
    "IADD": 3, "IADD3": 3, "IADD32I": 3, "IMUL": 3, "IMAD": 3, "IMAD32I": 3,
    "UIADD3": 3, "UIMAD": 3, "UFADD": 3, "UFMUL": 3, "UFFMA": 3,
    "SHL": 3, "SHR": 3, "SHF": 3, "USHF": 3, "LEA": 3, "ULEA": 3,
    "LOP": 3, "LOP3": 3, "LOP32I": 3, "ULOP3": 3, "SEL": 3, "USEL": 3, "FSEL": 3,
    "FMNMX": 3, "IMNMX": 3, "UMNMX": 3, "HMNMX2": 3, "DMNMX": 3,
    "FSETP": 3, "FSET": 3, "ISETP": 3, "ISET": 3, "DSETP": 3, "HSETP": 3, "HSET": 3,
    "HSETP2": 3, "HSET2": 3, "UISET": 3, "UISETP": 3, "PLOP3": 3, "UPLOP3": 3,
    "PRMT": 3, "BFE": 3, "BFI": 3, "UBFE": 3, "UBFI": 3, "ISCADD": 3, "IDP": 3, "IDP4A": 3, "SHFL": 3,
    "HMMA": 3, "HGMMA": 3, "IGMMA": 3, "IMMA": 3, "DMMA": 3, "BMMA": 3,
    "QMMA": 3, "QGMMA": 3, "GMMA": 3, "WGMMA": 3, "OMMA": 3,
    "UTCOMMA": 3, "UTCQMMA": 3, "UTCIMMA": 3, "UTCMMA": 3, "UTCHMMA": 3,
}


def _sass_ldsm_reg_multiplicity(opcode: str) -> int:
    """Return register count per thread for `LDSM`/`STSM`/`LDMATRIX`/`STMATRIX`; rejects duplicate, conflicting, or unknown numeric multiplicities."""
    parts = opcode.split(".")
    found: list[int] = []
    seen_m_shape = False
    for tok in parts[1:]:
        if tok.startswith("M") and len(tok) >= 2 and tok[1].isdigit():
            seen_m_shape = True
            continue
        if tok == "X4" or (tok == "4" and seen_m_shape):
            found.append(4)
        elif tok == "X2" or (tok == "2" and seen_m_shape):
            found.append(2)
        elif tok == "X1" or (tok == "1" and seen_m_shape):
            found.append(1)
        elif re.fullmatch(r"X\d+", tok) or (tok.isdigit() and (seen_m_shape or tok != "16")):
            return -1
    if len(found) > 1:
        return -1
    return found[0] if found else 1


def _brackets_balanced_and_nonempty(text: str) -> bool:
    depth = 0
    cur_inner_len = 0
    for ch in text:
        if ch == "[":
            if depth == 0:
                cur_inner_len = 0
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth < 0:
                return False
            if depth == 0 and cur_inner_len == 0:
                return False
        elif depth > 0 and not ch.isspace():
            cur_inner_len += 1
    return depth == 0


def _split_sass_operands(operands: str) -> list[str]:
    """Split comma-separated SASS operands respecting `[...]` and `{...}` delimiters; PRESERVES empty segments for strict rejection."""
    if not operands.strip():
        return []
    out: list[str] = []
    buf: list[str] = []
    sq_depth = 0
    brace_depth = 0
    for ch in operands:
        if ch == "[":
            sq_depth += 1
        elif ch == "]":
            sq_depth = max(0, sq_depth - 1)
        elif ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        elif ch == "," and sq_depth == 0 and brace_depth == 0:
            out.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    out.append("".join(buf).strip())
    return out


def _strip_sass_multiline_comments(text: str) -> tuple[list[str], bool]:
    """Stateful multiline `/* ... */` comment stripper preserving `/*hexaddr*/` prefixes and reporting unclosed block comments at EOF."""
    out_lines: list[str] = []
    in_block_comment = False
    for raw_line in text.splitlines():
        if in_block_comment:
            end_idx = raw_line.find("*/")
            if end_idx < 0:
                out_lines.append("")
                continue
            in_block_comment = False
            rest = raw_line[end_idx + 2 :]
        else:
            rest = raw_line
        # Preserve leading `/*0000*/` hex address prefix before stripping remaining block comments
        prefix = ""
        if not in_block_comment:
            m_addr = _SASS_ADDR_PREFIX_RE.match(rest)
            if m_addr:
                prefix = m_addr.group(0)
                rest = rest[m_addr.end() :]
        # Strip inline/opening `/* ... */` comments on `rest`, ignoring `/*` inside `//` line comments
        buf: list[str] = [prefix]
        i = 0
        n = len(rest)
        while i < n:
            if not in_block_comment and rest[i : i + 2] == "//":
                # Keep `//--- .text.foo` headers intact; strip other `//` comments later in `_iter_sass_statements`
                buf.append(rest[i:])
                break
            if not in_block_comment and rest[i : i + 2] == "/*":
                close_i = rest.find("*/", i + 2)
                if close_i < 0:
                    in_block_comment = True
                    break
                i = close_i + 2
                buf.append(" ")
                continue
            buf.append(rest[i])
            i += 1
        out_lines.append("".join(buf))
    return out_lines, in_block_comment


def _sass_valid_register_indices(root: str, opcode: str, op_list: list[str]) -> bool:
    """Reject out-of-range physical registers (`R>=255`, `UR>=63`, or overflowing vector/64-bit register spans)."""
    is_matrix_mem = root in ("LDSM", "STSM", "LDMATRIX", "STMATRIX")
    is_vec_load = root in ("LDG", "LDS", "LDL", "LD", "LDC", "LDCU", "ULDC", "LDSU", "LDSM", "LDMATRIX")
    is_vec_store = root in ("STG", "STS", "STL", "ST", "STASYNC", "STSM", "STMATRIX")
    vec_regs = 1
    if is_matrix_mem:
        vec_regs = _sass_ldsm_reg_multiplicity(opcode)
        if vec_regs < 1:
            return False
    elif is_vec_load or is_vec_store:
        wb_d = _sass_declared_width_bytes_for_bounds(opcode)
        if wb_d is not None and wb_d > 4:
            vec_regs = wb_d // 4
    first_non_bracket_idx = next(
        (idx_o for idx_o, ot in enumerate(op_list) if "[" not in ot and not _SASS_PRED_REG_RE.match(ot.strip())),
        None,
    )
    first_store_data_idx = next((idx_o for idx_o, ot in enumerate(op_list) if idx_o >= 1 and "[" not in ot), None)
    for op_idx, op_tok in enumerate(op_list):
        if re.search(r"(?<![A-Za-z0-9_.])U?R\d{5,}\b", op_tok):
            return False
        is_bracketed = "[" in op_tok
        is_vec_data_op = (not is_bracketed) and (
            (is_vec_load and op_idx == first_non_bracket_idx)
            or (is_vec_store and op_idx == first_store_data_idx)
        )
        for rm in _SASS_REG_RE.finditer(op_tok):
            idx_r = int(rm.group(1))
            has_64 = "64" in (rm.group(2) or "").split(".")
            if idx_r >= 255:
                return False
            if is_vec_data_op and (idx_r + vec_regs - 1) >= 255:
                return False
            if is_bracketed and has_64 and (idx_r + 1) >= 255:
                return False
        for um in _SASS_UREG_RE.finditer(op_tok):
            idx_ur = int(um.group(1))
            has_ur_64 = "64" in (um.group(2) or "").split(".")
            if idx_ur >= 63:
                return False
            if is_vec_data_op and (idx_ur + vec_regs - 1) >= 63:
                return False
            if is_bracketed and has_ur_64 and (idx_ur + 1) >= 63:
                return False
    return True


def _iter_sass_statements(line: str) -> list[tuple[str, bool, bool]]:
    """Split a cuobjdump/nvdisasm line (including dual-issue `{ A ; B ; }`) into `(statement, has_addr_prefix, terminated)`."""
    clean = re.sub(r"//.*$", "", line).strip()
    if not clean:
        return []
    has_addr_prefix = bool(_SASS_ADDR_PREFIX_RE.match(clean))
    clean = _SASS_ADDR_PREFIX_RE.sub("", clean)
    clean = re.sub(r"/\*.*?\*/", "", clean).strip()
    if not clean:
        return []
    if clean.startswith("{"):
        clean = clean[1:].strip()
    if clean.endswith("}"):
        clean = clean[:-1].strip()
    if not clean:
        return []
    if ";" in clean:
        parts = clean.split(";")
        out_s: list[tuple[str, bool, bool]] = []
        first_emitted = False
        for p in parts[:-1]:
            ps = p.strip()
            if ps:
                # ONLY the first statement on a line owns its leading `/*addr*/` prefix
                stmt_has_addr = has_addr_prefix and (not first_emitted)
                first_emitted = True
                out_s.append((ps, stmt_has_addr, True))
        # Trailing text after `;` NEVER inherits the line's leading `/*addr*/` prefix and is strictly UNTERMINATED!
        tail = parts[-1].strip()
        if tail:
            out_s.append((tail, False, False))
        return out_s
    if has_addr_prefix:
        # Address-prefixed line without terminating `;` is truncated/unterminated
        return [(clean, True, False)]
    return []


_SASS_ADDR_MOD_REG_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?:R\d{1,4}|RZ|UR\d{1,4}|URZ)((?:\.[A-Za-z0-9_]+)+)"
)


def _has_valid_addr_modifiers(expr: str) -> bool:
    """Reject mutually exclusive, duplicate, or invalid-scale register address modifiers (`.64.U32`, `.X0`, `.reuse.reuse`)."""
    for m in _SASS_ADDR_MOD_REG_RE.finditer(expr):
        mods = [p for p in m.group(1).split(".") if p]
        if len(set(mods)) != len(mods):
            return False
        if sum(1 for p in mods if p in ("64", "U32", "S32")) > 1:
            return False
        x_mods = [p for p in mods if p.startswith("X") and p[1:].isdigit()]
        if len(x_mods) > 1 or any(int(xm[1:]) not in _SASS_VALID_INDEX_SCALES for xm in x_mods):
            return False
    return True


def _is_valid_bare_tma_desc(op_tok: str) -> bool:
    """Validate standalone bare descriptor token (`desc[UR4]`, `desc[c[0x0][0x160]]`) WITHOUT a memory address bracket."""
    t = op_tok.strip()
    return bool(_SASS_BARE_TMA_DESC_RE.match(t) and _has_valid_addr_modifiers(t))


def _is_valid_desc_mem_addr(op_tok: str) -> bool:
    """Validate descriptor-addressed memory operand REQUIRING non-empty second `[addr]` bracket (`desc[UR4][R2.64]`; kills R12 P0-04, P0-05 & R13 P0-09!)."""
    t = op_tok.strip()
    m = _SASS_DESC_MEM_ADDR_RE.match(t)
    if not m:
        return False
    i2 = m.group(1).strip()
    return bool(i2 and _SASS_ADDR_INNER_RE.match(i2) and _SASS_REG_OR_IMM_RE.search(i2) and _has_valid_addr_modifiers(t))


def _is_valid_tma_desc(op_tok: str) -> bool:
    """Validate Hopper/Blackwell TMA descriptor syntax (either bare `desc[UR4]` or descriptor-addressed `desc[UR4][R2.64]`)."""
    return _is_valid_bare_tma_desc(op_tok) or _is_valid_desc_mem_addr(op_tok)


def _has_valid_const_addr(op_tok: str) -> bool:
    t = op_tok.strip()
    mc = _SASS_CONST_ADDR_RE.match(t)
    if not mc:
        return False
    inner_c = mc.group(1).strip()
    return bool(inner_c and _SASS_ADDR_INNER_RE.match(inner_c) and _has_valid_addr_modifiers(inner_c))


def _has_valid_mem_bracket_addr(op_tok: str) -> bool:
    """Validate non-constant GMEM/SMEM/LMEM bracketed address `[...]` (`.64`/`.U32`/`.S32` belong inside `[...]` and are mutually exclusive; kills R10 P0-08, R11 P2-03 & R13 P0-09!)."""
    t = op_tok.strip()
    if "[" not in t or "]" not in t or t.startswith(("c[", "desc[")):
        return False
    m = re.match(r"^\[([^\[\]]+)\](?:\.reuse)?$", t)
    if not m:
        return False
    inner = m.group(1).strip()
    return bool(inner and _SASS_ADDR_INNER_RE.match(inner) and _SASS_REG_OR_IMM_RE.search(inner) and _has_valid_addr_modifiers(inner))


_SASS_ZERO_OP_ALLOWED_MODS: dict[str, frozenset[str]] = {
    "EXIT": frozenset({"KEEPREFCOUNT"}),
    "NOP": frozenset(),
    "YIELD": frozenset(),
    "KILL": frozenset(),
    "ERRBAR": frozenset(),
    "CGAERRBAR": frozenset(),
    "BPT": frozenset({"DRAIN", "PAUSE", "TRAP", "INT"}),
    "RET": frozenset({"REL", "ABS", "NODEC"}),
    "MEMBAR": frozenset({"CTA", "GL", "SYS", "GPU", "SC", "ACQ", "REL", "STRONG", "MMIO", "VC", "ALL", "CONSTANT"}),
}


def _is_valid_generic_sass_op(tok: str) -> bool:
    t = tok.strip()
    if not t:
        return False
    if _has_valid_mem_bracket_addr(t) or _has_valid_const_addr(t) or _is_valid_tma_desc(t):
        return True
    if _SASS_PLAIN_REG_OR_IMM_TOK_RE.match(t):
        return True
    return False


def _is_plausible_sass_operands(root: str, opcode: str, operands: str, has_addr_prefix: bool) -> bool:
    """Validate balanced brackets, non-empty operands, physical register bounds, and address-space-aware memory/TMA operand syntax."""
    ops = operands.strip()
    if "[" in ops or "]" in ops:
        if not _brackets_balanced_and_nonempty(ops):
            return False

    # Validate empty comma segments & physical register bounds BEFORE zero-op early return (kills `MEMBAR R9999,;`)
    op_list = _split_sass_operands(ops) if ops else []
    if any(o == "" for o in op_list):
        return False
    if op_list and not _sass_valid_register_indices(root, opcode, op_list):
        return False

    if root in _SASS_ZERO_OP_ROOTS:
        # Validate opcode modifiers on zero-op roots so `EXIT.NOT_A_REAL_MODIFIER;` / `NOP.GARBAGE;` fail closed
        z_mods = opcode.split(".")[1:]
        allowed_z = _SASS_ZERO_OP_ALLOWED_MODS.get(root, frozenset())
        if any(zm not in allowed_z for zm in z_mods):
            return False
        if not ops:
            return True
        if root in ("EXIT", "NOP", "YIELD", "KILL"):
            return False
        # Require EVERY operand on optional-arg zero-op roots (e.g. MEMBAR) to match SASS operand grammar
        return bool(_SASS_SYNTAX_EVIDENCE_RE.search(ops) and all(_is_valid_generic_sass_op(o) for o in op_list))

    # Verdict-bearing memory loads strictly enforce address-space & thread-vs-uniform register separation:
    # Constant loads (`LDC`/`LDCU`/`ULDC`) accept `c[bank][offset]`; GMEM/SMEM/LMEM loads REJECT `c[...][...]` and bare `desc[UR4]`!
    if root in _SASS_MEM_LOAD_ROOTS:
        if _sass_vec_width_bytes(opcode)[1] == "conflict":
            return False
        if len(op_list) < 2:
            return False
        idx = 0
        if _SASS_PRED_FULL_RE.match(op_list[0]):
            idx = 1
        if idx + 1 >= len(op_list):
            return False
        if root in ("ULDC", "LDCU", "LDSU"):
            if not _SASS_UNIFORM_DATA_REG_RE.match(op_list[idx]):
                return False
        else:
            if not _SASS_THREAD_DATA_REG_RE.match(op_list[idx]):
                return False
        addr_op = op_list[idx + 1]
        primary_is_desc = False
        if root in ("LDC", "LDCU", "ULDC"):
            if not _has_valid_const_addr(addr_op):
                return False
        else:
            if _has_valid_mem_bracket_addr(addr_op):
                primary_is_desc = False
            elif root == "LDG" and _is_valid_desc_mem_addr(addr_op):
                primary_is_desc = True
            else:
                return False
        tail_ops = op_list[idx + 2 :]
        # Enforce strict whole-instruction descriptor/address/predicate role uniqueness
        if len(tail_ops) > 2:
            return False
        n_tail_pred = 0
        n_tail_desc = 0
        for tail_op in tail_ops:
            if _SASS_PRED_FULL_RE.match(tail_op):
                n_tail_pred += 1
            elif root == "LDG" and (not primary_is_desc) and _is_valid_bare_tma_desc(tail_op):
                n_tail_desc += 1
            else:
                return False
        if n_tail_pred > 1 or n_tail_desc > 1:
            return False
        return True
    if root in _SASS_MEM_STORE_ROOTS:
        if _sass_vec_width_bytes(opcode)[1] == "conflict":
            return False
        if len(op_list) < 2:
            return False
        st_primary_is_desc = False
        if _has_valid_mem_bracket_addr(op_list[0]):
            st_primary_is_desc = False
        elif root in ("STG", "STASYNC") and _is_valid_desc_mem_addr(op_list[0]):
            st_primary_is_desc = True
        else:
            return False
        if not _SASS_THREAD_STORE_REG_RE.match(op_list[1]):
            return False
        tail_st = op_list[2:]
        if len(tail_st) > 2:
            return False
        n_st_pred = 0
        n_st_desc = 0
        for tail_op in tail_st:
            if _SASS_PRED_FULL_RE.match(tail_op):
                n_st_pred += 1
            elif root in ("STG", "STASYNC") and (not st_primary_is_desc) and _is_valid_bare_tma_desc(tail_op):
                n_st_desc += 1
            else:
                return False
        if n_st_pred > 1 or n_st_desc > 1:
            return False
        return True
    if root in _SASS_MEM_ASYNC_ROOTS:
        # Reject conflicting or unknown LDGSTS/STGSTS modifiers before certifying async loads
        _wb_ls: int | None = None
        if root in ("LDGSTS", "STGSTS"):
            _wb_ls, _wk_ls = _sass_ldgsts_width_bytes(opcode)
            if _wk_ls in ("conflict", "unknown_mod"):
                return False
        # LDGSTS/STGSTS: 2..4 operands: SMEM `[...]`, GMEM `[...]` or descriptor-addressed `desc[...][...]` (NEVER bare `desc[UR4]`!; kills R12 P0-04!)
        if len(op_list) < 2 or len(op_list) > 4:
            return False
        if not _has_valid_mem_bracket_addr(op_list[0]):
            return False
        if not (_has_valid_mem_bracket_addr(op_list[1]) or _is_valid_desc_mem_addr(op_list[1])):
            return False
        n_async_pred = 0
        n_async_size = 0
        for tail_op in op_list[2:]:
            if _SASS_PRED_FULL_RE.match(tail_op):
                n_async_pred += 1
            elif _SASS_STORE_REG_RE.match(tail_op):
                n_async_size += 1
            elif re.match(r"^(?:0x[0-9a-fA-F]+|\d+)$", tail_op):
                if len(tail_op) > 6:
                    return False
                sz_imm = int(tail_op, 16) if tail_op.lower().startswith("0x") else int(tail_op)
                if _wb_ls is not None and (sz_imm < 0 or sz_imm > _wb_ls):
                    return False
                n_async_size += 1
            else:
                return False
        if n_async_pred > 1 or n_async_size > 1:
            return False
        return True
    if root in _SASS_MEM_ATOMIC_ROOTS:
        if len(op_list) < 2:
            return False
        allow_desc_at = root in ("ATOMG", "REDG")
        return any(_has_valid_mem_bracket_addr(o) or (allow_desc_at and _is_valid_desc_mem_addr(o)) for o in op_list) and all(
            _has_valid_mem_bracket_addr(o)
            or (allow_desc_at and _is_valid_desc_mem_addr(o))
            or _has_valid_const_addr(o)
            or _is_valid_tma_desc(o)
            or bool(_SASS_PLAIN_REG_OR_IMM_TOK_RE.match(o))
            for o in op_list
        )
    if root in _SASS_TMA_DATA_ROOTS:
        # Validate TMA opcode modifiers against allowlist and reject conflicting dimension/direction/eviction/prefetch tags
        tma_mods = opcode.split(".")[1:]
        if any(m not in _SASS_TMA_ALLOWED_MODS for m in tma_mods):
            return False
        if len(set(tma_mods)) != len(tma_mods):
            return False
        if sum(1 for m in tma_mods if m in ("1D", "2D", "3D", "4D", "5D")) > 1:
            return False
        dir_mods = [m for m in tma_mods if m in ("G2S", "S2G", "S2S")]
        if len(dir_mods) > 1:
            return False
        if root == "UTMALDG" and any(m in ("S2G", "S2S") for m in dir_mods):
            return False
        if root == "UTMASTG" and any(m in ("G2S", "S2S") for m in dir_mods):
            return False
        if sum(1 for m in tma_mods if m in ("EVICT_FIRST", "EVICT_LAST", "EVICT_NORMAL", "EVICT_UNCHANGED")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("L2_64B", "L2_128B", "L2_256B")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("LTC32B", "LTC64B", "LTC128B", "LTC256B")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("SYNC", "ASYNC")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("U32", "S32", "U64", "S64", "F16", "BF16", "F32", "F64", "B32", "B64", "B128", "32", "64", "128")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("EF", "LU", "CV", "CI", "CS", "CA", "CG", "NA", "EVICT_FIRST", "EVICT_LAST", "EVICT_NORMAL", "EVICT_UNCHANGED")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("CTA", "CLUSTER", "GPU", "SYS")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("STRONG", "RELAXED", "WEAK")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("L1", "L2")) > 1:
            return False
        if sum(1 for m in tma_mods if m in ("ADD", "MIN", "MAX", "INC", "DEC", "AND", "OR", "XOR")) > 1:
            return False
        if len(op_list) < 2 or len(op_list) > 6:
            return False
        # Enforce strict positional TMA operand signatures (reject arbitrary predicates like `P0, P1, P2, P3, desc[...], [...]`; kills R9 P1-13!)
        n_preds = sum(1 for o in op_list if _SASS_PRED_FULL_RE.match(o))
        if n_preds > 1:
            return False
        # Optional single predicate may appear only at index 0 (guard) or last index (trailing predicate)
        if n_preds == 1 and not (_SASS_PRED_FULL_RE.match(op_list[0]) or _SASS_PRED_FULL_RE.match(op_list[-1])):
            return False
        core_ops = [o for o in op_list if not _SASS_PRED_FULL_RE.match(o)]
        if len(core_ops) < 2:
            return False
        n_tma_descs = sum(1 for o in core_ops if _is_valid_tma_desc(o))
        n_mem_addrs = sum(1 for o in core_ops if _has_valid_mem_bracket_addr(o))
        if root in ("UTMALDG", "UTMASTG"):
            if not (n_tma_descs == 1 and 1 <= n_mem_addrs <= 2):
                return False
            # First two core operands must establish the `[smem]` / `desc[...]` pair
            c0, c1 = core_ops[0], core_ops[1]
            if not (
                (_has_valid_mem_bracket_addr(c0) and _is_valid_tma_desc(c1))
                or (_is_valid_tma_desc(c0) and _has_valid_mem_bracket_addr(c1))
            ):
                return False
        else:  # UTMACP bulk 1D copy requires (1 desc + 1..2 mem addrs) OR (0 desc + 2..3 non-constant mem addrs)
            if not ((n_tma_descs == 1 and 1 <= n_mem_addrs <= 2) or (n_tma_descs == 0 and 2 <= n_mem_addrs <= 3)):
                return False
            c0, c1 = core_ops[0], core_ops[1]
            if not (
                (_has_valid_mem_bracket_addr(c0) or _is_valid_tma_desc(c0))
                and (_has_valid_mem_bracket_addr(c1) or _is_valid_tma_desc(c1))
            ):
                return False
        return all(
            _has_valid_mem_bracket_addr(o)
            or _is_valid_tma_desc(o)
            or bool(_SASS_STORE_REG_RE.match(o))
            or bool(re.match(r"^(?:0x[0-9a-fA-F]+|\d+)$", o))
            for o in core_ops
        )

    if root in _MMA_ROOTS:
        # Dedicated Tensor Core MMA operand-role & arity grammar separating warp-level HMMA/IMMA/DMMA vs async descriptor WGMMA/GMMA/UTCMMA
        if root in _WARP_MMA_ROOTS:
            is_sparse_mma = "SP" in opcode.split(".")[1:]
            if is_sparse_mma:
                if not (4 <= len(op_list) <= 6):
                    return False
            else:
                if len(op_list) != 4:
                    return False
            # Dest `op_list[0]` must be thread register; A, B, and accumulator C (`op_list[1..3]`) must be thread registers (NEVER hex immediate!)
            if not _SASS_THREAD_DATA_REG_RE.match(op_list[0]):
                return False
            if not all(_SASS_THREAD_STORE_REG_RE.match(o) for o in op_list[1:4]):
                return False
            # Optional sparse metadata register / selector immediate
            return all(
                bool(_SASS_THREAD_STORE_REG_RE.match(o)) or bool(re.match(r"^(?:0x[0-9a-fA-F]+|\d+)$", o))
                for o in op_list[4:]
            )
        # Async / descriptor Tensor Core MMA (`WGMMA`, `GMMA`, `HGMMA`, `UTCMMA`, etc.): strict operand roles & predicate cap
        if not (3 <= len(op_list) <= 6):
            return False
        def _is_async_mma_reg_or_desc(tok: str) -> bool:
            return bool(_SASS_STORE_REG_RE.match(tok) or _is_valid_tma_desc(tok))
        def _is_async_mma_desc_or_ureg(tok: str) -> bool:
            return bool(_is_valid_tma_desc(tok) or _SASS_UNIFORM_DATA_REG_RE.match(tok.split(".", 1)[0]))
        if root.startswith("UTC"):
            # Blackwell TCGen05: dest is tmem address bracket or data reg; inputs require at least one descriptor/UR and at most 1 predicate
            if not (_SASS_DATA_REG_RE.match(op_list[0]) or _has_valid_mem_bracket_addr(op_list[0])):
                return False
            if not any(_is_async_mma_desc_or_ureg(o) for o in op_list[1:]):
                return False
            n_mma_preds = sum(1 for o in op_list[1:] if _SASS_PRED_FULL_RE.match(o))
            if n_mma_preds > 1:
                return False
            return all(
                _is_async_mma_reg_or_desc(o)
                or _has_valid_mem_bracket_addr(o)
                or bool(_SASS_PRED_FULL_RE.match(o))
                or bool(re.match(r"^[+-]?(?:0x[0-9a-fA-F]+|\d+)$", o))
                for o in op_list[1:]
            )
        # Hopper warpgroup MMA (`HGMMA`, `IGMMA`, `QGMMA`, `GMMA`, `WGMMA`): thread reg accumulator + register/descriptor inputs (NO plain `[R0]` brackets!)
        if not _SASS_THREAD_DATA_REG_RE.match(op_list[0]):
            return False
        if not (_is_async_mma_reg_or_desc(op_list[1]) and _is_async_mma_reg_or_desc(op_list[2])):
            return False
        if not any(_is_async_mma_desc_or_ureg(o) for o in op_list[1:]):
            return False
        n_mma_preds = sum(1 for o in op_list[3:] if _SASS_PRED_FULL_RE.match(o))
        if n_mma_preds > 1:
            return False
        return all(
            _is_async_mma_reg_or_desc(o)
            or bool(_SASS_PRED_FULL_RE.match(o))
            or bool(re.match(r"^[+-]?(?:0x[0-9a-fA-F]+|\d+)$", o))
            for o in op_list[3:]
        )

    if not ops:
        return bool(has_addr_prefix and root in _SASS_OPT_ZERO_OP_ROOTS)

    # Require minimum operand arity and valid SASS operand grammar for generic instructions
    min_ops_req = _SASS_MIN_OP_COUNTS.get(root, 1)
    if len(op_list) < min_ops_req:
        return False
    if _SASS_SYNTAX_EVIDENCE_RE.search(ops):
        return all(_is_valid_generic_sass_op(o) for o in op_list)
    if root in ("BRA", "BRX", "CALL", "CAL", "JMP", "JMX", "BSSY", "BAR", "WAIT", "WARPSYNC", "BSYNC", "SYNCS"):
        if re.match(r"^[`]?[A-Za-z0-9_.@$+-]+(?:\s*,\s*[A-Za-z0-9_.@$+-]+)*$", ops):
            return has_addr_prefix or ("," in ops) or ops.startswith((".L", "0x", "`")) or ops.isdigit()
    return False
