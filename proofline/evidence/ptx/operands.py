from __future__ import annotations

import math
import re
import struct
from typing import Any

from proofline.evidence._fp_bounds import _FP_FORMAT_PARAMS
from proofline.evidence.ptx.reader import (
    _PTX_TYPE_BYTES,
    _decode_ptx_float_literal,
    _decode_ptx_int_literal,
)
from proofline.evidence.ptx.witnesses import _signed32

# ---------------------------------------------------------------------------
# Pillar 1 & 4: Per-Instruction Reaching-Def, 11 PTX Sync/Race/Deadlock Checks,
# Backward-Sliced PTX FP DAG, and Candidate Semiring Loop Invariants
# ---------------------------------------------------------------------------

_FP_CLASS_ALL_FINITE = frozenset({"zero", "subnormal", "normal"})
_FP_CLASS_UNKNOWN = frozenset({"zero", "subnormal", "normal", "neg_inf", "pos_inf"})
_TID_ORDER = {"cta_uniform": 0, "warp_uniform": 1, "warp_lane_injective": 2, "lane_injective": 2, "tid_divergent": 3}
_COMMUTATIVE_ATOMIC_OPS = (".add", ".min", ".max", ".and", ".or", ".xor", ".inc", ".dec")


def _classify_float_val(val: float) -> frozenset[str]:
    if math.isnan(val):
        return frozenset({"nan"})
    if math.isinf(val):
        return frozenset({"neg_inf" if val < 0 else "pos_inf"})
    if val == 0.0:
        return frozenset({"zero"})
    if abs(val) < _FP_FORMAT_PARAMS["fp32"]["min_normal"]:
        return frozenset({"subnormal"})
    return frozenset({"normal"})


def _access_width_bytes(opcode: str) -> int:
    op = opcode.lower()
    vec = 1
    if ".v4" in op:
        vec = 4
    elif ".v2" in op:
        vec = 2
    elif ".v8" in op:
        vec = 8
    for tok in reversed(op.split(".")):
        if tok in _PTX_TYPE_BYTES:
            return _PTX_TYPE_BYTES[tok] * vec
    return 4 * vec


def _extract_reg_tokens(expr: str, known_shared: set[str]) -> list[str]:
    """Extract PTX register tokens from an operand (scalar, tuple `{...}`, or address `[...]`)."""
    regs: list[str] = []
    # Match `%name` or bare declared identifiers (skipping hex/decimal numbers and shared symbols)
    for m in re.finditer(r"(?<![A-Za-z0-9_.])([%$A-Za-z_][%$A-Za-z0-9_]*)", expr):
        tok = m.group(1)
        if tok in known_shared or tok == "_":
            continue
        if re.fullmatch(r"0[fFdDxX][0-9a-fA-F]+", tok):
            continue
        if tok.startswith("%") or tok.startswith("$") or re.fullmatch(r"[rfp]\d+|[a-zA-Z_][a-zA-Z0-9_]*", tok):
            if tok not in regs:
                regs.append(tok)
    return regs


def _extract_dst_regs(ins: dict[str, Any], known_shared: set[str]) -> list[str]:
    """Return destination register(s) written by `ins`."""
    fam = ins["family"]
    ops = ins["operands"]
    if not ops:
        return []
    if fam in (
        "ret", "exit", "branch", "branch_indirect", "call",
        "st_shared", "st_global", "st_generic", "st_bulk",
        "tma_load", "tma_store", "cp_async", "cp_async_commit", "cp_async_wait", "cp_async_mbar_arrive",
        "bar_sync", "bar_arrive", "bar_warp_sync", "cluster_arrive", "cluster_wait",
        "fence_proxy_async", "fence_mbar_init", "membar",
        "mbar_init", "mbar_inval",
        "tcgen_st", "tcgen_wait_ld", "tcgen_wait_st", "tcgen_commit", "tcgen_mma",
        "wgmma_commit", "wgmma_wait", "wgmma_fence",
    ):
        return []
    if fam == "elect":
        # `elect.sync %r1|%p0, mask` or `elect.sync _|%p0, mask`
        return [r.strip() for r in ops[0].split("|") if r.strip() and r.strip() != "_"]
    if fam in ("setp", "fp_testp"):
        # `setp.eq.u32 %p0|%p1, a, b`
        return [r.strip() for r in ops[0].split("|") if r.strip() and r.strip() != "_"]
    if fam in ("mbar_arrive", "mbar_expect_tx", "mbar_try_wait", "mbar_test_wait"):
        d = ops[0].strip()
        return [] if (not d or d == "_" or d.startswith("[")) else [d]
    if fam == "atomic" and ins["opcode"].lower().startswith("red."):
        return []
    # First operand is destination register or `{r0, r1, ...}` tuple
    d0 = ops[0].strip()
    if d0.startswith("["):
        return []
    return _extract_reg_tokens(d0, known_shared)


def _extract_src_regs(ins: dict[str, Any], known_shared: set[str]) -> list[str]:
    """Return source register(s) read by `ins` (excluding pure destinations)."""
    fam = ins["family"]
    ops = ins["operands"]
    regs: list[str] = []
    if ins["pred"]:
        regs.append(ins["pred"])
    if not ops:
        return regs
    if fam in (
        "st_shared", "st_global", "st_generic", "st_bulk",
        "tma_load", "tma_store", "cp_async", "cp_async_mbar_arrive",
        "mbar_init", "mbar_inval", "tcgen_st", "tcgen_mma", "tcgen_commit",
        "branch_indirect", "bar_warp_sync", "bar_sync", "bar_arrive",
    ):
        src_ops = ops
    elif fam == "atomic" and ins["opcode"].lower().startswith("red."):
        src_ops = ops
    elif fam == "wgmma_mma":
        # Accumulator dst (ops[0]) is read-modify-write, plus descriptor/regA ops[1:]
        src_ops = ops[1:]
    elif fam == "branch":
        src_ops = []
    else:
        src_ops = ops[1:]
    for op in src_ops:
        for r in _extract_reg_tokens(op, known_shared):
            if r not in regs:
                regs.append(r)
    return regs


def _parse_bracket_operand(
    op_str: str,
    env: dict[str, dict[str, Any]],
    known_shared: set[str],
    *,
    maxntid: int | None = None,
    launch_dims: tuple[int, int, int] | None = None,
) -> frozenset[tuple[str, int | None, bool, int | None]]:
    """Resolve a `[...]` memory operand into a set of `(base_sym, byte_offset, is_lane_private, lane_stride)` targets."""
    m = re.search(r"\[([^\]]+)\]", op_str)
    if not m:
        return frozenset()
    inner = m.group(1).strip()
    # TMA tensor descriptor form `[tma_desc, {c0, c1}]` -> base is first comma-part
    if "," in inner:
        inner = inner.split(",", 1)[0].strip()
    m_off = re.match(r"^([%$A-Za-z_][%$A-Za-z0-9_]*)\s*(?:([+-])\s*(0[xX][0-9a-fA-F]+|\d+))?$", inner)
    if m_off:
        base = m_off.group(1)
        off = 0
        if m_off.group(2) and m_off.group(3):
            mag = _decode_ptx_int_literal(m_off.group(3)) or 0
            off = -mag if m_off.group(2) == "-" else mag
        if base in known_shared:
            return frozenset({(base, off, False, None)})
        if base in env and env[base].get("ptr_targets"):
            shifted: set[tuple[str, int | None, bool, int | None]] = set()
            for sym, boff, priv, stride in env[base]["ptr_targets"]:
                shifted.add((sym, (boff + off) if boff is not None else None, priv, stride))
            return frozenset(shifted)
        return frozenset({("<unknown_shared>", None, False, None)})

    cta_is_1d = launch_dims is None or (launch_dims[1] <= 1 and launch_dims[2] <= 1)
    single_warp = maxntid is not None and maxntid <= 32

    def _tok_is_cta_lane_priv(t_name: str) -> tuple[bool, int | None, int | None]:
        tv = env.get(t_name, {})
        tk = tv.get("tid_kind")
        if tk == "lane_injective" and cta_is_1d:
            return True, tv.get("lane_const_off", 0), tv.get("lane_stride")
        if tk == "warp_lane_injective" and single_warp:
            return True, tv.get("lane_const_off", 0), tv.get("lane_stride")
        return False, None, None

    # Complex expression inside `[...]` (e.g. `[smem + %r1]` or `[smem + %r1 + 4]`)
    all_toks = re.findall(r"[%$A-Za-z_][%$A-Za-z0-9_]*", inner)
    extra_const = 0
    for sign_m, num_m in re.findall(r"([+-])\s*(0[xX][0-9a-fA-F]+|\d+)(?![A-Za-z0-9_])", inner):
        mag = _decode_ptx_int_literal(num_m) or 0
        extra_const += (-mag if sign_m == "-" else mag)
    for tok in all_toks:
        if tok in known_shared:
            is_priv = False
            priv_off: int | None = None
            priv_stride: int | None = None
            for other in all_toks:
                if other == tok:
                    continue
                ok_p, p_o, p_st = _tok_is_cta_lane_priv(other)
                if ok_p:
                    is_priv = True
                    priv_off = (p_o + extra_const) if p_o is not None else None
                    priv_stride = p_st
                    break
            return frozenset({(tok, priv_off if is_priv else None, is_priv, priv_stride if is_priv else None)})
        if tok in env and env[tok].get("ptr_targets"):
            return frozenset(
                (sym, (boff + extra_const) if (priv and boff is not None) else None, priv, stride)
                for sym, boff, priv, stride in env[tok]["ptr_targets"]
            )
    return frozenset({("<unknown_shared>", None, False, None)})


def _targets_overlap(
    t1: tuple[str, int | None, bool, int | None],
    w1: int,
    t2: tuple[str, int | None, bool, int | None],
    w2: int,
) -> bool:
    s1, o1, p1, _ = t1
    s2, o2, p2, _ = t2
    # Any symbolic/unknown/parameter target (`<unknown_shared>`, `<param:...>`) MAY alias any shared symbol! (#73 #10)
    if s1.startswith("<") or s2.startswith("<"):
        return True
    if s1 != s2:
        return False
    # For thread-indexed targets (`p1` or `p2`), `o1`/`o2` is a relative per-thread displacement,
    # NOT an absolute address, so distinct threads can touch overlapping slots in `s1`! (PTX-13)
    if p1 or p2:
        return True
    if o1 is None or o2 is None:
        return True
    return o1 < (o2 + max(1, w2)) and o2 < (o1 + max(1, w1))


def _target_sets_overlap(
    ts1: frozenset[tuple[str, int | None, bool, int | None]],
    w1: int,
    ts2: frozenset[tuple[str, int | None, bool, int | None]],
    w2: int,
) -> bool:
    for a in ts1:
        for b in ts2:
            if _targets_overlap(a, w1, b, w2):
                return True
    return False


def _mbar_keys_from_ins(
    ins: dict[str, Any],
    env: dict[str, dict[str, Any]],
    known_shared: set[str],
) -> frozenset[tuple[str, int | None]]:
    """Extract canonical mbarrier object key(s) `(sym, byte_offset)` from an mbarrier/TMA instruction."""
    fam = ins["family"]
    ops = ins["operands"]
    cand_op: str | None = None
    if fam in ("mbar_init", "mbar_inval") and ops:
        cand_op = ops[0]
    elif fam in ("mbar_arrive", "mbar_expect_tx", "mbar_try_wait", "mbar_test_wait"):
        for o in ops:
            if "[" in o:
                cand_op = o
                break
        if cand_op is None and len(ops) >= 2:
            cand_op = ops[1]
    elif fam in ("tma_load", "cp_async_mbar_arrive", "tcgen_commit"):
        # Mbarrier operand is the LAST `[...]` operand in TMA load (`[dst], [src], [mbar]`)
        for o in reversed(ops):
            if "[" in o:
                cand_op = o
                break
    if not cand_op:
        return frozenset()
    tgts = _parse_bracket_operand(cand_op, env, known_shared)
    return frozenset((sym, off) for sym, off, _, _ in tgts)


def _new_reg_val(
    *,
    def_id: int | None = None,
    tid_kind: str = "cta_uniform",
    const_int: int | None = None,
    const_bool: bool | None = None,
    const_float: float | None = None,
    raw_bits32: int | None = None,
    from_bit_mov: bool = False,
    fp_class: frozenset[str] = _FP_CLASS_UNKNOWN,
    from_max: bool = False,
    neginf_sub_risk: bool = False,
    neginf_srcs: frozenset[tuple[str, int | None]] = frozenset(),
    ptr_targets: frozenset[tuple[str, int | None, bool, int | None]] = frozenset(),
    pred_info: tuple[Any, ...] = ("unknown",),
    val_sig: tuple[Any, ...] | None = None,
    is_tid_x: bool = False,
    is_tid_y: bool = False,
    is_tid_z: bool = False,
    is_warp_id: bool = False,
    lane_const_off: int | None = None,
    lane_stride: int | None = None,
    ctaid_y_dep: bool = False,
    int32_mul_info: dict[str, Any] | None = None,
    i64_from_i32_mul: dict[str, Any] | None = None,
    from_ftz_ex2: bool = False,
) -> dict[str, Any]:
    return {
        "def_id": def_id,
        "tid_kind": tid_kind,
        "const_int": const_int,
        "const_bool": const_bool,
        "const_float": const_float,
        "raw_bits32": raw_bits32,
        "from_bit_mov": from_bit_mov,
        "fp_class": fp_class,
        "from_max": from_max,
        "neginf_sub_risk": neginf_sub_risk,
        "neginf_srcs": neginf_srcs,
        "ptr_targets": ptr_targets,
        "pred_info": pred_info,
        "val_sig": val_sig,
        "is_tid_x": is_tid_x,
        "is_tid_y": is_tid_y,
        "is_tid_z": is_tid_z,
        "is_warp_id": is_warp_id,
        "lane_const_off": lane_const_off,
        "lane_stride": lane_stride,
        "ctaid_y_dep": ctaid_y_dep,
        "int32_mul_info": int32_mul_info,
        "i64_from_i32_mul": i64_from_i32_mul,
        "from_ftz_ex2": from_ftz_ex2,
    }


def _join_reg_val(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    if a == b:
        return a
    if a["tid_kind"] != b["tid_kind"] and {a["tid_kind"], b["tid_kind"]} == {"lane_injective", "warp_lane_injective"}:
        tk = "tid_divergent"
    else:
        tk = a["tid_kind"] if _TID_ORDER.get(a["tid_kind"], 3) >= _TID_ORDER.get(b["tid_kind"], 3) else b["tid_kind"]
    return {
        "def_id": a["def_id"] if a["def_id"] == b["def_id"] else None,
        "tid_kind": tk,
        "const_int": a["const_int"] if a["const_int"] == b["const_int"] else None,
        "const_bool": a["const_bool"] if a["const_bool"] == b["const_bool"] else None,
        "const_float": a["const_float"] if a["const_float"] == b["const_float"] else None,
        "raw_bits32": a["raw_bits32"] if a["raw_bits32"] == b["raw_bits32"] else None,
        "from_bit_mov": bool(a["from_bit_mov"] and b["from_bit_mov"]),
        "fp_class": a["fp_class"] | b["fp_class"],
        "from_max": bool(a["from_max"] or b["from_max"]),
        "neginf_sub_risk": bool(a["neginf_sub_risk"] or b["neginf_sub_risk"]),
        "neginf_srcs": a["neginf_srcs"] | b["neginf_srcs"],
        "ptr_targets": a["ptr_targets"] | b["ptr_targets"],
        "pred_info": a["pred_info"] if a["pred_info"] == b["pred_info"] else ("unknown",),
        "val_sig": a["val_sig"] if a["val_sig"] == b["val_sig"] else None,
        "is_tid_x": bool(a["is_tid_x"] and b["is_tid_x"]),
        "is_tid_y": bool(a["is_tid_y"] and b["is_tid_y"]),
        "is_tid_z": bool(a["is_tid_z"] and b["is_tid_z"]),
        "is_warp_id": bool(a["is_warp_id"] and b["is_warp_id"]),
        "lane_const_off": a["lane_const_off"] if a["lane_const_off"] == b["lane_const_off"] else None,
        "lane_stride": a["lane_stride"] if a["lane_stride"] == b["lane_stride"] else None,
        "ctaid_y_dep": bool(a["ctaid_y_dep"] or b["ctaid_y_dep"]),
        "int32_mul_info": a["int32_mul_info"] or b["int32_mul_info"],
        "i64_from_i32_mul": a["i64_from_i32_mul"] or b["i64_from_i32_mul"],
        "from_ftz_ex2": bool(a["from_ftz_ex2"] or b["from_ftz_ex2"]),
    }


def _join_env(e1: dict[str, dict[str, Any]], e2: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = dict(e1)
    for k, v2 in e2.items():
        if k in out:
            out[k] = _join_reg_val(out[k], v2)
        else:
            out[k] = v2
    return out


def _eval_operand_val(tok: str, env: dict[str, dict[str, Any]], known_shared: set[str]) -> dict[str, Any]:
    s = tok.strip()
    if s in ("%tid.x", "%tid.y", "%tid.z"):
        return _new_reg_val(
            tid_kind="lane_injective",
            is_tid_x=(s == "%tid.x"),
            is_tid_y=(s == "%tid.y"),
            is_tid_z=(s == "%tid.z"),
            lane_const_off=0,
            lane_stride=1,
        )
    if s == "%laneid":
        return _new_reg_val(tid_kind="warp_lane_injective", lane_const_off=0, lane_stride=1)
    if s in ("%warpid",):
        return _new_reg_val(tid_kind="warp_uniform", is_warp_id=True)
    if s in ("%ctaid.y",):
        return _new_reg_val(tid_kind="cta_uniform", ctaid_y_dep=True, val_sig=("sreg", s))
    if s.startswith(("%ctaid.", "%ntid.", "%nctaid.", "%gridid", "%nwarpid")):
        return _new_reg_val(tid_kind="cta_uniform", val_sig=("sreg", s))
    iv = _decode_ptx_int_literal(s)
    if iv is not None:
        rb32 = (iv & 0xFFFFFFFF) if (-0x80000000 <= iv <= 0xFFFFFFFF) else None
        return _new_reg_val(
            tid_kind="cta_uniform",
            const_int=iv,
            const_float=float(iv) if abs(iv) <= 10**15 else None,
            raw_bits32=rb32,
            fp_class=_classify_float_val(float(iv)) if abs(iv) <= 10**15 else _FP_CLASS_ALL_FINITE,
            val_sig=("const_int", iv),
        )
    fv = _decode_ptx_float_literal(s)
    if fv is not None:
        return _new_reg_val(
            tid_kind="cta_uniform",
            const_float=fv,
            fp_class=_classify_float_val(fv),
            val_sig=("const_float", float(fv).hex() if math.isfinite(fv) else str(fv)),
        )
    if s in known_shared:
        return _new_reg_val(tid_kind="cta_uniform", ptr_targets=frozenset({(s, 0, False, None)}), val_sig=("sym", s))
    if s in env:
        return env[s]
    # Uninitialized/parameter register: conservatively unknown FP class (not proven finite, may be anything)
    return _new_reg_val(tid_kind="cta_uniform", fp_class=_FP_CLASS_UNKNOWN)


def _eval_fp_operand_val(
    tok: str,
    env: dict[str, dict[str, Any]],
    known_shared: set[str],
    opcode: str,
) -> dict[str, Any]:
    """Evaluate a PTX FP operand, reinterpreting raw 32-bit bit patterns from `mov.b32` or hex literals (PTX-19)."""
    v = _eval_operand_val(tok, env, known_shared)
    op_l = opcode.lower()
    s = tok.strip()
    if ".f32" in op_l and v.get("raw_bits32") is not None and (
        v.get("from_bit_mov") or bool(re.fullmatch(r"0[xX][0-9a-fA-F]+", s))
    ):
        bf = struct.unpack(">f", struct.pack(">I", int(v["raw_bits32"]) & 0xFFFFFFFF))[0]
        out = dict(v)
        out["const_float"] = bf
        out["fp_class"] = _classify_float_val(bf)
        return out
    return v


def _negate_pred_info(pinfo: tuple[Any, ...]) -> tuple[Any, ...]:
    """Logical complement of a `setp`/`testp` predicate abstraction for paired `p|q` destinations (PTX-21)."""
    if not pinfo:
        return ("unknown",)
    tag = pinfo[0]
    if tag == "const_bool":
        return ("const_bool", not bool(pinfo[1]))
    if tag == "cta_leader":
        axes = pinfo[2] if len(pinfo) >= 3 else frozenset({"x"})
        return ("cta_leader", not bool(pinfo[1]), axes)
    if tag == "cta_leader_cond":
        return ("thread_divergent",)
    if tag == "fp_neginf_eq":
        return ("fp_neginf_eq", pinfo[1], pinfo[2], not bool(pinfo[3]))
    if tag == "fp_finite":
        return ("fp_finite", pinfo[1], pinfo[2], not bool(pinfo[3]))
    if tag in ("warp_subset", "warp_subset_ge"):
        return ("warp_uniform",)
    return pinfo


def _normalize_modular_lane_affine(
    l_off: int | None,
    l_stride: int | None,
    bits: int,
    maxntid: int | None,
    old_tk: str,
) -> tuple[str, int | None, int | None, int | None]:
    """Reduce affine lane offset/stride modulo 2^bits and prove no wraparound collision over launch domain (#83 #4)."""
    if l_stride is None:
        return old_tk, None, l_off, None
    mod_m = 1 << bits
    m_stride = l_stride % mod_m
    if m_stride == 0:
        # Thread term vanished identically modulo 2^bits (e.g. `shl.b32 %r, %tid, 31; shl.b32 %r, %r, 1`)!
        new_ci: int | None = None
        if l_off is not None:
            new_ci = _signed32(l_off & 0xFFFFFFFF) if bits == 32 else (l_off & 0xFFFFFFFFFFFFFFFF)
        return "cta_uniform", new_ci, None, None
    s_stride = (m_stride - mod_m) if m_stride >= (mod_m >> 1) else m_stride
    n_lanes = 32 if old_tk == "warp_lane_injective" else (int(maxntid) if (maxntid is not None and maxntid >= 1) else 1024)
    period = mod_m // math.gcd(m_stride, mod_m)
    if n_lanes > period or (abs(s_stride) * max(1, n_lanes - 1)) >= (mod_m >> 1):
        return "tid_divergent", None, None, None
    new_off = (_signed32(l_off & 0xFFFFFFFF) if bits == 32 else (l_off & 0xFFFFFFFFFFFFFFFF)) if l_off is not None else None
    return old_tk, None, new_off, s_stride
