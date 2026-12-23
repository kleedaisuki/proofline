"""Lower PTX operand modes and memory instructions to straight-line dependency problems."""

from __future__ import annotations

import re
from typing import Any

from proofline._native import dependencies
from proofline.evidence.ptx_policy import PTX_AUDIT

_REG_TOK_RE = re.compile(r"%[a-zA-Z_][a-zA-Z0-9_]*")
_NO_DST_PREFIXES = (
    "st.",
    "stmatrix",
    "red.",
    "bra",
    "brx",
    "ret",
    "exit",
    "bar.",
    "barrier.",
    "mbarrier.",
    "fence.",
    "membar.",
    "cp.async.",
    "prefetch",
    "trap",
    "brkpt",
    "wgmma.commit_group",
    "wgmma.wait_group",
    "wgmma.fence",
    "tcgen05.commit",
    "tcgen05.wait",
    "tcgen05.fence",
)


def _mem_transfer_info(opcode: str) -> tuple[int | None, int]:
    """Return `(total_bits_or_None, vector_lanes)` from a PTX load/store opcode."""
    toks = opcode.lower().split(".")
    vec = 1
    if "v4" in toks:
        vec = 4
    elif "v2" in toks:
        vec = 2
    elem: int | None = None
    for tok in reversed(toks):
        m = re.fullmatch(r"[busf](8|16|32|64|128)", tok)
        if m:
            elem = int(m.group(1))
            break
        if tok == "bf16":
            elem = 16
            break
    if elem is None:
        return None, vec
    return vec * elem, vec


def _extract_regs(operand: str) -> list[str]:
    return _REG_TOK_RE.findall(operand)


def _is_global_mem_op(opcode: str, kind: str) -> bool:
    """Match `ld.global...`, `wmma.load...global`, etc. cleanly while stripping `::` space modifiers."""
    toks = [t.split("::", 1)[0] for t in opcode.lower().split(".")]
    if toks and toks[0] == kind and "global" in toks[1:]:
        return True
    if kind == "ld" and opcode.lower().startswith("wmma.load.") and "global" in toks[2:]:
        return True
    if kind == "st" and opcode.lower().startswith("wmma.store.") and "global" in toks[2:]:
        return True
    return False


def _is_local_mem_op(opcode: str) -> bool:
    toks = [t.split("::", 1)[0] for t in opcode.lower().split(".")]
    return bool(toks and toks[0] in ("ld", "st") and "local" in toks[1:])


def _is_shared_mem_op(opcode: str) -> tuple[bool, bool]:
    """Return `(is_shared_load, is_shared_store)` handling `::cta`/`::cluster` and `wmma.{load,store}.shared`."""
    low = opcode.lower()
    toks = [t.split("::", 1)[0] for t in low.split(".")]
    if not toks:
        return False, False
    if (
        toks[0] == "ldmatrix"
        or (toks[0] == "ld" and "shared" in toks[1:])
        or (low.startswith("wmma.load.") and "shared" in toks[2:])
    ):
        return True, False
    if (
        toks[0] == "stmatrix"
        or (toks[0] == "st" and "shared" in toks[1:])
        or (low.startswith("wmma.store.") and "shared" in toks[2:])
    ):
        return False, True
    return False, False


def _lower_instruction(ins: dict[str, Any]) -> dependencies.Instruction:
    """Lower PTX syntax to architecture-independent register reads and writes."""
    op: str = str(ins.get("opcode", "")).lower()
    operands: list[list[str]] = [_extract_regs(str(o)) for o in ins.get("operands") or ()]
    predicate: Any = ins.get("pred") or ins.get("predicate")
    writes: bool = bool(operands) and not op.startswith(_NO_DST_PREFIXES)
    dst: list[str] = operands[0] if writes else []
    # Unlike mma.sync, the first operand of wgmma.mma_async is read-modify-write.
    first: int = int(writes and not op.startswith("wgmma.mma_async"))
    src: list[str] = [r for regs in operands[first:] for r in regs]
    if predicate and isinstance(predicate, str):
        src.extend(_extract_regs(predicate))
    is_load: bool = op.startswith(("ld", "wmma.load.")) and _is_global_mem_op(op, "ld")
    fp: bool = False
    independent: list[str] | None = None
    if len(dst) == 1 and not predicate and op.startswith(("add.", "fma.", "mad.")):
        fp = any(t in ("f32", "f16", "bf16", "f64") for t in op.split(".")[1:])
        if fp and op.startswith("add."):
            if len(operands) >= 3:
                if dst[0] in operands[1]:
                    independent = operands[2]
                elif dst[0] in operands[2]:
                    independent = operands[1]
        elif fp and len(operands) >= 4 and dst[0] in operands[3]:
            # FMA only admits reduction through its addend, never its multipliers.
            independent = operands[1] + operands[2]
    return dst, src, bool(predicate), is_load, fp, independent


def _analyze_basic_block_deps(
    insts: list[dict[str, Any]], *, near_distance: int | None = None
) -> dict[str, Any]:
    """Solve each block independently; preserve identity across overlapping loop reports."""
    if near_distance is None:
        near_distance = PTX_AUDIT["default"].near_distance
    rows: list[dependencies.Instruction] = [_lower_instruction(ins) for ins in insts]
    result: dependencies.Summary = dependencies.analyze(rows, near_distance)
    (
        crit_depth,
        max_serial_fp,
        max_serial_fp_reg,
        max_reassoc,
        max_reassoc_reg,
        near_load_indices,
        near_load_edges,
        min_ldg_distance,
    ) = result
    n_ops: int = len(insts)
    return {
        "n_ops": n_ops,
        "raw_critical_chain_len": crit_depth,
        "structural_parallelism_ratio": round(float(n_ops) / float(max(1, crit_depth)), 2),
        "max_serial_fp_chain": max_serial_fp,
        "serial_fp_reg": max_serial_fp_reg,
        "max_reassociable_add_chain": max_reassoc,
        "reassociable_add_reg": max_reassoc_reg,
        "near_consumed_load_count": len(near_load_indices),
        "near_load_use_edges": near_load_edges,
        "min_ldg_use_distance": min_ldg_distance,
        "_near_load_global_ids": {
            ("idx", int(insts[li]["idx"]))
            if isinstance(insts[li], dict) and "idx" in insts[li]
            else ("obj", id(insts[li]))
            for li in near_load_indices
        },
    }


def _split_straight_line_basic_blocks(insts: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split an instruction sequence into genuine straight-line basic blocks on labels and branch/ret/exit ops (incl. `ret.uni`)."""
    blocks: list[list[dict[str, Any]]] = []
    cur_blk: list[dict[str, Any]] = []
    for ins in insts:
        if ins.get("labels") and cur_blk:
            blocks.append(cur_blk)
            cur_blk = []
        cur_blk.append(ins)
        op = str(ins.get("opcode", "")).lower()
        if op in ("bra", "brx", "ret", "exit", "trap") or op.startswith(
            ("bra.", "brx.", "ret.", "exit.", "trap.")
        ):
            blocks.append(cur_blk)
            cur_blk = []
    if cur_blk:
        blocks.append(cur_blk)
    return blocks


def candidate_blocks(
    insts: list[dict[str, Any]], cfg: dict[str, Any]
) -> tuple[list[list[dict[str, Any]]], set[int], set[str]]:
    """Prefer loop blocks when the CFG exposes a loop; count each block once."""
    loops = cfg.get("loops") or []
    blocks_raw = cfg.get("blocks") or []
    blocks_by_id: dict[int, dict[str, Any]] = (
        {int(b["id"]): b for b in blocks_raw if isinstance(b, dict) and "id" in b}
        if isinstance(blocks_raw, list)
        else {int(k): v for k, v in blocks_raw.items()}
    )

    # Collect deduplicated per-loop basic-block sets (Fixes R2 P1 #1 & #3: split straight-line blocks & dedup nested loops!)
    loop_inst_indices: set[int] = set()
    loop_header_labels: set[str] = set()
    candidate_blocks: list[list[dict[str, Any]]] = []
    seen_block_sigs: set[tuple[int, int]] = set()

    def _add_candidate_block(b_insns: list[dict[str, Any]]) -> None:
        if not b_insns:
            return
        first_id = (
            int(b_insns[0]["idx"]) if isinstance(b_insns[0], dict) and "idx" in b_insns[0] else id(b_insns[0])
        )
        sig = (first_id, len(b_insns))
        if sig not in seen_block_sigs:
            seen_block_sigs.add(sig)
            candidate_blocks.append(b_insns)

    for lp in loops:
        hdr = lp.get("header")
        if hdr is not None and int(hdr) in blocks_by_id:
            h_insns = blocks_by_id[int(hdr)].get("insns") or []
            if h_insns:
                loop_header_labels.update(str(lbl) for lbl in (h_insns[0].get("labels") or ()))
        for b_id in lp.get("blocks") or lp.get("body_blocks") or lp.get("nodes") or ():
            blk = blocks_by_id.get(int(b_id))
            if blk and blk.get("insns"):
                b_insns = list(blk["insns"])
                _add_candidate_block(b_insns)
                for bins in b_insns:
                    if isinstance(bins, dict) and "idx" in bins:
                        loop_inst_indices.add(int(bins["idx"]))

    # Fallback back-edge detection split cleanly into straight-line basic blocks!
    if not loop_inst_indices and insts:
        label_pos: dict[str, int] = {}
        for ii, ins in enumerate(insts):
            for lbl in ins.get("labels") or ():
                label_pos[str(lbl)] = ii
        for ii, ins in enumerate(insts):
            op = str(ins.get("opcode", "")).lower()
            if op == "bra" or op.startswith("bra."):
                for o in ins.get("operands") or ():
                    tgt = str(o).strip().rstrip(";")
                    if tgt in label_pos and label_pos[tgt] < ii:
                        loop_header_labels.add(tgt)
                        for sub_blk in _split_straight_line_basic_blocks(insts[label_pos[tgt] : ii + 1]):
                            _add_candidate_block(sub_blk)
                        for jj in range(label_pos[tgt], ii + 1):
                            loop_inst_indices.add(jj)

    if not candidate_blocks:
        if blocks_by_id:
            for b in blocks_by_id.values():
                if b.get("insns"):
                    _add_candidate_block(list(b["insns"]))
        elif insts:
            for sub_blk in _split_straight_line_basic_blocks(insts):
                _add_candidate_block(sub_blk)

    return candidate_blocks, loop_inst_indices, loop_header_labels


def summarize_dependencies(
    candidate_blocks: list[list[dict[str, Any]]], near_distance: int
) -> dict[str, Any]:
    """Preserve distinct maxima: the longest chain may not be a reduction."""
    block_deps = [
        _analyze_basic_block_deps(blk, near_distance=near_distance) for blk in candidate_blocks if blk
    ]
    if block_deps:
        best_fp = max(block_deps, key=lambda d: d["max_serial_fp_chain"])
        best_reassoc = max(block_deps, key=lambda d: d["max_reassociable_add_chain"])
        best_crit = max(block_deps, key=lambda d: d["raw_critical_chain_len"])
        min_dists = [d["min_ldg_use_distance"] for d in block_deps if d["min_ldg_use_distance"] is not None]
        uniq_near_loads: set[Any] = set()
        for d in block_deps:
            uniq_near_loads.update(d.get("_near_load_global_ids") or ())
        tot_near_edges = sum(d["near_load_use_edges"] for d in block_deps)
        return {
            "n_ops": sum(d["n_ops"] for d in block_deps),
            "blocks_analyzed": len(block_deps),
            "raw_critical_chain_len": best_crit["raw_critical_chain_len"],
            "structural_parallelism_ratio": best_crit["structural_parallelism_ratio"],
            "max_serial_fp_chain": best_fp["max_serial_fp_chain"],
            "serial_fp_reg": best_fp["serial_fp_reg"],
            "max_reassociable_add_chain": best_reassoc["max_reassociable_add_chain"],
            "reassociable_add_reg": best_reassoc["reassociable_add_reg"],
            "reassociable_add_block_parallelism": best_reassoc["structural_parallelism_ratio"],
            "near_consumed_load_count": len(uniq_near_loads),
            "near_load_use_edges": tot_near_edges,
            "min_ldg_use_distance": min(min_dists) if min_dists else None,
        }
    else:
        return {
            "n_ops": 0,
            "blocks_analyzed": 0,
            "raw_critical_chain_len": 0,
            "structural_parallelism_ratio": 1.0,
            "max_serial_fp_chain": 0,
            "serial_fp_reg": None,
            "max_reassociable_add_chain": 0,
            "reassociable_add_reg": None,
            "reassociable_add_block_parallelism": 1.0,
            "near_consumed_load_count": 0,
            "near_load_use_edges": 0,
            "min_ldg_use_distance": None,
        }
