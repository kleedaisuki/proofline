"""ptx_perf -- Zero-GPU Static PTX, ptxas-log, and TorchInductor Performance Feature Auditor.

Provides static instruction-category counts, per-basic-block virtual-register RAW dependency
analysis, matched `ptxas --verbose` compiler metadata parsing, and TorchInductor generated-source
inspection without requiring a GPU.

Strict semantic & scientific boundaries:
  - PTX is virtual assembly prior to `ptxas` SASS lowering and register allocation. PTX-only
    analyses are tagged `STATIC` / `DERIVED` (on virtual IR) and never claim SASS register counts,
    measured cycle stalls, or unconditional correctness of reassociation/vectorization/wait changes.
  - Optimization suggestions that depend on unproven program semantics (e.g., relaxing `wait_group`,
    splitting a floating-point recurrence such as Horner's rule, replacing signed integer `div`/`rem`
    with shifts/masks, or widening masked/unaligned loads) are NEVER emitted as unconditional fixes.
  - Missing or unmatched compiler logs return `UNAVAILABLE` / `UNPARSED` / `PARTIAL` with nullable
    metrics (`None`), never zero-filled `COMPILED` claims.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from proofline.evidence.inductor.decorators import (
    _ALLOWED_TRITON_CONFIG_CTORS as _ALLOWED_TRITON_CONFIG_CTORS,
)
from proofline.evidence.inductor.decorators import (
    _ALLOWED_TRITON_HEURISTICS_FUNCS as _ALLOWED_TRITON_HEURISTICS_FUNCS,
)
from proofline.evidence.inductor.decorators import (
    _ALLOWED_TRITON_HEURISTICS_PREFIXES as _ALLOWED_TRITON_HEURISTICS_PREFIXES,
)
from proofline.evidence.inductor.decorators import (
    _ALLOWED_TRITON_KERNEL_DECORATORS as _ALLOWED_TRITON_KERNEL_DECORATORS,
)
from proofline.evidence.inductor.decorators import (
    _BLOCK_PARAM_NAMES as _BLOCK_PARAM_NAMES,
)
from proofline.evidence.inductor.decorators import (
    _LANE_INDEX_NAMES as _LANE_INDEX_NAMES,
)
from proofline.evidence.inductor.decorators import _ast_dotted_name as _ast_dotted_name
from proofline.evidence.inductor.decorators import _const_pos_int as _const_pos_int
from proofline.evidence.inductor.decorators import (
    _extract_decorator_configs as _extract_decorator_configs,
)
from proofline.evidence.inductor.decorators import (
    _extract_dict_meta as _extract_dict_meta,
)
from proofline.evidence.inductor.decorators import (
    _extract_dict_meta_checked as _extract_dict_meta_checked,
)
from proofline.evidence.inductor.decorators import (
    _is_allowed_triton_decorator_name as _is_allowed_triton_decorator_name,
)
from proofline.evidence.inductor.decorators import (
    _is_triton_config_decorator as _is_triton_config_decorator,
)
from proofline.evidence.inductor.decorators import (
    _is_triton_kernel_decorator as _is_triton_kernel_decorator,
)
from proofline.evidence.inductor.inspection import (
    inspect_inductor_kernels as inspect_inductor_kernels,
)
from proofline.evidence.inductor.reachability import (
    _EAGER_GENERATOR_CONSUMERS as _EAGER_GENERATOR_CONSUMERS,
)
from proofline.evidence.inductor.reachability import (
    _ast_assigned_name_ids as _ast_assigned_name_ids,
)
from proofline.evidence.inductor.reachability import (
    _ast_body_may_break as _ast_body_may_break,
)
from proofline.evidence.inductor.reachability import (
    _ast_class_global_killed_names as _ast_class_global_killed_names,
)
from proofline.evidence.inductor.reachability import (
    _ast_class_global_killed_split as _ast_class_global_killed_split,
)
from proofline.evidence.inductor.reachability import (
    _ast_const_cmp_pair_truth as _ast_const_cmp_pair_truth,
)
from proofline.evidence.inductor.reachability import (
    _ast_expr_walrus_names as _ast_expr_walrus_names,
)
from proofline.evidence.inductor.reachability import (
    _ast_expr_walrus_split as _ast_expr_walrus_split,
)
from proofline.evidence.inductor.reachability import (
    _ast_import_bound_names as _ast_import_bound_names,
)
from proofline.evidence.inductor.reachability import (
    _ast_iter_is_definitely_empty as _ast_iter_is_definitely_empty,
)
from proofline.evidence.inductor.reachability import (
    _ast_iter_is_definitely_nonempty as _ast_iter_is_definitely_nonempty,
)
from proofline.evidence.inductor.reachability import (
    _ast_match_pattern_is_irrefutable as _ast_match_pattern_is_irrefutable,
)
from proofline.evidence.inductor.reachability import (
    _ast_match_pattern_names as _ast_match_pattern_names,
)
from proofline.evidence.inductor.reachability import (
    _ast_scope_range_flags as _ast_scope_range_flags,
)
from proofline.evidence.inductor.reachability import (
    _ast_scope_shadowed_eager as _ast_scope_shadowed_eager,
)
from proofline.evidence.inductor.reachability import (
    _ast_static_const_int as _ast_static_const_int,
)
from proofline.evidence.inductor.reachability import (
    _ast_static_range_len as _ast_static_range_len,
)
from proofline.evidence.inductor.reachability import (
    _ast_static_truth as _ast_static_truth,
)
from proofline.evidence.inductor.reachability import (
    _ast_stmts_exit_info as _ast_stmts_exit_info,
)
from proofline.evidence.inductor.reachability import (
    _ast_stmts_may_break_and_fallthrough as _ast_stmts_may_break_and_fallthrough,
)
from proofline.evidence.inductor.reachability import (
    _collect_class_lexical_globals as _collect_class_lexical_globals,
)
from proofline.evidence.inductor.reachability import (
    _comp_reachable_children as _comp_reachable_children,
)
from proofline.evidence.inductor.reachability import (
    _expr_cannot_raise_simple as _expr_cannot_raise_simple,
)
from proofline.evidence.inductor.reachability import (
    _iter_reachable_ast_nodes as _iter_reachable_ast_nodes,
)
from proofline.evidence.inductor.reachability import (
    _iter_reachable_children as _iter_reachable_children,
)
from proofline.evidence.inductor.reachability import (
    _iter_reachable_expr_nodes as _iter_reachable_expr_nodes,
)
from proofline.evidence.inductor.reachability import (
    _with_body_returns_cleanly as _with_body_returns_cleanly,
)
from proofline.evidence.inductor.visitor import (
    _iter_kernel_body_nodes as _iter_kernel_body_nodes,
)
from proofline.evidence.ptx.parser import parse_program
from proofline.evidence.ptx.parser import parse_ptx_kernels as parse_ptx_kernels
from proofline.evidence.ptx_dependencies import _NO_DST_PREFIXES as _NO_DST_PREFIXES
from proofline.evidence.ptx_dependencies import _REG_TOK_RE as _REG_TOK_RE
from proofline.evidence.ptx_dependencies import (
    _analyze_basic_block_deps as _analyze_basic_block_deps,
)
from proofline.evidence.ptx_dependencies import _extract_regs as _extract_regs
from proofline.evidence.ptx_dependencies import (
    _is_global_mem_op,
    _is_local_mem_op,
    _is_shared_mem_op,
    _mem_transfer_info,
    candidate_blocks,
    summarize_dependencies,
)
from proofline.evidence.ptx_dependencies import _lower_instruction as _lower_instruction
from proofline.evidence.ptx_dependencies import (
    _split_straight_line_basic_blocks as _split_straight_line_basic_blocks,
)
from proofline.evidence.ptx_policy import PTX_AUDIT, AuditPolicy
from proofline.evidence.ptxas import _PTXAS_FN_PROP_RE as _PTXAS_FN_PROP_RE
from proofline.evidence.ptxas import _PTXAS_KERNEL_RE as _PTXAS_KERNEL_RE
from proofline.evidence.ptxas import _PTXAS_REGS_RE as _PTXAS_REGS_RE
from proofline.evidence.ptxas import _PTXAS_SMEM_RE as _PTXAS_SMEM_RE
from proofline.evidence.ptxas import _PTXAS_SPILL_LD_RE as _PTXAS_SPILL_LD_RE
from proofline.evidence.ptxas import _PTXAS_SPILL_ST_RE as _PTXAS_SPILL_ST_RE
from proofline.evidence.ptxas import _PTXAS_STACK_RE as _PTXAS_STACK_RE
from proofline.evidence.ptxas import (
    _canon_ptx_arch,
    _resolve_device_for_arch,
    parse_ptxas_log,
)
from proofline.hardware.arch_specs import ArchCapability, get_arch_capability
from proofline.hardware.devices import GPU

_WAIT_GROUP_RE = re.compile(r"wait_group\s+(\d+)")
_INT_LIT_RE = re.compile(r"^-?(?:0[xX][0-9a-fA-F]+|0[bB][01]+|\d+)$")


def _parse_ptx_int_literal(raw_tok: str) -> int | None:
    """Parse PTX decimal, hex (`0x`), binary (`0b`), or octal (`0...`) integer literals safely."""
    s = raw_tok.strip()
    if not s:
        return None
    neg = s.startswith("-")
    body = s[1:] if neg else s
    if re.fullmatch(r"0[xX][0-9a-fA-F]+", body):
        v = int(body, 16)
    elif re.fullmatch(r"0[bB][01]+", body):
        v = int(body, 2)
    elif re.fullmatch(r"0[0-7]+", body):
        v = int(body, 8)
    elif re.fullmatch(r"0|[1-9][0-9]*", body):
        v = int(body, 10)
    else:
        return None
    return -v if neg else v


@dataclass(frozen=True)
class _InstructionMix:
    counts: dict[str, int]
    cache_hinted_loads: int
    wait_group_zero_in_loop: int
    unsigned_pow2_div_in_loop: int
    has_wgmma_op: bool
    has_tcgen05_op: bool


def _classify_instructions(
    insts: list[dict[str, Any]], loop_inst_indices: set[int], loop_header_labels: set[str]
) -> _InstructionMix:
    mix: dict[str, int] = {
        "tensor_core_mma": 0,
        "fp32_alu": 0,
        "fp64_alu": 0,
        "sfu": 0,
        "int_alu": 0,
        "int_div_rem_in_loop_unsigned": 0,
        "int_div_rem_in_loop_signed": 0,
        "global_load": 0,
        "global_store": 0,
        "global_vec128": 0,
        "global_vec64": 0,
        "global_scalar64": 0,
        "global_vec32": 0,
        "global_scalar_le32": 0,
        "global_unknown_width": 0,
        "shared_load": 0,
        "shared_store": 0,
        "explicit_local_memory_ops": 0,
        "explicit_local_memory_in_loop": 0,
        "async_copy_data": 0,
        "sync_and_async_wait": 0,
        "pred_non_backedge_branch_in_loop": 0,
    }
    wait_group_zero_in_loop = 0
    has_wgmma_op = False
    has_tcgen05_op = False
    cache_hinted_loads = 0
    unsigned_pow2_div_in_loop = 0

    for ii, ins in enumerate(insts):
        op = str(ins.get("opcode", "")).lower()
        toks = op.split(".")
        ops = [str(o) for o in (ins.get("operands") or ())]
        in_loop = ii in loop_inst_indices
        pred = ins.get("pred") or ins.get("predicate")

        # Strict opcode classification (distinguishes wmma.mma vs wmma.load/store and cp.async.bulk sync ops)
        if op.startswith("wgmma.mma_async") or op.startswith("mma.") or op.startswith("wmma.mma") or op.startswith("tcgen05.mma"):
            mix["tensor_core_mma"] += 1
            if op.startswith("wgmma."):
                has_wgmma_op = True
            if op.startswith("tcgen05."):
                has_tcgen05_op = True
        elif (
            op.startswith("bar.") or op.startswith("barrier.") or op.startswith("mbarrier.")
            or op.startswith("fence.") or op.startswith("membar.")
            or op.startswith("wgmma.commit_group") or op.startswith("wgmma.wait_group") or op.startswith("wgmma.fence")
            or op.startswith(("cp.async.commit_group", "cp.async.wait_group", "cp.async.wait_all"))
            or op.startswith(("cp.async.bulk.commit_group", "cp.async.bulk.wait_group", "cp.async.bulk.wait_all", "cp.async.mbarrier.arrive"))
        ):
            mix["sync_and_async_wait"] += 1
            if in_loop and op.startswith(("cp.async.wait_group", "cp.async.bulk.wait_group")):
                raw_txt = f"{op} {' '.join(ops)}"
                mw = _WAIT_GROUP_RE.search(raw_txt)
                if mw and int(mw.group(1)) == 0:
                    wait_group_zero_in_loop += 1
        elif op.startswith("cp.async"):
            mix["async_copy_data"] += 1
        elif _is_local_mem_op(op):
            mix["explicit_local_memory_ops"] += 1
            if in_loop:
                mix["explicit_local_memory_in_loop"] += 1
        elif _is_global_mem_op(op, "ld") or _is_global_mem_op(op, "st"):
            is_ld = _is_global_mem_op(op, "ld")
            if is_ld:
                mix["global_load"] += 1
                if any(h in toks for h in ("ca", "cg", "cs", "nc")) or "l2::" in op:
                    cache_hinted_loads += 1
            else:
                mix["global_store"] += 1
            bits, vlanes = _mem_transfer_info(op)
            if bits is None:
                mix["global_unknown_width"] += 1
            elif bits >= 128:
                mix["global_vec128"] += 1
            elif bits == 64:
                if vlanes > 1:
                    mix["global_vec64"] += 1
                else:
                    mix["global_scalar64"] += 1
            elif bits == 32 and vlanes > 1:
                mix["global_vec32"] += 1
            else:
                mix["global_scalar_le32"] += 1
        elif any(_is_shared_mem_op(op)):
            sh_ld, sh_st = _is_shared_mem_op(op)
            if sh_ld:
                mix["shared_load"] += 1
            if sh_st:
                mix["shared_store"] += 1
        elif toks[0] in ("ex2", "lg2", "rcp", "rsqrt", "sqrt", "sin", "cos", "tanh"):
            mix["sfu"] += 1
        elif toks[0] in ("div", "rem"):
            if any(t in ("f32", "f64", "f16") for t in toks[1:]):
                mix["sfu"] += 1
            else:
                mix["int_alu"] += 1
                if in_loop:
                    is_unsigned = any(t.startswith("u") for t in toks[1:])
                    is_signed = any(t.startswith("s") for t in toks[1:])
                    if is_unsigned:
                        mix["int_div_rem_in_loop_unsigned"] += 1
                        if len(ops) >= 3:
                            div_val = _parse_ptx_int_literal(ops[2])
                            if div_val is not None and div_val > 0 and (div_val & (div_val - 1)) == 0:
                                unsigned_pow2_div_in_loop += 1
                    elif is_signed:
                        mix["int_div_rem_in_loop_signed"] += 1
        elif toks[0] in ("fma", "mad", "mul", "add", "sub"):
            if "f64" in toks[1:]:
                mix["fp64_alu"] += 1
            elif any(t in ("f32", "f16", "bf16") for t in toks[1:]):
                mix["fp32_alu"] += 1
            else:
                mix["int_alu"] += 1
        elif toks[0] in ("shl", "shr", "and", "or", "xor"):
            mix["int_alu"] += 1

        # Flag only non-back-edge conditional branches inside loops
        if in_loop and pred and (op == "bra" or op.startswith("bra.")):
            tgt = ops[0].strip().rstrip(";") if ops else ""
            if tgt not in loop_header_labels:
                mix["pred_non_backedge_branch_in_loop"] += 1

    return _InstructionMix(
        mix, cache_hinted_loads, wait_group_zero_in_loop,
        unsigned_pow2_div_in_loop, has_wgmma_op, has_tcgen05_op,
    )


def _diagnose(
    kname: str,
    facts: _InstructionMix,
    dep_summary: dict[str, Any],
    cap: ArchCapability | None,
    resolved_target_str: str | None,
    target_has_a_suffix: bool,
    policy: AuditPolicy,
) -> list[dict[str, Any]]:
    """Apply the configured thresholds to facts about one kernel."""
    findings: list[dict[str, Any]] = []
    mix: dict[str, int] = facts.counts
    if mix["explicit_local_memory_ops"] > 0:
        in_lp_n = mix["explicit_local_memory_in_loop"]
        findings.append(
            {
                "code": "PTX-PERF-LOCAL-MEM",
                "severity": "high" if in_lp_n > 0 else "medium",
                "kernel": kname,
                "message": (
                    f"Detected {mix['explicit_local_memory_ops']} explicit PTX local-memory op(s) "
                    f"({in_lp_n} inside loop). Note: PTX local ops indicate thread-private local storage "
                    "(or pre-ptxas spills); verify actual compiler spills with `ptxas --verbose`."
                ),
                "fix": "Inspect whether local arrays can stay in registers/SMEM, and verify `spill stores/loads == 0` in `ptxas --verbose`.",
                "evidence": "STATIC",
            }
        )
    if cap is not None:
        if facts.has_wgmma_op and (not cap.has_wgmma or (cap.arch in policy.wgmma_requires_suffix and not target_has_a_suffix)):
            findings.append(
                {
                    "code": "PTX-PERF-ISA-WGMMA-UNSUPPORTED",
                    "severity": "high",
                    "kernel": kname,
                    "message": f"Kernel uses Hopper `wgmma` instructions, which require `sm_90a` and are unsupported on target `{resolved_target_str or cap.arch}`.",
                    "fix": f"Lower MMA to `{cap.mma_atom('bf16')[0]}` on `{cap.arch}` or compile for `sm_90a` on H100/H200.",
                    "evidence": "STATIC",
                }
            )
        if facts.has_tcgen05_op and not cap.has_tcgen05:
            findings.append(
                {
                    "code": "PTX-PERF-ISA-TCGEN05-UNSUPPORTED",
                    "severity": "high",
                    "kernel": kname,
                    "message": f"Kernel uses datacenter Blackwell `tcgen05` instructions, unsupported on `{cap.arch}`.",
                    "fix": f"Use `{cap.mma_atom('bf16')[0]}` + TMA (`cp.async.bulk`) on `{cap.arch}`.",
                    "evidence": "STATIC",
                }
            )

    # Global memory width observation (NO unconditional float4/max_contiguous claim — Fixes P0-04!)
    tot_gmem = mix["global_load"] + mix["global_store"]
    if tot_gmem >= policy.scalar_memory_ops and mix["global_vec128"] == 0 and mix["global_vec64"] == 0 and mix["global_vec32"] == 0 and mix["global_scalar_le32"] >= tot_gmem:
        findings.append(
            {
                "code": "PTX-PERF-SCALAR-GMEM",
                "severity": "low",
                "kernel": kname,
                "message": (
                    f"All {tot_gmem} global memory ops are <=32-bit scalar (`0` vectorized ops). "
                    "Note: 32 contiguous FP32 lanes already coalesce to 128B transactions; widening to 128-bit "
                    "vector loads is only beneficial and legal when 16B alignment, contiguity, and safe tail bounds hold."
                ),
                "fix": "Only consider 128-bit vector loads after verifying 16B base/stride alignment, contiguous elements, and safe tail handling (never drop boundary masks).",
                "evidence": "STATIC",
            }
        )

    # Serial FP RAW chain vs strict additive reduction candidate (Fixes P0-02!)
    if dep_summary["max_reassociable_add_chain"] >= policy.fp_chain:
        findings.append(
            {
                "code": "PTX-PERF-REDUCTION-CHAIN-CANDIDATE",
                "severity": "low",
                "kernel": kname,
                "message": (
                    f"Observed a {dep_summary['max_reassociable_add_chain']}-deep single-accumulator additive FP chain "
                    f"on `{dep_summary['reassociable_add_reg']}` inside a single basic block (structural parallelism={dep_summary['reassociable_add_block_parallelism']})."
                ),
                "fix": (
                    "Potential multi-accumulator unrolling candidate ONLY if operands are independent across iterations, "
                    "floating-point reassociation is permitted, and numerical parity is re-verified."
                ),
                "evidence": "DERIVED",
            }
        )
    elif dep_summary["max_serial_fp_chain"] >= policy.fp_chain:
        findings.append(
            {
                "code": "PTX-PERF-SERIAL-FP-RAW-CHAIN",
                "severity": "low",
                "kernel": kname,
                "message": (
                    f"Observed a {dep_summary['max_serial_fp_chain']}-deep serial FP RAW dependency chain on "
                    f"`{dep_summary['serial_fp_reg']}` (may be a non-reassociable recurrence such as Horner evaluation; "
                    "do NOT split into independent accumulators without proving algebraic equivalence)."
                ),
                "fix": "Diagnostic only: check whether independent parallel work (e.g. multiple outputs/rows) can be interleaved without altering recurrence semantics.",
                "evidence": "DERIVED",
            }
        )

    # Near load-to-use observation (distinct load count vs edge count, no global cp.async suppression — Fixes P1-10!)
    tot_near_loads = int(dep_summary["near_consumed_load_count"])
    tot_near_edges = int(dep_summary["near_load_use_edges"])
    if tot_near_loads >= policy.near_loads:
        findings.append(
            {
                "code": "PTX-PERF-NEAR-LDG-USE",
                "severity": "low",
                "kernel": kname,
                "message": (
                    f"Found {tot_near_loads} unique `ld.global` op(s) ({tot_near_edges} RAW edge(s)) consumed within "
                    f"<={policy.near_distance} virtual PTX instructions. Note: `ptxas` may reschedule instructions in SASS."
                ),
                "fix": "Inspect SASS/NCU long-scoreboard stalls; if confirmed memory-latency bound, consider multi-stage software pipelining or higher occupancy.",
                "evidence": "DERIVED",
            }
        )

    # wait_group 0 observation (NO blind relaxation to wait_group 1/2 — Fixes P0-01!)
    if facts.wait_group_zero_in_loop > 0:
        findings.append(
            {
                "code": "PTX-PERF-WAIT-GROUP-ZERO",
                "severity": "low",
                "kernel": kname,
                "message": (
                    f"Observed {facts.wait_group_zero_in_loop} `cp.async.wait_group 0` instruction(s) inside a loop "
                    "(waits for all committed async groups before proceeding)."
                ),
                "fix": (
                    "Do NOT blindly relax `wait_group 0` on single-buffered or immediate-consume loops (causes data races). "
                    "Only overlap stages after introducing >=2 distinct SMEM buffers and proving complete(P_i) < read(C_i) < overwrite(P_{i+S})."
                ),
                "evidence": "STATIC",
            }
        )

    # Integer div/rem in loop (strictly separates unsigned power-of-two vs signed — Fixes P0-03!)
    tot_int_div = mix["int_div_rem_in_loop_unsigned"] + mix["int_div_rem_in_loop_signed"]
    if tot_int_div > 0:
        if mix["int_div_rem_in_loop_signed"] > 0:
            div_fix = (
                "Contains SIGNED integer `div`/`rem` — do NOT blindly replace with arithmetic shifts/bitmasks "
                "(not equivalent for negative dividends, e.g. `-3 / 2 == -1 != -2`, `-3 % 2 == -1 != 1`). "
                "First check SASS to see if `ptxas` already strength-reduced constant divisors; only optimize with proven non-negative bounds or truncation-toward-zero bias."
            )
        elif facts.unsigned_pow2_div_in_loop > 0:
            div_fix = (
                f"Contains {facts.unsigned_pow2_div_in_loop} unsigned power-of-two constant `div`/`rem` op(s) where "
                "`shr`/`and` is algebraically exact (check if `ptxas` already lowered it in SASS)."
            )
        else:
            div_fix = "Check SASS to verify whether `ptxas` already strength-reduced constant unsigned divisors; hoist invariant reciprocals when dynamic."
        findings.append(
            {
                "code": "PTX-PERF-INT-DIV-IN-LOOP",
                "severity": "low",
                "kernel": kname,
                "message": (
                    f"Observed {tot_int_div} integer `div`/`rem` op(s) in loop "
                    f"(unsigned={mix['int_div_rem_in_loop_unsigned']}, signed={mix['int_div_rem_in_loop_signed']})."
                ),
                "fix": div_fix,
                "evidence": "STATIC",
            }
        )

    # Synchronous global->shared staging check requires BOTH global_load AND shared_store!
    if cap is not None and cap.has_cp_async and mix["global_load"] >= policy.sync_global_loads and mix["shared_store"] >= policy.sync_shared_stores and mix["async_copy_data"] == 0:
        findings.append(
            {
                "code": "PTX-PERF-SYNC-GMEM-TO-SMEM",
                "severity": "low",
                "kernel": kname,
                "message": f"Observed {mix['global_load']} `ld.global` + {mix['shared_store']} `st.shared` with 0 `cp.async`/TMA copy ops on `{cap.arch}`.",
                "fix": "If staging contiguous tiles from global memory to shared memory, evaluate `cp.async` / TMA multi-stage buffering (with explicit barrier/overwrite ordering).",
                "evidence": "STATIC",
            }
        )

    return findings


def audit_ptx_performance(
    ptx_source: str | Path,
    *,
    arch: str | None = None,
    device: GPU | None = None,
    ptxas_log: str | Path | None = None,
    threads_per_cta: int | None = None,
    dynamic_smem_bytes: int | None = None,
) -> dict[str, Any]:
    """Statically audit PTX instruction counts, per-block virtual-reg RAW chains, ISA match, and optional ptxas log."""
    policy: AuditPolicy = PTX_AUDIT["default"]
    parsed = parse_program(ptx_source)
    mod_target: str | None = parsed.get("target")

    # Separate module target resolution from explicit deployment target override (preserve mod `.target` `'a'` suffix unless explicit arch overrides)
    explicit_target = arch if arch is not None else (device.arch if device is not None else None)
    mod_dev, mod_known, _ = _resolve_device_for_arch(mod_target)
    if arch is not None:
        resolved_target_str: str | None = arch
    elif device is not None:
        resolved_target_str = mod_target if (mod_known and mod_dev is not None and mod_dev.arch == device.arch) else device.arch
    else:
        resolved_target_str = mod_target
    cap_dev, arch_known, target_has_a_suffix = _resolve_device_for_arch(resolved_target_str)
    if cap_dev is None and device is not None:
        cap_dev = device
        arch_known = True
    cap = get_arch_capability(cap_dev) if cap_dev is not None else None

    kernel_reports: list[dict[str, Any]] = []
    all_findings: list[dict[str, Any]] = []

    for entry in parsed.get("kernels") or []:
        kname = str(entry.get("name", "<entry>"))
        insts: list[dict[str, Any]] = list(entry.get("instructions") or [])
        cfg = entry.get("cfg") or {}
        blocks, loop_inst_indices, headers = candidate_blocks(insts, cfg)
        facts: _InstructionMix = _classify_instructions(insts, loop_inst_indices, headers)
        dep_summary: dict[str, Any] = summarize_dependencies(blocks, policy.near_distance)
        findings: list[dict[str, Any]] = _diagnose(
            kname, facts, dep_summary, cap, resolved_target_str, target_has_a_suffix, policy
        )
        all_findings.extend(findings)
        kernel_reports.append(
            {
                "kernel": kname,
                "n_instructions": len(insts),
                "has_loop": bool(loop_inst_indices),
                "loop_instructions": len(loop_inst_indices),
                "instruction_mix": facts.counts,
                "cache_hinted_loads": facts.cache_hinted_loads,
                "dependency_analysis": dep_summary,
                "findings": findings,
            }
        )

    # Strict kernel-identity binding for optional ptxas_log (Fixes P1-01 & P1-02!)
    ptxas_rep = (
        parse_ptxas_log(
            ptxas_log,
            threads_per_cta=threads_per_cta,
            dynamic_smem_bytes=dynamic_smem_bytes,
            device=cap_dev,
        )
        if ptxas_log is not None
        else None
    )
    ptx_entry_names = {kr["kernel"] for kr in kernel_reports}
    matched_ptxas: list[dict[str, Any]] = []
    unmatched_ptxas: list[dict[str, Any]] = []
    eff_target_canon = _canon_ptx_arch(resolved_target_str)
    eff_base_canon = _canon_ptx_arch(cap.arch) if cap is not None else None
    if ptxas_rep is not None:
        for pk in ptxas_rep["kernels"]:
            pk_name = pk.get("kernel")
            pk_arch_c = _canon_ptx_arch(pk.get("target_arch"))
            arch_compat = True
            if pk_arch_c is not None:
                if eff_target_canon is not None:
                    arch_compat = pk_arch_c == eff_target_canon
                elif eff_base_canon is not None:
                    arch_compat = pk_arch_c.rstrip("a") == eff_base_canon.rstrip("a")
            if pk_name is not None and pk_name in ptx_entry_names and arch_compat:
                matched_ptxas.append({**pk, "binding": "MATCHED_BY_NAME"})
                if pk.get("has_register_spill") is True:
                    all_findings.append(
                        {
                            "code": "PTXAS-COMPILED-SPILL",
                            "severity": "high",
                            "kernel": pk_name,
                            "message": (
                                f"Matched `ptxas` spill on `{pk_name}`: {pk['spill_store_bytes']} B spill stores / "
                                f"{pk['spill_load_bytes']} B spill loads ({pk['registers']} regs)."
                            ),
                            "fix": (
                                f"Reduce live registers below {pk['next_reg_cliff_down']} regs/thread or lower tile/stages."
                                if pk.get("next_reg_cliff_down")
                                else "Reduce live registers or lower tile/stages and re-check `ptxas --verbose`."
                            ),
                            "evidence": "COMPILED",
                        }
                    )
            elif pk_name is not None and pk_name in ptx_entry_names and not arch_compat:
                unmatched_ptxas.append({**pk, "binding": "UNMATCHED_ARCH_MISMATCH"})
            else:
                unmatched_ptxas.append({**pk, "binding": "UNMATCHED"})

    if ptxas_rep is None:
        ptxas_ev = "UNAVAILABLE"
    elif not matched_ptxas:
        ptxas_ev = "UNMATCHED" if ptxas_rep["n_kernels"] > 0 else ptxas_rep["evidence"]
    elif all(m["evidence"] == "COMPILED" for m in matched_ptxas):
        ptxas_ev = "COMPILED"
    else:
        ptxas_ev = "PARTIAL"

    # Aggregate theoretical occupancy evidence across ALL matched kernels (never blindly take [0]! Fixes R2 P1 #6!)
    if not matched_ptxas:
        occ_ev_agg = "UNAVAILABLE"
    else:
        ev_set = {str(m.get("occupancy_evidence", "UNAVAILABLE")) for m in matched_ptxas}
        if ev_set == {"DERIVED"}:
            occ_ev_agg = "DERIVED"
        elif "DERIVED" in ev_set or "ESTIMATED" in ev_set:
            occ_ev_agg = "ESTIMATED"
        else:
            occ_ev_agg = "UNAVAILABLE"

    ptx_parse_status = str(parsed.get("status") or "ok")
    ptx_parse_errors = list(parsed.get("parse_errors") or [])
    if ptx_parse_status == "parse_error" or ptx_parse_errors:
        instr_ev = "PARTIAL" if kernel_reports else "UNPARSED"
    else:
        instr_ev = "STATIC"

    out_audit: dict[str, Any] = {
        "status": "parse_error" if (ptx_parse_status == "parse_error" or (ptx_parse_errors and not kernel_reports)) else ("partial" if ptx_parse_errors else "ok"),
        "target_arch": cap.arch if cap is not None else "UNKNOWN",
        "target_arch_known": bool(arch_known),
        "module_ptx_target": mod_target,
        "requested_target": explicit_target,
        "n_kernels": len(kernel_reports),
        "n_findings": len(all_findings),
        "high_severity_count": sum(1 for f in all_findings if f["severity"] == "high"),
        "kernels": kernel_reports,
        "ptxas_compiled": ptxas_rep,
        "matched_ptxas_kernels": matched_ptxas,
        "unmatched_ptxas_kernels": unmatched_ptxas,
        "findings": all_findings,
        "evidence": {
            "instruction_counts_and_local_ops": instr_ev,
            "per_block_virtual_reg_raw_chains": "DERIVED" if kernel_reports else "UNAVAILABLE",
            "ptxas_registers_and_spills": ptxas_ev,
            "theoretical_occupancy": occ_ev_agg,
            "caveat": (
                "PTX is virtual assembly prior to ptxas SASS lowering and register allocation; "
                "provide a matched `ptxas --verbose` log (plus launch threads_per_cta and dynamic_smem_bytes) "
                "for compiled register/spill evidence."
            ),
        },
    }
    if ptx_parse_errors:
        out_audit["parse_errors"] = ptx_parse_errors
    return out_audit
