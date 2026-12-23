"""
ptx_verify -- Clean-room TensorLean-inspired (arXiv:2612.05654) static & symbolic PTX/Triton
audit, Z3 counterexample engine, inductive FP round-off bound analyzer, semiring loop-invariant
candidate extractor, and Lean 4 Spec.KernelSpec generator.

Implements four complementary analysis pillars derived from the published TensorLean paper:
  1. Symbolic Happens-Before Graph & DLF/DRF Audit (Section 4.1-4.2, Section 6.2):
     Parses PTX modules (`.entry` and `.func` with direct call inlining) into basic blocks,
     CFG with explicit virtual EXIT, dominators/post-dominators, natural & irreducible loops
     (Tarjan SCCs), per-instruction reaching definitions, predicate-split sync dataflow, and
     happens-before graphs (`mbarrier`, `bar.sync`, `bar.warp.sync`, `barrier.cluster`,
     `elect.sync`, `wgmma`, `tcgen05`, `cp.async`, TMA, `st.bulk`, `fence.proxy.async`),
     checking 11 concrete synchronization/race/deadlock bug classes including topological
     node-rank cycle detection (`rank_node(v) > rank_node(u)`, Fig. 10) and Fig. 15 exemptions.
  2. Z3 Symbolic Integer/Loop/TMA Witness Generation (Section 4.2, Section 5.1, Section 6.2):
     Uses Z3 `BitVec(32)` vs unbounded `Int` queries (with matching pure-Python fallback if
     `z3` is unavailable) to emit concrete counterexamples for signed `int32` offset wraparound,
     reachable 32-bit tile-loop non-termination, and unaligned 2D TMA / unmasked tile overwrites.
  3. Inductive Floating-Point Round-Off Bounds & NaN/FTZ Guards (Section 4.4, Eqs. 1-7, Tables 2-3):
     Propagates `(lo, hi, atol, rtol)` with explicit overflow and singular-domain tracking across
     IEEE ops, `.approx` SFU ops (`ex2.approx` 2 ulp, `rcp.approx` 1 ulp, `rsqrt.approx` 2 ulp),
     input/output FTZ error, precision casts, and cancellation-safe permutation-invariant atomic
     reductions; checks `equal`/`allclose`/`scaled` tolerances and flags `-inf - (-inf)` NaN
     and `.ftz` subnormal hazards.
  4. Candidate Semiring Tile-Loop Invariants & Lean 4 Spec Skeleton Emitter (Section 3, 5.1-5.2):
     Extracts syntactic candidate recurrences over `(+, *)`, `(max, +)`, online-softmax rescaling,
     and address-indexed `(overwrite, _)` ring buffers, and generates TensorLean `Spec.KernelSpec`
     Lean 4 skeletons plus a hygiene-gated bridge for local Lean repositories.

Scope Note: `verify_ptx_kernel` and `verify_triton_kernel` are static/symbolic audits inspired
by TensorLean (arXiv:2612.05654); they are NOT a full machine-checked Lean 4 PTX proof engine.
A `pass` result indicates only that the executed static/symbolic rules reported no violations.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Mapping

from proofline.config import settings
from proofline.evidence._fp_bounds import _CANON_DTYPE as _CANON_DTYPE
from proofline.evidence._fp_bounds import (
    _ensure_json_finite,
    _validate_input_bound,
    _validate_positive_int,
    _validate_spec_tol,
)
from proofline.evidence._fp_bounds import _normalize_fp_dtype as _normalize_fp_dtype
from proofline.evidence._fp_bounds import infer_fp_error_bound as infer_fp_error_bound
from proofline.evidence.formats import FP_ANALYSIS, AnalysisPolicy
from proofline.evidence.ptx.audit import _analyze_ptx_kernel
from proofline.evidence.ptx.lean_bridge import (
    run_tensorlean_bridge as run_tensorlean_bridge,
)
from proofline.evidence.ptx.parser import parse_program
from proofline.evidence.ptx.parser import parse_ptx_kernels as parse_ptx_kernels
from proofline.evidence.ptx.reader import is_ptx_file_path as is_ptx_file_path
from proofline.evidence.ptx.tensorlean import (
    emit_tensorlean_spec as emit_tensorlean_spec,
)
from proofline.evidence.ptx.triton_lowering import (
    _ast_call_name,
    _extract_triton_ast_unwrapped,
    _lower_triton_expr_to_fp_ops,
    _resolve_ptr_elem_dtype,
)
from proofline.evidence.ptx.triton_symbolic import _audit_triton_ast_symbolic
from proofline.evidence.ptx.witnesses import _try_import_z3
from proofline.evidence.ptx.witnesses import (
    _z3_check_loop_nonterm_s32 as _z3_check_loop_nonterm_s32,
)
from proofline.evidence.ptx_policy import allowed_architectures, default_architecture
from proofline.evidence.triton_launch import launch_parameters
from proofline.hardware.devices import GPU, parse_device_spec

SCOPE_NOTE = (
    "Static and symbolic PTX/Triton audit inspired by TensorLean (arXiv:2612.05654). "
    "Checks listed synchronization happens-before rules, Z3 int32/loop/TMA witnesses, inductive FP "
    "round-off bounds, and candidate semiring tile-loop invariants; it is NOT a full machine-checked "
    "Lean 4 PTX proof. A 'pass' status means the executed rules reported no findings."
)


def _normalize_arch(arch: str | None) -> str | None:
    if arch is None:
        return None
    if not isinstance(arch, str) or not arch.strip():
        raise ValueError(f"arch must be a non-empty string or None, got {arch!r}")
    allowed: Mapping[str, str] = allowed_architectures()
    key = arch.strip().lower()
    if key in allowed:
        return allowed[key]
    raise ValueError(
        f"Unsupported or unknown GPU arch {arch!r}; expected one of "
        f"{', '.join(sorted(set(allowed.values())))}"
    )


def _audit_limits(max_dim: int | None, input_bound: float | None) -> tuple[int, float]:
    defaults: Mapping[str, Any] = settings("verify_ptx")
    return (
        _validate_positive_int(defaults["max_dim"] if max_dim is None else max_dim, "max_dim"),
        _validate_input_bound(
            defaults["input_bound"] if input_bound is None else input_bound,
            "input_bound", allow_zero=False,
        ),
    )


def verify_ptx_kernel(
    ptx_source: str | Path,
    *,
    arch: str | None = None,
    spec_tol: dict[str, Any] | None = None,
    max_dim: int | None = None,
    use_z3: bool = True,
    input_bound: float | None = None,
) -> dict[str, Any]:
    """Audit PTX source or `.ptx` file across synchronization/race/deadlock, Z3 integer/loop/TMA, FP error, and loop invariants."""
    norm_arch = _normalize_arch(arch)
    md: int
    in_bnd: float
    md, in_bnd = _audit_limits(max_dim, input_bound)
    if not isinstance(use_z3, bool):
        raise ValueError(f"use_z3 must be a bool, got {use_z3!r}")
    norm_tol = _validate_spec_tol(spec_tol)

    parsed = parse_program(ptx_source)
    parse_errors = list(parsed.get("parse_errors", []))
    target_arch = norm_arch or (parsed["target"] or default_architecture())

    all_findings: list[dict[str, Any]] = []
    kernel_summaries: list[dict[str, Any]] = []
    solver_backend = "z3" if (use_z3 and _try_import_z3() is not None) else "static_fallback"

    for pe in parse_errors:
        all_findings.append({
            "code": str(pe.get("code", "PTX-PARSE-ERROR")),
            "category": "parse_error",
            "severity": "high",
            "kernel": str(pe.get("kernel", "<module>")),
            "line": int(pe.get("line", 1)),
            "instr_idx": -1,
            "message": str(pe.get("message", "PTX parse error")),
            "counterexample": None,
            "reference": "PTX ISA",
        })

    if parsed["n_kernels"] == 0:
        all_findings.append({
            "code": "PTX-PARSE-NO-ENTRY",
            "category": "parse_error",
            "severity": "high",
            "kernel": "<module>",
            "line": 1,
            "instr_idx": -1,
            "message": "No PTX `.entry` kernel definitions were found.",
            "counterexample": None,
            "reference": "PTX ISA",
        })

    # Still analyze every successfully parsed kernel for diagnostics even if another entry was truncated! (#51 #2)
    for k in parsed["kernels"]:
        ksum, kfind, ksolv = _analyze_ptx_kernel(
            k,
            parsed["shared_globals"],
            arch=target_arch,
            spec_tol=norm_tol,
            max_dim=md,
            use_z3=use_z3,
            input_bound=in_bnd,
        )
        kernel_summaries.append(ksum)
        all_findings.extend(kfind)
        if ksolv == "z3":
            solver_backend = "z3"

    n_high = sum(1 for f in all_findings if f["severity"] == "high")
    n_med = sum(1 for f in all_findings if f["severity"] == "medium")
    n_low = sum(1 for f in all_findings if f["severity"] == "low")
    # True ONLY when an actual Z3 solver produced a witness (NEVER static_fallback! MATH-13)
    has_z3_ce = any(
        isinstance(f.get("counterexample"), dict) and f["counterexample"].get("solver") == "z3"
        for f in all_findings
    )
    all_complete = all(ks.get("analysis_complete", True) for ks in kernel_summaries)
    any_budget_exhausted = any(ks.get("budget_exhausted", False) for ks in kernel_summaries)

    if parse_errors or parsed["n_kernels"] == 0:
        status = "parse_error"
        ok = False
    elif n_high > 0:
        status = "fail"
        ok = False
    elif not all_complete:
        status = "inconclusive"
        ok = False
    elif n_med > 0:
        status = "warn"
        ok = True
    else:
        status = "pass"
        ok = True

    return _ensure_json_finite({
        "status": status,
        "ok": ok,
        "target_arch": target_arch,
        "solver_backend": solver_backend,
        "analysis_complete": bool(all_complete and not parse_errors and parsed["n_kernels"] > 0),
        "budget_exhausted": bool(any_budget_exhausted),
        "kernels": kernel_summaries,
        "findings": all_findings,
        "summary": {
            "n_kernels": len(kernel_summaries),
            "n_high": n_high,
            "n_medium": n_med,
            "n_low": n_low,
            "has_z3_counterexample": has_z3_ce,
        },
        "scope_note": SCOPE_NOTE,
    })


def verify_triton_kernel(
    kernel_obj: Any,
    *,
    grid: int | tuple[int, ...] | None = None,
    block_sizes: dict[str, int] | None = None,
    dtype: str | None = None,
    gpu: GPU | str | None = None,
    max_dim: int | None = None,
    use_z3: bool = True,
    spec_tol: dict[str, Any] | None = None,
    input_bound: float | None = None,
) -> dict[str, Any]:
    """Symbolic safety, Z3 offset/loop/store, FP error bound, and optional compiled-PTX audit for a Triton kernel."""
    from proofline.evidence.triton_lint import lint_triton_kernel

    policy: AnalysisPolicy = FP_ANALYSIS["default"]
    grid, block_sizes = launch_parameters(grid, block_sizes)
    dt: str = _normalize_fp_dtype(settings("analysis")["dtype"] if dtype is None else dtype, "dtype")
    md: int
    in_bnd: float
    md, in_bnd = _audit_limits(max_dim, input_bound)
    if not isinstance(use_z3, bool):
        raise ValueError(f"use_z3 must be a bool, got {use_z3!r}")
    norm_tol = _validate_spec_tol(spec_tol)

    device: GPU = parse_device_spec(gpu if gpu is not None else settings("analysis")["gpu"])[0]

    # Always resolve AST strictly from the UNWRAPPED kernel `jf`, never an outer wrapper `_src`! (#72 #6)
    jf, meta_defaults, fn_def, parsed_fn_name = _extract_triton_ast_unwrapped(kernel_obj)

    kernel_name = parsed_fn_name or getattr(jf, "__name__", None) or getattr(kernel_obj, "__name__", "triton_kernel")
    meta: dict[str, int] = {str(k): int(v) for k, v in meta_defaults.items() if isinstance(v, int) and not isinstance(v, bool)}
    if block_sizes:
        meta.update({str(k): int(v) for k, v in block_sizes.items()})

    # Check if compiled PTX is attached on `.asm["ptx"]` (prefer unwrapped `jf` first)
    attached_ptx: str | None = None
    asm_obj = getattr(jf, "asm", None) or getattr(kernel_obj, "asm", None)
    if isinstance(asm_obj, dict) and isinstance(asm_obj.get("ptx"), str) and asm_obj["ptx"].strip():
        attached_ptx = asm_obj["ptx"]

    # Hard soundness gate (#51 #3, MATH-07): if BOTH AST and compiled PTX are unavailable, return parse_error!
    if fn_def is None and attached_ptx is None:
        return _ensure_json_finite({
            "status": "parse_error",
            "ok": False,
            "kernel": kernel_name,
            "device": device.name,
            "dtype": dt,
            "input_bound": in_bnd,
            "solver_backend": "not_run",
            "lint_metrics": None,
            "fp_error_bound": {
                "status": "unavailable",
                "reason": "no inspectable Triton Python AST or compiled .asm['ptx'] available",
            },
            "ptx_audit": None,
            "findings": [
                {
                    "code": "TRITON-PARSE-UNAVAILABLE",
                    "category": "parse_error",
                    "severity": "high",
                    "kernel": kernel_name,
                    "line": 1,
                    "message": f"Cannot audit target '{kernel_name}': neither Python AST source nor compiled `.asm['ptx']` is available.",
                    "counterexample": None,
                    "reference": "arXiv:2612.05654",
                }
            ],
            "summary": {
                "n_high": 1,
                "n_medium": 0,
                "n_low": 0,
                "has_z3_counterexample": False,
            },
            "scope_note": SCOPE_NOTE,
        })

    lint_rep = lint_triton_kernel(
        kernel_obj,
        grid=grid,
        block_sizes=block_sizes,
        dtype=dt,
        gpu=device,
        verify_symbolic=False,
        max_dim=md,
    )

    findings, solver_backend, ast_stats = _audit_triton_ast_symbolic(
        fn_def,
        kernel_name,
        meta=meta,
        max_dim=md,
        use_z3=use_z3,
        grid=grid,
    )

    # Audit attached `.asm["ptx"]` forwarding `input_bound` & `spec_tol` (#51 #4)
    ptx_audit: dict[str, Any] | None = None
    if attached_ptx is not None:
        ptx_audit = verify_ptx_kernel(
            attached_ptx,
            arch=device.arch if str(device.arch).startswith("sm") else None,
            spec_tol=norm_tol,
            max_dim=md,
            use_z3=use_z3,
            input_bound=in_bnd,
        )
        findings.extend(ptx_audit["findings"])
        if ptx_audit["solver_backend"] == "z3":
            solver_backend = "z3"

    # Per-store SSA op-DAG lowering & connected-producer template matching — NEVER fabricate fake `[-42, 42]`! (#72 #2/#3, #73 #4)
    fp_bound: dict[str, Any]
    if fn_def is not None:
        store_records = ast_stats.get("store_records") or []
        ssa_defs = ast_stats.get("ssa_defs") or {}
        n_atom: int = policy.triton_atomic_writers if ast_stats["has_atomic"] else 1
        red_len: int = max(1, int(next(
            (meta[key] for key in ("BLOCK_K", "BLOCK_N", "BLOCK_M", "BLOCK_SIZE") if key in meta),
            policy.reduction_len,
        )))

        def _connected_ops_for_store(expr_nd: ast.AST, bind_map: dict[str, int]) -> dict[str, bool]:
            """Inspect ONLY the producer DAG connected to `expr_nd` (ignores dead unrelated statements like `junk = tl.sum(...)`!)."""
            flags = {
                "has_dot": False,
                "has_exp": False,
                "has_max": False,
                "has_reduce": False,
                "has_rsqrt": False,
                "has_div": False,
                "has_pow": False,
                "has_unknown_math": False,
            }
            seen_vids: set[int] = set()

            def _scan_expr(nd: ast.AST, bmap: dict[str, int], depth: int = 0) -> None:
                if depth > 40:
                    return
                for sub in ast.walk(nd):
                    if isinstance(sub, ast.BinOp):
                        if isinstance(sub.op, ast.Div):
                            flags["has_div"] = True
                        elif isinstance(sub.op, ast.Pow):
                            flags["has_pow"] = True
                    elif isinstance(sub, ast.Call):
                        cn = _ast_call_name(sub)
                        if cn == "dot":
                            flags["has_dot"] = True
                        elif cn in ("exp", "exp2"):
                            flags["has_exp"] = True
                        elif cn == "maximum":
                            flags["has_max"] = True
                        elif cn == "max":
                            flags["has_max"] = True
                            flags["has_reduce"] = True
                        elif cn in ("sum", "min", "argmax", "argmin"):
                            flags["has_reduce"] = True
                        elif cn in ("rsqrt", "sqrt"):
                            flags["has_rsqrt"] = True
                        elif cn in ("div", "fdiv"):
                            flags["has_div"] = True
                        elif cn in ("sin", "cos", "log", "log2", "erf", "tanh", "sigmoid", "where"):
                            flags["has_unknown_math"] = True
                    elif isinstance(sub, ast.Name):
                        vid = bmap.get(sub.id)
                        if vid is not None and vid not in seen_vids:
                            seen_vids.add(vid)
                            sd = ssa_defs.get(vid)
                            if sd:
                                if sd.get("expr") is not None:
                                    _scan_expr(sd["expr"], sd["bindings"], depth + 1)
                                for ex_e in sd.get("extra_exprs", []):
                                    _scan_expr(ex_e, sd["bindings"], depth + 1)

            _scan_expr(expr_nd, bind_map, 0)
            return flags

        def _unavailable_fp_bound(reason: str) -> dict[str, Any]:
            return {
                "status": "unavailable",
                "kind": "unmodeled",
                "dtype": dt,
                "accum_dtype": policy.accum_dtype,
                "reduction_len": None,
                "input_bound": in_bnd,
                "approx_exp": bool(ast_stats["has_exp"]),
                "atomic_writers": n_atom,
                "permutation_invariant": None,
                "domain_valid": False,
                "may_overflow": False,
                "domain_issue": reason,
                "lo": None,
                "hi": None,
                "atol": None,
                "rtol": None,
                "max_total_error": None,
                "spec_tol": norm_tol,
                "within_tol": False if norm_tol is not None else None,
                "tol_status": "unproved" if norm_tol is not None else "not_checked",
                "tol_margin": None,
                "template_matched": False,
                "scope_note": reason,
                "trace": [],
            }

        def _is_direct_reduction_expr(expr_nd: ast.AST, bind_map: dict[str, int], depth: int = 0) -> bool:
            """Return True ONLY when `expr_nd` is a pure reduction (or loop-accumulated variable) with NO outer arithmetic (#83 #5, #84 #3)."""
            if depth > 20:
                return False
            if isinstance(expr_nd, ast.Name):
                vid = bind_map.get(expr_nd.id)
                if vid is None:
                    return False
                sd = ssa_defs.get(vid)
                if sd is None:
                    return False
                if sd.get("ambiguous"):
                    # Loop-accumulated reduction variable (no outer arithmetic on the stored name itself)
                    return True
                if sd.get("expr") is not None:
                    return _is_direct_reduction_expr(sd["expr"], sd["bindings"], depth + 1)
                return False
            if isinstance(expr_nd, ast.Call):
                return _ast_call_name(expr_nd) in ("sum", "max", "min")
            return False

        def _match_template(fl: dict[str, bool], *, expr_nd: ast.AST | None = None, bind_map: dict[str, int] | None = None) -> str | None:
            if fl.get("has_pow"):
                return None
            if fl["has_dot"] and fl["has_exp"] and fl["has_max"] and not fl["has_div"] and not fl["has_unknown_math"]:
                return "flash_attention"
            if fl["has_dot"] and not fl["has_div"] and not fl["has_unknown_math"]:
                return "gemm"
            if fl["has_exp"] and fl["has_max"] and not fl["has_div"] and not fl["has_unknown_math"]:
                return "online_softmax"
            if fl["has_rsqrt"] and fl["has_reduce"] and not fl["has_div"] and not fl["has_unknown_math"]:
                return "layernorm"
            if fl["has_reduce"] and not fl["has_div"] and not fl["has_unknown_math"]:
                # Never drop outer arithmetic (`tl.sum(x, 0) * c`) by falling back to a bare `"reduction"` template! (#83 #5, #84 #3)
                if expr_nd is not None and bind_map is not None and not _is_direct_reduction_expr(expr_nd, bind_map):
                    return None
                return "reduction"
            return None

        if store_records:
            store_results: list[dict[str, Any]] = []
            for srec in store_records:
                if srec.get("unresolved") or srec.get("expr") is None:
                    reason_u = f"Unresolved tl.store at line {srec['line']}: {srec.get('unresolved_reason') or 'missing value/pointer'}."
                    sr = _unavailable_fp_bound(reason_u)
                    sr["store_line"] = srec["line"]
                    store_results.append(sr)
                    findings.append({
                        "code": "TRITON-FP-UNPROVED",
                        "category": "fp_tolerance",
                        "severity": "high",
                        "kernel": kernel_name,
                        "line": int(srec["line"]),
                        "message": reason_u,
                        "counterexample": None,
                        "reference": "arXiv:2612.05654 §4.4",
                    })
                    continue

                dst_dt, dst_err = _resolve_ptr_elem_dtype(srec.get("ptr_expr"), srec["bindings"], ssa_defs, dt)
                if dst_err is not None or dst_dt is None:
                    op_list, ok_low, low_err = None, False, dst_err or "unresolved store pointer element dtype"
                else:
                    op_list, ok_low, low_err = _lower_triton_expr_to_fp_ops(
                        srec["expr"], srec["bindings"], ssa_defs, dt, in_bnd, meta_map=meta, dst_dtype=dst_dt,
                    )
                if ok_low and op_list:
                    sr = infer_fp_error_bound(
                        op_list,
                        dtype=dst_dt or dt,
                        accum_dtype=dst_dt or dt,
                        input_bound=in_bnd,
                        atomic_writers=n_atom,
                        spec_tol=norm_tol,
                    )
                    sr = dict(sr)
                    sr["status"] = "available"
                    sr["template_matched"] = True
                    sr["store_line"] = srec["line"]
                    store_results.append(sr)
                    if not sr["domain_valid"] or sr["may_overflow"]:
                        findings.append({
                            "code": "TRITON-FP-DOMAIN",
                            "category": "fp_domain_overflow",
                            "severity": "high",
                            "kernel": kernel_name,
                            "line": int(srec["line"]),
                            "message": f"Triton stored expression (line {srec['line']}) has invalid FP domain or overflow: {sr.get('domain_issue')}.",
                            "counterexample": None,
                            "reference": "arXiv:2612.05654 §4.4",
                        })
                    elif norm_tol is not None and sr.get("within_tol") is False:
                        findings.append({
                            "code": "TRITON-FP-TOL",
                            "category": "fp_tolerance",
                            "severity": "high",
                            "kernel": kernel_name,
                            "line": int(srec["line"]),
                            "message": f"Triton stored expression (line {srec['line']}) could not be proved within spec_tol ({norm_tol['mode']}; tol_status={sr['tol_status']}).",
                            "counterexample": None,
                            "reference": "arXiv:2612.05654 §4.4 Table 3",
                        })
                else:
                    # Explicit domain/semantic lowering blockers must NEVER fall back to a coarse template! (#83 #5/#7, #84 #3–#6)
                    err_txt = str(low_err or "")
                    block_tpl = any(tok in err_txt for tok in (
                        "non-finite", "other=", "bitcast", "fp_downcast_rounding", "pointer",
                        "padding_option", "unresolved reduction lane count", "unsupported keyword",
                    ))
                    conn_fl = _connected_ops_for_store(srec["expr"], srec["bindings"])
                    tpl = None if block_tpl else _match_template(conn_fl, expr_nd=srec["expr"], bind_map=srec["bindings"])
                    if tpl is not None and dst_dt == dt:
                        sr = infer_fp_error_bound(
                            tpl,
                            dtype=dt,
                            accum_dtype=policy.accum_dtype,
                            reduction_len=red_len,
                            input_bound=in_bnd,
                            approx_exp=bool(conn_fl["has_exp"]),
                            atomic_writers=n_atom,
                            spec_tol=norm_tol,
                        )
                        sr = dict(sr)
                        sr["status"] = "available"
                        sr["template_matched"] = True
                        sr["store_line"] = srec["line"]
                        store_results.append(sr)
                        if norm_tol is not None and sr.get("within_tol") is False:
                            findings.append({
                                "code": "TRITON-FP-TOL",
                                "category": "fp_tolerance",
                                "severity": "high",
                                "kernel": kernel_name,
                                "line": int(srec["line"]),
                                "message": f"Triton kernel store (line {srec['line']}) FP bound could not be proved within spec_tol ({norm_tol['mode']}; tol_status={sr['tol_status']}).",
                                "counterexample": None,
                                "reference": "arXiv:2612.05654 §4.4 Table 3",
                            })
                    else:
                        reason_u = f"Stored expression at line {srec['line']} could not be lowered to an exact FP op-DAG ({low_err or 'unmodeled'}) and does not match a verified template."
                        sr = _unavailable_fp_bound(reason_u)
                        sr["store_line"] = srec["line"]
                        store_results.append(sr)
                        if "non-finite" in err_txt:
                            findings.append({
                                "code": "TRITON-FP-DOMAIN",
                                "category": "fp_domain_overflow",
                                "severity": "high",
                                "kernel": kernel_name,
                                "line": int(srec["line"]),
                                "message": reason_u,
                                "counterexample": None,
                                "reference": "arXiv:2612.05654 §4.4",
                            })
                        elif norm_tol is not None:
                            findings.append({
                                "code": "TRITON-FP-UNPROVED",
                                "category": "fp_tolerance",
                                "severity": "high",
                                "kernel": kernel_name,
                                "line": int(srec["line"]),
                                "message": reason_u,
                                "counterexample": None,
                                "reference": "MATH-07 / arXiv:2612.05654 §4.4",
                            })

            # Pick worst store deterministically: invalid/overflow > unproved/failing > largest max_total_error
            def _store_rank(r: dict[str, Any]) -> tuple[int, float]:
                if r.get("within_tol") is False:
                    return (0, -float(r.get("max_total_error") or 0.0))
                if not r.get("domain_valid", False) or r.get("may_overflow", False):
                    return (1, 0.0)
                if r.get("status") == "unavailable":
                    return (2, 0.0)
                return (3, -float(r.get("max_total_error") or 0.0))

            store_results.sort(key=_store_rank)
            fp_bound = dict(store_results[0])
            fp_bound["n_stores_checked"] = len(store_results)
        else:
            # No `tl.store` in AST: match structured template ONLY if explicit structured FP ops exist, else unavailable!
            tpl_body = _match_template(ast_stats)
            if tpl_body is not None:
                fp_bound = dict(infer_fp_error_bound(
                    tpl_body,
                    dtype=dt,
                    accum_dtype=policy.accum_dtype,
                    reduction_len=red_len,
                    input_bound=in_bnd,
                    approx_exp=bool(ast_stats["has_exp"]),
                    atomic_writers=n_atom,
                    spec_tol=norm_tol,
                ))
                fp_bound["status"] = "available"
                fp_bound["template_matched"] = True
                if norm_tol is not None and fp_bound.get("within_tol") is False:
                    findings.append({
                        "code": "TRITON-FP-TOL",
                        "category": "fp_tolerance",
                        "severity": "high",
                        "kernel": kernel_name,
                        "line": getattr(fn_def, "lineno", 1),
                        "message": f"Triton kernel FP bound could not be proved within spec_tol ({norm_tol['mode']}; tol_status={fp_bound['tol_status']}).",
                        "counterexample": None,
                        "reference": "arXiv:2612.05654 §4.4 Table 3",
                    })
            else:
                reason_ns = "No observable FP `tl.store` or verified structured FP template found in Triton AST."
                fp_bound = _unavailable_fp_bound(reason_ns)
                if norm_tol is not None:
                    findings.append({
                        "code": "TRITON-FP-UNPROVED",
                        "category": "fp_tolerance",
                        "severity": "high",
                        "kernel": kernel_name,
                        "line": getattr(fn_def, "lineno", 1),
                        "message": reason_ns,
                        "counterexample": None,
                        "reference": "MATH-07 / arXiv:2612.05654 §4.4",
                    })

        # Any feasible `-inf - (-inf) = NaN` finding invalidates finite FP tolerance certificates! (#73 #7)
        if any(f["code"] == "TRITON-NAN-NEGINF" for f in findings):
            fp_bound["domain_valid"] = False
            fp_bound["domain_issue"] = "feasible -inf - (-inf) = NaN hazard in Triton kernel"
            fp_bound["lo"] = None
            fp_bound["hi"] = None
            fp_bound["atol"] = None
            fp_bound["rtol"] = None
            fp_bound["max_total_error"] = None
            if norm_tol is not None:
                fp_bound["within_tol"] = False
                fp_bound["tol_status"] = "unproved"
                fp_bound["tol_margin"] = None
    else:
        fp_bound = (
            ptx_audit["kernels"][0]["fp_error_bound"]
            if (ptx_audit and ptx_audit.get("kernels") and ptx_audit["kernels"][0].get("fp_error_bound"))
            else {"status": "unavailable", "reason": "no Python AST; only compiled PTX audited"}
        )

    n_high = sum(1 for f in findings if f["severity"] == "high")
    n_med = sum(1 for f in findings if f["severity"] == "medium")
    n_low = sum(1 for f in findings if f["severity"] == "low")
    has_z3_ce = any(
        isinstance(f.get("counterexample"), dict) and f["counterexample"].get("solver") == "z3"
        for f in findings
    )

    if ptx_audit is not None and ptx_audit["status"] == "parse_error":
        status = "parse_error"
        ok = False
    elif n_high > 0:
        status = "fail"
        ok = False
    elif n_med > 0:
        status = "warn"
        ok = True
    else:
        status = "pass"
        ok = True

    return _ensure_json_finite({
        "status": status,
        "ok": ok,
        "kernel": kernel_name,
        "device": device.name,
        "dtype": dt,
        "input_bound": in_bnd,
        "solver_backend": solver_backend,
        "lint_metrics": lint_rep,
        "fp_error_bound": fp_bound,
        "ptx_audit": ptx_audit,
        "findings": findings,
        "summary": {
            "n_high": n_high,
            "n_medium": n_med,
            "n_low": n_low,
            "has_z3_counterexample": has_z3_ce,
        },
        "scope_note": SCOPE_NOTE,
    })
