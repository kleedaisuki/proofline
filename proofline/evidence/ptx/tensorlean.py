from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from proofline.config import settings
from proofline.evidence._fp_bounds import _validate_input_bound, infer_fp_error_bound
from proofline.evidence.formats import FP_ANALYSIS, AnalysisPolicy

if TYPE_CHECKING:
    from proofline._native.roundoff import Bound, SplitAttentionBounds

# ---------------------------------------------------------------------------
# Lean 4 TensorLean Spec.KernelSpec Skeleton Emitter (MATH-18, MATH-21, #51 #14)
# ---------------------------------------------------------------------------

_LEAN_KEYWORDS = frozenset({
    "abbrev", "admit", "attribute", "axiom", "builtin_initialize", "by", "catch", "class",
    "coinductive", "constant", "declare_syntax_cat", "decreasing_by", "def", "deriving", "do",
    "elab", "elab_rules", "else", "end", "example", "export", "extends", "false", "finally",
    "for", "from", "fun", "have", "hiding", "if", "import", "in", "inductive", "infix", "infixl",
    "infixr", "initialize", "instance", "lemma", "let", "local", "macro", "macro_rules", "match",
    "meta", "module", "mut", "mutual", "namespace", "noncomputable", "notation", "opaque", "open",
    "partial", "postfix", "prefix", "private", "protected", "public", "rec", "return", "scoped",
    "section", "set_option", "show", "sorry", "structure", "syntax", "termination_by", "then",
    "theorem", "true", "try", "type", "Type", "Prop", "Sort", "universe", "universes", "unsafe",
    "variable", "variables", "where", "while", "with",
})


def _lean_safe_ident(text: str, prefix: str = "Spec_") -> str:
    """Convert arbitrary text to a guaranteed non-keyword Lean 4 identifier (MATH-21)."""
    clean = re.sub(r"[^A-Za-z0-9_]", "_", str(text or ""))
    # Prefix EVERY lowercase-initial identifier, digit-initial, underscore-initial, or keyword so NO Lean 4 command/tactic keyword can ever collide!
    if (
        not clean
        or clean[0].isdigit()
        or clean.startswith("_")
        or clean[0].islower()
        or clean in _LEAN_KEYWORDS
    ):
        clean = f"{prefix}{clean}"
    if clean in _LEAN_KEYWORDS:
        clean = f"{prefix}_{clean}"
    return clean


def _lean_comment_line(text: str) -> str:
    """Sanitize arbitrary metadata for a single-line `--` Lean comment (never terminates block comments!)."""
    s = str(text or "").replace("\r", " ").replace("\n", " ")
    s = s.replace("/-", "/ -").replace("-/", "- /")
    return s.strip()


def _lean_escape_str(text: str) -> str:
    s = str(text or "")
    s = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    return s


def _lean_float_exact(val: float) -> str:
    """Serialize float without rounding away tolerance tightness (MATH-21)."""
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Cannot emit non-finite float in Lean spec: {val!r}")
    s = repr(fv)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _parse_tensor_descriptor(desc: Any, field_name: str, pos: int) -> tuple[str, str]:
    """Safely parse a tensor descriptor string/dict without crashing on empty/whitespace entries (MATH-18)."""
    if isinstance(desc, dict):
        name = str(desc.get("name", "")).strip() or f"{field_name}_{pos}"
        shape_d = str(desc.get("shape", desc.get("desc", ""))).strip()
        return name, (shape_d or name)
    raw = str(desc or "").strip()
    if not raw:
        return f"{field_name}_{pos}", f"unnamed_{field_name}_{pos}"
    # Preserve full descriptor string, extracting leading identifier safely if present
    toks = raw.split(None, 1)
    name = toks[0] if toks else f"{field_name}_{pos}"
    return name, raw


def _replay_split(fp: dict[str, Any], sigma: float) -> dict[str, Any]:
    """Reprice a wider split-attention domain from its original scale and geometry."""
    from proofline.evidence._fp_bounds import (
        merge_attention_bounds,
        split_attention_bounds,
    )

    signature: dict[str, Any] = fp["partial"] if fp["kind"] == "lse_reduce" else fp
    partials: SplitAttentionBounds = split_attention_bounds(
        reduction_len=signature["reduction_len"],
        head_dim=signature["head_dim"],
        score_scale=signature["score_scale"],
        input_bound=sigma,
        approx_exp=signature["approx_exp"],
    )
    result: Bound = partials.aggregate
    if fp["kind"] == "lse_reduce" and result.domain_valid and not result.may_overflow:
        result = merge_attention_bounds(
            partials, dtype=fp["dtype"], split_kv=fp["reduction_len"], approx_exp=fp["approx_exp"]
        )
    return {
        "dtype": result.dtype,
        "accum_dtype": "fp32",
        "reduction_len": fp["reduction_len"],
        "domain_valid": result.domain_valid,
        "may_overflow": result.may_overflow,
        "atol": result.atol,
        "rtol": result.rtol,
    }


def emit_tensorlean_spec(
    blueprint_or_contract: dict[str, Any],
    *,
    module_name: str = "ProoflineSpec",
    sigma_range: float | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    tol_mode: str = "allclose",
) -> str:
    """Generate a self-contained, typecheckable Lean 4 `Spec.KernelSpec` skeleton from a blueprint or contract."""
    if not isinstance(blueprint_or_contract, dict):
        raise ValueError(f"blueprint_or_contract must be a dict, got {type(blueprint_or_contract).__name__}")
    policy: AnalysisPolicy = FP_ANALYSIS["default"]
    if sigma_range is None:
        sigma_range = settings("verify_ptx")["input_bound"]
    sig: float = _validate_input_bound(sigma_range, "sigma_range", allow_zero=False)
    rt: float = _validate_input_bound(policy.allclose_rtol if rtol is None else rtol, "rtol", allow_zero=True)
    at: float = _validate_input_bound(policy.allclose_atol if atol is None else atol, "atol", allow_zero=True)
    t_mode = str(tol_mode).strip().lower()
    if t_mode not in ("allclose", "scaled", "equal"):
        raise ValueError(f"tol_mode must be 'allclose', 'scaled', or 'equal', got {tol_mode!r}")

    ns = _lean_safe_ident(module_name, prefix="Spec_")
    fwd_contracts: list[dict[str, Any]]
    bwd_contracts: list[dict[str, Any]] = []
    if "kernels" in blueprint_or_contract and isinstance(blueprint_or_contract["kernels"], list):
        fwd_contracts = [c for c in blueprint_or_contract["kernels"] if isinstance(c, dict)]
        raw_bwd = blueprint_or_contract.get("backward_kernels")
        if isinstance(raw_bwd, list) and raw_bwd:
            bwd_contracts = [c for c in raw_bwd if isinstance(c, dict)]
        contracts = [*fwd_contracts, *bwd_contracts]
        model_lbl = str(blueprint_or_contract.get("model", "model"))
        device_lbl = str(blueprint_or_contract.get("device", "gpu"))
        dtype_lbl = str(blueprint_or_contract.get("dtype", policy.dtype))
    else:
        fwd_contracts = [blueprint_or_contract]
        contracts = fwd_contracts
        model_lbl = str(blueprint_or_contract.get("title", blueprint_or_contract.get("kernel_id", "kernel")))
        device_lbl = str(blueprint_or_contract.get("device", "gpu"))
        dtype_lbl = str(blueprint_or_contract.get("dtype", policy.dtype))

    if t_mode == "equal":
        tol_expr = "Spec.TolSpec.equal"
    elif t_mode == "scaled":
        tol_expr = f"Spec.TolSpec.scaled {_lean_float_exact(rt)} {_lean_float_exact(at)}"
    else:
        tol_expr = f"Spec.TolSpec.allclose {_lean_float_exact(rt)} {_lean_float_exact(at)}"

    lines: list[str] = [
        "-- Auto-generated TensorLean-style Spec.KernelSpec skeleton (arXiv:2612.05654 Section 3 & 5.2)",
        f"-- Model/Kernel : {_lean_comment_line(model_lbl)}",
        f"-- Target/DType : {_lean_comment_line(device_lbl)} / {_lean_comment_line(dtype_lbl)}",
        "-- Scope Note   : Specification skeleton only; NOT a machine-checked PTX execution proof.",
        "",
        f"namespace {ns}",
        "",
        "namespace Spec",
        "",
        "inductive TolSpec where",
        "  | equal : TolSpec",
        "  | allclose (rtol atol : Float) : TolSpec",
        "  | scaled (tol floor : Float) : TolSpec",
        "  deriving Repr",
        "",
        "structure TensorLayout where",
        "  name : String",
        "  descriptor : String",
        "  deriving Repr",
        "",
        "structure KernelSpec where",
        "  kernelId : String",
        "  backend : String",
        "  precondition : String",
        "  fMath : String",
        "  fMachine : String",
        "  inputs : List TensorLayout",
        "  outputs : List TensorLayout",
        "  tol : TolSpec",
        "  tlaHints : List String",
        "  deriving Repr",
        "",
        "end Spec",
        "",
    ]

    bp_phase = str(blueprint_or_contract.get("phase", "")).lower()
    is_joint_bp = (
        bool(bwd_contracts)
        or isinstance(blueprint_or_contract.get("training_step_summary"), dict)
        or ("fwd_bwd" in bp_phase)
        or ("backward_kernels" in blueprint_or_contract and "phase" not in blueprint_or_contract)
    )
    used_names: set[str] = {"allSpecs", "forwardSpecs", "backwardSpecs"} if is_joint_bp else {"allSpecs"}
    spec_def_names: list[str] = []
    fwd_def_names: list[str] = []
    bwd_def_names: list[str] = []
    sig_str = _lean_float_exact(sig)

    for idx, kc in enumerate(contracts):
        is_bwd_kc = idx >= len(fwd_contracts) or str(kc.get("pass_type", "")).lower() == "backward"
        raw_kid = str(kc.get("kernel_id") or (f"B_K{idx - len(fwd_contracts) + 1}" if is_bwd_kc else f"K{idx + 1}"))
        base_def = _lean_safe_ident(f"spec_{raw_kid}", prefix="Spec_")
        def_name = base_def
        # Loop until genuinely unique (fixes MATH-21 & #51 #14: `a_2, a, a` collision!)
        suffix = 2
        while def_name in used_names:
            def_name = f"{base_def}_{suffix}"
            suffix += 1
        used_names.add(def_name)
        spec_def_names.append(def_name)
        if is_bwd_kc:
            bwd_def_names.append(def_name)
        else:
            fwd_def_names.append(def_name)

        backend = str(kc.get("backend", "triton"))
        title = str(kc.get("title", raw_kid))
        op_names = [str(o) for o in (kc.get("op_names") or [])]
        fp_b = kc.get("fp_error_bound") if isinstance(kc.get("fp_error_bound"), dict) else {}

        # Preserve ALL tensor entries without truncation and without crashing on empty strings (MATH-18, MATH-21)
        inputs: object = kc.get("inputs")
        outputs: object = kc.get("outputs")
        in_list: list[object] = inputs if isinstance(inputs, list) else []
        out_list: list[object] = outputs if isinstance(outputs, list) else []
        in_entries: list[str] = []
        for pos, td in enumerate(in_list):
            tn, tdesc = _parse_tensor_descriptor(td, "input", pos)
            in_entries.append(f'{{ name := "{_lean_escape_str(tn)}", descriptor := "{_lean_escape_str(tdesc)}" }}')
        out_entries: list[str] = []
        for pos, td in enumerate(out_list):
            tn, tdesc = _parse_tensor_descriptor(td, "output", pos)
            out_entries.append(f'{{ name := "{_lean_escape_str(tn)}", descriptor := "{_lean_escape_str(tdesc)}" }}')

        pre_str = (
            f"all finite inputs x in [-{sig_str}, {sig_str}] and "
            f"int64 index offsets (no signed 32-bit wraparound)"
        )
        if is_bwd_kc:
            bwd_role = str(kc.get("bwd_role", "dx"))
            fwd_kid = str(kc.get("fwd_kernel_id", ""))
            adj_tag = f"adjoint of {fwd_kid}, role={bwd_role}" if fwd_kid else f"role={bwd_role}"
            f_math_str = f"Exact backward real semantics ({adj_tag}) of {title} ({', '.join(op_names) if op_names else backend})"
        else:
            f_math_str = f"Exact real semantics of {title} ({', '.join(op_names) if op_names else backend})"
        # Reuse contract's inferred atol/rtol when sigma_range <= input_bound;
        # when sigma_range > input_bound, RECOMPUTE from retained `op_dag` or template parameters! (#64 #13, #73 P2)
        fp_eff: dict[str, Any] | None = None
        if fp_b and fp_b.get("status") != "unavailable" and fp_b.get("domain_valid", True) and not fp_b.get("may_overflow", False):
            fp_in_bnd = fp_b.get("input_bound")
            sig_covered = fp_in_bnd is not None and isinstance(fp_in_bnd, (int, float)) and sig <= float(fp_in_bnd)
            if sig_covered and fp_b.get("atol") is not None and fp_b.get("rtol") is not None:
                fp_eff = fp_b
            elif not sig_covered:
                try:
                    raw_dag = fp_b.get("op_dag")
                    re_b: dict[str, Any] | None = None
                    if isinstance(raw_dag, list) and raw_dag:
                        scaled_dag: list[dict[str, Any]] = []
                        old_bnd = float(fp_in_bnd) if isinstance(fp_in_bnd, (int, float)) else 6.0
                        for step in raw_dag:
                            sc = dict(step)
                            if sc.get("op") == "input" and (
                                sc.get("symbolic_input")
                                or (sc.get("lo") == -old_bnd and sc.get("hi") == old_bnd)
                            ):
                                sc["lo"] = -sig
                                sc["hi"] = sig
                            scaled_dag.append(sc)
                        re_b = infer_fp_error_bound(
                            scaled_dag,
                            dtype=str(fp_b.get("dtype", dtype_lbl)),
                            accum_dtype=str(fp_b.get("accum_dtype", "fp32")),
                            reduction_len=int(fp_b.get("reduction_len", 1) or 1),
                            input_bound=sig,
                            atomic_writers=int(fp_b.get("atomic_writers", 1) or 1),
                        )
                    elif fp_b.get("kind") == "flash_decoding_split_kv" or (
                        fp_b.get("kind") == "lse_reduce" and "partial" in fp_b
                    ):
                        re_b = _replay_split(fp_b, sig)
                    elif str(fp_b.get("kind", "")) in (
                        "gemm", "conv2d", "flash_attention", "online_softmax", "layernorm",
                        "reduction", "rope", "elementwise", "lse_reduce",
                    ) and isinstance(fp_b.get("reduction_len"), int) and int(fp_b["reduction_len"]) >= 1:
                        re_b = infer_fp_error_bound(
                            str(fp_b["kind"]),
                            dtype=str(fp_b.get("dtype", dtype_lbl)),
                            accum_dtype=str(fp_b.get("accum_dtype", "fp32")),
                            reduction_len=int(fp_b["reduction_len"]),
                            head_dim=fp_b.get("head_dim"),
                            input_bound=sig,
                            approx_exp=bool(fp_b.get("approx_exp", False)),
                            atomic_writers=int(fp_b.get("atomic_writers", 1) or 1),
                            score_scale=fp_b.get("score_scale"),
                        )
                    if (
                        re_b is not None
                        and re_b.get("domain_valid")
                        and not re_b.get("may_overflow")
                        and re_b.get("atol") is not None
                        and re_b.get("rtol") is not None
                    ):
                        fp_eff = re_b
                except Exception:
                    fp_eff = None

        if fp_eff is not None and fp_eff.get("atol") is not None and fp_eff.get("rtol") is not None:
            f_mach_str = (
                f"GPU {backend} execution ({fp_eff.get('output_dtype', fp_eff.get('dtype', dtype_lbl))} accum={fp_eff.get('accum_dtype', 'fp32')}) "
                f"[inferred atol<={_lean_float_exact(float(fp_eff['atol']))}, "
                f"rtol<={_lean_float_exact(float(fp_eff['rtol']))}, "
                f"red_len={fp_eff.get('reduction_len')}]"
            )
        else:
            f_mach_str = f"GPU {backend} execution ({dtype_lbl}) [inferred FP bound unavailable]"

        hints = [
            "TENSORLEAN_ASSERT: widen grid*stride offsets to int64 before pointer arithmetic",
            "TENSORLEAN_ASSERT: fence.proxy.async.shared::cta between generic st.shared and async tensor engines",
            "TENSORLEAN_ASSERT: guard mbarrier.init with CTA-unique leader (tid==0 or warp-0 elect.sync)",
        ]
        if is_bwd_kc:
            bwd_role_h = str(kc.get("bwd_role", "dx"))
            bk_low = backend.lower()
            if bwd_role_h == "dw" and (bk_low == "triton_spatial_dw_reduce" or "spatial_dw" in bk_low):
                hints.append(
                    "TENSORLEAN_ASSERT: isolate backward dW reduction from 2D halo/dX kernels using deterministic non-atomic buffers"
                )
            elif "2d_tile" in bk_low:
                hints.append(
                    "TENSORLEAN_ASSERT: verify 2D transposed-halo bounds and per-tile SRAM staging for backward dX"
                )
            elif bwd_role_h == "remat":
                hints.append(
                    "TENSORLEAN_ASSERT: verify rematerialization replay reads saved anchors and weights deterministically without mutating forward state"
                )
            elif bwd_role_h in ("attn_preprocess", "attn_bwd") or "attn" in bk_low:
                hints.append(
                    "TENSORLEAN_ASSERT: verify FlashAttention backward LSE/D row alignment and deterministic partial-dQ merge"
                )
            elif bwd_role_h == "grad_accum":
                hints.append(
                    "TENSORLEAN_ASSERT: reduce uniquely indexed partial gradient buffers in deterministic order without cross-CTA races"
                )
            else:
                hints.append(
                    "TENSORLEAN_ASSERT: separate backward parameter-gradient writes from critical-path dX reads with deterministic accumulation"
                )
        hints_lean = ", ".join(f'"{_lean_escape_str(h)}"' for h in hints)
        in_lean = ", ".join(in_entries)
        out_lean = ", ".join(out_entries)

        lines.extend([
            f"def {def_name} : Spec.KernelSpec :=",
            "  {",
            f'    kernelId := "{_lean_escape_str(raw_kid)}",',
            f'    backend := "{_lean_escape_str(backend)}",',
            f'    precondition := "{_lean_escape_str(pre_str)}",',
            f'    fMath := "{_lean_escape_str(f_math_str)}",',
            f'    fMachine := "{_lean_escape_str(f_mach_str)}",',
            f"    inputs := [{in_lean}],",
            f"    outputs := [{out_lean}],",
            f"    tol := {tol_expr},",
            f"    tlaHints := [{hints_lean}]",
            "  }",
            "",
        ])

    if is_joint_bp:
        lines.append(f"def forwardSpecs : List Spec.KernelSpec := [{', '.join(fwd_def_names)}]")
        lines.append(f"def backwardSpecs : List Spec.KernelSpec := [{', '.join(bwd_def_names)}]")
    lines.append(f"def allSpecs : List Spec.KernelSpec := [{', '.join(spec_def_names)}]")
    lines.append("")
    lines.append(f"end {ns}")
    lines.append("")
    return "\n".join(lines)
