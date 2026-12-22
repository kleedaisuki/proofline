"""Operator numerical error localization & root-cause attribution (Proofline v2.1).

Answers four concrete questions when a kernel, rewrite, or mixed-precision model
exhibits numerical discrepancy against a reference:

1. **Where in the output?** Exact worst-element witness (output path, tensor
   coordinate `worst_index`, `ref_value`, `cand_value`, `abs_diff`, `rel_diff`,
   `norm_violation`, NaN/Inf/sign-flip breakdown, p99/median distribution).
2. **Which operator / layer caused it?** Aligned `nn.Module` forward-hook trace
   identifying the **First Divergence Layer** and **Worst Error Amplifier**, plus
   **causal counterfactual substitution** (restoring *only* a suspect layer to
   its FP32 reference activation and measuring % drop in end-to-end error).
3. **Why did it happen (controlled ablation buckets)?**
   - `NON_DETERMINISTIC_OR_RACE`: two identical invocations disagree.
   - `SEMANTIC_OR_FORMULA_BUG`: error persists even when candidate runs under
     strict IEEE FP32 (`allow_tf32=False`, `highest`).
   - `PRECISION_ACCUM_OR_DTYPE_LOSS` / `NONFINITE_NAN_OR_OVERFLOW` /
     `SUBNORMAL_FLUSH_OR_UNDERFLOW`: error disappears (or drops >=10x) under FP32.
   - `TF32_MANTISSA_TRUNCATION`: error appears under TF32 matmul/conv and clears
     with IEEE FP32.
4. **Static ULP cross-check (optional PTX / Triton / op DAG)**: compares observed
   error against `ptx_verify`'s theoretical `(lo, hi, atol, rtol)` bound and
   surfaces any Z3 integer-overflow / race / domain / `-inf - (-inf)` NaN bugs.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
import torch.nn as nn

from proofline.config import effective_settings
from proofline.experiments.errors.activation import (
    _cast_activation_tree_to as _cast_activation_tree_to,
)
from proofline.experiments.errors.activation import (
    _tree_primary_dtype as _tree_primary_dtype,
)
from proofline.experiments.errors.arrays import _CAST_FAILED as _CAST_FAILED
from proofline.experiments.errors.causality import (
    _run_causal_substitution_probe as _run_causal_substitution_probe,
)
from proofline.experiments.errors.equality import (
    _trees_bit_exact_equal as _trees_bit_exact_equal,
)
from proofline.experiments.errors.execution import (
    Comparison,
    Evidence,
    Replay,
    Row,
    Trial,
)
from proofline.experiments.errors.intervention import Layers, localize
from proofline.experiments.errors.isolation import (
    _clone_callable_isolated,
)
from proofline.experiments.errors.numpy_witness import (
    _numpy_numeric_array_witness as _numpy_numeric_array_witness,
)
from proofline.experiments.errors.policy import (
    DiagnosisPolicy,
    policy,
    validate_budgets,
)
from proofline.experiments.errors.scalars import (
    _fmt_fraction_failing as _fmt_fraction_failing,
)
from proofline.experiments.errors.scalars import (
    _np_float_to_exact_fraction as _np_float_to_exact_fraction,
)
from proofline.experiments.errors.scalars import _safe_scalar_val as _safe_scalar_val
from proofline.experiments.errors.snapshot import (
    _OpaqueDetachedSnapshot as _OpaqueDetachedSnapshot,
)
from proofline.experiments.errors.snapshot import (
    _to_cpu_detached_tree as _to_cpu_detached_tree,
)
from proofline.experiments.errors.static import (
    _run_ptx_static_error_check,
)
from proofline.experiments.errors.tensor import (
    _tensor_leaf_witness as _tensor_leaf_witness,
)
from proofline.experiments.errors.tf32 import (
    _detect_tf32_eligible_ops as _detect_tf32_eligible_ops,
)
from proofline.experiments.errors.tf32 import _probe_tf32_causal_execution
from proofline.experiments.errors.trees import (
    _aggregate_witnesses as _aggregate_witnesses,
)
from proofline.experiments.errors.trees import (
    _collect_tree_witnesses as _collect_tree_witnesses,
)
from proofline.experiments.errors.verdict import Verdict, classify, report
from proofline.experiments.measurement.contracts import _default_tolerances
from proofline.experiments.measurement.inputs import _validate_supported_input_graph
from proofline.experiments.measurement.reachability import (
    _collect_all_reachable_tensors,
)
from proofline.experiments.measurement.runtime import _isolated_rng_context
from proofline.experiments.measurement.storage import (
    _contains_tensor,
    _has_overlapping_distinct_storages,
)
from proofline.experiments.measurement.workload import _parse_bench_dtype_strict
from proofline.experiments.policy import _DEFAULT, _Default
from proofline.graph.meter import materialize_meta_inputs


def locate_operator_error(
    baseline: nn.Module | Callable[..., Any],
    candidate: nn.Module | Callable[..., Any],
    example_input: Any,
    *,
    dtype: str | torch.dtype | _Default = _DEFAULT,
    backend: str | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    eval_mode: bool = True,
    seed: int | _Default = _DEFAULT,
    max_module_probes: int | None = None,
    causal_probes: int | None = None,
    ptx_source: str | Path | None = None,
    triton_kernel: Any | None = None,
    fp_spec: str | list[dict[str, Any]] | None = None,
    allow_unisolated_callable: bool = False,
    allow_matching_nonfinite: bool = False,
) -> dict[str, Any]:
    """Localize where and why a candidate operator/module diverges numerically from `baseline`.

    Under default strict isolation (`allow_unisolated_callable=False`), caller
    modules and `example_input` are strictly unmutated (deep-cloned before
    execution); even with `allow_unisolated_callable=True`, cloning never
    mutates caller-owned containers in place.
    By default (`allow_matching_nonfinite=False`), matching NaN/Inf outputs fail closed
    (`SHARED_NONFINITE_OUTPUT`) consistent with Proofline's parity checks while still
    preserving NaN==NaN determinism; pass `allow_matching_nonfinite=True` for intentional
    masked `-inf`/NaN outputs.
    """

    def _safe_arg_repr(v: Any) -> str:
        if isinstance(v, int) and not isinstance(v, bool) and abs(v).bit_length() > 1000:
            sign = "-" if v < 0 else ""
            return f"<{sign}int bit_length={abs(v).bit_length()}>"
        return repr(v)

    defaults: dict[str, Any] = effective_settings("locate_error")
    if dtype is _DEFAULT:
        dtype = defaults["dtype"]
    if seed is _DEFAULT:
        seed = defaults["seed"]
    budgets: DiagnosisPolicy = policy()
    max_module_probes = budgets.max_module_probes if max_module_probes is None else max_module_probes
    causal_probes = budgets.causal_probes if causal_probes is None else causal_probes
    validate_budgets(max_module_probes, causal_probes)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed >= (2**64):
        raise ValueError(f"seed must be an integer in [0, 2**64 - 1], got {_safe_arg_repr(seed)}")
    if not isinstance(allow_matching_nonfinite, bool):
        raise ValueError(f"allow_matching_nonfinite must be a bool, got {allow_matching_nonfinite!r}")
    if not isinstance(allow_unisolated_callable, bool):
        raise ValueError(f"allow_unisolated_callable must be a bool, got {allow_unisolated_callable!r}")
    if not isinstance(eval_mode, bool):
        raise ValueError(f"eval_mode must be a bool, got {eval_mode!r}")

    tdt, dk = _parse_bench_dtype_strict(dtype)
    def_rtol, def_atol = _default_tolerances(tdt)
    if rtol is not None and (isinstance(rtol, bool) or not isinstance(rtol, (int, float))):
        raise ValueError(f"rtol must be finite >= 0, got {_safe_arg_repr(rtol)}")
    if atol is not None and (isinstance(atol, bool) or not isinstance(atol, (int, float))):
        raise ValueError(f"atol must be finite >= 0, got {_safe_arg_repr(atol)}")
    try:
        eff_rtol = float(rtol) if rtol is not None else def_rtol
    except OverflowError as exc:
        raise ValueError(f"rtol must be finite >= 0, got {_safe_arg_repr(rtol)}") from exc
    try:
        eff_atol = float(atol) if atol is not None else def_atol
    except OverflowError as exc:
        raise ValueError(f"atol must be finite >= 0, got {_safe_arg_repr(atol)}") from exc
    if not math.isfinite(eff_rtol) or eff_rtol < 0.0:
        raise ValueError(f"rtol must be finite >= 0, got {_safe_arg_repr(rtol)}")
    if not math.isfinite(eff_atol) or eff_atol < 0.0:
        raise ValueError(f"atol must be finite >= 0, got {_safe_arg_repr(atol)}")

    if backend is None:
        dev_obj = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        b_s = str(backend).strip().lower()
        if b_s in ("cpu", "cuda", "mps"):
            dev_obj = torch.device("cuda:0" if b_s == "cuda" else b_s)
        elif b_s.startswith("cuda:"):
            idx_s = b_s.split(":", 1)[1]
            if not idx_s.isdigit():
                raise ValueError(f"Unsupported backend={backend!r}")
            dev_obj = torch.device(f"cuda:{int(idx_s)}")
        else:
            raise ValueError(f"Unsupported backend={backend!r}")

    _validate_supported_input_graph(example_input)
    if isinstance(example_input, tuple) and _contains_tensor(example_input):
        raw_in_pair: tuple[Any, Any] = (example_input, {})
    elif isinstance(example_input, dict) and _contains_tensor(example_input):
        raw_in_pair = ((), example_input)
    elif torch.is_tensor(example_input):
        raw_in_pair = ((example_input,), {})
    else:
        pos_meta, kw_meta = materialize_meta_inputs(example_input, tdt)
        raw_in_pair = (pos_meta, kw_meta)
    ref_in_tensors = _collect_all_reachable_tensors(raw_in_pair)
    if _has_overlapping_distinct_storages(ref_in_tensors):
        raise ValueError("Overlapping distinct tensor storages in example_input are not supported.")

    dev_idx: int = int(dev_obj.index or 0) if dev_obj.type == "cuda" else 0
    replay: Replay = Replay(
        dev_obj, dev_idx, seed, raw_in_pair, eval_mode, allow_unisolated_callable, _clone_callable_isolated
    )

    # Hooks run on their own clones; only unhooked trials decide parity and determinism.
    reference: Trial = replay.measure(baseline, torch.float32, strict=True)
    ref_rows: list[Row]
    ref_meta: Row
    ref_rows, ref_meta = replay.capture(
        baseline, torch.float32, reference, strict=True, limit=max_module_probes
    )
    control: Trial = replay.measure(baseline, tdt, strict=False)
    observed: Trial = replay.measure(candidate, tdt, strict=False)
    cand_rows: list[Row]
    cand_meta: Row
    cand_rows, cand_meta = replay.capture(candidate, tdt, observed, strict=False, limit=max_module_probes)
    promoted: Trial = replay.measure(candidate, torch.float32, strict=True)
    case: Evidence = Evidence(
        reference=reference,
        baseline=control,
        candidate=observed,
        promoted=promoted,
        vs_reference=Comparison.between(reference, observed, eff_rtol, eff_atol),
        vs_baseline=Comparison.between(control, observed, eff_rtol, eff_atol),
        vs_promoted=Comparison.between(reference, promoted, eff_rtol, eff_atol),
    )
    layers: Layers = localize(
        case,
        replay,
        baseline,
        candidate,
        tdt,
        ref_rows,
        cand_rows,
        bool(ref_meta["truncated"] or cand_meta["truncated"]),
        causal_probes,
        eff_rtol,
        eff_atol,
    )

    # Controlled TF32 probe on CUDA: causally force TF32-eligible ops to strict IEEE FP32 while ambient TF32 flags stay on
    tf32_caused: bool | None = None
    tf32_probe_error: str | None = None
    ambient_tf32_enabled = False
    if (
        dev_obj.type == "cuda"
        and tdt == torch.float32
        and not case.vs_reference.summary["passed"]
        and case.vs_promoted.summary["passed"]
        and case.candidate.deterministic is True
        and case.reference.deterministic is True
        and case.promoted.deterministic is True
    ):
        ambient_tf32_enabled = bool(
            getattr(torch.backends.cuda.matmul, "allow_tf32", False)
            or getattr(torch.backends.cudnn, "allow_tf32", False)
            or (
                hasattr(torch, "get_float32_matmul_precision")
                and torch.get_float32_matmul_precision() != "highest"
            )
        )
        if ambient_tf32_enabled:

            def _make_one_tf32_probe() -> tuple[Any, Any]:
                m_tf, _ = replay.prepare(candidate, torch.float32)
                with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
                    return m_tf, replay.fresh_inputs(torch.float32)

            _has_tf32_ops, tf32_exec_caused, tf32_probe_error = _probe_tf32_causal_execution(
                _make_one_tf32_probe,
                case.reference.output,
                dev_obj=dev_obj,
                dev_idx=dev_idx,
                seed=seed,
                rtol=eff_rtol,
                atol=eff_atol,
            )
            tf32_caused = tf32_exec_caused
        else:
            tf32_caused = False

    has_struct_mm = any(
        w.get("kind") in ("shape_mismatch", "structural_mismatch", "dtype_mismatch")
        for w in case.vs_reference.leaves
    )
    obs_diff_for_static: float | None = (
        None
        if (has_struct_mm or case.vs_reference.summary["max_abs_diff"] is None)
        else float(case.vs_reference.summary["max_abs_diff"])
    )
    static_check = _run_ptx_static_error_check(
        ptx_source=ptx_source,
        triton_kernel=triton_kernel,
        fp_spec=fp_spec,
        dtype_key=dk,
        rtol=eff_rtol,
        atol=eff_atol,
        observed_abs_diff=obs_diff_for_static,
        has_structural_mismatch=has_struct_mm,
        has_nonfinite_mismatch=(int(case.vs_reference.summary["nonfinite_mismatch_count"]) > 0),
    )

    verdict: Verdict = classify(
        case, dk, allow_matching_nonfinite, static_check, tf32_caused, tf32_probe_error, has_struct_mm
    )
    return report(
        case,
        verdict,
        layers,
        ref_meta,
        cand_meta,
        dk=dk,
        dev_obj=dev_obj,
        allow_matching_nonfinite=allow_matching_nonfinite,
        eff_rtol=eff_rtol,
        eff_atol=eff_atol,
        max_module_probes=max_module_probes,
        static_check=static_check,
    )


def format_error_localization_report(rep: Mapping[str, Any]) -> str:
    """Render a human-readable operator numerical error localization report."""
    def section(value: object) -> Mapping[str, object]:
        return value if isinstance(value, Mapping) else {}

    sm: Mapping[str, object] = section(rep.get("summary"))
    v32: Mapping[str, object] = section(sm.get("vs_fp32_ref"))
    ww: Mapping[str, object] = section(rep.get("worst_output_witness"))
    ll: Mapping[str, object] = section(rep.get("layer_localization"))
    culprit: Mapping[str, object] = section(sm.get("primary_culprit_op"))
    lines: list[str] = [
        f"Proofline Operator Error Locator | dtype={rep.get('dtype')} | backend={rep.get('backend')} | passed={rep.get('passed')}",
        f"  Root Cause   : {sm.get('primary_root_cause')} | deterministic={sm.get('deterministic')} | fp32_promotion_passed={sm.get('fp32_promotion_passed')} (fp32 max_abs={sm.get('fp32_promotion_max_abs_diff')})",
        f"  Global Diff  : max_abs={v32.get('max_abs_diff')} | max_rel={v32.get('max_rel_diff')} | norm_viol={v32.get('max_norm_violation')} | nan={v32.get('nan_count')} inf={v32.get('inf_count')}",
    ]
    if ww:
        w_abs = ww.get("worst_abs_diff", ww.get("max_abs_diff"))
        lines.append(
            f"  Worst Output : {ww.get('path')} idx={ww.get('worst_index')} | ref={ww.get('ref_value')} vs cand={ww.get('cand_value')} (abs={w_abs})"
        )
    if culprit:
        extra = (
            f", error_reduction={culprit['error_reduction_pct']}%" if "error_reduction_pct" in culprit else ""
        )
        lines.append(f"  Culprit Op   : {culprit.get('path')} ({culprit.get('source')}{extra})")
    elif ll.get("alignment_mode"):
        lines.append(
            f"  Layer Trace  : alignment={ll.get('alignment_mode')} (modules={ll.get('n_aligned_modules', 0)})"
        )
    for c in (rep.get("root_cause_attribution") or [])[:4]:
        if isinstance(c, Mapping):
            lines.append(f"  - [{c.get('confidence')}] {c.get('cause')}: {c.get('detail')}")
    sc = rep.get("static_ulp_cross_check")
    if isinstance(sc, Mapping):
        sc_findings = [f for f in (sc.get("findings") or []) if isinstance(f, Mapping)]
        if sc_findings or sc.get("exceeds_static_rounding_bound"):
            lines.append(
                f"  Static Audit : bound={sc.get('theoretical_max_total_error')} | "
                f"exceeds_bound={sc.get('exceeds_static_rounding_bound')} | findings={len(sc_findings)}"
            )
            for sf in sc_findings[:4]:
                lines.append(
                    f"  - [STATIC:{sf.get('severity', 'warn')}] {sf.get('code')}: {sf.get('message')}"
                )
    for r in (rep.get("recommendations") or [])[:3]:
        lines.append(f"  Action       : {r}")
    return "\n".join(lines)
