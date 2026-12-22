"""Find diverging invocations and spend the causal probe budget in dependency order."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn

from proofline._native import diagnosis
from proofline.experiments.errors.alignment import (
    _compare_layer_traces,
)
from proofline.experiments.errors.capture import (
    _NO_REF_ACT,
    _iter_named_modules_static,
)
from proofline.experiments.errors.causality import (
    _run_causal_substitution_probe,
    observed_error,
)
from proofline.experiments.errors.execution import Evidence, Replay, Row, Target
from proofline.experiments.errors.policy import policy
from proofline.experiments.errors.trees import (
    _aggregate_witnesses,
    _collect_tree_witnesses,
)


@dataclass(frozen=True, slots=True)
class Layers:
    rows: list[Row]
    alignment: str
    first: Row | None
    amplifier: Row | None
    interventions: list[Row]
    localization: tuple[str, int]


def _layer(row: Row) -> diagnosis.Layer:
    return diagnosis.Layer(
        order=int(row["order"]),
        root=bool(row.get("is_root")),
        unpaired=bool(row.get("call_count_mismatch")),
        inputs_passed=bool(row.get("incoming_passed")),
        inputs_match=bool(row.get("incoming_exact_match")),
        outputs_passed=bool(row.get("output_passed")),
        outputs_changed=(
            (row.get("output_norm_violation") or 0.0) > 0.0
            or (row.get("output_max_abs_diff") or 0.0) > 0.0
            or not row.get("output_exact_match", True)
        ),
        captured_arguments=bool(row.get("kwargs_captured", True)),
        reference_available=row.get("_ref_out_cpu", _NO_REF_ACT) is not _NO_REF_ACT,
        amplification=row.get("amplification_ratio"),
        change=row.get("delta_norm_violation"),
    )


def public_layer(row: Row) -> Row:
    return {k: v for k, v in row.items() if k not in ("_ref_out_cpu", "_ref_raw_in_cpu", "ref_pre_occ_idx")}


def _observation(index: int, row: Row) -> diagnosis.Probe:
    return diagnosis.Probe(
        invocation=index,
        verified=bool(row.get("causal_culprit_verified")),
        upstream=row.get("upstream_input_explains_error") is True,
        failed=bool(row.get("probe_failed") or row.get("input_probe_failed")),
        substitution_failed_parity=row.get("post_substitution_passed") is False,
        reduction=row.get("error_reduction_pct"),
        nonfinite_reduction=row.get("nonfinite_mismatch_reduction_pct"),
    )


def localize(
    case: Evidence,
    replay: Replay,
    baseline: Target,
    candidate: Target,
    tdt: torch.dtype,
    ref_layer_recs: list[Row],
    cand_layer_recs: list[Row],
    trace_truncated: bool,
    causal_probes: int,
    eff_rtol: float,
    eff_atol: float,
) -> Layers:
    dev_obj: torch.device = replay.device
    dev_idx: int = replay.device_index
    seed: int = replay.seed

    def substitute(susp: Mapping[str, Any]) -> Row | None:
        return _run_causal_substitution_probe(
            lambda: replay.prepare_module(candidate, tdt),
            lambda: replay.fresh_inputs(tdt),
            case.reference.output,
            str(susp["path"]),
            int(susp.get("occ_idx", 0)),
            susp["_ref_out_cpu"],
            dev_obj=dev_obj,
            dev_idx=dev_idx,
            seed=seed,
            orig_abs_diff=case.vs_reference.summary["max_abs_diff"],
            orig_norm_violation=float(case.vs_reference.summary["max_norm_violation"]),
            orig_nonfinite_mismatch_count=int(case.vs_reference.summary["nonfinite_mismatch_count"]),
            orig_n_fail_finite=int(case.vs_reference.summary.get("n_fail_finite") or 0),
            rtol=eff_rtol,
            atol=eff_atol,
            ref_raw_in_cpu=susp.get("_ref_raw_in_cpu", _NO_REF_ACT),
            incoming_exact_match=bool(susp.get("incoming_exact_match", False)),
            target_pre_occ_idx=int(susp.get("pre_occ_idx", susp.get("occ_idx", 0))),
            target_is_root=bool(susp.get("is_root", False)),
            make_fresh_ref=(lambda: replay.prepare_module(baseline, torch.float32))
            if case.reference.is_module
            else None,
            make_fresh_ref_inp=(lambda: replay.fresh_inputs(torch.float32))
            if case.reference.is_module
            else None,
            ref_pre_occ_idx=int(susp.get("ref_pre_occ_idx", susp.get("pre_occ_idx", susp.get("occ_idx", 0)))),
        )

    # Layer-by-layer error localization + causal counterfactual substitution (when modules align)
    layer_rows: list[dict[str, Any]] = []
    alignment_mode = "non_module_callable"
    first_divergence_layer: dict[str, Any] | None = None
    worst_amplifier_layer: dict[str, Any] | None = None
    causal_interventions: list[dict[str, Any]] = []

    location: tuple[str, int] = ("unknown", 0)
    if ref_layer_recs and cand_layer_recs and case.candidate.is_module:
        layer_rows, alignment_mode = _compare_layer_traces(
            ref_layer_recs, cand_layer_recs, rtol=eff_rtol, atol=eff_atol
        )
        if (
            alignment_mode == "matched_module_path"
            and not case.vs_reference.summary["passed"]
            and case.reference.deterministic
            and case.candidate.deterministic
            and not trace_truncated
        ):
            plan: diagnosis.ProbePlan = diagnosis.ProbePlan(
                [_layer(row) for row in layer_rows], causal_probes
            )
            first: int | None = plan.first
            consumed: int = 0
            bypasses: list[int] = plan.bypasses
            if bypasses:
                study: diagnosis.Intervention = diagnosis.Intervention(
                    observed_error(case.vs_reference.summary), policy().causal_reduction_pct,
                    eff_rtol == 0.0 and eff_atol == 0.0,
                )

                def _unaligned_row_is_causal_or_active(u_row: Mapping[str, Any]) -> bool:
                    mk_u = str(u_row.get("mismatch_kind") or "")
                    target_path_u = str(u_row["path"])
                    target_occ_u = int(u_row.get("occ_idx", 0))
                    is_cand_side = mk_u in ("cand_only_module", "extra_cand_call")
                    is_ref_side = mk_u in ("ref_only_module", "missing_cand_call")
                    if not (is_cand_side or is_ref_side):
                        return False
                    probe_src = candidate if is_cand_side else baseline
                    probe_dt = tdt if is_cand_side else torch.float32
                    probe_strict = not is_cand_side
                    if not (case.candidate.deterministic and case.reference.deterministic):
                        return False
                    try:
                        p_mod, _ = replay.prepare(probe_src, probe_dt)
                    except Exception:
                        return False
                    if not isinstance(p_mod, nn.Module):
                        del p_mod
                        return False
                    tgt_sub = next(
                        (sub for nm, sub in _iter_named_modules_static(p_mod) if nm == target_path_u),
                        None,
                    )
                    if tgt_sub is None:
                        del p_mod
                        return False
                    seen_u = [0]
                    bypassed_u = [False]
                    can_bypass_u = [False]

                    def _byp_kw(_m: nn.Module, a_h: tuple[Any, ...], kw_h: dict[str, Any], out_h: Any) -> Any:
                        cur = seen_u[0]
                        seen_u[0] = cur + 1
                        if cur != target_occ_u:
                            return out_h
                        if len(a_h) == 1 and not kw_h:
                            can_bypass_u[0] = True
                            bypassed_u[0] = True
                            return a_h[0]
                        if len(a_h) == 0 and len(kw_h) == 1:
                            can_bypass_u[0] = True
                            bypassed_u[0] = True
                            return next(iter(kw_h.values()))
                        return out_h

                    def _byp_leg(_m: nn.Module, a_h: tuple[Any, ...], out_h: Any) -> Any:
                        cur = seen_u[0]
                        seen_u[0] = cur + 1
                        if cur != target_occ_u:
                            return out_h
                        if len(a_h) == 1:
                            can_bypass_u[0] = True
                            bypassed_u[0] = True
                            return a_h[0]
                        return out_h

                    try:
                        h_u = tgt_sub.register_forward_hook(_byp_kw, with_kwargs=True)
                    except TypeError:
                        h_u = tgt_sub.register_forward_hook(_byp_leg)
                    try:
                        byp_out_cpu = replay.evaluate(p_mod, probe_dt, probe_strict)
                    except Exception:
                        # A downstream shape/runtime exception on bypass only proves dataflow/shape dependence,
                        # NEVER that this unaligned module caused the numerical error -> fail closed.
                        return False
                    finally:
                        h_u.remove()
                        del p_mod
                    if not (bypassed_u[0] and can_bypass_u[0]):
                        return False
                    cmp_a = case.reference.output if is_cand_side else byp_out_cpu
                    cmp_b = byp_out_cpu if is_cand_side else case.candidate.output
                    byp_witnesses = _collect_tree_witnesses(
                        cmp_a, cmp_b, path="out", rtol=eff_rtol, atol=eff_atol
                    )
                    byp_agg = _aggregate_witnesses(byp_witnesses)
                    byp_has_struct = any(
                        w.get("kind") in ("shape_mismatch", "structural_mismatch", "dtype_mismatch")
                        for w in byp_witnesses
                    )
                    return study.bypass(observed_error(byp_agg), byp_agg["passed"], byp_has_struct)

                for index in bypasses:
                    consumed += 1
                    if _unaligned_row_is_causal_or_active(layer_rows[index]):
                        first = index
                        break

            if first is not None:
                first_divergence_layer = public_layer(layer_rows[first])
            if plan.amplifier is not None:
                worst_amplifier_layer = public_layer(layer_rows[plan.amplifier])

            # The native plan owns the probe budget and ranks by invocation.
            # Actual tensors and controlled interventions stay in this process.
            observations: list[diagnosis.Probe] = []

            def run_probe(index: int) -> bool:
                result: Row | None = substitute(layer_rows[index])
                if result is None:
                    return False
                causal_interventions.append(result)
                observations.append(_observation(index, result))
                return bool(result.get("causal_culprit_verified"))

            for index in plan.substitutions(consumed):
                run_probe(index)
            for index in plan.backtrack(consumed, observations):
                if run_probe(index):
                    break
            location = plan.locate(first, observations)

    return Layers(
        layer_rows,
        alignment_mode,
        first_divergence_layer,
        worst_amplifier_layer,
        causal_interventions,
        location,
    )
