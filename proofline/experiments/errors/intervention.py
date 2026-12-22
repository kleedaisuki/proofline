"""Find diverging invocations and spend the causal probe budget in dependency order."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn as nn

from proofline.experiments.errors.alignment import (
    _compare_layer_traces,
)
from proofline.experiments.errors.capture import (
    _NO_REF_ACT,
    _iter_named_modules_static,
)
from proofline.experiments.errors.causality import (
    _run_causal_substitution_probe,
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
    threshold: float = policy().causal_reduction_pct / 100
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

    def _row_amp_sort_key(r: Mapping[str, Any]) -> tuple[int, float, float, int]:
        ar = r.get("amplification_ratio")
        dn = r.get("delta_norm_violation")
        dn_f = float("inf") if dn == float("inf") else (float(dn) if dn is not None else -1.0)
        if ar is None:
            return (0, -1.0, dn_f, -int(r["order"]))
        if ar == float("inf"):
            return (2, float("inf"), dn_f, -int(r["order"]))
        return (1, float(ar), dn_f, -int(r["order"]))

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
            paired_rows = [r for r in layer_rows if not r.get("call_count_mismatch")]
            non_root_rows = [r for r in paired_rows if not bool(r.get("is_root", False))]
            unaligned_non_root_rows = [
                r for r in layer_rows if r.get("call_count_mismatch") and not bool(r.get("is_root", False))
            ]
            root_rows = [r for r in paired_rows if bool(r.get("is_root", False))]
            _INTERNAL_ROW_KEYS = ("_ref_out_cpu", "_ref_raw_in_cpu", "ref_pre_occ_idx")
            # Priority: (1) paired non-root originating divergence, (2) unaligned structural
            # non-root divergence (cand_only_module / ref_only_module / extra/missing call), (3) <root>.
            for row in non_root_rows:
                if row["incoming_passed"] and (not row["output_passed"]):
                    first_divergence_layer = {k: v for k, v in row.items() if k not in _INTERNAL_ROW_KEYS}
                    break
            causal_probes_used = 0
            if first_divergence_layer is None and unaligned_non_root_rows and causal_probes > 0:
                orig_abs_u = case.vs_reference.summary["max_abs_diff"]
                orig_nv_u = float(case.vs_reference.summary["max_norm_violation"])
                orig_nf_u = int(case.vs_reference.summary["nonfinite_mismatch_count"])
                orig_fin_fail_u = int(case.vs_reference.summary.get("n_fail_finite") or 0)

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
                    if (not byp_agg["passed"]) and byp_has_struct:
                        return False
                    if bool(byp_agg["passed"]):
                        return True
                    byp_nf = int(byp_agg["nonfinite_mismatch_count"])
                    byp_fin_fail = int(byp_agg.get("n_fail_finite") or 0)
                    orig_tot_fail_u = orig_nf_u + orig_fin_fail_u
                    byp_tot_fail = byp_nf + byp_fin_fail
                    if (
                        orig_nf_u > 0
                        and byp_nf < orig_nf_u
                        and orig_tot_fail_u > 0
                        and byp_tot_fail < orig_tot_fail_u
                        and (1.0 - (float(byp_tot_fail) / float(orig_tot_fail_u))) >= threshold
                    ):
                        return True
                    if byp_nf > 0:
                        return False
                    byp_abs = byp_agg["max_abs_diff"]
                    if (
                        orig_abs_u is not None
                        and math.isfinite(orig_abs_u)
                        and orig_abs_u > 0.0
                        and byp_abs is not None
                        and math.isfinite(byp_abs)
                        and ((orig_abs_u - byp_abs) / orig_abs_u) >= threshold
                    ):
                        return True
                    byp_nv = float(byp_agg["max_norm_violation"])
                    if (
                        math.isfinite(orig_nv_u)
                        and orig_nv_u > 0.0
                        and math.isfinite(byp_nv)
                        and ((orig_nv_u - byp_nv) / orig_nv_u) >= threshold
                    ):
                        return True
                    return False

                for row in unaligned_non_root_rows:
                    if causal_probes_used >= causal_probes:
                        break
                    if row["incoming_passed"] and (not row["output_passed"]):
                        causal_probes_used += 1
                        if _unaligned_row_is_causal_or_active(row):
                            first_divergence_layer = {
                                k: v for k, v in row.items() if k not in _INTERNAL_ROW_KEYS
                            }
                            break
            if first_divergence_layer is None and (not trace_truncated):
                for row in root_rows:
                    if row["incoming_passed"] and (not row["output_passed"]):
                        first_divergence_layer = {k: v for k, v in row.items() if k not in _INTERNAL_ROW_KEYS}
                        break
            failing_rows = [
                r for r in paired_rows if (not r["output_passed"]) and bool(r.get("kwargs_captured", True))
            ]
            non_root_failing_paired = [
                r
                for r in failing_rows
                if (not bool(r.get("is_root", False))) and r.get("delta_norm_violation") is not None
            ]
            non_root_strictly_amp = [
                r
                for r in non_root_failing_paired
                if (float(r.get("delta_norm_violation") or 0.0) > 0.0)
                or (r.get("amplification_ratio") is not None and float(r["amplification_ratio"]) > 1.0)
            ]
            root_failing_paired = [
                r
                for r in failing_rows
                if bool(r.get("is_root", False)) and r.get("delta_norm_violation") is not None
            ]
            non_root_failing = [r for r in failing_rows if not bool(r.get("is_root", False))]
            if trace_truncated:
                amp_pool: list[dict[str, Any]] = []
            else:
                amp_pool = (
                    non_root_strictly_amp
                    or root_failing_paired
                    or non_root_failing_paired
                    or non_root_failing
                    or failing_rows
                )
            if amp_pool:
                worst_r = max(amp_pool, key=_row_amp_sort_key)
                worst_amplifier_layer = {k: v for k, v in worst_r.items() if k not in _INTERNAL_ROW_KEYS}

            rem_probes_main = max(0, int(causal_probes) - causal_probes_used)
            if case.candidate.deterministic and case.reference.deterministic and rem_probes_main > 0:
                suspects: list[Mapping[str, Any]] = []
                seen_occ: set[tuple[bool, str, int]] = set()
                # Causal output substitution (`do(out_L = ref_out_L)`) only isolates layer L as
                # a culprit when L's incoming activations already matched reference (`incoming_passed=True`);
                # substituting a downstream layer whose inputs already diverged erases upstream error too.
                if first_divergence_layer is not None and not bool(
                    first_divergence_layer.get("is_root", False)
                ):
                    fd_key = (
                        False,
                        str(first_divergence_layer["path"]),
                        int(first_divergence_layer.get("occ_idx", 0)),
                    )
                    match_fd = next(
                        (
                            r
                            for r in paired_rows
                            if (bool(r.get("is_root", False)), str(r["path"]), int(r.get("occ_idx", 0)))
                            == fd_key
                        ),
                        None,
                    )
                    if match_fd is not None and match_fd.get("_ref_out_cpu", _NO_REF_ACT) is not _NO_REF_ACT:
                        suspects.append(match_fd)
                        seen_occ.add(fd_key)
                non_root_originating = [r for r in non_root_failing if bool(r.get("incoming_passed"))]
                for r in sorted(non_root_originating, key=_row_amp_sort_key, reverse=True):
                    if len(suspects) >= rem_probes_main:
                        break
                    r_key = (bool(r.get("is_root", False)), str(r["path"]), int(r.get("occ_idx", 0)))
                    if r_key not in seen_occ and r.get("_ref_out_cpu", _NO_REF_ACT) is not _NO_REF_ACT:
                        suspects.append(r)
                        seen_occ.add(r_key)
                for susp in suspects[:rem_probes_main]:
                    causal_probes_used += 1
                    sub_res: Row | None = substitute(susp)
                    if sub_res is not None:
                        causal_interventions.append(sub_res)
                # If a first-divergence suspect turned out to be an amplifier of a sub-tolerance or signed-zero
                # upstream discrepancy, backtrack within the remaining causal_probes budget to locate the true origin.
                rem_causal_budget = max(0, int(causal_probes) - causal_probes_used)
                if (
                    rem_causal_budget > 0
                    and any(c.get("upstream_input_explains_error") for c in causal_interventions)
                    and not any(c.get("causal_culprit_verified") for c in causal_interventions)
                ):
                    amp_paths = {
                        (bool(c.get("is_root", False)), str(c["module_path"]), int(c.get("occ_idx", 0)))
                        for c in causal_interventions
                        if c.get("upstream_input_explains_error")
                    }
                    max_amp_order = max(
                        (
                            int(r["order"])
                            for r in paired_rows
                            if (bool(r.get("is_root", False)), str(r["path"]), int(r.get("occ_idx", 0)))
                            in amp_paths
                        ),
                        default=10**9,
                    )
                    upstream_cands = [
                        r
                        for r in non_root_rows
                        if int(r["order"]) < max_amp_order
                        and bool(r.get("incoming_passed"))
                        and (
                            (r.get("output_norm_violation") or 0.0) > 0.0
                            or (r.get("output_max_abs_diff") or 0.0) > 0.0
                            or not bool(r.get("output_exact_match", True))
                        )
                        and (bool(r.get("is_root", False)), str(r["path"]), int(r.get("occ_idx", 0)))
                        not in seen_occ
                        and r.get("_ref_out_cpu", _NO_REF_ACT) is not _NO_REF_ACT
                    ]
                    upstream_cands.sort(
                        key=lambda r: (0 if r.get("incoming_exact_match") else 1, int(r["order"]))
                    )
                    for up_r in upstream_cands[:rem_causal_budget]:
                        sub_up: Row | None = substitute(up_r)
                        if sub_up is not None:
                            causal_interventions.append(sub_up)
                            if sub_up.get("causal_culprit_verified"):
                                break

    return Layers(
        layer_rows, alignment_mode, first_divergence_layer, worst_amplifier_layer, causal_interventions
    )
