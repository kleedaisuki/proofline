"""Verify fresh targets, classify mutation and run the reference before benchmarking."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from proofline._utils import sanitize_json as _sanitize_json
from proofline.experiments.measurement.contracts import (
    _FP32_REFERENCE_SCOPE,
    _REFERENCE_PRECISION_POLICY,
    _TIMING_PRECISION_SCOPE,
)
from proofline.experiments.measurement.freeze import (
    _capture_input_origin_map,
    _freeze_to_cpu,
)
from proofline.experiments.measurement.inputs import (
    _clone_graph,
    _materialize_seeded_graph,
)
from proofline.experiments.measurement.isolate import (
    _prepare_isolated_target,
)
from proofline.experiments.measurement.mutation import (
    _input_mutated,
)
from proofline.experiments.measurement.parity import (
    _compare_output_trees,
)
from proofline.experiments.measurement.precision import (
    _FP32_ALLOWED_COMPLEX,
    _FP32_ALLOWED_FLOATS,
    _all_float_leaves_are_fp32,
    _all_float_leaves_are_fp64,
    _check_live_inputs_precision,
    _collect_tensor_devices,
)
from proofline.experiments.measurement.runtime import (
    _disable_all_autocast,
    _is_fp32_unsupported_error,
    _is_reduced_fp32_active,
    _isolated_rng_context,
    _strict_fp32_precision,
)
from proofline.experiments.measurement.snapshots import (
    _snapshot_input_state,
)
from proofline.experiments.measurement.storage import (
    _device_matches_target,
)

from .effects import compare_effects
from .trial import _REFUSED_ISO, Template, Trial


@dataclass(slots=True)
class Probe:
    parity: dict[str, Any]
    isolation: list[str]
    base_mutates: bool
    cand_mutates: bool
    side_effects_ok: bool
    fp32_status: str
    escaped: bool


def probe_targets(trial: Trial, template: Template) -> Probe | dict[str, Any]:
    # 1. Input Mutation Probe (ALWAYS runs even if check_parity=False!) & Optional Parity Gate
    parity_report: dict[str, Any] = {
        "checked": trial.check_parity,
        "status": "SKIPPED",
        "rtol": trial.rtol,
        "atol": trial.atol,
        "passed": None,
        "same_dtype": None,
        "fp32_reference": None,
        "baseline_low_vs_fp32": None,
        "baseline_fp32_drift": False,
        "post_warmup_parity": None,
        "timing_output_parity": None,
        "input_side_effect_parity": None,
        "baseline_mutates_input": False,
        "candidate_mutates_input": False,
        "reference_precision_policy": _REFERENCE_PRECISION_POLICY,
        "fp32_reference_scope": _FP32_REFERENCE_SCOPE,
        "timing_precision_scope": _TIMING_PRECISION_SCOPE,
    }

    isolation_tiers: list[str] = []
    base_par, iso_b = _prepare_isolated_target(
        trial.baseline,
        trial.device.target,
        trial.torch_dtype,
        trial.eval_mode,
        allow_unisolated_module=trial.allow_unisolated,
    )
    cand_par, iso_c = _prepare_isolated_target(
        trial.candidate,
        trial.device.target,
        trial.torch_dtype,
        trial.eval_mode,
        allow_unisolated_module=trial.allow_unisolated,
    )
    if iso_b in _REFUSED_ISO or iso_c in _REFUSED_ISO:
        return _sanitize_json(
            {
                "ok": False,
                "reason": (
                    "Refused execution to prevent mutating original nn.Module or altering module topology: custom copy protocol, "
                    f"shared mutable state, or broken clone/cast alias topology (baseline={iso_b}, candidate={iso_c})."
                ),
                "target_isolation": "UNISOLATED_CALLABLE",
                "evidence_tier": "UNAVAILABLE",
                "gate_passed": False,
            }
        )
    isolation_tiers.extend([iso_b, iso_c])

    # Snapshot version/bits on the ACTUAL cloned call inputs right BEFORE calling (avoids set_() _version=1 false positives!)
    pos_b_par, kw_b_par = _clone_graph((template.args, template.kwargs))
    snap_b_par = _snapshot_input_state((pos_b_par, kw_b_par))
    pos_c_par, kw_c_par = _clone_graph((template.args, template.kwargs))
    snap_c_par = _snapshot_input_state((pos_c_par, kw_c_par))
    cross_device_escape_detected = False

    # Pre-check initial inputs for IEEE FP32 (catches unpromoted low-precision NumPy inputs unconditionally.)
    pre_init_f32_ok = bool(
        trial.torch_dtype != torch.float32
        or (
            _check_live_inputs_precision(
                snap_b_par,
                (pos_b_par, kw_b_par),
                allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
            )
            and _check_live_inputs_precision(
                snap_c_par,
                (pos_c_par, kw_c_par),
                allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
            )
        )
    )

    # When workload dtype is FP32 AND ambient precision is already strict IEEE FP32, audit BOTH initial calls under `_strict_fp32_precision` so `IDENTICAL_TO_SAME_DTYPE` is ONLY emitted when both calls provably stayed strict throughout.
    initial_fp32_strict_checked = bool(
        trial.torch_dtype == torch.float32 and not _is_reduced_fp32_active(trial.device.target)
    )
    ps_init_b: dict[str, Any] = {"verified": False, "restore_errors": []}
    ps_init_c: dict[str, Any] = {"verified": False, "restore_errors": []}
    in_orig_b = _capture_input_origin_map((pos_b_par, kw_b_par))
    in_orig_c = _capture_input_origin_map((pos_c_par, kw_c_par))
    with torch.no_grad(), _disable_all_autocast():
        with (
            (
                _strict_fp32_precision(trial.device.target)
                if initial_fp32_strict_checked
                else contextlib.nullcontext(ps_init_b)
            ) as ps_init_b,
            _isolated_rng_context(
                trial.device.target, trial.device.index, seed=trial.seed, tracker=trial.rng_tracker
            ),
        ):
            out_base_raw = base_par(*pos_b_par, **kw_b_par)
            trial.device.synchronize()
            out_devs_b = _collect_tensor_devices(out_base_raw)
            if any(not _device_matches_target(d, trial.device.target) for d in out_devs_b):
                cross_device_escape_detected = True
            base_mut_init = _input_mutated(snap_b_par, (pos_b_par, kw_b_par))
            post_in_b = _capture_input_origin_map((pos_b_par, kw_b_par)) if base_mut_init else None
            out_base_frozen = _freeze_to_cpu(out_base_raw, _in_origins=in_orig_b, _post_in_origins=post_in_b)
        with (
            (
                _strict_fp32_precision(trial.device.target)
                if initial_fp32_strict_checked
                else contextlib.nullcontext(ps_init_c)
            ) as ps_init_c,
            _isolated_rng_context(
                trial.device.target, trial.device.index, seed=trial.seed, tracker=trial.rng_tracker
            ),
        ):
            out_cand_raw = cand_par(*pos_c_par, **kw_c_par)
            trial.device.synchronize()
            out_devs_c = _collect_tensor_devices(out_cand_raw)
            if any(not _device_matches_target(d, trial.device.target) for d in out_devs_c):
                cross_device_escape_detected = True
            cand_mut_init = _input_mutated(snap_c_par, (pos_c_par, kw_c_par))
            post_in_c = _capture_input_origin_map((pos_c_par, kw_c_par)) if cand_mut_init else None
            out_cand_frozen = _freeze_to_cpu(out_cand_raw, _in_origins=in_orig_c, _post_in_origins=post_in_c)
    out_raw_f32_extras_ok = bool(
        trial.torch_dtype != torch.float32
        or (
            _check_live_inputs_precision(
                None,
                out_base_raw,
                allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
            )
            and _check_live_inputs_precision(
                None,
                out_cand_raw,
                allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
            )
        )
    )
    initial_fp32_restore_errors = list(ps_init_b.get("restore_errors") or ()) + list(
        ps_init_c.get("restore_errors") or ()
    )
    initial_fp32_strict_ok = bool(
        initial_fp32_strict_checked
        and ps_init_b.get("verified", False)
        and ps_init_c.get("verified", False)
        and not initial_fp32_restore_errors
    )

    base_mutates = base_mut_init
    cand_mutates = cand_mut_init
    parity_report["baseline_mutates_input"] = base_mutates
    parity_report["candidate_mutates_input"] = cand_mutates

    side_eff_rep = compare_effects(
        trial,
        base_mutates,
        cand_mutates,
        snap_b_par,
        (pos_b_par, kw_b_par),
        snap_c_par,
        (pos_c_par, kw_c_par),
    )
    parity_report["input_side_effect_parity"] = side_eff_rep
    side_eff_ok = bool(side_eff_rep["passed"])

    def _run_dedicated_fp32_ref(require_dt_match: bool) -> tuple[str, dict[str, Any], dict[str, Any] | None]:
        base_fp32 = pos_fp32 = kw_fp32 = snap_fp32 = out_fp32_raw = out_fp32_frozen = None
        try:
            base_fp32, iso_f32 = _prepare_isolated_target(
                trial.baseline,
                trial.device.target,
                torch.float32,
                trial.eval_mode,
                allow_unisolated_module=trial.allow_unisolated,
            )
            if iso_f32 in _REFUSED_ISO:
                return (
                    "UNSUPPORTED",
                    {
                        "status": "UNSUPPORTED",
                        "passed": None,
                        "reason": f"Baseline module could not be safely isolated for IEEE FP32 reference ({iso_f32}).",
                    },
                    None,
                )
            isolation_tiers.append(iso_f32)
            if iso_f32 != "ISOLATED_CLONE" and not isinstance(trial.baseline, nn.Module):
                return (
                    "UNSUPPORTED",
                    {
                        "status": "UNSUPPORTED",
                        "passed": None,
                        "reason": "Non-Module callable cannot be independently cast to isolated IEEE FP32 reference.",
                    },
                    None,
                )
            gen_fp32 = torch.Generator(device="cpu").manual_seed(trial.seed)
            pos_fp32, kw_fp32 = _materialize_seeded_graph(
                template.original, trial.device.target, torch.float32, gen_fp32
            )
            snap_fp32 = _snapshot_input_state((pos_fp32, kw_fp32))
            pre_fp32_in_ok = _check_live_inputs_precision(
                snap_fp32,
                (pos_fp32, kw_fp32),
                allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
            )
            if not pre_fp32_in_ok:
                return (
                    "INTERNAL_DOWNCAST_UNVERIFIED",
                    {
                        "status": "INTERNAL_DOWNCAST_UNVERIFIED",
                        "passed": None,
                        "output_precision_verified": False,
                        "reason": "FP32 reference input graph contained lower-precision float/complex leaf (e.g. float16 NumPy input).",
                    },
                    None,
                )
            prec_state: dict[str, Any] = {}
            prec_unverified = False
            run_exc: Exception | None = None
            in_orig_f32 = _capture_input_origin_map((pos_fp32, kw_fp32))
            # Defer ALL returns until AFTER `_strict_fp32_precision` exits so `restore_errors` ALWAYS has top priority.
            try:
                with (
                    torch.no_grad(),
                    _strict_fp32_precision(trial.device.target) as prec_state,
                    _isolated_rng_context(
                        trial.device.target, trial.device.index, seed=trial.seed, tracker=trial.rng_tracker
                    ),
                ):
                    if not prec_state.get("verified", False):
                        prec_unverified = True
                    else:
                        out_fp32_raw = base_fp32(*pos_fp32, **kw_fp32)
                        trial.device.synchronize()
                        fp32_mut_init = _input_mutated(snap_fp32, (pos_fp32, kw_fp32))
                        post_in_f32 = _capture_input_origin_map((pos_fp32, kw_fp32)) if fp32_mut_init else None
                        out_fp32_frozen = _freeze_to_cpu(
                            out_fp32_raw, _in_origins=in_orig_f32, _post_in_origins=post_in_f32
                        )
            except Exception as exc:
                run_exc = exc
            if prec_state.get("restore_errors"):
                return (
                    "ERROR",
                    {
                        "status": "ERROR",
                        "passed": False,
                        "reason": f"Strict FP32 precision restore failed: {'; '.join(prec_state['restore_errors'][:4])}",
                    },
                    None,
                )
            if run_exc is not None:
                if _is_fp32_unsupported_error(run_exc):
                    return (
                        "UNSUPPORTED",
                        {"status": "UNSUPPORTED", "passed": None, "reason": repr(run_exc)[:200]},
                        None,
                    )
                return "ERROR", {"status": "ERROR", "passed": False, "reason": repr(run_exc)[:200]}, None
            if prec_unverified or (not prec_state.get("verified", False)):
                return (
                    "INTERNAL_DOWNCAST_UNVERIFIED",
                    {
                        "status": "INTERNAL_DOWNCAST_UNVERIFIED",
                        "passed": None,
                        "output_precision_verified": False,
                        "reason": "Could not verify strict IEEE FP32 backend controls (TF32/MKLDNN precision lock failed or was weakened during call).",
                    },
                    None,
                )
            fp32_mut = _input_mutated(snap_fp32, (pos_fp32, kw_fp32))
            post_fp32_in_ok = _check_live_inputs_precision(
                snap_fp32,
                (pos_fp32, kw_fp32),
                allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
            )
            post_fp32_out_extra_ok = _check_live_inputs_precision(
                None,
                out_fp32_raw,
                allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
            )
            if (
                not _all_float_leaves_are_fp32(out_fp32_frozen)
                or (not post_fp32_in_ok)
                or (not post_fp32_out_extra_ok)
            ):
                return (
                    "INTERNAL_DOWNCAST_UNVERIFIED",
                    {
                        "status": "INTERNAL_DOWNCAST_UNVERIFIED",
                        "passed": None,
                        "output_precision_verified": False,
                        "reason": "Baseline output or mutated input contained lower-precision float/complex leaf despite strict FP32 input.",
                    },
                    None,
                )
            fp32_res = _compare_output_trees(
                out_fp32_frozen,
                out_cand_frozen,
                rtol=trial.rtol,
                atol=trial.atol,
                require_dtype_match=require_dt_match,
                require_device_match=True,
                expected_device=trial.device.target,
            )
            base_q = _compare_output_trees(
                out_fp32_frozen,
                out_base_frozen,
                rtol=trial.rtol,
                atol=trial.atol,
                require_dtype_match=require_dt_match,
                require_device_match=True,
                expected_device=trial.device.target,
            )
            # Verify input side-effect continuity & value parity against dedicated FP32 reference for BOTH candidate AND baseline
            if fp32_mut != base_mutates:
                base_q = {
                    **base_q,
                    "passed": False,
                    "reason": f"fp32_baseline_asymmetric_input_mutation(fp32={fp32_mut}, base={base_mutates})",
                }
            if fp32_mut != cand_mutates or fp32_mut != base_mutates:
                fp32_res = {
                    **fp32_res,
                    "passed": False,
                    "reason": f"fp32_reference_asymmetric_input_mutation(fp32={fp32_mut}, base={base_mutates}, cand={cand_mutates})",
                }
            elif fp32_mut:
                f32_se = compare_effects(
                    trial,
                    fp32_mut,
                    cand_mutates,
                    snap_fp32,
                    (pos_fp32, kw_fp32),
                    snap_c_par,
                    (pos_c_par, kw_c_par),
                    require_dt_match=require_dt_match,
                )
                if not f32_se["passed"]:
                    fp32_res = {
                        **fp32_res,
                        "passed": False,
                        "reason": f"fp32_reference_{f32_se['reason']}",
                    }
                b_f32_se = compare_effects(
                    trial,
                    fp32_mut,
                    base_mutates,
                    snap_fp32,
                    (pos_fp32, kw_fp32),
                    snap_b_par,
                    (pos_b_par, kw_b_par),
                    require_dt_match=require_dt_match,
                )
                if not b_f32_se["passed"]:
                    base_q = {
                        **base_q,
                        "passed": False,
                        "reason": f"fp32_baseline_{b_f32_se['reason']}",
                    }
            st_f = "PASSED" if fp32_res["passed"] else "FAILED"
            out_rec_f32: dict[str, Any] = {"status": st_f, **fp32_res}
            if st_f == "PASSED":
                out_rec_f32["output_precision_verified"] = True
            return st_f, out_rec_f32, base_q
        finally:
            del base_fp32, pos_fp32, kw_fp32, snap_fp32, out_fp32_raw, out_fp32_frozen

    fp32_status = "NOT_RUN"
    if trial.check_parity:
        same_dt_cmp = _compare_output_trees(
            out_base_frozen,
            out_cand_frozen,
            rtol=trial.rtol,
            atol=trial.atol,
            require_dtype_match=True,
            require_device_match=True,
            expected_device=trial.device.target,
        )
        parity_report["same_dtype"] = same_dt_cmp

        if trial.torch_dtype == torch.float64:
            if _all_float_leaves_are_fp64(out_base_frozen) and _all_float_leaves_are_fp64(out_cand_frozen):
                fp32_status = "SKIPPED_HIGHER_PRECISION_FP64"
                fp32_cmp: dict[str, Any] = {
                    "status": fp32_status,
                    "passed": same_dt_cmp["passed"],
                    "output_precision_verified": True,
                    "reason": "Workload runs in FP64 and all observed float/complex output leaves are FP64/complex128.",
                }
            else:
                fp32_status = "INTERNAL_DOWNCAST_UNVERIFIED"
                fp32_cmp = {
                    "status": fp32_status,
                    "passed": None,
                    "output_precision_verified": False,
                    "reason": "FP64 workload produced non-FP64 float or non-complex128 output leaf (internal downcast).",
                }
            base_quant_cmp: dict[str, Any] | None = None
        elif trial.torch_dtype == torch.float32:
            reduced_fp32_active = _is_reduced_fp32_active(trial.device.target)
            if initial_fp32_restore_errors:
                fp32_status = "ERROR"
                fp32_cmp = {
                    "status": fp32_status,
                    "passed": False,
                    "reason": f"Initial strict FP32 precision restore failed: {'; '.join(initial_fp32_restore_errors[:4])}",
                }
                base_quant_cmp = None
            elif initial_fp32_strict_ok and not reduced_fp32_active:
                in_f32_ok = (
                    pre_init_f32_ok
                    and out_raw_f32_extras_ok
                    and _check_live_inputs_precision(
                        snap_b_par,
                        (pos_b_par, kw_b_par),
                        allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                        allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
                    )
                    and _check_live_inputs_precision(
                        snap_c_par,
                        (pos_c_par, kw_c_par),
                        allowed_float_dtypes=_FP32_ALLOWED_FLOATS,
                        allowed_complex_dtypes=_FP32_ALLOWED_COMPLEX,
                    )
                )
                if (
                    _all_float_leaves_are_fp32(out_base_frozen)
                    and _all_float_leaves_are_fp32(out_cand_frozen)
                    and in_f32_ok
                ):
                    fp32_status = "IDENTICAL_TO_SAME_DTYPE"
                    fp32_cmp = {"status": fp32_status, "output_precision_verified": True, **same_dt_cmp}
                else:
                    fp32_status = "INTERNAL_DOWNCAST_UNVERIFIED"
                    fp32_cmp = {
                        "status": fp32_status,
                        "passed": None,
                        "output_precision_verified": False,
                        "reason": "Output or mutated input contained sub-FP32 float/complex leaf despite FP32 input and disabled autocast.",
                    }
                base_quant_cmp = None
            else:
                fp32_status, fp32_cmp, base_quant_cmp = _run_dedicated_fp32_ref(require_dt_match=True)
        else:
            fp32_status, fp32_cmp, base_quant_cmp = _run_dedicated_fp32_ref(require_dt_match=False)

        parity_report["fp32_reference"] = fp32_cmp
        parity_report["baseline_low_vs_fp32"] = base_quant_cmp

    return Probe(
        parity_report,
        isolation_tiers,
        base_mutates,
        cand_mutates,
        side_eff_ok,
        fp32_status,
        cross_device_escape_detected,
    )
