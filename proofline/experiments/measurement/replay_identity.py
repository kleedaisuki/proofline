"""Establish whether the measurement belongs to the expected workload and hardware."""

from __future__ import annotations

import re
from typing import Any

from proofline.experiments.measurement.device import _gpu_devices_match
from proofline.experiments.measurement.workload import (
    _parse_bench_dtype_strict,
)

from .contracts import _BOUND_MODULE_IDENTITY_KINDS
from .records import (
    Binding,
    Environment,
    Record,
    Validation,
)


def binding(
    bench_rep: Record,
    wi: Record,
    machine: Environment,
    target_iso: str,
    *,
    expected_device: str | None,
    expected_dtype: str | None,
    expected_workload: Record | None,
    require_workload_binding: bool,
) -> Binding | Validation:
    dev_name: str = machine.device_name
    canon_env_dk: str = machine.dtype_key
    # Hardware & canonical dtype compatibility
    unbound_workload = False
    baseline_only_bound = False
    if expected_dtype is not None:
        try:
            _, canon_exp_dk = _parse_bench_dtype_strict(expected_dtype)
        except Exception:
            canon_exp_dk = str(expected_dtype).strip().lower()
        if canon_env_dk != canon_exp_dk:
            return False, "UNMATCHED_WORKLOAD", f"bench dtype {canon_env_dk!r} != plan dtype {canon_exp_dk!r}"
    elif require_workload_binding:
        unbound_workload = True

    if expected_device is not None:
        if not _gpu_devices_match(expected_device, dev_name):
            return False, "UNMATCHED_WORKLOAD", f"bench device {dev_name!r} != plan device {expected_device!r}"
    elif require_workload_binding:
        unbound_workload = True

    # Strict Workload Identity Binding + exact 24-hex digests + phase_scope=='fwd' lock + state-machine closure with `target_isolation`
    _hex24_re = re.compile(r"^[0-9a-f]{24}$")
    _bound_mod_kinds = _BOUND_MODULE_IDENTITY_KINDS
    _unbound_mod_kinds = frozenset({"nn_module_unverifiable_config_unbound"})

    def _is_hex24(v: Any) -> bool:
        return isinstance(v, str) and bool(_hex24_re.fullmatch(v))

    if wi.get("schema") != "proofline.workload.v2":
        return False, "UNMEASURED", f"invalid_workload_identity_schema({wi.get('schema')!r})"
    if wi.get("workload_match_scope") != "structural_primitive_attrs_and_input_schema_only":
        return False, "UNMEASURED", f"invalid_workload_match_scope({wi.get('workload_match_scope')!r})"
    if wi.get("weights_value_bound") is not False:
        return False, "UNMEASURED", f"invalid_workload_weights_value_bound({wi.get('weights_value_bound')!r})"
    if not _is_hex24(wi.get("input_shape_digest")) or not _is_hex24(wi.get("input_layout_digest")):
        return False, "UNMEASURED", "invalid_workload_input_digest_format"
    # bench.v2 only executes forward() under torch.no_grad(); reject any non-'fwd' phase_scope claim.
    if wi.get("phase_scope") != "fwd":
        return False, "UNMEASURED", f"unsupported_or_invalid_workload_phase_scope({wi.get('phase_scope')!r})"
    if not isinstance(wi.get("baseline_class"), str) or not wi["baseline_class"].strip():
        return False, "UNMEASURED", "invalid_workload_baseline_class"
    if not isinstance(wi.get("candidate_class"), str) or not wi["candidate_class"].strip():
        return False, "UNMEASURED", "invalid_workload_candidate_class"
    if wi.get("label_baseline") != bench_rep["label_baseline"]:
        return False, "UNMEASURED", "contradictory_workload_label_baseline"
    if wi.get("label_candidate") != bench_rep["label_candidate"]:
        return False, "UNMEASURED", "contradictory_workload_label_candidate"

    b_kind = wi.get("baseline_identity_kind")
    b_dig = wi.get("baseline_param_digest")
    b_cnt = wi.get("baseline_param_count")
    if b_kind == "callable_unbound":
        if b_dig is not None or b_cnt is not None:
            return False, "UNMEASURED", "contradictory_baseline_callable_unbound_with_digest_or_count"
    elif isinstance(b_kind, str) and b_kind in _unbound_mod_kinds:
        if b_dig is not None or isinstance(b_cnt, bool) or not isinstance(b_cnt, int) or b_cnt < 0:
            return False, "UNMEASURED", "invalid_baseline_unverifiable_config_unbound"
        unbound_workload = True
    elif isinstance(b_kind, str) and b_kind in _bound_mod_kinds:
        if not _is_hex24(b_dig) or isinstance(b_cnt, bool) or not isinstance(b_cnt, int) or b_cnt < 0:
            return False, "UNMEASURED", "invalid_baseline_bound_digest_or_param_count"
    else:
        return False, "UNMEASURED", f"invalid_baseline_identity_kind({b_kind!r})"

    c_kind = wi.get("candidate_identity_kind")
    c_dig = wi.get("candidate_structure_digest")
    c_cnt = wi.get("candidate_param_count")
    if c_kind == "callable_unbound":
        if c_dig is not None or c_cnt is not None:
            return False, "UNMEASURED", "contradictory_candidate_callable_unbound_with_digest_or_count"
    elif isinstance(c_kind, str) and c_kind in _unbound_mod_kinds:
        if c_dig is not None or isinstance(c_cnt, bool) or not isinstance(c_cnt, int) or c_cnt < 0:
            return False, "UNMEASURED", "invalid_candidate_unverifiable_config_unbound"
        unbound_workload = True
    elif isinstance(c_kind, str) and c_kind in _bound_mod_kinds:
        if not _is_hex24(c_dig) or isinstance(c_cnt, bool) or not isinstance(c_cnt, int) or c_cnt < 0:
            return False, "UNMEASURED", "invalid_candidate_bound_digest_or_param_count"
    else:
        return False, "UNMEASURED", f"invalid_candidate_identity_kind({c_kind!r})"

    # Unconditional producer state-machine invariant: `ISOLATED_CLONE` is impossible for an unbound non-Module callable.
    if target_iso == "ISOLATED_CLONE" and (
        b_kind == "callable_unbound"
        or c_kind == "callable_unbound"
        or (b_dig is None and b_kind not in _unbound_mod_kinds)
        or (c_dig is None and c_kind not in _unbound_mod_kinds)
    ):
        return False, "UNMEASURED", "contradictory_isolated_clone_with_unbound_callable_identity"

    if b_dig is None:
        unbound_workload = True
    if require_workload_binding and c_dig is None:
        unbound_workload = True
    internal_workload_bound = bool(
        b_kind in _bound_mod_kinds and b_dig is not None and c_kind in _bound_mod_kinds and c_dig is not None
    )
    if expected_workload is not None:
        if not isinstance(expected_workload, dict):
            return False, "UNMATCHED_WORKLOAD", "invalid_expected_workload"
        if "schema" in expected_workload and expected_workload.get("schema") != "proofline.workload.v2":
            return (
                False,
                "UNMATCHED_WORKLOAD",
                f"invalid_expected_workload_schema({expected_workload.get('schema')!r})",
            )
        if "workload_match_scope" in expected_workload and expected_workload.get("workload_match_scope") != wi.get(
            "workload_match_scope"
        ):
            return (
                False,
                "UNMATCHED_WORKLOAD",
                f"expected_workload_match_scope_mismatch({expected_workload.get('workload_match_scope')!r})",
            )
        if "weights_value_bound" in expected_workload and expected_workload.get("weights_value_bound") is not False:
            return False, "UNMATCHED_WORKLOAD", "invalid_expected_workload_weights_value_bound"
        if expected_workload.get("label_baseline") is not None:
            if (
                not isinstance(expected_workload["label_baseline"], str)
                or wi.get("label_baseline") != expected_workload["label_baseline"]
            ):
                return (
                    False,
                    "UNMATCHED_WORKLOAD",
                    f"label_baseline_mismatch({wi.get('label_baseline')!r}_vs_{expected_workload['label_baseline']!r})",
                )
        if expected_workload.get("label_candidate") is not None:
            if (
                not isinstance(expected_workload["label_candidate"], str)
                or wi.get("label_candidate") != expected_workload["label_candidate"]
            ):
                return (
                    False,
                    "UNMATCHED_WORKLOAD",
                    f"label_candidate_mismatch({wi.get('label_candidate')!r}_vs_{expected_workload['label_candidate']!r})",
                )
        exp_dk = expected_workload.get("dtype_canonical")
        if exp_dk is not None:
            if not isinstance(exp_dk, str) or wi.get("dtype_canonical") != exp_dk:
                return (
                    False,
                    "UNMATCHED_WORKLOAD",
                    f"expected_workload_dtype_canonical_mismatch({wi.get('dtype_canonical')!r} vs {exp_dk!r})",
                )
        exp_tdt = expected_workload.get("torch_dtype")
        if exp_tdt is not None:
            if not isinstance(exp_tdt, str) or wi.get("torch_dtype") != exp_tdt:
                return (
                    False,
                    "UNMATCHED_WORKLOAD",
                    f"expected_workload_torch_dtype_mismatch({wi.get('torch_dtype')!r} vs {exp_tdt!r})",
                )
        exp_shape_dig = expected_workload.get("input_shape_digest")
        if not _is_hex24(exp_shape_dig) or wi.get("input_shape_digest") != exp_shape_dig:
            return False, "UNMATCHED_WORKLOAD", "input_shape_signature_mismatch"
        exp_lay = expected_workload.get("input_layout_digest")
        got_lay = wi.get("input_layout_digest")
        if exp_lay is None:
            if require_workload_binding:
                unbound_workload = True
        elif (not _is_hex24(exp_lay)) or got_lay != exp_lay:
            return False, "UNMATCHED_WORKLOAD", "input_layout_stride_or_alias_mismatch"
        if wi.get("eval_mode") is not expected_workload.get("eval_mode"):
            return False, "UNMATCHED_WORKLOAD", "eval_mode_mismatch"
        if wi.get("phase_scope") != expected_workload.get("phase_scope"):
            return (
                False,
                "UNMATCHED_WORKLOAD",
                f"phase_scope_mismatch({wi.get('phase_scope')} vs {expected_workload.get('phase_scope')})",
            )
        exp_base_cls = expected_workload.get("baseline_class")
        if exp_base_cls is not None:
            if not isinstance(exp_base_cls, str) or wi.get("baseline_class") != exp_base_cls:
                return (
                    False,
                    "UNMATCHED_WORKLOAD",
                    f"baseline_class_mismatch({wi.get('baseline_class')!r} vs {exp_base_cls!r})",
                )
        exp_pd = expected_workload.get("baseline_param_digest")
        exp_b_cnt = expected_workload.get("baseline_param_count")
        exp_b_kind = expected_workload.get("baseline_identity_kind")
        if exp_b_kind is not None:
            if exp_b_kind == "callable_unbound":
                if exp_pd is not None or exp_b_cnt is not None:
                    return False, "UNMATCHED_WORKLOAD", "contradictory_expected_baseline_callable_unbound"
            elif isinstance(exp_b_kind, str) and exp_b_kind in _unbound_mod_kinds:
                if exp_pd is not None:
                    return (
                        False,
                        "UNMATCHED_WORKLOAD",
                        "contradictory_expected_baseline_unverifiable_config_unbound",
                    )
                unbound_workload = True
            elif isinstance(exp_b_kind, str) and exp_b_kind in _bound_mod_kinds:
                if not _is_hex24(exp_pd):
                    return False, "UNMATCHED_WORKLOAD", "missing_or_invalid_expected_baseline_bound_digest"
            else:
                return False, "UNMATCHED_WORKLOAD", f"invalid_expected_baseline_identity_kind({exp_b_kind!r})"
            if b_kind != exp_b_kind:
                return False, "UNMATCHED_WORKLOAD", f"baseline_identity_kind_mismatch({b_kind!r} vs {exp_b_kind!r})"
        if exp_b_cnt is not None:
            if isinstance(exp_b_cnt, bool) or not isinstance(exp_b_cnt, int) or exp_b_cnt < 0 or b_cnt != exp_b_cnt:
                return False, "UNMATCHED_WORKLOAD", f"baseline_param_count_mismatch({b_cnt!r} vs {exp_b_cnt!r})"
        got_pd = b_dig
        if exp_pd is None:
            unbound_workload = True
        elif (not _is_hex24(exp_pd)) or got_pd != exp_pd:
            return False, "UNMATCHED_WORKLOAD", "baseline_module_structure_or_parameters_mismatch"
        exp_cand_dig = expected_workload.get("candidate_structure_digest")
        exp_cand_cls = expected_workload.get("candidate_class")
        exp_c_cnt = expected_workload.get("candidate_param_count")
        exp_c_kind = expected_workload.get("candidate_identity_kind")
        if exp_c_kind is not None:
            if exp_c_kind == "unspecified":
                if exp_cand_dig is not None or exp_c_cnt is not None or exp_cand_cls is not None:
                    return False, "UNMATCHED_WORKLOAD", "contradictory_expected_candidate_unspecified"
            elif exp_c_kind == "callable_unbound":
                if exp_cand_dig is not None or exp_c_cnt is not None:
                    return False, "UNMATCHED_WORKLOAD", "contradictory_expected_candidate_callable_unbound"
                if c_kind != "callable_unbound":
                    return (
                        False,
                        "UNMATCHED_WORKLOAD",
                        f"candidate_identity_kind_mismatch({c_kind!r} vs {exp_c_kind!r})",
                    )
            elif isinstance(exp_c_kind, str) and exp_c_kind in _unbound_mod_kinds:
                if exp_cand_dig is not None:
                    return (
                        False,
                        "UNMATCHED_WORKLOAD",
                        "contradictory_expected_candidate_unverifiable_config_unbound",
                    )
                if c_kind != exp_c_kind:
                    return (
                        False,
                        "UNMATCHED_WORKLOAD",
                        f"candidate_identity_kind_mismatch({c_kind!r} vs {exp_c_kind!r})",
                    )
                unbound_workload = True
            elif isinstance(exp_c_kind, str) and exp_c_kind in _bound_mod_kinds:
                if not _is_hex24(exp_cand_dig):
                    return False, "UNMATCHED_WORKLOAD", "missing_or_invalid_expected_candidate_bound_digest"
                if c_kind != exp_c_kind:
                    return (
                        False,
                        "UNMATCHED_WORKLOAD",
                        f"candidate_identity_kind_mismatch({c_kind!r} vs {exp_c_kind!r})",
                    )
            else:
                return False, "UNMATCHED_WORKLOAD", f"invalid_expected_candidate_identity_kind({exp_c_kind!r})"
        if exp_c_cnt is not None:
            if isinstance(exp_c_cnt, bool) or not isinstance(exp_c_cnt, int) or exp_c_cnt < 0 or c_cnt != exp_c_cnt:
                return False, "UNMATCHED_WORKLOAD", f"candidate_param_count_mismatch({c_cnt!r} vs {exp_c_cnt!r})"
        if exp_cand_dig is not None:
            if (not _is_hex24(exp_cand_dig)) or c_dig != exp_cand_dig:
                return False, "UNMATCHED_WORKLOAD", "candidate_module_structure_mismatch"
        elif require_workload_binding:
            # Expected plan is baseline-only (no planned candidate identity) -> NEVER promote to full candidate-bound MEASURED.
            baseline_only_bound = True
        if exp_cand_cls is not None and (
            not isinstance(exp_cand_cls, str) or wi.get("candidate_class") != exp_cand_cls
        ):
            return (
                False,
                "UNMATCHED_WORKLOAD",
                f"candidate_class_mismatch({wi.get('candidate_class')!r} vs {exp_cand_cls!r})",
            )
    elif require_workload_binding:
        unbound_workload = True

    return Binding(internal_workload_bound, unbound_workload, baseline_only_bound)
