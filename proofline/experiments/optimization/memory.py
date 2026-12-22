"""Model latency and peak working-set projections."""

from __future__ import annotations

from typing import Any, Mapping

import torch.nn as nn

from proofline._native import liveness
from proofline._utils import opt_finite_nonneg as _opt_finite_nonneg
from proofline.graph.autodiff_bounds import ComputeDAG, dag_from_torch_module
from proofline.graph.trace import require_complete_dag, require_complete_report
from proofline.hardware.devices import GPU


def _extract_primary_est_us(analysis: Mapping[str, Any], *, eval_mode: bool = True) -> float | None:
    require_complete_report(analysis)
    value: float | None = _opt_finite_nonneg(
        analysis.get("T_stage_fwd_us" if eval_mode else "T_stage_train_us")
    )
    return value if value is not None and value > 0 else None


def _consumes_inputs(attrs: Mapping[str, Any]) -> bool:
    # Old traces carry a single flag. New traces can distinguish model inputs
    # from parameters and other external tensors in the per-edge records.
    external: Any = attrs.get("external_inputs")
    if isinstance(external, (list, tuple)):
        return bool(external) and any(
            isinstance(item, Mapping) and item.get("is_model_input", True) for item in external
        )
    return bool(attrs.get("consumes_external_input", attrs.get("has_external_input", False)))


def _estimate_dag_peak_mem_mb(
    dag: ComputeDAG,
    *,
    include_saved_activations: bool = False,
) -> float | None:
    """Project graph provenance to lifetime constraints and run one native sweep."""
    if isinstance(dag, ComputeDAG):
        require_complete_dag(dag)
    if not dag.nodes and dag.param_bytes <= 0.0 and dag.input_bytes <= 0.0:
        return None
    notes: Mapping[str, Any] = getattr(dag, "notes", {})
    keep_input: bool = include_saved_activations or any(
        isinstance(output, Mapping) and output.get("is_model_input", False)
        for output in (notes.get("model_outputs") or ())
    )
    # A returned intermediate may have internal consumers but must stay live
    # until the whole forward has completed, just like a terminal output.
    returned: set[int] = set(notes.get("output_node_ids") or ())
    rows: list[tuple[int, tuple[int, ...], float, bool, bool]] = []
    for node in dag.nodes:
        attrs: Mapping[str, Any] = getattr(node, "attrs", None) or {}
        release: bool = not keep_input and _consumes_inputs(attrs)
        retained: bool = node.id in returned or (
            include_saved_activations and (node.requires_grad_in or node.requires_grad_param)
        )
        rows.append((node.id, node.parents, max(0.0, node.act_save_bytes), release, retained))
    peak: float
    peak, _ = liveness.peak_live(rows, dag.input_bytes, dag.param_bytes, dag.output_bytes)
    return peak / 1e6


def _estimate_module_peak_mem_mb(
    model: nn.Module,
    example_input: Any,
    gpu_obj: GPU,
    *,
    dtype: str,
    eval_mode: bool,
) -> float | None:
    try:
        dag = dag_from_torch_module(
            model,
            example_input,
            dtype=dtype,
            gpu=gpu_obj,
            input_requires_grad=False,
            eval_mode=eval_mode,
            enable_grad=not eval_mode,
        )
        est_mb = _estimate_dag_peak_mem_mb(dag, include_saved_activations=not eval_mode)
        return est_mb if (est_mb is not None and est_mb > 0.0) else None
    except Exception:
        return None


def _extract_peak_mem_mb(
    analysis: Mapping[str, Any], opt_plan: Mapping[str, Any] | None = None
) -> float | None:
    for k in ("peak_mem_MB", "peak_live_mem_mb", "peak_mem_mb"):
        v = _opt_finite_nonneg(analysis.get(k))
        if v is not None and v > 0.0:
            return v
    if isinstance(opt_plan, Mapping):
        for bp_key in ("blueprint_summary", "fusion_blueprint"):
            bp = opt_plan.get(bp_key)
            if not isinstance(bp, Mapping):
                continue
            for k in ("peak_mem_mb", "peak_live_mem_mb"):
                v = _opt_finite_nonneg(bp.get(k))
                if v is not None and v > 0.0:
                    return v
            ts = bp.get("training_step_summary")
            if isinstance(ts, Mapping):
                for k in ("peak_mem_mb", "peak_live_mem_mb"):
                    sv = _opt_finite_nonneg(ts.get(k))
                    if sv is not None and sv > 0.0:
                        return sv
    return None
