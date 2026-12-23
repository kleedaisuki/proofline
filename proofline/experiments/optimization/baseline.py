"""Bind a session's reference workload to the model presented by a caller."""

from __future__ import annotations

from typing import Any, Mapping

from torch import nn

from proofline.experiments.bench import build_workload_identity
from proofline.experiments.optimization.buffers import _compute_module_buffer_digest
from proofline.experiments.optimization.identity import _compute_module_code_digest


def verify_baseline(
    baseline: Mapping[str, Any],
    config: Mapping[str, Any],
    model: nn.Module,
    example: Any,
    *,
    measuring: bool,
) -> None:
    """An unmaterialized reference is valid only for a matching analytical probe."""
    identity: Any = baseline.get("workload_identity")
    required: tuple[str, ...] = ("input_shape_digest", "input_layout_digest", "baseline_class")
    if not isinstance(identity, Mapping) or any(
        not isinstance(identity.get(key), str) or not identity[key].strip() for key in required
    ):
        raise ValueError("Persisted session baseline is missing workload_identity authentication")
    actual: Mapping[str, Any] = build_workload_identity(
        model, example, dtype=str(config["dtype"]), eval_mode=bool(config["eval_mode"])
    )
    for key in (*required, "baseline_param_count", "baseline_param_digest"):
        if actual.get(key) != identity.get(key):
            if not measuring:
                raise ValueError(
                    "Supplied baseline_model/example_input for gpu_override prune "
                    f"conflicts with session baseline ({key} mismatch)"
                )
            raise ValueError(
                f"Supplied baseline_model/example_input conflicts with persisted session baseline ({key} mismatch)"
            )
    code: Any = baseline.get("code_digest")
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Persisted session baseline is missing code_digest authentication")
    if _compute_module_code_digest(model) != code:
        raise ValueError(
            "Supplied baseline_model conflicts with persisted session baseline (code_digest mismatch)"
        )
    saved: Any = baseline.get("buffer_digest")
    if saved is not None:
        if _compute_module_buffer_digest(model) != saved:
            raise ValueError(
                "Supplied baseline_model conflicts with persisted session baseline (buffer_digest mismatch)"
            )
    elif not baseline.get("buffer_digest_meta"):
        raise ValueError("Persisted session baseline is missing buffer_digest authentication")
    elif measuring or _compute_module_buffer_digest(model) is not None:
        raise ValueError(
            "Session baseline was initialized with unmaterialized meta buffers/tensors; "
            "recreate the session with a materialized baseline_model before measurement"
        )
