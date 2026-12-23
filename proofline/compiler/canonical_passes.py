"""Bind the active costing policy and restore public records after native planning."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

from proofline._native import canonical as native
from proofline._native import recipes, silicon
from proofline.compiler.rewrite_policy import RewritePolicy
from proofline.config import current_config, settings
from proofline.graph.ir import OpNode
from proofline.graph.operator_policy import attention_accounting
from proofline.graph.output_mapping import remap_outputs
from proofline.hardware.devices import GPU
from proofline.hardware.microarch import _compile_policy
from proofline.semantics import Region


@dataclass(frozen=True, slots=True)
class CanonicalModel:
    hardware: silicon.Policy
    attention: recipes.AttentionAccounting
    element_bytes: int
    fast_bytes: float
    gradient_ratio: float
    already_fused: bool
    eval_mode: bool


class Label(NamedTuple):
    name: str
    kind: str
    attrs: dict[str, Any]


class Projection(NamedTuple):
    stages: list[OpNode]
    stats: dict[str, int | float]
    source_to_stage: dict[int, int]
    stage_of: dict[int, int]
    input_bytes: float
    parameter_bytes: float

    def notes(self, original: dict[str, Any]) -> dict[str, Any]:
        return {
            **remap_outputs(original, self.source_to_stage),
            "is_canonical": True,
            "is_stage_fused": True,
            "stage_by_raw_id": self.stage_of,
            "raw_nodes": len(self.stage_of),
            "fused_stages": len(self.stages),
        }


def canonical_nodes(
    nodes: list[OpNode],
    device: GPU,
    b_elem: int,
    policy: RewritePolicy,
    *,
    region: Region,
    eval_mode: bool = False,
    already_fused: bool = False,
    inputs: Mapping[int, int] | None = None,
    parameters: Mapping[int, int] | None = None,
) -> Projection:
    """One native request owns graph rewrites, cost projection and stage formation."""
    model: CanonicalModel = CanonicalModel(
        current_config().memoize(_compile_policy),
        attention_accounting(),
        b_elem,
        max(device.sram_bytes, device.sm_sram_bytes),
        settings("graph")["sdpa_backward_ratio"],
        already_fused,
        eval_mode,
    )
    return Projection(*native.project(region, nodes, policy, model, inputs, parameters, Label, OpNode))
