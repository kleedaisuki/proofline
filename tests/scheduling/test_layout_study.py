"""Layout planning from ordered operands, wide extents and actual device policies."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import nn

from proofline import GPU_PRESETS, use_config
from proofline.graph.autodiff_bounds import dag_from_torch_module
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.scheduling.layout_analyzer import analyze_dag_layouts


class CopyPath(nn.Module):
    def __init__(self, source_is_conv: bool, conv_first: bool) -> None:
        super().__init__()
        self.conv = nn.Conv2d(16, 16, 3, padding=1)
        self.source_is_conv = source_is_conv
        self.conv_first = conv_first

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result: torch.Tensor
        other: torch.Tensor
        if self.conv_first:
            result, other = self.conv(x), torch.relu(x)
        else:
            other, result = torch.relu(x), self.conv(x)
        source: torch.Tensor = result if self.source_is_conv else other
        destination: torch.Tensor = other if self.source_is_conv else result
        return destination.copy_(source.transpose(2, 3))


@pytest.mark.parametrize("source_is_conv", [True, False])
@pytest.mark.parametrize("conv_first", [True, False])
def test_ordered_copy_operands_have_distinct_roles(
    source_is_conv: bool, conv_first: bool
) -> None:
    dag: ComputeDAG = dag_from_torch_module(
        CopyPath(source_is_conv, conv_first).eval(),
        (2, 16, 32, 32),
        dtype=torch.float32,
        gpu=GPU_PRESETS["h100"],
    )
    copy: OpNode = next(node for node in dag.nodes if node.name == "copy_")
    result: dict[str, Any] = analyze_dag_layouts(dag, GPU_PRESETS["h100"])
    plan: dict[str, Any] = next(
        p
        for p in result["layout_plans"]
        if p["plan_id"] == "propagate_channels_last_nhwc"
    )
    assert plan["connected_copy_event_ids"] == ([copy.id] if source_is_conv else [])
    assert plan["candidate_copy_saved_mb"] == (
        round(copy.Q_fwd / 1e6, 4) if source_is_conv else 0
    )


def test_symbolic_shapes_keep_identity_and_alignment_residues() -> None:
    huge: int = 1 << 84
    shape: tuple[int, ...] = (2, 16, 32, huge + 1)
    first: OpNode = OpNode(
        huge,
        "contiguous",
        "other",
        0,
        0,
        0,
        1e6,
        0,
        0,
        attrs={
            "in_shapes": [shape],
            "in_strides": [(1, 2, huge + 1, 1)],
            "in_storage_offsets": [huge],
            "in_elem_sizes": [2],
            "out_shape": shape,
            "out_strides": (16 * 32 * (huge + 1), 32 * (huge + 1), huge + 1, 1),
        },
    )
    attention: OpNode = OpNode(
        huge + 1,
        "sdpa",
        "sdpa",
        0,
        0,
        0,
        1e6,
        0,
        0,
        parents=(huge,),
        attrs={"in_shapes": [shape], "layout": "bhsd", "qkv_parent_ids": [huge]},
    )
    dag: ComputeDAG = ComputeDAG("symbolic", [attention, first])
    report: dict[str, Any] = analyze_dag_layouts(dag, GPU_PRESETS["h100"])
    assert report["alignment_issues"][0]["recommended_inner_pad_to"] == huge + 8
    assert report["layout_plans"][-1]["connected_copy_event_ids"] == [huge]
    # The two operands have equal sector residues, but different logical sizes.
    attention.attrs["in_shapes"] = [(2, 16, 32, huge + 33)]
    with use_config(
        {"catalogs": {"layout": {"shared_memory": {"min_operand_bytes": 1000001}}}}
    ):
        filtered: dict[str, Any] = analyze_dag_layouts(dag, GPU_PRESETS["h100"])
    assert not filtered["layout_plans"]
    assert filtered["n_copy_events"] == 1
