"""One spatial snapshot must serve trials, forward contracts and adjoints."""

from __future__ import annotations

from typing import Any

from proofline._native.spatial import SpatialModel
from proofline.compiler.fusion.spatial import (
    BackwardTile,
    _solve_2d_sram_tile,
    _solve_2d_sram_tile_backward,
    spatial_model,
)
from proofline.graph.ir import OpNode
from proofline.hardware.devices import GPU, GPU_PRESETS


def test_trial_and_replay_share_one_immutable_stencil_model() -> None:
    device: GPU = GPU_PRESETS["h100"]
    attrs: dict[str, Any] = {
        "in_shapes": ((1, 16, 128, 128),),
        "out_shape": (1, 16, 128, 128),
        "param_root_ids": (7,),
        "kh": 3,
        "kw": 3,
    }
    nodes: list[OpNode] = [
        OpNode(i, "conv", "conv", 64, 32, 0, 0, 0, 0, parents=(i - 1,), attrs=attrs)
        for i in [3, 4]
    ]
    roles: dict[int, tuple[str, int]] = {n.id: ("spatial_stencil", 1) for n in nodes}
    model: SpatialModel = spatial_model(nodes, roles, device, 2, 128)
    assert model.forward([4])[0]["halo_radius"] == 1
    # In-place edits after partitioning must not silently change either contract.
    attrs["kh"] = 7
    fwd: dict[str, Any] = _solve_2d_sram_tile(nodes, roles, device, 2, 128, model=model)
    assert fwd["halo_radius"] == 2
    assert fwd["rolled_loop_steps"] == 2
    assert fwd["req_in_h"] == fwd["tile_h"] + 4
    bwd: BackwardTile = _solve_2d_sram_tile_backward(
        nodes, roles, device, 2, fwd, max_regs_per_thread=128, model=model
    )
    assert bwd["req_in_h"] == bwd["tile_h"] + 4
    assert bwd["w_bwd_dx_eff"] > 64
    updated: dict[str, Any] = _solve_2d_sram_tile(nodes, roles, device, 2, 128)
    assert updated["halo_radius"] == 6
