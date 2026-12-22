"""Public FX adapter: preserve the facts used by planning and executable rewrites."""

from __future__ import annotations

import torch
from torch import fx, nn
from torch.fx.passes.shape_prop import ShapeProp

from proofline._native.region import Effect, Region
from proofline.semantics import capture_fx


class _Reuse(nn.Module):
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        y: torch.Tensor = x + x
        z: torch.Tensor = torch.cat([y, x, y], dim=-1)
        return {"y": y, "z": z, "again": y}


def test_operands_are_occurrences_and_shapes_survive_without_execution() -> None:
    gm: fx.GraphModule = fx.symbolic_trace(_Reuse())
    ShapeProp(gm).propagate(torch.randn(3, 5))
    region: Region = capture_fx(gm)
    x, add, cat, result = region.operations
    assert add.inputs == [x.id, x.id] and add.parents == [x.id]
    assert cat.inputs == [add.id, x.id, add.id] and cat.parents == [add.id, x.id]
    assert add.users == [cat.id, result.id] and add.uses == 4
    assert cat.shape == [3, 15] and cat.dtype == "float32"
    assert result.inputs == region.outputs == [add.id, cat.id, add.id]
    assert add.observable and cat.observable
    assert [op.name for op in region.operations] == [
        node.name for node in gm.graph.nodes
    ]


class _Mutation(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        view: torch.Tensor = x.transpose(-1, -2)
        view.relu_()
        return x.square()


def test_write_through_a_view_is_live_and_versions_the_original() -> None:
    region: Region = capture_fx(fx.symbolic_trace(_Mutation()))
    x, view, write, read, _ = region.operations
    assert x.storage == view.storage == write.storage
    assert write.effect == Effect.WRITE and write.id in region.live()
    assert x.version == 0 and read.input_versions == [1]
    assert x.observable and write.observable


def test_aten_out_alias_and_rng_schema() -> None:
    graph: fx.Graph = fx.Graph()
    x: fx.Node = graph.placeholder("x")
    y: fx.Node = graph.placeholder("y")
    out: fx.Node = graph.placeholder("out")
    noise: fx.Node = graph.call_function(torch.ops.aten.randn_like.default, (x,))
    graph.call_function(torch.ops.aten.add.out, (noise, y), {"out": out})
    graph.output(out)
    region: Region = capture_fx(fx.GraphModule(nn.Module(), graph))
    _, _, dest, randn, write, result = region.operations
    assert randn.effect == Effect.RANDOM
    assert write.effect == Effect.WRITE and write.storage == dest.storage
    assert result.input_versions == [1]


def test_aten_tensor_list_versions_every_destination() -> None:
    graph: fx.Graph = fx.Graph()
    x: fx.Node = graph.placeholder("x")
    y: fx.Node = graph.placeholder("y")
    graph.call_function(torch.ops.aten._foreach_add_.Scalar, ([x, y], 2.0))
    graph.output((x, y))
    region: Region = capture_fx(fx.GraphModule(nn.Module(), graph))
    left, right, write, result = region.operations
    assert write.effect == Effect.WRITE
    assert write.storage not in {left.storage, right.storage}
    assert result.input_versions == [1, 1]


def test_modules_record_runtime_effects_without_calling_hooks() -> None:
    model: nn.Sequential = nn.Sequential(
        nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Dropout()
    )
    gm: fx.GraphModule = fx.symbolic_trace(model)
    _, linear, bn, dropout, _ = capture_fx(gm).operations
    assert (
        not linear.barrier
        and bn.effect == Effect.STATE
        and dropout.effect == Effect.RANDOM
    )
    gm.eval()
    calls: list[int] = []
    gm.get_submodule("0").register_forward_hook(lambda *_: calls.append(1))
    _, hooked, bn, dropout, _ = capture_fx(gm).operations
    assert hooked.barrier and not calls
    assert not bn.barrier and not dropout.barrier
    assert dropout.storage == bn.storage


def test_tied_state_and_distinct_equal_values() -> None:
    root: nn.Module = nn.Module()
    weight: torch.Tensor = torch.ones(8)
    root.register_buffer("left", weight[:4])
    root.register_buffer("right", weight[4:])
    root.register_buffer("other", weight[:4].clone())
    graph: fx.Graph = fx.Graph()
    graph.output(tuple(graph.get_attr(name) for name in ("left", "right", "other")))
    left, right, other, _ = capture_fx(fx.GraphModule(root, graph)).operations
    assert left.storage == right.storage != other.storage
    assert left.shape == [4]


def _opaque(x: torch.Tensor) -> torch.Tensor:
    raise AssertionError("an opaque call must never run during capture")


def test_function_effects_use_actual_call_arguments() -> None:
    graph: fx.Graph = fx.Graph()
    x: fx.Node = graph.placeholder("x")
    dropped: fx.Node = graph.call_function(nn.functional.dropout, (x, 0.1, False))
    changed: fx.Node = graph.call_function(nn.functional.relu, (dropped, True))
    graph.call_function(_opaque, (changed,))
    graph.output(changed)
    region: Region = capture_fx(fx.GraphModule(nn.Module(), graph))
    original, identity, write, opaque, _ = region.operations
    assert identity.effect == Effect.PURE and write.effect == Effect.WRITE
    assert original.storage == identity.storage == write.storage
    assert opaque.effect == Effect.OPAQUE and opaque.id in region.live()
