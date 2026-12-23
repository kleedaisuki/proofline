"""Real ATen writes through views and out= must publish the affected storage."""

import torch

from proofline.graph.autodiff_bounds import dag_from_torch_module
from proofline.graph.ir import ComputeDAG


class RoutedWrites(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        source: torch.Tensor = x.clone()
        view: torch.Tensor = x.view(-1)
        prior: torch.Tensor = x.sin()
        torch.add(source, 1, out=x)
        fresh: torch.Tensor = view.cos()
        view.add_(1)
        return prior, fresh, view, source.cos()


def test_write_through_different_operand_and_alias() -> None:
    dag: ComputeDAG = dag_from_torch_module(RoutedWrites(), (8, 8))
    assert dag.notes["trace_error"] is None
    clone, prior, add, fresh, update, independent = dag.nodes
    assert add.attrs["write_inputs"] == (1,)
    assert add.parents == (clone.id, prior.id)
    assert fresh.parents == (add.id,)
    assert update.parents == (add.id, fresh.id)
    assert independent.parents == (clone.id,)
    assert dag.notes["mutated_external_node_ids"] == [update.id]
    assert dag.notes["output_node_ids"] == [
        prior.id,
        fresh.id,
        update.id,
        independent.id,
    ]


class BatchedWrites(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y: torch.Tensor = x.clone()
        torch._foreach_add_([x, y], 2.0)
        return x.cos(), y.sin()


def test_write_to_tensor_list_without_tensor_results() -> None:
    dag: ComputeDAG = dag_from_torch_module(BatchedWrites(), (8, 8))
    assert dag.notes["trace_error"] is None
    clone, write, read_x, read_y = dag.nodes
    assert write.attrs["write_inputs"] == (0, 1)
    assert write.parents == (clone.id,)
    assert read_x.parents == read_y.parents == (write.id,)
    assert dag.notes["mutated_external_node_ids"] == [write.id]


class RandomDraw(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.rand_like(x)


def test_seeded_op_keeps_random_effect() -> None:
    dag: ComputeDAG = dag_from_torch_module(RandomDraw(), (8, 8))
    assert dag.notes["trace_error"] is None
    draw, total = dag.nodes
    assert draw.attrs["is_random"]
    assert "is_random" not in total.attrs
