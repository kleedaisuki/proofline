"""Round-trip schedule scope, grouped kernels and their graph attachments."""

import math
from typing import Any

from proofline._native import schedule_signatures as signatures
from proofline.graph.ir import OpNode


def node(
    index: int,
    name: str,
    kind: str,
    flops: float,
    parents: tuple[int, ...] = (),
    **metadata: Any,
) -> OpNode:
    return OpNode(
        index,
        name,
        kind,
        flops,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        parents=parents,
        attrs=metadata,
    )


def test_scope_and_order_preserved_after_partial_capture() -> None:
    nodes: list[OpNode] = [
        node(9, "relu", "pointwise", math.nan),
        node(1, "add", "elementwise", 0.0),
        node(2, "matmul", "gemm", 10.0, (1,), m=1, n=3, k=4, out_shape=[1, 3]),
        node(3, "GeLU", "pointwise", 1.0, (2,), out_shape=[1, 3]),
        node(4, "matmul", "gemm", 20.0, (1,), m=1, n=3, k=4, out_shape=[1, 3]),
        node(5, "scatter_add", "pointwise", 1.0, (4,), out_shape=[1, 3]),
        node(6, "matmul", "gemm", 10.0, (1,), m=1, n=3, k=4, out_shape=[1, 3]),
    ]
    ledger, plan = signatures.prepare(nodes, True, 2, 1, 1)
    assert ledger.all == [9, 1, 2, 3, 4, 5, 6]
    assert ledger.required == [2, 3, 4, 5, 6]
    assert ledger.invalid == [9]
    assert [job.instances for job in plan.gemms] == [[4, 6], [2]]
    assert [job.epilogue for job in plan.gemms] == [[], ["GeLU"]]
    assert plan.assignments == [(4, 0), (2, 1), (6, 0)]
    coverage: signatures.Coverage = plan.coverage([True, False])
    assert coverage.work_percent == 75.0
    assert coverage.feasible_instances == 2

    graph_only, empty = signatures.prepare(nodes, False, 2, 1, 1)
    assert graph_only.all == ledger.all
    assert graph_only.required == ledger.required
    assert graph_only.invalid == ledger.invalid
    assert empty.assignments == []


def test_reductions_and_attention_cap_explain_omissions() -> None:
    nodes: list[OpNode] = [
        node(
            1, "layer_norm", "norm", 1.0, in_shapes=[[3, 4, 5]], normalized_shape=[4, 5]
        ),
        node(2, "layer_norm", "norm", 1.0, out_shape=[3, 20], normalized_shape=[20]),
        node(3, "softmax", "reduction", 1.0, is_last_dim=False),
        node(
            4,
            "sdpa",
            "sdpa",
            5.0,
            has_attn_mask=False,
            dropout_p=0.0,
            batch=1,
            h_q=8,
            h_kv=1,
            n_q=8,
            n_kv=8,
            d_qk=64,
            d_v=32,
            is_causal=True,
        ),
    ]
    _, plan = signatures.prepare(nodes, True, 0, 0, 1)
    assert plan.reductions[0].instances == [1, 2]
    assert plan.exclusions == [
        (3, "non_last_dim_or_unknown_softmax_axis"),
        (4, "exceeded_unique_attention_cap"),
    ]
