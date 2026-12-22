"""Operand roles, side tensors, and GQA provenance survive graph import."""

from __future__ import annotations

from typing import Any

from proofline._native import primals
from proofline.compiler.fusion.adjoints import (
    _op_is_recomputable,
    _op_required_operand_indices,
)
from proofline.graph.ir import OpNode


def test_scalar_direction_and_buffer_identity() -> None:
    op: OpNode = OpNode(0, "div", "pointwise", 64, 64, 0, 0, 0, 0)
    op.attrs = {"input_parents": (None,), "pos_scalar_idx": 1}
    kwargs: dict[str, Any] = {"need_dx": True, "need_dw": False}
    assert _op_required_operand_indices(op, **kwargs)["save_operand_indices"] == set()
    op.attrs["pos_scalar_idx"] = 0
    assert _op_required_operand_indices(op, **kwargs)["save_operand_indices"] == {0}
    op.name = "where"
    op.attrs["operand_is_buffer"] = (True,)
    assert _op_required_operand_indices(op, **kwargs)["buffer_primal_indices"] == {0}


def test_batch_norm_replay_and_mask() -> None:
    op: OpNode = OpNode(17, "native_batch_norm", "norm", 64, 64, 0, 0, 0, 0)
    op.attrs = {
        "out_shape": (2, 8, 2, 2),
        "input_parents": (None,),
        "bn_training": True,
    }
    assert not _op_is_recomputable(op)
    req: dict[str, Any] = _op_required_operand_indices(op, need_dx=True, need_dw=False)
    assert req["extra_mandatory_saves"][0][:3] == ("t17_bn_stats", (8,), 64)
    op.attrs["bn_training"] = False
    assert _op_is_recomputable(op)
    assert not _op_required_operand_indices(op, need_dx=True, need_dw=False)[
        "save_operand_indices"
    ]
    op.name = "native_dropout"
    op.attrs["dropout_p"] = 0.2
    req = _op_required_operand_indices(op, need_dx=True, need_dw=False)
    assert req["extra_mandatory_saves"][0][:3] == ("t17_mask", (2, 8, 2, 2), 64)


def test_native_attention_saved_output_ignores_expansion_sink() -> None:
    anchor: OpNode = OpNode(7, "sdpa", "sdpa", 64, 64, 0, 0, 0, 0)
    clone: OpNode = OpNode(8, "clone", "pointwise", 0, 0, 0, 0, 0, 0, parents=(7,))
    clone.attrs = {
        "gqa_expand_clone": {"h_kv": 2, "gqa_group": 4},
        "out_shape": (1, 2, 4, 32),
    }
    meta: dict[str, Any] = {
        "anchor_id": 7,
        "n_q": 8,
        "n_kv": 4,
        "b_heads": 8,
        "d_v": 32,
    }
    plan: primals.PrimalPlan = primals.collect(
        [(op, 0, False, False, True, False, False, []) for op in [anchor, clone]],
        [("K1", "flash_attention", 64, [7, 8], [7], "dX", "", "prep", meta, False)],
        2,
        1e12,
        5e12,
    )
    lse, output = plan.candidates
    assert lse.bytes == 8 * 8 * 4
    assert output.tensor_id == "t7"
    assert output.shape == [1, 8, 8, 32]
    assert output.consumer_bwd_kernels == ["prep", "dX"]
