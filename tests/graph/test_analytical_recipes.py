"""One configuration drives aggregate, per-stage and traced attention charges."""

from __future__ import annotations

from typing import Any

import pytest

from proofline.config import use_config
from proofline.graph.analytical import dag_from_op, operator_variables
from proofline.graph.ir import ComputeDAG
from proofline.graph.operator_policy import AttentionWork, attention_work


def test_repeated_operator_keeps_template_scope_and_explicit_boundary() -> None:
    config: dict[str, Any] = {
        "parameters": {"repeats": 1, "tokens": 7},
        "let": {"output_bytes": 0, "work": "tokens * 2"},
        "stages": [
            {
                "kind": "rescale",
                "label": "pass_${i}_n${tokens}",
                "repeat": "repeats",
                "W_fwd": "work + i",
                "Q_fwd": "tokens * element_bytes",
                "Q_hk_fwd": "Q_fwd + W_fwd",
                "Q_hk_bwd": "2*Q_hk_fwd",
                "W_bwd_dx": "i * W_fwd",
            }
        ],
    }
    with use_config({"catalogs": {"graph_ops": {"custom": config}}}):
        single: ComputeDAG = dag_from_op("custom")
        pair: ComputeDAG = dag_from_op("custom", repeats=2, tokens=11, dtype="bf16")
        facts: dict[str, float] = operator_variables(
            "custom", tokens=11, element_bytes=2
        )
        with pytest.raises(ValueError, match="rescale.repeat"):
            dag_from_op("custom", repeats=1.5)
        with pytest.raises(ValueError, match="unknown parameter"):
            dag_from_op("custom", unknown=1)
    assert single.input_bytes == 0
    assert single.nodes[0].name == "pass_0_n7"
    assert pair.nodes[1].name == "pass_1_n11"
    assert pair.nodes[0].W_fwd == facts["work"] == 22
    assert pair.nodes[0].tau_bwd == 0
    assert pair.nodes[1].W_bwd_dx == 23
    assert pair.nodes[1].Q_hk_bwd == 2 * (22 + 23)
    assert pair.nodes[1].tau_bwd == 1


def test_attention_rebinds_by_name_and_charges_enabled_terms_only() -> None:
    config: dict[str, Any] = {
        "attention_dot": {
            "inputs": ["value", "qk", "pairs"],
            "work": "pairs * qk + value",
        },
        "attention_softcap": {"work": "-1"},
    }
    original: AttentionWork = attention_work(4, 8, 16)
    with use_config({"catalogs": {"work_models": config}}):
        candidate: AttentionWork = attention_work(4, 8, 16)
        with pytest.raises(ValueError, match="attention_softcap.*invalid FLOPs"):
            attention_work(4, 8, 16, softcap=True)
    assert candidate.tensor == 4 * 8 + 16
    assert candidate.scalar == original.scalar
    assert attention_work(4, 8, 16) == original


def test_local_costs_shadow_same_named_parameters_only_inside_a_stage() -> None:
    config: dict[str, Any] = {
        "parameters": {"W_fwd": 3},
        "notes": ["W_fwd"],
        "stages": [
            {
                "kind": "scaled",
                "W_fwd": "W_fwd * 2",
                "Q_fwd": "W_fwd * 4",
                "W_bwd_dx": "W_fwd",
            }
        ],
    }
    with use_config({"catalogs": {"graph_ops": {"custom": config}}}):
        dag: ComputeDAG = dag_from_op("custom")
    assert dag.notes["W_fwd"] == 3
    assert dag.nodes[0].W_fwd == dag.nodes[0].W_bwd_dx == 6
    assert dag.nodes[0].Q_fwd == dag.input_bytes == 24
