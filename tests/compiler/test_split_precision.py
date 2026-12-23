"""Numerical contracts for FP32 split attention and its output-format merge."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from torch import nn

from proofline import infer_fp_error_bound, plan_fusion_blueprint, use_config
from proofline.compiler.fusion.contracts import KernelContract
from proofline.compiler.fusion.fp_bounds import _attach_contract_fp_bound
from proofline.evidence.ptx.tensorlean import emit_tensorlean_spec


class _Decode(nn.Module):
    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=0.125)


def _decode(sigma: float) -> dict[str, Any]:
    shapes: tuple[tuple[int, ...], ...] = (
        (1, 1, 1, 128),
        (1, 1, 4096, 128),
        (1, 1, 4096, 128),
    )
    with use_config({"defaults": {"verify_ptx": {"input_bound": sigma}}}):
        plan: dict[str, Any] = plan_fusion_blueprint(
            _Decode(), shapes, "rtx5090_measured", dtype="bf16"
        )
    return plan


def test_fp32_partial_and_merge_replay_the_same_score_envelope() -> None:
    sigma: float = 6.0
    plan: dict[str, Any] = _decode(sigma)
    producer, consumer = plan["kernels"]
    partial: dict[str, Any] = producer["fp_error_bound"]
    merged: dict[str, Any] = consumer["fp_error_bound"]
    assert partial["dtype"] == merged["dtype"] == "bf16"
    assert partial["score_scale"] == 0.125
    width: int = partial["reduction_len"]
    direct: dict[str, Any] = infer_fp_error_bound(
        "flash_attention",
        dtype="fp32",
        accum_dtype="fp32",
        reduction_len=width,
        head_dim=128,
        input_bound=sigma,
        approx_exp=partial["approx_exp"],
        score_scale=0.125,
    )
    output: dict[str, Any] = partial["outputs"]["O_part"]
    for key in ("atol", "rtol", "lo", "hi", "max_total_error"):
        assert output[key] == direct[key]
    score: dict[str, Any] = direct["trace"][0]
    assert score["hi"] == 576.0
    unit: float = 2.0**-24
    score_error: float = score["atol"] + score["rtol"] * score["hi"]
    lse: dict[str, Any] = partial["outputs"]["LSE"]
    assert lse["hi"] == pytest.approx(score["hi"] + math.log(width))
    expected: float = score_error + (width + (4 if partial["approx_exp"] else 2)) * unit
    assert lse["atol"] == pytest.approx(expected, rel=1e-14)
    assert lse["atol"] > 128 * unit * score["hi"] + (width + 4) * unit
    assert partial["max_total_error"] == max(
        lse["max_total_error"], output["max_total_error"]
    )
    assert merged["reduction_len"] == partial["split_kv"]
    assert (
        merged["domain_valid"]
        and merged["max_total_error"] >= output["max_total_error"]
    )
    assert merged["lo"] == -sigma and merged["hi"] == sigma

    # Enlarging the input range must give the same machine contract as
    # capturing at that range, including the producer behind the merge.
    widened: str = emit_tensorlean_spec(plan, sigma_range=7.0)
    assert "fp32 accum=fp32" in widened and "bf16 accum=fp32" in widened
    assert widened == emit_tensorlean_spec(_decode(7.0), sigma_range=7.0)


def _contracts(**geometry: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    tile: dict[str, Any] = {"n_q": 2, "n_kv": 15, "split_kv": 3, "d_qk": 16, **geometry}
    producer: KernelContract = KernelContract(
        "K1", "Split", "flash_attention", [], [], [], [], tile_config=tile
    )
    consumer: KernelContract = KernelContract(
        "K2", "LSE Reduce", "triton_fused", [], ["flash_decoding_lse_reduce"], [], []
    )
    _attach_contract_fp_bound(producer, "bf16", "sm80", merge=consumer)
    return producer.fp_error_bound, consumer.fp_error_bound


@pytest.mark.parametrize("scale", [0.0, -0.5, None])
def test_bottom_aligned_short_query_reaches_all_shards(scale: float | None) -> None:
    partial, merge = _contracts(
        is_causal=True,
        causal_alignment="bottom_right",
        # Last row reaches exactly one key in the first shard (index 4).
        window_size=(10, -1),
        scale=scale,
    )
    assert partial["domain_valid"] and merge["domain_valid"]
    assert partial["score_scale"] == (abs(scale) if scale is not None else 0.25)
    assert (
        partial["outputs"]["LSE"]["lo"]
        == -16 * partial["input_bound"] ** 2 * partial["score_scale"]
    )


def test_window_includes_first_key_of_last_shard() -> None:
    partial, merge = _contracts(window_size=(-1, 10))
    assert partial["domain_valid"] and merge["domain_valid"]


@pytest.mark.parametrize(
    "geometry",
    [
        {"is_causal": True},
        {"has_attn_mask": True},
        {"window_size": (-1, 9)},
        {"window_size": (9, -1), "causal_alignment": "bottom_right"},
        {"n_kv": 4},
    ],
)
def test_empty_shard_invalidates_both_stages(geometry: dict[str, Any]) -> None:
    partial, merge = _contracts(**geometry)
    assert partial["status"] == merge["status"] == "unavailable"
    assert "-inf" in partial["domain_issue"] and "-inf" in merge["reason"]
    assert not partial["may_overflow"]
    for output in partial["outputs"].values():
        assert not output["domain_valid"]
        assert output["lo"] is None and output["max_total_error"] is None


def test_overflowed_score_prevents_a_finite_merge_claim() -> None:
    with use_config({"defaults": {"verify_ptx": {"input_bound": 1.0e20}}}):
        partial, merge = _contracts()
    assert partial["status"] == merge["status"] == "unavailable"
    assert partial["may_overflow"] and partial["max_total_error"] is None
    assert partial["domain_issue"] in merge["reason"]
