"""Cross-layer invariants for the non-GEMM schedulers."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from proofline.non_gemm_solvers import (
    _stage1_pigeonhole_work_floor,
    solve_attention_schedule,
    solve_fused_reduction_schedule,
    solve_moe_grouped_gemm_schedule,
)

from proofline._native import nongemm
from proofline.config import ConfigError, use_config
from proofline.scheduling.nongemm_policy import POLICIES


def _brute_floor(
    q: int, k: int, br: int, bc: int, split: int, groups: int, processors: int
) -> tuple[int, int]:
    loads: list[int] = []
    for start in range(0, q, br):
        valid: int = max(0, min(start + br, q) - q + k)
        tiles: int = (valid + bc - 1) // bc
        full, extra = divmod(tiles, split)
        loads.extend(full + int(i < extra) for i in range(split))
    mma: int = 0
    scalar: int = 0
    level: int
    for level in set(loads) - {0}:
        waves: int = (sum(n >= level for n in loads) * groups + processors - 1) // processors
        mma = max(mma, waves * level)
        scalar = max(scalar, waves * (level * br * bc + (level - 1) * br))
    return mma, scalar


def test_native_threshold_scan_matches_explicit_causal_tasks() -> None:
    for q, k, br, bc, split, groups, processors in itertools.product(
        (1, 9, 65, 191), (3, 47, 193), (3, 16, 32), (5, 32), (1, 3, 8), (1, 7), (1, 13)
    ):
        case: tuple[int, ...] = (q, k, br, bc, split, groups, processors)
        assert nongemm.causal_floor(*case) == _brute_floor(*case), case
    # Products exceed 64 bits, while the actual tile count stays tiny.
    assert nongemm.causal_floor(1, 63, 16, 16, 2, 2**63, 13) is None
    assert _stage1_pigeonhole_work_floor(1, 63, 16, 16, True, 2, 2**63, 13) == _brute_floor(
        1, 63, 16, 16, 2, 2**63, 13
    )


def test_user_search_axes_and_cache_isolation() -> None:
    attention: dict[str, Any] = dict(
        batch=1, num_q_heads=8, num_kv_heads=2, q_len=1, kv_len=2048, head_dim=64, device="h100"
    )
    experts: dict[str, Any] = dict(
        num_experts=8, total_tokens=33, top_k_experts=2, hidden_dim=512, ffn_dim=1536, device="h100"
    )
    reduction: dict[str, Any] = dict(num_rows=4, hidden_dim=16384, device="h100")
    original: dict[str, Any] = solve_attention_schedule(**attention)
    with use_config(
        {
            "catalogs": {
                "nongemm": {
                    "attention": {
                        "decode_columns": [32],
                        "decode_splits": [1],
                        "warps": [4],
                        "async_stages": [1],
                    },
                    "cheap_experts": {
                        "extends": "moe",
                        "block_m": [32],
                        "block_n": [64],
                        "block_k": [32],
                        "warps": [4],
                        "async_stages": [2],
                    },
                    "narrow": {"extends": "reduction", "threads": [128], "splits": [1]},
                    "customnorm": {"extends": "rmsnorm", "alu_per_element": 13},
                }
            }
        }
    ):
        one: dict[str, Any] = solve_attention_schedule(**attention)
        assert one["n_candidates_evaluated"] == 1
        assert one["best_schedule"]["Bc"] == 32
        assert (
            solve_moe_grouped_gemm_schedule(**experts, policy="cheap_experts")["n_candidates_evaluated"] == 3
        )
        custom: dict[str, Any] = solve_fused_reduction_schedule(
            **reduction, op_kind="customnorm", policy="narrow"
        )
        assert custom["work_summary"]["W_alu_GFLOP"] == round(4 * 16384 * 13 / 1e9, 5)
        assert custom["best_schedule"]["block_threads"] == 128
        with pytest.raises(ValueError, match="expected Reduction"):
            solve_fused_reduction_schedule(**reduction, policy="attention")
    assert solve_attention_schedule(**attention) == original
    assert original["n_candidates_evaluated"] > 1


def test_config_errors_identify_bad_axis_and_family() -> None:
    with use_config({"catalogs": {"nongemm": {"attention": {"decode_splits": [0]}}}}):
        with pytest.raises(ConfigError, match="decode_splits"):
            POLICIES["attention"]
    with use_config({"catalogs": {"nongemm": {"moe": {"weight_cache_fraction": 1.5}}}}):
        with pytest.raises(ConfigError, match="weight_cache_fraction"):
            POLICIES["moe"]


def test_config_defaults_select_device_and_precision() -> None:
    with use_config({"defaults": {"analysis": {"gpu": "h100", "dtype": "fp32"}}}):
        plan: dict[str, Any] = solve_fused_reduction_schedule(num_rows=16, hidden_dim=512)
        assert plan["device"] == "H100"
        assert plan["problem"]["dtype"] == "fp32"
        explicit: dict[str, Any] = solve_fused_reduction_schedule(num_rows=16, hidden_dim=512, dtype="bf16")
        assert explicit["problem"]["dtype"] == "bf16"


def test_custom_device_with_zero_cache_reloads_rows() -> None:
    from proofline import GPU

    gpu: GPU = GPU("Generic", 1e14, 1e12, 1e-6)
    report: dict[str, Any] = solve_fused_reduction_schedule(num_rows=4, hidden_dim=512, device=gpu)
    two_pass: dict[str, Any] = report["regime_comparison"]["looped_two_pass"]
    assert two_pass["second_pass_l2_resident_est"] is False
