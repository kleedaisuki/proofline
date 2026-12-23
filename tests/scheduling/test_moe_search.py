"""Exercise the MoE scheduler through its public, snapshot-aware adapter."""

from typing import Any

from proofline import solve_moe_grouped_gemm_schedule
from proofline.config import use_config


def test_native_moe_trial_accounting_and_stable_order() -> None:
    domain: dict[str, Any] = {
        "extends": "moe",
        "block_m": [16],
        "block_n": [64],
        "block_k": [32, 64],
        "warps": [8, 4],
        "async_stages": [3, 2, 200],
    }
    options: dict[str, Any] = {
        "device": "h100",
        "policy": "paired",
        "num_experts": 4,
        "total_tokens": 33,
        "routing_counts": [17, 0, 16, 0],
        "top_k_experts": 1,
        "hidden_dim": 256,
        "ffn_dim": 512,
        "gated_mlp": True,
    }
    with use_config({"catalogs": {"nongemm": {"paired": domain}}}):
        plan: dict[str, Any] = solve_moe_grouped_gemm_schedule(**options, top_k=1)
        full: dict[str, Any] = solve_moe_grouped_gemm_schedule(**options, top_k=100)
        rejected: dict[str, Any] = solve_moe_grouped_gemm_schedule(
            **options, max_regs_per_thread=1
        )
    assert plan["n_candidates_evaluated"] == 36
    assert plan["rejection_histogram"] == {"smem_cap_exceeded": 12}
    assert plan["n_feasible"] == 24
    assert plan["strategy_comparison"] == full["strategy_comparison"]
    assert len(full["top_candidates"]) == 3
    best: dict[str, Any] = plan["best_schedule"]
    assert plan["top_candidates"] == [best]
    assert (best["num_warps"], best["num_stages"]) == (8, 3)
    assert best["requires_paired_up_gate_layout"]
    assert best["total_tiles"] == 3 * (16 + 4)
    assert plan["strategy_comparison"]["padded_batched_gemm"]["total_tiles"] == 4 * (
        16 + 4
    )
    assert plan["strategy_comparison"]["per_expert_loop"]["kernel_launches"] == 4
    assert rejected["rejection_histogram"] == {"register_cap_exceeded": 36}
    assert rejected["top_candidates"] == []
    assert rejected["best_schedule"] is None


def test_wave_ceiling_keeps_the_last_token_beyond_uint64() -> None:
    count: int = 2**105 + 1
    plan: dict[str, Any] = solve_moe_grouped_gemm_schedule(
        device="h100",
        num_experts=2,
        total_tokens=count,
        routing_counts=[count, 0],
        top_k_experts=1,
        hidden_dim=2048,
        ffn_dim=2048,
        gated_mlp=False,
    )
    best: dict[str, Any] = plan["best_schedule"]
    rows: int = 2**105 // best["BLOCK_M"] + 1
    assert best["total_tiles"] == rows * (4096 // best["BLOCK_N"])
    assert (
        len({c["est_effective_us"] for c in plan["strategy_comparison"].values()}) == 1
    )


def test_zipf_sweep_reuses_policy_without_reusing_token_counts() -> None:
    from decimal import localcontext

    from proofline.scheduling.expert_routing import _build_routing_counts

    with localcontext() as context:
        context.prec = 3
        first, _ = _build_routing_counts(8, 101, 3, None, 1.5)
        second, _ = _build_routing_counts(8, 103, 3, None, 1.5)
        capped, _ = _build_routing_counts(8, 101, 3, None, 1.5e9)
        replay, _ = _build_routing_counts(8, 101, 3, None, 1.5)
    assert first == replay
    assert sum(first) == 303 and sum(second) == 309
    assert capped[:2] == [101, 101] and sum(capped) == 303
