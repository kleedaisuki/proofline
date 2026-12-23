"""One device/recipe snapshot must price both sides of the same captured band."""

from __future__ import annotations

from typing import Any

from proofline import GPU_PRESETS, use_config
from proofline.compiler.fusion.attention_backward import (
    _solve_flash_attention_backward_contracts,
)
from proofline.compiler.fusion.attention_forward import _solve_flash_attention_contracts
from proofline.compiler.fusion.contracts import KernelContract
from proofline.graph.operator_policy import AttentionWork, attention_work
from proofline.hardware.devices import GPU


def test_windowed_asymmetric_gradient_and_forward_rebind_together() -> None:
    device: GPU = GPU_PRESETS["h100"]
    trace: dict[str, Any] = {
        "op_ids": [7],
        "batch": 1,
        "b_heads": 8,
        "h_q": 8,
        "h_kv": 2,
        "h_k": 2,
        "h_v": 4,
        "k_heads_total": 2,
        "v_heads_total": 4,
        "n_q": 64,
        "n_kv": 512,
        "d_qk": 64,
        "d_v": 32,
        "is_causal": True,
        "causal_alignment": "bottom_right",
        "window_size": (31, 4),
        "k_carries_grad": False,
    }
    band: int = 64 * 32

    def solve() -> tuple[float, float]:
        kernels: list[KernelContract]
        kernels, _ = _solve_flash_attention_contracts(
            trace, device, 2.0, "bf16", [], eval_mode=False, max_regs_per_thread=144
        )
        fwd: KernelContract = kernels[0]
        backward, _, work, producers = _solve_flash_attention_backward_contracts(
            fwd, trace, device, 2.0, "bf16", [], max_regs_per_thread=144
        )
        main: dict[str, Any] = next(k for k in backward if k["bwd_role"] == "attn_bwd")
        assert (
            fwd.tile_config["valid_pairs"] == main["tile_config"]["valid_pairs"] == band
        )
        assert fwd.tile_config["gqa_group"] == 1
        assert (fwd.tile_config["gqa_group_k"], fwd.tile_config["gqa_group_v"]) == (
            4,
            2,
        )
        assert not producers["k"] and producers["v"].endswith("_kv_reduce")
        expected: AttentionWork = attention_work(8 * band, 64, 32)
        assert fwd.W_GFLOP == round((expected.tensor + expected.scalar) / 1e9, 4)
        return fwd.W_GFLOP, work[main["kernel_id"]]["w_tc"]

    base: tuple[float, float] = solve()
    dot: dict[str, Any] = {
        "inputs": ["value", "pairs", "qk"],
        "work": "pairs * qk + value",
    }
    with use_config({"catalogs": {"work_models": {"attention_dot": dot}}}):
        scoped: tuple[float, float] = solve()
        # dQ and dV contribute one extra product each; the missing dK contributes none.
        assert scoped[1] == (8 * band) * (2 * 64) + 2 * 32
        assert scoped[0] != base[0]
    assert solve() == base
