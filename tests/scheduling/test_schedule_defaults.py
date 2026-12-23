"""One scheduling request interpreted through Python, CLI and MCP."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from proofline import (
    prove_schedule_z3,
    solve_attention_schedule,
    solve_fused_reduction_schedule,
    solve_gemm_schedule,
    solve_moe_grouped_gemm_schedule,
    use_config,
)
from proofline.cli import main
from proofline.commands.mcp.schedule import invoke

Report = dict[str, Any]


def test_scoped_schedule_requests(capsys: pytest.CaptureFixture[str]) -> None:
    config: Report = {
        "defaults": {
            "analysis": {"gpu": "v100", "dtype": "bf16"},
            "schedule": {
                "gpu": "h100",
                "dtype": "fp16",
                "top_k": 1,
                "max_regs": 156,
                "batch": 2,
                "causal": False,
                "gated_mlp": False,
                "heads": 8,
                "kv_heads": 2,
                "q_len": 2,
                "kv_len": 48,
                "head_dim": 80,
                "v_head_dim": 32,
                "mla_rank": 64,
                "mla_rope_dim": 32,
                "paged_kv_block": 8,
                "weight_dtype": "int8",
                "kv_dtype": "fp8",
                "ffn": 128,
                "hidden": 128,
                "op": "softmax",
                "rows": 8,
                "m": 36,
                "n": 256,
                "k": 64,
                "experts": 4,
                "tokens": 4,
                "top_k_experts": 2,
                "skew": 1.5,
                "gemm_policy": "pair",
            },
        },
        "catalogs": {
            "schedules": {
                "pair": {
                    "extends": "gemm",
                    "tiles": [[16, 32], [32, 32]],
                    "modes": ["data_parallel"],
                    "warps": [4],
                    "async_stages": [1],
                    "block_k": [16],
                }
            }
        },
    }
    solves: dict[str, Callable[[], Report]] = {
        "gemm": solve_gemm_schedule,
        "attention": solve_attention_schedule,
        "moe": solve_moe_grouped_gemm_schedule,
        "reduction": solve_fused_reduction_schedule,
    }
    reports: dict[str, Report] = {}
    with use_config(config):
        for family, solve in solves.items():
            direct: Report = solve()
            reports[family] = direct
            main(["schedule", family, "--json"])
            cli: Report = json.loads(capsys.readouterr().out)
            mcp: Report = invoke({"family": family})
            assert cli == json.loads(json.dumps(direct)) == json.loads(json.dumps(mcp))
            assert direct["device"] == "H100"
            assert direct["problem"]["dtype"] == "fp16"
            assert len(direct["top_candidates"]) == 1
        assert reports["gemm"]["n_candidates_evaluated"] == 2
        assert reports["gemm"]["problem"] == {
            "batch": 2,
            "M": 36,
            "N": 256,
            "K": 64,
            "dtype": "fp16",
        }
        assert reports["moe"]["problem"]["weight_dtype"] == "int8"
        assert reports["moe"]["problem"]["gated_mlp"] is False
        assert reports["moe"]["problem"]["skew_factor"] == 1.5
        assert reports["reduction"]["op_kind"] == "softmax"
        assert reports["attention"]["problem"]["head_dim"] == 96
        assert reports["attention"]["problem"]["mla_rope_dim"] == 32
        assert reports["attention"]["problem"]["causal"] is False
        assert reports["attention"]["problem"]["kv_dtype"] == "fp8"

        # Explicit None resets optional dimensions to the operation contract,
        # not to the named experiment's MLA or paged-KV representation.
        explicit: Report = solve_attention_schedule(
            num_kv_heads=None,
            v_head_dim=None,
            mla_kv_lora_rank=None,
            kv_dtype=None,
            paged_kv_block_size=None,
            causal=True,
            top_k=3,
            dtype="bf16",
            device="a100",
        )
        expected: Report = explicit["problem"]
        assert expected["num_kv_heads"] == 8 and expected["v_head_dim"] == 80
        assert expected["head_dim"] == 80 and expected["kv_dtype"] == "bf16"
        assert expected["causal"] is True and expected["paged_kv_block_size"] is None
        assert len(explicit["top_candidates"]) == 3
        assert (
            solve_gemm_schedule(m=64, batch=3, policy="gemm", top_k=2)["n_candidates_evaluated"] > 2
        )
        with use_config({"defaults": {"schedule": {"max_regs": 1}}}):
            assert solve_gemm_schedule()["n_feasible"] == 0
            assert prove_schedule_z3()["status"] == "EMPTY_SEARCH_SPACE"
            assert solve_gemm_schedule(max_regs_per_thread=156)["n_feasible"] == 2
        assert solve_gemm_schedule() == reports["gemm"]


def test_latency_certificate_admission_policy() -> None:
    with use_config(
        {
            "defaults": {"schedule": {"gpu": "h100", "m": 16, "n": 16, "k": 16}},
            "catalogs": {
                "schedules": {
                    "gemm": {
                        "tiles": [[16, 16]],
                        "modes": ["data_parallel"],
                        "block_k": [16],
                        "warps": [4],
                        "async_stages": [1],
                        "proof_min_occupancy_pct": 100,
                    }
                }
            },
        }
    ):
        assert solve_gemm_schedule()["best_schedule"]["occupancy_pct"] < 100
        assert prove_schedule_z3()["status"] == "UNSAT"
        assert prove_schedule_z3(min_occupancy_pct=0)["status"] == "SAT"
