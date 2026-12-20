"""Zero-GPU & live-FX tests for Proofline v2.2.0 Algorithmic Discovery & Multi-Level HBL I/O (`proofline/alg_discover.py`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import proofline
from proofline.alg_discover import (
    EGRAPH_PRESETS,
    TensorEGraph,
    analyze_semiring_and_recurrence,
    check_algebraic_stability,
    discover_egraph_rewrites,
    discover_fx_rewrites,
    format_discover_report,
    solve_einsum_and_hbl_io,
    solve_hbl_io_bound,
)
from proofline.kernel_forge import synthesize_kernel_scaffold
from proofline.mcp_server import handle_mcp_message
from proofline.subcommands import KNOWN_SUBCOMMANDS

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_egraph_saturation_stability_gate_and_schwartz_zippel() -> None:
    # 1. All presets run cleanly, produce finite JSON, and pass Schwartz-Zippel witnesses
    results = {}
    for preset in EGRAPH_PRESETS:
        rep = discover_egraph_rewrites(preset, "h100", dtype="bf16", verify_numeric=True)
        json.dumps(rep, allow_nan=False)
        assert rep["kind"] == "egraph_algebraic_discovery"
        assert rep["numerical_equivalence_witness"]["verified"] is True, f"{preset} witness failed"
        assert rep["discovered"]["stability"]["stable"] is True
        results[preset] = rep

    # 2. High-leverage wins: MLA weight absorption, LoRA merge, Norm gamma absorption, Kronecker, Woodbury
    assert results["mla_decode"]["flop_reduction_x"] > 50.0 and results["mla_decode"]["hbm_reduction_x"] > 5.0
    assert results["mla_output"]["flop_reduction_x"] > 50.0 and results["mla_output"]["speedup_x"] > 3.0
    assert results["lora_linear"]["rewrite_improved"] is True and results["lora_linear"]["speedup_x"] > 1.1
    assert "RMSNormUnit" in results["norm_linear_chain"]["discovered"]["expression"]
    assert "LayerNormUnit" in results["layernorm_linear"]["discovered"]["expression"]
    assert results["kronecker_layer"]["flop_reduction_x"] >= 16.0 and results["kronecker_layer"]["hbm_reduction_x"] > 100.0
    assert results["woodbury_solve"]["flop_reduction_x"] > 100.0 and results["woodbury_solve"]["speedup_x"] > 5.0

    # 3. Condition-number & FP16/BF16 stability rejections (Popper/Feynman anti-self-deception)
    wino_rej = {c["op"]: c["reason"] for c in results["conv_winograd_stability"]["rejected_candidates"]}
    assert wino_rej.get("conv2d_winograd_f4x4") == "REJECTED_NUMERICAL_INSTABILITY"
    assert results["conv_winograd_stability"]["flop_reduction_x"] > 2.0  # F(2x2, 3x3) still wins!

    var_rej = {c["op"]: c["reason"] for c in results["variance_stability"]["rejected_candidates"]}
    assert var_rej.get("variance_one_pass") == "REJECTED_NUMERICAL_INSTABILITY"
    assert "welford" in results["variance_stability"]["discovered"]["expression"].lower()
    assert results["variance_stability"]["numerical_equivalence_witness"]["one_pass_bf16_rel_err"] > 1.0

    strass_rej = {c["op"]: c["reason"] for c in results["strassen_check"]["rejected_candidates"]}
    assert strass_rej.get("strassen_matmul") == "REJECTED_NUMERICAL_INSTABILITY"

    # In FP32, Strassen passes stability but is rejected as hardware slower on H100 below crossover
    rep_strass_fp32 = discover_egraph_rewrites("strassen_check", "h100", dtype="fp32", hidden_dim=1024)
    assert any(c["op"] == "strassen_matmul" and c["reason"] == "REJECTED_HARDWARE_SLOWER" for c in rep_strass_fp32["rejected_candidates"])

    # Stability gate rejects ill-conditioned Woodbury
    bad_wb = check_algebraic_stability("woodbury_solve", "bf16", condition_number=1e5, fp32_accum=True)
    assert bad_wb["stable"] is False

    assert "Proofline Discover [E-Graph]" in format_discover_report(results["mla_decode"])


def test_hbl_multilevel_red_blue_pebble_and_einsum_contraction() -> None:
    # 1. Classical GEMM: alpha = 3/2, symmetric dual tile exponents (1/2, 1/2, 1/2), SMEM Q > compulsory
    r_gemm = solve_einsum_and_hbl_io("mk,kn->mn", {"m": 4096, "n": 4096, "k": 4096}, "h100", dtype="bf16", verify_z3=True)
    h_g = r_gemm["hbl_multilevel_bound"]
    assert h_g["asymptotic_hbl_exponent_alpha"] == "3/2"
    assert h_g["asymptotic_dual_tile_exponents"] == {"m": "1/2", "k": "1/2", "n": "1/2"}
    assert h_g["memory_levels"]["smem_sm"]["io_amplification_vs_compulsory_x"] > 3.0
    if h_g["z3_certificate"]["requested"] and "note" not in h_g["z3_certificate"]:
        assert h_g["z3_certificate"]["verified"] is True

    # 2. Skinny GEMM (K=16): dimension-capped Shearer LP drops SMEM I/O to compulsory & symmetrizes (m, n)
    r_skinny = solve_hbl_io_bound("mk,kn->mn", {"m": 4096, "n": 4096, "k": 16}, "h100", dtype="bf16")
    sm_sk = r_skinny["memory_levels"]["smem_sm"]
    assert sm_sk["io_amplification_vs_compulsory_x"] == 1.0
    assert sm_sk["optimal_tile_sizes"]["k"] == 16
    assert sm_sk["optimal_tile_sizes"]["m"] == sm_sk["optimal_tile_sizes"]["n"]

    # 3. 4D MTTKRP: exact rational alpha = 5/3 and non-trivial dual (1/3, 1/3, 1/3, 2/3)
    r_mt = solve_einsum_and_hbl_io("ijk,jr,kr->ir", {"i": 256, "j": 256, "k": 256, "r": 64}, "h100", dtype="bf16", verify_z3=True)
    h_mt = r_mt["hbl_multilevel_bound"]
    assert h_mt["asymptotic_hbl_exponent_alpha"] == "5/3"
    assert h_mt["asymptotic_dual_tile_exponents"] == {"i": "1/3", "j": "1/3", "k": "1/3", "r": "2/3"}
    assert r_mt["cross_op_fusion_hbm_headroom_x"] >= 1.4

    # 4. FlashAttention from first principles via atomic_dims=("d",): alpha = 2, dual q=1, k=1, b=0; exceeds compulsory on long seq
    r_fa = solve_hbl_io_bound(
        "bqd,bkd,bkd->bqd",
        {"b": 8, "q": 16384, "k": 16384, "d": 128},
        "h100",
        dtype="bf16",
        atomic_dims=("d",),
    )
    assert r_fa["asymptotic_hbl_exponent_alpha"] == "2"
    assert r_fa["asymptotic_dual_tile_exponents"] == {"b": "0", "q": "1", "k": "1"}
    assert r_fa["memory_levels"]["smem_sm"]["io_amplification_vs_compulsory_x"] > 1.5
    assert r_fa["forge_tile_hint"]["smem_tiles"]["d"] == 128

    # 5. MLA Einsum contraction tree beats naive left-to-right by >100x and hands off cleanly to `kernel_forge`
    r_mla = solve_einsum_and_hbl_io("td,dh,sc,ch->ts", {"t": 16, "d": 4096, "h": 4096, "s": 4096, "c": 512}, "h100", dtype="bf16")
    assert r_mla["speedup_vs_lr_x"] > 100.0
    sc = synthesize_kernel_scaffold("gemm", "h100", hbl_tile_hint=r_mla["forge_tile_hint"])
    assert sc["hbl_tile_hint"]["hbl_alpha"] == r_mla["forge_tile_hint"]["hbl_alpha"]
    assert "Proofline Discover [Einsum + HBL I/O]" in format_discover_report(r_mla)

    # 3. Regression: private & repeated einsum indices charged explicitly (never dropped for free)
    r_priv = solve_einsum_and_hbl_io("ij,jk,kl->l", {"i": 100, "j": 10, "k": 10, "l": 10}, "h100", dtype="bf16")
    assert r_priv["hardware_optimal_tree"]["total_flops"] >= 1400.0
    assert r_priv["hardware_optimal_tree"]["total_flops"] < r_priv["left_to_right_baseline"]["total_flops"]
    r_diag = solve_einsum_and_hbl_io("ii,ij,jk->k", {"i": 32, "j": 16, "k": 8}, "h100", dtype="bf16")
    assert r_diag["hardware_optimal_tree"]["total_flops"] >= 32.0

    # 4. Regression: per-tensor atomic_dims + all-atomic format_discover_report safety
    r_fa_het = solve_hbl_io_bound("bqd,bkd,bkv->bqv", {"b": 4, "q": 4096, "k": 4096, "d": 128, "v": 64}, "h100", dtype="bf16", atomic_dims=("d",))
    assert r_fa_het["memory_levels"]["smem_sm"]["strong_duality_verified"] is True
    r_all_atom = solve_einsum_and_hbl_io("mk,kn->mn", {"m": 64, "k": 64, "n": 64}, "h100", atomic_dims=("m", "k", "n"))
    assert "Proofline Discover [Einsum + HBL I/O]" in format_discover_report(r_all_atom)

    # Validation guards
    with pytest.raises(ValueError):
        solve_hbl_io_bound("mk,kn", {"m": 4, "k": 4, "n": 4}, "h100")
    with pytest.raises(ValueError):
        solve_hbl_io_bound("mk,kn->mn", {"m": True, "k": 4, "n": 4}, "h100")  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        TensorEGraph().find(-1)


def test_semiring_associativity_chunkwise_ssd_and_nonlinear_falsification() -> None:
    # 1. Associative Mamba-2/SSD recurrence derives Chunkwise Dual & AST-valid Triton scaffold
    r_ssd = analyze_semiring_and_recurrence("mamba2", "h100", seq_len=4096, hidden_dim=2048, state_dim=64)
    assert r_ssd["associative"] is True and r_ssd["associativity_witness_err"] < 1e-12
    assert r_ssd["depth_reduction_blelloch_x"] > 100.0
    assert r_ssd["optimal_chunk_size"] in (16, 32, 64, 128, 256, 512)
    assert r_ssd["speedup_vs_sequential_eager_x"] > 100.0
    assert r_ssd["scaffold_ast_valid"] is True and "proofline_chunk_state_scan_kernel" in str(r_ssd["code"])
    assert "Proofline Discover [Semiring]" in format_discover_report(r_ssd)

    # 2. Regression: small seq_len < 16 and non-divisible seq_len work cleanly (no empty chunk_cands crash)
    r_small = analyze_semiring_and_recurrence("mamba2", "h100", seq_len=8, hidden_dim=64, state_dim=16)
    assert r_small["associative"] is True and r_small["optimal_chunk_size"] <= 8
    r_nondiv = analyze_semiring_and_recurrence("mamba2", "h100", seq_len=1000, hidden_dim=64, state_dim=16)
    assert r_nondiv["scaffold_ast_valid"] is True and "pad = (chunk - (seq_t % chunk)) % chunk" in str(r_nondiv["code"])

    # 3. Nonlinear recurrence is honestly FALSIFIED (cannot claim exact O(log T) parallel scan)
    r_nl = analyze_semiring_and_recurrence("nonlinear_recurrence", "h100", seq_len=16, hidden_dim=512)
    assert r_nl["associative"] is False and r_nl["exact_parallel_scan_possible"] is False
    assert r_nl["falsification_witness"]["discrepancy"] > 1e-3

    # 3. Online monoids (Softmax + Chan-Golub-LeVeque Welford LayerNorm) pass exact associativity witness
    for opk in ("softmax", "attention", "layernorm", "welford_variance", "logsumexp"):
        rm = analyze_semiring_and_recurrence("online_monoid", "h100", op_kind=opk)
        assert rm["associative"] is True and rm["associativity_witness_err"] < 1e-12
        assert rm["online_hbm_passes"] == 1


def test_discover_fx_live_lowering_cli_mcp_and_zero_numpy(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn

    torch.manual_seed(123)

    # 1. Live FX MLA Weight Absorption
    class _MLA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wq = nn.Linear(128, 128)
            self.wk = nn.Linear(16, 128, bias=False)

        def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            return torch.matmul(self.wq(x), self.wk(c).transpose(-1, -2))

    _, rep_mla = discover_fx_rewrites(_MLA(), (torch.randn(1, 4, 128), torch.randn(1, 256, 16)), "h100")
    assert rep_mla["counts"]["mla_weight_absorptions"] == 1
    assert rep_mla["flop_reduction_x"] > 20.0
    assert rep_mla["numerical_parity"]["passed"] is True

    # 2. Live FX chained LoRA merge + LayerNorm affine absorption
    class _LoRALN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(64)
            self.base = nn.Linear(64, 64)
            self.lora_a = nn.Linear(64, 8)
            self.lora_b = nn.Linear(8, 64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ln(x)
            return self.base(h) + self.lora_b(self.lora_a(h))

    _, rep_lora = discover_fx_rewrites(_LoRALN(), torch.randn(2, 16, 64), "h100")
    assert rep_lora["counts"]["lora_or_distributive_merges"] == 1
    assert rep_lora["counts"]["norm_affine_absorptions"] == 1
    assert rep_lora["numerical_parity"]["passed"] is True
    assert "Proofline Discover [FX Lowering]" in format_discover_report(rep_lora)

    # 2b. Regression: LayerNorm with weight=None, layernorm_linear beta@W in e-graph, and MCP action="fx" on quickstart model
    class _LNNoWeight(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(32)
            self.ln.weight = None
            self.fc = nn.Linear(32, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.ln(x))

    _, rep_nw = discover_fx_rewrites(_LNNoWeight(), torch.randn(2, 8, 32), "h100")
    assert rep_nw["counts"]["norm_affine_absorptions"] == 1 and rep_nw["numerical_parity"]["passed"] is True

    rep_ln_eg = discover_egraph_rewrites("layernorm_linear", "h100", dtype="bf16", verify_numeric=True)
    assert "beta @ W" in rep_ln_eg["discovered"]["expression"]
    assert rep_ln_eg["numerical_equivalence_witness"]["witness"] == "layernorm_gamma_beta_absorption(3x6x4)"

    qs_target = f"{REPO_ROOT / 'examples' / 'quickstart_models.py'}:transformer_block"
    r_mcp_fx = handle_mcp_message(
        {
            "jsonrpc": "2.0", "id": 205, "method": "tools/call",
            "params": {"name": "proofline_discover", "arguments": {"action": "fx", "target": qs_target, "input_shape": "1,16,512", "gpu": "h100"}},
        }
    )
    assert r_mcp_fx["result"].get("isError") is not True, f"MCP discover fx failed: {r_mcp_fx}"
    r_bad_semi = handle_mcp_message(
        {
            "jsonrpc": "2.0", "id": 206, "method": "tools/call",
            "params": {"name": "proofline_discover", "arguments": {"action": "fx", "target": qs_target, "input_shape": ";", "gpu": "h100"}},
        }
    )
    assert r_bad_semi["result"].get("isError") is True

    # 3. CLI subcommands + MCP tool + strict schema rejection
    assert "discover" in KNOWN_SUBCOMMANDS and hasattr(proofline, "solve_einsum_and_hbl_io")

    out_ssd = tmp_path / "ssd_chunk.py"
    p_cli = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "discover", "semiring", "mamba2", "--gpu", "h100", "--seq-len", "1024", "--out", str(out_ssd), "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(p_cli.stdout)["associative"] is True and out_ssd.is_file()

    p_ein = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "discover", "einsum", "ijk,jr,kr->ir", "--dims", "i=64,j=64,k=64,r=16", "--gpu", "h100", "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(p_ein.stdout)["hbl_multilevel_bound"]["asymptotic_hbl_exponent_alpha"] == "5/3"

    # MCP calls across egraph / einsum / semiring + unknown-key rejection
    list_r = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    tools = {t["name"] for t in list_r["result"]["tools"]}
    assert len(tools) == 17 and "proofline_discover" in tools

    for req_id, args in (
        (201, {"action": "egraph", "preset": "mla_decode", "gpu": "h100"}),
        (202, {"action": "einsum", "equation": "mk,kn->mn", "dim_sizes": {"m": 512, "n": 512, "k": 512}, "gpu": "h100"}),
        (203, {"action": "semiring", "kind": "mamba2", "gpu": "h100", "seq_len": 1024}),
    ):
        resp = handle_mcp_message({"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": "proofline_discover", "arguments": args}})
        assert resp["result"].get("isError") is not True, f"MCP discover {req_id} failed: {resp}"

    bad = handle_mcp_message({"jsonrpc": "2.0", "id": 204, "method": "tools/call", "params": {"name": "proofline_discover", "arguments": {"action": "egraph", "preset": "mla_decode", "equation": "mk,kn->mn"}}})
    assert "error" in bad or bad["result"].get("isError") is True

    # Zero-NumPy core import + execution
    subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-c",
            "import sys; sys.modules['numpy']=None; import proofline; "
            "r=proofline.solve_hbl_io_bound('ijk,jr,kr->ir', {'i':64,'j':64,'k':64,'r':16}, 'h100'); "
            "assert r['asymptotic_hbl_exponent_alpha'] == '5/3'",
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
