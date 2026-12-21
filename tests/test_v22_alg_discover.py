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
    detect_recurrence_semiring_in_module,
    discover_egraph_from_expr,
    discover_egraph_rewrites,
    discover_fx_rewrites,
    format_discover_report,
    solve_einsum_and_hbl_io,
    solve_hbl_io_bound,
    synthesize_einsum_kernel,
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
    assert len(tools) == 19 and "proofline_discover" in tools and "proofline_autoopt" in tools and "proofline_pareto" in tools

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


def test_discover_v22_deep_capabilities(tmp_path: Path) -> None:
    import importlib.util
    import torch
    import torch.nn as nn

    def _load_py_module(path: Path, name: str):
        spec = importlib.util.spec_from_file_location(name, str(path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    # 1. HBL multi-level AI ceiling & GPU ridge classification
    hbl_gemm = solve_hbl_io_bound("mk,kn->mn", {"m": 4096, "n": 4096, "k": 4096}, "h100", dtype="bf16")
    assert hbl_gemm["hbm_ai_ceiling_flop_per_byte"] > hbl_gemm["gpu_ridge_flop_per_byte"]
    assert hbl_gemm["provably_memory_bound_by_hbl"] is False
    assert hbl_gemm["binding_wall"] in ("compute", "l2_to_hbm", "launch_floor")

    hbl_mem = solve_hbl_io_bound("mk,kn->mn", {"m": 16, "n": 4096, "k": 4096}, "h100", dtype="bf16")
    assert hbl_mem["provably_memory_bound_by_hbl"] is True
    assert hbl_mem["binding_wall"] == "l2_to_hbm"

    # 2. Einsum kernel synthesis verified live against torch.einsum (preserving non-sorted operand axis order!)
    torch.manual_seed(7)
    for idx_e, (eq, dims) in enumerate((
        ("td,dh,sc,ch->ts", {"t": 4, "d": 16, "h": 24, "s": 12, "c": 8}),
        ("ijk,jr,kr->ir", {"i": 10, "j": 12, "k": 14, "r": 6}),
        ("ij,jk,kl->l", {"i": 16, "j": 8, "k": 10, "l": 6}),
        ("mk,kn->nm", {"m": 10, "k": 12, "n": 8}),
    )):
        syn = synthesize_einsum_kernel(eq, dims, "h100", dtype="bf16")
        assert syn["ast_syntax_valid"] is True and syn["kind"] == "einsum_synthesized_kernel"
        p_mod = tmp_path / f"ein_syn_{idx_e}.py"
        p_mod.write_text(syn["code"], encoding="utf-8")
        m_ein = _load_py_module(p_mod, f"ein_syn_{idx_e}")
        lhs_ops = eq.split("->")[0].split(",")
        tensors = [torch.randn(*(dims[ch] for ch in op)) for op in lhs_ops]
        y_ref = torch.einsum(eq, *tensors)
        y_opt = m_ein.run_optimal_einsum(*tensors)
        rel = float((y_ref - y_opt).abs().max().item() / max(float(y_ref.abs().max().item()), 1e-8))
        assert rel < 1e-4, f"Einsum {eq} parity failed: rel={rel}"

    # 3. Arbitrary expression parser + DAG-aware E-Graph shared-subexpression deduplication
    eg_expr = discover_egraph_from_expr(
        "RMSNorm(X, g) @ W1 + RMSNorm(X, g) @ W2",
        {
            "X": {"shape": [64, 512], "const": False},
            "g": {"shape": [512], "const": True},
            "W1": {"shape": [512, 512], "const": True},
            "W2": {"shape": [512, 512], "const": True},
        },
        "h100",
        dtype="bf16",
        eval_mode=True,
        verify_numeric=True,
    )
    assert eg_expr["dag_aware_extraction"] is True
    assert eg_expr["flop_reduction_x"] >= 1.9 and eg_expr["speedup_x"] > 1.5
    assert eg_expr["numerical_equivalence_witness"]["verified"] is True
    # Regression: scalar Scale(s, A @ B) and LayerNorm(X, g, b) @ W concrete witness
    eg_scale = discover_egraph_from_expr(
        "s * (A @ B)",
        {"s": {"shape": [1], "const": True}, "A": {"shape": [64, 128]}, "B": {"shape": [128, 64], "const": True}},
        "h100",
        verify_numeric=True,
    )
    assert eg_scale["numerical_equivalence_witness"]["verified"] is True
    eg_ln_c = discover_egraph_from_expr(
        "LayerNorm(X, g, b) @ W",
        {"X": {"shape": [32, 64]}, "g": {"shape": [64], "const": True}, "b": {"shape": [64], "const": True}, "W": {"shape": [64, 64], "const": True}},
        "h100",
        verify_numeric=True,
    )
    assert eg_ln_c["numerical_equivalence_witness"]["verified"] is True
    with pytest.raises(ValueError):
        discover_egraph_from_expr("A @ B", {"A": {"shape": [4, 5]}, "B": {"shape": [7, 8]}}, "h100")

    # 4. Executable Blelloch O(log T) affine parallel prefix scan verified live (even with triton absent on CPU CI!)
    sem = analyze_semiring_and_recurrence("mamba2", "h100", seq_len=128, hidden_dim=64, state_dim=16)
    p_ssd = tmp_path / "ssd_blelloch.py"
    p_ssd.write_text(sem["code"], encoding="utf-8")
    orig_triton = sys.modules.get("triton")
    orig_tl = sys.modules.get("triton.language")
    sys.modules["triton"] = None  # type: ignore[assignment]
    sys.modules["triton.language"] = None  # type: ignore[assignment]
    try:
        m_ssd = _load_py_module(p_ssd, "ssd_blelloch_notriton")
    finally:
        if orig_triton is None:
            sys.modules.pop("triton", None)
        else:
            sys.modules["triton"] = orig_triton
        if orig_tl is None:
            sys.modules.pop("triton.language", None)
        else:
            sys.modules["triton.language"] = orig_tl
    a_seq = torch.rand(2, 13, 8) * 0.5 + 0.4
    b_seq = torch.randn(2, 13, 8)
    y_bl = m_ssd.blelloch_affine_scan_torch(a_seq, b_seq)
    h = torch.zeros(2, 8)
    ys = []
    for t in range(13):
        h = a_seq[:, t, :] * h + b_seq[:, t, :]
        ys.append(h)
    y_seq = torch.stack(ys, dim=1)
    assert float((y_bl - y_seq).abs().max().item()) < 1e-5
    # Also verify CPU fallback of launch_chunkwise_ssd_dual runs cleanly without Triton
    y_ssd_cpu = m_ssd.launch_chunkwise_ssd_dual(
        torch.randn(1, 20, 8), -torch.rand(1, 20) * 0.2, torch.randn(1, 20, 4), torch.randn(1, 20, 4)
    )
    assert tuple(y_ssd_cpu.shape) == (1, 20, 8) and bool(torch.isfinite(y_ssd_cpu).all().item())

    # 5. Multi-consumer FX passes: LlamaStyleBlock + MLAOutBlock + narrow bottleneck guard
    class _LlamaStyleBlock(nn.Module):
        def __init__(self, d: int = 32) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(d) if hasattr(nn, "RMSNorm") else nn.LayerNorm(d)
            self.wq = nn.Linear(d, d, bias=False)
            self.wk = nn.Linear(d, d, bias=False)
            self.wv = nn.Linear(d, d, bias=False)
            self.l1 = nn.Linear(d, d)
            self.l2 = nn.Linear(d, d)
            self.res_proj = nn.Linear(d, d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            q = self.wq(h) * (1.0 / (32 ** 0.5))
            k = self.wk(h)
            v = self.wv(h)
            attn = torch.matmul(torch.softmax(torch.matmul(q, k.transpose(-1, -2)), dim=-1), v)
            z = self.l2(self.l1(attn))
            return z + self.res_proj(z)

    _, rep_ll = discover_fx_rewrites(_LlamaStyleBlock(), torch.randn(1, 8, 32), "h100")
    assert rep_ll["promoted"] is True
    assert rep_ll["counts"]["norm_affine_absorptions"] >= 1
    assert rep_ll["counts"]["scalar_scale_absorptions"] >= 1
    assert rep_ll["counts"]["residual_identity_folds"] >= 1
    assert rep_ll["counts"]["consecutive_linear_chain_collapses"] >= 1
    assert rep_ll["numerical_parity"]["passed"] is True

    class _MLAOutBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.wv = nn.Linear(16, 128, bias=False)
            self.wo = nn.Linear(128, 64, bias=False)

        def forward(self, p: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            return self.wo(torch.matmul(p, self.wv(c)))

    _, rep_mo = discover_fx_rewrites(_MLAOutBlock(), (torch.randn(1, 4, 256), torch.randn(1, 256, 16)), "h100")
    assert rep_mo["counts"]["mla_output_absorptions"] == 1
    assert rep_mo["flop_reduction_x"] > 10.0
    assert rep_mo["numerical_parity"]["passed"] is True

    class _BottleneckLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = nn.Linear(64, 8)
            self.b = nn.Linear(8, 64)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.b(self.a(x))

    _, rep_bn = discover_fx_rewrites(_BottleneckLinear(), torch.randn(2, 8, 64), "h100")
    assert rep_bn["counts"]["consecutive_linear_chain_collapses"] == 0

    # 6. Automatic FX recurrence semiring classification (linear vs nonlinear)
    class _LinearRecurrence(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Linear(32, 32, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x.expand_as(x)
            for _ in range(6):
                h = 0.9 * h + self.w(x)
            return h

    class _NonlinearRecurrence(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Linear(32, 32, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for _ in range(6):
                h = torch.tanh(0.9 * h + self.w(x))
            return h

    r_lin = detect_recurrence_semiring_in_module(_LinearRecurrence(), torch.randn(2, 32), "h100")
    assert r_lin["associative"] is True and r_lin["nonlinear_blockers"] == []
    r_nl = detect_recurrence_semiring_in_module(_NonlinearRecurrence(), torch.randn(2, 32), "h100")
    assert r_nl["associative"] is False and r_nl["first_blocking_op"]["op"] == "tanh"

    # 7. CLI + MCP coverage for new discover subcommands/actions
    out_ein = tmp_path / "cli_ein.py"
    p_ein_out = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "discover", "einsum", "ijk,jr,kr->ir", "--dims", "i=32,j=32,k=32,r=8", "--out", str(out_ein), "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_ein.is_file() and json.loads(p_ein_out.stdout)["ast_syntax_valid"] is True

    p_expr = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "discover", "expr", "RMSNorm(X, g) @ W1 + RMSNorm(X, g) @ W2",
            "--tensors", '{"X":{"shape":[64,256],"const":false},"g":{"shape":[256],"const":true},"W1":{"shape":[256,256],"const":true},"W2":{"shape":[256,256],"const":true}}',
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(p_expr.stdout)["flop_reduction_x"] >= 1.9

    r_mcp_expr = handle_mcp_message(
        {
            "jsonrpc": "2.0", "id": 210, "method": "tools/call",
            "params": {
                "name": "proofline_discover",
                "arguments": {
                    "action": "expr",
                    "expression": "RMSNorm(X, g) @ W1 + RMSNorm(X, g) @ W2",
                    "tensors": {
                        "X": {"shape": [64, 256], "const": False},
                        "g": {"shape": [256], "const": True},
                        "W1": {"shape": [256, 256], "const": True},
                        "W2": {"shape": [256, 256], "const": True},
                    },
                    "gpu": "h100",
                },
            },
        }
    )
    assert r_mcp_expr["result"].get("isError") is not True
    r_mcp_ein_code = handle_mcp_message(
        {
            "jsonrpc": "2.0", "id": 211, "method": "tools/call",
            "params": {
                "name": "proofline_discover",
                "arguments": {"action": "einsum", "equation": "ijk,jr,kr->ir", "dim_sizes": {"i": 32, "j": 32, "k": 32, "r": 8}, "emit_code": True},
            },
        }
    )
    assert r_mcp_ein_code["result"].get("isError") is not True
    assert "run_optimal_einsum" in json.loads(r_mcp_ein_code["result"]["content"][0]["text"])["code"]
