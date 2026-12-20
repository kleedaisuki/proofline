"""Zero-GPU test suite for Proofline `kernel_forge` (`proofline forge`, `proofline_forge` MCP):
- 6-regime launch/dispatch planner (eager Triton, C++ AOT, CUDA Graph, Hopper/Blackwell PDL, grouped, megakernel)
- AST-verified executable Triton & CUDA/CuTe scaffold synthesis across all 6 operator families
- Closed-loop `forge_iterate` mutation priority (Soundness -> Parity -> Launch Tax -> ptxas/SASS/NCU -> Stop Gate)
- CLI, MCP strict schema parity, and zero-NumPy compatibility
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import proofline
from proofline.kernel_forge import (
    forge_iterate,
    format_forge_report,
    plan_launch_strategy,
    synthesize_kernel_scaffold,
)
from proofline.mcp_server import handle_mcp_message
from proofline.subcommands import KNOWN_SUBCOMMANDS


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_launch_strategy_regimes_pdl_megakernel_and_roi() -> None:
    # Short reduction (1.3 us) on H100: eager launch dominates -> CUDA Graph beats eager by >5x, FIX_LAUNCH_FIRST
    lp_short = plan_launch_strategy(1.3, "h100", num_kernels_in_chain=1, static_shapes=True)
    assert lp_short["launch_dominates_eager"] is True
    assert lp_short["recommended_regime"] == "cuda_graph_capture"
    assert lp_short["recommended_speedup_vs_eager_x"] > 5.0
    assert lp_short["kernel_vs_launch_roi"]["priority_verdict"] == "FIX_LAUNCH_FIRST"

    # Multi-kernel chain on H100 (sm90): PDL + CUDA Graph feasible and faster than plain CUDA Graph
    lp_pdl = plan_launch_strategy(8.0, "h100", num_kernels_in_chain=4, static_shapes=True)
    reg_map = {r["regime"]: r for r in lp_pdl["regimes"]}
    assert reg_map["pdl_cuda_graph_chain"]["feasible"] is True
    assert reg_map["pdl_cuda_graph_chain"]["total_wall_us"] < reg_map["cuda_graph_capture"]["total_wall_us"]

    # Pre-Hopper A100 (sm80): PDL must be marked infeasible
    lp_a100 = plan_launch_strategy(8.0, "a100", num_kernels_in_chain=4, static_shapes=True)
    reg_a100 = {r["regime"]: r for r in lp_a100["regimes"]}
    assert reg_a100["pdl_cuda_graph_chain"]["feasible"] is False

    # Host sync disqualifies CUDA Graph and falls back to C++ AOT launcher
    lp_sync = plan_launch_strategy(2.0, "h100", num_kernels_in_chain=2, has_host_sync=True)
    assert lp_sync["recommended_regime"] == "eager_cpp_aot_launcher"

    # Persistent megakernel beats PDL/CUDA Graph when SMEM & regs fit, rejected when SMEM exceeds CTA cap
    lp_mega = plan_launch_strategy(2.0, "h100", num_kernels_in_chain=8, can_fuse_megakernel=True, smem_union_kb=64.0, regs_union=64)
    assert lp_mega["recommended_regime"] == "persistent_megakernel"
    lp_mega_oom = plan_launch_strategy(2.0, "rtx5090_measured", num_kernels_in_chain=8, can_fuse_megakernel=True, smem_union_kb=180.0, regs_union=64)
    assert {r["regime"]: r for r in lp_mega_oom["regimes"]}["persistent_megakernel"]["feasible"] is False

    # Grouped single-launch beats per-expert eager launches for MoE (E=64)
    lp_moe = plan_launch_strategy(12.0, "h100", num_kernels_in_chain=64, homogeneous_batch_launches=True)
    assert lp_moe["recommended_regime"] == "grouped_single_launch"
    assert lp_moe["recommended_speedup_vs_eager_x"] > 1.2

    # Launch monotonicity across large chains (k=25 us, n=100): PDL <= CUDA Graph <= C++ AOT <= eager Triton
    lp_chain = plan_launch_strategy(25.0, "h100", num_kernels_in_chain=100, static_shapes=True)
    rm_c = {r["regime"]: r["total_wall_us"] for r in lp_chain["regimes"]}
    assert rm_c["pdl_cuda_graph_chain"] <= rm_c["cuda_graph_capture"] <= rm_c["eager_cpp_aot_launcher"] <= rm_c["eager_triton_python"]

    # Validation guards
    with pytest.raises(ValueError):
        plan_launch_strategy(-1.0, "h100")
    with pytest.raises(ValueError):
        plan_launch_strategy(True, "h100")  # type: ignore[arg-type]


def test_synthesize_kernel_scaffold_all_families_and_backends() -> None:
    for fam in ("gemm", "attention", "reduction", "moe", "fused_mlp", "recurrent_megakernel"):
        rep_tr = synthesize_kernel_scaffold(fam, "h100", dtype="bf16", backend="triton")
        assert rep_tr["kind"] == "kernel_forge_scaffold"
        assert rep_tr["static_audit"]["ast_syntax_valid"] is True, f"{fam} syntax failed"
        assert rep_tr["static_audit"]["has_masked_memory_ops"] is True
        assert rep_tr["static_audit"]["has_fp32_accumulation"] is True
        assert rep_tr["static_audit"]["has_launch_optimization_wrapper"] is True
        assert "def launch_proofline_" in rep_tr["code"]
        json.dumps(rep_tr, allow_nan=False)

        rep_cu = synthesize_kernel_scaffold(fam, "h100", dtype="bf16", backend="cuda")
        assert "__global__" in rep_cu["code"]
        assert "cudaTriggerProgrammaticLaunchCompletion" in rep_cu["code"]

    # Recurrent megakernel recommends persistent_megakernel and eliminates K-1 launches
    rep_rec = synthesize_kernel_scaffold("recurrent_megakernel", "h100", recurrent_steps=16, hidden_dim=8192, num_rows=64)
    assert rep_rec["launch_plan"]["recommended_regime"] == "persistent_megakernel"
    assert rep_rec["launch_plan"]["recommended_speedup_vs_eager_x"] > 2.0
    assert "for d0 in range(0, D, BLOCK_D):" in rep_rec["code"]

    # Attention non-pow2 head_dim=96 masks D_ACTUAL and uses batch strides; GEMM Split-K resets c_ptr
    rep_att96 = synthesize_kernel_scaffold("attention", "h100", head_dim=96, batch=4, q_len=128, kv_len=64, causal=True)
    assert "D_ACTUAL=96" in rep_att96["code"] and "stride_qb" in rep_att96["code"] and "safe_m_ij" in rep_att96["code"]
    rep_gemm_sk = synthesize_kernel_scaffold("gemm", "h100", m=256, n=4096, k=4096)
    if any(c.get("SPLIT_K", 1) > 1 for c in rep_gemm_sk["narrowed_autotune_configs"]):
        assert "reset_to_zero=['c_ptr']" in rep_gemm_sk["code"]
    # Distinct reduction bodies + tiled loop for hidden_dim=8192
    for rk, marker in (("layernorm", "mean = s1 / float(N)"), ("cross_entropy", "tgt_logit"), ("rmsnorm_residual_rope", "cos_ptr")):
        rep_r = synthesize_kernel_scaffold("reduction", "h100", op_kind=rk, hidden_dim=8192)
        assert rep_r["static_audit"]["ast_syntax_valid"] is True and marker in rep_r["code"] and "range(0, N, BLOCK_N)" in rep_r["code"]


def test_forge_iterate_closed_loop_priority_gates() -> None:
    # Gate 1: Real nested `locate_operator_error` + `bench.py` + `verify_ptx_kernel` schemas all trigger blockers
    r_err = forge_iterate(
        10.0,
        "h100",
        bench_report={"verdict": "PARITY_FAILED", "candidate_us": {"median_us": 12.0}, "paired_comparison": {"speedup_median_x": 1.3}},
        error_report={"summary": {"primary_root_cause": "TF32_MANTISSA_TRUNCATION", "primary_culprit_op": "proj_q"}},
    )
    assert r_err["verdict"] == "FIX_CORRECTNESS_FIRST"
    assert r_err["should_stop"] is False
    assert r_err["measured_us"] == 12.0
    assert r_err["evidence_summary"]["bench"]["speedup_x"] == 1.3
    assert r_err["mutations"][0]["mutation_id"] == "FIX_NUMERICS_TF32_MANTISSA_TRUNCATION"

    # Bad PTX triggers status=fail blocker (`n_high` / parse failure)
    r_ptx = forge_iterate(10.0, "h100", ptx_source="bad ptx source")
    assert r_ptx["verdict"] == "FIX_CORRECTNESS_FIRST" and len(r_ptx["blockers"]) >= 1

    # Real bench PARITY_FAILED + non-matching empty error_report must NOT silence parity blocker
    r_par = forge_iterate(10.0, "h100", bench_report={"verdict": "PARITY_FAILED", "candidate_us": {"median_us": 10.5}}, error_report={"summary": {"primary_root_cause": "WITHIN_TOLERANCE"}})
    assert r_par["verdict"] == "FIX_CORRECTNESS_FIRST" and r_par["should_stop"] is False

    # Gate 2+3: Launch tax + ptxas spills + SASS unvectorized + NCU bank conflicts & long_scoreboard stalls all detected
    ptxas = (
        "ptxas info : Compiling entry function 'my_k' for 'sm_90'\n"
        "ptxas info : Used 144 registers, 128 bytes stack frame, 64 bytes spill stores, 64 bytes spill loads\n"
    )
    sass = "Function : my_k\n/*0000*/ LDG.E.32 R2, [R4] ;\n/*0010*/ STL [R1], R2 ;\n/*0020*/ EXIT ;\n"
    ncu = (
        '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"\n'
        '"0","my_k","gpu__time_duration.sum","us","42.5"\n'
        '"0","my_k","l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum","conflicts","2000"\n'
        '"0","my_k","smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct","%","41.2"\n'
    )
    r_mut = forge_iterate(
        3.0,
        "h100",
        current_launch_mode="eager_triton_python",
        ptxas_log=ptxas,
        sass_dump=sass,
        ncu_csv=ncu,
        schedule_hint={"wave_efficiency": 0.45},
    )
    assert r_mut["verdict"] == "APPLY_TOP_MUTATIONS"
    m_ids = {m["mutation_id"] for m in r_mut["mutations"]}
    assert {
        "UPGRADE_LAUNCH_CUDA_GRAPH_CAPTURE",
        "ELIMINATE_PTXAS_REG_SPILL",
        "ELIMINATE_SASS_LDL_STL",
        "VECTORIZE_128B_LOADS",
        "APPLY_SMEM_XOR_SWIZZLE",
        "HIDE_HBM_LATENCY_PIPELINE",
        "FIX_SM_WAVE_TAIL",
    } <= m_ids
    assert r_mut["measured_us"] == 42.5
    txt = format_forge_report(r_mut)
    assert "APPLY_TOP_MUTATIONS" in txt

    # Gate 4: Near modeled wall floor with CUDA Graph and real passing error_report (NONE_PASSED) -> STOP_NEAR_MODEL_FLOOR
    r_done = forge_iterate(
        10.0,
        "h100",
        measured_us=11.5,
        current_launch_mode="cuda_graph_capture",
        target_efficiency=0.88,
        error_report={"passed": True, "summary": {"primary_root_cause": "NONE_PASSED", "primary_culprit_op": None}},
    )
    assert r_done["verdict"] == "STOP_NEAR_MODEL_FLOOR"
    assert r_done["should_stop"] is True

    # Real failing error_report dict culprit path formatting
    r_dict_culprit = forge_iterate(
        10.0,
        "h100",
        measured_us=11.0,
        current_launch_mode="cuda_graph_capture",
        error_report={"passed": False, "summary": {"primary_root_cause": "SEMANTIC_OR_FORMULA_BUG", "primary_culprit_op": {"path": "blocks.2.norm", "source": "causal_swap"}}},
    )
    assert r_dict_culprit["verdict"] == "FIX_CORRECTNESS_FIRST"
    assert any("blocks.2.norm" in b for b in r_dict_culprit["blockers"])

    # Edge cases: rmsnorm_residual_rope requires even hidden_dim in solver, and hidden_dim=2 emits BLOCK_N=2 (no multiple_of(..., 8))
    with pytest.raises(ValueError):
        synthesize_kernel_scaffold("reduction", "h100", op_kind="rmsnorm_residual_rope", num_rows=16, hidden_dim=1)
    sc_rope2 = synthesize_kernel_scaffold("reduction", "h100", op_kind="rmsnorm_residual_rope", num_rows=16, hidden_dim=2)
    assert sc_rope2["static_audit"]["ast_syntax_valid"] is True
    assert "BLOCK_N=2" in sc_rope2["code"]
    assert "tl.multiple_of" not in sc_rope2["code"]


def test_forge_cli_mcp_and_zero_numpy(tmp_path: Path) -> None:
    assert "forge" in KNOWN_SUBCOMMANDS
    assert hasattr(proofline, "synthesize_kernel_scaffold")

    # CLI scaffold with --out
    out_py = tmp_path / "gen_reduction.py"
    p_sc = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "forge", "scaffold", "reduction", "--gpu", "h100", "--op-kind", "rmsnorm_residual_rope",
            "--rows", "128", "--hidden", "4096", "--out", str(out_py), "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    sc_json = json.loads(p_sc.stdout)
    assert sc_json["kind"] == "kernel_forge_scaffold" and out_py.is_file()
    assert "CUDAGraph" in out_py.read_text(encoding="utf-8")

    # CLI launch
    p_ln = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "forge", "launch", "--exec-us", "2.0", "--gpu", "h100", "--kernels", "8", "--megakernel", "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(p_ln.stdout)["recommended_regime"] == "persistent_megakernel"

    # MCP calls across all 3 actions + strict unknown-key rejection
    for req_id, args in (
        (101, {"action": "launch", "kernel_est_us": 1.5, "gpu": "h100"}),
        (102, {"action": "scaffold", "family": "attention", "gpu": "h100", "kv_len": 8192}),
        (103, {"action": "iterate", "kernel_floor_us": 5.0, "gpu": "h100", "measured_us": 25.0}),
    ):
        resp = handle_mcp_message({"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": "proofline_forge", "arguments": args}})
        assert resp["result"].get("isError") is not True, f"MCP forge {req_id} failed: {resp}"

    bad = handle_mcp_message({"jsonrpc": "2.0", "id": 104, "method": "tools/call", "params": {"name": "proofline_forge", "arguments": {"action": "launch", "kernel_est_us": 1.5, "family": "gemm"}}})
    assert "error" in bad or bad["result"].get("isError") is True

    # Zero-NumPy core compatibility
    subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-c",
            "import sys; sys.modules['numpy']=None; import proofline; "
            "r=proofline.synthesize_kernel_scaffold('reduction', 'h100'); assert r['static_audit']['ast_syntax_valid']",
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
