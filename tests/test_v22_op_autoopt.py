"""Zero-GPU & live-CPU tests for Proofline v2.2.0 Assisted Autonomous Operator Optimizer (`proofline/op_autoopt.py`)."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

import proofline
from proofline.mcp_server import handle_mcp_message
from proofline.op_autoopt import (
    OperatorOptSession,
    auto_optimize_operator,
    emit_operator_bench_harness,
    format_autoopt_report,
    mutate_kernel_from_evidence,
)
from proofline.subcommands import KNOWN_SUBCOMMANDS

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_auto_optimize_operator_all_modes_and_4gate_pruning() -> None:
    # 1. family mode (gemm + reduction)
    p_gemm = auto_optimize_operator(
        {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096},
        "h100",
        dtype="bf16",
    )
    json.dumps(p_gemm, allow_nan=False)
    assert p_gemm["kind"] == "operator_autoopt_plan"
    assert p_gemm["n_surviving"] >= 2
    assert p_gemm["predicted_max_speedup_x"] >= 1.0
    for c in p_gemm["surviving_candidates"]:
        if c["backend"] in ("triton", "cuda"):
            assert c["predicted_occupancy_pct"] is not None and 0.0 < c["predicted_occupancy_pct"] <= 100.0
    ast.parse(p_gemm["bench_harness_code"])
    assert "Proofline AutoOpt [Plan]" in format_autoopt_report(p_gemm)

    p_red = auto_optimize_operator(
        {"mode": "family", "family": "reduction", "op_kind": "rmsnorm_residual_rope", "num_rows": 128, "hidden_dim": 4096},
        "rtx5090_measured",
        dtype="bf16",
    )
    assert p_red["n_surviving"] >= 2
    # Non-Hopper GPU must not claim PDL launch_mode on CUDA candidate config
    cu_cands = [c for c in p_red["surviving_candidates"] if c["backend"] == "cuda"]
    for cc in cu_cands:
        assert cc["launch_mode"] == cc["config"]["launch_mode"]

    # 2. einsum mode
    p_ein = auto_optimize_operator(
        {"mode": "einsum", "equation": "ijk,jr,kr->ir", "dim_sizes": {"i": 128, "j": 128, "k": 128, "r": 32}},
        "h100",
        dtype="bf16",
    )
    assert p_ein["hbl_tile_hint"] is not None
    assert p_ein["n_surviving"] >= 2
    assert any(c["code"] and "run_optimal_einsum" in c["code"] for c in p_ein["surviving_candidates"])

    # 3. egraph mode: variance_stability MUST prune catastrophic one-pass variance via NUMERICAL_UNSTABLE gate!
    p_var = auto_optimize_operator({"mode": "egraph", "preset": "variance_stability"}, "h100", dtype="bf16")
    assert any(
        any("NUMERICAL_UNSTABLE" in r for r in pr.get("prune_reasons", []))
        for pr in p_var["pruned_candidates"]
    )
    # Custom expression egraph mode
    p_expr = auto_optimize_operator(
        {
            "mode": "egraph",
            "expr": "RMSNorm(X, g) @ W1 + RMSNorm(X, g) @ W2",
            "tensors": {
                "X": {"shape": [64, 512], "const": False},
                "g": {"shape": [512], "const": True},
                "W1": {"shape": [512, 512], "const": True},
                "W2": {"shape": [512, 512], "const": True},
            },
        },
        "h100",
        dtype="bf16",
    )
    assert p_expr["predicted_max_speedup_x"] > 1.5

    # 4. semiring mode (associative mamba2 + nonlinear falsification)
    p_ssd = auto_optimize_operator(
        {"mode": "semiring", "kind": "mamba2", "seq_len": 2048, "hidden_dim": 1024, "state_dim": 64},
        "h100",
        dtype="bf16",
    )
    assert p_ssd["n_surviving"] >= 2
    assert p_ssd["predicted_max_speedup_x"] > 10.0

    p_nl = auto_optimize_operator(
        {"mode": "semiring", "kind": "nonlinear_recurrence", "seq_len": 16, "hidden_dim": 512},
        "h100",
        dtype="bf16",
    )
    assert any(c["strategy"] == "persistent_megakernel" for c in p_nl["surviving_candidates"])

    # Validation guards
    with pytest.raises(ValueError):
        auto_optimize_operator({"mode": "unknown"}, "h100")
    with pytest.raises(ValueError):
        auto_optimize_operator({"mode": "family", "family": "gemm"}, "4xh100")


def test_mutate_kernel_from_evidence_all_hardware_and_parity_triggers() -> None:
    spec = {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096, "num_kernels_in_chain": 2, "static_shapes": True}
    base_cfg = {
        "strategy": "solver_optimal_triton",
        "backend": "triton",
        "launch_mode": "cuda_graph_capture",
        "max_regs_per_thread": 128,
        "BLOCK_M": 128,
        "BLOCK_N": 128,
        "BLOCK_K": 64,
        "num_warps": 4,
        "num_stages": 3,
        "split_k": 1,
        "swizzle_xor": False,
        "fp32_accum": True,
    }

    # 1. Register spill from ptxas -> steps down register cliff, reduces num_stages & BLOCK_M, emits AST-valid code
    ptxas_spill = (
        "ptxas info : Compiling entry function 'gemm_k' for 'sm_90'\n"
        "ptxas info : Used 168 registers, 256 bytes stack frame, 64 bytes spill stores, 64 bytes spill loads\n"
    )
    m_spill = mutate_kernel_from_evidence(spec, base_cfg, "h100", floor_us=5.0, measured_us=18.0, ptxas_log=ptxas_spill)
    assert m_spill["mutated_config"]["max_regs_per_thread"] < 128
    assert m_spill["mutated_config"]["num_stages"] == 2
    assert m_spill["mutated_config"]["BLOCK_M"] == 64
    assert m_spill["code"] is not None
    ast.parse(m_spill["code"])

    # 2. Numerical parity error -> forces fp32_accum=True and allow_tf32=False
    m_num = mutate_kernel_from_evidence(
        spec,
        base_cfg,
        "h100",
        floor_us=5.0,
        measured_us=6.0,
        error_report={"root_cause_classification": "TF32_MANTISSA_TRUNCATION", "culprit_layer": "fc1"},
    )
    assert m_num["verdict"] == "FIX_CORRECTNESS_FIRST"
    assert m_num["mutated_config"]["allow_tf32"] is False
    assert m_num["mutated_config"]["fp32_accum"] is True

    # 3. Wave tail schedule hint -> increases split_k
    m_tail = mutate_kernel_from_evidence(
        spec,
        base_cfg,
        "h100",
        floor_us=5.0,
        measured_us=12.0,
        schedule_hint={"sm_wave_efficiency": 0.45, "limiting_resource": "wave_tail"},
    )
    assert m_tail["mutated_config"]["split_k"] >= 2

    # 4. SASS unvectorized LDG -> sets vectorize_128b=True with DISTINCT config signature
    sass_unvec = "\n".join(f"/*{i:04x}*/ LDG.E R{i%8}, [R8+{i*4}] ;" for i in range(20))
    m_vec = mutate_kernel_from_evidence(spec, base_cfg, "h100", floor_us=5.0, measured_us=14.0, sass_dump=sass_unvec)
    assert m_vec["mutated_config"].get("vectorize_128b") is True
    assert m_vec["config_signature"] != mutate_kernel_from_evidence(spec, base_cfg, "h100", floor_us=5.0, measured_us=5.2)["config_signature"]


def test_operator_opt_session_end_to_end_calibration_parity_mutation_and_stopping(tmp_path: Path) -> None:
    st_path = tmp_path / "sess_gemm.json"
    spec = {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096}
    sess = OperatorOptSession.create(st_path, spec, "h100", dtype="bf16", target_efficiency=0.85, max_rounds=8, patience=3)
    assert st_path.is_file()

    # Reload from disk and propose first batch
    sess2 = OperatorOptSession.load(st_path)
    prop = sess2.propose_next_batch(batch_size=3)
    assert prop["stop_status"] == "CONTINUE" and len(prop["proposed_candidates"]) >= 2
    triton_cands = [c for c in prop["proposed_candidates"] if c["backend"] == "triton"]
    assert triton_cands
    c0 = triton_cands[0]["candidate_id"]
    c1 = triton_cands[1]["candidate_id"] if len(triton_cands) > 1 else prop["proposed_candidates"][1]["candidate_id"]
    floor_us = float(sess2.state["model_floor_us"])

    # Round 1: Parity failure MUST NOT be promoted even if measured_us < floor_us, and spawns parity-fix mutation
    r1 = sess2.record_trial(
        c0,
        floor_us * 0.5,
        parity_passed=False,
        max_abs_diff=0.25,
        error_report={"root_cause_classification": "TF32_MANTISSA_TRUNCATION"},
    )
    assert r1["promoted"] is False
    assert r1["best_candidate_id"] is None
    assert r1["spawned_candidate_id"] is not None
    assert "Proofline AutoOpt [Trial R1]" in format_autoopt_report(r1)

    # Round 2: Valid trial with ptxas register spill -> promoted AND spawns reg-capped mutated candidate
    ptxas_spill = "ptxas info : Used 168 registers, 128 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads\n"
    r2 = sess2.record_trial(c1, floor_us * 2.0, parity_passed=True, max_abs_diff=1e-4, ptxas_log=ptxas_spill)
    assert r2["promoted"] is True and r2["best_candidate_id"] == c1
    assert r2["spawned_candidate_id"] is not None
    mut_id = str(r2["spawned_candidate_id"])

    # Round 3: Mutated candidate reaches 95% of floor -> promoted, LOO MAPE populated, STOP_NEAR_MODEL_FLOOR!
    r3 = sess2.record_trial(mut_id, floor_us * 1.05, parity_passed=True, max_abs_diff=5e-5)
    assert r3["promoted"] is True and r3["best_candidate_id"] == mut_id
    assert r3["calibration"]["loo_mape_pct"] is not None
    assert r3["stop_status"] == "STOP_NEAR_MODEL_FLOOR"

    st = sess2.status()
    assert st["best_efficiency"] >= 0.85 and st["winning_code_available"] is True
    assert "Proofline AutoOpt [Status]" in format_autoopt_report(st)

    # Export winner source
    win_py = tmp_path / "winner_kernel.py"
    ex = sess2.export_winner(win_py)
    assert ex["exported"] is True and win_py.is_file()
    ast.parse(win_py.read_text(encoding="utf-8"))

    # Diminishing returns stopping oracle test
    st_dr = tmp_path / "sess_dr.json"
    s_dr = OperatorOptSession.create(st_dr, spec, "h100", max_rounds=10, patience=2)
    cands_dr = list(s_dr.state["candidates"].keys())
    fl_dr = float(s_dr.state["model_floor_us"])
    s_dr.record_trial(cands_dr[0], fl_dr * 3.0, parity_passed=True)
    s_dr.record_trial(cands_dr[1], fl_dr * 3.1, parity_passed=True)
    r_stop = s_dr.record_trial(cands_dr[2], fl_dr * 3.2, parity_passed=True)
    assert r_stop["stop_status"] == "STOP_DIMINISHING_RETURNS"

    # Error handling on re-recording already-measured candidate, unknown candidate, missing session file
    with pytest.raises(ValueError):
        s_dr.record_trial(cands_dr[0], fl_dr * 2.5, parity_passed=True)
    with pytest.raises(ValueError):
        s_dr.record_trial("nonexistent_cand", 10.0)
    with pytest.raises(ValueError):
        OperatorOptSession.load(tmp_path / "missing.json")


def test_emit_operator_bench_harness_live_cpu_execution(tmp_path: Path) -> None:
    import torch

    code = emit_operator_bench_harness(
        {"mode": "family", "family": "gemm"},
        [{"candidate_id": "cand_good"}],
        warmup=2,
        iters=5,
        l2_flush_mb=0,
    )
    h_path = tmp_path / "bench_harness.py"
    h_path.write_text(code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("proofline_autoopt_harness_test", str(h_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    x = torch.randn(16, 32)
    w = torch.randn(32, 16)
    good = mod.benchmark_candidate(lambda a, b: a @ b, lambda a, b: torch.matmul(a, b), (x, w))
    assert good["parity_passed"] is True and good["measured_us"] > 0.0 and len(good["measured_ci95_us"]) == 2

    bad = mod.benchmark_candidate(lambda a, b: a @ b, lambda a, b: (a @ b) + 1.0, (x, w))
    assert bad["parity_passed"] is False and bad["max_abs_diff"] >= 0.99

    bad_shape = mod.benchmark_candidate(lambda a, b: a @ b, lambda a, b: a, (x, w))
    assert bad_shape["parity_passed"] is False


def test_autoopt_cli_mcp_jsonschema_and_zero_numpy(tmp_path: Path) -> None:
    assert "autoopt" in KNOWN_SUBCOMMANDS and hasattr(proofline, "auto_optimize_operator")

    # 1. CLI round-trip: plan -> init (with --gpu h100!) -> propose -> record -> harness -> status -> export
    state_json = tmp_path / "cli_sess.json"
    harness_py = tmp_path / "cli_harness.py"
    winner_py = tmp_path / "cli_winner.py"

    def _run_cli(*args: str) -> str:
        p = subprocess.run(
            [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return p.stdout

    p_plan = json.loads(_run_cli("autoopt", "plan", "--mode", "family", "--family", "gemm", "--gpu", "h100", "--json"))
    assert p_plan["n_surviving"] >= 2

    st_init = json.loads(_run_cli("autoopt", "init", "--state", str(state_json), "--mode", "family", "--family", "gemm", "--gpu", "h100", "--json"))
    assert st_init["round"] == 0 and state_json.is_file()

    pr = json.loads(_run_cli("autoopt", "propose", "--state", str(state_json), "--batch-size", "2", "--json"))
    cid = next(c["candidate_id"] for c in pr["proposed_candidates"] if c.get("code"))
    floor_us = float(st_init["model_floor_us"])

    rec = json.loads(_run_cli("autoopt", "record", "--state", str(state_json), "--candidate-id", cid, "--measured-us", f"{floor_us * 1.05:.4f}", "--json"))
    assert rec["promoted"] is True and rec["stop_status"] == "STOP_NEAR_MODEL_FLOOR"

    _run_cli("autoopt", "harness", "--state", str(state_json), "--out", str(harness_py))
    assert harness_py.is_file()
    ast.parse(harness_py.read_text(encoding="utf-8"))

    st_end = json.loads(_run_cli("autoopt", "status", "--state", str(state_json), "--json"))
    assert st_end["best_candidate_id"] == cid

    ex = json.loads(_run_cli("autoopt", "export", "--state", str(state_json), "--out", str(winner_py), "--json"))
    assert ex["exported"] is True and winner_py.is_file()

    # 2. MCP tools/list == 19 & proofline_autoopt all actions + strict unknown-key rejection
    list_r = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    tools_map = {t["name"]: t for t in list_r["result"]["tools"]}
    assert len(tools_map) == 19 and "proofline_autoopt" in tools_map and "proofline_pareto" in tools_map

    mcp_state = str(tmp_path / "mcp_sess.json")
    r_p = handle_mcp_message({"jsonrpc": "2.0", "id": 301, "method": "tools/call", "params": {"name": "proofline_autoopt", "arguments": {"action": "plan", "spec": {"mode": "family", "family": "gemm"}, "gpu": "h100"}}})
    assert r_p["result"].get("isError") is not True

    r_i = handle_mcp_message({"jsonrpc": "2.0", "id": 302, "method": "tools/call", "params": {"name": "proofline_autoopt", "arguments": {"action": "init", "state_path": mcp_state, "spec": {"mode": "family", "family": "gemm"}, "gpu": "h100"}}})
    assert r_i["result"].get("isError") is not True
    mcp_init = json.loads(r_i["result"]["content"][0]["text"])

    r_pr = handle_mcp_message({"jsonrpc": "2.0", "id": 303, "method": "tools/call", "params": {"name": "proofline_autoopt", "arguments": {"action": "propose", "state_path": mcp_state, "batch_size": 2}}})
    assert r_pr["result"].get("isError") is not True
    mcp_cid = json.loads(r_pr["result"]["content"][0]["text"])["proposed_candidates"][0]["candidate_id"]

    r_rc = handle_mcp_message({"jsonrpc": "2.0", "id": 304, "method": "tools/call", "params": {"name": "proofline_autoopt", "arguments": {"action": "record", "state_path": mcp_state, "candidate_id": mcp_cid, "measured_us": float(mcp_init["model_floor_us"]) * 1.1, "parity_passed": True}}})
    assert r_rc["result"].get("isError") is not True

    r_st = handle_mcp_message({"jsonrpc": "2.0", "id": 305, "method": "tools/call", "params": {"name": "proofline_autoopt", "arguments": {"action": "status", "state_path": mcp_state}}})
    assert r_st["result"].get("isError") is not True

    r_mut = handle_mcp_message({"jsonrpc": "2.0", "id": 306, "method": "tools/call", "params": {"name": "proofline_autoopt", "arguments": {"action": "mutate", "spec": {"mode": "family", "family": "gemm"}, "current_config": {"launch_mode": "eager_triton_python"}, "gpu": "h100", "floor_us": 5.0, "measured_us": 18.0}}})
    assert r_mut["result"].get("isError") is not True

    # Reject unknown keys & bad types
    r_bad = handle_mcp_message({"jsonrpc": "2.0", "id": 307, "method": "tools/call", "params": {"name": "proofline_autoopt", "arguments": {"action": "status", "state_path": mcp_state, "bogus": 1}}})
    assert "error" in r_bad or r_bad["result"].get("isError") is True
    r_bad_mut = handle_mcp_message({"jsonrpc": "2.0", "id": 308, "method": "tools/call", "params": {"name": "proofline_autoopt", "arguments": {"action": "mutate", "spec": {"mode": "family", "family": "gemm"}, "current_config": {}, "error_report": "not_a_dict"}}})
    assert "error" in r_bad_mut or r_bad_mut["result"].get("isError") is True

    # 3. Strict jsonschema validation of allOf schemas (if jsonschema is installed)
    try:
        import jsonschema  # type: ignore[import-untyped]
    except ImportError:
        jsonschema = None
    if jsonschema is not None:
        schema_by_name = {t["name"]: t["inputSchema"] for t in tools_map.values()}
        jsonschema.validate({"action": "plan", "spec": {"mode": "family", "family": "gemm"}, "gpu": "h100"}, schema_by_name["proofline_autoopt"])
        jsonschema.validate({"action": "expr", "expression": "A @ B", "tensors": {"A": {"shape": [4, 4]}, "B": {"shape": [4, 4]}}}, schema_by_name["proofline_discover"])
        jsonschema.validate({"action": "numbers", "gpu": "gb200", "world_size": 1024}, schema_by_name["proofline_cluster"])
        jsonschema.validate({"action": "launch", "kernel_est_us": 2.0, "gpu": "h100"}, schema_by_name["proofline_forge"])
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({"action": "status", "state_path": "x.json", "unexpected_key": 1}, schema_by_name["proofline_autoopt"])

    # 4. Zero-NumPy core execution
    subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-c",
            "import sys; sys.modules['numpy']=None; import proofline; "
            "p = proofline.auto_optimize_operator({'mode': 'family', 'family': 'gemm'}, 'h100'); "
            "assert p['n_surviving'] >= 2; "
            "s = proofline.synthesize_einsum_kernel('ijk,jr,kr->ir', {'i': 32, 'j': 32, 'k': 32, 'r': 8}, 'h100'); "
            "assert s['ast_syntax_valid'] is True; "
            "e = proofline.discover_egraph_from_expr('A @ B + A @ C', {'A':{'shape':[16,32]},'B':{'shape':[32,16],'const':True},'C':{'shape':[32,16],'const':True}}, 'h100'); "
            "assert e['numerical_equivalence_witness']['verified'] is True",
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
