"""Zero-GPU & CPU-verified tests for Proofline v2.3 Option C:
Accuracy-Speedup Pareto, Mixed-Precision Knapsack, AutoOpt v2.3, CUDA/CuTe Arch Codegen,
FX-to-Triton Fused Subgraph Codegen, CLI, MCP (19 tools), Zero-NumPy, and Lazy-Import Hygiene.
"""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

import proofline
from proofline.accuracy_pareto import (
    PARETO_OP_FAMILIES,
    analyze_operator_pareto,
    format_pareto_report,
    solve_mixed_precision_pareto,
)
from proofline.devices import GPU_PRESETS, dtype_bytes
from proofline.kernel_forge import synthesize_kernel_scaffold
from proofline.mcp_server import handle_mcp_message
from proofline.op_autoopt import (
    MultiFactorCalibrator,
    OperatorOptSession,
    auto_optimize_operator,
    compile_and_extract_ptx_evidence,
    mutate_kernel_from_evidence,
)
from proofline.precision import PrecisionSpec, precision_pareto_sweep
from proofline.subcommands import KNOWN_SUBCOMMANDS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _run_py(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-E", "-s", "-X", "utf8", "-B", *args],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        check=True,
    )


# ---------------------------------------------------------------------------
# 1. Hardware Throughput & Micro-Scaled Precision Red Lines
# ---------------------------------------------------------------------------


def test_v23_hardware_throughput_and_precision_microscaling() -> None:
    import torch
    import torch.nn as nn

    rtx5090 = GPU_PRESETS["rtx5090"]
    h100 = GPU_PRESETS["h100"]
    b200 = GPU_PRESETS["b200"]

    # Architectural peak_flops invariants
    assert rtx5090.peak_flops("fp16_accum") == pytest.approx(2.0 * rtx5090.F)
    assert h100.peak_flops("fp16_accum") == pytest.approx(h100.F)
    assert b200.peak_flops("nvfp4") == pytest.approx(b200.F_fp4)
    assert h100.peak_flops("nvfp4") == pytest.approx(h100.F_fp8)

    # Exact micro-scaled dtype_bytes (including OCP/NVIDIA block scale metadata)
    assert dtype_bytes("fp8_block") == pytest.approx(1.03125)
    assert dtype_bytes("mxfp8") == pytest.approx(1.03125)
    assert dtype_bytes("mxfp6") == pytest.approx(0.78125)
    assert dtype_bytes("nvfp4") == pytest.approx(0.5625)
    assert dtype_bytes("mxfp4") == pytest.approx(0.53125)

    # PrecisionSpec micro-scaling: MUST NOT double-count scale overhead
    assert PrecisionSpec("fp8_block").weight_bytes_per_elem() == pytest.approx(1.03125)
    assert PrecisionSpec("fp8_block").act_bytes_per_elem() == pytest.approx(1.03125)
    assert PrecisionSpec("mxfp8").weight_bytes_per_elem() == pytest.approx(1.03125)
    assert PrecisionSpec("mxfp6").weight_bytes_per_elem() == pytest.approx(0.78125)
    assert PrecisionSpec("nvfp4").weight_bytes_per_elem() == pytest.approx(0.5625)
    assert PrecisionSpec("mxfp4").weight_bytes_per_elem() == pytest.approx(0.53125)
    assert PrecisionSpec("fp16_accum").weight_bytes_per_elem() == pytest.approx(2.0)
    assert PrecisionSpec("fp16_accum").act_bytes_per_elem() == pytest.approx(2.0)
    assert PrecisionSpec("w4a8", group_size=128).weight_bytes_per_elem() == pytest.approx(0.5 + 2.0 / 128.0)
    assert PrecisionSpec("w4a8", group_size=128).act_bytes_per_elem() <= 1.05

    # Legacy PrecisionSpec backward compatibility
    assert PrecisionSpec("int4", group_size=128).weight_bytes_per_elem() == pytest.approx(0.5 + 2.0 / 128.0)
    assert PrecisionSpec("int4", group_size=128).act_bytes_per_elem() == pytest.approx(2.0)
    assert PrecisionSpec("fp8", group_size=128).weight_bytes_per_elem() == pytest.approx(1.0 + 2.0 / 128.0)
    assert PrecisionSpec("bf16", sparse_24=True).weight_bytes_per_elem() == pytest.approx(1.125)

    # Convenience wrapper `precision_pareto_sweep` delegates cleanly
    torch.manual_seed(0)
    tiny = nn.Sequential(nn.Linear(32, 64, bias=False), nn.SiLU(), nn.Linear(64, 32, bias=False))
    rep = precision_pareto_sweep(tiny, torch.randn(4, 32), "h100", max_rel_error=5e-2)
    assert rep["kind"] == "mixed_precision_pareto"
    assert rep["requested_budget"]["feasible"] is True
    json.dumps(rep, allow_nan=False)


# ---------------------------------------------------------------------------
# 2. Phase A: Cliffs, Bottleneck Regimes, Outliers, 9 Families & Validation
# ---------------------------------------------------------------------------


def test_v23_phase_a_cliffs_regimes_outliers_and_all_families() -> None:
    # 1. 100% overflow & conditioning cliff recall
    r_70k = analyze_operator_pareto("gemm", "h100", m=256, n=4096, k=4096, input_bound=70000.0)
    blocked_70k = {c["recipe_id"] for c in r_70k["cliff_rejected"]}
    frontier_70k = {p["recipe_id"] for p in r_70k["pareto_frontier"]}
    assert {"fp16_fp32acc", "fp16_fp16acc", "fp8_e4m3_tensor"} <= blocked_70k
    assert blocked_70k.isdisjoint(frontier_70k)
    for c in r_70k["cliff_rejected"]:
        assert c["overflow_risk"] is True and len(c["cliff_reasons"]) >= 1

    r_600 = analyze_operator_pareto("gemm", "h100", m=256, n=4096, k=4096, input_bound=600.0)
    blocked_600 = {c["recipe_id"] for c in r_600["cliff_rejected"]}
    assert "fp8_e4m3_tensor" in blocked_600
    safe_600 = {p["recipe_id"] for p in r_600["all_recipes"] if not p["overflow_risk"]}
    assert {"bf16_fp32acc", "fp8_e4m3_block128"} <= safe_600

    r_conv = analyze_operator_pareto(
        "conv2d", "h100", c_in=128, c_out=128, h=32, w=32, kernel_size=3, input_bound=3.0
    )
    blocked_conv = {c["recipe_id"] for c in r_conv["cliff_rejected"]}
    assert "bf16_winograd_f4x4" in blocked_conv
    safe_conv = {p["recipe_id"] for p in r_conv["all_recipes"] if not p["overflow_risk"]}
    assert {"bf16_winograd_f2x2", "fp32_winograd_f4x4"} <= safe_conv

    # FP16-accum blocked whenever K * b^2 overflows FP16 (65504)
    r_kb2 = analyze_operator_pareto("gemm", "rtx5090", m=4096, n=4096, k=4096, input_bound=6.0)
    blocked_kb2 = {c["recipe_id"] for c in r_kb2["cliff_rejected"]}
    assert "fp16_fp16acc" in blocked_kb2

    # 2. Bottleneck-aware speedup regimes
    # RTX 5090 compute-bound GEMM at safe unit-bound picks fp16_fp16acc (2x vs BF16) at eps <= 1e-2
    r_5090 = analyze_operator_pareto(
        "gemm", "rtx5090", m=4096, n=4096, k=4096, input_bound=1.0, max_rel_error=1e-2
    )
    req_5090 = r_5090["requested_budget"]
    assert req_5090["feasible"] is True
    assert req_5090["recommended_recipe_id"] == "fp16_fp16acc"
    assert req_5090["speedup_vs_bf16_x"] == pytest.approx(2.0, abs=0.05)
    assert req_5090["binding"] == "compute"

    # B200 compute-bound GEMM picks nvfp4_b16 (~3.8x vs BF16) at eps <= 1.5e-1
    r_b200 = analyze_operator_pareto(
        "gemm", "b200", m=4096, n=4096, k=4096, input_bound=3.0, max_rel_error=1.5e-1
    )
    req_b200 = r_b200["requested_budget"]
    assert req_b200["feasible"] is True
    assert req_b200["recommended_recipe_id"] == "nvfp4_b16"
    assert 3.5 <= req_b200["speedup_vs_bf16_x"] <= 4.1
    assert req_b200["binding"] == "compute"

    # H100 memory-bound decode GEMM (m=1) picks w4a16_g128 (~3.7x vs BF16), NOT fp16_fp16acc
    r_dec = analyze_operator_pareto(
        "gemm", "h100", m=1, n=4096, k=4096, input_bound=3.0, max_rel_error=1.5e-1
    )
    req_dec = r_dec["requested_budget"]
    assert req_dec["feasible"] is True
    assert req_dec["recommended_recipe_id"] == "w4a16_g128"
    assert req_dec["recommended_recipe_id"] != "fp16_fp16acc"
    assert 3.4 <= req_dec["speedup_vs_bf16_x"] <= 4.0
    assert req_dec["binding"] == "memory"

    # 3. High-outlier regime (outlier_ratio=20.0)
    r_out = analyze_operator_pareto(
        "gemm", "h100", m=256, n=4096, k=4096, input_bound=6.0, outlier_ratio=20.0
    )
    by_id = {p["recipe_id"]: p for p in r_out["all_recipes"]}
    assert by_id["fp8_e4m3_block128"]["typical_rms_rel_err"] < by_id["fp8_e4m3_tensor"]["typical_rms_rel_err"]
    assert by_id["nvfp4_b16_hadamard"]["typical_rms_rel_err"] < by_id["nvfp4_b16"]["typical_rms_rel_err"]

    # 4. All 9 operator families run with verify_cpu=False, strict JSON finiteness, and reporting
    assert len(PARETO_OP_FAMILIES) == 9
    for fam in PARETO_OP_FAMILIES:
        rep = analyze_operator_pareto(fam, "h100", verify_cpu=False, min_sqnr_db=30.0)
        json.dumps(rep, allow_nan=False)
        assert rep["kind"] == "operator_accuracy_pareto"
        assert rep["op_family"] == fam
        assert rep["n_pareto_points"] >= 1
        assert rep["requested_budget"] is not None
        assert "Proofline Accuracy-Speedup Pareto" in format_pareto_report(rep)

    # verify_cpu=True on gemm, attention, rmsnorm, softmax, conv2d + error_mode coverage
    for fam in ("gemm", "attention", "rmsnorm", "softmax", "conv2d"):
        rep_cpu = analyze_operator_pareto(
            fam, "h100", verify_cpu=True, error_mode="empirical_rms", input_bound=2.0
        )
        json.dumps(rep_cpu, allow_nan=False)
        assert rep_cpu["n_pareto_points"] >= 1
        assert all(p["empirical_cpu"] is not None for p in rep_cpu["all_recipes"])

    rep_wc = analyze_operator_pareto("gemm", "h100", error_mode="worst_case", input_bound=2.0)
    assert rep_wc["error_mode"] == "worst_case" and rep_wc["n_pareto_points"] >= 1

    # 5. Strict validation guards
    for bad_kwargs in (
        {"op_family": "unknown_op"},
        {"op_family": "gemm", "gpu": "2xh100"},
        {"op_family": "gemm", "input_bound": True},
        {"op_family": "gemm", "input_bound": 0.0},
        {"op_family": "gemm", "input_bound": float("nan")},
        {"op_family": "gemm", "input_bound": float("inf")},
        {"op_family": "gemm", "outlier_ratio": 0.5},
        {"op_family": "gemm", "max_rel_error": -0.01},
        {"op_family": "gemm", "error_mode": "bogus_mode"},
        {"op_family": "gemm", "verify_cpu": 1},
        {"op_family": "gemm", "m": True},
    ):
        with pytest.raises(ValueError):
            analyze_operator_pareto(**bad_kwargs)


# ---------------------------------------------------------------------------
# 3. Phase A: Whole-Model Mixed-Precision Knapsack + Weight-Tied Multi-Call
# ---------------------------------------------------------------------------


def test_v23_phase_a_mixed_precision_and_weight_tied_layers() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(42)

    class HeteroResMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sens_in = nn.Linear(512, 512, bias=False)
            self.heavy1 = nn.Linear(512, 4096, bias=False)
            self.heavy2 = nn.Linear(4096, 512, bias=False)
            self.sens_out = nn.Linear(512, 512, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.sens_in(x)
            h = h + 0.04 * self.heavy2(F.silu(self.heavy1(h)))
            return self.sens_out(h)

    model = HeteroResMLP()
    x = torch.randn(4, 512)
    eps = 5e-3
    mp = solve_mixed_precision_pareto(model, x, "h100", max_rel_error=eps, verify_end_to_end_cpu=True)
    json.dumps(mp, allow_nan=False)
    assert mp["kind"] == "mixed_precision_pareto"
    req = mp["requested_budget"]
    assert req is not None and req["feasible"] is True
    assert req["best_uniform_us"] is not None
    # Mixed-precision MUST be strictly faster than best uniform precision AND meet CPU E2E error <= eps
    assert req["t_total_us"] < req["best_uniform_us"]
    assert req["mixed_vs_uniform_speedup_x"] > 1.0
    assert req["measured_e2e_cpu"] is not None
    assert req["measured_e2e_cpu"]["rms_rel_err"] <= eps
    assert "Proofline Mixed-Precision Pareto" in format_pareto_report(mp)

    # Weight-tied multi-call layer test: same Linear called 4x in one forward pass
    class WeightTiedLoop(nn.Module):
        def __init__(self, steps: int) -> None:
            super().__init__()
            self.steps = steps
            self.shared = nn.Linear(512, 512, bias=False)
            with torch.no_grad():
                self.shared.weight.mul_(0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for _ in range(self.steps):
                h = h + 0.25 * F.silu(self.shared(h))
            return h

    torch.manual_seed(7)
    m1 = WeightTiedLoop(steps=1)
    m4 = WeightTiedLoop(steps=4)
    m4.shared.load_state_dict(m1.shared.state_dict())
    x_loop = torch.randn(128, 512)

    mp1 = solve_mixed_precision_pareto(m1, x_loop, "rtx5090", max_rel_error=5e-2, verify_end_to_end_cpu=True)
    mp4 = solve_mixed_precision_pareto(m4, x_loop, "rtx5090", max_rel_error=5e-2, verify_end_to_end_cpu=True)
    assert mp1["n_layers"] == 1 and mp4["n_layers"] == 1
    assert mp4["layers"][0]["call_count"] == 4
    assert mp1["layers"][0]["call_count"] == 1
    assert mp4["fp32_total_us"] == pytest.approx(4.0 * mp1["fp32_total_us"], rel=0.02)
    assert mp4["requested_budget"]["feasible"] is True
    assert mp4["requested_budget"]["measured_e2e_cpu"]["rms_rel_err"] <= 5e-2


# ---------------------------------------------------------------------------
# 4. Phase B: Kernel Forge Arch Codegen & mutate_kernel_from_evidence Diffs
# ---------------------------------------------------------------------------


def test_v23_phase_b_kernel_forge_cuda_arches_and_mutate_diff() -> None:
    # 1. Hopper sm90, Blackwell sm100, Ampere sm80 CUDA/CuTe codegen
    sc_h100 = synthesize_kernel_scaffold("gemm", "h100", backend="cuda", dtype="bf16")
    code_h100 = sc_h100["code"]
    assert sc_h100["arch"] == "sm90"
    for tok in ("wgmma", "setmaxnreg", "CUtensorMap"):
        assert tok in code_h100, f"Hopper sm90 scaffold missing {tok}"

    sc_b200 = synthesize_kernel_scaffold("gemm", "b200", backend="cuda", dtype="nvfp4")
    code_b200 = sc_b200["code"]
    assert sc_b200["arch"] == "sm100"
    for tok in ("tcgen05", "TMEM", "__cluster_dims__", "mxf4nvf4"):
        assert tok in code_b200, f"Blackwell sm100 scaffold missing {tok}"

    sc_a100 = synthesize_kernel_scaffold("gemm", "a100", backend="cuda", dtype="bf16")
    code_a100 = sc_a100["code"]
    assert sc_a100["arch"] == "sm80"
    for tok in ("cp.async", "mma.sync"):
        assert tok in code_a100, f"Ampere sm80 scaffold missing {tok}"

    # GeForce/Workstation Blackwell sm120 (RTX 5090) MUST NOT emit datacenter tcgen05/TMEM/setmaxnreg
    sc_5090 = synthesize_kernel_scaffold("gemm", "rtx5090", backend="cuda", dtype="nvfp4")
    code_5090 = sc_5090["code"]
    assert sc_5090["arch"] == "sm120"
    assert "mma.sync.aligned.block_scale.m16n8k64" in code_5090
    assert "CUtensorMap" in code_5090
    for forbidden in ("tcgen05", "TMEM", "setmaxnreg"):
        assert forbidden not in code_5090, f"sm120 scaffold falsely emitted {forbidden}"

    # fp32_accum=False static audit accurately reports has_fp32_accumulation=False
    sc_fp16acc = synthesize_kernel_scaffold("gemm", "h100", backend="triton", config_overrides={"fp32_accum": False})
    assert sc_fp16acc["static_audit"]["ast_syntax_valid"] is True
    assert sc_fp16acc["static_audit"]["has_fp32_accumulation"] is False

    # 2. mutate_kernel_from_evidence parameter propagation diff test
    # Use eager_triton_python so UPGRADE_LAUNCH fires consistently and every mutated knob must propagate into emitted Triton code.
    spec = {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096}
    base_cfg = {
        "strategy": "solver_optimal_triton",
        "backend": "triton",
        "launch_mode": "eager_triton_python",
        "max_regs_per_thread": 128,
        "BLOCK_M": 128,
        "BLOCK_N": 128,
        "BLOCK_K": 64,
        "num_warps": 4,
        "num_stages": 3,
        "split_k": 1,
        "swizzle_xor": True,
        "fp32_accum": True,
        "allow_tf32": True,
        "fast_math_sfu": False,
        "persistent": False,
        "vectorize_128b": False,
    }
    base_res = mutate_kernel_from_evidence(spec, base_cfg, "h100", floor_us=5.0, measured_us=25.0)
    base_code = base_res["code"]
    assert base_code is not None and len(base_res["applied_changes"]) >= 1
    ast.parse(base_code)

    knob_deltas = [
        ("BLOCK_M", {"BLOCK_M": 64}),
        ("num_stages", {"num_stages": 5}),
        ("split_k", {"split_k": 4}),
        ("allow_tf32=False", {"allow_tf32": False}),
        ("fp32_accum=False", {"fp32_accum": False}),
        ("fast_math_sfu=True", {"fast_math_sfu": True}),
        ("persistent=True", {"persistent": True}),
        ("vectorize_128b=True", {"vectorize_128b": True}),
    ]
    for label, delta in knob_deltas:
        mut_res = mutate_kernel_from_evidence(
            spec, {**base_cfg, **delta}, "h100", floor_us=5.0, measured_us=25.0
        )
        mut_code = mut_res["code"]
        assert mut_code is not None, f"Knob {label} returned no code"
        ast.parse(mut_code)
        assert mut_code != base_code, f"Knob {label} failed to propagate into emitted Triton code!"

    # Also verify direct evidence-driven mutations (ptxas spill, TF32 parity error, wave tail, unvec SASS) change emitted code
    ptxas_spill = (
        "ptxas info : Compiling entry function 'gemm_k' for 'sm_90'\n"
        "ptxas info : Used 168 registers, 256 bytes stack frame, 64 bytes spill stores, 64 bytes spill loads\n"
    )
    sass_unvec = "\n".join(f"/*{i:04x}*/ LDG.E R{i % 8}, [R8+{i * 4}] ;" for i in range(20))
    for ev_label, ev_kw in (
        ("ptxas_spill", {"ptxas_log": ptxas_spill}),
        ("tf32_parity", {"error_report": {"root_cause_classification": "TF32_MANTISSA_TRUNCATION"}}),
        ("wave_tail", {"schedule_hint": {"sm_wave_efficiency": 0.45}}),
        ("sass_unvec", {"sass_dump": sass_unvec}),
    ):
        ev_res = mutate_kernel_from_evidence(spec, base_cfg, "h100", floor_us=5.0, measured_us=25.0, **ev_kw)
        assert ev_res["code"] is not None, f"Evidence {ev_label} emitted no code"
        ast.parse(ev_res["code"])
        assert ev_res["code"] != base_code, f"Evidence {ev_label} did not alter emitted Triton code!"


# ---------------------------------------------------------------------------
# 5. Phase B: MultiFactorCalibrator, Surrogate Neighbors, Pareto-AutoOpt, ptxas
# ---------------------------------------------------------------------------


def test_v23_phase_b_multifactor_calibrator_neighbors_pareto_autoopt_and_ptxas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    # 1. MultiFactorCalibrator beats 1-scalar median on mixed compute+memory+L2+launch trials
    true_a = (1.2, 2.5, 1.0, 3.0)
    synthetic_feats = [
        (40.0, 4.0, 1.0, 1.0),
        (5.0, 30.0, 2.0, 1.0),
        (2.0, 2.0, 1.0, 12.0),
        (25.0, 18.0, 4.0, 2.0),
        (60.0, 6.0, 1.5, 1.5),
        (6.0, 45.0, 5.0, 1.0),
        (3.0, 3.0, 2.0, 20.0),
        (18.0, 14.0, 8.0, 4.0),
        (35.0, 12.0, 3.0, 6.0),
        (10.0, 24.0, 6.0, 8.0),
    ]
    trials = []
    for tc, tm, tl2, tla in synthetic_feats:
        y = max(true_a[0] * tc, true_a[1] * tm + true_a[2] * tl2) + true_a[3] * tla
        trials.append(
            {
                "t_compute_us": tc,
                "t_memory_us": tm,
                "t_l2_us": tl2,
                "t_launch_us": tla,
                "measured_us": y,
            }
        )

    cal = MultiFactorCalibrator()
    fit_res = cal.fit(trials)
    loo_4f = cal.loo_mape(trials)
    # Compare against 1-scalar median LOO-MAPE
    scalar_errs = []
    for i in range(len(trials)):
        train_ratios = sorted(
            t["measured_us"] / max(max(t["t_compute_us"], t["t_memory_us"] + t["t_l2_us"]) + t["t_launch_us"], 1e-9)
            for j, t in enumerate(trials)
            if j != i
        )
        med = train_ratios[len(train_ratios) // 2]
        ti = trials[i]
        pred = med * (max(ti["t_compute_us"], ti["t_memory_us"] + ti["t_l2_us"]) + ti["t_launch_us"])
        scalar_errs.append(abs(pred - ti["measured_us"]) / ti["measured_us"] * 100.0)
    loo_scalar = sum(scalar_errs) / len(scalar_errs)
    assert fit_res is not None and fit_res["n_samples"] == len(trials)
    assert loo_4f is not None and loo_4f < loo_scalar
    # Serialization round-trip preserves predictions
    cal_rt = MultiFactorCalibrator.from_dict(cal.to_dict())
    assert cal_rt.predict(trials[0]) == pytest.approx(cal.predict(trials[0]), rel=1e-3)

    # 2. OperatorOptSession surrogate neighbor generation + calibration metadata
    st_path = tmp_path / "sess_v23.json"
    spec = {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096}
    sess = OperatorOptSession.create(
        st_path, spec, "h100", dtype="bf16", target_efficiency=0.98, max_rounds=12, patience=6, max_rel_error=5e-2
    )
    assert sess.state.get("accuracy_pareto_summary") is not None

    # Exhaust initial pending candidates with suboptimal measured times so stop_status == CONTINUE
    floor_us = float(sess.state["model_floor_us"])
    initial_ids = list(sess.state["candidates"].keys())
    for idx, cid in enumerate(initial_ids):
        sess.record_trial(cid, floor_us * (2.6 - 0.05 * idx), parity_passed=True, max_abs_diff=1e-4)

    cal_state = sess.state["calibration"]
    for req_key in ("ratios", "scale_factor", "loo_mape_pct", "model_type", "factors", "loo_mape_4factor_pct", "loo_mape_scalar_pct"):
        assert req_key in cal_state, f"Missing calibration key {req_key}"

    # Now pending count == 0 < batch_size=3 and winner exists -> MUST synthesize novel valid neighbor(s)
    n_before = len(sess.state["candidates"])
    prop = sess.propose_next_batch(batch_size=3, explore_neighbors=True)
    assert prop["stop_status"] == "CONTINUE"
    assert len(sess.state["candidates"]) > n_before
    assert len(prop["proposed_candidates"]) >= 1
    for nc in prop["proposed_candidates"]:
        if nc.get("code") and nc.get("backend") == "triton":
            ast.parse(nc["code"])

    # 3. auto_optimize_operator with max_rel_error=5e-2 injects error-feasible AST-valid Triton candidate
    plan = auto_optimize_operator(
        {"mode": "family", "family": "gemm", "m": 4096, "n": 4096, "k": 4096},
        "h100",
        dtype="bf16",
        max_rel_error=5e-2,
    )
    json.dumps(plan, allow_nan=False)
    assert plan.get("accuracy_pareto_summary") is not None
    pareto_cands = [
        c for c in plan["surviving_candidates"]
        if c["backend"] == "triton" and ("pareto" in c["strategy"] or "recipe_id" in c.get("config", {}))
    ]
    assert len(pareto_cands) >= 1
    for pc in pareto_cands:
        assert pc["code"]
        ast.parse(pc["code"])
    ast.parse(plan["bench_harness_code"])

    # 4. compile_and_extract_ptx_evidence graceful behavior (both normal and ptxas absent)
    sample_ptx = ".version 8.0\n.target sm_90\n.address_size 64\n.visible .entry noop() { ret; }\n"
    res_env = compile_and_extract_ptx_evidence(sample_ptx, gpu="h100")
    json.dumps(res_env, allow_nan=False)
    assert "available" in res_env

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    res_missing = compile_and_extract_ptx_evidence(sample_ptx, gpu="h100")
    assert res_missing["available"] is False
    assert res_missing["reason"] == "ptxas_not_found"


# ---------------------------------------------------------------------------
# 6. Phase B: FX-to-Triton Codegen Across 6 Real Fused Subgraphs
# ---------------------------------------------------------------------------


def test_v23_phase_b_fx_triton_codegen_six_subgraphs() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from proofline.fx_triton_codegen import format_fx_codegen_report, lower_fx_module_to_triton

    torch.manual_seed(123)

    # (1) Linear + Bias + SiLU
    class LinearBiasSiLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(64, 128, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.silu(self.fc(x))

    # (2) Linear + Residual + GELU
    class LinearResGELU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(64, 64, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.gelu(self.fc(x) + x)

    # (3) Residual + RMSNorm
    class ResidualRMSNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(64))

        def forward(self, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
            u = x + res
            inv = torch.rsqrt(torch.mean(u * u, dim=-1, keepdim=True) + 1e-6)
            return u * inv * self.weight

    # (4) SwiGLU Gated MLP
    class SwiGLUMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_gate = nn.Linear(64, 128, bias=False)
            self.w_up = nn.Linear(64, 128, bias=False)
            self.w_down = nn.Linear(128, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

    # (5) Linear + FP8 quant epilogue
    class LinearFP8Out(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(64, 128, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.silu(self.fc(x))

    # (6) Multi-layer TransformerBlock-like module with mixed_precision_plan
    class MiniTransformerMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(64)
            self.fc1 = nn.Linear(64, 128, bias=True)
            self.fc2 = nn.Linear(128, 64, bias=True)
            self.ln2 = nn.LayerNorm(64)
            self.fc3 = nn.Linear(64, 64, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x + self.fc2(F.silu(self.fc1(self.ln1(x))))
            return h + F.gelu(self.fc3(self.ln2(h)))

    x2d = torch.randn(16, 64)
    res2d = torch.randn(16, 64)
    x3d = torch.randn(2, 16, 64)

    tf_mod = MiniTransformerMLP()
    mp_plan = solve_mixed_precision_pareto(tf_mod, x3d, "h100", max_rel_error=5e-2)

    cases = [
        ("linear_bias_silu", LinearBiasSiLU(), x2d, {}),
        ("linear_res_gelu", LinearResGELU(), x2d, {}),
        ("residual_rmsnorm", ResidualRMSNorm(), (x2d, res2d), {}),
        ("swiglu_mlp", SwiGLUMLP(), x2d, {}),
        ("linear_fp8_epilogue", LinearFP8Out(), x2d, {"fuse_fp8_epilogue": True}),
        ("transformer_mixed_prec", tf_mod, x3d, {"mixed_precision_plan": mp_plan}),
    ]

    for name, mod, inp, kw in cases:
        rep = lower_fx_module_to_triton(mod, inp, gpu="h100", verify_cpu=True, **kw)
        json.dumps(rep, allow_nan=False)
        assert rep["kind"] == "fx_triton_codegen", f"{name}: unexpected kind"
        assert len(rep["kernels"]) >= 1, f"{name}: no kernels emitted"
        for k in rep["kernels"]:
            assert k["ast_valid"] is True, f"{name}/{k['kernel_id']}: ast_valid is False"
            ast.parse(k["triton_code"])
        ast.parse(rep["combined_code"])
        assert rep["summary"]["hbm_reduction_x"] > 1.0, f"{name}: HBM reduction <= 1.0x ({rep['summary']})"
        parity = rep["cpu_semantic_parity"]
        assert parity["verified"] is True, f"{name}: CPU semantic parity failed ({parity})"
        assert parity["max_abs_diff"] <= 1e-5, f"{name}: max_abs_diff={parity['max_abs_diff']} > 1e-5"
        assert len(format_fx_codegen_report(rep).strip()) > 0


# ---------------------------------------------------------------------------
# 7. CLI, MCP (19 Tools + jsonschema), Zero-NumPy, and Lazy-Import Hygiene
# ---------------------------------------------------------------------------


def test_v23_cli_mcp_19_tools_jsonschema_zero_numpy_and_lazy_import(tmp_path: Path) -> None:
    assert "pareto" in KNOWN_SUBCOMMANDS
    for sym in (
        "PARETO_OP_FAMILIES",
        "AccuracyRecipe",
        "analyze_operator_pareto",
        "solve_mixed_precision_pareto",
        "format_pareto_report",
        "lower_fx_module_to_triton",
        "format_fx_codegen_report",
        "precision_pareto_sweep",
        "MultiFactorCalibrator",
        "compile_and_extract_ptx_evidence",
    ):
        assert hasattr(proofline, sym), f"Missing lazy export proofline.{sym}"

    # 1. CLI round-trips
    qs_mlp = f"{REPO_ROOT / 'examples' / 'quickstart_models.py'}:mlp_block"

    p_op = _run_py(
        "-m", "proofline.cli", "pareto", "op", "gemm",
        "--gpu", "rtx5090", "--m", "4096", "--n", "4096", "--k", "4096",
        "--input-bound", "1.0", "--max-rel-error", "0.01", "--json",
    )
    op_json = json.loads(p_op.stdout)
    assert op_json["kind"] == "operator_accuracy_pareto"
    assert op_json["requested_budget"]["recommended_recipe_id"] == "fp16_fp16acc"

    p_mod = _run_py(
        "-m", "proofline.cli", "pareto", "module", qs_mlp,
        "--input", "1,16,512", "--gpu", "h100", "--max-rel-error", "0.05", "--json",
    )
    mod_json = json.loads(p_mod.stdout)
    assert mod_json["kind"] == "mixed_precision_pareto"
    assert mod_json["requested_budget"]["feasible"] is True

    fx_out = tmp_path / "fused_mlp_triton.py"
    p_fx = _run_py(
        "-m", "proofline.cli", "forge", "fx-codegen", qs_mlp,
        "--input", "1,16,512", "--gpu", "h100", "--out", str(fx_out), "--json",
    )
    fx_json = json.loads(p_fx.stdout)
    assert fx_json["kind"] == "fx_triton_codegen"
    assert fx_json["cpu_semantic_parity"]["verified"] is True
    assert fx_out.is_file()
    ast.parse(fx_out.read_text(encoding="utf-8"))

    p_ao = _run_py(
        "-m", "proofline.cli", "autoopt", "plan",
        "--mode", "family", "--family", "gemm", "--gpu", "h100",
        "--max-rel-error", "0.05", "--json",
    )
    ao_json = json.loads(p_ao.stdout)
    assert ao_json.get("accuracy_pareto_summary") is not None

    # 2. MCP: exactly 19 tools + proofline_pareto + forge(fx_codegen) + autoopt(max_rel_error) + strict rejection
    list_r = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    tools_map = {t["name"]: t for t in list_r["result"]["tools"]}
    assert len(tools_map) == 19
    assert "proofline_pareto" in tools_map

    r_pop = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 401,
            "method": "tools/call",
            "params": {
                "name": "proofline_pareto",
                "arguments": {"action": "operator", "op_family": "gemm", "gpu": "h100", "max_rel_error": 0.05},
            },
        }
    )
    assert r_pop["result"].get("isError") is not True, f"MCP pareto operator failed: {r_pop}"
    assert json.loads(r_pop["result"]["content"][0]["text"])["kind"] == "operator_accuracy_pareto"

    r_pmod = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 402,
            "method": "tools/call",
            "params": {
                "name": "proofline_pareto",
                "arguments": {"action": "module", "target": qs_mlp, "input_shape": "1,16,512", "gpu": "h100", "max_rel_error": 0.05},
            },
        }
    )
    assert r_pmod["result"].get("isError") is not True, f"MCP pareto module failed: {r_pmod}"
    assert json.loads(r_pmod["result"]["content"][0]["text"])["kind"] == "mixed_precision_pareto"

    r_ffx = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 403,
            "method": "tools/call",
            "params": {
                "name": "proofline_forge",
                "arguments": {"action": "fx_codegen", "target": qs_mlp, "input_shape": "1,16,512", "gpu": "h100"},
            },
        }
    )
    assert r_ffx["result"].get("isError") is not True, f"MCP forge fx_codegen failed: {r_ffx}"
    assert json.loads(r_ffx["result"]["content"][0]["text"])["kind"] == "fx_triton_codegen"

    r_ao = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 404,
            "method": "tools/call",
            "params": {
                "name": "proofline_autoopt",
                "arguments": {
                    "action": "plan",
                    "spec": {"mode": "family", "family": "gemm"},
                    "gpu": "h100",
                    "max_rel_error": 0.05,
                },
            },
        }
    )
    assert r_ao["result"].get("isError") is not True, f"MCP autoopt max_rel_error failed: {r_ao}"

    # Strict unknown-key, bool-as-num, and multi-GPU rejection
    for req_id, tool_name, bad_args in (
        (410, "proofline_pareto", {"action": "operator", "op_family": "gemm", "bogus": 1}),
        (411, "proofline_pareto", {"action": "operator", "op_family": "gemm", "gpu": "2xh100"}),
        (412, "proofline_pareto", {"action": "operator", "op_family": "gemm", "max_rel_error": True}),
        (413, "proofline_forge", {"action": "fx_codegen", "target": qs_mlp, "input_shape": "1,16,512", "bogus": 1}),
    ):
        r_bad = handle_mcp_message(
            {"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": tool_name, "arguments": bad_args}}
        )
        assert "error" in r_bad or r_bad["result"].get("isError") is True, f"Expected error for {req_id}: {r_bad}"

    # jsonschema validation (if installed)
    try:
        import jsonschema  # type: ignore[import-untyped]
    except ImportError:
        jsonschema = None
    if jsonschema is not None:
        schema_by_name = {t["name"]: t["inputSchema"] for t in tools_map.values()}
        jsonschema.validate(
            {"action": "operator", "op_family": "gemm", "gpu": "h100", "max_rel_error": 0.05},
            schema_by_name["proofline_pareto"],
        )
        jsonschema.validate(
            {"action": "module", "target": qs_mlp, "input_shape": "1,16,512", "gpu": "h100"},
            schema_by_name["proofline_pareto"],
        )
        jsonschema.validate(
            {"action": "fx_codegen", "target": qs_mlp, "input_shape": "1,16,512", "gpu": "h100"},
            schema_by_name["proofline_forge"],
        )
        jsonschema.validate(
            {"action": "plan", "spec": {"mode": "family", "family": "gemm"}, "gpu": "h100", "max_rel_error": 0.05},
            schema_by_name["proofline_autoopt"],
        )

    # 3. Zero-NumPy & Zero-Torch core execution + Lazy-Import hygiene
    hygiene_script = "\n".join(
        [
            "import sys, time",
            "sys.modules['numpy'] = None",
            "t0 = time.perf_counter()",
            "import proofline",
            "dt_ms = (time.perf_counter() - t0) * 1000.0",
            "for heavy in ('torch', 'z3', 'sympy'):",
            "    assert heavy not in sys.modules, f'{heavy} eagerly imported!'",
            "import proofline.fx_triton_codegen",
            "assert 'torch' not in sys.modules, 'fx_triton_codegen eagerly imported torch!'",
            "for fam in proofline.PARETO_OP_FAMILIES:",
            "    r = proofline.analyze_operator_pareto(fam, 'h100', verify_cpu=False)",
            "    assert r['n_pareto_points'] >= 1",
            "assert 'torch' not in sys.modules, 'analyze_operator_pareto(verify_cpu=False) imported torch!'",
            "p = proofline.auto_optimize_operator({'mode': 'family', 'family': 'gemm'}, 'h100', max_rel_error=0.05)",
            "assert p['n_surviving'] >= 2",
            "assert dt_ms < 500.0, f'slow import: {dt_ms:.1f}ms'",
        ]
    )
    _run_py("-c", hygiene_script)
