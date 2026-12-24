"""Phase 2C tests: K-Tier Log-MAP L2 calibrator, Tri-State gate, Hockney/K-tier curves, and profile I/O."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from proofline._native import calibration as native_cal
from proofline.compiler.tuning.calibration import (
    _HAS_NATIVE_KTIER,
    FitOptions,
    KTierCalibrator,
    MultiFactorCalibrator,
    ProgramDemand,
    StepDemand,
    gpu_memory_tiers,
    step_from_hierarchy,
)
from proofline.hardware.calibrate import (
    fit_hockney_saturation,
    fit_ktier_bandwidth_curve,
    load_profile,
    load_profile_calibration,
    save_profile,
)
from proofline.hardware.devices import GPU, GPU_PRESETS
from proofline.hardware.memory_tier import MemoryTier, cpu_cache_tiers
from proofline.hardware.profiles import (
    decode_l2_calibration,
    decode_memory_tiers,
    encode_memory_tiers,
)


def _synthetic_multi_regime_dataset() -> tuple[list[ProgramDemand], list[float], list[float]]:
    """Deterministic 10-group, 30-sample multi-regime dataset spanning compute, DRAM, L2, launch, span."""
    true_theta = [
        math.log(1.28),
        math.log(1.14),
        math.log(1.22),
        math.log(1.06),
        math.log(0.88),
    ]
    truth = KTierCalibrator(theta=true_theta, sigma_res=0.0, use_native=False)

    # (group_id, t_comp, t_l2, t_dram, launches, t_span, t_red)
    specs = [
        ("g0_comp", 80.0, 4.0, 3.0, 1.0, 1.0, 0.0),
        ("g0_comp", 55.0, 6.0, 4.0, 1.0, 1.5, 0.0),
        ("g0_comp", 40.0, 3.0, 2.0, 2.0, 1.0, 0.0),
        ("g1_dram", 3.0, 8.0, 65.0, 1.0, 2.0, 0.0),
        ("g1_dram", 5.0, 10.0, 42.0, 1.0, 1.5, 0.0),
        ("g1_dram", 4.0, 6.0, 90.0, 2.0, 2.5, 0.0),
        ("g2_l2", 4.0, 38.0, 2.0, 1.0, 1.0, 0.0),
        ("g2_l2", 3.0, 24.0, 1.5, 1.0, 0.8, 0.0),
        ("g2_l2", 5.0, 52.0, 3.0, 2.0, 1.2, 0.0),
        ("g3_launch", 0.8, 1.2, 0.5, 8.0, 0.4, 0.0),
        ("g3_launch", 1.0, 1.5, 0.8, 12.0, 0.5, 0.0),
        ("g3_launch", 0.5, 0.8, 0.4, 5.0, 0.3, 0.0),
        ("g4_span", 2.0, 3.0, 2.0, 1.0, 26.0, 0.0),
        ("g4_span", 2.5, 4.0, 2.5, 1.0, 38.0, 0.0),
        ("g4_span", 1.5, 2.0, 1.5, 1.0, 18.0, 0.0),
        ("g5_mixed_cm", 32.0, 10.0, 30.0, 1.0, 4.0, 0.0),
        ("g5_mixed_cm", 22.0, 8.0, 25.0, 2.0, 3.0, 0.0),
        ("g5_mixed_cm", 45.0, 14.0, 40.0, 1.0, 5.0, 0.0),
        ("g6_splitk", 18.0, 16.0, 12.0, 2.0, 3.0, 4.5),
        ("g6_splitk", 28.0, 20.0, 18.0, 2.0, 4.0, 6.0),
        ("g6_splitk", 12.0, 14.0, 8.0, 2.0, 2.0, 3.0),
        ("g7_chain", 14.0, 18.0, 15.0, 3.0, 6.0, 0.0),
        ("g7_chain", 10.0, 12.0, 10.0, 4.0, 4.0, 0.0),
        ("g7_chain", 20.0, 24.0, 20.0, 2.0, 8.0, 0.0),
        ("g8_small", 6.0, 7.0, 1.0, 2.0, 2.0, 0.0),
        ("g8_small", 9.0, 8.0, 2.0, 1.0, 3.0, 0.0),
        ("g8_small", 4.0, 5.0, 1.0, 3.0, 1.5, 0.0),
        ("g9_large", 120.0, 30.0, 110.0, 2.0, 12.0, 0.0),
        ("g9_large", 95.0, 25.0, 85.0, 1.0, 9.0, 0.0),
        ("g9_large", 150.0, 40.0, 130.0, 3.0, 15.0, 0.0),
    ]
    programs: list[ProgramDemand] = []
    observed: list[float] = []
    for idx, (gid, tc, tl2, tdr, nl, ts, tred) in enumerate(specs):
        step = StepDemand(
            t_compute_us=tc,
            tier_t_us=(0.0, tl2, tdr, 0.0),
            t_span_us=ts,
            t_reduction_us=tred,
            launches=nl,
            launch_base_us=1.2,
        )
        prog = ProgramDemand(steps=(step,), group_id=gid)
        # Small deterministic +/-2% perturbation across samples to test noise robustness.
        noise = 1.0 + 0.02 * math.sin(idx * 1.7)
        programs.append(prog)
        observed.append(truth.predict(prog) * noise)
    return programs, observed, true_theta


def test_zero_numpy_compatibility_for_ktier_and_multifactor() -> None:
    """Both KTierCalibrator and MultiFactorCalibrator must run without NumPy installed."""
    code = (
        "import sys; sys.modules['numpy'] = None; "
        "from proofline.compiler.tuning.calibration import "
        "KTierCalibrator, MultiFactorCalibrator, ProgramDemand, StepDemand; "
        "c = KTierCalibrator(use_native=False); "
        "p = ProgramDemand(steps=(StepDemand(t_compute_us=20.0, tier_t_us=(0.0, 4.0, 10.0, 0.0)),), group_id='g'); "
        "assert c.predict(p) > 20.0; "
        "m = MultiFactorCalibrator(); "
        "assert m.predict((10.0, 5.0, 1.0, 1.0)) > 10.0"
    )
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-c", code],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


def test_ktier_log_map_fit_laplace_covariance_and_group_loo() -> None:
    programs, observed, true_theta = _synthetic_multi_regime_dataset()
    cal = KTierCalibrator(options=FitOptions(reg_lambda=0.01), use_native=False)
    report = cal.fit(programs, observed)

    assert report["converged"] is True
    assert report["n_samples"] == len(programs)
    assert report["n_groups"] == 10
    assert report["train_mape_pct"] < 3.0
    assert report["group_loo_mape_pct"] < 4.0
    assert cal.group_loo_mape(programs, observed) == pytest.approx(report["group_loo_mape_pct"], abs=0.02)

    # Parameter recovery within regularization shrinkage tolerance.
    for est, truth in zip(cal.theta, true_theta):
        assert abs(math.exp(est) - math.exp(truth)) < 0.08

    # Laplace covariance must be symmetric and have nonnegative diagonal variances.
    cov = cal.cov
    assert len(cov) == 25
    for i in range(5):
        assert cov[i * 5 + i] >= 0.0
        for j in range(5):
            assert cov[i * 5 + j] == pytest.approx(cov[j * 5 + i], rel=1e-9, abs=1e-12)

    # Serialization round-trip preserves exact predictions and uncertainty.
    restored = KTierCalibrator.from_dict(cal.to_dict(), use_native=False)
    for prog in programs[:5]:
        p1 = cal.predict_with_uncertainty(prog)
        p2 = restored.predict_with_uncertainty(prog)
        assert p1.us == pytest.approx(p2.us, rel=1e-12)
        assert p1.log_sigma == pytest.approx(p2.log_sigma, rel=1e-12)


def test_ktier_native_and_python_exact_parity() -> None:
    """When native Phase 2C symbols are compiled in, C++ and pure-Python paths must agree to <1e-7."""
    if not _HAS_NATIVE_KTIER:
        pytest.skip("native extension predates Phase 2C rebuild")

    programs, observed, _ = _synthetic_multi_regime_dataset()
    opts = FitOptions(reg_lambda=0.03)
    py_cal = KTierCalibrator(options=opts, use_native=False)
    cpp_cal = KTierCalibrator(options=opts, use_native=True)

    py_rep = py_cal.fit(programs, observed)
    cpp_rep = cpp_cal.fit(programs, observed)

    assert cpp_rep["converged"] == py_rep["converged"]
    assert cpp_rep["n_samples"] == py_rep["n_samples"]
    assert cpp_rep["n_groups"] == py_rep["n_groups"]
    for a, b in zip(py_cal.theta, cpp_cal.theta):
        assert a == pytest.approx(b, rel=1e-7, abs=1e-8)
    for a, b in zip(py_cal.cov, cpp_cal.cov):
        assert a == pytest.approx(b, rel=1e-6, abs=1e-8)
    assert py_cal.sigma_res == pytest.approx(cpp_cal.sigma_res, rel=1e-7, abs=1e-8)
    assert py_cal.group_loo_mape_pct == pytest.approx(cpp_cal.group_loo_mape_pct, rel=1e-6, abs=1e-6)

    for i in range(0, len(programs) - 1, 3):
        p_py = py_cal.predict_with_uncertainty(programs[i])
        p_cpp = cpp_cal.predict_with_uncertainty(programs[i])
        assert p_py.us == pytest.approx(p_cpp.us, rel=1e-9, abs=1e-9)
        assert p_py.log_sigma == pytest.approx(p_cpp.log_sigma, rel=1e-7, abs=1e-9)
        c_py = py_cal.compare_vs_reference(programs[i], programs[i + 1], z_threshold=1.0)
        c_cpp = cpp_cal.compare_vs_reference(programs[i], programs[i + 1], z_threshold=1.0)
        assert c_py.action == c_cpp.action
        assert c_py.pred_speedup == pytest.approx(c_cpp.pred_speedup, rel=1e-9)
        assert c_py.paired_log_sigma == pytest.approx(c_cpp.paired_log_sigma, rel=1e-7)


def test_tristate_uncertainty_gate_and_monotonicity() -> None:
    cal = KTierCalibrator(sigma_res=0.1533, use_native=False)
    ref = ProgramDemand(steps=(StepDemand(t_compute_us=50.0, tier_t_us=(0.0, 5.0, 5.0, 0.0), launches=2.0),))
    big_win = ProgramDemand(steps=(StepDemand(t_compute_us=18.0, tier_t_us=(0.0, 3.0, 3.0, 0.0), launches=1.0),))
    borderline = ProgramDemand(steps=(StepDemand(t_compute_us=46.0, tier_t_us=(0.0, 5.0, 5.0, 0.0), launches=2.0),))
    regression = ProgramDemand(steps=(StepDemand(t_compute_us=85.0, tier_t_us=(0.0, 8.0, 8.0, 0.0), launches=2.0),))

    r_win = cal.compare_vs_reference(ref, big_win, z_threshold=1.0)
    r_mid = cal.compare_vs_reference(ref, borderline, z_threshold=1.0)
    r_loss = cal.compare_vs_reference(ref, regression, z_threshold=1.0)

    assert r_win.action == "accept"
    assert r_mid.action == "probe_recommended"
    assert r_loss.action == "reject"

    # Required gain grows monotonically with z_threshold.
    r_z1 = cal.compare_vs_reference(ref, big_win, z_threshold=1.0)
    r_z2 = cal.compare_vs_reference(ref, big_win, z_threshold=2.0)
    assert r_z2.effective_min_gain > r_z1.effective_min_gain > 0.10


def test_step_from_hierarchy_gpu_cpu_and_apple_tiers_and_l1_floor() -> None:
    # 1. GPU hierarchy (4 MB L2, 1120 GB/s L2, 448 GB/s HBM, 46 SMs)
    gpu = GPU(
        name="test-gpu",
        F=1e14,
        BW=448e9,
        t=5e-6,
        tau_graph=1e-6,
        sram_bytes=4e6,
        l2_bw_gbs=1120.0,
        sm_count=46,
        arch="sm86",
        vram_gb=8.0,
    )
    gpu_tiers = gpu_memory_tiers(gpu)
    s_warm_small = step_from_hierarchy(
        gpu_tiers,
        t_compute_us=1.0,
        requested_bytes=1e6,
        step_working_set_bytes=1e6,
        program_working_set_bytes=1e6,
        active_units=46.0,
        cache_regime="warm",
    )
    s_warm_large = step_from_hierarchy(
        gpu_tiers,
        t_compute_us=1.0,
        requested_bytes=64e6,
        step_working_set_bytes=64e6,
        program_working_set_bytes=64e6,
        active_units=46.0,
        cache_regime="warm",
    )
    # 1 MB hits L2 cleanly; 64 MB spills to HBM.
    assert s_warm_small.tier_t_us[1] > s_warm_small.tier_t_us[2]
    assert s_warm_large.tier_t_us[2] > s_warm_large.tier_t_us[1]

    # Active-SM throttling: 4 active CTAs on 46 SMs throttle L2 bandwidth proportionally.
    s_low_sm = step_from_hierarchy(
        gpu_tiers,
        t_compute_us=1.0,
        requested_bytes=1e6,
        step_working_set_bytes=1e6,
        program_working_set_bytes=1e6,
        active_units=4.0,
        cache_regime="warm",
    )
    assert s_low_sm.tier_t_us[1] == pytest.approx(s_warm_small.tier_t_us[1] * (46.0 / 4.0), rel=1e-6)

    # Cold regime strictly respects L1 Hong-Kung outer-memory lower bound.
    q_hk = 32e6
    s_cold_hk = step_from_hierarchy(
        gpu_tiers,
        t_compute_us=1.0,
        requested_bytes=8e6,
        step_working_set_bytes=8e6,
        active_units=46.0,
        hong_kung_outer_bytes=q_hk,
        cache_regime="cold",
    )
    l1_floor_us = (q_hk / 448e9) * 1e6
    prior_cal = KTierCalibrator(use_native=False)
    assert prior_cal.predict(ProgramDemand(steps=(s_cold_hk,))) >= l1_floor_us

    # 2. 3-level CPU cache hierarchy (RF -> L1d -> L2 -> L3/CCX -> DRAM)
    cpu_tiers = cpu_cache_tiers(
        cores=16,
        l1d_per_core_bytes=32 * 1024.0,
        l1d_agg_bw_bps=2400e9,
        l2_per_core_bytes=1024 * 1024.0,
        l2_agg_bw_bps=1200e9,
        l3_per_ccx_bytes=32 * 1024 * 1024.0,
        l3_agg_bw_bps=600e9,
        num_ccx=2,
        dram_bytes=128e9,
        dram_bw_bps=100e9,
        l3_inclusive=False,
    )
    s_cpu_l2 = step_from_hierarchy(
        cpu_tiers,
        t_compute_us=2.0,
        requested_bytes=8e6,
        step_working_set_bytes=8e6,
        active_units=16.0,
        cache_regime="warm",
    )
    s_cpu_dram = step_from_hierarchy(
        cpu_tiers,
        t_compute_us=2.0,
        requested_bytes=256e6,
        step_working_set_bytes=256e6,
        active_units=16.0,
        cache_regime="warm",
    )
    assert s_cpu_l2.tier_t_us[1] > s_cpu_l2.tier_t_us[2]
    assert s_cpu_dram.tier_t_us[2] > s_cpu_dram.tier_t_us[1]

    # 3. Apple Silicon unified-memory SLC hierarchy
    apple_tiers = (
        MemoryTier("core_local", 32 * 1024.0, 0.0, num_domains=40, persists_across_launches=False, non_inclusive_storage=True, tier_class="on_chip_local", latency_s=20e-9),
        MemoryTier("slc", 48e6, 1600e9, num_domains=1, persists_across_launches=True, tier_class="shared_cache", latency_s=90e-9, sub_ports_per_domain=40),
        MemoryTier("unified_ram", 128e9, 400e9, num_domains=1, persists_across_launches=True, tier_class="main_memory", latency_s=220e-9, q_half_bytes=2e6),
    )
    s_apple = step_from_hierarchy(
        apple_tiers,
        t_compute_us=1.0,
        requested_bytes=16e6,
        step_working_set_bytes=16e6,
        active_units=40.0,
        cache_regime="warm",
    )
    assert s_apple.tier_t_us[1] > s_apple.tier_t_us[2]


def test_hockney_and_ktier_bandwidth_curve_fitters() -> None:
    b_true = 1600e9
    qh_true = 5.5e6
    sizes = [2.0**k for k in range(14, 29)]  # 16 KiB .. 256 MiB
    times_cold = [(q + qh_true) / b_true for q in sizes]
    b_est, qh_est = fit_hockney_saturation(sizes, times_cold)
    assert b_est == pytest.approx(b_true, rel=1e-3)
    assert qh_est == pytest.approx(qh_true, rel=1e-3)

    c_l2 = 96e6
    b_l2_true = 4800e9
    b_hbm_true = 1580e9
    tau_true = 1.4e-6
    ws = [0.5 * q for q in sizes]

    def _pipelined(q: float, w: float, bc: float, bo: float, t0: float, c_cap: float, p_m: float = 8.0) -> float:
        h = 1.0 / (1.0 + (w / c_cap) ** 4.0)
        tc = q / bc
        to = q * (1.0 - h) / bo
        mx = max(tc, to)
        tm = mx * (((tc / mx) ** p_m) + ((to / mx) ** p_m)) ** (1.0 / p_m)
        return t0 + tm

    times_warm = [_pipelined(q, w, b_l2_true, b_hbm_true, tau_true, c_l2) for q, w in zip(sizes, ws)]
    b_c_est, b_o_est, tau_est = fit_ktier_bandwidth_curve(sizes, times_warm, c_l2, working_sets_bytes=ws)
    assert b_c_est == pytest.approx(b_l2_true, rel=1e-3)
    assert b_o_est == pytest.approx(b_hbm_true, rel=1e-3)
    assert tau_est == pytest.approx(tau_true, rel=1e-3)


def test_profile_roundtrip_with_l2_calibration_and_memory_tiers(tmp_path: Path) -> None:
    gpu = GPU_PRESETS["rtx5090"]
    cal = KTierCalibrator(
        theta=[0.1, -0.05, 0.2, 0.03, -0.1],
        sigma_res=0.11,
        use_native=False,
    )
    tiers = (
        MemoryTier("sm_onchip", 128 * 1024.0, 0.0, num_domains=170, persists_across_launches=False, non_inclusive_storage=True, tier_class="on_chip_local"),
        MemoryTier("l2", 96e6, 4800e9, num_domains=1, persists_across_launches=True, tier_class="shared_cache", sub_ports_per_domain=170),
        MemoryTier("hbm", math.inf, 1792e9, num_domains=1, persists_across_launches=True, tier_class="main_memory", q_half_bytes=5.6e6),
    )

    out_path = tmp_path / "rtx5090_calibrated.json"
    save_profile(gpu, -1.2e-6, out_path, costs={"matmul": 2.1e-6}, l2_calibration=cal, memory_tiers=tiers)

    # Legacy 3-tuple loader stays 100% compatible and hydrates GPU.memory_tiers when present.
    expected_gpu = replace(gpu, memory_tiers=tiers) if hasattr(gpu, "memory_tiers") else gpu
    loaded_gpu, loaded_a0, loaded_costs = load_profile(out_path)
    assert loaded_gpu == expected_gpu
    assert loaded_a0 == pytest.approx(-1.2e-6)
    assert loaded_costs == {"matmul": 2.1e-6}

    # Extended loader recovers exact L2 calibration and K-tier hierarchy (including inf capacity).
    ext_gpu, ext_a0, ext_costs, ext_l2, ext_tiers = load_profile_calibration(out_path)
    assert ext_gpu == expected_gpu
    assert ext_a0 == pytest.approx(-1.2e-6)
    assert ext_costs == {"matmul": 2.1e-6}
    assert ext_l2 is not None
    assert ext_l2["theta"] == pytest.approx(list(cal.theta))
    assert ext_l2["sigma_res"] == pytest.approx(0.11)
    assert ext_tiers == tiers
    assert decode_memory_tiers(encode_memory_tiers(tiers)) == tiers

    # Invalid L2 payloads must raise ValueError.
    with pytest.raises(ValueError, match="theta"):
        decode_l2_calibration({"theta": [1.0, 2.0]})
    with pytest.raises(ValueError, match="tier_class"):
        decode_memory_tiers([{"level_name": "bad", "capacity_per_domain_bytes": 1024, "tier_class": "magic"}])


def test_measure_machine_cpu_hierarchy_and_fp32_probes() -> None:
    from proofline.hardware import measure_machine

    hier = measure_machine.measure_bandwidth_hierarchy(
        dev="cpu", sizes_kib=(16, 64, 256, 1024), include_cold=True, iters=2, reps=1
    )
    assert len(hier["sizes_bytes"]) == 4
    assert hier["B_inf_bps"] > 0.0
    assert hier["q_half_bytes"] >= 0.0
    assert len(hier["memory_tiers"]) >= 1
    assert decode_memory_tiers(hier["memory_tiers"])[-1].tier_class == "main_memory"

    fp32 = measure_machine.measure_fp32_ieee_vs_tf32(dev="cpu", n=64)
    assert fp32["F_fp32_ieee"] is not None and fp32["F_fp32_ieee"] > 0.0
    assert fp32["F_tf32"] is None
    assert measure_machine.measure_triton_wrapper_overhead(dev="cpu") is None

    full = measure_machine.measure("cpu", n=64, include_hierarchy=True)
    assert full["F_fp32_ieee"] == full["F_fp32"]
    assert "bandwidth_hierarchy" in full
    assert "memory_tiers" in full
    assert "q_half_bytes" in full


def test_native_cross_validate_relative_wls_resists_large_outlier() -> None:
    """After Phase 2C C++ rebuild, cross_validate uses relative-WLS (w_i=1/y_i^2) and resists large outliers."""
    if not _HAS_NATIVE_KTIER:
        pytest.skip("native extension predates Phase 2C rebuild")

    skewed = [(3.0, 3.6), (6.0, 7.2), (10.0, 12.0), (20.0, 24.0), (1000.0, 1500.0)]
    scores = native_cal.cross_validate(skewed, 0.1, 20.0, 0.05, 20.0)
    assert scores.affine.loo_mape < 25.0


_RTX5090_ENV = os.environ.get("PROOFLINE_RTX5090_BENCH_JSON", "")
_RTX5090_PART_B = Path(_RTX5090_ENV) if _RTX5090_ENV else None


@pytest.mark.skipif(
    _RTX5090_PART_B is None or not _RTX5090_PART_B.is_file(),
    reason="PROOFLINE_RTX5090_BENCH_JSON not set or file not present",
)
def test_empirical_rtx5090_part_b_hockney_and_ktier_curves() -> None:
    assert _RTX5090_PART_B is not None
    data: dict[str, Any] = json.loads(_RTX5090_PART_B.read_text(encoding="utf-8"))
    b1 = data["B1_bandwidth"]

    cold_rows = b1["copy_cold"]
    cold_q = [float(r["working_set_bytes"]) for r in cold_rows]
    cold_t = [float(r["median_us"]) * 1e-6 for r in cold_rows]
    b_inf, q_half = fit_hockney_saturation(cold_q, cold_t)
    cold_mape = (
        sum(abs(((q + q_half) / b_inf) - t) / t * 100.0 for q, t in zip(cold_q, cold_t))
        / len(cold_q)
    )
    assert 1200e9 < b_inf < 2000e9
    assert 1e6 < q_half < 20e6
    assert cold_mape < 11.0

    hot_rows = b1["copy_hot"]
    hot_q = [float(r["working_set_bytes"]) for r in hot_rows]
    hot_t = [float(r["median_us"]) * 1e-6 for r in hot_rows]
    l2_bytes = 96.0 * 1024.0 * 1024.0
    b_l2, b_hbm, tau0 = fit_ktier_bandwidth_curve(
        hot_q, hot_t, l2_bytes, working_sets_bytes=hot_q, kappa=4.0
    )
    def _hot_pred(q: float) -> float:
        h = 1.0 / (1.0 + (q / l2_bytes) ** 4.0)
        tc = q / b_l2
        to = q * (1.0 - h) / b_hbm
        mx = max(tc, to)
        return tau0 + mx * (((tc / mx) ** 8.0) + ((to / mx) ** 8.0)) ** (1.0 / 8.0)

    hot_mape = sum(abs(_hot_pred(q) - t) / t * 100.0 for q, t in zip(hot_q, hot_t)) / len(hot_q)
    assert b_l2 > b_hbm > 1000e9
    assert hot_mape < 9.5
