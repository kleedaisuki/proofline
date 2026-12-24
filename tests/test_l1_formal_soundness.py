"""Popperian L1 formal verification soundness & counterexample regression suite (Phase 2B).

Tests all 18 audit findings (B1-B18) and 10 verification gates:
  - Non-circularity mutation checks (Z3 must refute +1e-4 us perturbed targets)
  - Unified K-tier memory hierarchy (GPU, 3-level CPU per-CCX exclusive L3, Apple Silicon)
  - Strict directional integer rounding (large W > 2^53, fractional 1.4 GB/s BW)
  - Unconditional vs Schedule-Conditioned SM Pigeonhole Wave Quantization (Split-K, Stream-K,
    heterogeneous edge tiles, cross-stage concurrency, SMEM infeasibility, transposable TPU MXU)
  - Training exact AD critical path, gradient-mask boundary I/O, and convex fractional recovery LP
  - Mixed-precision shared TC, 2x/4x FP16/BF16 vector ALU, shared FP32 GEMM pipe, Farkas ALU+SFU
  - Pairwise-disjoint equivalence rewrites, frozen-chain exact AD, PR #10 LoRA merge & KV decode
  - Live Lean 4 (`import Std`, `-DwarningAsError=true`) compilation across all 5 certificate emitters
"""

from __future__ import annotations

import math
import shutil
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from examples.quickstart_models import mlp_block
from proofline.compiler.graph_rewrites import enumerate_equivalence_candidates
from proofline.graph.autodiff_bounds import dag_from_op, dag_from_torch_module
from proofline.graph.formal_prover import (
    emit_canonical_lean4_certificate,
    emit_lean4_certificate,
    emit_rewrite_lean4_certificate,
    emit_schedule_l1_lean4,
    emit_unconditional_l1_lean4,
    prove_canonical_bound_z3,
    prove_equivalence_l1_z3,
    prove_lower_bound_z3,
    prove_microarch_bound_z3,
    prove_rewrite_family_z3,
    prove_schedule_l1_z3,
    prove_unconditional_l1_z3,
)
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.l1_contracts import (
    EquivalenceContract,
    ScheduleSpec,
    ceil_int,
    classify_node_units_exact,
    device_alu_flops,
    farkas_alu_sfu_exact_ps,
    floor_int,
    heterogeneous_pigeonhole_wave_work,
    rat_ceil_int,
    rat_floor_int,
)
from proofline.graph.phase import Phase
from proofline.hardware.devices import GPU, GPU_PRESETS
from proofline.hardware.memory_tier import MemoryTier, cpu_cache_tiers


def _has_lean() -> bool:
    return shutil.which("lean") is not None


# ---------------------------------------------------------------------------
# Gate 1 (B1): Non-Circularity Mutation Gate
# ---------------------------------------------------------------------------


def test_b1_non_circularity_mutation_catches_perturbed_target() -> None:
    pytest.importorskip("z3")
    gpu = GPU_PRESETS["rtx5090_measured"]
    dag = dag_from_torch_module(mlp_block(), (1, 256, 512), dtype="bf16", gpu=gpu)

    cert = prove_unconditional_l1_z3(dag, gpu, phase="fwd")
    assert cert.proven is True
    assert cert.z3_refutation_unsat is True
    assert cert.z3_tight_witness_sat is True

    # Perturbing target strictly above exact T* MUST break UNSAT refutation!
    perturbed = prove_unconditional_l1_z3(dag, gpu, phase="fwd", target_us=cert.T_floor_us + 1e-3)
    assert perturbed.z3_refutation_unsat is False
    assert perturbed.proven is False

    ucert_ok = prove_microarch_bound_z3(dag, gpu, phase="fwd")
    assert ucert_ok["proven"] is True
    ucert_bad = prove_microarch_bound_z3(
        dag, gpu, phase="fwd", target_us=ucert_ok["T_microarch_floor_us"] + 1e-3
    )
    assert ucert_bad["z3_refutation_unsat"] is False
    assert ucert_bad["proven"] is False

    lcert_ok = prove_lower_bound_z3(dag, gpu, phase="forward")
    assert lcert_ok["proven"] is True
    lcert_bad = prove_lower_bound_z3(
        dag, gpu, phase="forward", target_us=lcert_ok["T_abs_floor_us"] + 1e-3
    )
    assert lcert_bad["z3_refutation_unsat"] is False
    assert lcert_bad["proven"] is False

    ccert_ok = prove_canonical_bound_z3(dag, gpu, phase="forward")
    assert ccert_ok["proven"] is True
    ccert_bad = prove_canonical_bound_z3(
        dag, gpu, phase="forward", target_us=ccert_ok["T_canonical_abs_us"] + 1e-3
    )
    assert ccert_bad["z3_refutation_unsat"] is False
    assert ccert_bad["proven"] is False


# ---------------------------------------------------------------------------
# Gate 4 (B2): Unified K-Tier Hierarchy (GPU, CPU 3-level, Apple Silicon)
# ---------------------------------------------------------------------------


def test_b2_ktier_warm_cold_zero_phantom_bytes_gpu_cpu_apple() -> None:
    pytest.importorskip("z3")

    # 1) GPU (RTX 5090, 96 MB L2): Linear(1024, 1024) BF16 -> 6.29 MB working set fits in L2
    gpu = GPU_PRESETS["rtx5090_measured"]
    lin = nn.Linear(1024, 1024, bias=False)
    dag = dag_from_torch_module(lin, (1, 1024, 1024), dtype="bf16", gpu=gpu)

    cold = prove_unconditional_l1_z3(dag, gpu, phase="fwd", cache_regime="cold")
    warm = prove_unconditional_l1_z3(dag, gpu, phase="fwd", cache_regime="warm")
    assert cold.proven and warm.proven
    # Under warm L2 residency, HBM compulsory drops to 0 (NO 3.63x phantom bytes!)
    cold_tiers = {td["level_name"]: td for td in cold.details["tier_demands"]}
    warm_tiers = {td["level_name"]: td for td in warm.details["tier_demands"]}
    assert cold_tiers["hbm"]["q_comp"] == pytest.approx(3 * 1024 * 1024 * 2, rel=1e-6)
    assert warm_tiers["hbm"]["q_comp"] == 0
    # SM->L2 does not persist across launches, so L2 cut remains enforced under warm!
    assert warm_tiers["l2"]["q_comp"] == cold_tiers["l2"]["q_comp"]
    assert warm.T_floor_us <= cold.T_floor_us

    # 2) CPU 3-level exclusive cache (64 cores, 8 CCX x 32 MiB L3 = 256 MiB aggregate L3 + 64 MiB L2)
    cpu_tiers = cpu_cache_tiers(
        cores=64,
        regfile_per_core_bytes=16 * 1024.0,
        l1d_per_core_bytes=32 * 1024.0,
        l1d_agg_bw_bps=0.0,
        l2_per_core_bytes=1024 * 1024.0,
        l2_agg_bw_bps=4000e9,
        l3_per_ccx_bytes=32 * 1024 * 1024.0,
        l3_agg_bw_bps=1200e9,
        num_ccx=8,
        dram_bytes=256 * 1024**3,
        dram_bw_bps=300e9,
        l2_inclusive=False,
        l3_inclusive=False,
        coherent_l3_bypass=True,
    )
    cpu = replace(GPU_PRESETS["cpu_avx512"], BW=300e9, F=20e12, F_fp32=20e12, tau_graph=0.1e-6)
    object.__setattr__(cpu, "memory_tiers", cpu_tiers) if hasattr(cpu, "memory_tiers") else None

    # Build a synthetic 100 MiB read-write streaming op (fits in 256 MiB+ aggregate L3) vs 400 MiB (spills to DRAM)
    small_100m = ComputeDAG(
        "cpu_100m",
        [OpNode(0, "add", "elemwise", 25e6, 0, 0, 100 * 1024**2, 0, 0)],
        dtype="fp32",
        input_bytes=100 * 1024**2,
        output_bytes=100 * 1024**2,
    )
    big_400m = ComputeDAG(
        "cpu_400m",
        [OpNode(0, "add", "elemwise", 100e6, 0, 0, 400 * 1024**2, 0, 0)],
        dtype="fp32",
        input_bytes=400 * 1024**2,
        output_bytes=400 * 1024**2,
    )

    class _CpuWrapper(GPU):
        pass

    # Verify explicit memory_tiers attribute is honored by device_memory_tiers
    cpu_custom = type("CustomCPU", (), {**cpu.__dict__, "memory_tiers": cpu_tiers, "peak_flops": cpu.peak_flops, "sfu_flops": cpu.sfu_flops, "usable_vram_bytes": cpu.usable_vram_bytes})()
    c_100_warm = prove_unconditional_l1_z3(small_100m, cpu_custom, phase="fwd", cache_regime="warm")
    c_400_warm = prove_unconditional_l1_z3(big_400m, cpu_custom, phase="fwd", cache_regime="warm")
    assert c_100_warm.proven and c_400_warm.proven
    t100 = {td["level_name"]: td for td in c_100_warm.details["tier_demands"]}
    t400 = {td["level_name"]: td for td in c_400_warm.details["tier_demands"]}
    assert t100["dram"]["q_comp"] == 0
    assert t400["dram"]["q_comp"] > 0

    # 3) Apple Silicon (M4 Max unified memory: onchip_tg -> slc -> unified_ram -> nvme_swap)
    m4 = GPU_PRESETS["m4_max"]
    apple_cold = prove_unconditional_l1_z3(dag, m4, phase="fwd", cache_regime="cold")
    apple_warm = prove_unconditional_l1_z3(dag, m4, phase="fwd", cache_regime="warm")
    assert apple_cold.proven and apple_warm.proven
    at_warm = {td["level_name"]: td for td in apple_warm.details["tier_demands"]}
    assert "slc" in at_warm and "unified_ram" in at_warm and "nvme_swap" in at_warm
    assert at_warm["unified_ram"]["q_comp"] == 0
    assert at_warm["slc"]["q_comp"] > 0


# ---------------------------------------------------------------------------
# Gate 2 (B3): Strict Directional Integer Rounding
# ---------------------------------------------------------------------------


def test_b3_exact_directional_rounding_large_integers_and_fractional_bw(tmp_path: Path) -> None:
    pytest.importorskip("z3")

    # Directional helpers
    assert floor_int(10.9) == 10 and ceil_int(10.1) == 11
    assert rat_floor_int(Fraction(10, 3)) == 3
    assert rat_ceil_int(Fraction(10, 3)) == 4

    # Large exact integer where float round-trip `(W / 1e9) * 1e9` rounds UP by +1!
    big_w = 12345678901234567
    assert int(math.floor((big_w / 1e9) * 1e9)) == big_w + 1  # confirm the float64 trap!
    dev = GPU("ExactTestGPU", F=1000e12, BW=1.4e9, t=1e-6, F_fp32=100e12, tau_graph=0.0)
    dag_big = ComputeDAG(
        "big_int_w",
        [OpNode(0, "gemm", "gemm", big_w, 0, 0, 140000, 0, 0)],  # exact int (no float64 pre-rounding!)
        dtype="bf16",
        input_bytes=70000,
        output_bytes=70000,
    )
    lres = emit_lean4_certificate(dag_big, dev, str(tmp_path / "BigW.lean"), phase="forward", verify=_has_lean())
    assert lres["work_flops"] == big_w  # EXACT, never rounded up to big_w + 1!
    if _has_lean():
        assert lres["verified"] is True

    # Fractional 1.4 GB/s BW on 140,000 B -> EXACTLY 100,000 ns (100,000,000 ps)
    dag_frac = ComputeDAG(
        "frac_bw",
        [OpNode(0, "add", "elemwise", 17500, 0, 0, 140000, 0, 0)],
        dtype="fp32",
        input_bytes=70000,
        output_bytes=70000,
    )
    cert = prove_unconditional_l1_z3(dag_frac, dev, phase="fwd")
    assert cert.proven is True
    assert cert.T_floor_ps_int == 100_000_000
    assert cert.T_floor_exact_rat == (100_000_000, 1)


# ---------------------------------------------------------------------------
# Gate 3 (B4, B5, B6): Unconditional vs Schedule Wave Quantization & MXU
# ---------------------------------------------------------------------------


def test_b4_b5_b6_unconditional_vs_schedule_wave_split_k_stream_k_hetero_mxu_and_smem() -> None:
    pytest.importorskip("z3")
    rtx = GPU_PRESETS["rtx5090"]  # 170 SMs, F_bf16=209.5 TF (spec)

    # Deep-K GEMM (256, 256, 8192) BF16: W = 1.07374 GFLOP -> T_tc = 5.125 us
    dag_deep_k = dag_from_op("gemm", gpu=rtx, B=1, M=256, N=256, K=8192, dtype="bf16")

    # 1) Unconditional L1 excludes fixed-tile wave quantization!
    uncond = prove_unconditional_l1_z3(dag_deep_k, rtx, phase="fwd")
    assert uncond.proven is True
    assert uncond.T_floor_us <= 6.0  # NOT 217.82 us!

    # 2) Schedule-conditioned naive 128x128 tile, split_k=1 -> certified ~217.82 us
    sched_naive = ScheduleSpec(default_tile=(128, 128, 32), default_split_k=1)
    cert_naive = prove_schedule_l1_z3(dag_deep_k, rtx, sched_naive, phase="fwd")
    assert cert_naive.proven is True
    assert cert_naive.dominant_wall == "sched_wave"
    assert cert_naive.T_floor_us == pytest.approx(217.823, rel=0.02)

    # 3) Schedule-conditioned Split-K=42 -> 168 CTAs on 170 SMs -> < 8.5 us!
    sched_sk = ScheduleSpec(default_tile=(128, 128, 32), default_split_k=42)
    cert_sk = prove_schedule_l1_z3(dag_deep_k, rtx, sched_sk, phase="fwd")
    assert cert_sk.proven is True
    assert cert_sk.T_floor_us < 8.5

    # 4) Schedule-conditioned Stream-K -> < 8.0 us!
    sched_streamk = ScheduleSpec(default_tile=(128, 128, 32), stream_k=True)
    cert_streamk = prove_schedule_l1_z3(dag_deep_k, rtx, sched_streamk, phase="fwd")
    assert cert_streamk.proven is True
    assert cert_streamk.T_floor_us < 8.0

    # 5) Heterogeneous edge tiles (129, 129, 8192) with tile=128: max CTA is full 128x128 -> ~217.82 us!
    assert heterogeneous_pigeonhole_wave_work([16384, 128, 128, 1], 170) == 16384
    dag_edge = dag_from_op("gemm", gpu=rtx, B=1, M=129, N=129, K=8192, dtype="bf16")
    cert_edge = prove_schedule_l1_z3(dag_edge, rtx, sched_naive, phase="fwd")
    assert cert_edge.proven is True
    assert cert_edge.T_floor_us == pytest.approx(217.823, rel=0.02)

    # 6) Cross-stage concurrency: 4 independent (128, 128, 8192) GEMMs
    par_nodes = [
        OpNode(i, f"g{i}", "gemm", 2 * 128 * 128 * 8192, 0, 0, 128 * 8192 * 4, 0, 0, attrs={"m": 128, "n": 128, "k": 8192, "batch": 1})
        for i in range(4)
    ]
    dag_par = ComputeDAG("par4", par_nodes, dtype="bf16", input_bytes=128 * 8192 * 2, output_bytes=4 * 128 * 128 * 2)
    c_seq = prove_schedule_l1_z3(dag_par, rtx, ScheduleSpec(default_tile=(128, 128, 32), cross_stage_concurrent=False))
    c_conc = prove_schedule_l1_z3(dag_par, rtx, ScheduleSpec(default_tile=(128, 128, 32), cross_stage_concurrent=True))
    assert c_seq.proven and c_conc.proven
    assert c_seq.T_floor_us > 3.5 * c_conc.T_floor_us  # 4 waves sequential vs 1 wave concurrent!

    # 7) SMEM occupancy infeasibility
    sched_oom = ScheduleSpec(smem_per_cta_bytes={0: 2 * 1024 * 1024})
    cert_oom = prove_schedule_l1_z3(dag_deep_k, rtx, sched_oom, phase="fwd")
    assert cert_oom.proven is False
    assert cert_oom.details["schedule_feasible"] is False
    assert cert_oom.dominant_wall == "infeasible_smem_occupancy"

    # 8) TPU v6e (mxu_dim=256) transposable weight-stationary MXU (B6)
    tpu = GPU_PRESETS["tpu_v6e"]
    dag_m16 = dag_from_op("gemm", gpu=tpu, B=1, M=16, N=1024, K=1024, dtype="bf16")
    dag_k16 = dag_from_op("gemm", gpu=tpu, B=1, M=1024, N=1024, K=16, dtype="bf16")
    c_m16 = prove_schedule_l1_z3(dag_m16, tpu, ScheduleSpec(apply_mxu_padding=True), phase="fwd")
    c_k16 = prove_schedule_l1_z3(dag_k16, tpu, ScheduleSpec(apply_mxu_padding=True), phase="fwd")
    assert c_m16.proven and c_k16.proven
    # (M=16, N=1024, K=1024) fills 100% of K x N MXU (zero 16x false penalty!), whereas K=16 has 16x MXU padding (capped by VPU bypass)!
    assert c_m16.details["stage_waves"][0]["sm_max_work"] == 2 * 16 * 1024 * 1024
    assert c_k16.details["stage_waves"][0]["sm_max_work"] == 16 * (2 * 1024 * 1024 * 16)
    assert c_m16.details["stage_waves"][0]["t_wave_us"] < c_k16.details["stage_waves"][0]["t_wave_us"]


# ---------------------------------------------------------------------------
# Gate 7 (B7, B8, B9, B10): Training Work, Fractional Recovery LP, Exact AD
# ---------------------------------------------------------------------------


def test_b7_b8_b9_b10_training_work_fractional_recovery_lp_exact_ad_and_grad_mask() -> None:
    pytest.importorskip("z3")

    # B7: OneLin(4096, 4096) with input_requires_grad=False -> W_tot = 2*W_fwd (NOT 3*W_fwd!)
    h100 = GPU_PRESETS["h100"]
    lin = nn.Linear(4096, 4096, bias=False)
    dag_1lin = dag_from_torch_module(lin, (1, 1024, 4096), dtype="bf16", gpu=h100, input_requires_grad=False)
    cert_1lin = prove_unconditional_l1_z3(dag_1lin, h100, phase="train_store")
    assert cert_1lin.proven is True
    expected_w = 2 * (2 * 1024 * 4096 * 4096)  # fwd + dW only!
    assert cert_1lin.details["tc_work_by_fmt"]["bf16"] == expected_w

    # B8 (RematCounterex): compute-bound graph with idle HBM BW where greedy remat gives 330,000 us > feasible store 320,000 us!
    dev_b8 = GPU("B8_Dev", F=1e12, BW=1e9, t=1e-6, F_fp32=1e12, tau_graph=0.0, sram_bytes=0.0, smem_per_sm_kb=1.0, regfile_per_sm_kb=1.0)
    # 2 stages: base W_fwd+W_bwd = 320 GFLOP (320,000 us @ 1 TF), Q_comp = 10 MB (10,000 us @ 1 GB/s).
    # Stage 0 has saved_bytes = 20 MB (2*S = 40 MB -> 40,000 us) and recompute_work = 10 GFLOP (10,000 us < 40,000 us!).
    # Greedy per-node remat picks remat -> W = 330 GFLOP -> 330,000 us (UNSOUND! Store-all runs in max(320k, 50k) = 320,000 us!).
    remat_dag = ComputeDAG(
        "RematCounterex",
        [
            OpNode(
                0, "g0", "gemm", 100e9, 100e9, 120e9, 10e6, 50e6, 10e6,
                act_save_bytes=20e6, remat_flops=10e9,
                requires_grad_in=True, requires_grad_param=True,
            ),
        ],
        dtype="bf16",
        input_bytes=5e6,
        output_bytes=5e6,
    )
    cert_remat_uncond = prove_unconditional_l1_z3(remat_dag, dev_b8, phase="train_remat")
    cert_remat_ideal = prove_lower_bound_z3(remat_dag, dev_b8, phase="train_remat")
    assert cert_remat_uncond.proven is True
    assert cert_remat_ideal["proven"] is True
    assert cert_remat_uncond.T_floor_us == pytest.approx(320_000.0, rel=1e-6)
    assert cert_remat_ideal["T_abs_floor_us"] == pytest.approx(320_000.0, rel=1e-6)
    # Buggy 330,000 us target MUST be refuted!
    bad_remat = prove_lower_bound_z3(remat_dag, dev_b8, phase="train_remat", target_us=330_000.0)
    assert bad_remat["z3_refutation_unsat"] is False and bad_remat["proven"] is False

    # B9 (DisjointBranches): 10 frozen ops || 2 differentiable ops -> true AD S_crit = max(10, 2+2) = 10 (NOT 12!)
    dev_b9 = GPU("B9_Dev", F=1e15, BW=1e14, t=10e-6, F_fp32=1e15, tau_graph=10e-6)
    nodes_b9: list[OpNode] = []
    for i in range(10):
        nodes_b9.append(
            OpNode(i, f"frz_{i}", "elemwise", 100, 0, 0, 100, 0, 0, parents=((i - 1,) if i > 0 else ()), requires_grad_in=False, requires_grad_param=False)
        )
    nodes_b9.append(OpNode(10, "grad_0", "elemwise", 100, 100, 0, 100, 100, 100, parents=(), requires_grad_in=True, requires_grad_param=False))
    nodes_b9.append(OpNode(11, "grad_1", "elemwise", 100, 100, 0, 100, 100, 100, parents=(10,), requires_grad_in=True, requires_grad_param=False))
    dag_b9 = ComputeDAG("DisjointBranches", nodes_b9, dtype="fp32", notes={"diff_output_node_ids": [11]})
    c_b9 = prove_lower_bound_z3(dag_b9, dev_b9, phase="train_store", single_scalar_loss=True)
    assert c_b9["proven"] is True
    assert c_b9["S_crit_tot"] == pytest.approx(10.0)
    assert c_b9["T_abs_floor_us"] == pytest.approx(100.0)
    # Old buggy 12-step (120 us) claim MUST be refuted!
    c_b9_bad = prove_lower_bound_z3(dag_b9, dev_b9, phase="train_store", target_us=120.0)
    assert c_b9_bad["z3_refutation_unsat"] is False and c_b9_bad["proven"] is False

    # B10 (Frozen inputs & frozen params): zero phantom dX / dW boundary traffic!
    dag_frz = ComputeDAG(
        "FrozenAll",
        [OpNode(0, "lin", "gemm", 1e6, 0, 0, 10e6, 0, 0, requires_grad_in=False, requires_grad_param=False, attrs={"param_bytes": 10e6})],
        dtype="bf16",
        param_bytes=10e6,
        input_bytes=4e6,
        output_bytes=4e6,
    )
    c_frz_fwd = prove_unconditional_l1_z3(dag_frz, h100, phase="fwd")
    c_frz_trn = prove_unconditional_l1_z3(dag_frz, h100, phase="train_store")
    assert c_frz_trn.details["boundary_bytes"]["diff_in_bytes"] == 0
    assert c_frz_trn.details["boundary_bytes"]["trainable_param_bytes"] == 0
    assert c_frz_trn.T_floor_ps_int == c_frz_fwd.T_floor_ps_int


# ---------------------------------------------------------------------------
# Gates 5 & 6 (B11, B12, B13): Mixed Precision, Vector ALU, Shared FP32, Farkas SFU
# ---------------------------------------------------------------------------


def test_b11_b12_b13_mixed_precision_vector_alu_fp32_shared_pipe_and_farkas_sfu() -> None:
    pytest.importorskip("z3")
    a100 = GPU_PRESETS["a100"]
    h100 = GPU_PRESETS["h100"]
    rtx = GPU_PRESETS["rtx5090_measured"]

    # B11: Mixed-precision DAG (BF16 Linear + explicit FP32 Norm) uses BOTH rates accurately
    dag_mix = ComputeDAG(
        "MixedPrecision",
        [
            OpNode(0, "mm", "gemm", 2e12, 0, 0, 1e6, 0, 0, attrs={"compute_dtype": "bf16", "m": 1024, "n": 1024, "k": 1024}),
            OpNode(1, "layer_norm", "reduce", 6e9, 0, 0, 1e6, 0, 0, parents=(0,), attrs={"compute_dtype": "fp32", "out_shape": (1024, 1024), "normalized_shape": (1024,)}),
        ],
        dtype="bf16",
        input_bytes=2e6,
        output_bytes=2e6,
    )
    c_mix = prove_unconditional_l1_z3(dag_mix, h100, phase="fwd")
    assert c_mix.proven is True
    assert "bf16" in c_mix.details["tc_formats"]
    assert "fp32" in c_mix.details["alu_formats"]

    # B12a: A100 FP16 non-TC vector ALU = 4x FP32 (78 TF vs 19.5 TF)!
    assert device_alu_flops(a100, "fp16") == pytest.approx(4.0 * a100.peak_flops("fp32"))
    dag_fp16_alu = ComputeDAG(
        "A100_FP16_ALU",
        [OpNode(0, "add", "elemwise", 78e9, 0, 0, 1e6, 0, 0, attrs={"compute_dtype": "fp16"})],
        dtype="fp16",
        input_bytes=1e6,
        output_bytes=1e6,
    )
    c_a100 = prove_unconditional_l1_z3(dag_fp16_alu, a100, phase="fwd")
    assert c_a100.proven is True
    # 78 GFLOP / 78 TF = 1000 us (NOT 4000 us from 19.5 TF!)
    assert c_a100.T_floor_us == pytest.approx(1000.0, rel=0.05)

    # B12b: RTX 5090 FP32 IEEE GEMM + FP32 elemwise share ONE FP32 ALU pipe (no 2x false overlap)
    dag_fp32_mix = ComputeDAG(
        "Fp32Mix",
        [
            OpNode(0, "mm", "gemm", 104.8e9, 0, 0, 1e6, 0, 0, attrs={"compute_dtype": "fp32"}),
            OpNode(1, "add", "elemwise", 104.8e9, 0, 0, 1e6, 0, 0, parents=(0,), attrs={"compute_dtype": "fp32"}),
        ],
        dtype="fp32",
        input_bytes=1e6,
        output_bytes=1e6,
    )
    c_f32 = prove_unconditional_l1_z3(dag_fp32_mix, rtx, phase="fwd", allow_tf32=False)
    assert c_f32.proven is True
    assert c_f32.details["tc_formats"] == []  # Scalar FP32 GEMM folded into FP32 ALU!
    assert c_f32.details["alu_work_by_fmt"]["fp32"] == int(2 * 104.8e9)

    # B13a: H100 BF16 SDPA d=64, (1, 32, 4096, 64) -> T_alu_sfu < T_tc = 138.91 us (fixes 923 us bug!)
    dag_sdpa = dag_from_op("sdpa", gpu=h100, B=1, H=32, N=4096, D=64, dtype="bf16")
    c_sdpa = prove_unconditional_l1_z3(dag_sdpa, h100, phase="fwd")
    assert c_sdpa.proven is True
    assert c_sdpa.dominant_wall == "tc_mixed"
    assert c_sdpa.T_floor_us == pytest.approx(138.91, rel=0.05)

    # B13b: A100 BF16 RMSNorm (4096, 4096) -> n_sfu = 4096 (1/row), HBM-bound (~32.9 us)!
    n_el = 4096 * 4096
    rmsnorm_node = OpNode(
        0, "rms_norm", "reduce", 4.0 * n_el, 0, 0, 2.0 * n_el * 2, 0, 0,
        attrs={"out_shape": (4096, 4096), "normalized_shape": (4096,), "compute_dtype": "bf16"},
    )
    u_rms = classify_node_units_exact(rmsnorm_node, a100, "bf16", Phase.FORWARD)
    assert sum(n for _, n in u_rms["sfu_classes"]) == 4096
    dag_rms = ComputeDAG("RMSNorm", [rmsnorm_node], dtype="bf16", input_bytes=n_el * 2, output_bytes=n_el * 2, param_bytes=4096 * 2)
    c_rms = prove_unconditional_l1_z3(dag_rms, a100, phase="fwd")
    assert c_rms.proven is True
    assert c_rms.dominant_wall == "tier:hbm"
    assert c_rms.T_floor_us < 40.0

    # B13c: pow(x, 2), square, hardswish, hardsigmoid have ZERO SFU ops!
    for op_name, extra in [("pow", {"pos_scalar_val": 2}), ("square", {}), ("hardswish", {}), ("hardsigmoid", {})]:
        nd = OpNode(0, op_name, "elemwise", 4e6, 0, 0, 4e6, 0, 0, attrs={"out_shape": (1000, 1000), **extra})
        u = classify_node_units_exact(nd, h100, "bf16", Phase.FORWARD)
        assert u["sfu_classes"] == [], f"{op_name} must require 0 SFU ops"

    # B13d: Farkas ALU+SFU emulation bound matches Z3 exact optimum and strictly beats strict SFU-only!
    farkas_ps = farkas_alu_sfu_exact_ps({"fp32": 0}, [(6, 10**9)], {"fp32": 67 * 10**12}, 67 * 10**12, 4_187_500_000_000, allow_emulation=True)
    strict_ps = farkas_alu_sfu_exact_ps({"fp32": 0}, [(6, 10**9)], {"fp32": 67 * 10**12}, 67 * 10**12, 4_187_500_000_000, allow_emulation=False)
    assert farkas_ps < strict_ps


# ---------------------------------------------------------------------------
# Gates 8 & 9 (B14-B18): Equivalence Rewrites, FrozenChain, LoRA & KV Decode
# ---------------------------------------------------------------------------


def test_b14_b15_b16_b17_b18_equivalence_rewrites_frozen_chain_lora_and_kv_decode() -> None:
    pytest.importorskip("z3")
    rtx = GPU_PRESETS["rtx5090_measured"]

    # B14 & B16: Parallel sibling QKV fusion MUST NOT shrink parallel S_crit or drop Q below compulsory!
    class _QKVAndBigGemm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = nn.Linear(512, 512, bias=False)
            self.k = nn.Linear(512, 512, bias=False)
            self.v = nn.Linear(512, 512, bias=False)
            self.out = nn.Linear(512, 512, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out(self.q(x) + self.k(x) + self.v(x))

    dag_qkv = dag_from_torch_module(_QKVAndBigGemm(), (2, 128, 512), dtype="bf16", gpu=rtx)
    rw_fwd = prove_rewrite_family_z3(dag_qkv, rtx, phase="fwd")
    assert rw_fwd["proven"] is True
    # Parallel q, k, v + out has depth >= 2 (NEVER falsely reduced by k-1 = -2 to 0!)
    assert rw_fwd["S_rewrite_steps"] >= 2.0
    rw_trn = prove_rewrite_family_z3(dag_qkv, rtx, phase="train_store")
    assert rw_trn["proven"] is True
    # Training compulsory bytes include param + trainable_param + in + out + dY
    assert rw_trn["Q_rewrite_MB"] * 1e6 >= dag_qkv.param_bytes + dag_qkv.input_bytes + dag_qkv.output_bytes - 1.0

    # B17: FrozenChain `(X @ W1) @ W2` with frozen weights (requires_grad=False) -> exact AD backward work!
    class _FrozenChain(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(512, 512, bias=False)
            self.l2 = nn.Linear(512, 64, bias=False)
            self.l1.weight.requires_grad_(False)
            self.l2.weight.requires_grad_(False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l2(self.l1(x))

    dag_fc = dag_from_torch_module(_FrozenChain(), (512, 512), dtype="bf16", gpu=rtx, input_requires_grad=True)
    groups_fc = enumerate_equivalence_candidates(
        dag_fc, rtx, EquivalenceContract(semantics="algebraic"), phase="train_store"
    )
    chain_g = next(g for g in groups_fc if g.rule == "matmul_chain_assoc")
    opt_cand = next(c for c in chain_g.candidates if c.variant == "assoc_opt")
    # Optimal right-association X @ (W1 @ W2): M = W1@W2 (frozen, 0 bwd!), Y = X @ M -> dX = 2*512*512*64 = 33,554,432 FLOPs!
    assert opt_cand.W_bwd_flops == pytest.approx(2.0 * 512 * 512 * 64, rel=1e-6)

    # B18a: PR #10 Frozen LoRA Merge (`base(x) + up(down(x))`) & Equivalence Monotonicity!
    class _LoRAFactored(nn.Module):
        def __init__(self, d: int = 1024, r: int = 16) -> None:
            super().__init__()
            self.base = nn.Linear(d, d, bias=False)
            self.down = nn.Linear(d, r, bias=False)
            self.up = nn.Linear(r, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.base(x) + self.up(self.down(x))

    class _LoRAMerged(nn.Module):
        def __init__(self, d: int = 1024) -> None:
            super().__init__()
            self.merged = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.merged(x)

    dag_fact = dag_from_torch_module(_LoRAFactored(), (1, 512, 1024), dtype="bf16", gpu=rtx)
    dag_merg = dag_from_torch_module(_LoRAMerged(), (1, 512, 1024), dtype="bf16", gpu=rtx)
    eq_lora = EquivalenceContract(semantics="algebraic", frozen_weights=True, amortize_calls=None)

    c_eq_fact = prove_equivalence_l1_z3(dag_fact, rtx, contract=eq_lora, phase="fwd")
    c_eq_merg = prove_equivalence_l1_z3(dag_merg, rtx, contract=eq_lora, phase="fwd")
    c_fix_fact = prove_unconditional_l1_z3(dag_fact, rtx, phase="fwd")
    c_fix_merg = prove_unconditional_l1_z3(dag_merg, rtx, phase="fwd")

    assert c_eq_fact.proven and c_eq_merg.proven
    assert "frozen_lora_merged" in c_eq_fact.details["selected_rewrites"].values()
    # Equivalence Monotonicity: T_L1^E(factored) == T_L1^E(merged) <= T_L1^fixed(merged) < T_L1^fixed(factored)!
    assert c_eq_fact.T_floor_us == pytest.approx(c_eq_merg.T_floor_us, rel=1e-6)
    assert c_eq_fact.T_floor_us <= c_fix_merg.T_floor_us + 1e-9
    assert c_fix_merg.T_floor_us < c_fix_fact.T_floor_us

    # B18b: PR #10 Autoregressive KV-Cache Decode Equivalence (`decode_steps=16`)
    class _CausalAttnDecode(nn.Module):
        def __init__(self, d: int = 512, h: int = 8) -> None:
            super().__init__()
            self.h = h
            self.dh = d // h
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            qkv = self.qkv(x).view(b, s, 3, self.h, self.dh)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.proj(out.transpose(1, 2).reshape(b, s, d))

    dag_causal = dag_from_torch_module(_CausalAttnDecode(), (1, 512, 512), dtype="bf16", gpu=rtx)
    eq_kv = EquivalenceContract(semantics="algebraic", decode_steps=16)
    c_kv = prove_equivalence_l1_z3(dag_causal, rtx, contract=eq_kv, phase="fwd")
    assert c_kv.proven is True
    assert c_kv.details["selected_rewrites"].get("decode_kv_cache") == "kv_cache_reuse"
    assert c_kv.details["retained_kv_bytes"] > 0


# ---------------------------------------------------------------------------
# Gate 10: Live Lean 4 Compilation Across All 5 Certificate Emitters
# ---------------------------------------------------------------------------


def test_lean4_live_compilation_all_five_certificates(tmp_path: Path) -> None:
    pytest.importorskip("z3")
    has_lean = _has_lean()
    rtx = GPU_PRESETS["rtx5090_measured"]
    dag_mlp = dag_from_torch_module(mlp_block(), (1, 256, 512), dtype="bf16", gpu=rtx)
    dag_gemm = dag_from_op("gemm", gpu=rtx, B=1, M=256, N=256, K=8192, dtype="bf16")

    r_uncond = emit_unconditional_l1_lean4(
        dag_mlp, rtx, str(tmp_path / "UncondL1.lean"), phase="fwd", verify=has_lean
    )
    r_sched = emit_schedule_l1_lean4(
        dag_gemm,
        rtx,
        ScheduleSpec(default_tile=(128, 128, 32), default_split_k=1),
        str(tmp_path / "SchedL1.lean"),
        phase="fwd",
        verify=has_lean,
    )
    r_base = emit_lean4_certificate(
        dag_mlp, rtx, str(tmp_path / "BaseL1.lean"), phase="forward", verify=has_lean
    )
    r_rw = emit_rewrite_lean4_certificate(
        dag_mlp, rtx, str(tmp_path / "RewriteL1.lean"), phase="fwd", verify=has_lean
    )
    r_canon = emit_canonical_lean4_certificate(
        dag_mlp, rtx, str(tmp_path / "CanonL1.lean"), phase="forward", verify=has_lean
    )

    for res in (r_uncond, r_sched, r_base, r_rw, r_canon):
        p = Path(res["lean_file"])
        assert p.is_file()
        src = p.read_text(encoding="utf-8")
        assert "sorry" not in src
        assert res["certified_ns"] > 0
        if has_lean:
            assert res["verified"] is True, f"{p.name} failed Lean 4 verification:\n{res['stdout']}"
            assert res["exit_code"] == 0
