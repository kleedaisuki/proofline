"""L1 Multi-Level I/O & Unified K-Tier Memory Hierarchy Soundness Suite (Phase 2A).

Covers:
  - All 12 Phase 1 soundness counterexamples (CE-1 .. CE-12)
  - 2,000-shape randomized analytical schedule dominance fuzz tests (GEMM + SDPA fwd/bwd)
  - Multi-platform hardware-independent K-tier sweeps (GPU, CPU 3-level cache, Apple Silicon)
  - Cold vs. Warm residency, peer-bypass & cache-inclusivity monotonicity
  - Mixed-precision `.float()` preservation (`meta_inputs._align_in_dtype` & `OpNode.compute_dtype`)
  - 6-field `ComputeDAG` differentiable boundary exposure & `architectures.json` SFU ratios
"""

from __future__ import annotations

import math
import random
from dataclasses import replace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from proofline._native import graph as native_graph
from proofline._native import stages as native_stages
from proofline.graph.autodiff_bounds import dag_from_torch_module
from proofline.graph.bounds import compile_dag, evaluate_dag_bounds
from proofline.hardware.arch_specs import ARCHITECTURES
from proofline.hardware.devices import GPU, GPU_PRESETS
from proofline.hardware.memory_tier import (
    MemoryTier,
    cumulative_capacities,
    resolve_interfaces,
)


# ---------------------------------------------------------------------------
# Reference achievable schedules for analytical dominance fuzzing
# ---------------------------------------------------------------------------


def _best_gemm_schedule_bytes(
    m: int,
    n: int,
    k: int,
    batch: int,
    b_a: float,
    b_b: float,
    b_c: float,
    mem: float,
    *,
    aliased_ab: bool = False,
    output_materialized: bool = True,
) -> float:
    """Upper bound achieved by concrete, physically realizable GEMM schedules."""
    q_a = batch * m * k * b_a
    q_b = batch * k * n * b_b
    q_c = batch * m * n * b_c
    candidates: list[float] = []

    # 1. C-stationary tiling: hold bm x bn tile of C in mem, stream A and B panels.
    c_elems = max(1.0, mem / b_c)
    s_c = max(1.0, math.sqrt(c_elems))
    bm = min(float(m), max(1.0, math.floor(s_c)))
    bn = min(float(n), max(1.0, math.floor(c_elems / bm)))
    q_cstat = batch * (
        math.ceil(n / bn) * m * k * b_a
        + math.ceil(m / bm) * k * n * b_b
        + (m * n * b_c if output_materialized else 0.0)
    )
    candidates.append(q_cstat)

    # 2. A-stationary tiling: hold bm x bk tile of A in mem, stream B and accumulate C.
    a_elems = max(1.0, mem / b_a)
    bk_a = min(float(k), max(1.0, math.floor(math.sqrt(a_elems))))
    bm_a = min(float(m), max(1.0, math.floor(a_elems / bk_a)))
    n_k_tiles = math.ceil(k / bk_a)
    q_astat = batch * (
        m * k * b_a
        + math.ceil(m / bm_a) * k * n * b_b
        + (2 * n_k_tiles - 1) * m * n * b_c
    )
    candidates.append(q_astat)

    # 3. B-stationary tiling: hold bk x bn tile of B in mem, stream A and accumulate C.
    b_elems = max(1.0, mem / b_b)
    bk_b = min(float(k), max(1.0, math.floor(math.sqrt(b_elems))))
    bn_b = min(float(n), max(1.0, math.floor(b_elems / bk_b)))
    n_k_tiles_b = math.ceil(k / bk_b)
    q_bstat = batch * (
        math.ceil(n / bn_b) * m * k * b_a
        + k * n * b_b
        + (2 * n_k_tiles_b - 1) * m * n * b_c
    )
    candidates.append(q_bstat)

    # 4. Fits-entirely-in-fast-memory schedule.
    if aliased_ab:
        if max(q_a, q_b) + (q_c if output_materialized else 0.0) <= mem:
            candidates.append(max(q_a, q_b) + (q_c if output_materialized else 0.0))
        # Symmetric upper-triangle SYRK tiling for C = X @ X^T (m == n).
        if m == n:
            b_x = min(b_a, b_b)
            # 4a. Single-triangle SYRK when entire upper triangle fits in mem:
            if (m * (m + 1) / 2.0) * b_c <= mem:
                candidates.append(batch * (m * k * b_x + (m * n * b_c if output_materialized else 0.0)))
            # 4b. Multi-block SYRK: square s x s off-diagonal tiles fit in mem (s <= sqrt(mem/b_c)),
            #     reading nt*(nt-1) strips for off-diagonal blocks + nt strips for diagonal blocks = nt^2 strips.
            s_sq = min(float(m), max(1.0, math.floor(math.sqrt(max(1.0, mem / b_c)))))
            nt = math.ceil(m / s_sq)
            q_sym = batch * (
                nt * m * k * b_x + (m * n * b_c if output_materialized else 0.0)
            )
            candidates.append(max(q_a + (q_c if output_materialized else 0.0), q_sym))
    else:
        if q_a + q_b + (q_c if output_materialized else 0.0) <= mem:
            candidates.append(q_a + q_b + (q_c if output_materialized else 0.0))

    # 5. Unmaterialized stream-B against row-strip of A (exact CE-2 witness).
    if not output_materialized:
        rows_a = max(1, int(math.floor(mem / max(k * b_a, 1.0))))
        if rows_a * k * b_a <= mem:
            n_strips = math.ceil(m / rows_a)
            candidates.append(batch * (m * k * b_a + n_strips * k * n * b_b))
        cols_b = max(1, int(math.floor(mem / max(k * b_b, 1.0))))
        if cols_b * k * b_b <= mem:
            n_strips_b = math.ceil(n / cols_b)
            candidates.append(batch * (n_strips_b * m * k * b_a + k * n * b_b))

    return min(candidates)


def _best_sdpa_fwd_schedule_bytes(
    batch: int,
    h_q: int,
    h_kv: int,
    n_q: int,
    n_k: int,
    d_q: int,
    d_v: int,
    b: float,
    mem: float,
    causal: bool,
    bottom_right: bool,
) -> float:
    """Upper bound achieved by concrete FlashAttention-2, d_v-sliced FA2, and unfused attention."""
    pairs_ph, n_q_eff, n_k_eff = native_graph.sdpa_active_counts(n_q, n_k, causal, bottom_right)
    q_comp = batch * (
        h_q * (n_q_eff * d_q * b + n_q * d_v * b)
        + h_kv * n_k_eff * (d_q * b + d_v * b)
    )
    if pairs_ph <= 0:
        return q_comp
    group = max(1, h_q // max(1, h_kv))
    m_w = mem / b
    candidates: list[float] = []

    # 1. FA2 Q-outer (hold Br query rows of Q + O in fast memory, stream active KV).
    br_max = int(math.floor(m_w / max(1.0, float(d_q + d_v))))
    if br_max >= 1:
        # Stack group query heads per KV group: effective N_q = group * n_q_eff
        br = min(group * int(n_q_eff), br_max)
        # Active KV fraction for causal masking across tiles
        active_frac = pairs_ph / max(1.0, float(n_q * n_k))
        n_q_tiles = math.ceil((group * n_q_eff) / br)
        # Upper-bound KV reads across tiles (exact for non-causal; slightly conservative for causal)
        kv_reads = batch * h_kv * n_q_tiles * (n_k_eff * active_frac + min(n_k_eff, float(br))) * (d_q + d_v) * b
        # Tighter exact tile loop when n_q <= 4096
        if causal and n_q <= 4096:
            kv_exact = 0.0
            br_head = max(1, min(int(n_q), br))
            for i0 in range(0, n_q, br_head):
                i1 = min(n_q, i0 + br_head) - 1
                if not bottom_right:
                    k_lim = min(n_k, i1 + 1)
                else:
                    k_lim = min(n_k, i1 + 1 + n_k - n_q)
                if k_lim > 0:
                    kv_exact += k_lim * (d_q + d_v) * b
            # With GQA group packing, pack g_pack heads per tile
            g_pack = min(group, max(1, br_max // max(1, br_head * (d_q + d_v))))
            kv_reads = min(kv_reads, batch * h_kv * math.ceil(group / g_pack) * kv_exact)
        candidates.append(
            batch * h_q * (n_q_eff * d_q + n_q * d_v) * b + kv_reads
        )

    # 2. FA2 KV-outer (hold Bc KV rows of K + V, stream Q and accumulate O).
    bc_max = int(math.floor(m_w / max(1.0, float(d_q + d_v))))
    if bc_max >= 1:
        bc = min(int(n_k_eff), bc_max)
        n_kv_tiles = math.ceil(n_k_eff / bc)
        q_io = batch * h_q * n_kv_tiles * (n_q_eff * d_q + 2.0 * n_q * d_v) * b
        candidates.append(batch * h_kv * n_k_eff * (d_q + d_v) * b + q_io)

    # 3. d_v-sliced FA2 when d_v > d_q: split d_v into slices of width d_q.
    if d_v > d_q:
        dv_slice = max(1, min(d_v, d_q))
        n_slices = math.ceil(d_v / dv_slice)
        br_s = int(math.floor(m_w / max(1.0, float(d_q + dv_slice))))
        if br_s >= 1:
            n_q_tiles = math.ceil((group * n_q_eff) / min(group * int(n_q_eff), br_s))
            q_sliced = batch * (
                h_q * (n_slices * n_q_eff * d_q + n_q * d_v) * b
                + h_kv * n_slices * n_q_tiles * n_k_eff * (d_q + dv_slice) * b
            )
            candidates.append(q_sliced)

    # 4. Unfused materialized-score attention (two tiled GEMMs + materialize S/P).
    q_s_mat = batch * h_q * pairs_ph * b
    q_gemm1 = _best_gemm_schedule_bytes(
        int(n_q), int(n_k), d_q, batch * h_q, b, b, b, mem
    )
    q_gemm2 = _best_gemm_schedule_bytes(
        int(n_q), d_v, int(n_k), batch * h_q, b, b, b, mem
    )
    candidates.append(q_gemm1 + q_gemm2 + 2.0 * q_s_mat)

    return max(q_comp, min(candidates)) if candidates else q_comp


def _best_sdpa_bwd_schedule_bytes(
    batch: int,
    h_q: int,
    h_kv: int,
    n_q: int,
    n_k: int,
    d_q: int,
    d_v: int,
    b: float,
    mem: float,
    causal: bool,
    bottom_right: bool,
    g_q: bool,
    g_k: bool,
    g_v: bool,
    allow_saved_p: bool,
) -> float:
    """Upper bound achieved by realizable FA2 backward (single-pass, 2-pass, unfused, saved-P)."""
    if not (g_q or g_k or g_v):
        return 0.0
    pairs_ph, n_q_eff, n_k_eff = native_graph.sdpa_active_counts(n_q, n_k, causal, bottom_right)
    q_comp = native_graph.sdpa_io_bwd_exact(
        native_graph.SdpaDesc(
            batch=batch, h_q=h_q, h_kv=h_kv, n_q=n_q, n_k=n_k, d_q=d_q, d_v=d_v,
            b_q=b, b_k=b, b_v=b, b_o=b, causal=causal, bottom_right=bottom_right,
            g_q=g_q, g_k=g_k, g_v=g_v, allow_saved_p=allow_saved_p,
        ),
        1e30,  # Infinite fast memory => exact compulsory floor
        1.0,
        False,
        allow_saved_p,
    )
    if pairs_ph <= 0:
        return q_comp
    group = max(1, h_q // max(1, h_kv))
    m_w = mem / b
    candidates: list[float] = []
    need_v = 1 if (g_q or g_k) else 0
    dq_row = (1 + int(g_q)) * d_q + d_v
    dk_row = (1 + int(g_k)) * d_q + (need_v + int(g_v)) * d_v

    # 1. Single-pass FA2 KV-outer backward
    bc_max = int(math.floor(m_w / max(1.0, float(dk_row))))
    if bc_max >= 1:
        bc = min(int(n_k_eff), bc_max)
        n_tiles = math.ceil(n_k_eff / bc)
        q_io = batch * h_q * n_tiles * n_q_eff * (d_q + d_v + (2 * d_q if g_q else 0)) * b
        kv_io = batch * h_kv * n_k_eff * dk_row * b
        candidates.append(q_io + kv_io)

    # 2. Single-pass FA2 Q-outer backward
    br_max = int(math.floor(m_w / max(1.0, float(dq_row))))
    if br_max >= 1:
        br = min(group * int(n_q_eff), br_max)
        n_tiles = math.ceil((group * n_q_eff) / br)
        q_io = batch * h_q * n_q_eff * dq_row * b
        kv_io = batch * h_kv * n_tiles * n_k_eff * (
            d_q + need_v * d_v + (2 * d_q if g_k else 0) + (2 * d_v if g_v else 0)
        ) * b
        candidates.append(q_io + kv_io)

    # 3. Unfused backward (recompute or saved P, then 1..3 tiled GEMMs)
    q_s_mat = batch * h_q * pairs_ph * b
    q_unfused = 0.0
    if allow_saved_p:
        q_unfused += q_s_mat  # Read saved P
    else:
        q_unfused += _best_gemm_schedule_bytes(int(n_q), int(n_k), d_q, batch * h_q, b, b, b, mem) + q_s_mat
    if g_v:
        q_unfused += _best_gemm_schedule_bytes(int(n_k), d_v, int(n_q), batch * h_q, b, b, b, mem)
    if g_q or g_k:
        q_unfused += _best_gemm_schedule_bytes(int(n_q), int(n_k), d_v, batch * h_q, b, b, b, mem) + q_s_mat
    if g_q:
        q_unfused += _best_gemm_schedule_bytes(int(n_q), d_q, int(n_k), batch * h_q, b, b, b, mem)
    if g_k:
        q_unfused += _best_gemm_schedule_bytes(int(n_k), d_q, int(n_q), batch * h_q, b, b, b, mem)
    candidates.append(q_unfused)

    return max(q_comp, min(candidates)) if candidates else q_comp


# ---------------------------------------------------------------------------
# CE-1 .. CE-12 Explicit Regression Suite
# ---------------------------------------------------------------------------


def test_ce1_gemm_distinct_and_aliased_exact() -> None:
    """CE-1: Distinct GEMM uses sharp constant 2 with -beta*P*M; aliased X@X^T uses constant 1."""
    d_distinct = native_graph.GemmDesc(m=32768, n=32768, k=32768, batch=1, b_a=2, b_b=2, b_c=2, aliased_ab=False)
    d_aliased = native_graph.GemmDesc(m=32768, n=32768, k=32768, batch=1, b_a=2, b_b=2, b_c=2, aliased_ab=True)
    q_dist = native_graph.gemm_io_exact(d_distinct, 96e6, 1.0, False, False)
    q_alias = native_graph.gemm_io_exact(d_aliased, 96e6, 1.0, False, False)
    # Symmetric tiled X@X^T achieves 13.466 GB; bound must be strictly <= 13.466 GB.
    assert q_alias <= 13.466e9
    # Distinct C-stationary achieves ~20.31 GB; sharp constant 2 matches to ~1.00x.
    assert 19.5e9 <= q_dist <= 20.5e9
    # Boundary subtraction guarantees small GEMMs fitting in M incur only compulsory traffic.
    d_tiny = native_graph.GemmDesc(m=32, n=32, k=32, batch=1, b_a=2, b_b=2, b_c=2)
    assert native_graph.gemm_hk_exact(d_tiny, 384 * 1024.0, 1.0, False, False) == 0.0


def test_ce2_unmaterialized_gemm_soundness() -> None:
    """CE-2: Unmaterialized nonlinear-epilogue GEMM cannot exceed stream-B schedule (0.245 GB)."""
    d_unmat = native_graph.GemmDesc(
        m=8860, n=8860, k=531, batch=1, b_a=2, b_b=2, b_c=2, output_materialized=False
    )
    q_bound = native_graph.gemm_io_exact(d_unmat, 384 * 1024.0, 1.0, False, False)
    q_stream_b = _best_gemm_schedule_bytes(
        8860, 8860, 531, 1, 2.0, 2.0, 2.0, 384 * 1024.0, output_materialized=False
    )
    assert q_bound <= q_stream_b + 1.0
    assert q_bound < 0.245e9


def test_ce3_ce4_ce5_sdpa_mla_causal_and_large_d() -> None:
    """CE-3 (MLA d_q > d_v), CE-4 (top-left causal N_q < N_k GQA), CE-5 (large-d unfused)."""
    # CE-3: DeepSeek MLA d_q=192, d_v=128 (FA2 achieves 9.395 GB)
    mla = native_graph.SdpaDesc(
        batch=1, h_q=32, h_kv=32, n_q=16384, n_k=16384, d_q=192, d_v=128, b_q=2, b_k=2, b_v=2, b_o=2
    )
    q_mla = native_graph.sdpa_io_fwd_exact(mla, 384 * 1024.0, 1.0, False)
    assert q_mla <= 9.395e9

    # CE-3b: d_v > d_q (d_v-slicing regime)
    dv_wide = native_graph.SdpaDesc(
        batch=1, h_q=4, h_kv=4, n_q=4096, n_k=4096, d_q=32, d_v=256, b_q=2, b_k=2, b_v=2, b_o=2
    )
    q_dv_wide = native_graph.sdpa_io_fwd_exact(dv_wide, 128 * 1024.0, 1.0, False)
    q_dv_sched = _best_sdpa_fwd_schedule_bytes(
        1, 4, 4, 4096, 4096, 32, 256, 2.0, 128 * 1024.0, False, False
    )
    assert q_dv_wide <= q_dv_sched * 1.0001

    # CE-4: Top-left causal GQA N_q=1024 < N_k=16384 (FA2 achieves 29.58 MB)
    tl_gqa = native_graph.SdpaDesc(
        batch=1, h_q=32, h_kv=4, n_q=1024, n_k=16384, d_q=128, d_v=128,
        b_q=2, b_k=2, b_v=2, b_o=2, causal=True, bottom_right=False,
    )
    q_tl = native_graph.sdpa_io_fwd_exact(tl_gqa, 384 * 1024.0, 1.0, False)
    assert q_tl <= 29.58e6
    # Bottom-right causal has strictly more active pairs when N_q < N_k
    br_gqa = native_graph.SdpaDesc(
        batch=1, h_q=32, h_kv=4, n_q=1024, n_k=16384, d_q=128, d_v=128,
        b_q=2, b_k=2, b_v=2, b_o=2, causal=True, bottom_right=True,
    )
    assert native_graph.sdpa_io_fwd_exact(br_gqa, 384 * 1024.0, 1.0, False) > q_tl

    # CE-5: Large-d FP32 unfused attention regime (unfused achieves 1.172 GB)
    large_d = native_graph.SdpaDesc(
        batch=1, h_q=1, h_kv=1, n_q=4096, n_k=4096, d_q=512, d_v=512, b_q=4, b_k=4, b_v=4, b_o=4
    )
    q_ld = native_graph.sdpa_io_fwd_exact(large_d, 100 * 1024.0, 1.0, False)
    assert q_ld <= 1.172e9


def test_ce6_sdpa_backward_all_7_masks_and_train_store() -> None:
    """CE-6: All 7 backward gradient masks match Z3-proven constants {4,6,6,8,9,9,12}."""
    expected_constants = {
        (False, False, True): 4.0,
        (True, False, False): 6.0,
        (False, True, False): 6.0,
        (False, True, True): 8.0,
        (True, False, True): 9.0,
        (True, True, False): 9.0,
        (True, True, True): 12.0,
    }
    n, d, b, mem = 8192, 64, 2.0, 256 * 1024.0
    # In FlashAttention regime (M >> d^2), Q_bwd ~ C_bwd * N^2 * d^2 * b^2 / M
    base_scale = (n * n * d * d * b * b) / mem
    for (gq, gk, gv), c_exp in expected_constants.items():
        desc = native_graph.SdpaDesc(
            batch=1, h_q=1, h_kv=1, n_q=n, n_k=n, d_q=d, d_v=d,
            b_q=b, b_k=b, b_v=b, b_o=b, g_q=gq, g_k=gk, g_v=gv,
        )
        q_bwd = native_graph.sdpa_io_bwd_exact(desc, mem, 1.0, False, False)
        # Account for the exact `-mem` boundary subtraction in Theorem 4.2.
        ratio = (q_bwd + mem) / base_scale
        assert abs(ratio - c_exp) < 1e-2, f"mask={(gq, gk, gv)} got C={ratio:.4f}, expected {c_exp}"

    # TrainStore with pre-saved P on dV-only skips Q and K reads when N^2*b < Q+K reads.
    dv_small = native_graph.SdpaDesc(
        batch=1, h_q=1, h_kv=1, n_q=64, n_k=64, d_q=256, d_v=256,
        b_q=2, b_k=2, b_v=2, b_o=2, g_q=False, g_k=False, g_v=True,
    )
    q_remat = native_graph.sdpa_io_bwd_exact(dv_small, 1e12, 1.0, False, False)
    q_store = native_graph.sdpa_io_bwd_exact(dv_small, 1e12, 1.0, False, True)
    assert q_store < q_remat


def test_ce7_ktier_gpu_onchip_capacity_and_cold_vs_warm() -> None:
    """CE-7: True SM on-chip capacity (L1+SMEM+RF+TMEM) and Cold vs. Warm L2 residency."""
    assert GPU_PRESETS["rtx5090"].sm_onchip_bytes() == pytest.approx(384 * 1024.0)
    assert GPU_PRESETS["h100"].sm_onchip_bytes() == pytest.approx(512 * 1024.0)
    assert GPU_PRESETS["b200"].sm_onchip_bytes() == pytest.approx(768 * 1024.0)

    rtx = GPU_PRESETS["rtx5090"]
    ifaces = resolve_interfaces(rtx.memory_hierarchy())
    hbm_iface = next(i for i in ifaces if i.level_name == "hbm")
    assert hbm_iface.capacity_below_aggregate == pytest.approx(96e6 + 170 * 384 * 1024.0)

    class _RMSNorm(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.w

    dag = dag_from_torch_module(_RMSNorm(1024), (4096, 1024), dtype="bf16", gpu=rtx)
    compiled = compile_dag(dag)
    rep_cold = compiled.evaluate(rtx, "forward", cache_regime="cold")
    rep_warm = compiled.evaluate(rtx, "forward", cache_regime="warm")
    assert rep_cold["binding_tier"] == "hbm"
    assert rep_cold["T_abs_floor_us"] == pytest.approx(16.779e6 / rtx.BW * 1e6, rel=1e-2)
    assert rep_warm["binding_tier"] == "l2"
    assert rep_warm["tier_traffic_MB"]["hbm"] == 0.0
    assert rep_warm["T_abs_floor_us"] == pytest.approx(16.779e6 / (rtx.l2_bw_gbs * 1e9) * 1e6, rel=1e-2)
    assert rep_warm["T_abs_floor_us"] < rep_cold["T_abs_floor_us"] / 3.0

    # Also verify PyTorch F.rms_norm (decomposed by FakeTensor into 8 ATen ops) fuses to S_crit=1.
    class _FnRMSNorm(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.rms_norm(x, (x.shape[-1],), self.w)

    rtx_env = GPU_PRESETS["rtx5090_envelope"]
    fn_dag = dag_from_torch_module(_FnRMSNorm(1024), (4096, 1024), dtype="bf16", gpu=rtx_env)
    fn_warm = evaluate_dag_bounds(fn_dag, rtx_env, phase="forward", cache_regime="warm")
    assert fn_warm["S_crit_fwd"] == 1.0
    assert fn_warm["binding_tier"] == "l2"
    assert fn_warm["T_abs_floor_us"] < 3.0  # Soundly below live RTX 5090 5.51 us!


def test_ce8_stages_simultaneous_multi_tier_not_serial() -> None:
    """CE-8: stages.evaluate uses simultaneous max(miss/BW_HBM, bytes/BW_L2), never serial sum."""
    m = native_stages.Machine(100.0, 10.0, 1.0, 3.0, 200.0, 40.0)
    p = native_stages.Policy(2.0, 2.0, 0.8)
    trace = native_stages.Trace(
        [(400.0, 20.0), (100.0, 80.0)],
        minimum_io=60.0,
        unfused_bytes=180.0,
        kernels=4,
        serial_steps=[1.0, 2.0],
        backward_ratios=[0.5, 2.0],
        cache_hits=[0.0, 40.0],
        parameter_bytes=40.0,
        peak_activation_bytes=80.0,
        max_reuse=2,
        parameter_reads=[],
        weight_scale=1.0,
        activation_scale=1.0,
    )
    est = native_stages.evaluate(trace, m, p)
    # Stage 0: 4.0; Stage 1: max(40/10, 80/40) = max(4.0, 2.0) = 4.0 -> total 8.0 (NOT serial 9.0!)
    assert est.resident is True
    assert est.cached_forward == pytest.approx(8.0)


def test_ce9_six_field_boundary_frozen_backbone_and_bias_add() -> None:
    """CE-9: FrozenBackbone and BiasAdd never overcharge 2*full backward compulsory."""
    gpu = GPU_PRESETS["rtx5090"]

    class _FrozenBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Linear(4096, 4096, bias=False)
            self.backbone.weight.requires_grad_(False)
            self.head = nn.Linear(4096, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(F.relu(self.backbone(x)))

    dag_frz = dag_from_torch_module(
        _FrozenBackbone(), (128, 4096), dtype="bf16", gpu=gpu, input_requires_grad=False
    )
    assert dag_frz.diff_input_bytes == 0.0
    assert dag_frz.trainable_param_bytes == pytest.approx(4096 * 64 * 2)
    assert dag_frz.diff_output_bytes == pytest.approx(128 * 64 * 2)
    rep_frz = evaluate_dag_bounds(dag_frz, gpu, phase="train_store")
    assert rep_frz["Q_min_io_MB"] < 37.6

    class _BiasAdd(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.b = nn.Parameter(torch.zeros(4096, 4096))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.b

    dag_bias = dag_from_torch_module(
        _BiasAdd(), (4096, 4096), dtype="bf16", gpu=gpu, input_requires_grad=False
    )
    rep_bias = evaluate_dag_bounds(dag_bias, gpu, phase="train_store")
    # 3 tensors forward (3 * 33.554 MB) + dY read + dB write (2 * 33.554 MB) = 167.772 MB exact
    assert rep_bias["Q_min_io_MB"] == pytest.approx(5 * 4096 * 4096 * 2 / 1e6, rel=1e-4)


def test_ce10_train_optimal_dominates_store_and_remat() -> None:
    """CE-10: O(n log n) TrainOptimal is always <= min(TrainStore, TrainRemat)."""
    gpu = GPU_PRESETS["h100"]

    class _SmallBatchMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(2048, 2048, bias=False) for _ in range(4)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = F.gelu(layer(x))
            return x

    dag = dag_from_torch_module(_SmallBatchMLP(), (512, 2048), dtype="bf16", gpu=gpu)
    compiled = compile_dag(dag)
    r_store = compiled.evaluate(gpu, "train_store")
    r_remat = compiled.evaluate(gpu, "train_remat")
    r_opt = compiled.evaluate(gpu, "train_optimal")
    assert r_opt["T_abs_floor_us"] <= min(r_store["T_abs_floor_us"], r_remat["T_abs_floor_us"]) + 1e-9
    assert r_opt["T_stage_floor_us"] <= min(r_store["T_stage_floor_us"], r_remat["T_stage_floor_us"]) + 1e-9


def test_ce11_w4a16_hong_kung_sqrt_scaling() -> None:
    """CE-11: W4A16 GEMM HK scales as sqrt(b_A * b_B * b_C), never linearly in weight_scale."""
    gpu = GPU_PRESETS["rtx5090"]
    with torch.device("meta"):
        lin = nn.Linear(32768, 32768, bias=False)
    dag = dag_from_torch_module(lin, (32768, 32768), dtype="w4a16", gpu=gpu)
    rep = evaluate_dag_bounds(dag, gpu, phase="forward")
    # True W4A16 HK at 162.85 MB aggregate on-chip: ~7,472.6 MB (vs old buggy 12,753.3 MB!)
    assert rep["tier_hk_MB"]["hbm"] < 7600.0
    assert rep["tier_hk_MB"]["hbm"] > 7200.0


def test_ce12_wide_linear_fused_backward_exact() -> None:
    """CE-12: WideLinear(4096, 16, 4096) reads dY once and writes dX with act_in_bytes (131 KB)."""
    gpu = GPU_PRESETS["rtx5090"]
    dag = dag_from_torch_module(
        nn.Linear(16, 4096, bias=False),
        (4096, 16),
        dtype="bf16",
        gpu=gpu,
        input_requires_grad=True,
    )
    node = dag.nodes[0]
    # dY=33.55 MB, X=0.131 MB, W=0.131 MB => fused bwd store = 33.55 + 2*0.131 + 2*0.131 = 34.08 MB
    assert node.Q_bwd_store == pytest.approx(
        4096 * 4096 * 2 + 4 * 4096 * 16 * 2, rel=1e-4
    )
    rep = evaluate_dag_bounds(dag, gpu, phase="train_store")
    expected_stage_us = (node.Q_fwd + node.Q_bwd_store) / gpu.BW * 1e6
    assert rep["T_stage_floor_us"] == pytest.approx(expected_stage_us, rel=1e-4)
    assert rep["T_stage_floor_us"] < 38.0  # Fixed from unsound 56.61 us!


# ---------------------------------------------------------------------------
# 2,000-Shape Randomized Analytical Dominance Fuzz Tests
# ---------------------------------------------------------------------------


def test_fuzz_1000_gemm_shapes_zero_violations() -> None:
    """1,000 randomized GEMMs (distinct, aliased, unmaterialized, mixed-dtype): 0 violations."""
    rng = random.Random(20261224)
    for idx in range(1000):
        aliased = (idx % 5 == 0)
        unmat = (idx % 4 == 1)
        batch = rng.choice([1, 1, 2, 4])
        m = rng.choice([1, 7, 32, 64, 128, 256, 512, 1024, 4096, 8192])
        n = m if aliased else rng.choice([1, 16, 64, 128, 256, 512, 1024, 4096, 8192])
        k = rng.choice([1, 8, 32, 64, 128, 256, 512, 1024, 4096])
        b_a = rng.choice([0.5, 1.0, 2.0, 4.0])
        b_b = b_a if aliased else rng.choice([0.5, 1.0, 2.0, 4.0])
        b_c = rng.choice([1.0, 2.0, 4.0])
        mem = rng.choice([32 * 1024.0, 128 * 1024.0, 384 * 1024.0, 2 * 1024 * 1024.0, 96e6])
        desc = native_graph.GemmDesc(
            m=m, n=n, k=k, batch=batch, b_a=b_a, b_b=b_b, b_c=b_c,
            aliased_ab=aliased, output_materialized=not unmat,
        )
        bound = native_graph.gemm_io_exact(desc, mem, 1.0, False, False)
        actual = _best_gemm_schedule_bytes(
            m, n, k, batch, b_a, b_b, b_c, mem,
            aliased_ab=aliased, output_materialized=not unmat,
        )
        assert bound <= actual * (1.0 + 1e-6), (
            f"GEMM violation at idx={idx}: shape=({batch},{m},{n},{k}) "
            f"b=({b_a},{b_b},{b_c}) alias={aliased} unmat={unmat} M={mem} "
            f"bound={bound:.2f} > actual={actual:.2f}"
        )


def test_fuzz_1000_sdpa_fwd_and_bwd_shapes_zero_violations() -> None:
    """1,000 randomized SDPA shapes (500 fwd + 500 bwd across all 7 masks): 0 violations."""
    rng = random.Random(20261225)
    masks = [
        (False, False, True),
        (True, False, False),
        (False, True, False),
        (False, True, True),
        (True, False, True),
        (True, True, False),
        (True, True, True),
    ]
    for idx in range(500):
        batch = rng.choice([1, 2])
        h_kv = rng.choice([1, 2, 4, 8])
        group = rng.choice([1, 2, 4, 8])
        h_q = h_kv * group
        n_q = rng.choice([1, 16, 64, 256, 1024, 2048])
        n_k = rng.choice([16, 64, 256, 1024, 2048, 4096])
        d_q = rng.choice([16, 32, 64, 128, 192, 256])
        d_v = rng.choice([16, 32, 64, 128, 256])
        b = rng.choice([1.0, 2.0, 4.0])
        causal = rng.choice([False, True])
        bottom_right = rng.choice([False, True]) if causal else False
        mem = rng.choice([64 * 1024.0, 128 * 1024.0, 384 * 1024.0, 2 * 1024 * 1024.0])

        desc = native_graph.SdpaDesc(
            batch=batch, h_q=h_q, h_kv=h_kv, n_q=n_q, n_k=n_k, d_q=d_q, d_v=d_v,
            b_q=b, b_k=b, b_v=b, b_o=b, causal=causal, bottom_right=bottom_right,
        )
        bound_f = native_graph.sdpa_io_fwd_exact(desc, mem, 1.0, False)
        actual_f = _best_sdpa_fwd_schedule_bytes(
            batch, h_q, h_kv, n_q, n_k, d_q, d_v, b, mem, causal, bottom_right
        )
        assert bound_f <= actual_f * (1.0 + 1e-6), (
            f"SDPA fwd violation idx={idx}: B={batch} Hq={h_q} Hkv={h_kv} "
            f"Nq={n_q} Nk={n_k} dq={d_q} dv={d_v} b={b} causal={causal} br={bottom_right} "
            f"M={mem} bound={bound_f:.2f} > actual={actual_f:.2f}"
        )

        gq, gk, gv = masks[idx % len(masks)]
        allow_saved = (idx % 2 == 0)
        desc_b = native_graph.SdpaDesc(
            batch=batch, h_q=h_q, h_kv=h_kv, n_q=n_q, n_k=n_k, d_q=d_q, d_v=d_v,
            b_q=b, b_k=b, b_v=b, b_o=b, causal=causal, bottom_right=bottom_right,
            g_q=gq, g_k=gk, g_v=gv, allow_saved_p=allow_saved,
        )
        bound_b = native_graph.sdpa_io_bwd_exact(desc_b, mem, 1.0, False, allow_saved)
        actual_b = _best_sdpa_bwd_schedule_bytes(
            batch, h_q, h_kv, n_q, n_k, d_q, d_v, b, mem, causal, bottom_right,
            gq, gk, gv, allow_saved,
        )
        assert bound_b <= actual_b * (1.0 + 1e-6), (
            f"SDPA bwd violation idx={idx}: mask={(gq,gk,gv)} saved={allow_saved} "
            f"Nq={n_q} Nk={n_k} dq={d_q} dv={d_v} M={mem} bound={bound_b:.2f} > actual={actual_b:.2f}"
        )


# ---------------------------------------------------------------------------
# Multi-Platform Hardware-Independent K-Tier Sweeps & Monotonicity
# ---------------------------------------------------------------------------


def test_hardware_independent_ktier_sweep_gpu_cpu_apple() -> None:
    """One compiled Plan sweeps GPU, 3-level CPU cache, and Apple Silicon without re-tracing."""
    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Linear(1024, 4096, bias=False)
            self.w2 = nn.Linear(4096, 1024, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w2(F.silu(self.w1(x)))

    dag = dag_from_torch_module(_MiniBlock(), (64, 1024), dtype="bf16")
    plan = compile_dag(dag)
    targets = [
        GPU_PRESETS["rtx5090"],
        GPU_PRESETS["rtx5090_envelope"],
        GPU_PRESETS["h100"],
        GPU_PRESETS["b200"],
        GPU_PRESETS["cpu_epyc_9654"],
        GPU_PRESETS["cpu_xeon_8592"],
        GPU_PRESETS["apple_m4_pro"],
    ]
    cold_rows = plan.sweep(targets, "forward", cache_regime="cold")
    warm_rows = plan.sweep(targets, "forward", cache_regime="warm")
    assert len(cold_rows) == len(targets)
    for c_row, w_row in zip(cold_rows, warm_rows, strict=True):
        assert c_row["T_abs_floor_us"] > 0.0
        assert w_row["T_abs_floor_us"] <= c_row["T_abs_floor_us"] + 1e-9
        assert c_row["binding_tier"] in c_row["tier_time_us"]

    # CPU EPYC 9654 exposes 4 crossing interfaces: l1d, l2, l3, dram.
    epyc_row = cold_rows[4]
    assert set(epyc_row["tier_time_us"]) == {"l1d", "l2", "l3", "dram"}
    # Apple M4 Pro exposes l2_slc, unified_ram, nvme_swap.
    apple_row = cold_rows[6]
    assert {"l2_slc", "unified_ram"}.issubset(apple_row["tier_time_us"])

    # Monotonicity: inclusive_with_inner=False yields >= cumulative capacity than True.
    exclusive_tiers = (
        MemoryTier("l1", 32 * 1024.0, 0.0, num_domains=8, inclusive_with_inner=False, tier_class="on_chip_local", non_inclusive_storage=True),
        MemoryTier("l2", 256 * 1024.0, 2e12, num_domains=8, inclusive_with_inner=False, tier_class="shared_cache"),
        MemoryTier("l3", 16 * 1024 * 1024.0, 1e12, num_domains=1, inclusive_with_inner=False, tier_class="shared_cache"),
    )
    inclusive_tiers = (
        exclusive_tiers[0],
        replace(exclusive_tiers[1], inclusive_with_inner=True),
        replace(exclusive_tiers[2], inclusive_with_inner=True),
    )
    m_exc = cumulative_capacities(exclusive_tiers)
    m_inc = cumulative_capacities(inclusive_tiers)
    assert all(e >= i for e, i in zip(m_exc, m_inc, strict=True))

    # Peer bypass monotonicity: disabling cluster DSM bypass increases L2 HK traffic (never lowers it).
    rtx = GPU_PRESETS["rtx5090"]
    big_dag = dag_from_torch_module(nn.Linear(4096, 4096, bias=False), (4096, 4096), dtype="bf16")
    big_plan = compile_dag(big_dag)
    r_bypass = big_plan.evaluate(rtx, "forward", allow_peer_bypass=True)
    r_nobypass = big_plan.evaluate(rtx, "forward", allow_peer_bypass=False)
    assert r_nobypass["tier_hk_MB"]["l2"] >= r_bypass["tier_hk_MB"]["l2"]


# ---------------------------------------------------------------------------
# Mixed-Precision Preservation & Architecture SFU Ratio Checks
# ---------------------------------------------------------------------------


def test_mixed_precision_float_upcast_preserved_in_meta_trace() -> None:
    """Explicit `.float()` inside a BF16 model preserves FP32 `compute_dtype` on LayerNorm."""
    class _MixedBlock(nn.Module):
        def __init__(self, d: int = 256) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(d)
            self.fc = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.ln(x.float()).to(x.dtype)
            return self.fc(h)

    dag = dag_from_torch_module(_MixedBlock(), (32, 256), dtype="bf16", gpu=GPU_PRESETS["rtx5090"])
    assert dag.notes["trace_error"] is None
    ln_nodes = [n for n in dag.nodes if "layer_norm" in n.name]
    gemm_nodes = [n for n in dag.nodes if n.kind == "gemm"]
    assert ln_nodes, "expected native_layer_norm node"
    assert gemm_nodes, "expected linear/gemm node"
    assert ln_nodes[0].compute_dtype == "float32"
    assert ln_nodes[0].attrs["operand_dtypes"][0] == "float32"
    assert gemm_nodes[0].compute_dtype == "bfloat16"


def test_architecture_sfu_fp32_ratios() -> None:
    """Verified hardware SFU:FP32 ratios (0.125 on sm70/75/80; 0.0625 on sm89/90/100/120)."""
    for arch in ("sm70", "sm75", "sm80"):
        assert ARCHITECTURES[arch].sfu_fp32_ratio == pytest.approx(0.125)
    for arch in ("sm89", "sm90", "sm100", "sm120"):
        assert ARCHITECTURES[arch].sfu_fp32_ratio == pytest.approx(0.0625)
