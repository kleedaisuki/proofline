"""Associativity witnesses, policy-driven chunk planning and scan code generation."""

from __future__ import annotations

import ast
import math
import random
from typing import Any, Mapping

from proofline._native.hardware import score
from proofline._utils import strict_int as _strict_int
from proofline.compiler.kernel_forge import plan_launch_strategy
from proofline.config import settings
from proofline.discovery.policies import ALGEBRA, SCAN_COSTS, ScanCost, api_flag
from proofline.discovery.policies import ONLINE_MONOID_OPS as ONLINE_MONOID_OPS
from proofline.discovery.policies import SEMIRING_KINDS as SEMIRING_KINDS
from proofline.discovery.stability import (
    _norm_dtype,
    _resolve_gpu,
    check_algebraic_stability,
)
from proofline.hardware.devices import GPU, dtype_bytes


def _render_chunkwise_ssd_triton(seq_len: int, hidden_dim: int, state_dim: int, chunk_size: int) -> str:
    """Emit AST-verified runnable Chunkwise SSD / Linear Recurrence Triton + PyTorch Dual scaffold."""
    return (
        f'"""Proofline Discover Chunkwise SSD / Associative Scan scaffold (T={seq_len}, D={hidden_dim}, N={state_dim}, C={chunk_size}).\n'
        "Converts O(T) serial memory-bound recurrence into Tensor-Core intra-chunk MatMul + O(T/C) inter-chunk state scan.\n"
        '"""\n'
        "import torch\n"
        "try:\n"
        "    import triton\n"
        "    import triton.language as tl\n"
        "except ImportError:\n"
        "    triton = None\n"
        "    tl = None\n\n"
        "if triton is not None:\n"
        "    @triton.jit\n"
        "    def proofline_chunk_state_scan_kernel(\n"
        "        a_chunk_ptr, b_chunk_ptr, state_out_ptr,\n"
        "        num_chunks, state_elems,\n"
        "        stride_c, stride_e,\n"
        "        BLOCK_E: tl.constexpr,\n"
        "    ):\n"
        "        # Inter-chunk associative affine scan over T/C chunks (C-fold fewer steps than per-token loop)\n"
        "        pid = tl.program_id(0)\n"
        "        offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)\n"
        "        mask = offs < state_elems\n"
        "        h = tl.zeros((BLOCK_E,), dtype=tl.float32)\n"
        "        for c in range(0, num_chunks):\n"
        "            a = tl.load(a_chunk_ptr + c * stride_c + offs * stride_e, mask=mask, other=1.0).to(tl.float32)\n"
        "            b = tl.load(b_chunk_ptr + c * stride_c + offs * stride_e, mask=mask, other=0.0).to(tl.float32)\n"
        "            h = a * h + b\n"
        "            tl.store(state_out_ptr + c * stride_c + offs * stride_e, h.to(state_out_ptr.dtype.element_ty), mask=mask)\n\n"
        "def launch_chunkwise_ssd_dual(x: torch.Tensor, decay_log: torch.Tensor, B_proj: torch.Tensor, C_proj: torch.Tensor) -> torch.Tensor:\n"
        '    """Chunkwise SSD Dual: Tensor-Core intra-chunk GEMM + inter-chunk associative scan (handles arbitrary seq_len & real decay_log)."""\n'
        "    bsz, seq_t, d_model = x.shape\n"
        f"    chunk = {int(chunk_size)}\n"
        "    pad = (chunk - (seq_t % chunk)) % chunk\n"
        "    if pad > 0:\n"
        "        x = torch.nn.functional.pad(x, (0, 0, 0, pad))\n"
        "        decay_log = torch.nn.functional.pad(decay_log, (0, pad))\n"
        "        B_proj = torch.nn.functional.pad(B_proj, (0, 0, 0, pad))\n"
        "        C_proj = torch.nn.functional.pad(C_proj, (0, 0, 0, pad))\n"
        "    seq_pad = seq_t + pad\n"
        "    n_chunks = seq_pad // chunk\n"
        "    state_n = B_proj.shape[-1]\n"
        "    xc = x.view(bsz, n_chunks, chunk, d_model)\n"
        "    bc = B_proj.view(bsz, n_chunks, chunk, state_n)\n"
        "    cc = C_proj.view(bsz, n_chunks, chunk, state_n)\n"
        "    # Intra-chunk causal lower-triangular decay matrix L (safe mask before exp, exact for any real decay_log)\n"
        "    dc = decay_log.view(bsz, n_chunks, chunk)\n"
        "    csum = torch.cumsum(dc.float(), dim=-1)\n"
        "    diff = csum.unsqueeze(-1) - csum.unsqueeze(-2)\n"
        "    tril = torch.tril(torch.ones((chunk, chunk), device=x.device, dtype=torch.bool))\n"
        "    L = torch.exp(diff.masked_fill(~tril, 0.0)).masked_fill(~tril, 0.0).to(x.dtype)\n"
        "    # 1. Intra-chunk quadratic matmul on Tensor Cores: Y_diag = (L * (C @ B^T)) @ X\n"
        "    cb = torch.matmul(cc, bc.transpose(-1, -2)) * L\n"
        "    y_diag = torch.matmul(cb, xc)\n"
        "    # 2. Chunk summary states -> inter-chunk scan\n"
        "    end_decay = torch.exp(csum[..., -1:] - csum).to(x.dtype)\n"
        "    b_state = torch.matmul((bc * end_decay.unsqueeze(-1)).transpose(-1, -2), xc)  # (B, n_chunks, N, D)\n"
        "    a_chunk = torch.exp(csum[..., -1]).unsqueeze(-1).unsqueeze(-1).expand_as(b_state).contiguous()\n"
        "    b_flat = b_state.reshape(bsz, n_chunks, state_n * d_model).contiguous()\n"
        "    a_flat = a_chunk.reshape(bsz, n_chunks, state_n * d_model).contiguous()\n"
        "    if triton is not None and x.is_cuda:\n"
        "        states = torch.empty_like(b_flat)\n"
        "        for bi in range(bsz):\n"
        "            grid = (triton.cdiv(state_n * d_model, 256),)\n"
        "            proofline_chunk_state_scan_kernel[grid](a_flat[bi], b_flat[bi], states[bi], n_chunks, state_n * d_model, b_flat.stride(1), 1, BLOCK_E=256)\n"
        "    else:\n"
        "        states = blelloch_affine_scan_torch(a_flat.float(), b_flat.float()).to(b_flat.dtype)\n"
        "    prev_states = torch.cat([torch.zeros_like(states[:, :1]), states[:, :-1]], dim=1).view(bsz, n_chunks, state_n, d_model)\n"
        "    # 3. Off-diagonal state contribution via Tensor Core GEMM\n"
        "    start_decay = torch.exp(csum).to(x.dtype).unsqueeze(-1)\n"
        "    y_off = torch.matmul(cc * start_decay, prev_states)\n"
        "    return (y_diag + y_off).view(bsz, seq_pad, d_model)[:, :seq_t, :]\n\n"
        "def blelloch_affine_scan_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:\n"
        '    """O(log T) Hillis-Steele / Blelloch parallel associative scan for h_t = a_t * h_{t-1} + b_t along dim=1."""\n'
        "    seq_t = a.shape[1]\n"
        "    aa = a.clone()\n"
        "    bb = b.clone()\n"
        "    offset = 1\n"
        "    while offset < seq_t:\n"
        "        a_prev = aa[:, :-offset]\n"
        "        b_prev = bb[:, :-offset]\n"
        "        a_cur = aa[:, offset:]\n"
        "        b_cur = bb[:, offset:]\n"
        "        new_a = a_cur * a_prev\n"
        "        new_b = a_cur * b_prev + b_cur\n"
        "        aa = torch.cat([aa[:, :offset], new_a], dim=1)\n"
        "        bb = torch.cat([bb[:, :offset], new_b], dim=1)\n"
        "        offset <<= 1\n"
        "    return bb\n"
    )


def analyze_semiring_and_recurrence(
    kind: str | None = None,
    gpu: str | GPU | None = None,
    *,
    dtype: str | None = None,
    batch: int | None = None,
    seq_len: int | None = None,
    hidden_dim: int | None = None,
    state_dim: int | None = None,
    op_kind: str | None = None,
    emit_scaffold: bool | None = None,
) -> dict[str, Any]:
    """Certify semiring associativity & derive parallel scan / chunkwise dual / online monoid algorithms."""
    policy: Mapping[str, Any] = ALGEBRA["recurrence"]
    defaults: Mapping[str, Any] = settings("discover")
    if kind is None:
        kind = settings("discovery_api")["recurrence_kind"]
    k_norm = str(kind).strip().lower()
    if k_norm not in SEMIRING_KINDS:
        raise ValueError(f"kind must be one of {SEMIRING_KINDS}, got {kind!r}")
    dev = _resolve_gpu(gpu)
    dk = _norm_dtype(dtype)
    b_elem = float(dtype_bytes(dk))
    bsz = _strict_int(defaults["batch"] if batch is None else batch, "batch", min_val=1)
    t_len = _strict_int(defaults["seq_len"] if seq_len is None else seq_len, "seq_len", min_val=2)
    d_hid = _strict_int(
        defaults["semiring_hidden"] if hidden_dim is None else hidden_dim, "hidden_dim", min_val=1
    )
    n_st = _strict_int(defaults["state_dim"] if state_dim is None else state_dim, "state_dim", min_val=1)
    emit_scaffold = api_flag("emit_scaffold", emit_scaffold)

    f_eff = float(dev.peak_flops(dk))
    bw = float(dev.BW)
    inputs: tuple[float, ...] = (bsz, t_len, d_hid, n_st, b_elem)
    step_us_graph: float = dev.tau_graph * 1e6

    def _time(model: ScanCost, frame: tuple[float, ...]) -> float:
        work: float = model.work.evaluate(frame)
        traffic: float = model.traffic.evaluate(frame)
        overhead: float = model.overhead_us.evaluate(frame)
        if min(work, traffic, overhead) < 0:
            raise ValueError(f"{kind}: work, traffic and overhead must be nonnegative")
        return score(work, traffic, 0, f_eff, bw, 0) * 1e6 + overhead

    # Branch A: Online reduction monoids (Softmax, Attention, Welford LayerNorm, LogSumExp)
    if k_norm == "online_monoid":
        ok = str(defaults["op_kind"] if op_kind is None else op_kind).strip().lower()
        if ok not in ONLINE_MONOID_OPS:
            raise ValueError(f"op_kind must be one of {ONLINE_MONOID_OPS}, got {op_kind!r}")
        # Concrete associativity witness for the monoid operator
        rng = random.Random(7)
        if ok in ("softmax", "logsumexp", "attention"):
            # (m, l) monoid: (m1, l1) (+) (m2, l2) = (max(m1,m2), l1*exp(m1-m) + l2*exp(m2-m))
            def _op_ml(x: tuple[float, float], y: tuple[float, float]) -> tuple[float, float]:
                m = max(x[0], y[0])
                return (m, x[1] * math.exp(x[0] - m) + y[1] * math.exp(y[0] - m))

            e1, e2, e3 = [(rng.uniform(-3, 3), rng.uniform(0.1, 2.0)) for _ in range(3)]
            lhs = _op_ml(_op_ml(e1, e2), e3)
            rhs = _op_ml(e1, _op_ml(e2, e3))
            assoc_err = max(abs(lhs[0] - rhs[0]), abs(lhs[1] - rhs[1]))
            monoid_formula = "(m1, l1) ⊕ (m2, l2) = (max(m1,m2), l1·exp(m1-m) + l2·exp(m2-m))"
            naive_passes, online_passes = (
                (3, 1) if ok == "softmax" else ((2, 1) if ok == "logsumexp" else (4, 1))
            )
            stab = check_algebraic_stability(
                "online_softmax" if ok != "attention" else "online_attention", dk
            )
        else:
            # Chan-Golub-LeVeque parallel Welford monoid: (n, mu, M2)
            def _op_wf(
                x: tuple[float, float, float], y: tuple[float, float, float]
            ) -> tuple[float, float, float]:
                na, ma, m2a = x
                nb, mb, m2b = y
                nt = na + nb
                delta = mb - ma
                return (nt, ma + delta * (nb / nt), m2a + m2b + delta * delta * (na * nb / nt))

            e1, e2, e3 = [
                (float(rng.randint(2, 8)), rng.uniform(-5, 5), rng.uniform(0.5, 4.0)) for _ in range(3)
            ]
            lhs = _op_wf(_op_wf(e1, e2), e3)
            rhs = _op_wf(e1, _op_wf(e2, e3))
            assoc_err = max(abs(lhs[i] - rhs[i]) for i in range(3))
            monoid_formula = "(nA, μA, M2A) ⊕ (nB, μB, M2B) = (nA+nB, μA + δ·nB/n, M2A + M2B + δ²·nA·nB/n)"
            naive_passes, online_passes = (3, 1) if ok == "layernorm" else (2, 1)
            stab = check_algebraic_stability("welford_variance", dk)

        nel = float(bsz * t_len * d_hid)
        hbm_naive = float(naive_passes) * nel * b_elem
        hbm_online = float(online_passes + 1) * nel * b_elem  # 1 read + 1 final write
        t_naive = score(5.0 * nel, hbm_naive, naive_passes, f_eff, bw, dev.tau_graph) * 1e6
        t_online = score(5.0 * nel, hbm_online, 1, f_eff, bw, dev.tau_graph) * 1e6
        return {
            "kind": "semiring_online_monoid",
            "op_kind": ok,
            "device": dev.name,
            "dtype": dk,
            "associative": bool(assoc_err < policy["associativity_tolerance"]),
            "associativity_witness_err": float(f"{assoc_err:.3e}"),
            "monoid_operator": monoid_formula,
            "naive_hbm_passes": naive_passes,
            "online_hbm_passes": online_passes,
            "naive_wall_us": round(t_naive, 4),
            "online_wall_us": round(t_online, 4),
            "speedup_x": round(t_naive / max(t_online, 1e-9), 4),
            "stability": stab,
        }

    # Branch B: Nonlinear Recurrence (honestly FALSIFY semiring associativity!)
    if k_norm == "nonlinear_recurrence":
        # Witness: f_i(h) = tanh(a_i * h + b_i) cannot be composed into a single affine/rank-1 semiring state
        rng = random.Random(11)
        a1, b1, a2, b2, h0 = [rng.uniform(0.6, 1.4) for _ in range(5)]
        exact_2step = math.tanh(a2 * math.tanh(a1 * h0 + b1) + b2)
        linearized = math.tanh((a2 * a1) * h0 + (a2 * b1 + b2))
        gap = abs(exact_2step - linearized)
        nonlinear: ScanCost = SCAN_COSTS["nonlinear"]
        step_us: float = _time(nonlinear, inputs)
        scratch: float = nonlinear.scratch.evaluate(inputs)
        lp = plan_launch_strategy(
            step_us,
            dev,
            num_kernels_in_chain=t_len,
            static_shapes=True,
            can_fuse_megakernel=(scratch <= dev.sm_sram_bytes * 0.5),
            smem_union_kb=scratch / 1024.0,
        )
        return {
            "kind": "semiring_recurrence_analysis",
            "recurrence_kind": k_norm,
            "device": dev.name,
            "dtype": dk,
            "associative": False,
            "exact_parallel_scan_possible": False,
            "falsification_witness": {
                "nonlinearity": "tanh(a2 * tanh(a1 * h + b1) + b2) != tanh((a2*a1)*h + a2*b1 + b2)",
                "discrepancy": round(gap, 6),
            },
            "serial_depth_steps": t_len,
            "recommended_exact_strategy": lp["recommended_regime"],
            "launch_plan": lp,
            "non_exact_tier3_note": (
                "Because the recurrence is nonlinear, no exact O(log T) parallel scan exists without changing semantics. "
                "For exact semantics, fuse into `persistent_megakernel` / CUDA Graph to eliminate T-1 launches; "
                "only approximate fixed-point solvers (Picard / DEER Newton) can trade exactness for parallel depth."
            ),
        }

    # Branch C: Certified Associative Linear / Affine / SSD Recurrence
    # Witness exact semiring associativity: (A2, B2) o (A1, B1) = (A2*A1, A2*B1 + B2)
    rng = random.Random(19)

    def _comp(p2: tuple[float, float], p1: tuple[float, float]) -> tuple[float, float]:
        return (p2[0] * p1[0], p2[0] * p1[1] + p2[1])

    p1, p2, p3 = [(rng.uniform(0.5, 0.99), rng.uniform(-1.0, 1.0)) for _ in range(3)]
    lhs = _comp(p3, _comp(p2, p1))
    rhs = _comp(_comp(p3, p2), p1)
    assoc_err = max(abs(lhs[0] - rhs[0]), abs(lhs[1] - rhs[1]))

    # Compare 3 exact equivalent algorithms:
    # 1. Sequential per-token state recurrence: depth = T
    #    Per step: state update h_t = a_t * h_{t-1} + b_t * x_t (D * N elements) + readout c_t^T h_t
    sequential: ScanCost = SCAN_COSTS["sequential"]
    seq_exec_step_us: float = _time(sequential, inputs)
    seq_lp = plan_launch_strategy(
        seq_exec_step_us,
        dev,
        num_kernels_in_chain=t_len,
        static_shapes=True,
        can_fuse_megakernel=True,
        smem_union_kb=sequential.scratch.evaluate(inputs) / 1024.0,
    )
    reg_map = {r["regime"]: float(r["total_wall_us"]) for r in seq_lp["regimes"]}
    seq_eager_us = reg_map["eager_triton_python"]
    seq_graph_us = reg_map["cuda_graph_capture"]
    seq_mega_us = float(seq_lp["recommended_wall_us"])

    # 2. Blelloch Parallel Prefix Scan: depth = 2 * ceil(log2(T)), work = 2 * W_seq
    log_t = max(1, int(math.ceil(math.log2(t_len))))
    blelloch_depth = 2 * log_t
    blelloch_wall_us: float = _time(
        SCAN_COSTS["blelloch"],
        (*inputs, blelloch_depth, policy["scan_min_sync_us"], step_us_graph, policy["scan_sync_factor"]),
    )

    # Evaluate the configured SSD sweep in four native passes over a shared frame.
    chunked: ScanCost = SCAN_COSTS["chunked"]
    sizes: list[int] = [c for c in policy["chunks"] if c <= t_len]
    if not sizes:
        # The generated implementation pads the last chunk, including a single
        # padded block when a custom domain starts above the sequence length.
        sizes.append(min(policy["chunks"]))
    frames: list[tuple[float, ...]] = [
        (
            *inputs,
            size,
            (t_len + size - 1) // size,
            policy["state_tile_cap"],
            policy["chunk_launches"],
            step_us_graph,
            policy["chunk_overhead_us"],
        )
        for size in sizes
    ]
    chunk_cands: list[dict[str, Any]] = []
    for c_sz, fl_tot, hbm_io, smem_need_b, launch_us in zip(
        sizes,
        chunked.work.evaluate_many(frames),
        chunked.traffic.evaluate_many(frames),
        chunked.scratch.evaluate_many(frames),
        chunked.overhead_us.evaluate_many(frames),
        strict=True,
    ):
        if min(fl_tot, hbm_io, smem_need_b, launch_us) < 0:
            raise ValueError(f"{kind}: negative cost for chunk size {c_sz}")
        wall_us: float = score(fl_tot, hbm_io, 0, f_eff, bw, 0) * 1e6 + launch_us
        chunk_cands.append(
            {
                "chunk_size": c_sz,
                "num_chunks": (t_len + c_sz - 1) // c_sz,
                "smem_feasible": smem_need_b <= dev.sm_sram_bytes,
                "smem_need_kb": round(smem_need_b / 1024.0, 2),
                "flops": fl_tot,
                "hbm_bytes": hbm_io,
                "arithmetic_intensity": round(fl_tot / max(hbm_io, 1.0), 2),
                "wall_us": round(wall_us, 4),
            }
        )

    feasible_chunks = [c for c in chunk_cands if c["smem_feasible"]] or chunk_cands
    best_chunk = min(feasible_chunks, key=lambda c: c["wall_us"])

    options = [
        {
            "algorithm": "sequential_eager",
            "depth": t_len,
            "wall_us": round(seq_eager_us, 4),
            "uses_tensor_cores": False,
        },
        {
            "algorithm": "sequential_cuda_graph",
            "depth": t_len,
            "wall_us": round(seq_graph_us, 4),
            "uses_tensor_cores": False,
        },
        {
            "algorithm": "sequential_persistent_megakernel",
            "depth": t_len,
            "wall_us": round(seq_mega_us, 4),
            "uses_tensor_cores": False,
        },
        {
            "algorithm": "blelloch_parallel_prefix_scan",
            "depth": blelloch_depth,
            "wall_us": round(blelloch_wall_us, 4),
            "uses_tensor_cores": False,
        },
        {
            "algorithm": f"chunkwise_ssd_dual_C{best_chunk['chunk_size']}",
            "depth": int(best_chunk["num_chunks"]),
            "wall_us": float(best_chunk["wall_us"]),
            "uses_tensor_cores": True,
        },
    ]
    winner = min(options, key=lambda o: o["wall_us"])
    stab = check_algebraic_stability("chunkwise_ssd_dual", dk, matrix_size=t_len)

    scaffold_code: str | None = None
    scaffold_ast_valid = False
    if emit_scaffold:
        scaffold_code = _render_chunkwise_ssd_triton(t_len, d_hid, n_st, int(best_chunk["chunk_size"]))
        ast.parse(scaffold_code)
        scaffold_ast_valid = True

    return {
        "kind": "semiring_recurrence_analysis",
        "recurrence_kind": k_norm,
        "device": dev.name,
        "dtype": dk,
        "shape": {"batch": bsz, "seq_len": t_len, "hidden_dim": d_hid, "state_dim": n_st},
        "associative": bool(assoc_err < policy["associativity_tolerance"]),
        "associativity_witness_err": float(f"{assoc_err:.3e}"),
        "semiring_operator": "(A2, B2) ∘ (A1, B1) = (A2·A1, A2·B1 + B2)",
        "depth_reduction_blelloch_x": round(float(t_len) / float(blelloch_depth), 2),
        "optimal_chunk_size": int(best_chunk["chunk_size"]),
        "chunk_sweep": chunk_cands,
        "algorithms": options,
        "recommended_algorithm": winner["algorithm"],
        "speedup_vs_sequential_eager_x": round(seq_eager_us / max(float(winner["wall_us"]), 1e-9), 4),
        "speedup_vs_sequential_graph_x": round(seq_graph_us / max(float(winner["wall_us"]), 1e-9), 4),
        "stability": stab,
        "scaffold_ast_valid": scaffold_ast_valid,
        "code": scaffold_code,
    }
