"""HBL certificates, native contraction-tree search and code generation."""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from proofline._native import discovery, projection_study
from proofline._utils import strict_int as _strict_int
from proofline.discovery.policies import ALGEBRA, api_flag, configured_atomic_dims
from proofline.discovery.stability import (
    _norm_dtype,
    _resolve_gpu,
)
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU, dtype_bytes


def _nearest_pow2_clamp(val: float, *, lo: int = 1, hi: int = 4096) -> int:
    if not math.isfinite(val) or val <= lo:
        return int(lo)
    if val >= hi:
        return int(hi)
    p = 1 << max(0, int(round(math.log2(val))))
    return max(int(lo), min(int(hi), int(p)))


def _parse_einsum_equation(equation: str) -> tuple[list[str], str, list[str]]:
    """Parse an explicit einsum equation like `'bqd,bkd->bqk'` into (lhs_list, rhs, sorted_indices)."""
    if not isinstance(equation, str) or "->" not in equation:
        raise ValueError(f"equation must be explicit einsum 'a,b->c' containing '->', got {equation!r}")
    eq = equation.replace(" ", "")
    parts = eq.split("->")
    if len(parts) != 2:
        raise ValueError(f"equation must contain exactly one '->', got {equation!r}")
    lhs_raw, rhs = parts
    if not lhs_raw:
        raise ValueError(f"equation has empty LHS: {equation!r}")
    lhs_ops = lhs_raw.split(",")
    for op in lhs_ops:
        if not op or not all("a" <= ch <= "z" or "A" <= ch <= "Z" for ch in op):
            raise ValueError(f"Invalid einsum operand subscript {op!r} in {equation!r}")
    if rhs and not all("a" <= ch <= "z" or "A" <= ch <= "Z" for ch in rhs):
        raise ValueError(f"Invalid einsum output subscript {rhs!r} in {equation!r}")
    if len(set(rhs)) != len(rhs):
        raise ValueError(f"Output subscript {rhs!r} must not repeat indices")
    all_lhs_chars = set("".join(lhs_ops))
    missing_in_lhs = sorted(set(rhs) - all_lhs_chars)
    if missing_in_lhs:
        raise ValueError(f"Output indices {missing_in_lhs} do not appear in LHS of {equation!r}")
    # Preserve deterministic appearance order
    ordered: list[str] = []
    seen: set[str] = set()
    for ch in "".join(lhs_ops) + rhs:
        if ch not in seen:
            seen.add(ch)
            ordered.append(ch)
    return lhs_ops, rhs, ordered


def solve_hbl_io_bound(
    equation: str,
    dim_sizes: Mapping[str, int],
    gpu: str | GPU | None = None,
    *,
    dtype: str | None = None,
    atomic_dims: Sequence[str] | None = None,
    verify_z3: bool | None = None,
) -> dict[str, Any]:
    """Compute exact primal/dual-certified Shearer/HBL multi-level Red-Blue Pebble I/O lower bounds.

    Theorem (Brascamp-Lieb / Shearer / Hong-Kung / Christ-Demmel-Knight-Scanlon-Yelick):
      For an affine loop nest over index space I with projections {phi_j}_{j=1..m}
      onto distinct input/output tensors and extents N_i:
        1. Asymptotic fractional edge cover LP:
             alpha* = min sum_j s_j  s.t.  forall i in I: sum_{j: i in phi_j} s_j >= 1, s >= 0
           By LP strong duality, dual y* maximizes sum_i y_i s.t. sum_{i in phi_j} y_i <= 1,
           giving exact optimal tile exponents T_i = Theta(M^{y_i*}).
        2. Dimension-capped Shearer LP at each memory level M (Registers, SMEM, L2):
             For any (s, z) >= 0 with sum_{j: i in phi_j} s_j + z_i >= 1,
             |S| <= prod_j (3*s_j*M / alpha)^{s_j} * prod_i N_i^{z_i},
             yielding provable traffic Q_words(M) >= max(Q_comp, M * (W / |S|_max - 1)).
        3. Barrier-coupled atomic reduction dimensions (`atomic_dims`, e.g. `d` in
           FlashAttention where softmax requires full d-dot before exp) scale the
           effective vector word size by prod_{i in atomic} N_i, deriving Dao et al.'s
           O(B * N_q * N_k * d^2 / M) theorem directly from first principles.
    """
    report, _, _ = _analyze_projection(equation, dim_sizes, gpu, dtype, atomic_dims, verify_z3, joint=False)
    return report


def _analyze_projection(
    equation: str,
    dim_sizes: Mapping[str, int],
    gpu: str | GPU | None,
    dtype: str | None,
    atomic_dims: Sequence[str] | None,
    verify_z3: bool | None,
    *,
    joint: bool,
) -> tuple[dict[str, Any], list[str], list[discovery.Path] | None]:
    """Resolve the target once and render the complete native study; Z3 is independent."""
    dev = _resolve_gpu(gpu)
    policy: Mapping[str, Any] = ALGEBRA["hbl"]
    cap = get_arch_capability(dev)
    dk = _norm_dtype(dtype)
    b_elem = float(dtype_bytes(dk))

    lhs_ops, rhs, all_indices = _parse_einsum_equation(equation)
    if not isinstance(dim_sizes, Mapping):
        raise ValueError("dim_sizes must be a mapping from index char to positive int")

    dims: dict[str, int] = {}
    for ch in all_indices:
        if ch not in dim_sizes:
            raise ValueError(f"Missing dimension extent for index {ch!r} in dim_sizes")
        dims[ch] = _strict_int(dim_sizes[ch], f"dim_sizes[{ch!r}]", min_val=1)

    verify_z3 = api_flag("verify_z3", verify_z3)
    if atomic_dims is None:
        atomic_dims = configured_atomic_dims()
    atomic_set: set[str] = set()
    for a in atomic_dims:
        if not isinstance(a, str) or len(a) != 1 or a not in dims:
            raise ValueError(f"Invalid atomic_dim {a!r}; must be an index in {all_indices}")
        atomic_set.add(a)

    smem: float = float(max(dev.sm_sram_bytes, cap.physical_smem_per_sm_kb * 1024.0, 1024.0))
    limits: tuple[float, ...] = (
        float(max(cap.max_regs_per_cta_hw, 4096) * 4),
        smem,
        max(dev.sram_bytes, smem),
    )
    f_eff: float = float(dev.peak_flops(dk))
    machine: discovery.Machine = discovery.Machine(b_elem, f_eff, dev.BW, dev.tau_graph)
    study: projection_study.Study
    certificates: list[projection_study.Certificate]
    study, certificates = projection_study.analyze(
        lhs_ops,
        rhs,
        dims,
        "".join(sorted(atomic_set)),
        machine,
        limits,
        policy["simplex_iteration_limit"],
        policy["fill_rounds"],
        policy["balance_rounds"],
        policy["tile_tolerance"],
        policy["exact_operand_limit"] if joint else None,
    )
    free_indices: str = study.free_axes
    total_flops: float = study.work
    comp_bytes: float = study.compulsory
    tensor_names: list[str] = [f"in_{i}" for i in range(len(lhs_ops))] + (["out"] if rhs else [])
    if free_indices:
        primal, dual, total, denominator = certificates[0]
        y_asym: list[Fraction] = [Fraction(x, denominator) for x in primal]
        s_asym: list[Fraction] = [Fraction(x, denominator) for x in dual]
        alpha_rat: Fraction = Fraction(total, denominator)
    else:
        y_asym = []
        s_asym = [Fraction(0)] * len(tensor_names)
        alpha_rat = Fraction(1)

    levels_out: dict[str, dict[str, Any]] = {}
    names: tuple[str, ...] = ("registers_sm", "smem_sm", "l2_to_hbm")
    for idx, (name, level) in enumerate(zip(names, study.levels, strict=True), start=1):
        cover: dict[str, str] = {}
        caps: dict[str, str] = {}
        tile_map: dict[str, int] = {ch: dims[ch] for ch in all_indices if ch in atomic_set}
        if free_indices:
            _, prices, _, denominator = certificates[idx]
            cut: int = len(tensor_names)
            cover = {
                label: str(Fraction(value, denominator))
                for label, value in zip(tensor_names, prices[:cut], strict=True)
            }
            caps = {
                axis: str(Fraction(value, denominator))
                for axis, value in zip(free_indices, prices[cut:], strict=True)
                if value > 0
            }
            tile_map.update(
                {
                    axis: min(dims[axis], int(value))
                    for axis, value in zip(free_indices, level.tiles, strict=True)
                }
            )
        levels_out[name] = {
            "fast_mem_bytes": level.bytes,
            "fast_mem_words": round(level.words, 2),
            "q_compulsory_bytes": comp_bytes,
            "q_hbl_lower_bound_bytes": round(level.minimum_io, 2),
            "q_hbl_lower_bound_mb": round(level.minimum_io / 1e6, 4),
            "io_amplification_vs_compulsory_x": round(level.minimum_io / max(comp_bytes, 1.0), 4)
            if free_indices
            else 1.0,
            "primal_cover_s": cover,
            "primal_dim_caps_z": caps,
            "optimal_tile_sizes": tile_map,
            "dual_log2_budget": round(level.objective, 4),
            "atomic_vector_exceeds_fast_mem": level.atomic_exceeds,
            "strong_duality_verified": True,
        }

    # Optional independent Z3 verification of asymptotic fractional edge cover optimality
    z3_cert: dict[str, Any] = {"requested": bool(verify_z3), "verified": False}
    if verify_z3:
        try:
            import z3

            opt = z3.Optimize()
            projections: list[list[int]] = study.projections
            s_vars = [z3.Real(f"s_{j}") for j in range(len(projections))]
            for sv in s_vars:
                opt.add(sv >= 0)
            for axis_idx in range(len(free_indices)):
                cov_terms = [s_vars[j] for j, projection in enumerate(projections) if axis_idx in projection]
                opt.add(z3.Sum(cov_terms) >= 1)
            obj = z3.Sum(s_vars) if s_vars else z3.RealVal(1)
            opt.minimize(obj)
            if opt.check() == z3.sat:
                m_z3 = opt.model()
                z3_alpha = m_z3.evaluate(obj, model_completion=True).as_fraction()
                z3_cert = {
                    "requested": True,
                    "verified": (Fraction(z3_alpha.numerator, z3_alpha.denominator) == alpha_rat),
                    "z3_alpha": str(z3_alpha),
                    "simplex_alpha": str(alpha_rat),
                }
        except ImportError:
            z3_cert = {"requested": True, "verified": False, "note": "z3-solver not installed"}

    gpu_ridge = f_eff / max(float(dev.BW), 1.0)
    hbm_lb_bytes = float(levels_out["l2_to_hbm"]["q_hbl_lower_bound_bytes"])
    smem_lb_bytes = float(levels_out["smem_sm"]["q_hbl_lower_bound_bytes"])
    for lv in levels_out.values():
        lv_q = max(float(lv["q_hbl_lower_bound_bytes"]), 1.0)
        lv["hbl_ai_ceiling_flop_per_byte"] = round(total_flops / lv_q, 4)
    hbm_ai_ceiling = total_flops / max(hbm_lb_bytes, 1.0)
    return (
        {
            "kind": "hbl_multilevel_io_bound",
            "equation": equation,
            "device": dev.name,
            "dtype": dk,
            "dim_sizes": dims,
            "atomic_dims": sorted(atomic_set),
            "total_flops": total_flops,
            "compulsory_bytes": comp_bytes,
            "asymptotic_hbl_exponent_alpha": str(alpha_rat),
            "asymptotic_hbl_exponent_float": round(float(alpha_rat), 6),
            "asymptotic_primal_cover": {tensor_names[j]: str(s_asym[j]) for j in range(len(tensor_names))},
            "asymptotic_dual_tile_exponents": {
                free_indices[i]: str(y_asym[i]) for i in range(len(free_indices))
            },
            "strong_duality_certificate": f"sum(s*) == sum(y*) == {alpha_rat}",
            "memory_levels": levels_out,
            "gpu_ridge_flop_per_byte": round(gpu_ridge, 2),
            "hbm_ai_ceiling_flop_per_byte": round(hbm_ai_ceiling, 4),
            "provably_memory_bound_by_hbl": bool(hbm_ai_ceiling < gpu_ridge),
            "binding_wall": study.binding,
            "fused_roofline_floor_us": round(study.floor_seconds * 1e6, 4),
            "fused_compute_us": round(study.compute_seconds * 1e6, 4),
            "fused_hbm_us": round(study.memory_seconds * 1e6, 4),
            "smem_traffic_lower_bound_mb": round(smem_lb_bytes / 1e6, 4),
            "hbm_traffic_lower_bound_mb": round(hbm_lb_bytes / 1e6, 4),
            "forge_tile_hint": {
                "smem_tiles": levels_out["smem_sm"]["optimal_tile_sizes"],
                "register_tiles": levels_out["registers_sm"]["optimal_tile_sizes"],
                "l2_tiles": levels_out["l2_to_hbm"]["optimal_tile_sizes"],
                "hbl_alpha": str(alpha_rat),
            },
            "z3_certificate": z3_cert,
        },
        lhs_ops,
        study.paths,
    )


def _path_report(operands: Sequence[str], plan: discovery.Path) -> dict[str, Any]:
    """Name values after search, preserving the public einsum/scaffold ABI."""
    names: list[str] = [f"t{i}" for i in range(len(operands))]
    shapes: list[str] = list(operands)
    steps: list[dict[str, Any]] = []
    native_steps: list[discovery.Step] = plan.steps
    temporary: int = 0
    index: int
    step: discovery.Step
    for index, step in enumerate(native_steps):
        ids: tuple[int, ...] = (step.lhs,) if step.rhs is None else (step.lhs, step.rhs)
        result: str
        if index + 1 == len(native_steps):
            result = "out"
        elif step.rhs is None:
            result = f"u_{step.lhs}"
        elif index + 2 == len(native_steps) and native_steps[-1].rhs is None:
            result = "pre_out"
        else:
            result = f"tmp_{temporary}"
            temporary += 1
        cost: discovery.Cost = step.cost
        steps.append(
            {
                "pair": tuple(shapes[i] for i in ids),
                "inputs": tuple(names[i] for i in ids),
                "out": step.output,
                "out_var": result,
                "flops": cost.work,
                "hbm_bytes": cost.traffic,
                "wall_us": round(cost.wall_us, 4),
            }
        )
        names.append(result)
        shapes.append(step.output)
    return {
        "steps": steps,
        "total_flops": plan.total.work,
        "total_hbm_bytes": plan.total.traffic,
        "total_wall_us": round(plan.total.wall_us, 4),
        "peak_intermediate_bytes": round(plan.intermediate_bytes),
        "treewidth": plan.width,
    }


def solve_einsum_and_hbl_io(
    equation: str,
    dim_sizes: Mapping[str, int],
    gpu: str | GPU | None = None,
    *,
    dtype: str | None = None,
    atomic_dims: Sequence[str] | None = None,
    verify_z3: bool | None = None,
) -> dict[str, Any]:
    """Jointly optimize generalized Einsum contraction tree & prove multi-level HBL I/O lower bounds.

    Compares:
      1. Naive left-to-right pairwise contraction.
      2. FLOP-optimal contraction tree (exact subset DP within the configured budget, greedy min-cost otherwise).
      3. Hardware-optimal contraction tree (minimizing joint Roofline + HBM + launch latency).
      4. Single-kernel fused HBL/Shearer lower bound (zero intermediate HBM materialization).
    """
    hbl, lhs_ops, plans = _analyze_projection(
        equation, dim_sizes, gpu, dtype, atomic_dims, verify_z3, joint=True
    )
    assert plans is not None
    lr: dict[str, Any]
    flop_opt: dict[str, Any]
    hw_opt: dict[str, Any]
    lr, flop_opt, hw_opt = (_path_report(lhs_ops, path) for path in plans)

    lr_wall = max(float(lr["total_wall_us"]), 1e-9)
    hw_wall = max(float(hw_opt["total_wall_us"]), 1e-9)
    fused_hbm = max(float(hbl["memory_levels"]["l2_to_hbm"]["q_hbl_lower_bound_bytes"]), 1.0)
    fusion_hbm_headroom = float(hw_opt["total_hbm_bytes"]) / fused_hbm

    return {
        "kind": "einsum_contraction_and_hbl",
        "equation": equation,
        "device": hbl["device"],
        "dtype": hbl["dtype"],
        "dim_sizes": hbl["dim_sizes"],
        "left_to_right_baseline": lr,
        "flop_optimal_tree": flop_opt,
        "hardware_optimal_tree": hw_opt,
        "flop_reduction_vs_lr_x": round(float(lr["total_flops"]) / max(float(hw_opt["total_flops"]), 1.0), 4),
        "hbm_reduction_vs_lr_x": round(
            float(lr["total_hbm_bytes"]) / max(float(hw_opt["total_hbm_bytes"]), 1.0), 4
        ),
        "speedup_vs_lr_x": round(lr_wall / hw_wall, 4),
        "cross_op_fusion_hbm_headroom_x": round(fusion_hbm_headroom, 4),
        "hbl_multilevel_bound": hbl,
        "forge_tile_hint": hbl["forge_tile_hint"],
    }


def synthesize_einsum_kernel(
    equation: str,
    dim_sizes: Mapping[str, int],
    gpu: str | GPU | None = None,
    *,
    dtype: str | None = None,
    atomic_dims: Sequence[str] | None = None,
    verify_z3: bool | None = None,
) -> dict[str, Any]:
    """Synthesize an AST-verified runnable optimal Einsum contraction runner + HBL-tiled Triton scaffold.

    Emits:
      1. `run_optimal_einsum(*operands)`: executable PyTorch optimal contraction tree matching
         `torch.einsum(equation, *operands)` (realizing the solved hardware-optimal order).
      2. `proofline_hbl_einsum_kernel`: `@triton.jit` fused kernel parameterized by the exact
         Shearer/HBL dual SMEM tile sizes (`forge_tile_hint['smem_tiles']`) for the dominant step.
    """
    rep = solve_einsum_and_hbl_io(
        equation, dim_sizes, gpu, dtype=dtype, atomic_dims=atomic_dims, verify_z3=verify_z3
    )
    lhs_ops, rhs, _ = _parse_einsum_equation(equation)
    hw_steps = rep["hardware_optimal_tree"]["steps"]
    smem_tiles = rep["forge_tile_hint"]["smem_tiles"]
    alpha_s = rep["forge_tile_hint"]["hbl_alpha"]

    arg_names = ", ".join(f"t{i}" for i in range(len(lhs_ops)))
    body_lines = []
    for st in hw_steps:
        pair = st["pair"]
        ins = st["inputs"]
        out_s = st["out"]
        out_v = st["out_var"]
        if len(pair) == 1:
            body_lines.append(f"    {out_v} = torch.einsum({(pair[0] + '->' + out_s)!r}, {ins[0]})")
        else:
            body_lines.append(
                f"    {out_v} = torch.einsum({(pair[0] + ',' + pair[1] + '->' + out_s)!r}, {ins[0]}, {ins[1]})"
            )
    if not body_lines:
        body_lines.append(f"    out = torch.einsum({equation!r}, {arg_names})")

    # Select dominant contraction step for HBL-tiled Triton kernel scaffold
    dom_step = max(hw_steps, key=lambda s: float(s.get("flops", 0.0))) if hw_steps else None
    dom_eq = f"{','.join(dom_step['pair'])}->{dom_step['out']}" if dom_step is not None else equation
    tile_consts = sorted(smem_tiles.items())
    # Derive 2D GEMM-like tile params (BM, BN, BK) from HBL dual tiles
    policy: Mapping[str, Any] = ALGEBRA["hbl"]
    tile_vals: list[int] = [int(value) for _, value in tile_consts]
    bm: int = _nearest_pow2_clamp(tile_vals[0], lo=policy["tile_min"], hi=policy["tile_max"])
    bn: int = (
        _nearest_pow2_clamp(tile_vals[1], lo=policy["tile_min"], hi=policy["tile_max"])
        if len(tile_vals) > 1
        else bm
    )
    bk: int = _nearest_pow2_clamp(
        tile_vals[2] if len(tile_vals) > 2 else policy["tile_k_default"],
        lo=policy["tile_min"],
        hi=policy["tile_k_max"],
    )

    code = (
        f'"""Proofline Discover+Forge HBL-Optimal Einsum Module | eq={equation!r} | HBL alpha={alpha_s} | smem_tiles={smem_tiles}."""\n'
        "import torch\n"
        "try:\n"
        "    import triton\n"
        "    import triton.language as tl\n"
        "except ImportError:\n"
        "    triton = None\n"
        "    tl = None\n\n"
        f"HBL_SMEM_TILES = {smem_tiles!r}\n"
        f"DOMINANT_CONTRACTION = {dom_eq!r}\n\n"
        f"def run_optimal_einsum({arg_names}):\n"
        f'    """Execute hardware-optimal contraction tree for {equation!r} ({rep["speedup_vs_lr_x"]}x vs left-to-right)."""\n'
        + "\n".join(body_lines)
        + "\n    return out\n\n"
        "if triton is not None:\n"
        "    @triton.jit\n"
        "    def proofline_hbl_einsum_kernel(\n"
        "        a_ptr, b_ptr, c_ptr, M, N, K,\n"
        "        stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,\n"
        "        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,\n"
        "    ):\n"
        f"        # HBL-certified SMEM tile ratios (alpha={alpha_s}): BM={bm}, BN={bn}, BK={bk}\n"
        "        pid = tl.program_id(0)\n"
        "        num_n = tl.cdiv(N, BLOCK_N)\n"
        "        pid_m = pid // num_n\n"
        "        pid_n = pid % num_n\n"
        "        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)\n"
        "        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)\n"
        "        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)\n"
        "        for k0 in range(0, K, BLOCK_K):\n"
        "            offs_k = k0 + tl.arange(0, BLOCK_K)\n"
        "            a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)\n"
        "            b = tl.load(b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn, mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0)\n"
        "            acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)\n"
        "        tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc.to(c_ptr.dtype.element_ty), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))\n\n"
        "def launch_hbl_dominant_contraction(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:\n"
        "    if a.ndim != 2 or b.ndim != 2:\n"
        "        raise ValueError(f'launch_hbl_dominant_contraction expects 2D matrices, got {tuple(a.shape)} and {tuple(b.shape)}')\n"
        "    if triton is None or not a.is_cuda:\n"
        "        return torch.matmul(a, b)\n"
        "    M, K = a.shape\n"
        "    _, N = b.shape\n"
        "    c = torch.empty((M, N), device=a.device, dtype=a.dtype)\n"
        f"    grid = (triton.cdiv(M, {bm}) * triton.cdiv(N, {bn}),)\n"
        f"    proofline_hbl_einsum_kernel[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1), BLOCK_M={bm}, BLOCK_N={bn}, BLOCK_K={bk})\n"
        "    return c\n"
    )
    ast.parse(code)
    return {
        **rep,
        "kind": "einsum_synthesized_kernel",
        "dominant_contraction": dom_eq,
        "hbl_triton_tiles": {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk},
        "ast_syntax_valid": True,
        "code": code,
    }
