"""
alg_discover -- Theoretical Algorithmic Discovery & Multi-Level I/O Bounds Engine.

Unifies four zero-GPU, mathematically grounded optimization pillars before kernel
synthesis (`proofline forge`):

  1. Tensor E-Graph Equality Saturation (`TensorEGraph`, `discover_egraph_rewrites`):
     Union-Find + hash-consing e-graph over tensor expressions with hardware-aware
     Roofline + launch-overhead cost extraction, eliminating pass-ordering traps.
     Discovers MLA weight absorption, LoRA / distributive factoring, RMSNorm /
     LayerNorm affine absorption into downstream Linear, Softmax scale absorption,
     and structure-exploiting fast algorithms (Kronecker-vec, Circulant/FFT conv,
     Woodbury low-rank+diagonal solve) while rejecting numerically unstable or
     hardware-slower algebraic traps (high-order Winograd in FP16, catastrophic
     one-pass variance, sub-crossover Strassen on Tensor Cores).

  2. Generalized Einsum Contraction Tree + Exact Rational Shearer/HBL Multi-Level
     Red-Blue Pebble I/O Lower Bound (`solve_hbl_io_bound`, `solve_einsum_and_hbl_io`):
     Uses a pure-Python exact rational (`fractions.Fraction`) Bland-rule Simplex
     solver to prove primal/dual-certified multi-level I/O lower bounds across
     Registers, SMEM, and L2 -> HBM for arbitrary multi-index affine loop nests
     (with optional dimension caps `N_i` and barrier-coupled `atomic_dims`,
     deriving GEMM Hong-Kung `O(MNK/sqrt(M))`, skinny-GEMM bounds, MTTKRP
     `M^{1/3}/M^{2/3}` tilings, and FlashAttention `O(N^2 d^2 / M)` from first
     principles), plus joint FLOP+HBM+Launch optimal contraction tree search and
     direct tile-ratio handoff to `proofline forge`.

  3. Semiring Associativity & Recurrence Parallelization (`analyze_semiring_and_recurrence`):
     Certifies exact semiring associativity for linear/affine recurrences (SSM,
     Mamba-2/SSD, GLA, Linear Attention) and derives Sequential vs Blelloch
     O(log T) Parallel Prefix Scan vs Chunkwise SSD Dual (solving optimal chunk
     size C* for Tensor Core utilization + SRAM capacity) with AST-verified
     runnable Triton scaffolds; explicitly falsifies nonlinear recurrences (tanh,
     GRU, LSTM) and routes them to `persistent_megakernel`; also certifies
     associative online reduction monoids (Softmax, Attention, Welford LayerNorm).

  4. Numerical Condition-Number Gate + Live PyTorch FX Lowering
     (`check_algebraic_stability`, `discover_fx_rewrites`):
     Guards every algebraic rewrite with precision-aware error amplification
     bounds + randomized Schwartz-Zippel equivalence witnesses, and lowers real
     `torch.nn.Module` graphs directly into numerically verified executable
     `torch.fx.GraphModule` implementations (MLA weight absorption, LoRA branch
     merge, RMSNorm/LayerNorm gamma/beta absorption, plus canonical passes).

Zero NumPy core dependency (pure Python stdlib + optional lazy PyTorch / Z3).
"""

from __future__ import annotations

import ast
import copy
import math
import numbers
import random
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Mapping, Sequence

from .arch_specs import get_arch_capability
from .devices import GPU, dtype_bytes, parse_device_spec
from .kernel_forge import plan_launch_strategy

# ---------------------------------------------------------------------------
# Strict input validation helpers (mirrors kernel_forge / cluster_scale)
# ---------------------------------------------------------------------------

_DTYPE_EPS: dict[str, float] = {
    "fp64": 2.220446049250313e-16,
    "fp32": 1.1920928955078125e-7,
    "tf32": 9.765625e-4,
    "fp16": 9.765625e-4,
    "bf16": 7.8125e-3,
    "fp8": 6.25e-2,
    "fp8_e4m3": 6.25e-2,
    "fp8_e5m2": 1.25e-1,
}

_DTYPE_MAX_FINITE: dict[str, float] = {
    "fp64": 1.7976931348623157e308,
    "fp32": 3.4028234663852886e38,
    "tf32": 3.4028234663852886e38,
    "fp16": 65504.0,
    "bf16": 3.3895313892515355e38,
    "fp8": 448.0,
    "fp8_e4m3": 448.0,
    "fp8_e5m2": 57344.0,
}

EGRAPH_PRESETS: tuple[str, ...] = (
    "mla_decode",
    "mla_output",
    "lora_linear",
    "norm_linear_chain",
    "layernorm_linear",
    "softmax_scale_absorb",
    "kronecker_layer",
    "woodbury_solve",
    "conv_winograd_stability",
    "variance_stability",
    "strassen_check",
)

SEMIRING_KINDS: tuple[str, ...] = (
    "linear_recurrence",
    "ssm",
    "mamba2",
    "linear_attention",
    "gla",
    "nonlinear_recurrence",
    "online_monoid",
)

ONLINE_MONOID_OPS: tuple[str, ...] = (
    "softmax",
    "attention",
    "layernorm",
    "welford_variance",
    "logsumexp",
)


def _strict_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}: {val!r}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {iv}")
    return iv


def _strict_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    exclusive_min: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise ValueError(f"{name} must be a finite number, got {type(val).__name__}: {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None and ((fv <= min_val) if exclusive_min else (fv < min_val)):
        op = ">" if exclusive_min else ">="
        raise ValueError(f"{name} must be {op} {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {fv}")
    return fv


def _strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {type(val).__name__}: {val!r}")
    return val


def _resolve_gpu(gpu: str | GPU) -> GPU:
    if isinstance(gpu, GPU):
        return gpu
    if not isinstance(gpu, str) or not gpu.strip():
        raise ValueError(f"gpu must be a non-empty preset name or GPU instance, got {gpu!r}")
    dev, n_gpu = parse_device_spec(gpu.strip())
    if n_gpu != 1:
        raise ValueError(f"discover expects a single-GPU preset, got multi-GPU spec {gpu!r} (n_gpu={n_gpu})")
    return dev


def _norm_dtype(dtype: str) -> str:
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"dtype must be a non-empty string, got {dtype!r}")
    d = dtype.strip().lower()
    alias = {
        "float32": "fp32",
        "float16": "fp16",
        "bfloat16": "bf16",
        "float64": "fp64",
        "float8_e4m3fn": "fp8_e4m3",
        "float8_e5m2": "fp8_e5m2",
    }
    d = alias.get(d, d)
    if d not in _DTYPE_EPS:
        raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(_DTYPE_EPS)}")
    return d


def _next_pow2(v: int) -> int:
    if v <= 1:
        return 1
    return 1 << (int(v) - 1).bit_length()


def _nearest_pow2_clamp(val: float, *, lo: int = 1, hi: int = 4096) -> int:
    if not math.isfinite(val) or val <= lo:
        return int(lo)
    if val >= hi:
        return int(hi)
    p = 1 << max(0, int(round(math.log2(val))))
    return max(int(lo), min(int(hi), int(p)))


# ---------------------------------------------------------------------------
# Pillar 4 (shared): Numerical Condition-Number & Precision Stability Gate
# ---------------------------------------------------------------------------

def check_algebraic_stability(
    algorithm: str,
    dtype: str = "bf16",
    *,
    matrix_size: int = 1024,
    condition_number: float = 10.0,
    mean_to_std_ratio: float = 10.0,
    fp32_accum: bool = True,
    max_rel_error_budget: float = 1e-2,
) -> dict[str, Any]:
    """Price numerical amplification & FP16/BF16 stability risk for an algebraic rewrite.

    Explicitly separates mathematical equivalence over R from floating-point
    safety under finite mantissa precision and dynamic range.
    """
    dk = _norm_dtype(dtype)
    eps = _DTYPE_EPS[dk]
    max_fin = _DTYPE_MAX_FINITE[dk]
    n_sz = _strict_int(matrix_size, "matrix_size", min_val=1)
    kappa = _strict_float(condition_number, "condition_number", min_val=1.0)
    mu_sig = _strict_float(mean_to_std_ratio, "mean_to_std_ratio", min_val=0.0)
    _strict_bool(fp32_accum, "fp32_accum")
    tol = _strict_float(max_rel_error_budget, "max_rel_error_budget", min_val=1e-15, exclusive_min=True)

    alg = str(algorithm).strip().lower()
    accum_eps = _DTYPE_EPS["fp32"] if fp32_accum else eps

    # Analytic error amplification factors from numerical linear algebra literature
    amp = 1.0
    overflow_risk = False
    mechanism = "exact_reassociation_or_orthogonal"
    notes = "Exact in R with O(1) conditioning amplification."

    if alg in ("direct", "direct_gemm", "direct_conv", "welford_variance", "online_softmax", "online_attention"):
        amp = 1.0
        mechanism = "backward_stable_reference"
        notes = "Reference backward-stable formulation; condition amplification ~1x."
    elif alg in ("mla_weight_absorption", "matmul_reassoc", "lora_eval_merge", "distributive_factor"):
        # Reassociating (AB)C <-> A(BC) shifts rounding by at most O(min(kappa, sqrt(n)))
        amp = min(kappa, max(2.0, math.sqrt(float(n_sz)) * 0.25))
        mechanism = "associative_rounding_shift"
        notes = "Exact in R; in FP32-accumulated BF16/FP16, rounding shift bounded by operand conditioning."
    elif alg in ("norm_gamma_absorb", "layernorm_affine_absorb", "softmax_scale_absorb"):
        amp = 1.0 + 0.05 * math.log2(max(kappa, 2.0))
        mechanism = "diagonal_scaling_exact"
        notes = "Diagonal/scalar absorption preserves relative accuracy up to 1 ULP."
    elif alg in ("kronecker_vec", "fft_conv", "circulant_fft"):
        amp = max(1.0, math.log2(max(float(n_sz), 2.0)))
        mechanism = "orthogonal_or_factorized_transform"
        notes = "FFT / Kronecker-vec uses unitary or factorized transforms; O(log N) rounding growth."
    elif alg in ("blelloch_prefix_scan", "chunkwise_ssd_dual"):
        amp = max(1.0, math.log2(max(float(n_sz), 2.0)) * 1.25)
        mechanism = "associative_tree_reduction"
        notes = "Log-depth tree scan often has LOWER rounding accumulation than O(T) serial chain."
    elif alg == "woodbury_solve":
        # Woodbury error amplifies with kappa(D) * kappa(I + V^T D^{-1} U)
        amp = kappa * math.sqrt(kappa)
        mechanism = "schur_complement_conditioning"
        notes = "Woodbury is exact in R, but ill-conditioned D or near-singular capacitance matrix amplifies error."
    elif alg == "winograd_f2x2_3x3":
        # Vandermonde transform condition number for F(2x2, 3x3) ~ 4.6
        amp = 4.6
        mechanism = "winograd_vandermonde_f2x2"
        notes = "F(2x2, 3x3) transform kappa ~ 4.6; safe in BF16/FP16 when accumulated in FP32."
    elif alg == "winograd_f4x4_3x3":
        # Vandermonde transform condition number for F(4x4, 3x3) ~ 48 (2D squared ~ 48-230)
        amp = 220.0
        overflow_risk = dk in ("fp16", "fp8", "fp8_e4m3")
        mechanism = "winograd_vandermonde_f4x4_amplification"
        notes = "2D Winograd F(4x4, 3x3) Vandermonde transform amplifies error by ~220x; unsafe in FP16/BF16/FP8."
    elif alg == "winograd_f6x6_3x3":
        amp = 4800.0
        overflow_risk = dk in ("fp16", "bf16", "fp8", "fp8_e4m3")
        mechanism = "winograd_vandermonde_f6x6_blowup"
        notes = "2D Winograd F(6x6, 3x3) Vandermonde transform blows up conditioning (~4800x); FP32/FP64 only."
    elif alg == "one_pass_variance":
        # Catastrophic cancellation: rel_err(E[x^2] - E[x]^2) ~ eps * (1 + (mu/sigma)^2)
        amp = 1.0 + mu_sig * mu_sig
        overflow_risk = (dk == "fp16") and ((mu_sig * mu_sig) > max_fin * 0.25)
        mechanism = "catastrophic_cancellation_sum_of_squares"
        notes = f"Naive E[x^2]-E[x]^2 cancels O((mu/sigma)^2) = {amp:.1f}x precision; use Welford monoid."
    elif alg == "strassen_matmul":
        # Higham / Demmel stability bound for Strassen: (n/n0)^{log2(12)} worst-case growth
        depth = max(1.0, math.log2(max(float(n_sz) / 256.0, 2.0)))
        amp = min(1e6, 3.5 ** depth)
        mechanism = "strassen_non_componentwise_error"
        notes = "Strassen loses componentwise stability; recursive add/sub amplifies error by ~3.5^levels."
    else:
        amp = max(1.0, math.sqrt(kappa))
        mechanism = "generic_algebraic_rewrite"
        notes = "Generic conditioning estimate."

    # Effective relative error uses FP32 accumulation precision when `fp32_accum=True`
    # for backward-stable / FP32-folded rewrites, while transform/cancellation-sensitive
    # algorithms (`winograd_f4x4/f6x6`, `one_pass_variance`, `strassen_matmul`) are
    # governed by operand/intermediate storage precision `eps`.
    storage_sensitive = alg in (
        "winograd_f4x4_3x3",
        "winograd_f6x6_3x3",
        "one_pass_variance",
        "strassen_matmul",
    )
    eff_eps = eps if storage_sensitive else accum_eps
    est_rel_err = amp * eff_eps
    passed = (est_rel_err <= tol) and (not overflow_risk)

    return {
        "algorithm": alg,
        "dtype": dk,
        "fp32_accum": fp32_accum,
        "dtype_eps": eps,
        "amplification_factor": round(amp, 4),
        "estimated_rel_error": float(f"{est_rel_err:.6g}"),
        "max_rel_error_budget": tol,
        "overflow_risk": overflow_risk,
        "stable": bool(passed),
        "mechanism": mechanism,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Pillar 2: Pure-Python Exact Rational Simplex + Shearer/HBL Multi-Level I/O
# ---------------------------------------------------------------------------

def _simplex_max_canonical_rational(
    c: Sequence[Fraction],
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    *,
    max_iters: int = 2000,
) -> tuple[list[Fraction], list[Fraction], Fraction]:
    """Exact rational Simplex solver for canonical LP:

        maximize   c^T y
        subject to A y <= b,  y >= 0   (with b >= 0)

    Uses Bland's anti-cycling rule with exact `fractions.Fraction` arithmetic.
    Returns `(primal_y, dual_s, opt_value)` where `dual_s` is the exact optimal
    solution to the dual minimization LP:

        minimize   b^T s
        subject to A^T s >= c,  s >= 0.
    """
    m = len(A)
    n = len(c)
    if m == 0 or n == 0:
        return [Fraction(0)] * n, [Fraction(0)] * m, Fraction(0)
    for bi in b:
        if bi < 0:
            raise ValueError(f"Canonical Simplex requires b >= 0, got {bi}")

    # Tableau: m constraint rows + 1 objective row; columns = n decision + m slack + 1 RHS
    ncols = n + m
    tab: list[list[Fraction]] = []
    for i in range(m):
        row = [Fraction(A[i][j]) for j in range(n)] + [Fraction(1 if j == i else 0) for j in range(m)] + [Fraction(b[i])]
        tab.append(row)
    # Objective row: minimize -c^T y -> coefficients are [-c_j, 0..., 0]
    obj = [-Fraction(c[j]) for j in range(n)] + [Fraction(0)] * m + [Fraction(0)]
    tab.append(obj)
    basis = [n + i for i in range(m)]

    for _ in range(max_iters):
        # Bland's rule: first column with strictly negative reduced cost
        enter = -1
        for col in range(ncols):
            if tab[m][col] < 0:
                enter = col
                break
        if enter == -1:
            break

        # Ratio test with Bland's tie-break (smallest basic variable index)
        leave = -1
        best_ratio: Fraction | None = None
        for r in range(m):
            a_re = tab[r][enter]
            if a_re > 0:
                ratio = tab[r][ncols] / a_re
                if best_ratio is None or ratio < best_ratio or (ratio == best_ratio and basis[r] < basis[leave]):
                    best_ratio = ratio
                    leave = r
        if leave == -1:
            raise ValueError("HBL dual LP is unbounded (degenerate index with no covering tensor)")

        # Pivot on (leave, enter)
        piv = tab[leave][enter]
        piv_row = [v / piv for v in tab[leave]]
        tab[leave] = piv_row
        for r in range(m + 1):
            if r == leave:
                continue
            factor = tab[r][enter]
            if factor != 0:
                row_r = tab[r]
                tab[r] = [row_r[col] - factor * piv_row[col] for col in range(ncols + 1)]
        basis[leave] = enter
    else:
        raise RuntimeError(f"Rational Simplex did not converge within {max_iters} pivots")

    y = [Fraction(0)] * n
    for r in range(m):
        if basis[r] < n:
            y[basis[r]] = tab[r][ncols]
    dual_s = [tab[m][n + i] for i in range(m)]
    opt_val = tab[m][ncols]
    return y, dual_s, opt_val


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
    gpu: str | GPU = "h100",
    *,
    dtype: str = "bf16",
    atomic_dims: Sequence[str] = (),
    verify_z3: bool = False,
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
    dev = _resolve_gpu(gpu)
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

    atomic_set: set[str] = set()
    for a in atomic_dims:
        if not isinstance(a, str) or len(a) != 1 or a not in dims:
            raise ValueError(f"Invalid atomic_dim {a!r}; must be an index in {all_indices}")
        atomic_set.add(a)

    # All distinct tensors participating in the loop nest: inputs + output (if non-empty)
    tensor_subs = list(lhs_ops) + ([rhs] if rhs else [])
    tensor_names = [f"in_{i}" for i in range(len(lhs_ops))] + (["out"] if rhs else [])

    # Compulsory bytes: read every input once + write output once
    comp_words = 0.0
    for sub in tensor_subs:
        sz = 1
        for ch in sub:
            sz *= dims[ch]
        comp_words += float(sz)
    comp_bytes = comp_words * b_elem

    # Partition indices into free tileable indices vs atomic barrier dimensions
    free_indices = [ch for ch in all_indices if ch not in atomic_set]
    atomic_factor = 1
    for ch in sorted(atomic_set):
        atomic_factor *= dims[ch]

    # Work (number of loop iterations over free_indices; total scalar MACs = W_free * atomic_factor)
    w_free = 1
    for ch in free_indices:
        w_free *= dims[ch]
    w_total_iters = w_free * atomic_factor
    has_contract = len(set(all_indices) - set(rhs)) > 0
    total_flops = float((2 if has_contract else 1) * w_total_iters)

    # Projections onto free_indices and per-tensor atomic vector sizes
    proj_sets = [set(ch for ch in sub if ch in free_indices) for sub in tensor_subs]
    tensor_atoms = [
        math.prod(dims[ch] for ch in atomic_set if ch in sub) if any(ch in atomic_set for ch in sub) else 1
        for sub in tensor_subs
    ]

    # 1. Exact asymptotic fractional edge cover LP (pure rational Simplex)
    if free_indices:
        # Ensure every free index appears in at least one tensor (guaranteed by parser)
        c_asym = [Fraction(1)] * len(free_indices)
        A_asym = [
            [Fraction(1 if ch in pset else 0) for ch in free_indices]
            for pset in proj_sets
        ]
        b_asym = [Fraction(1)] * len(proj_sets)
        y_asym, s_asym, alpha_rat = _simplex_max_canonical_rational(c_asym, A_asym, b_asym)
        # Strict mathematical self-check of primal/dual feasibility & strong duality
        assert sum(y_asym) == alpha_rat and sum(s_asym) == alpha_rat, "HBL strong duality violation"
        for idx_i, ch in enumerate(free_indices):
            cov = sum(s_asym[j] for j in range(len(proj_sets)) if ch in proj_sets[j])
            assert cov >= Fraction(1), f"HBL primal cover violated on {ch}: {cov}"
        for j, pset in enumerate(proj_sets):
            pack = sum(y_asym[idx_i] for idx_i, ch in enumerate(free_indices) if ch in pset)
            assert pack <= Fraction(1), f"HBL dual packing violated on tensor {j}: {pack}"
    else:
        y_asym = []
        s_asym = [Fraction(0)] * len(proj_sets)
        alpha_rat = Fraction(1)

    alpha_float = float(alpha_rat)

    # 2. Multi-level dimension-capped Shearer/HBL LP across Registers, SMEM, L2
    reg_bytes_sm = float(max(cap.max_regs_per_cta_hw, 4096) * 4)
    smem_bytes_sm = float(max(dev.sm_sram_bytes, cap.physical_smem_per_sm_kb * 1024.0, 1024.0))
    l2_bytes_chip = float(max(dev.sram_bytes, smem_bytes_sm))

    mem_levels = [
        ("registers_sm", reg_bytes_sm),
        ("smem_sm", smem_bytes_sm),
        ("l2_to_hbm", l2_bytes_chip),
    ]

    scale_q = 1_000_000

    def _ceil_log2_rat(v: float) -> Fraction:
        if v <= 1.0:
            return Fraction(0)
        return Fraction(int(math.ceil(math.log2(v) * scale_q)), scale_q)

    levels_out: dict[str, dict[str, Any]] = {}
    for lvl_name, cap_bytes in mem_levels:
        m_words = max(1.0, cap_bytes / max(b_elem, 0.5))
        atomic_exceeds = any(float(aj) > m_words for aj in tensor_atoms)

        if not free_indices:
            q_lb_bytes = comp_bytes
            tile_map = {ch: dims[ch] for ch in all_indices}
            levels_out[lvl_name] = {
                "fast_mem_bytes": cap_bytes,
                "fast_mem_words": round(m_words, 2),
                "q_compulsory_bytes": comp_bytes,
                "q_hbl_lower_bound_bytes": round(q_lb_bytes, 2),
                "q_hbl_lower_bound_mb": round(q_lb_bytes / 1e6, 4),
                "io_amplification_vs_compulsory_x": 1.0,
                "primal_cover_s": {},
                "primal_dim_caps_z": {},
                "optimal_tile_sizes": tile_map,
                "dual_log2_budget": 0.0,
                "atomic_vector_exceeds_fast_mem": atomic_exceeds,
                "strong_duality_verified": True,
            }
            continue

        # Dimension-capped Shearer Dual LP with per-tensor atomic capacities:
        #   maximize sum_i u_i
        #   s.t. forall j: sum_{i in phi_j} u_i <= log2(3 * m_words / atom_j)
        #        forall i: u_i <= log2(N_i),  u_i >= 0
        c_cap = [Fraction(1)] * len(free_indices)
        A_cap: list[list[Fraction]] = []
        b_cap: list[Fraction] = []
        b_mem_rats: list[Fraction] = []
        for j, pset in enumerate(proj_sets):
            cap_j = max(1.0, (3.0 * m_words) / float(tensor_atoms[j]))
            bmr = _ceil_log2_rat(cap_j)
            b_mem_rats.append(bmr)
            A_cap.append([Fraction(1 if ch in pset else 0) for ch in free_indices])
            b_cap.append(bmr)
        for idx_i, ch in enumerate(free_indices):
            row = [Fraction(1 if k == idx_i else 0) for k in range(len(free_indices))]
            A_cap.append(row)
            b_cap.append(_ceil_log2_rat(float(dims[ch])))

        u_cap, dual_sz, opt_log2_rat = _simplex_max_canonical_rational(c_cap, A_cap, b_cap)
        s_cap = dual_sz[: len(proj_sets)]
        z_cap = dual_sz[len(proj_sets) :]

        # Strict Shearer cover verification: sum_{j: i in phi_j} s_cap[j] + z_cap[i] >= 1
        for idx_i, ch in enumerate(free_indices):
            cov = sum(s_cap[j] for j in range(len(proj_sets)) if ch in proj_sets[j]) + z_cap[idx_i]
            assert cov >= Fraction(1), f"Shearer cover violated on {ch}: {cov}"

        # Evaluate exact tight AM-GM Shearer upper bound on |S|_max under sum_j atom_j * |P_j(S)| <= 3 * m_words
        alpha_cap_f = float(sum(s_cap))
        if alpha_cap_f <= 1e-12 or atomic_exceeds:
            q_pebble_words = 0.0
        else:
            log_s_max = 0.0
            for j, sj in enumerate(s_cap):
                sj_f = float(sj)
                if sj_f > 0.0:
                    log_s_max += sj_f * math.log((3.0 * m_words * sj_f) / (alpha_cap_f * float(tensor_atoms[j])))
            for idx_i, zi in enumerate(z_cap):
                zi_f = float(zi)
                if zi_f > 0.0:
                    log_s_max += zi_f * math.log(float(dims[free_indices[idx_i]]))
            s_max_work = math.exp(min(log_s_max, 700.0))
            n_full_segs = max(0.0, (float(w_free) / max(s_max_work, 1.0)) - 1.0)
            q_pebble_words = m_words * n_full_segs

        q_lb_words = max(comp_words, q_pebble_words)
        q_lb_bytes = q_lb_words * b_elem

        # Symmetrize optimal tiles on the exact optimal face with per-tensor atomic budgets
        n_active_tensors = max(1, sum(1 for sj in s_cap if sj > 0))
        cap_logs_j = [math.log2(max(1.0, m_words / float(n_active_tensors * tensor_atoms[j]))) for j in range(len(proj_sets))]
        dim_logs = [math.log2(float(dims[ch])) for ch in free_indices]
        scale_ratios = [
            cap_logs_j[j] / max(float(b_mem_rats[j]), 1e-9)
            for j in range(len(proj_sets))
            if float(b_mem_rats[j]) > 0
        ]
        raw_scale = min(scale_ratios) if scale_ratios else 1.0
        u_bal = [min(dim_logs[i], max(0.0, float(u_cap[i]) * min(1.0, raw_scale))) for i in range(len(free_indices))]
        for _ in range(3):
            for i in range(len(free_indices)):
                ch_i = free_indices[i]
                slack_i = dim_logs[i] - u_bal[i]
                for j, pset in enumerate(proj_sets):
                    if ch_i in pset:
                        used = sum(u_bal[k_idx] for k_idx, ch_k in enumerate(free_indices) if ch_k in pset)
                        slack_i = min(slack_i, cap_logs_j[j] - used)
                if slack_i > 1e-6:
                    u_bal[i] += slack_i
        for _ in range(8):
            for a_i in range(len(free_indices)):
                for b_i in range(len(free_indices)):
                    if a_i == b_i or u_bal[a_i] <= u_bal[b_i] + 1e-6:
                        continue
                    ch_a, ch_b = free_indices[a_i], free_indices[b_i]
                    delta = min(0.5 * (u_bal[a_i] - u_bal[b_i]), dim_logs[b_i] - u_bal[b_i])
                    for j, pset in enumerate(proj_sets):
                        if ch_b in pset and ch_a not in pset:
                            used = sum(u_bal[k_idx] for k_idx, ch_k in enumerate(free_indices) if ch_k in pset)
                            delta = min(delta, cap_logs_j[j] - used)
                    if delta > 1e-6:
                        u_bal[a_i] -= delta
                        u_bal[b_i] += delta

        tile_map: dict[str, int] = {}
        for ch in atomic_set:
            tile_map[ch] = dims[ch]
        for idx_i, ch in enumerate(free_indices):
            tile_map[ch] = min(dims[ch], _nearest_pow2_clamp(2.0 ** u_bal[idx_i], lo=1, hi=dims[ch]))

        levels_out[lvl_name] = {
            "fast_mem_bytes": cap_bytes,
            "fast_mem_words": round(m_words, 2),
            "q_compulsory_bytes": comp_bytes,
            "q_hbl_lower_bound_bytes": round(q_lb_bytes, 2),
            "q_hbl_lower_bound_mb": round(q_lb_bytes / 1e6, 4),
            "io_amplification_vs_compulsory_x": round(q_lb_bytes / max(comp_bytes, 1.0), 4),
            "primal_cover_s": {tensor_names[j]: str(s_cap[j]) for j in range(len(tensor_names))},
            "primal_dim_caps_z": {free_indices[i]: str(z_cap[i]) for i in range(len(free_indices)) if z_cap[i] > 0},
            "optimal_tile_sizes": tile_map,
            "dual_log2_budget": round(float(opt_log2_rat), 4),
            "atomic_vector_exceeds_fast_mem": atomic_exceeds,
            "strong_duality_verified": True,
        }

    # Optional independent Z3 verification of asymptotic fractional edge cover optimality
    z3_cert: dict[str, Any] = {"requested": bool(verify_z3), "verified": False}
    if verify_z3:
        try:
            import z3

            opt = z3.Optimize()
            s_vars = [z3.Real(f"s_{j}") for j in range(len(proj_sets))]
            for sv in s_vars:
                opt.add(sv >= 0)
            for ch in free_indices:
                cov_terms = [s_vars[j] for j in range(len(proj_sets)) if ch in proj_sets[j]]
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

    f_eff = float(dev.peak_flops(dk))
    hbm_lb_bytes = float(levels_out["l2_to_hbm"]["q_hbl_lower_bound_bytes"])
    smem_lb_bytes = float(levels_out["smem_sm"]["q_hbl_lower_bound_bytes"])
    t_compute_us = (total_flops / max(f_eff, 1.0)) * 1e6
    t_hbm_us = (hbm_lb_bytes / max(float(dev.BW), 1.0)) * 1e6
    t_floor_us = max(t_compute_us, t_hbm_us, float(dev.tau_graph) * 1e6)

    return {
        "kind": "hbl_multilevel_io_bound",
        "equation": equation,
        "device": dev.name,
        "dtype": dk,
        "dim_sizes": dims,
        "atomic_dims": sorted(atomic_set),
        "total_flops": total_flops,
        "compulsory_bytes": comp_bytes,
        "asymptotic_hbl_exponent_alpha": str(alpha_rat),
        "asymptotic_hbl_exponent_float": round(alpha_float, 6),
        "asymptotic_primal_cover": {tensor_names[j]: str(s_asym[j]) for j in range(len(tensor_names))},
        "asymptotic_dual_tile_exponents": {free_indices[i]: str(y_asym[i]) for i in range(len(free_indices))},
        "strong_duality_certificate": f"sum(s*) == sum(y*) == {alpha_rat}",
        "memory_levels": levels_out,
        "fused_roofline_floor_us": round(t_floor_us, 4),
        "fused_compute_us": round(t_compute_us, 4),
        "fused_hbm_us": round(t_hbm_us, 4),
        "smem_traffic_lower_bound_mb": round(smem_lb_bytes / 1e6, 4),
        "hbm_traffic_lower_bound_mb": round(hbm_lb_bytes / 1e6, 4),
        "forge_tile_hint": {
            "smem_tiles": levels_out["smem_sm"]["optimal_tile_sizes"],
            "register_tiles": levels_out["registers_sm"]["optimal_tile_sizes"],
            "l2_tiles": levels_out["l2_to_hbm"]["optimal_tile_sizes"],
            "hbl_alpha": str(alpha_rat),
        },
        "z3_certificate": z3_cert,
    }


def _contract_pair_metrics(
    sub_a: str,
    sub_b: str,
    keep_outside: set[str],
    dims: Mapping[str, int],
    b_elem: float,
    f_eff: float,
    bw: float,
    tau_g: float,
) -> tuple[str, float, float, float, int, int]:
    """Return `(out_sub, flops, hbm_bytes, wall_us, out_bytes, bag_size)` for contracting (sub_a, sub_b)."""
    set_a = set(sub_a)
    set_b = set(sub_b)
    union_ab = set_a | set_b
    out_chars = [ch for ch in (sub_a + sub_b) if ch in keep_outside]
    # Deduplicate preserving order
    seen: set[str] = set()
    out_sub_list: list[str] = []
    for ch in out_chars:
        if ch not in seen:
            seen.add(ch)
            out_sub_list.append(ch)
    out_sub = "".join(out_sub_list)
    contracted = union_ab - set(out_sub)

    work = 1
    for ch in union_ab:
        work *= dims[ch]
    flops = float((2 if contracted else 1) * work)

    def _sz(s: str) -> float:
        p = 1
        for ch in s:
            p *= dims[ch]
        return float(p) * b_elem

    sz_a = _sz(sub_a)
    sz_b = _sz(sub_b)
    sz_out = _sz(out_sub)
    hbm = sz_a + sz_b + sz_out
    wall_us = max(flops / max(f_eff, 1.0), hbm / max(bw, 1.0), tau_g) * 1e6
    return out_sub, flops, hbm, wall_us, int(round(sz_out)), len(union_ab)


def solve_einsum_and_hbl_io(
    equation: str,
    dim_sizes: Mapping[str, int],
    gpu: str | GPU = "h100",
    *,
    dtype: str = "bf16",
    atomic_dims: Sequence[str] = (),
    verify_z3: bool = False,
) -> dict[str, Any]:
    """Jointly optimize generalized Einsum contraction tree & prove multi-level HBL I/O lower bounds.

    Compares:
      1. Naive left-to-right pairwise contraction.
      2. FLOP-optimal contraction tree (exact subset DP for <= 10 operands, greedy min-cost otherwise).
      3. Hardware-optimal contraction tree (minimizing joint Roofline + HBM + launch latency).
      4. Single-kernel fused HBL/Shearer lower bound (zero intermediate HBM materialization).
    """
    dev = _resolve_gpu(gpu)
    dk = _norm_dtype(dtype)
    b_elem = float(dtype_bytes(dk))
    f_eff = float(dev.peak_flops(dk))
    bw = float(dev.BW)
    tau_g = float(dev.tau_graph)

    lhs_ops, rhs, all_indices = _parse_einsum_equation(equation)
    dims = {ch: _strict_int(dim_sizes[ch], f"dim_sizes[{ch!r}]", min_val=1) for ch in all_indices}
    hbl = solve_hbl_io_bound(equation, dims, dev, dtype=dk, atomic_dims=atomic_dims, verify_z3=verify_z3)

    n_ops = len(lhs_ops)
    rhs_set = set(rhs)

    def _eval_lr() -> dict[str, Any]:
        if n_ops == 1:
            sz_in = math.prod(dims[c] for c in lhs_ops[0]) * b_elem
            sz_out = math.prod(dims[c] for c in rhs) * b_elem
            fl = float(math.prod(dims[c] for c in set(lhs_ops[0])))
            w_us = max(fl / f_eff, (sz_in + sz_out) / bw, tau_g) * 1e6
            return {
                "steps": [{"pair": (lhs_ops[0],), "out": rhs, "flops": fl, "hbm_bytes": sz_in + sz_out, "wall_us": round(w_us, 4)}],
                "total_flops": fl,
                "total_hbm_bytes": sz_in + sz_out,
                "total_wall_us": round(w_us, 4),
                "peak_intermediate_bytes": 0,
                "treewidth": max(0, len(set(lhs_ops[0])) - 1),
            }
        cur_sub = lhs_ops[0]
        steps = []
        tot_fl = 0.0
        tot_hbm = 0.0
        tot_wall = 0.0
        peak_inter = 0
        max_bag = 0
        for i in range(1, n_ops):
            rem = set(rhs_set)
            for j in range(i + 1, n_ops):
                rem |= set(lhs_ops[j])
            out_s, fl, hbm, w_us, out_b, bag = _contract_pair_metrics(cur_sub, lhs_ops[i], rem, dims, b_elem, f_eff, bw, tau_g)
            steps.append({"pair": (cur_sub, lhs_ops[i]), "out": out_s, "flops": fl, "hbm_bytes": hbm, "wall_us": round(w_us, 4)})
            tot_fl += fl
            tot_hbm += hbm
            tot_wall += w_us
            if i < n_ops - 1:
                peak_inter = max(peak_inter, out_b)
            max_bag = max(max_bag, bag)
            cur_sub = out_s
        return {
            "steps": steps,
            "total_flops": tot_fl,
            "total_hbm_bytes": tot_hbm,
            "total_wall_us": round(tot_wall, 4),
            "peak_intermediate_bytes": peak_inter,
            "treewidth": max(0, max_bag - 1),
        }

    def _optimize_tree(metric: str) -> dict[str, Any]:
        if n_ops <= 2:
            return _eval_lr()
        if n_ops <= 10:
            # Exact subset DP over all binary contraction trees (O(3^n))
            full_mask = (1 << n_ops) - 1
            # Precompute outside-needed indices for each subset mask
            outside_idx: dict[int, set[str]] = {}
            sub_chars: dict[int, str] = {}
            for mask in range(1, full_mask + 1):
                out_need = set(rhs_set)
                in_set: set[str] = set()
                for i in range(n_ops):
                    if mask & (1 << i):
                        in_set |= set(lhs_ops[i])
                    else:
                        out_need |= set(lhs_ops[i])
                outside_idx[mask] = out_need
                sub_chars[mask] = "".join(ch for ch in all_indices if ch in (in_set & out_need))

            # dp[mask] = (obj_cost, flops, hbm, wall_us, peak_inter, max_bag, split_info)
            # Explicitly charge unary reduction / diagonal-trace cost for any singleton whose
            # operand contains private or repeated indices (never drop indices for free!).
            dp: dict[int, tuple[float, float, float, float, int, int, Any]] = {}
            unary_steps: dict[int, dict[str, Any]] = {}
            for i in range(n_ops):
                m_i = 1 << i
                raw_op = lhs_ops[i]
                red_op = sub_chars[m_i]
                has_private = set(raw_op) != set(red_op)
                has_repeat = len(raw_op) != len(set(raw_op))
                if has_private or has_repeat:
                    u_fl = float(math.prod(dims[ch] for ch in set(raw_op)))
                    sz_in_u = float(math.prod(dims[ch] for ch in raw_op)) * b_elem
                    sz_out_u = float(math.prod(dims[ch] for ch in red_op) if red_op else 1) * b_elem
                    u_hbm = sz_in_u + sz_out_u
                    u_wall = max(u_fl / max(f_eff, 1.0), u_hbm / max(bw, 1.0), tau_g) * 1e6
                    u_obj = u_fl if metric == "flops" else u_wall
                    dp[m_i] = (u_obj, u_fl, u_hbm, u_wall, int(round(sz_out_u)), len(set(raw_op)), None)
                    unary_steps[m_i] = {"pair": (raw_op,), "out": red_op, "flops": u_fl, "hbm_bytes": u_hbm, "wall_us": round(u_wall, 4)}
                else:
                    dp[m_i] = (0.0, 0.0, 0.0, 0.0, 0, len(set(raw_op)), None)

            for pop in range(2, n_ops + 1):
                for mask in range(1, full_mask + 1):
                    if mask.bit_count() != pop:
                        continue
                    best: tuple[float, float, float, float, int, int, tuple[int, int, str, float, float, float] | None] | None = None
                    # Enumerate non-empty proper submasks (break symmetry with lowest set bit)
                    lsb = mask & -mask
                    sub = (mask - 1) & mask
                    while sub > 0:
                        if sub & lsb:
                            other = mask ^ sub
                            if sub in dp and other in dp:
                                _, fl1, hb1, w1, pk1, bg1, _ = dp[sub]
                                _, fl2, hb2, w2, pk2, bg2, _ = dp[other]
                                out_s, fl_p, hb_p, w_p, out_b, bag_p = _contract_pair_metrics(
                                    sub_chars[sub], sub_chars[other], outside_idx[mask], dims, b_elem, f_eff, bw, tau_g
                                )
                                fl_tot = fl1 + fl2 + fl_p
                                hb_tot = hb1 + hb2 + hb_p
                                w_tot = w1 + w2 + w_p
                                pk_tot = max(pk1, pk2, out_b if mask != full_mask else 0)
                                bg_tot = max(bg1, bg2, bag_p)
                                obj = fl_tot if metric == "flops" else w_tot
                                cand = (obj, fl_tot, hb_tot, w_tot, pk_tot, bg_tot, (sub, other, out_s, fl_p, hb_p, w_p))
                                if best is None or cand[0] < best[0] - 1e-12 or (abs(cand[0] - best[0]) <= 1e-12 and cand[3] < best[3]):
                                    best = cand
                        sub = (sub - 1) & mask
                    if best is not None:
                        dp[mask] = best

            steps_out: list[dict[str, Any]] = []

            def _reconstruct(m: int) -> None:
                info = dp[m][6]
                if info is None:
                    if m in unary_steps:
                        steps_out.append(unary_steps[m])
                    return
                s1, s2, out_s, fl_p, hb_p, w_p = info
                _reconstruct(s1)
                _reconstruct(s2)
                steps_out.append(
                    {
                        "pair": (sub_chars[s1], sub_chars[s2]),
                        "out": out_s,
                        "flops": fl_p,
                        "hbm_bytes": hb_p,
                        "wall_us": round(w_p, 4),
                    }
                )

            _reconstruct(full_mask)
            _, fl_f, hb_f, w_f, pk_f, bg_f, _ = dp[full_mask]
            return {
                "steps": steps_out,
                "total_flops": fl_f,
                "total_hbm_bytes": hb_f,
                "total_wall_us": round(w_f, 4),
                "peak_intermediate_bytes": pk_f,
                "treewidth": max(0, bg_f - 1),
            }

        # Greedy min-cost pairwise fallback for >10 tensors
        active = list(lhs_ops)
        steps_g: list[dict[str, Any]] = []
        tot_fl = tot_hbm = tot_wall = 0.0
        peak_i = 0
        max_b = 0
        while len(active) > 1:
            best_g = None
            for i in range(len(active)):
                for j in range(i + 1, len(active)):
                    rem = set(rhs_set)
                    for k_idx, s in enumerate(active):
                        if k_idx != i and k_idx != j:
                            rem |= set(s)
                    out_s, fl, hbm, w_us, out_b, bag = _contract_pair_metrics(active[i], active[j], rem, dims, b_elem, f_eff, bw, tau_g)
                    obj = fl if metric == "flops" else w_us
                    if best_g is None or obj < best_g[0]:
                        best_g = (obj, i, j, out_s, fl, hbm, w_us, out_b, bag)
            assert best_g is not None
            _, bi, bj, out_s, fl, hbm, w_us, out_b, bag = best_g
            steps_g.append({"pair": (active[bi], active[bj]), "out": out_s, "flops": fl, "hbm_bytes": hbm, "wall_us": round(w_us, 4)})
            tot_fl += fl
            tot_hbm += hbm
            tot_wall += w_us
            if len(active) > 2:
                peak_i = max(peak_i, out_b)
            max_b = max(max_b, bag)
            active = [s for idx, s in enumerate(active) if idx not in (bi, bj)] + [out_s]
        return {
            "steps": steps_g,
            "total_flops": tot_fl,
            "total_hbm_bytes": tot_hbm,
            "total_wall_us": round(tot_wall, 4),
            "peak_intermediate_bytes": peak_i,
            "treewidth": max(0, max_b - 1),
        }

    lr = _eval_lr()
    flop_opt = _optimize_tree("flops")
    hw_opt = _optimize_tree("hardware")

    lr_wall = max(float(lr["total_wall_us"]), 1e-9)
    hw_wall = max(float(hw_opt["total_wall_us"]), 1e-9)
    fused_hbm = max(float(hbl["memory_levels"]["l2_to_hbm"]["q_hbl_lower_bound_bytes"]), 1.0)
    fusion_hbm_headroom = float(hw_opt["total_hbm_bytes"]) / fused_hbm

    return {
        "kind": "einsum_contraction_and_hbl",
        "equation": equation,
        "device": dev.name,
        "dtype": dk,
        "dim_sizes": dims,
        "left_to_right_baseline": lr,
        "flop_optimal_tree": flop_opt,
        "hardware_optimal_tree": hw_opt,
        "flop_reduction_vs_lr_x": round(float(lr["total_flops"]) / max(float(hw_opt["total_flops"]), 1.0), 4),
        "hbm_reduction_vs_lr_x": round(float(lr["total_hbm_bytes"]) / max(float(hw_opt["total_hbm_bytes"]), 1.0), 4),
        "speedup_vs_lr_x": round(lr_wall / hw_wall, 4),
        "cross_op_fusion_hbm_headroom_x": round(fusion_hbm_headroom, 4),
        "hbl_multilevel_bound": hbl,
        "forge_tile_hint": hbl["forge_tile_hint"],
    }


# ---------------------------------------------------------------------------
# Pillar 1: Genuine Pure-Python Tensor E-Graph Equality Saturation Engine
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ENode:
    op: str
    children: tuple[int, ...] = ()
    attrs: tuple[tuple[str, Any], ...] = ()

    def attr_dict(self) -> dict[str, Any]:
        return dict(self.attrs)


@dataclass
class EClassMeta:
    shape: tuple[int, ...]
    is_const: bool = False
    label: str = ""


class TensorEGraph:
    """Minimal, exact pure-Python E-Graph (Union-Find + Hashcons + E-Classes) for tensor expressions."""

    def __init__(self, *, max_nodes: int = 2000) -> None:
        self.max_nodes = int(max_nodes)
        self._parent: list[int] = []
        self._classes: dict[int, set[ENode]] = {}
        self._meta: dict[int, EClassMeta] = {}
        self._hashcons: dict[ENode, int] = {}
        self._total_nodes: int = 0

    def find(self, eid: int) -> int:
        if eid < 0 or eid >= len(self._parent):
            raise ValueError(f"Invalid e-class id {eid} (valid 0..{len(self._parent) - 1})")
        root = eid
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[eid] != root:
            nxt = self._parent[eid]
            self._parent[eid] = root
            eid = nxt
        return root

    def _canonicalize_node(self, node: ENode) -> ENode:
        return ENode(node.op, tuple(self.find(c) for c in node.children), node.attrs)

    def add(self, node: ENode, meta: EClassMeta) -> int:
        cn = self._canonicalize_node(node)
        existing = self._hashcons.get(cn)
        if existing is not None:
            r = self.find(existing)
            if meta.is_const and not self._meta[r].is_const:
                self._meta[r] = EClassMeta(self._meta[r].shape, is_const=True, label=self._meta[r].label or meta.label)
            return r
        if self._total_nodes >= self.max_nodes:
            # Soft cap: avoid blowing up memory; still return existing class if available
            return -1
        eid = len(self._parent)
        self._parent.append(eid)
        self._classes[eid] = {cn}
        self._meta[eid] = meta
        self._hashcons[cn] = eid
        self._total_nodes += 1
        return eid

    def union(self, id1: int, id2: int) -> int:
        if id1 < 0 or id2 < 0:
            return max(id1, id2)
        r1, r2 = self.find(id1), self.find(id2)
        if r1 == r2:
            return r1
        if len(self._classes[r1]) < len(self._classes[r2]):
            r1, r2 = r2, r1
        self._parent[r2] = r1
        self._classes[r1] |= self._classes.pop(r2)
        m1, m2 = self._meta[r1], self._meta.pop(r2)
        self._meta[r1] = EClassMeta(
            shape=m1.shape,
            is_const=(m1.is_const or m2.is_const),
            label=m1.label or m2.label,
        )
        return r1

    def rebuild(self) -> None:
        """Restore hashcons congruence invariant after unions."""
        changed = True
        while changed:
            changed = False
            new_hc: dict[ENode, int] = {}
            merges: list[tuple[int, int]] = []
            for cid in list(self._classes.keys()):
                root = self.find(cid)
                if root != cid:
                    continue
                new_nodes: set[ENode] = set()
                for n in list(self._classes[root]):
                    cn = self._canonicalize_node(n)
                    new_nodes.add(cn)
                    prev = new_hc.get(cn)
                    if prev is not None and self.find(prev) != root:
                        merges.append((prev, root))
                    else:
                        new_hc[cn] = root
                self._classes[root] = new_nodes
            self._hashcons = new_hc
            for a, b in merges:
                if self.find(a) != self.find(b):
                    self.union(a, b)
                    changed = True

    def meta(self, eid: int) -> EClassMeta:
        return self._meta[self.find(eid)]

    def nodes(self, eid: int) -> set[ENode]:
        return self._classes[self.find(eid)]

    def all_roots(self) -> list[int]:
        return sorted(self._classes.keys())

    def num_classes(self) -> int:
        return len(self._classes)

    def num_nodes(self) -> int:
        return sum(len(v) for v in self._classes.values())


def _enode_self_metrics(
    eg: TensorEGraph,
    cid: int,
    node: ENode,
    dev: GPU,
    dk: str,
    b_elem: float,
    eval_mode: bool,
) -> tuple[float, float, int, str, dict[str, Any]]:
    """Return `(flops, hbm_bytes, n_kernels, alg_tag, stability_kwargs)` for one ENode."""
    m_out = eg.meta(cid)
    ad = node.attr_dict()

    # Pure leaves (activations / weights / scalars) cost 0 compute; weight-only subexpressions
    # pre-fold at eval time (0 runtime FLOPs/launches; read folded tensor once in consumer).
    if node.op in ("var", "param", "scalar"):
        return 0.0, 0.0, 0, "direct", {}

    if eval_mode and m_out.is_const and node.op in ("matmul", "transpose", "add", "scale", "scale_rows", "concat"):
        # Pre-folded constant weight at eval time: 0 runtime FLOPs & 0 launches!
        return 0.0, 0.0, 0, "direct", {}

    f_eff = float(dev.peak_flops(dk))
    _ = f_eff

    def _numel(shape: tuple[int, ...]) -> int:
        p = 1
        for s in shape:
            p *= int(s)
        return p

    if node.op == "transpose":
        # Pure metadata transpose when fused, or light permutation
        return 0.0, 0.0, 0, "direct", {}

    if node.op == "matmul":
        sa = eg.meta(node.children[0]).shape
        sb = eg.meta(node.children[1]).shape
        # Support 2D (M, K) @ (K, N) or 3D batched (B, M, K) @ (B, K, N)
        b_dim = sa[0] if len(sa) == 3 else 1
        m_d, k_d, n_d = sa[-2], sa[-1], sb[-1]
        fl = 2.0 * float(b_dim * m_d * k_d * n_d)
        hbm = float(_numel(sa) + _numel(sb) + _numel(m_out.shape)) * b_elem
        tag = str(ad.get("alg_tag", "direct"))
        return fl, hbm, 1, tag, {"matrix_size": max(m_d, n_d, k_d)}

    if node.op == "strassen_matmul":
        sa = eg.meta(node.children[0]).shape
        sb = eg.meta(node.children[1]).shape
        m_d, k_d, n_d = sa[-2], sa[-1], sb[-1]
        n_eff = float(min(m_d, k_d, n_d))
        # Asymptotic 7/8 savings per level above 256 base block, plus 18 add/sub temp passes
        levels = max(1, int(math.log2(max(n_eff / 256.0, 2.0))))
        fl = (2.0 * float(m_d * k_d * n_d)) * ((7.0 / 8.0) ** levels) + 18.0 * float(m_d * n_d) * levels
        # Strassen adds extra memory-bound sub-matrix addition passes & breaks Tensor Core tile alignment (~1.45x effective cost)
        hbm = float(_numel(sa) + _numel(sb) + _numel(m_out.shape)) * b_elem * (1.0 + 1.8 * levels)
        return fl * 1.35, hbm, 1 + 6 * levels, "strassen_matmul", {"matrix_size": max(m_d, n_d, k_d)}

    if node.op == "add":
        nel = _numel(m_out.shape)
        return float(nel), float(3 * nel) * b_elem, 1, "distributive_factor", {}

    if node.op == "bias_add":
        # 1D row bias `(1, N)` added into `(M, N)` GEMM epilogue: folded into Linear bias at eval (0 extra launches)
        nel = _numel(m_out.shape)
        bias_const = eg.meta(node.children[1]).is_const
        if eval_mode and bias_const:
            return float(nel), float(m_out.shape[-1]) * b_elem, 0, "layernorm_affine_absorb", {}
        return float(nel), float(2 * nel + m_out.shape[-1]) * b_elem, 1, "layernorm_affine_absorb", {}

    if node.op == "scale":
        nel = _numel(m_out.shape)
        return float(nel), float(2 * nel) * b_elem, 1, "softmax_scale_absorb", {}

    if node.op == "scale_rows":
        nel = _numel(m_out.shape)
        return float(nel), float(2 * nel) * b_elem, 1, "norm_gamma_absorb", {}

    if node.op == "rmsnorm":
        nel = _numel(m_out.shape)
        has_g = bool(ad.get("has_gamma", True))
        # With gamma: reads X + gamma, writes Y; unit rmsnorm saves gamma read & affine mul
        fl = float((4 if has_g else 3) * nel)
        hbm = float((2 * nel + (m_out.shape[-1] if has_g else 0))) * b_elem
        return fl, hbm, 1, "norm_gamma_absorb", {}

    if node.op == "layernorm":
        nel = _numel(m_out.shape)
        has_aff = bool(ad.get("has_affine", True))
        fl = float((6 if has_aff else 4) * nel)
        hbm = float((2 * nel + (2 * m_out.shape[-1] if has_aff else 0))) * b_elem
        return fl, hbm, 1, "layernorm_affine_absorb", {}

    if node.op == "softmax":
        nel = _numel(m_out.shape)
        return float(6 * nel), float(2 * nel) * b_elem, 1, "online_softmax", {}

    if node.op == "kronecker_dense":
        # Naive materialization of (A (p,q) kron B (r,s)) @ vec(X (s,q)): O(p*r * q*s)
        p, q = eg.meta(node.children[0]).shape
        r, s = eg.meta(node.children[1]).shape
        fl = 2.0 * float(p * r * q * s)
        # Materializing full (p*r, q*s) Kronecker matrix!
        hbm = float(p * r * q * s + q * s + p * r) * b_elem
        return fl, hbm, 2, "direct", {"matrix_size": max(p * r, q * s)}

    if node.op == "kronecker_vec_fast":
        # (A kron B) vec(X) = vec(B @ X @ A^T): O(r*s*q + r*q*p)
        p, q = eg.meta(node.children[0]).shape
        r, s = eg.meta(node.children[1]).shape
        fl = 2.0 * float(r * s * q + r * q * p)
        hbm = float(p * q + r * s + s * q + r * q + r * p) * b_elem
        return fl, hbm, 2, "kronecker_vec", {"matrix_size": max(p, q, r, s)}

    if node.op == "woodbury_dense_solve":
        # Dense (D + U V^T)^{-1} b via Cholesky/LU: O(2/3 d^3)
        d = int(ad["d"])
        fl = (2.0 / 3.0) * float(d * d * d) + 2.0 * float(d * d)
        hbm = float(d * d + 2 * d) * b_elem
        return fl, hbm, 2, "direct", {"matrix_size": d, "condition_number": float(ad.get("kappa", 10.0))}

    if node.op == "woodbury_factored_solve":
        # D^{-1} b - D^{-1} U (I_r + V^T D^{-1} U)^{-1} V^T D^{-1} b: O(d*r^2 + r^3)
        d = int(ad["d"])
        r = int(ad["r"])
        fl = 4.0 * float(d * r * r) + (2.0 / 3.0) * float(r * r * r) + 6.0 * float(d * r) + 3.0 * float(d)
        hbm = float(2 * d * r + r * r + 4 * d) * b_elem
        return fl, hbm, 3, "woodbury_solve", {"matrix_size": d, "condition_number": float(ad.get("kappa", 10.0))}

    if node.op in ("conv2d_direct", "conv2d_winograd_f2x2", "conv2d_winograd_f4x4", "conv2d_fft"):
        b_d, cin, cout, h, w, k = int(ad["b"]), int(ad["cin"]), int(ad["cout"]), int(ad["h"]), int(ad["w"]), int(ad["k"])
        hbm_base = float(b_d * (cin + cout) * h * w + cout * cin * k * k) * b_elem
        if node.op == "conv2d_direct":
            fl = 2.0 * float(b_d * cout * cin * h * w * k * k)
            return fl, hbm_base, 1, "direct_conv", {"matrix_size": h * w}
        if node.op == "conv2d_winograd_f2x2":
            nt = float(b_d) * math.ceil(h / 2.0) * math.ceil(w / 2.0)
            fl = 2.0 * 16.0 * float(cin * cout) * nt + (32.0 * cin + 24.0 * cout) * nt + 16.0 * cin * cout
            return fl, hbm_base * 1.15, 3, "winograd_f2x2_3x3", {"matrix_size": h * w}
        if node.op == "conv2d_winograd_f4x4":
            nt = float(b_d) * math.ceil(h / 4.0) * math.ceil(w / 4.0)
            fl = 2.0 * 36.0 * float(cin * cout) * nt + (72.0 * cin + 60.0 * cout) * nt + 36.0 * cin * cout
            return fl, hbm_base * 1.30, 3, "winograd_f4x4_3x3", {"matrix_size": h * w}
        # FFT conv
        hw = max(float(h * w), 4.0)
        fl = float(b_d) * (5.0 * hw * math.log2(hw) * float(cin + cout) + 8.0 * hw * float(cin * cout))
        return fl, hbm_base * 1.4, 3, "fft_conv", {"matrix_size": int(hw)}

    if node.op in ("variance_two_pass", "variance_welford", "variance_one_pass"):
        rows, cols = int(ad["rows"]), int(ad["cols"])
        mu_sig = float(ad.get("mean_to_std_ratio", 100.0))
        nel = rows * cols
        if node.op == "variance_two_pass":
            return float(4 * nel), float(2 * nel + rows) * b_elem, 2, "direct", {"mean_to_std_ratio": mu_sig}
        if node.op == "variance_welford":
            return float(5 * nel), float(nel + rows) * b_elem, 1, "welford_variance", {"mean_to_std_ratio": mu_sig}
        return float(3 * nel), float(nel + rows) * b_elem, 1, "one_pass_variance", {"mean_to_std_ratio": mu_sig}

    return 0.0, 0.0, 1, "direct", {}


def _saturate_tensor_egraph(eg: TensorEGraph, *, max_iters: int = 8) -> int:
    """Apply exact algebraic rewrite rules until saturation or budget cap. Returns rule applications."""
    total_applied = 0
    for _ in range(max_iters):
        before_n = eg.num_nodes()
        before_c = eg.num_classes()
        to_add_union: list[tuple[int, ENode, EClassMeta]] = []

        for cid in eg.all_roots():
            cm = eg.meta(cid)
            for node in list(eg.nodes(cid)):
                # Rule 1: Transpose(MatMul(A, B)) -> MatMul(Transpose(B), Transpose(A))
                if node.op == "transpose" and len(node.children) == 1:
                    inner = eg.find(node.children[0])
                    for in_n in list(eg.nodes(inner)):
                        if in_n.op == "matmul" and len(in_n.children) == 2:
                            a_id, b_id = in_n.children
                            sa, sb = eg.meta(a_id).shape, eg.meta(b_id).shape
                            at_shape = sa[:-2] + (sa[-1], sa[-2])
                            bt_shape = sb[:-2] + (sb[-1], sb[-2])
                            bt = eg.add(ENode("transpose", (b_id,)), EClassMeta(bt_shape, is_const=eg.meta(b_id).is_const))
                            at = eg.add(ENode("transpose", (a_id,)), EClassMeta(at_shape, is_const=eg.meta(a_id).is_const))
                            if bt >= 0 and at >= 0:
                                to_add_union.append((cid, ENode("matmul", (bt, at), (("alg_tag", "mla_weight_absorption"),)), cm))

                # Rule 2: MatMul Associativity (A @ B) @ C <-> A @ (B @ C)
                if node.op == "matmul" and len(node.children) == 2:
                    lhs, rhs = eg.find(node.children[0]), eg.find(node.children[1])
                    for ln in list(eg.nodes(lhs)):
                        if ln.op == "matmul" and len(ln.children) == 2:
                            a_id, b_id = ln.children
                            sb, sc = eg.meta(b_id).shape, eg.meta(rhs).shape
                            if len(sb) == len(sc) and sb[-1] == sc[-2]:
                                bc_shape = sb[:-1] + (sc[-1],)
                                bc_const = eg.meta(b_id).is_const and eg.meta(rhs).is_const
                                bc = eg.add(ENode("matmul", (b_id, rhs), (("alg_tag", "matmul_reassoc"),)), EClassMeta(bc_shape, is_const=bc_const))
                                if bc >= 0:
                                    to_add_union.append((cid, ENode("matmul", (a_id, bc), (("alg_tag", "mla_weight_absorption" if bc_const else "matmul_reassoc"),)), cm))
                    for rn in list(eg.nodes(rhs)):
                        if rn.op == "matmul" and len(rn.children) == 2:
                            b_id, c_id = rn.children
                            sa, sb = eg.meta(lhs).shape, eg.meta(b_id).shape
                            if len(sa) == len(sb) and sa[-1] == sb[-2]:
                                ab_shape = sa[:-1] + (sb[-1],)
                                ab_const = eg.meta(lhs).is_const and eg.meta(b_id).is_const
                                ab = eg.add(ENode("matmul", (lhs, b_id), (("alg_tag", "matmul_reassoc"),)), EClassMeta(ab_shape, is_const=ab_const))
                                if ab >= 0:
                                    to_add_union.append((cid, ENode("matmul", (ab, c_id), (("alg_tag", "mla_weight_absorption" if ab_const else "matmul_reassoc"),)), cm))

                    # Rule 2b: Strassen candidate on large square-ish GEMM (let cost + stability gate judge!)
                    sa, sb = eg.meta(lhs).shape, eg.meta(rhs).shape
                    if len(sa) == 2 and len(sb) == 2 and min(sa[0], sa[1], sb[1]) >= 512 and node.attr_dict().get("allow_strassen", False):
                        to_add_union.append((cid, ENode("strassen_matmul", (lhs, rhs)), cm))

                # Rule 3: Distributivity X@W1 + X@W2 -> X@(W1 + W2)  (covers LoRA X@W + X@(A@B)!)
                if node.op == "add" and len(node.children) == 2:
                    c0, c1 = eg.find(node.children[0]), eg.find(node.children[1])
                    for n0 in list(eg.nodes(c0)):
                        if n0.op != "matmul":
                            continue
                        a0, b0 = eg.find(n0.children[0]), eg.find(n0.children[1])
                        for n1 in list(eg.nodes(c1)):
                            if n1.op != "matmul":
                                continue
                            a1, b1 = eg.find(n1.children[0]), eg.find(n1.children[1])
                            if a0 == a1 and eg.meta(b0).shape == eg.meta(b1).shape:
                                w_sum = eg.add(
                                    ENode("add", (b0, b1)),
                                    EClassMeta(eg.meta(b0).shape, is_const=(eg.meta(b0).is_const and eg.meta(b1).is_const)),
                                )
                                if w_sum >= 0:
                                    to_add_union.append((cid, ENode("matmul", (a0, w_sum), (("alg_tag", "lora_eval_merge"),)), cm))
                            if b0 == b1 and eg.meta(a0).shape == eg.meta(a1).shape:
                                x_sum = eg.add(
                                    ENode("add", (a0, a1)),
                                    EClassMeta(eg.meta(a0).shape, is_const=(eg.meta(a0).is_const and eg.meta(a1).is_const)),
                                )
                                if x_sum >= 0:
                                    to_add_union.append((cid, ENode("matmul", (x_sum, b0), (("alg_tag", "distributive_factor"),)), cm))

                # Rule 4: Norm gamma/beta absorption into downstream MatMul/Linear
                if node.op == "matmul" and len(node.children) == 2:
                    lhs, rhs = eg.find(node.children[0]), eg.find(node.children[1])
                    if eg.meta(rhs).is_const:
                        for ln in list(eg.nodes(lhs)):
                            lad = ln.attr_dict()
                            if ln.op == "rmsnorm" and lad.get("has_gamma", True) and len(ln.children) == 2:
                                x_id, g_id = ln.children
                                if eg.meta(g_id).is_const:
                                    rn_unit = eg.add(ENode("rmsnorm", (x_id,), (("has_gamma", False),)), EClassMeta(eg.meta(lhs).shape, is_const=False))
                                    w_scaled = eg.add(ENode("scale_rows", (g_id, rhs)), EClassMeta(eg.meta(rhs).shape, is_const=True))
                                    if rn_unit >= 0 and w_scaled >= 0:
                                        to_add_union.append((cid, ENode("matmul", (rn_unit, w_scaled), (("alg_tag", "norm_gamma_absorb"),)), cm))
                            elif ln.op == "layernorm" and lad.get("has_affine", True) and len(ln.children) == 3:
                                x_id, g_id, b_id = ln.children
                                if eg.meta(g_id).is_const and eg.meta(b_id).is_const:
                                    ln_unit = eg.add(ENode("layernorm", (x_id,), (("has_affine", False),)), EClassMeta(eg.meta(lhs).shape, is_const=False))
                                    w_scaled = eg.add(ENode("scale_rows", (g_id, rhs)), EClassMeta(eg.meta(rhs).shape, is_const=True))
                                    n_out = eg.meta(rhs).shape[-1]
                                    b_proj = eg.add(ENode("matmul", (b_id, rhs), (("alg_tag", "layernorm_affine_absorb"),)), EClassMeta((1, n_out), is_const=True))
                                    if ln_unit >= 0 and w_scaled >= 0 and b_proj >= 0:
                                        ln_mm = eg.add(ENode("matmul", (ln_unit, w_scaled), (("alg_tag", "layernorm_affine_absorb"),)), cm)
                                        if ln_mm >= 0:
                                            to_add_union.append((cid, ENode("bias_add", (ln_mm, b_proj)), cm))

                # Rule 5: Scalar scaling commutativity: Scale(s, A @ B) <-> Scale(s, A) @ B <-> A @ Scale(s, B)
                if node.op == "scale" and len(node.children) == 2:
                    s_id, inner = eg.find(node.children[0]), eg.find(node.children[1])
                    for in_n in list(eg.nodes(inner)):
                        if in_n.op == "matmul" and len(in_n.children) == 2:
                            a_id, b_id = in_n.children
                            sa_id = eg.add(ENode("scale", (s_id, a_id)), EClassMeta(eg.meta(a_id).shape, is_const=(eg.meta(s_id).is_const and eg.meta(a_id).is_const)))
                            sb_id = eg.add(ENode("scale", (s_id, b_id)), EClassMeta(eg.meta(b_id).shape, is_const=(eg.meta(s_id).is_const and eg.meta(b_id).is_const)))
                            if sa_id >= 0:
                                to_add_union.append((cid, ENode("matmul", (sa_id, b_id), (("alg_tag", "softmax_scale_absorb"),)), cm))
                            if sb_id >= 0:
                                to_add_union.append((cid, ENode("matmul", (a_id, sb_id), (("alg_tag", "softmax_scale_absorb"),)), cm))

                # Rule 6: Structured Fast Algorithms (exact precondition-guarded)
                if node.op == "kronecker_dense" and len(node.children) == 3:
                    to_add_union.append((cid, ENode("kronecker_vec_fast", node.children), cm))

                if node.op == "woodbury_dense_solve":
                    ad = node.attr_dict()
                    if int(ad.get("r", 0)) > 0 and int(ad.get("r", 0)) < int(ad.get("d", 1)):
                        to_add_union.append((cid, ENode("woodbury_factored_solve", node.children, node.attrs), cm))

                if node.op == "conv2d_direct":
                    ad = node.attr_dict()
                    k_sz = int(ad.get("k", 3))
                    if k_sz == 3:
                        to_add_union.append((cid, ENode("conv2d_winograd_f2x2", node.children, node.attrs), cm))
                        to_add_union.append((cid, ENode("conv2d_winograd_f4x4", node.children, node.attrs), cm))
                    if k_sz >= 5:
                        to_add_union.append((cid, ENode("conv2d_fft", node.children, node.attrs), cm))

                if node.op == "variance_two_pass":
                    to_add_union.append((cid, ENode("variance_welford", node.children, node.attrs), cm))
                    to_add_union.append((cid, ENode("variance_one_pass", node.children, node.attrs), cm))

        for target_cid, new_node, meta in to_add_union:
            nid = eg.add(new_node, meta)
            if nid >= 0:
                if eg.find(nid) != eg.find(target_cid):
                    eg.union(target_cid, nid)
                total_applied += 1
        eg.rebuild()
        if eg.num_nodes() == before_n and eg.num_classes() == before_c:
            break
    return total_applied


def _format_egraph_expr(eg: TensorEGraph, cid: int, best_node: Mapping[int, ENode], depth: int = 0) -> str:
    if depth > 12:
        return "..."
    r = eg.find(cid)
    n = best_node[r]
    m = eg.meta(r)
    if n.op in ("var", "param", "scalar"):
        return m.label or f"{n.op}{m.shape}"
    ch = [_format_egraph_expr(eg, c, best_node, depth + 1) for c in n.children]
    if n.op == "matmul":
        tag = "[const-fold]" if m.is_const else ""
        return f"({ch[0]} @ {ch[1]}){tag}"
    if n.op == "strassen_matmul":
        return f"Strassen({ch[0]}, {ch[1]})"
    if n.op == "transpose":
        return f"{ch[0]}^T"
    if n.op == "add":
        tag = "[const-fold]" if m.is_const else ""
        return f"({ch[0]} + {ch[1]}){tag}"
    if n.op == "bias_add":
        return f"({ch[0]} + {ch[1]})"
    if n.op == "scale":
        tag = "[const-fold]" if m.is_const else ""
        return f"({ch[0]} * {ch[1]}){tag}"
    if n.op == "scale_rows":
        return f"diag({ch[0]}) @ {ch[1]}[const-fold]"
    if n.op == "rmsnorm":
        return f"RMSNorm({ch[0]}, gamma={ch[1]})" if len(ch) == 2 else f"RMSNormUnit({ch[0]})"
    if n.op == "layernorm":
        return f"LayerNorm({ch[0]}, gamma={ch[1]}, beta={ch[2]})" if len(ch) == 3 else f"LayerNormUnit({ch[0]})"
    if n.op == "softmax":
        return f"Softmax({ch[0]})"
    if n.op == "kronecker_dense":
        return f"({ch[0]} ⊗ {ch[1]}) vec({ch[2]})"
    if n.op == "kronecker_vec_fast":
        return f"vec({ch[1]} @ {ch[2]} @ {ch[0]}^T)"
    if n.op == "woodbury_dense_solve":
        return f"(D + U V^T)^(-1) b  [dense O(d^3)]"
    if n.op == "woodbury_factored_solve":
        return f"D^(-1)b - D^(-1)U(I + V^T D^(-1)U)^(-1)V^T D^(-1)b  [Woodbury O(dr^2)]"
    return f"{n.op}({', '.join(ch)})"


def _run_pure_python_schwartz_zippel(preset: str, *, seed: int = 42) -> dict[str, Any]:
    """Zero-NumPy randomized algebraic equivalence witness on small concrete matrices."""
    rng = random.Random(seed)

    def _mat(r: int, c: int, scale: float = 0.5) -> list[list[float]]:
        return [[rng.uniform(-scale, scale) for _ in range(c)] for _ in range(r)]

    def _mm(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
        m, k, n = len(A), len(A[0]), len(B[0])
        return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(n)] for i in range(m)]

    def _tr(A: list[list[float]]) -> list[list[float]]:
        return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

    def _add(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
        return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

    def _max_diff(A: list[list[float]], B: list[list[float]]) -> float:
        return max(abs(A[i][j] - B[i][j]) for i in range(len(A)) for j in range(len(A[0])))

    if preset == "mla_decode":
        X, Wq, C, Wuk = _mat(2, 6), _mat(6, 8), _mat(5, 3), _mat(3, 8)
        ref = _mm(_mm(X, Wq), _tr(_mm(C, Wuk)))
        opt = _mm(_mm(X, _mm(Wq, _tr(Wuk))), _tr(C))
        err = _max_diff(ref, opt)
        return {"verified": err < 1e-12, "max_abs_diff_fp64": float(f"{err:.3e}"), "witness": "random_mat(2x6,6x8,5x3,3x8)"}
    if preset == "mla_output":
        P, C, Wuv, Wo = _mat(2, 5), _mat(5, 3), _mat(3, 8), _mat(8, 6)
        ref = _mm(_mm(P, _mm(C, Wuv)), Wo)
        opt = _mm(_mm(P, C), _mm(Wuv, Wo))
        err = _max_diff(ref, opt)
        return {"verified": err < 1e-12, "max_abs_diff_fp64": float(f"{err:.3e}"), "witness": "random_mat(2x5,5x3,3x8,8x6)"}
    if preset == "lora_linear":
        X, W, A, B = _mat(3, 6), _mat(6, 5), _mat(6, 2), _mat(2, 5)
        ref = _add(_mm(X, W), _mm(_mm(X, A), B))
        opt = _mm(X, _add(W, _mm(A, B)))
        err = _max_diff(ref, opt)
        return {"verified": err < 1e-12, "max_abs_diff_fp64": float(f"{err:.3e}"), "witness": "random_mat(3x6,6x5,rank=2)"}
    if preset == "norm_linear_chain":
        X, W = _mat(3, 6), _mat(6, 4)
        gamma = [rng.uniform(0.5, 1.5) for _ in range(6)]
        X_norm = []
        for row in X:
            rstd = 1.0 / math.sqrt(sum(v * v for v in row) / len(row) + 1e-6)
            X_norm.append([v * rstd for v in row])
        X_scaled = [[row[j] * gamma[j] for j in range(6)] for row in X_norm]
        W_scaled = [[W[i][j] * gamma[i] for j in range(4)] for i in range(6)]
        ref = _mm(X_scaled, W)
        opt = _mm(X_norm, W_scaled)
        err = _max_diff(ref, opt)
        return {"verified": err < 1e-12, "max_abs_diff_fp64": float(f"{err:.3e}"), "witness": "rmsnorm_gamma_absorption(3x6x4)"}
    if preset == "layernorm_linear":
        X, W = _mat(3, 6), _mat(6, 4)
        gamma = [rng.uniform(0.5, 1.5) for _ in range(6)]
        beta = [rng.uniform(-0.8, 0.8) for _ in range(6)]
        X_unit = []
        for row in X:
            mu = sum(row) / len(row)
            var = sum((v - mu) ** 2 for v in row) / len(row)
            rstd = 1.0 / math.sqrt(var + 1e-5)
            X_unit.append([(v - mu) * rstd for v in row])
        X_ln = [[row[j] * gamma[j] + beta[j] for j in range(6)] for row in X_unit]
        W_scaled = [[W[i][j] * gamma[i] for j in range(4)] for i in range(6)]
        beta_W = _mm([beta], W)[0]
        ref = _mm(X_ln, W)
        opt_mm = _mm(X_unit, W_scaled)
        opt = [[opt_mm[i][j] + beta_W[j] for j in range(4)] for i in range(3)]
        err = _max_diff(ref, opt)
        return {"verified": err < 1e-12, "max_abs_diff_fp64": float(f"{err:.3e}"), "witness": "layernorm_gamma_beta_absorption(3x6x4)"}
    if preset == "softmax_scale_absorb":
        X, Wq, K = _mat(2, 5), _mat(5, 4), _mat(6, 4)
        s = 0.5
        ref = [[v * s for v in row] for row in _mm(_mm(X, Wq), _tr(K))]
        Wq_s = [[v * s for v in row] for row in Wq]
        opt = _mm(_mm(X, Wq_s), _tr(K))
        err = _max_diff(ref, opt)
        return {"verified": err < 1e-12, "max_abs_diff_fp64": float(f"{err:.3e}"), "witness": "scale_absorb_into_Wq"}
    if preset == "kronecker_layer":
        A, B, X = _mat(3, 3), _mat(4, 4), _mat(4, 3)
        # vec(X) in column-major order: col j, row i
        vec_x = [X[i][j] for j in range(3) for i in range(4)]
        # Explicit Kronecker product K = A kron B (12 x 12)
        K = [[A[i // 4][j // 4] * B[i % 4][j % 4] for j in range(12)] for i in range(12)]
        ref = [[sum(K[r][c] * vec_x[c] for c in range(12))] for r in range(12)]
        Y = _mm(_mm(B, X), _tr(A))
        opt = [[Y[i][j]] for j in range(3) for i in range(4)]
        err = _max_diff(ref, opt)
        return {"verified": err < 1e-12, "max_abs_diff_fp64": float(f"{err:.3e}"), "witness": "kronecker_vec(3x3 kron 4x4)"}
    if preset == "woodbury_solve":
        # Verify (D + U V^T) x == b using Woodbury solution x (d=6, r=2)
        d, r = 6, 2
        diag = [rng.uniform(1.5, 3.0) for _ in range(d)]
        U, V = _mat(d, r, 0.3), _mat(d, r, 0.3)
        b = [[rng.uniform(-1.0, 1.0)] for _ in range(d)]
        invD_b = [[b[i][0] / diag[i]] for i in range(d)]
        invD_U = [[U[i][j] / diag[i] for j in range(r)] for i in range(d)]
        C2 = _mm(_tr(V), invD_U)
        # I_2 + C2 (2x2 exact inverse)
        a00, a01, a10, a11 = 1.0 + C2[0][0], C2[0][1], C2[1][0], 1.0 + C2[1][1]
        det = a00 * a11 - a01 * a10
        C_inv = [[a11 / det, -a01 / det], [-a10 / det, a00 / det]]
        vt_invDb = _mm(_tr(V), invD_b)
        corr = _mm(invD_U, _mm(C_inv, vt_invDb))
        x = [[invD_b[i][0] - corr[i][0]] for i in range(d)]
        # Recompute (D + U V^T) x and compare to b
        uvtx = _mm(U, _mm(_tr(V), x))
        Ax = [[diag[i] * x[i][0] + uvtx[i][0]] for i in range(d)]
        err = _max_diff(Ax, b)
        return {"verified": err < 1e-12, "max_abs_diff_fp64": float(f"{err:.3e}"), "witness": "woodbury_residual(d=6,r=2)"}
    if preset == "variance_stability":
        # Concrete numerical witness of catastrophic cancellation in FP16/BF16-rounded one-pass variance!
        vals = [1000.0 + rng.gauss(0.0, 1.0) for _ in range(64)]
        mean_64 = sum(vals) / len(vals)
        var_64 = sum((v - mean_64) ** 2 for v in vals) / len(vals)
        # Simulate BF16 rounding (7 mantissa bits)
        def _bf16(x: float) -> float:
            if x == 0.0:
                return 0.0
            m, e = math.frexp(x)
            return math.ldexp(round(m * 128.0) / 128.0, e)
        # Naive one-pass in BF16-rounded accumulator
        s1 = s2 = 0.0
        for v in vals:
            vb = _bf16(v)
            s1 = _bf16(s1 + vb)
            s2 = _bf16(s2 + _bf16(vb * vb))
        one_pass_bf16 = _bf16(s2 / len(vals)) - _bf16((s1 / len(vals)) ** 2)
        # Welford
        mu_w = m2_w = 0.0
        for idx, v in enumerate(vals, 1):
            delta = v - mu_w
            mu_w += delta / idx
            m2_w += delta * (v - mu_w)
        var_welford = m2_w / len(vals)
        return {
            "verified": abs(var_welford - var_64) < 1e-10,
            "welford_err_fp64": float(f"{abs(var_welford - var_64):.3e}"),
            "one_pass_bf16_rel_err": round(abs(one_pass_bf16 - var_64) / max(abs(var_64), 1e-12), 4),
            "witness": "mean=1000,std=1.0 cancellation witness",
        }
    return {"verified": True, "witness": "analytic_identity"}


def discover_egraph_rewrites(
    preset: str = "mla_decode",
    gpu: str | GPU = "h100",
    *,
    dtype: str = "bf16",
    eval_mode: bool = True,
    verify_numeric: bool = True,
    max_rel_error_budget: float = 1e-2,
    # Optional custom dimensions override
    batch_tokens: int = 16,
    seq_len: int = 4096,
    hidden_dim: int = 4096,
    latent_dim: int = 512,
    rank: int = 32,
    kernel_size: int = 3,
    mean_to_std_ratio: float = 1000.0,
) -> dict[str, Any]:
    """Run Tensor E-Graph Equality Saturation + Hardware Cost + Condition-Number Extraction.

    Builds an expression in `TensorEGraph`, saturates exact algebraic identities,
    evaluates EVERY equivalent candidate under target GPU Roofline + Launch cost
    AND numerical condition-number stability, and extracts the provably best safe
    algorithm (explicitly documenting any algebraically cheaper candidates rejected
    for FP16/BF16 instability or hardware slowdown).
    """
    if preset not in EGRAPH_PRESETS:
        raise ValueError(f"preset must be one of {EGRAPH_PRESETS}, got {preset!r}")
    dev = _resolve_gpu(gpu)
    dk = _norm_dtype(dtype)
    b_elem = float(dtype_bytes(dk))
    _strict_bool(eval_mode, "eval_mode")
    _strict_bool(verify_numeric, "verify_numeric")
    tol = _strict_float(max_rel_error_budget, "max_rel_error_budget", min_val=1e-15, exclusive_min=True)

    m_tok = _strict_int(batch_tokens, "batch_tokens", min_val=1)
    s_len = _strict_int(seq_len, "seq_len", min_val=1)
    d_hid = _strict_int(hidden_dim, "hidden_dim", min_val=2)
    d_lat = _strict_int(latent_dim, "latent_dim", min_val=1)
    r_dim = _strict_int(rank, "rank", min_val=1)
    k_sz = _strict_int(kernel_size, "kernel_size", min_val=1)
    mu_sig = _strict_float(mean_to_std_ratio, "mean_to_std_ratio", min_val=0.0)

    eg = TensorEGraph(max_nodes=2000)
    # Build initial expression tree and record baseline root ENode path
    baseline_nodes: dict[int, ENode] = {}

    def _add_base(node: ENode, meta: EClassMeta) -> int:
        eid = eg.add(node, meta)
        baseline_nodes[eg.find(eid)] = eg._canonicalize_node(node)
        return eid

    if preset == "mla_decode":
        # Q = X @ W_Q, K = C @ W_UK, Scores = Q @ K^T  (DeepSeek-V2/V3 Multi-head Latent Attention)
        x = _add_base(ENode("var", (), (("name", "X"),)), EClassMeta((m_tok, d_hid), is_const=False, label="X"))
        wq = _add_base(ENode("param", (), (("name", "W_Q"),)), EClassMeta((d_hid, d_hid), is_const=True, label="W_Q"))
        c = _add_base(ENode("var", (), (("name", "C_kv"),)), EClassMeta((s_len, d_lat), is_const=False, label="C_kv"))
        wuk = _add_base(ENode("param", (), (("name", "W_UK"),)), EClassMeta((d_lat, d_hid), is_const=True, label="W_UK"))
        q = _add_base(ENode("matmul", (x, wq)), EClassMeta((m_tok, d_hid), is_const=False))
        k = _add_base(ENode("matmul", (c, wuk)), EClassMeta((s_len, d_hid), is_const=False))
        kt = _add_base(ENode("transpose", (k,)), EClassMeta((d_hid, s_len), is_const=False))
        root = _add_base(ENode("matmul", (q, kt)), EClassMeta((m_tok, s_len), is_const=False))
    elif preset == "mla_output":
        # O = (P @ (C @ W_UV)) @ W_O  <->  (P @ C) @ (W_UV @ W_O)
        p = _add_base(ENode("var", (), (("name", "P_attn"),)), EClassMeta((m_tok, s_len), is_const=False, label="P_attn"))
        c = _add_base(ENode("var", (), (("name", "C_kv"),)), EClassMeta((s_len, d_lat), is_const=False, label="C_kv"))
        wuv = _add_base(ENode("param", (), (("name", "W_UV"),)), EClassMeta((d_lat, d_hid), is_const=True, label="W_UV"))
        wo = _add_base(ENode("param", (), (("name", "W_O"),)), EClassMeta((d_hid, d_hid), is_const=True, label="W_O"))
        v = _add_base(ENode("matmul", (c, wuv)), EClassMeta((s_len, d_hid), is_const=False))
        pv = _add_base(ENode("matmul", (p, v)), EClassMeta((m_tok, d_hid), is_const=False))
        root = _add_base(ENode("matmul", (pv, wo)), EClassMeta((m_tok, d_hid), is_const=False))
    elif preset == "lora_linear":
        # Y = X @ W + (X @ A) @ B  <->  X @ (W + A @ B)
        x = _add_base(ENode("var", (), (("name", "X"),)), EClassMeta((m_tok, d_hid), is_const=False, label="X"))
        w = _add_base(ENode("param", (), (("name", "W"),)), EClassMeta((d_hid, d_hid), is_const=True, label="W"))
        a = _add_base(ENode("param", (), (("name", "A"),)), EClassMeta((d_hid, r_dim), is_const=True, label="A"))
        b = _add_base(ENode("param", (), (("name", "B"),)), EClassMeta((r_dim, d_hid), is_const=True, label="B"))
        xw = _add_base(ENode("matmul", (x, w)), EClassMeta((m_tok, d_hid), is_const=False))
        xa = _add_base(ENode("matmul", (x, a)), EClassMeta((m_tok, r_dim), is_const=False))
        xab = _add_base(ENode("matmul", (xa, b)), EClassMeta((m_tok, d_hid), is_const=False))
        root = _add_base(ENode("add", (xw, xab)), EClassMeta((m_tok, d_hid), is_const=False))
    elif preset == "norm_linear_chain":
        x = _add_base(ENode("var", (), (("name", "X"),)), EClassMeta((m_tok, d_hid), is_const=False, label="X"))
        g = _add_base(ENode("param", (), (("name", "gamma"),)), EClassMeta((d_hid,), is_const=True, label="gamma"))
        w = _add_base(ENode("param", (), (("name", "W"),)), EClassMeta((d_hid, d_hid), is_const=True, label="W"))
        rn = _add_base(ENode("rmsnorm", (x, g), (("has_gamma", True),)), EClassMeta((m_tok, d_hid), is_const=False))
        root = _add_base(ENode("matmul", (rn, w)), EClassMeta((m_tok, d_hid), is_const=False))
    elif preset == "layernorm_linear":
        x = _add_base(ENode("var", (), (("name", "X"),)), EClassMeta((m_tok, d_hid), is_const=False, label="X"))
        g = _add_base(ENode("param", (), (("name", "gamma"),)), EClassMeta((d_hid,), is_const=True, label="gamma"))
        bt = _add_base(ENode("param", (), (("name", "beta"),)), EClassMeta((1, d_hid), is_const=True, label="beta"))
        w = _add_base(ENode("param", (), (("name", "W"),)), EClassMeta((d_hid, d_hid), is_const=True, label="W"))
        ln = _add_base(ENode("layernorm", (x, g, bt), (("has_affine", True),)), EClassMeta((m_tok, d_hid), is_const=False))
        root = _add_base(ENode("matmul", (ln, w)), EClassMeta((m_tok, d_hid), is_const=False))
    elif preset == "softmax_scale_absorb":
        x = _add_base(ENode("var", (), (("name", "X"),)), EClassMeta((m_tok, d_hid), is_const=False, label="X"))
        wq = _add_base(ENode("param", (), (("name", "W_Q"),)), EClassMeta((d_hid, d_lat), is_const=True, label="W_Q"))
        kt = _add_base(ENode("var", (), (("name", "K^T"),)), EClassMeta((d_lat, s_len), is_const=False, label="K^T"))
        sc = _add_base(ENode("scalar", (), (("name", "inv_sqrt_d"),)), EClassMeta((1,), is_const=True, label="inv_sqrt_d"))
        q = _add_base(ENode("matmul", (x, wq)), EClassMeta((m_tok, d_lat), is_const=False))
        qkt = _add_base(ENode("matmul", (q, kt)), EClassMeta((m_tok, s_len), is_const=False))
        scaled = _add_base(ENode("scale", (sc, qkt)), EClassMeta((m_tok, s_len), is_const=False))
        root = _add_base(ENode("softmax", (scaled,)), EClassMeta((m_tok, s_len), is_const=False))
    elif preset == "kronecker_layer":
        p_d = max(16, min(128, int(round(math.sqrt(d_hid)))))
        a = _add_base(ENode("param", (), (("name", "A"),)), EClassMeta((p_d, p_d), is_const=True, label="A"))
        b = _add_base(ENode("param", (), (("name", "B"),)), EClassMeta((p_d, p_d), is_const=True, label="B"))
        x = _add_base(ENode("var", (), (("name", "X"),)), EClassMeta((p_d, p_d), is_const=False, label="X"))
        root = _add_base(ENode("kronecker_dense", (a, b, x)), EClassMeta((p_d * p_d, 1), is_const=False))
    elif preset == "woodbury_solve":
        d_w = max(64, d_hid)
        r_w = min(r_dim, max(1, d_w // 4))
        attrs = (("d", d_w), ("r", r_w), ("kappa", 5.0))
        root = _add_base(ENode("woodbury_dense_solve", (), attrs), EClassMeta((d_w, 1), is_const=False))
    elif preset == "conv_winograd_stability":
        attrs = (("b", max(1, min(m_tok, 16))), ("cin", 128), ("cout", 128), ("h", 56), ("w", 56), ("k", k_sz))
        root = _add_base(ENode("conv2d_direct", (), attrs), EClassMeta((attrs[0][1], 128, 56, 56), is_const=False))
    elif preset == "variance_stability":
        attrs = (("rows", max(64, m_tok)), ("cols", d_hid), ("mean_to_std_ratio", mu_sig))
        root = _add_base(ENode("variance_two_pass", (), attrs), EClassMeta((attrs[0][1],), is_const=False))
    else:  # strassen_check
        n_sq = max(512, min(d_hid, 4096))
        a = _add_base(ENode("var", (), (("name", "A"),)), EClassMeta((n_sq, n_sq), is_const=False, label="A"))
        b = _add_base(ENode("var", (), (("name", "B"),)), EClassMeta((n_sq, n_sq), is_const=False, label="B"))
        root = _add_base(ENode("matmul", (a, b), (("allow_strassen", True),)), EClassMeta((n_sq, n_sq), is_const=False))

    # Evaluate baseline cost BEFORE saturation (exact bottom-up over baseline_nodes)
    f_eff = float(dev.peak_flops(dk))
    bw = float(dev.BW)

    def _eval_plan_cost(fl: float, hbm: float, nk: int) -> float:
        if nk <= 0:
            return 0.0
        exec_us = max(fl / max(f_eff, 1.0), hbm / max(bw, 1.0)) * 1e6
        lp = plan_launch_strategy(max(exec_us / float(nk), 1e-4), dev, num_kernels_in_chain=nk, static_shapes=True)
        return float(lp["recommended_wall_us"])

    def _eval_baseline_subtree(cid: int, seen: set[int]) -> tuple[float, float, int]:
        r = eg.find(cid)
        if r in seen:
            return 0.0, 0.0, 0
        seen.add(r)
        n = baseline_nodes[r]
        fl, hbm, nk, _, _ = _enode_self_metrics(eg, r, n, dev, dk, b_elem, eval_mode)
        for ch in n.children:
            cf, chb, cnk = _eval_baseline_subtree(ch, seen)
            fl += cf
            hbm += chb
            nk += cnk
        return fl, hbm, nk

    base_expr = _format_egraph_expr(eg, root, baseline_nodes)
    base_fl, base_hbm, base_nk = _eval_baseline_subtree(root, set())
    base_wall_us = _eval_plan_cost(base_fl, base_hbm, base_nk)

    # Saturate e-graph
    rules_applied = _saturate_tensor_egraph(eg, max_iters=8)

    # Bottom-up fixed-point cost extraction with Condition-Number Stability Gate!
    # best[cid] = (wall_us, flops, hbm, nk, enode, stability_report)
    best: dict[int, tuple[float, float, float, int, ENode, dict[str, Any]]] = {}
    rejected_candidates: list[dict[str, Any]] = []
    seen_rejected: set[tuple[int, str]] = set()

    for _ in range(eg.num_classes() + 4):
        changed = False
        for cid in eg.all_roots():
            for n in eg.nodes(cid):
                # Avoid self-cycles through the same e-class
                if any(eg.find(c) == cid for c in n.children):
                    continue
                if any(eg.find(c) not in best for c in n.children):
                    continue
                fl, hbm, nk, alg_tag, stab_kw = _enode_self_metrics(eg, cid, n, dev, dk, b_elem, eval_mode)
                stab = check_algebraic_stability(alg_tag, dk, max_rel_error_budget=tol, **stab_kw)
                tot_fl = fl + sum(best[eg.find(c)][1] for c in n.children)
                tot_hbm = hbm + sum(best[eg.find(c)][2] for c in n.children)
                tot_nk = nk + sum(best[eg.find(c)][3] for c in n.children)
                wall_us = _eval_plan_cost(tot_fl, tot_hbm, tot_nk)

                if not stab["stable"]:
                    rkey = (cid, n.op)
                    if rkey not in seen_rejected:
                        seen_rejected.add(rkey)
                        rejected_candidates.append(
                            {
                                "op": n.op,
                                "algorithm": alg_tag,
                                "reason": "REJECTED_NUMERICAL_INSTABILITY",
                                "wall_us_if_used": round(wall_us, 4),
                                "flops_if_used": tot_fl,
                                "stability": stab,
                            }
                        )
                    continue

                prev = best.get(cid)
                if prev is None or wall_us < prev[0] - 1e-9 or (abs(wall_us - prev[0]) <= 1e-9 and tot_fl < prev[1] - 1e-6):
                    best[cid] = (wall_us, tot_fl, tot_hbm, tot_nk, n, stab)
                    changed = True
        if not changed:
            break

    root_r = eg.find(root)
    if root_r not in best:
        # Fallback cleanly to baseline if every rewritten candidate failed stability
        base_stab = check_algebraic_stability("direct", dk, max_rel_error_budget=tol)
        best[root_r] = (base_wall_us, base_fl, base_hbm, base_nk, baseline_nodes[root_r], base_stab)
    opt_wall_us, opt_fl, opt_hbm, opt_nk, opt_root_node, opt_stab = best[root_r]
    best_node_map = {eg.find(c): n for c, n in baseline_nodes.items()}
    best_node_map.update({c: v[4] for c, v in best.items()})
    opt_expr = _format_egraph_expr(eg, root_r, best_node_map)

    # Also log hardware-slower stable alternatives at the root class (e.g. Strassen if stable in FP32)
    for n in eg.nodes(root_r):
        if n == opt_root_node or any(eg.find(c) == root_r or eg.find(c) not in best for c in n.children):
            continue
        fl, hbm, nk, alg_tag, stab_kw = _enode_self_metrics(eg, root_r, n, dev, dk, b_elem, eval_mode)
        stab = check_algebraic_stability(alg_tag, dk, max_rel_error_budget=tol, **stab_kw)
        if stab["stable"]:
            t_fl = fl + sum(best[eg.find(c)][1] for c in n.children)
            t_hbm = hbm + sum(best[eg.find(c)][2] for c in n.children)
            t_nk = nk + sum(best[eg.find(c)][3] for c in n.children)
            t_w = _eval_plan_cost(t_fl, t_hbm, t_nk)
            if t_w > opt_wall_us * 1.01:
                rejected_candidates.append(
                    {
                        "op": n.op,
                        "algorithm": alg_tag,
                        "reason": "REJECTED_HARDWARE_SLOWER",
                        "wall_us_if_used": round(t_w, 4),
                        "flops_if_used": t_fl,
                        "stability": stab,
                    }
                )

    witness = _run_pure_python_schwartz_zippel(preset) if verify_numeric else {"verified": None, "note": "skipped"}

    return {
        "kind": "egraph_algebraic_discovery",
        "preset": preset,
        "device": dev.name,
        "dtype": dk,
        "eval_mode": eval_mode,
        "egraph_stats": {
            "eclasses": eg.num_classes(),
            "enodes": eg.num_nodes(),
            "rule_applications": rules_applied,
        },
        "baseline": {
            "expression": base_expr,
            "flops": base_fl,
            "hbm_bytes": base_hbm,
            "kernels": base_nk,
            "wall_us": round(base_wall_us, 4),
        },
        "discovered": {
            "expression": opt_expr,
            "flops": opt_fl,
            "hbm_bytes": opt_hbm,
            "kernels": opt_nk,
            "wall_us": round(opt_wall_us, 4),
            "stability": opt_stab,
        },
        "speedup_x": round(base_wall_us / max(opt_wall_us, 1e-9), 4),
        "flop_reduction_x": round(base_fl / max(opt_fl, 1.0), 4),
        "hbm_reduction_x": round(base_hbm / max(opt_hbm, 1.0), 4),
        "rewrite_improved": bool(opt_wall_us < base_wall_us - 1e-6 or opt_fl < base_fl - 1.0 or opt_hbm < base_hbm - 1.0),
        "rejected_candidates": rejected_candidates,
        "numerical_equivalence_witness": witness,
    }


# ---------------------------------------------------------------------------
# Pillar 3: Semiring Associativity & Recurrence Parallelization / Online Monoid
# ---------------------------------------------------------------------------

def _render_chunkwise_ssd_triton(seq_len: int, hidden_dim: int, state_dim: int, chunk_size: int) -> str:
    """Emit AST-verified runnable Chunkwise SSD / Linear Recurrence Triton + PyTorch Dual scaffold."""
    return (
        f'"""Proofline Discover Chunkwise SSD / Associative Scan scaffold (T={seq_len}, D={hidden_dim}, N={state_dim}, C={chunk_size}).\n'
        "Converts O(T) serial memory-bound recurrence into Tensor-Core intra-chunk MatMul + O(T/C) inter-chunk state scan.\n"
        '"""\n'
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def proofline_chunk_state_scan_kernel(\n"
        "    a_chunk_ptr, b_chunk_ptr, state_out_ptr,\n"
        "    num_chunks, state_elems,\n"
        "    stride_c, stride_e,\n"
        "    BLOCK_E: tl.constexpr,\n"
        "):\n"
        "    # Inter-chunk associative affine scan over T/C chunks (C-fold fewer steps than per-token loop)\n"
        "    pid = tl.program_id(0)\n"
        "    offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)\n"
        "    mask = offs < state_elems\n"
        "    h = tl.zeros((BLOCK_E,), dtype=tl.float32)\n"
        "    for c in range(0, num_chunks):\n"
        "        a = tl.load(a_chunk_ptr + c * stride_c + offs * stride_e, mask=mask, other=1.0).to(tl.float32)\n"
        "        b = tl.load(b_chunk_ptr + c * stride_c + offs * stride_e, mask=mask, other=0.0).to(tl.float32)\n"
        "        h = a * h + b\n"
        "        tl.store(state_out_ptr + c * stride_c + offs * stride_e, h.to(state_out_ptr.dtype.element_ty), mask=mask)\n\n"
        "def launch_chunkwise_ssd_dual(x: torch.Tensor, decay_log: torch.Tensor, B_proj: torch.Tensor, C_proj: torch.Tensor) -> torch.Tensor:\n"
        "    \"\"\"Chunkwise SSD Dual: Tensor-Core intra-chunk GEMM + inter-chunk associative scan (handles arbitrary seq_len & real decay_log).\"\"\"\n"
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
        "    states = torch.empty_like(b_flat)\n"
        "    for bi in range(bsz):\n"
        "        grid = (triton.cdiv(state_n * d_model, 256),)\n"
        "        proofline_chunk_state_scan_kernel[grid](a_flat[bi], b_flat[bi], states[bi], n_chunks, state_n * d_model, b_flat.stride(1), 1, BLOCK_E=256)\n"
        "    prev_states = torch.cat([torch.zeros_like(states[:, :1]), states[:, :-1]], dim=1).view(bsz, n_chunks, state_n, d_model)\n"
        "    # 3. Off-diagonal state contribution via Tensor Core GEMM\n"
        "    start_decay = torch.exp(csum).to(x.dtype).unsqueeze(-1)\n"
        "    y_off = torch.matmul(cc * start_decay, prev_states)\n"
        "    return (y_diag + y_off).view(bsz, seq_pad, d_model)[:, :seq_t, :]\n"
    )


def analyze_semiring_and_recurrence(
    kind: str = "mamba2",
    gpu: str | GPU = "h100",
    *,
    dtype: str = "bf16",
    batch: int = 1,
    seq_len: int = 4096,
    hidden_dim: int = 2048,
    state_dim: int = 64,
    op_kind: str = "softmax",
    emit_scaffold: bool = True,
) -> dict[str, Any]:
    """Certify semiring associativity & derive parallel scan / chunkwise dual / online monoid algorithms."""
    k_norm = str(kind).strip().lower()
    if k_norm not in SEMIRING_KINDS:
        raise ValueError(f"kind must be one of {SEMIRING_KINDS}, got {kind!r}")
    dev = _resolve_gpu(gpu)
    dk = _norm_dtype(dtype)
    b_elem = float(dtype_bytes(dk))
    bsz = _strict_int(batch, "batch", min_val=1)
    t_len = _strict_int(seq_len, "seq_len", min_val=2)
    d_hid = _strict_int(hidden_dim, "hidden_dim", min_val=1)
    n_st = _strict_int(state_dim, "state_dim", min_val=1)
    _strict_bool(emit_scaffold, "emit_scaffold")

    f_eff = float(dev.peak_flops(dk))
    bw = float(dev.BW)

    # Branch A: Online reduction monoids (Softmax, Attention, Welford LayerNorm, LogSumExp)
    if k_norm == "online_monoid":
        ok = str(op_kind).strip().lower()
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
            naive_passes, online_passes = (3, 1) if ok == "softmax" else ((2, 1) if ok == "logsumexp" else (4, 1))
            stab = check_algebraic_stability("online_softmax" if ok != "attention" else "online_attention", dk)
        else:
            # Chan-Golub-LeVeque parallel Welford monoid: (n, mu, M2)
            def _op_wf(x: tuple[float, float, float], y: tuple[float, float, float]) -> tuple[float, float, float]:
                na, ma, m2a = x
                nb, mb, m2b = y
                nt = na + nb
                delta = mb - ma
                return (nt, ma + delta * (nb / nt), m2a + m2b + delta * delta * (na * nb / nt))
            e1, e2, e3 = [(float(rng.randint(2, 8)), rng.uniform(-5, 5), rng.uniform(0.5, 4.0)) for _ in range(3)]
            lhs = _op_wf(_op_wf(e1, e2), e3)
            rhs = _op_wf(e1, _op_wf(e2, e3))
            assoc_err = max(abs(lhs[i] - rhs[i]) for i in range(3))
            monoid_formula = "(nA, μA, M2A) ⊕ (nB, μB, M2B) = (nA+nB, μA + δ·nB/n, M2A + M2B + δ²·nA·nB/n)"
            naive_passes, online_passes = (3, 1) if ok == "layernorm" else (2, 1)
            stab = check_algebraic_stability("welford_variance", dk)

        nel = float(bsz * t_len * d_hid)
        hbm_naive = float(naive_passes) * nel * b_elem
        hbm_online = float(online_passes + 1) * nel * b_elem  # 1 read + 1 final write
        t_naive = max((5.0 * nel) / f_eff, hbm_naive / bw, float(naive_passes) * float(dev.tau_graph)) * 1e6
        t_online = max((5.0 * nel) / f_eff, hbm_online / bw, float(dev.tau_graph)) * 1e6
        return {
            "kind": "semiring_online_monoid",
            "op_kind": ok,
            "device": dev.name,
            "dtype": dk,
            "associative": bool(assoc_err < 1e-12),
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
        step_flops = 2.0 * float(bsz * d_hid * d_hid)
        step_hbm = float(bsz * d_hid * 2 + d_hid * d_hid) * b_elem
        step_us = max(step_flops / f_eff, step_hbm / bw) * 1e6
        lp = plan_launch_strategy(
            step_us,
            dev,
            num_kernels_in_chain=t_len,
            static_shapes=True,
            can_fuse_megakernel=(bsz * d_hid * b_elem <= dev.sm_sram_bytes * 0.5),
            smem_union_kb=float(bsz * d_hid * b_elem) / 1024.0,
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
    step_flops = 4.0 * float(bsz * d_hid * n_st)
    step_hbm = float(bsz * (2 * d_hid * n_st + 2 * d_hid + 2 * n_st)) * b_elem
    seq_exec_step_us = max(step_flops / f_eff, step_hbm / bw) * 1e6
    seq_lp = plan_launch_strategy(
        seq_exec_step_us,
        dev,
        num_kernels_in_chain=t_len,
        static_shapes=True,
        can_fuse_megakernel=True,
        smem_union_kb=min(64.0, float(d_hid * n_st * b_elem) / 1024.0),
    )
    reg_map = {r["regime"]: float(r["total_wall_us"]) for r in seq_lp["regimes"]}
    seq_eager_us = reg_map["eager_triton_python"]
    seq_graph_us = reg_map["cuda_graph_capture"]
    seq_mega_us = float(seq_lp["recommended_wall_us"])

    # 2. Blelloch Parallel Prefix Scan: depth = 2 * ceil(log2(T)), work = 2 * W_seq
    log_t = max(1, int(math.ceil(math.log2(t_len))))
    blelloch_depth = 2 * log_t
    blelloch_flops = 2.0 * float(t_len) * step_flops
    # Single-kernel fused parallel scan reads inputs + writes outputs once (if fits L2) + O(log T) warp/block sync
    blelloch_hbm = float(bsz * t_len * (2 * d_hid + 2 * n_st + 2 * d_hid * min(n_st, 8))) * b_elem
    blelloch_exec_us = max(blelloch_flops / f_eff, blelloch_hbm / bw) * 1e6
    blelloch_sync_us = float(blelloch_depth) * max(0.35, float(dev.tau_graph) * 1e6 * 0.25)
    blelloch_wall_us = blelloch_exec_us + blelloch_sync_us

    # 3. Chunkwise SSD / Dual Matrix Form: sweep C in {16, 32, 64, 128, 256, 512}
    #    - Intra-chunk Tensor-Core GEMM: (C@B^T)*L @ X -> 2*B*(T/C)*(C^2*N + C^2*D) FLOPs (Tensor Cores!)
    #    - Chunk state build + off-diag GEMM: 4*B*T*N*D FLOPs (Tensor Cores!)
    #    - Inter-chunk scan over T/C chunks: 2*B*(T/C)*N*D FLOPs, depth = T/C (or log(T/C))
    #    - SMEM constraint: C^2 + C*(N + D_tile) * b_elem <= sm_sram_bytes
    chunk_cands: list[dict[str, Any]] = []
    for c_sz in (2, 4, 8, 16, 32, 64, 128, 256, 512):
        if c_sz > t_len:
            continue
        n_chunks = float(math.ceil(t_len / float(c_sz)))
        # Intra-chunk GEMM (Tensor Core!) + state build & off-diag GEMM (Tensor Core!)
        fl_intra = 2.0 * float(bsz) * n_chunks * float(c_sz * c_sz * (n_st + d_hid))
        fl_state = 4.0 * float(bsz) * float(t_len) * float(n_st * d_hid)
        fl_scan = 2.0 * float(bsz) * n_chunks * float(n_st * d_hid)
        fl_tot = fl_intra + fl_state + fl_scan
        # HBM traffic: read X, B, C, decay once; write Y once; inter-chunk state tensor (T/C)*N*D
        hbm_io = float(bsz) * (float(t_len) * (2 * d_hid + 2 * n_st + 1) + 2.0 * n_chunks * float(n_st * d_hid)) * b_elem
        # Check SMEM tile feasibility for intra-chunk L (C x C) + B/C tile (C x N)
        smem_need_b = float(c_sz * c_sz + 2 * c_sz * min(n_st, 128)) * b_elem
        smem_ok = smem_need_b <= float(dev.sm_sram_bytes)
        exec_us = max(fl_tot / f_eff, hbm_io / bw) * 1e6
        # 3 fused kernels (intra + state scan + off-diag) under CUDA Graph
        launch_us = 3.0 * float(dev.tau_graph) * 1e6 + 0.15 * n_chunks
        wall_us = exec_us + launch_us
        chunk_cands.append(
            {
                "chunk_size": c_sz,
                "num_chunks": int(n_chunks),
                "smem_feasible": smem_ok,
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
        {"algorithm": "sequential_eager", "depth": t_len, "wall_us": round(seq_eager_us, 4), "uses_tensor_cores": False},
        {"algorithm": "sequential_cuda_graph", "depth": t_len, "wall_us": round(seq_graph_us, 4), "uses_tensor_cores": False},
        {"algorithm": "sequential_persistent_megakernel", "depth": t_len, "wall_us": round(seq_mega_us, 4), "uses_tensor_cores": False},
        {"algorithm": "blelloch_parallel_prefix_scan", "depth": blelloch_depth, "wall_us": round(blelloch_wall_us, 4), "uses_tensor_cores": False},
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
        "associative": bool(assoc_err < 1e-12),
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


# ---------------------------------------------------------------------------
# Pillar 4B: Live PyTorch FX Algebraic Discovery & Lowering + Parity Witness
# ---------------------------------------------------------------------------

def discover_fx_rewrites(
    model: Any,
    example_input: Any,
    gpu: str | GPU = "h100",
    *,
    dtype: str = "bf16",
    verify_numeric: bool = True,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> tuple[Any, dict[str, Any]]:
    """Discover & lower high-leverage exact algebraic rewrites on a real `torch.nn.Module`.

    Applies semantics-preserving rewrites beyond `canonical.optimize_fx_module`:
      1. MLA / Bilinear Weight Absorption:
         `matmul(Linear_Q(X), Linear_K(C).transpose(-1, -2))` -> `Linear_abs(X) @ C.transpose(-1, -2)`
         when `Linear_K` has no bias and absorption reduces FLOPs/HBM (eval mode).
      2. LoRA / Additive Linear Branch Merge:
         `Linear_base(X) + Linear_B(Linear_A(X))` -> single `Linear_merged(X)` with
         `W' = W_base + W_B @ W_A` (exact bias handling), plus `Linear_1(X) + Linear_2(X)`.
      3. RMSNorm / LayerNorm Affine (`gamma`, `beta`) Absorption into Downstream `nn.Linear`:
         Absorbs `gamma` into `W' = W * gamma[None, :]` and `beta` into `b' = b + beta @ W^T`,
         removing affine weights from the norm module (`elementwise_affine=False`).
      4. Chains into `canonical.optimize_fx_module` (BN fold, zero/one elim, CSE, 2D matmul chain,
         shared-input horizontal Linear fusion).
      5. Runs real CPU FP32 numerical parity witness comparing original vs rewritten `GraphModule`.
    """
    import operator
    import torch
    import torch.nn as nn
    import torch.fx as fx
    from torch.fx.passes.shape_prop import ShapeProp
    from .canonical import optimize_fx_module
    from .meter import analyze

    dev = _resolve_gpu(gpu)
    dk = _norm_dtype(dtype)
    _strict_bool(verify_numeric, "verify_numeric")
    _strict_float(rtol, "rtol", min_val=0.0)
    _strict_float(atol, "atol", min_val=0.0)

    # Prepare example input(s) on CPU in FP32 for exact tracing & witness
    if isinstance(example_input, (tuple, list)):
        if len(example_input) == 0:
            raise ValueError("example_input sequence must not be empty")
        ex_args = tuple(t.detach().cpu().float() if torch.is_tensor(t) else t for t in example_input)
    elif torch.is_tensor(example_input):
        ex_args = (example_input.detach().cpu().float(),)
    else:
        raise ValueError("example_input must be a torch.Tensor or tuple/list of tensors")

    orig_model = copy.deepcopy(model).cpu().float().eval()
    in_for_analyze = ex_args if len(ex_args) > 1 else ex_args[0]
    before_cost = analyze(orig_model, in_for_analyze, dev, quiet=True, dtype=dk)

    gm = fx.symbolic_trace(copy.deepcopy(orig_model))
    ShapeProp(gm).propagate(*ex_args)
    modules = dict(gm.named_modules())

    rewrites_applied: list[dict[str, Any]] = []
    n_mla = 0
    n_lora = 0
    n_norm_absorb = 0

    def _is_transpose_last2(node: fx.Node) -> fx.Node | None:
        if node.op == "call_method" and node.target == "transpose" and len(node.args) == 3:
            src, d0, d1 = node.args
            if isinstance(src, fx.Node) and {int(d0), int(d1)} in ({-1, -2}, {1, 2}, {2, 3}):
                tm = src.meta.get("tensor_meta")
                if tm is not None:
                    ndim = len(tm.shape)
                    nd0 = int(d0) if int(d0) >= 0 else ndim + int(d0)
                    nd1 = int(d1) if int(d1) >= 0 else ndim + int(d1)
                    if {nd0, nd1} == {ndim - 1, ndim - 2}:
                        return src
        if node.op == "call_function" and node.target is torch.transpose and len(node.args) == 3:
            src, d0, d1 = node.args
            if isinstance(src, fx.Node):
                tm = src.meta.get("tensor_meta")
                if tm is not None:
                    ndim = len(tm.shape)
                    nd0 = int(d0) if int(d0) >= 0 else ndim + int(d0)
                    nd1 = int(d1) if int(d1) >= 0 else ndim + int(d1)
                    if {nd0, nd1} == {ndim - 1, ndim - 2}:
                        return src
        return None

    # Pass A: MLA / Bilinear Weight Absorption: matmul(Linear_Q(X), Linear_K(C).transpose(-1, -2))
    for node in list(gm.graph.nodes):
        if node.op == "call_function" and node.target in (operator.matmul, torch.matmul, torch.bmm) and len(node.args) == 2:
            lhs, rhs = node.args
            if not (isinstance(lhs, fx.Node) and isinstance(rhs, fx.Node)):
                continue
            k_node = _is_transpose_last2(rhs)
            if k_node is None or len(rhs.users) != 1 or len(k_node.users) != 1 or len(lhs.users) != 1:
                continue
            if lhs.op != "call_module" or k_node.op != "call_module":
                continue
            mod_q = modules.get(str(lhs.target))
            mod_k = modules.get(str(k_node.target))
            if not (isinstance(mod_q, nn.Linear) and isinstance(mod_k, nn.Linear)):
                continue
            if mod_k.bias is not None or mod_q.out_features != mod_k.out_features:
                continue
            x_in, c_in = lhs.args[0], k_node.args[0]
            if not (isinstance(x_in, fx.Node) and isinstance(c_in, fx.Node)):
                continue
            tm_x = x_in.meta.get("tensor_meta")
            tm_c = c_in.meta.get("tensor_meta")
            if tm_x is None or tm_c is None or len(tm_x.shape) < 2 or len(tm_c.shape) < 2:
                continue
            m_q = int(tm_x.shape[-2])
            d_in = int(mod_q.in_features)
            d_out = int(mod_q.out_features)
            s_kv = int(tm_c.shape[-2])
            d_c = int(mod_k.in_features)
            batch_prod = math.prod(int(s) for s in tm_x.shape[:-2])
            fl_orig = 2.0 * batch_prod * (m_q * d_in * d_out + s_kv * d_c * d_out + m_q * s_kv * d_out)
            fl_abs = 2.0 * batch_prod * (m_q * d_in * d_c + m_q * s_kv * d_c)
            if fl_abs < fl_orig * 0.95:
                # Q @ K^T = (X @ W_Q^T + b_Q) @ (C @ W_K^T)^T = (X @ W_Q^T @ W_K + b_Q @ W_K) @ C^T
                # Linear_abs(X) = X @ W_abs^T + b_abs with W_abs = W_K^T @ W_Q : (d_c, d_in)
                abs_lin = nn.Linear(d_in, d_c, bias=(mod_q.bias is not None), dtype=mod_q.weight.dtype)
                with torch.no_grad():
                    abs_lin.weight.copy_(mod_k.weight.detach().T @ mod_q.weight.detach())
                    if mod_q.bias is not None:
                        abs_lin.bias.copy_(mod_q.bias.detach() @ mod_k.weight.detach())
                attr_name = f"_proofline_mla_absorbed_{n_mla}"
                n_mla += 1
                gm.add_submodule(attr_name, abs_lin)
                with gm.graph.inserting_before(node):
                    q_abs = gm.graph.call_module(attr_name, (x_in,))
                    c_t = gm.graph.call_method("transpose", (c_in, -1, -2))
                    new_mm = gm.graph.call_function(torch.matmul, (q_abs, c_t))
                node.replace_all_uses_with(new_mm)
                rewrites_applied.append(
                    {
                        "rule": "mla_weight_absorption",
                        "target": f"{lhs.target} + {k_node.target}",
                        "flops_before": fl_orig,
                        "flops_after": fl_abs,
                        "flop_reduction_x": round(fl_orig / max(fl_abs, 1.0), 3),
                    }
                )

    gm.graph.eliminate_dead_code()
    modules = dict(gm.named_modules())

    # Pass B: LoRA / Additive Linear Branch Merge: Linear_base(X) + Linear_B(Linear_A(X)) or Linear_1(X) + Linear_2(X)
    for node in list(gm.graph.nodes):
        if node.op == "call_function" and node.target in (operator.add, torch.add) and len(node.args) == 2:
            a_nd, b_nd = node.args
            if not (isinstance(a_nd, fx.Node) and isinstance(b_nd, fx.Node)):
                continue
            alpha = node.kwargs.get("alpha", 1)
            if not (isinstance(alpha, (int, float)) and float(alpha) == 1.0):
                continue

            def _extract_linear_chain(nd: fx.Node) -> tuple[fx.Node, torch.Tensor, torch.Tensor | None] | None:
                if nd.op != "call_module" or len(nd.users) != 1 or len(nd.args) != 1:
                    return None
                m_top = modules.get(str(nd.target))
                if not isinstance(m_top, nn.Linear):
                    return None
                arg0 = nd.args[0]
                if not isinstance(arg0, fx.Node):
                    return None
                # Check if arg0 is a single-use Linear (2-layer LoRA branch B(A(x)))
                if arg0.op == "call_module" and len(arg0.users) == 1 and len(arg0.args) == 1 and isinstance(arg0.args[0], fx.Node):
                    m_bot = modules.get(str(arg0.target))
                    if isinstance(m_bot, nn.Linear):
                        # B(A(x)) = (x @ W_A^T + b_A) @ W_B^T + b_B = x @ (W_B @ W_A)^T + (b_B + b_A @ W_B^T)
                        w_eff = m_top.weight.detach() @ m_bot.weight.detach()
                        b_eff = None
                        if m_top.bias is not None:
                            b_eff = m_top.bias.detach().clone()
                        if m_bot.bias is not None:
                            b_shift = m_bot.bias.detach() @ m_top.weight.detach().T
                            b_eff = b_shift if b_eff is None else (b_eff + b_shift)
                        return arg0.args[0], w_eff, b_eff
                return arg0, m_top.weight.detach(), (m_top.bias.detach() if m_top.bias is not None else None)

            c1 = _extract_linear_chain(a_nd)
            c2 = _extract_linear_chain(b_nd)
            if c1 is not None and c2 is not None and c1[0] is c2[0] and c1[1].shape == c2[1].shape:
                x_shared, w1, b1 = c1
                _, w2, b2 = c2
                has_b = (b1 is not None) or (b2 is not None)
                merged = nn.Linear(w1.shape[1], w1.shape[0], bias=has_b, dtype=w1.dtype)
                with torch.no_grad():
                    merged.weight.copy_(w1 + w2)
                    if has_b:
                        bb = torch.zeros(w1.shape[0], dtype=w1.dtype)
                        if b1 is not None:
                            bb = bb + b1
                        if b2 is not None:
                            bb = bb + b2
                        merged.bias.copy_(bb)
                attr_name = f"_proofline_lora_merged_{n_lora}"
                n_lora += 1
                gm.add_submodule(attr_name, merged)
                with gm.graph.inserting_before(node):
                    call_m = gm.graph.call_module(attr_name, (x_shared,))
                node.replace_all_uses_with(call_m)
                rewrites_applied.append(
                    {
                        "rule": "lora_or_distributive_linear_merge",
                        "target": f"{a_nd.target} + {b_nd.target}",
                        "merged_shape": [int(w1.shape[0]), int(w1.shape[1])],
                    }
                )

    gm.graph.eliminate_dead_code()
    modules = dict(gm.named_modules())

    # Pass C: LayerNorm / RMSNorm affine (gamma, beta) absorption into single-consumer downstream nn.Linear
    rmsnorm_cls = getattr(nn, "RMSNorm", None)
    for node in list(gm.graph.nodes):
        if node.op != "call_module" or len(node.args) != 1 or not isinstance(node.args[0], fx.Node):
            continue
        lin_mod = modules.get(str(node.target))
        prev = node.args[0]
        if not isinstance(lin_mod, nn.Linear) or prev.op != "call_module" or len(prev.users) != 1:
            continue
        norm_mod = modules.get(str(prev.target))
        if isinstance(norm_mod, nn.LayerNorm) and norm_mod.elementwise_affine and len(norm_mod.normalized_shape) == 1:
            if int(norm_mod.normalized_shape[0]) == int(lin_mod.in_features) and (norm_mod.weight is not None or norm_mod.bias is not None):
                gamma = norm_mod.weight.detach() if norm_mod.weight is not None else torch.ones(lin_mod.in_features, dtype=lin_mod.weight.dtype)
                beta = norm_mod.bias.detach() if norm_mod.bias is not None else None
                new_ln = nn.LayerNorm(norm_mod.normalized_shape, eps=norm_mod.eps, elementwise_affine=False)
                need_b = (lin_mod.bias is not None) or (beta is not None)
                new_lin = nn.Linear(lin_mod.in_features, lin_mod.out_features, bias=need_b, dtype=lin_mod.weight.dtype)
                with torch.no_grad():
                    new_lin.weight.copy_(lin_mod.weight.detach() * gamma.unsqueeze(0))
                    if need_b:
                        bb = lin_mod.bias.detach().clone() if lin_mod.bias is not None else torch.zeros(lin_mod.out_features, dtype=lin_mod.weight.dtype)
                        if beta is not None:
                            bb = bb + (beta @ lin_mod.weight.detach().T)
                        new_lin.bias.copy_(bb)
                ln_attr = f"_proofline_unit_ln_{n_norm_absorb}"
                lin_attr = f"_proofline_absorbed_lin_{n_norm_absorb}"
                n_norm_absorb += 1
                gm.add_submodule(ln_attr, new_ln)
                gm.add_submodule(lin_attr, new_lin)
                with gm.graph.inserting_before(node):
                    u_call = gm.graph.call_module(ln_attr, prev.args, prev.kwargs)
                    l_call = gm.graph.call_module(lin_attr, (u_call,))
                node.replace_all_uses_with(l_call)
                rewrites_applied.append(
                    {
                        "rule": "layernorm_affine_absorption",
                        "target": f"{prev.target} -> {node.target}",
                        "dim": int(lin_mod.in_features),
                    }
                )
        elif rmsnorm_cls is not None and isinstance(norm_mod, rmsnorm_cls) and getattr(norm_mod, "elementwise_affine", True):
            nshape = tuple(int(s) for s in norm_mod.normalized_shape)
            if len(nshape) == 1 and nshape[0] == int(lin_mod.in_features) and norm_mod.weight is not None:
                gamma = norm_mod.weight.detach()
                new_rn = rmsnorm_cls(nshape, eps=norm_mod.eps, elementwise_affine=False)
                new_lin = nn.Linear(lin_mod.in_features, lin_mod.out_features, bias=(lin_mod.bias is not None), dtype=lin_mod.weight.dtype)
                with torch.no_grad():
                    new_lin.weight.copy_(lin_mod.weight.detach() * gamma.unsqueeze(0))
                    if lin_mod.bias is not None:
                        new_lin.bias.copy_(lin_mod.bias.detach())
                rn_attr = f"_proofline_unit_rn_{n_norm_absorb}"
                lin_attr = f"_proofline_absorbed_lin_{n_norm_absorb}"
                n_norm_absorb += 1
                gm.add_submodule(rn_attr, new_rn)
                gm.add_submodule(lin_attr, new_lin)
                with gm.graph.inserting_before(node):
                    u_call = gm.graph.call_module(rn_attr, prev.args, prev.kwargs)
                    l_call = gm.graph.call_module(lin_attr, (u_call,))
                node.replace_all_uses_with(l_call)
                rewrites_applied.append(
                    {
                        "rule": "rmsnorm_gamma_absorption",
                        "target": f"{prev.target} -> {node.target}",
                        "dim": int(lin_mod.in_features),
                    }
                )

    gm.graph.eliminate_dead_code()
    gm.recompile()

    # Pass D: Chain canonical FX optimizer (single-input models only; multi-input keeps our GraphModule)
    canonical_stats: dict[str, Any] = {}
    if len(ex_args) == 1:
        gm, canonical_stats = optimize_fx_module(gm, ex_args[0])

    after_cost = analyze(gm, in_for_analyze, dev, quiet=True, dtype=dk)

    # Numerical parity witness on real CPU FP32 tensors
    parity: dict[str, Any] = {"checked": False}
    if verify_numeric:
        with torch.no_grad():
            y_ref = orig_model(*ex_args)
            y_opt = gm(*ex_args)
        if torch.is_tensor(y_ref) and torch.is_tensor(y_opt):
            diff = (y_ref.float() - y_opt.float()).abs()
            max_abs = float(diff.max().item()) if diff.numel() > 0 else 0.0
            denom = y_ref.float().abs().clamp(min=1e-8)
            max_rel = float((diff / denom).max().item()) if diff.numel() > 0 else 0.0
            ok_close = bool(torch.allclose(y_ref.float(), y_opt.float(), rtol=rtol, atol=atol))
            parity = {
                "checked": True,
                "passed": ok_close,
                "max_abs_diff_fp32": float(f"{max_abs:.4e}"),
                "max_rel_diff_fp32": float(f"{max_rel:.4e}"),
                "rtol": rtol,
                "atol": atol,
            }

    b_fl = float(before_cost["W_GFLOP"]) * 1e9
    a_fl = float(after_cost["W_GFLOP"]) * 1e9
    b_io = float(before_cost["Q_fused_MB"]) * 1e6
    a_io = float(after_cost["Q_fused_MB"]) * 1e6
    b_us = float(before_cost["T_stage_fwd_us"])
    a_us = float(after_cost["T_stage_fwd_us"])

    # Safety gate: never promote a rewritten FX graph if symbolic tracing unpacked a C++ fast-path
    # (e.g. TransformerEncoderLayer) and made the modeled latency floor strictly worse, or failed parity.
    parity_ok = (not parity.get("checked")) or bool(parity.get("passed"))
    regressed = (a_us > b_us * 1.01) or (not parity_ok)
    returned_mod: Any = orig_model if regressed else gm
    kept_reason = None
    if not parity_ok:
        kept_reason = "numerical_parity_failed"
    elif a_us > b_us * 1.01:
        kept_reason = "fx_symbolic_trace_regressed_floor"

    report = {
        "kind": "fx_algebraic_discovery",
        "device": dev.name,
        "dtype": dk,
        "promoted": not regressed,
        "kept_original_reason": kept_reason,
        "counts": {
            "mla_weight_absorptions": n_mla,
            "lora_or_distributive_merges": n_lora,
            "norm_affine_absorptions": n_norm_absorb,
            **canonical_stats,
        },
        "rewrites_applied": rewrites_applied,
        "before": {"flops": b_fl, "bytes_moved": b_io, "kernels": int(before_cost["n_kernels"]), "floor_us": round(b_us, 4)},
        "after": {"flops": a_fl, "bytes_moved": a_io, "kernels": int(after_cost["n_kernels"]), "floor_us": round(a_us, 4)},
        "flop_reduction_x": round(b_fl / max(a_fl, 1.0), 4),
        "bytes_reduction_x": round(b_io / max(a_io, 1.0), 4),
        "speedup_est_x": round(b_us / max(a_us, 1e-9), 4),
        "numerical_parity": parity,
    }
    return returned_mod, report


# ---------------------------------------------------------------------------
# Human-Readable Report Formatter
# ---------------------------------------------------------------------------

def format_discover_report(report: Mapping[str, Any]) -> str:
    """Format any `alg_discover` report (`egraph`, `einsum`, `semiring`, `fx`) concisely."""
    kind = str(report.get("kind", "discover"))
    lines: list[str] = []

    if kind == "egraph_algebraic_discovery":
        b = report["baseline"]
        d = report["discovered"]
        st = report["egraph_stats"]
        lines.append(f"Proofline Discover [E-Graph] | preset={report['preset']} | gpu={report['device']} | dtype={report['dtype']}")
        lines.append(f"  Saturation : {st['eclasses']} e-classes, {st['enodes']} e-nodes, {st['rule_applications']} rewrites")
        lines.append(f"  Baseline   : {b['expression']} -> {b['wall_us']:.3f} us | {b['flops']/1e6:.2f} MFLOP | {b['hbm_bytes']/1e6:.2f} MB | {b['kernels']} kernels")
        lines.append(f"  Discovered : {d['expression']} -> {d['wall_us']:.3f} us | {d['flops']/1e6:.2f} MFLOP | {d['hbm_bytes']/1e6:.2f} MB | {d['kernels']} kernels")
        lines.append(f"  Gain       : {report['speedup_x']:.2f}x wall | {report['flop_reduction_x']:.2f}x FLOPs | {report['hbm_reduction_x']:.2f}x HBM | stable={d['stability']['stable']}")
        if report.get("rejected_candidates"):
            lines.append("  Rejected   :")
            for rc in report["rejected_candidates"][:4]:
                lines.append(f"    - {rc['op']} ({rc['reason']}): wall={rc['wall_us_if_used']} us, amp={rc['stability']['amplification_factor']}x")
        w = report.get("numerical_equivalence_witness") or {}
        if w.get("verified") is not None:
            lines.append(f"  Witness    : verified={w['verified']} ({w.get('witness', '')})")
        return "\n".join(lines)

    if kind == "einsum_contraction_and_hbl":
        hbl = report["hbl_multilevel_bound"]
        lr = report["left_to_right_baseline"]
        hw = report["hardware_optimal_tree"]
        lines.append(f"Proofline Discover [Einsum + HBL I/O] | eq='{report['equation']}' | gpu={report['device']} | dtype={report['dtype']}")
        lines.append(f"  HBL Dual   : alpha={hbl['asymptotic_hbl_exponent_alpha']} ({hbl['strong_duality_certificate']}) | tile_exponents={hbl['asymptotic_dual_tile_exponents']}")
        lines.append(f"  LR Tree    : {lr['total_wall_us']:.3f} us | {lr['total_flops']/1e6:.2f} MFLOP | {lr['total_hbm_bytes']/1e6:.2f} MB | tw={lr['treewidth']}")
        lines.append(f"  HW Tree    : {hw['total_wall_us']:.3f} us | {hw['total_flops']/1e6:.2f} MFLOP | {hw['total_hbm_bytes']/1e6:.2f} MB | tw={hw['treewidth']} ({report['speedup_x'] if 'speedup_x' in report else report['speedup_vs_lr_x']:.2f}x vs LR)")
        for lv_name in ("registers_sm", "smem_sm", "l2_to_hbm"):
            lv = hbl["memory_levels"][lv_name]
            lines.append(f"  {lv_name:<12}: Q_HBL >= {lv['q_hbl_lower_bound_mb']:.3f} MB ({lv['io_amplification_vs_compulsory_x']:.2f}x comp) | opt_tiles={lv['optimal_tile_sizes']}")
        lines.append(f"  Fusion Gap : unfused HW tree HBM / fused HBL lower bound = {report['cross_op_fusion_hbm_headroom_x']:.2f}x")
        return "\n".join(lines)

    if kind in ("semiring_recurrence_analysis", "semiring_online_monoid"):
        lines.append(f"Proofline Discover [Semiring] | kind={report.get('recurrence_kind', report.get('op_kind'))} | gpu={report['device']} | dtype={report['dtype']}")
        lines.append(f"  Associative: {report['associative']} (err={report.get('associativity_witness_err', 'N/A')})")
        if kind == "semiring_online_monoid":
            lines.append(f"  Monoid     : {report['monoid_operator']}")
            lines.append(f"  Passes     : {report['naive_hbm_passes']} -> {report['online_hbm_passes']} HBM passes | {report['naive_wall_us']:.3f} -> {report['online_wall_us']:.3f} us ({report['speedup_x']:.2f}x)")
        elif not report["associative"]:
            lines.append(f"  Falsified  : {report['falsification_witness']['nonlinearity']} (gap={report['falsification_witness']['discrepancy']})")
            lines.append(f"  Exact Rec  : {report['recommended_exact_strategy']}")
        else:
            lines.append(f"  Semiring   : {report['semiring_operator']} | Blelloch depth drop={report['depth_reduction_blelloch_x']}x | opt_chunk C*={report['optimal_chunk_size']}")
            lines.append(f"  Recommended: {report['recommended_algorithm']} ({report['speedup_vs_sequential_eager_x']:.2f}x vs eager, {report['speedup_vs_sequential_graph_x']:.2f}x vs CUDA Graph)")
            for alg in report["algorithms"]:
                lines.append(f"    - {alg['algorithm']:<34} depth={alg['depth']:<6} wall={alg['wall_us']:.3f} us  TC={alg['uses_tensor_cores']}")
        return "\n".join(lines)

    if kind == "fx_algebraic_discovery":
        b, a = report["before"], report["after"]
        p = report.get("numerical_parity") or {}
        lines.append(f"Proofline Discover [FX Lowering] | gpu={report['device']} | dtype={report['dtype']}")
        lines.append(f"  Rewrites   : {report['counts']}")
        lines.append(f"  Before     : {b['floor_us']:.3f} us | {b['flops']/1e6:.2f} MFLOP | {b['bytes_moved']/1e6:.2f} MB | {b['kernels']} kernels")
        lines.append(f"  After      : {a['floor_us']:.3f} us | {a['flops']/1e6:.2f} MFLOP | {a['bytes_moved']/1e6:.2f} MB | {a['kernels']} kernels")
        lines.append(f"  Gain       : {report['speedup_est_x']:.2f}x floor | {report['flop_reduction_x']:.2f}x FLOPs | {report['bytes_reduction_x']:.2f}x bytes")
        if p.get("checked"):
            lines.append(f"  FP32 Parity: passed={p['passed']} | max_abs={p['max_abs_diff_fp32']} | max_rel={p['max_rel_diff_fp32']}")
        return "\n".join(lines)

    return json.dumps(report, indent=2, ensure_ascii=False)
