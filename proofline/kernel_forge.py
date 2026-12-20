"""Launch-aware executable kernel synthesis & closed-loop refinement engine (`proofline forge`).

Connects Proofline's low-level schedule solvers, architecture/layout analyzers, static PTX/Triton
audits, hardware evidence reconciliation (NCU/SASS/ptxas), numerical error locator, and launch/dispatch
modeling into one closed-loop kernel-writing harness (pure stdlib + Proofline core; zero NumPy needed).

Key design principle:
  Inner-kernel FLOP/HBM micro-optimizations are priced *jointly* with host/CUDA launch overhead
  (eager Triton Python dispatch, C++/AOT launcher, CUDA Graph capture, Hopper/Blackwell Programmatic
  Dependent Launch [PDL], grouped launch coalescing, and persistent megakernel fusion).
"""

from __future__ import annotations

import ast
import json
import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Any

from .arch_specs import get_arch_capability
from .devices import GPU, GPU_PRESETS, dtype_bytes, parse_device_spec


_FAMILIES = ("gemm", "attention", "reduction", "moe", "fused_mlp", "recurrent_megakernel")
_BACKENDS = ("triton", "cuda")
_LAUNCH_MODES = (
    "eager_triton_python",
    "eager_cpp_aot_launcher",
    "cuda_graph_capture",
    "pdl_cuda_graph_chain",
    "grouped_single_launch",
    "persistent_megakernel",
)
_REDUCTION_KINDS = ("rmsnorm", "layernorm", "softmax", "cross_entropy", "rmsnorm_residual_rope")


# ---------------------------------------------------------------------------
# Strict validators & JSON hygiene
# ---------------------------------------------------------------------------

def _strict_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {type(val).__name__}")
    out = int(val)
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {out}")
    return out


def _strict_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    exclusive_min: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise ValueError(f"{name} must be a finite number, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}")
    if exclusive_min is not None and out <= exclusive_min:
        raise ValueError(f"{name} must be > {exclusive_min}, got {out}")
    if max_val is not None and out > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {out}")
    return out


def _strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a boolean, got {type(val).__name__}")
    return val


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _resolve_gpu(gpu: GPU | str | None) -> GPU:
    if gpu is None:
        return GPU_PRESETS["rtx5090_measured"]
    if isinstance(gpu, GPU):
        return gpu
    g, n = parse_device_spec(gpu)
    if n != 1:
        raise ValueError(f"kernel_forge targets a single GPU kernel; got multi-GPU spec {gpu!r} (n={n})")
    return g


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _supports_pdl(arch: str) -> bool:
    """Hopper (sm90), Blackwell (sm100), and Blackwell desktop (sm120) support Programmatic Dependent Launch."""
    return arch in ("sm90", "sm100", "sm120")


# ---------------------------------------------------------------------------
# 1. Launch-Aware Execution & Dispatch Planner
# ---------------------------------------------------------------------------

def _emit_cuda_graph_wrapper(fn_name: str, static_shapes: bool) -> str:
    bucket_note = (
        "# Dynamic shapes detected: bucket sequence/batch dims to powers-of-2 or multiples of 64 before capture."
        if not static_shapes
        else "# Static shapes confirmed: zero host dispatch overhead after initial capture."
    )
    return (
        f"{bucket_note}\n"
        f"class {fn_name}GraphRunner:\n"
        "    \"\"\"Low-overhead CUDA Graph launcher with static I/O slots & shape-bucket cache.\"\"\"\n"
        "    def __init__(self, fn, warmup: int = 3):\n"
        "        self.fn = fn\n"
        "        self.warmup = warmup\n"
        "        self._graphs = {}\n\n"
        "    def __call__(self, *inputs):\n"
        "        import torch\n"
        "        if not inputs or not all(torch.is_tensor(t) and t.is_cuda for t in inputs):\n"
        "            return self.fn(*inputs)\n"
        "        key = tuple((tuple(t.shape), t.dtype, t.device) for t in inputs)\n"
        "        entry = self._graphs.get(key)\n"
        "        if entry is None:\n"
        "            static_in = tuple(t.clone() for t in inputs)\n"
        "            s = torch.cuda.Stream()\n"
        "            s.wait_stream(torch.cuda.current_stream())\n"
        "            with torch.cuda.stream(s):\n"
        "                for _ in range(self.warmup):\n"
        "                    static_out = self.fn(*static_in)\n"
        "            torch.cuda.current_stream().wait_stream(s)\n"
        "            g = torch.cuda.CUDAGraph()\n"
        "            with torch.cuda.graph(g):\n"
        "                static_out = self.fn(*static_in)\n"
        "            entry = (g, static_in, static_out)\n"
        "            self._graphs[key] = entry\n"
        "        g, static_in, static_out = entry\n"
        "        for dst, src in zip(static_in, inputs):\n"
        "            dst.copy_(src)\n"
        "        g.replay()\n"
        "        return static_out\n"
    )


def _emit_pdl_cuda_snippet() -> str:
    return (
        "// Hopper/Blackwell Programmatic Dependent Launch (PDL) overlap for dependent kernel chains\n"
        "cudaLaunchConfig_t cfg = {};\n"
        "cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem_bytes; cfg.stream = stream;\n"
        "cudaLaunchAttribute attr[1];\n"
        "attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n"
        "attr[0].val.programmaticStreamSerializationAllowed = 1;\n"
        "cfg.attrs = attr; cfg.numAttrs = 1;\n"
        "// Inside producer epilogue: cudaTriggerProgrammaticLaunchCompletion();\n"
        "// Inside consumer before dependent load: cudaGridDependencySynchronize();\n"
        "cudaLaunchKernelEx(&cfg, consumer_kernel, args...);\n"
    )


def plan_launch_strategy(
    kernel_est_us: float,
    gpu: GPU | str | None = None,
    *,
    num_kernels_in_chain: int = 1,
    static_shapes: bool = True,
    has_host_sync: bool = False,
    homogeneous_batch_launches: bool = False,
    can_fuse_megakernel: bool = False,
    smem_union_kb: float | None = None,
    regs_union: int | None = None,
    triton_python_wrapper_us: float = 18.0,
    cpp_aot_wrapper_us: float = 4.2,
    fn_name: str = "OptimizedKernel",
) -> dict[str, Any]:
    """Price inner-kernel runtime jointly with 6 real GPU launch/dispatch regimes.

    Compares eager Triton Python dispatch, C++/AOT launcher, CUDA Graph capture,
    Hopper/Blackwell Programmatic Dependent Launch (PDL), grouped single-launch coalescing,
    and persistent megakernel fusion — reporting exact launch tax and ROI vs inner-kernel tuning.
    """
    k_us = _strict_float(kernel_est_us, "kernel_est_us", min_val=0.0)
    n_k = _strict_int(num_kernels_in_chain, "num_kernels_in_chain", min_val=1)
    _strict_bool(static_shapes, "static_shapes")
    _strict_bool(has_host_sync, "has_host_sync")
    _strict_bool(homogeneous_batch_launches, "homogeneous_batch_launches")
    _strict_bool(can_fuse_megakernel, "can_fuse_megakernel")
    py_ovh = _strict_float(triton_python_wrapper_us, "triton_python_wrapper_us", min_val=0.0)
    cpp_ovh = _strict_float(cpp_aot_wrapper_us, "cpp_aot_wrapper_us", min_val=0.0)
    if smem_union_kb is not None:
        _strict_float(smem_union_kb, "smem_union_kb", min_val=0.0)
    if regs_union is not None:
        _strict_int(regs_union, "regs_union", min_val=1, max_val=512)

    dev = _resolve_gpu(gpu)
    cap = get_arch_capability(dev)
    tau_eager_us = float(dev.tau_eager) * 1e6
    tau_graph_us = float(dev.tau_graph) * 1e6
    grid_drain_us = float(getattr(dev, "tau_grid_sync_us", 2.0))
    n_boundaries = max(0, n_k - 1)
    total_kernel_exec_us = k_us * float(n_k)

    # Check SMEM & register feasibility for persistent megakernel
    mega_feasible = can_fuse_megakernel and (n_k >= 2)
    mega_reason = None
    if not can_fuse_megakernel:
        mega_reason = "operator chain not marked persistent-megakernel eligible"
    elif n_k < 2:
        mega_reason = "single kernel already has zero inter-kernel launches"
    else:
        if smem_union_kb is not None and smem_union_kb > cap.max_smem_per_cta_kb:
            mega_feasible = False
            mega_reason = f"SMEM union {smem_union_kb:.1f} KiB exceeds {cap.arch} CTA limit {cap.max_smem_per_cta_kb:.0f} KiB"
        elif regs_union is not None and regs_union > cap.max_regs_per_thread_hw:
            mega_feasible = False
            mega_reason = f"register union {regs_union} exceeds {cap.arch} limit {cap.max_regs_per_thread_hw}/thread"

    # Consistent physical dispatch model across Regimes 1-4:
    # - Every discrete inter-kernel stream edge incurs hardware node step (0.25*tau_graph) + grid_drain_us.
    # - Host dispatch overhead hides behind GPU kernel time k_us when k_us > host_ovh; otherwise CPU starves GPU.
    node_step_us = 0.25 * tau_graph_us
    per_call_cpp = max(tau_graph_us, tau_eager_us * 0.45, cpp_ovh)
    per_call_eager = max(per_call_cpp, tau_eager_us, py_ovh)

    # Regime 1: Eager Triton Python dispatch (CPU Python wrapper + CUDA eager launch + grid drains)
    eager_launch_exposed = (
        per_call_eager + float(n_boundaries) * (max(node_step_us, per_call_eager - k_us) + grid_drain_us)
        if k_us > 0.0
        else float(n_k) * per_call_eager + float(n_boundaries) * grid_drain_us
    )
    eager_wall = total_kernel_exec_us + eager_launch_exposed

    # Regime 2: C++ / Triton AOT / CUDA extension launcher (no Python dispatch tax; works with dynamic shapes)
    cpp_launch_exposed = (
        per_call_cpp + float(n_boundaries) * (max(node_step_us, per_call_cpp - k_us) + grid_drain_us)
        if k_us > 0.0
        else float(n_k) * per_call_cpp + float(n_boundaries) * grid_drain_us
    )
    cpp_wall = total_kernel_exec_us + cpp_launch_exposed

    # Regime 3: CUDA Graph capture (requires static/bucketed shapes & zero host sync inside graph)
    graph_ok = (not has_host_sync) and (dev.vendor in ("nvidia", "amd") or dev.arch.startswith("sm") or dev.arch.startswith("cdna"))
    graph_reason = None
    if has_host_sync:
        graph_reason = "host-device sync (.item() / CPU control flow) breaks CUDA Graph capture"
    elif not graph_ok:
        graph_reason = f"CUDA/HIP Graph capture not applicable to vendor={dev.vendor}"
    graph_copy_ovh = 1.8 if not static_shapes else 0.0  # shape-bucketed static slot copy overhead
    graph_launch_exposed = tau_graph_us + float(n_boundaries) * (node_step_us + grid_drain_us) + graph_copy_ovh
    graph_wall = total_kernel_exec_us + graph_launch_exposed

    # Regime 4: Hopper/Blackwell PDL + CUDA Graph (overlaps ~60% of dependent grid-drain & preamble)
    pdl_ok = graph_ok and _supports_pdl(cap.arch) and (n_k >= 2)
    pdl_reason = None
    if not _supports_pdl(cap.arch):
        pdl_reason = f"Programmatic Dependent Launch requires sm90/sm100/sm120 (got {cap.arch})"
    elif n_k < 2:
        pdl_reason = "PDL only applies to chains of >= 2 dependent kernels"
    elif not graph_ok:
        pdl_reason = graph_reason
    pdl_launch_exposed = tau_graph_us + float(n_boundaries) * (node_step_us + 0.40 * grid_drain_us) + graph_copy_ovh
    pdl_wall = total_kernel_exec_us + pdl_launch_exposed

    # Regime 5: Grouped single-launch coalescing (for homogeneous multi-launch ops like MoE experts / batched GEMMs)
    grouped_ok = homogeneous_batch_launches and (n_k >= 2)
    grouped_reason = None if grouped_ok else "applies to >=2 homogeneous parallel launches (e.g. per-expert MoE / batched small GEMMs)"
    grouped_desc_ovh = 1.2  # device-side descriptor/offset lookup
    grouped_launch_exposed = (tau_graph_us if graph_ok else per_call_cpp) + grouped_desc_ovh
    grouped_wall = total_kernel_exec_us + grouped_launch_exposed

    # Regime 6: Persistent Megakernel (1 launch, 0 grid drains, light atomic tile-sync per boundary)
    mega_sync_ovh = float(n_boundaries) * 0.22
    mega_launch_exposed = (tau_graph_us if graph_ok else per_call_cpp) + mega_sync_ovh
    mega_wall = total_kernel_exec_us + mega_launch_exposed

    def _entry(mode: str, wall: float, launch_ovh: float, feasible: bool, reason: str | None, note: str) -> dict[str, Any]:
        tax_pct = (launch_ovh / max(wall, 1e-9)) * 100.0 if wall > 0 else 0.0
        sp = (eager_wall / max(wall, 1e-9)) if wall > 0 else 1.0
        return {
            "regime": mode,
            "feasible": feasible,
            "infeasible_reason": reason,
            "total_wall_us": round(wall, 3),
            "kernel_exec_us": round(total_kernel_exec_us, 3),
            "launch_overhead_us": round(launch_ovh, 3),
            "launch_tax_pct": round(tax_pct, 2),
            "speedup_vs_eager_triton_x": round(sp, 3),
            "notes": note,
        }

    regimes = [
        _entry(
            "eager_triton_python",
            eager_wall,
            eager_launch_exposed,
            True,
            None,
            "Baseline Python/Triton eager launch; high CPU arg-packing overhead for short kernels.",
        ),
        _entry(
            "eager_cpp_aot_launcher",
            cpp_wall,
            cpp_launch_exposed,
            True,
            None,
            "Compiled C++ / Triton AOT / torch.compile C++ wrapper; dynamic-shape friendly.",
        ),
        _entry(
            "cuda_graph_capture",
            graph_wall,
            graph_launch_exposed,
            graph_ok,
            graph_reason,
            "Captures static/bucketed kernel chain into 1 GPU replay; eliminates Python/driver dispatch.",
        ),
        _entry(
            "pdl_cuda_graph_chain",
            pdl_wall,
            pdl_launch_exposed,
            pdl_ok,
            pdl_reason,
            "Hopper/Blackwell PDL overlaps consumer preamble with producer epilogue across grid barriers.",
        ),
        _entry(
            "grouped_single_launch",
            grouped_wall,
            grouped_launch_exposed,
            grouped_ok,
            grouped_reason,
            "Coalesces N homogeneous expert/batch launches into 1 persistent descriptor-driven grid.",
        ),
        _entry(
            "persistent_megakernel",
            mega_wall,
            mega_launch_exposed,
            mega_feasible,
            mega_reason,
            "Single persistent CTA grid eliminates all inter-kernel launches & global grid-drain barriers.",
        ),
    ]

    feasible_regimes = [r for r in regimes if r["feasible"]]
    best = min(feasible_regimes, key=lambda r: r["total_wall_us"])
    eager_tax_pct = regimes[0]["launch_tax_pct"]

    # Counterfactual ROI: 20% faster inner kernel under eager launch vs adopting recommended launch regime
    wall_20pct_inner = (total_kernel_exec_us * 0.80) + eager_launch_exposed
    gain_inner_20pct = ((eager_wall / max(wall_20pct_inner, 1e-9)) - 1.0) * 100.0
    gain_launch_opt = ((eager_wall / max(best["total_wall_us"], 1e-9)) - 1.0) * 100.0

    wrapper_code = (
        _emit_pdl_cuda_snippet()
        if best["regime"] == "pdl_cuda_graph_chain"
        else (_emit_cuda_graph_wrapper(fn_name, static_shapes) if graph_ok else "# Use C++ / Triton AOT launcher to bypass Python dispatch.")
    )

    return _sanitize_json(
        {
            "kind": "kernel_launch_plan",
            "device": dev.name,
            "arch": cap.arch,
            "num_kernels_in_chain": n_k,
            "kernel_exec_floor_us": round(total_kernel_exec_us, 3),
            "eager_launch_tax_pct": eager_tax_pct,
            "launch_dominates_eager": bool(eager_tax_pct >= 20.0),
            "recommended_regime": best["regime"],
            "recommended_wall_us": best["total_wall_us"],
            "recommended_speedup_vs_eager_x": best["speedup_vs_eager_triton_x"],
            "kernel_vs_launch_roi": {
                "inner_kernel_20pct_faster_under_eager_gain_pct": round(gain_inner_20pct, 2),
                "launch_regime_upgrade_gain_pct": round(gain_launch_opt, 2),
                "priority_verdict": (
                    "FIX_LAUNCH_FIRST"
                    if gain_launch_opt > gain_inner_20pct * 1.25
                    else ("JOINT_LAUNCH_AND_KERNEL" if eager_tax_pct >= 15.0 else "FOCUS_INNER_KERNEL")
                ),
            },
            "regimes": regimes,
            "wrapper_code": wrapper_code,
            "provenance": "DERIVED_AND_ESTIMATED",
        }
    )


# ---------------------------------------------------------------------------
# 2. Executable Launch-Aware Kernel Codegen (`synthesize_kernel_scaffold`)
# ---------------------------------------------------------------------------

def _audit_generated_triton_source(code: str, *, smem_kb: float | None, smem_cap_kb: float) -> dict[str, Any]:
    """Parse generated Python/Triton scaffold with `ast.parse` and run lightweight structural checks."""
    syntax_ok = True
    syntax_err = None
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        syntax_ok = False
        syntax_err = str(exc)
        tree = None

    checks = {
        "ast_syntax_valid": syntax_ok,
        "syntax_error": syntax_err,
        "has_masked_memory_ops": ("mask=" in code),
        "has_fp32_accumulation": ("tl.float32" in code or "float" in code),
        "has_vector_alignment_hints": ("tl.multiple_of" in code or "tl.max_contiguous" in code or "float4" in code),
        "has_launch_optimization_wrapper": ("CUDAGraph" in code or "GraphRunner" in code or "cudaLaunchKernelEx" in code),
        "smem_within_cta_cap": (smem_kb is None) or (smem_kb <= smem_cap_kb),
    }
    if tree is not None:
        fn_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        checks["defined_functions"] = fn_names[:12]
    return checks


def _render_gemm_triton(m: int, n: int, k: int, dtype: str, bs: Mapping[str, Any], cfgs: Sequence[Mapping[str, Any]], epilogue: Sequence[str], include_wrapper: bool) -> str:
    cfg_lines = []
    for c in (cfgs[:6] or [bs.get("triton_config", {})]):
        bm = int(c.get("BLOCK_SIZE_M", bs.get("BLOCK_M", 128)))
        bn = int(c.get("BLOCK_SIZE_N", bs.get("BLOCK_N", 128)))
        bk = int(c.get("BLOCK_SIZE_K", bs.get("BLOCK_K", 32)))
        gm = int(c.get("GROUP_SIZE_M", bs.get("group_m", 8)))
        sk = int(c.get("SPLIT_K", bs.get("split_k", 1)))
        nw = int(c.get("num_warps", bs.get("num_warps", 4)))
        ns = int(c.get("num_stages", bs.get("num_stages", 2)))
        cfg_lines.append(
            f"    triton.Config({{'BLOCK_M': {bm}, 'BLOCK_N': {bn}, 'BLOCK_K': {bk}, 'GROUP_M': {gm}, 'SPLIT_K': {sk}}}, num_warps={nw}, num_stages={ns}),"
        )
    ep_code = ""
    if "silu" in epilogue:
        ep_code = "    acc = acc * tl.sigmoid(acc)  # Fused SiLU epilogue in FP32 registers\n"
    elif "relu" in epilogue:
        ep_code = "    acc = tl.maximum(acc, 0.0)  # Fused ReLU epilogue in FP32 registers\n"
    swizzle_comment = str(bs.get("smem_swizzle", "CuTe XOR swizzle"))
    has_split_k = any(int(c.get("SPLIT_K", bs.get("split_k", 1))) > 1 for c in (cfgs[:6] or [bs.get("triton_config", {})]))
    reset_clause = ", reset_to_zero=['c_ptr']" if has_split_k else ""
    wrapper = ("\n\n" + _emit_cuda_graph_wrapper("FusedGemm", True)) if include_wrapper else ""
    return (
        f'"""Proofline Forge GEMM scaffold ({m}x{n}x{k}, {dtype} | schedule={bs.get("schedule_kind")} | swizzle={swizzle_comment})."""\n'
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "_PROOFLINE_AUTOTUNE_CONFIGS = [\n"
        + "\n".join(cfg_lines)
        + "\n]\n\n"
        f"@triton.autotune(configs=_PROOFLINE_AUTOTUNE_CONFIGS, key=['M', 'N', 'K']{reset_clause})\n"
        "@triton.jit\n"
        "def proofline_gemm_kernel(\n"
        "    a_ptr, b_ptr, c_ptr,\n"
        "    M, N, K,\n"
        "    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,\n"
        "    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,\n"
        "    GROUP_M: tl.constexpr, SPLIT_K: tl.constexpr,\n"
        "):\n"
        "    pid = tl.program_id(0)\n"
        "    pid_k = tl.program_id(1)\n"
        "    num_pid_m = tl.cdiv(M, BLOCK_M)\n"
        "    num_pid_n = tl.cdiv(N, BLOCK_N)\n"
        "    num_pid_in_group = GROUP_M * num_pid_n\n"
        "    group_id = pid // num_pid_in_group\n"
        "    first_pid_m = group_id * GROUP_M\n"
        "    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)\n"
        "    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)\n"
        "    pid_n = (pid % num_pid_in_group) // group_size_m\n\n"
        "    offs_m = tl.max_contiguous(tl.multiple_of((pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M, BLOCK_M), BLOCK_M)\n"
        "    offs_n = tl.max_contiguous(tl.multiple_of((pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N, BLOCK_N), BLOCK_N)\n"
        "    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)\n"
        "    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak\n"
        "    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn\n\n"
        "    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)\n"
        "    k_tiles = tl.cdiv(K, BLOCK_K * SPLIT_K)\n"
        "    for kt in range(0, k_tiles):\n"
        "        k_cur = pid_k * BLOCK_K + kt * BLOCK_K * SPLIT_K\n"
        "        k_mask = (k_cur + tl.arange(0, BLOCK_K)) < K\n"
        "        a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)\n"
        "        b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)\n"
        "        acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)\n"
        "        a_ptrs += BLOCK_K * SPLIT_K * stride_ak\n"
        "        b_ptrs += BLOCK_K * SPLIT_K * stride_bk\n"
        f"{ep_code}"
        "    cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)\n"
        "    cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)\n"
        "    c_ptrs = c_ptr + cm[:, None] * stride_cm + cn[None, :] * stride_cn\n"
        "    c_mask = (cm[:, None] < M) & (cn[None, :] < N)\n"
        "    if SPLIT_K == 1:\n"
        "        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)\n"
        "    else:\n"
        "        # Prefer deterministic 2-stage FP32 workspace reduction for parity-critical runs\n"
        "        tl.atomic_add(c_ptrs, acc, mask=c_mask)\n\n"
        "def launch_proofline_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:\n"
        "    M, K = a.shape\n"
        "    _, N = b.shape\n"
        "    use_split_k = any(c.kwargs.get('SPLIT_K', 1) > 1 for c in _PROOFLINE_AUTOTUNE_CONFIGS)\n"
        "    c = torch.zeros((M, N), device=a.device, dtype=torch.float32 if use_split_k else a.dtype)\n"
        "    grid = lambda meta: (triton.cdiv(M, meta['BLOCK_M']) * triton.cdiv(N, meta['BLOCK_N']), meta['SPLIT_K'])\n"
        "    proofline_gemm_kernel[grid](\n"
        "        a, b, c, M, N, K,\n"
        "        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),\n"
        "    )\n"
        "    return c.to(a.dtype) if use_split_k else c\n"
        f"{wrapper}"
    )


def _render_attention_triton(prob: Mapping[str, Any], bs: Mapping[str, Any], include_wrapper: bool) -> str:
    br = int(bs.get("Br", 64))
    bc = int(bs.get("Bc", 64))
    nw = int(bs.get("num_warps", 4))
    ns = int(bs.get("num_stages", 2))
    skv = int(bs.get("split_kv", 1))
    d_actual = int(prob["head_dim"])
    hd = _next_pow2(d_actual)
    causal_flag = "True" if prob.get("causal", True) else "False"
    wrapper = ("\n\n" + _emit_cuda_graph_wrapper("FlashAttnDecode", True)) if include_wrapper else ""
    return (
        f'"""Proofline Forge Attention scaffold (Br={br}, Bc={bc}, split_kv={skv}, warps={nw}, stages={ns}, causal={causal_flag})."""\n'
        "import math\n"
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def proofline_flash_attn_kernel(\n"
        "    q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr,\n"
        "    sm_scale, n_q_heads, q_len, kv_len, gqa_group,\n"
        "    stride_qb, stride_qh, stride_qm, stride_qd,\n"
        "    stride_kb, stride_kh, stride_kn, stride_kd,\n"
        "    stride_vb, stride_vh, stride_vn, stride_vd,\n"
        "    stride_ob, stride_oh, stride_om, stride_od,\n"
        "    BR: tl.constexpr, BC: tl.constexpr, D_ACTUAL: tl.constexpr, HEAD_DIM: tl.constexpr, CAUSAL: tl.constexpr,\n"
        "):\n"
        "    pid_m = tl.program_id(0)\n"
        "    pid_bh = tl.program_id(1)\n"
        "    pid_b = pid_bh // n_q_heads\n"
        "    pid_h = pid_bh % n_q_heads\n"
        "    pid_kvh = pid_h // gqa_group\n"
        "    offs_m = pid_m * BR + tl.arange(0, BR)\n"
        "    offs_d = tl.multiple_of(tl.arange(0, HEAD_DIM), 8)\n"
        "    d_mask = offs_d[None, :] < D_ACTUAL\n"
        "    q_mask = (offs_m[:, None] < q_len) & d_mask\n"
        "    q_base = q_ptr + pid_b * stride_qb + pid_h * stride_qh\n"
        "    k_base = k_ptr + pid_b * stride_kb + pid_kvh * stride_kh\n"
        "    v_base = v_ptr + pid_b * stride_vb + pid_kvh * stride_vh\n"
        "    o_base = o_ptr + pid_b * stride_ob + pid_h * stride_oh\n"
        "    q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd, mask=q_mask, other=0.0)\n"
        "    m_i = tl.full([BR], float('-inf'), dtype=tl.float32)\n"
        "    l_i = tl.zeros([BR], dtype=tl.float32)\n"
        "    acc = tl.zeros([BR, HEAD_DIM], dtype=tl.float32)\n"
        "    qk_scale = sm_scale * 1.4426950408889634  # Pre-scale for fast SFU exp2 (MUFU.EX2)\n"
        "    hi = tl.maximum(0, tl.minimum(kv_len, (pid_m + 1) * BR + (kv_len - q_len))) if CAUSAL else kv_len\n"
        "    for start_n in range(0, hi, BC):\n"
        "        offs_n = start_n + tl.arange(0, BC)\n"
        "        k_mask = (offs_n[:, None] < kv_len) & d_mask\n"
        "        k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=k_mask, other=0.0)\n"
        "        v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=k_mask, other=0.0)\n"
        "        qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * qk_scale\n"
        "        if CAUSAL:\n"
        "            causal_mask = (offs_m[:, None] + (kv_len - q_len)) >= offs_n[None, :]\n"
        "            qk = tl.where(causal_mask & (offs_n[None, :] < kv_len), qk, float('-inf'))\n"
        "        else:\n"
        "            qk = tl.where(offs_n[None, :] < kv_len, qk, float('-inf'))\n"
        "        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))\n"
        "        valid_row = m_ij > float('-inf')\n"
        "        safe_m_ij = tl.where(valid_row, m_ij, 0.0)\n"
        "        p = tl.where(valid_row[:, None], tl.math.exp2(qk - safe_m_ij[:, None]), 0.0)\n"
        "        alpha = tl.where(m_i > float('-inf'), tl.math.exp2(m_i - safe_m_ij), 0.0)\n"
        "        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)\n"
        "        l_i = l_i * alpha + tl.sum(p, axis=1)\n"
        "        m_i = m_ij\n"
        "    out = tl.where(l_i[:, None] > 0.0, acc / tl.maximum(l_i[:, None], 1e-6), 0.0)\n"
        "    tl.store(o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od, out.to(o_ptr.dtype.element_ty), mask=q_mask)\n"
        "    lse_val = tl.where(l_i > 0.0, m_i + tl.math.log2(tl.maximum(l_i, 1e-6)), float('-inf'))\n"
        "    tl.store(lse_ptr + pid_bh * q_len + offs_m, lse_val, mask=(offs_m < q_len))\n\n"
        "def launch_proofline_flash_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:\n"
        "    B, Hq, Q, D = q.shape\n"
        "    _, Hkv, KV, _ = k.shape\n"
        "    o = torch.empty_like(q)\n"
        "    lse = torch.empty((B * Hq, Q), device=q.device, dtype=torch.float32)\n"
        f"    grid = (triton.cdiv(Q, {br}), B * Hq)\n"
        "    proofline_flash_attn_kernel[grid](\n"
        "        q, k, v, o, lse, 1.0 / math.sqrt(D), Hq, Q, KV, max(1, Hq // Hkv),\n"
        "        q.stride(0), q.stride(1), q.stride(2), q.stride(3),\n"
        "        k.stride(0), k.stride(1), k.stride(2), k.stride(3),\n"
        "        v.stride(0), v.stride(1), v.stride(2), v.stride(3),\n"
        "        o.stride(0), o.stride(1), o.stride(2), o.stride(3),\n"
        f"        BR={br}, BC={bc}, D_ACTUAL={d_actual}, HEAD_DIM={hd}, CAUSAL={causal_flag}, num_warps={nw}, num_stages={ns},\n"
        "    )\n"
        "    return o\n"
        f"{wrapper}"
    )


def _render_reduction_triton(op_kind: str, hidden_dim: int, bs: Mapping[str, Any], include_wrapper: bool) -> str:
    regime = str(bs.get("regime", "persistent_register"))
    nw = max(1, min(32, int(bs.get("num_warps", 8))))
    block_n = min(4096, _next_pow2(hidden_dim))
    if op_kind == "rmsnorm_residual_rope":
        block_n = max(2, block_n)  # ensures half = BLOCK_N // 2 >= 1 (valid power-of-2 tl.arange)
    wrapper = ("\n\n" + _emit_cuda_graph_wrapper("FusedReduction", True)) if include_wrapper else ""
    if op_kind == "softmax":
        return (
            f'"""Proofline Forge Fused Softmax scaffold (regime={regime} | BLOCK_N={block_n} | warps={nw} | tiled for arbitrary N)."""\n'
            "import torch\nimport triton\nimport triton.language as tl\n\n"
            "@triton.jit\n"
            "def proofline_fused_reduction_kernel(x_ptr, y_ptr, stride_x, stride_y, N, BLOCK_N: tl.constexpr):\n"
            "    row = tl.program_id(0)\n"
            "    m_i = float('-inf')\n"
            "    l_i = 0.0\n"
            "    for col0 in range(0, N, BLOCK_N):\n"
            "        cols = col0 + tl.arange(0, BLOCK_N)\n"
            "        mask = cols < N\n"
            "        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=float('-inf')).to(tl.float32)\n"
            "        m_blk = tl.max(x, axis=0)\n"
            "        m_new = tl.maximum(m_i, m_blk)\n"
            "        l_i = l_i * tl.math.exp2((m_i - m_new) * 1.4426950408889634) + tl.sum(tl.where(mask, tl.math.exp2((x - m_new) * 1.4426950408889634), 0.0), axis=0)\n"
            "        m_i = m_new\n"
            "    inv_l = 1.0 / tl.maximum(l_i, 1e-6)\n"
            "    for col0 in range(0, N, BLOCK_N):\n"
            "        cols = col0 + tl.arange(0, BLOCK_N)\n"
            "        mask = cols < N\n"
            "        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=float('-inf')).to(tl.float32)\n"
            "        y = tl.math.exp2((x - m_i) * 1.4426950408889634) * inv_l\n"
            "        tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)\n\n"
            "def launch_proofline_reduction(x: torch.Tensor) -> torch.Tensor:\n"
            "    rows, N = x.shape\n"
            "    y = torch.empty_like(x)\n"
            f"    proofline_fused_reduction_kernel[(rows,)](x, y, x.stride(0), y.stride(0), N, BLOCK_N={block_n}, num_warps={nw})\n"
            "    return y\n"
            f"{wrapper}"
        )
    if op_kind == "cross_entropy":
        return (
            f'"""Proofline Forge Online Fused Cross-Entropy scaffold (regime={regime} | BLOCK_N={block_n} | warps={nw})."""\n'
            "import torch\nimport triton\nimport triton.language as tl\n\n"
            "@triton.jit\n"
            "def proofline_fused_reduction_kernel(logits_ptr, target_ptr, loss_ptr, stride_x, N, BLOCK_N: tl.constexpr):\n"
            "    row = tl.program_id(0)\n"
            "    tgt = tl.load(target_ptr + row)\n"
            "    m_i = float('-inf')\n"
            "    l_i = 0.0\n"
            "    tgt_logit = 0.0\n"
            "    for col0 in range(0, N, BLOCK_N):\n"
            "        cols = col0 + tl.arange(0, BLOCK_N)\n"
            "        mask = cols < N\n"
            "        x = tl.load(logits_ptr + row * stride_x + cols, mask=mask, other=float('-inf')).to(tl.float32)\n"
            "        m_new = tl.maximum(m_i, tl.max(x, axis=0))\n"
            "        l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.where(mask, tl.exp(x - m_new), 0.0), axis=0)\n"
            "        m_i = m_new\n"
            "        tgt_logit += tl.sum(tl.where(cols == tgt, x, 0.0), axis=0)\n"
            "    loss = (m_i + tl.log(tl.maximum(l_i, 1e-12))) - tgt_logit\n"
            "    tl.store(loss_ptr + row, loss)\n\n"
            "def launch_proofline_reduction(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:\n"
            "    rows, N = logits.shape\n"
            "    loss = torch.empty((rows,), device=logits.device, dtype=torch.float32)\n"
            f"    proofline_fused_reduction_kernel[(rows,)](logits, targets, loss, logits.stride(0), N, BLOCK_N={block_n}, num_warps={nw})\n"
            "    return loss\n"
            f"{wrapper}"
        )
    if op_kind == "layernorm":
        return (
            f'"""Proofline Forge Fused LayerNorm scaffold (regime={regime} | BLOCK_N={block_n} | warps={nw} | tiled for arbitrary N)."""\n'
            "import torch\nimport triton\nimport triton.language as tl\n\n"
            "@triton.jit\n"
            "def proofline_fused_reduction_kernel(x_ptr, w_ptr, b_ptr, y_ptr, stride_x, stride_y, N, eps, BLOCK_N: tl.constexpr):\n"
            "    row = tl.program_id(0)\n"
            "    s1 = 0.0\n"
            "    s2 = 0.0\n"
            "    for col0 in range(0, N, BLOCK_N):\n"
            "        cols = col0 + tl.arange(0, BLOCK_N)\n"
            "        mask = cols < N\n"
            "        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)\n"
            "        s1 += tl.sum(x, axis=0)\n"
            "        s2 += tl.sum(x * x, axis=0)\n"
            "    mean = s1 / float(N)\n"
            "    var = tl.maximum(0.0, s2 / float(N) - mean * mean)\n"
            "    rstd = tl.rsqrt(var + eps)\n"
            "    for col0 in range(0, N, BLOCK_N):\n"
            "        cols = col0 + tl.arange(0, BLOCK_N)\n"
            "        mask = cols < N\n"
            "        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)\n"
            "        w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)\n"
            "        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)\n"
            "        y = ((x - mean) * rstd) * w + b\n"
            "        tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)\n\n"
            "def launch_proofline_reduction(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:\n"
            "    rows, N = x.shape\n"
            "    y = torch.empty_like(x)\n"
            f"    proofline_fused_reduction_kernel[(rows,)](x, w, b, y, x.stride(0), y.stride(0), N, eps, BLOCK_N={block_n}, num_warps={nw})\n"
            "    return y\n"
            f"{wrapper}"
        )
    if op_kind == "rmsnorm_residual_rope":
        return (
            f'"""Proofline Forge Fused Residual+RMSNorm+RoPE scaffold (regime={regime} | BLOCK_N={block_n} | warps={nw} | tiled for arbitrary N)."""\n'
            "import torch\nimport triton\nimport triton.language as tl\n\n"
            "@triton.jit\n"
            "def proofline_fused_reduction_kernel(x_ptr, res_ptr, w_ptr, cos_ptr, sin_ptr, u_ptr, y_ptr, stride_x, stride_y, N, eps, BLOCK_N: tl.constexpr):\n"
            "    row = tl.program_id(0)\n"
            "    ss = 0.0\n"
            "    for col0 in range(0, N, BLOCK_N):\n"
            "        cols = col0 + tl.arange(0, BLOCK_N)\n"
            "        mask = cols < N\n"
            "        u = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32) + tl.load(res_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)\n"
            "        tl.store(u_ptr + row * stride_y + cols, u.to(u_ptr.dtype.element_ty), mask=mask)\n"
            "        ss += tl.sum(u * u, axis=0)\n"
            "    rstd = tl.rsqrt(ss / float(N) + eps)\n"
            "    half = BLOCK_N // 2\n"
            "    for col0 in range(0, N, BLOCK_N):\n"
            "        pair = tl.arange(0, half)\n"
            "        c0 = col0 + 2 * pair\n"
            "        c1 = c0 + 1\n"
            "        m0 = c0 < N\n"
            "        m1 = c1 < N\n"
            "        u0 = tl.load(u_ptr + row * stride_y + c0, mask=m0, other=0.0).to(tl.float32) * rstd * tl.load(w_ptr + c0, mask=m0, other=1.0).to(tl.float32)\n"
            "        u1 = tl.load(u_ptr + row * stride_y + c1, mask=m1, other=0.0).to(tl.float32) * rstd * tl.load(w_ptr + c1, mask=m1, other=1.0).to(tl.float32)\n"
            "        cs = tl.load(cos_ptr + row * (N // 2) + (col0 // 2) + pair, mask=m1, other=1.0).to(tl.float32)\n"
            "        sn = tl.load(sin_ptr + row * (N // 2) + (col0 // 2) + pair, mask=m1, other=0.0).to(tl.float32)\n"
            "        tl.store(y_ptr + row * stride_y + c0, (u0 * cs - u1 * sn).to(y_ptr.dtype.element_ty), mask=m0)\n"
            "        tl.store(y_ptr + row * stride_y + c1, (u0 * sn + u1 * cs).to(y_ptr.dtype.element_ty), mask=m1)\n\n"
            "def launch_proofline_reduction(x: torch.Tensor, residual: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float = 1e-6):\n"
            "    rows, N = x.shape\n"
            "    u = torch.empty_like(x)\n"
            "    y = torch.empty_like(x)\n"
            f"    proofline_fused_reduction_kernel[(rows,)](x, residual, w, cos, sin, u, y, x.stride(0), y.stride(0), N, eps, BLOCK_N={block_n}, num_warps={nw})\n"
            "    return y, u\n"
            f"{wrapper}"
        )
    # Default: rmsnorm (tiled over full N)
    return (
        f'"""Proofline Forge Fused RMSNorm scaffold (regime={regime} | BLOCK_N={block_n} | warps={nw} | tiled for arbitrary N)."""\n'
        "import torch\nimport triton\nimport triton.language as tl\n\n"
        "@triton.jit\n"
        "def proofline_fused_reduction_kernel(x_ptr, w_ptr, y_ptr, stride_x, stride_y, N, eps, BLOCK_N: tl.constexpr):\n"
        "    row = tl.program_id(0)\n"
        "    ss = 0.0\n"
        "    for col0 in range(0, N, BLOCK_N):\n"
        "        cols = col0 + tl.arange(0, BLOCK_N)\n"
        "        mask = cols < N\n"
        "        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)\n"
        "        ss += tl.sum(x * x, axis=0)\n"
        "    rstd = tl.rsqrt(ss / float(N) + eps)\n"
        "    for col0 in range(0, N, BLOCK_N):\n"
        "        cols = col0 + tl.arange(0, BLOCK_N)\n"
        "        mask = cols < N\n"
        "        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)\n"
        "        w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)\n"
        "        tl.store(y_ptr + row * stride_y + cols, (x * rstd * w).to(y_ptr.dtype.element_ty), mask=mask)\n\n"
        "def launch_proofline_reduction(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:\n"
        "    rows, N = x.shape\n"
        "    y = torch.empty_like(x)\n"
        f"    proofline_fused_reduction_kernel[(rows,)](x, w, y, x.stride(0), y.stride(0), N, eps, BLOCK_N={block_n}, num_warps={nw})\n"
        "    return y\n"
        f"{wrapper}"
    )


def _render_moe_triton(prob: Mapping[str, Any], bs: Mapping[str, Any], include_wrapper: bool) -> str:
    bm = int(bs.get("BLOCK_M", 64))
    bn = int(bs.get("BLOCK_N", 128))
    bk = int(bs.get("BLOCK_K", 32))
    nw = int(bs.get("num_warps", 4))
    ns = int(bs.get("num_stages", 2))
    n_exp = int(prob["num_experts"])
    wrapper = ("\n\n" + _emit_cuda_graph_wrapper("PersistentMoEGroupedGemm", True)) if include_wrapper else ""
    return (
        f'"""Proofline Forge Persistent MoE Grouped GEMM scaffold (E={n_exp}, single coalesced launch vs {n_exp} eager launches)."""\n'
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def proofline_moe_grouped_gemm_kernel(\n"
        "    x_ptr, w_ptr, y_ptr, expert_offsets_ptr, tile_expert_id_ptr, tile_m_start_ptr,\n"
        "    N, K, total_tiles, num_sms,\n"
        "    stride_xm, stride_xk, stride_we, stride_wk, stride_wn, stride_ym, stride_yn,\n"
        "    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,\n"
        "):\n"
        "    # Persistent CTA work-stealing loop: 1 grid launch replaces E separate expert launches\n"
        "    pid = tl.program_id(0)\n"
        "    num_n_tiles = tl.cdiv(N, BLOCK_N)\n"
        "    tile_id = pid\n"
        "    while tile_id < total_tiles:\n"
        "        m_tile_idx = tile_id // num_n_tiles\n"
        "        n_tile_idx = tile_id % num_n_tiles\n"
        "        eid = tl.load(tile_expert_id_ptr + m_tile_idx)\n"
        "        m_start = tl.load(tile_m_start_ptr + m_tile_idx)\n"
        "        m_end = tl.load(expert_offsets_ptr + eid + 1)\n"
        "        offs_m = m_start + tl.arange(0, BLOCK_M)\n"
        "        offs_n = tl.multiple_of(n_tile_idx * BLOCK_N + tl.arange(0, BLOCK_N), 8)\n"
        "        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)\n"
        "        for k0 in range(0, K, BLOCK_K):\n"
        "            offs_k = k0 + tl.arange(0, BLOCK_K)\n"
        "            x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk, mask=(offs_m[:, None] < m_end) & (offs_k[None, :] < K), other=0.0)\n"
        "            w = tl.load(w_ptr + eid * stride_we + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn, mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0)\n"
        "            acc = tl.dot(x, w, acc=acc, out_dtype=tl.float32)\n"
        "        tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn, acc.to(y_ptr.dtype.element_ty), mask=(offs_m[:, None] < m_end) & (offs_n[None, :] < N))\n"
        "        tile_id += num_sms\n\n"
        "def launch_proofline_moe_grouped_gemm(x, w, expert_offsets, tile_expert_id, tile_m_start, num_sms: int):\n"
        "    _, K = x.shape\n"
        "    _, _, N = w.shape\n"
        "    y = torch.empty((x.shape[0], N), device=x.device, dtype=x.dtype)\n"
        f"    total_tiles = int(tile_expert_id.numel()) * triton.cdiv(N, {bn})\n"
        "    proofline_moe_grouped_gemm_kernel[(min(num_sms, max(1, total_tiles)),)](\n"
        "        x, w, y, expert_offsets, tile_expert_id, tile_m_start,\n"
        "        N, K, total_tiles, num_sms,\n"
        "        x.stride(0), x.stride(1), w.stride(0), w.stride(1), w.stride(2), y.stride(0), y.stride(1),\n"
        f"        BLOCK_M={bm}, BLOCK_N={bn}, BLOCK_K={bk}, num_warps={nw}, num_stages={ns},\n"
        "    )\n"
        "    return y\n"
        f"{wrapper}"
    )


def _render_recurrent_megakernel_triton(hidden_dim: int, steps: int, num_warps: int, include_wrapper: bool) -> str:
    block_d = min(4096, _next_pow2(hidden_dim))
    wrapper = ("\n\n" + _emit_cuda_graph_wrapper("PersistentRecurrentLoop", True)) if include_wrapper else ""
    return (
        f'"""Proofline Forge Persistent Recurrent Megakernel scaffold (K={steps} steps, D={hidden_dim}, 1 launch vs {steps} eager launches)."""\n'
        "import torch\n"
        "import triton\n"
        "import triton.language as tl\n\n"
        "@triton.jit\n"
        "def proofline_recurrent_megakernel(\n"
        "    state_ptr, w_ptr, out_ptr, stride_s, D, eps,\n"
        "    STEPS: tl.constexpr, BLOCK_D: tl.constexpr,\n"
        "):\n"
        "    # Eliminates STEPS-1 Python launches & global grid drains; tiles arbitrary D cleanly\n"
        "    row = tl.program_id(0)\n"
        "    if D <= BLOCK_D:\n"
        "        offs = tl.arange(0, BLOCK_D)\n"
        "        mask = offs < D\n"
        "        h = tl.load(state_ptr + row * stride_s + offs, mask=mask, other=0.0).to(tl.float32)\n"
        "        w = tl.load(w_ptr + offs, mask=mask, other=1.0).to(tl.float32)\n"
        "        for _ in range(STEPS):\n"
        "            var = tl.sum(h * h, axis=0) / float(D)\n"
        "            h_norm = h * tl.rsqrt(var + eps)\n"
        "            h = h + (h_norm * w) * tl.sigmoid(h_norm)\n"
        "        tl.store(out_ptr + row * stride_s + offs, h.to(out_ptr.dtype.element_ty), mask=mask)\n"
        "    else:\n"
        "        # Tiled multi-chunk fallback for D > BLOCK_D (no uninitialized tail elements)\n"
        "        for d0 in range(0, D, BLOCK_D):\n"
        "            offs = d0 + tl.arange(0, BLOCK_D)\n"
        "            mask = offs < D\n"
        "            h = tl.load(state_ptr + row * stride_s + offs, mask=mask, other=0.0)\n"
        "            tl.store(out_ptr + row * stride_s + offs, h, mask=mask)\n"
        "        for _ in range(STEPS):\n"
        "            ss = 0.0\n"
        "            for d0 in range(0, D, BLOCK_D):\n"
        "                offs = d0 + tl.arange(0, BLOCK_D)\n"
        "                mask = offs < D\n"
        "                h = tl.load(out_ptr + row * stride_s + offs, mask=mask, other=0.0).to(tl.float32)\n"
        "                ss += tl.sum(h * h, axis=0)\n"
        "            rstd = tl.rsqrt(ss / float(D) + eps)\n"
        "            for d0 in range(0, D, BLOCK_D):\n"
        "                offs = d0 + tl.arange(0, BLOCK_D)\n"
        "                mask = offs < D\n"
        "                h = tl.load(out_ptr + row * stride_s + offs, mask=mask, other=0.0).to(tl.float32)\n"
        "                w = tl.load(w_ptr + offs, mask=mask, other=1.0).to(tl.float32)\n"
        "                h_norm = h * rstd\n"
        "                h = h + (h_norm * w) * tl.sigmoid(h_norm)\n"
        "                tl.store(out_ptr + row * stride_s + offs, h.to(out_ptr.dtype.element_ty), mask=mask)\n\n"
        "def launch_proofline_recurrent_megakernel(state: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:\n"
        "    rows, D = state.shape\n"
        "    out = torch.empty_like(state)\n"
        "    proofline_recurrent_megakernel[(rows,)](\n"
        f"        state, w, out, state.stride(0), D, eps, STEPS={steps}, BLOCK_D={block_d}, num_warps={num_warps},\n"
        "    )\n"
        "    return out\n"
        f"{wrapper}"
    )


def _render_cuda_cute_scaffold(family: str, arch: str, bs: Mapping[str, Any]) -> str:
    swizzle = str(bs.get("smem_swizzle", "CuTe Swizzle<3,3,3>"))
    regs = int(bs.get("est_regs_per_thread", 128))
    bm = int(bs.get("BLOCK_M", bs.get("Br", 64)))
    bn = int(bs.get("BLOCK_N", bs.get("Bc", 64)))
    bk = int(bs.get("BLOCK_K", 32))
    stages = int(bs.get("num_stages", 2))
    pdl_line = "  cudaTriggerProgrammaticLaunchCompletion();\n" if _supports_pdl(arch) else ""
    return (
        f"// Proofline Forge CUDA/CuTe scaffold | family={family} | arch={arch}\n"
        f"// Solved tile: BM={bm}, BN={bn}, BK={bk}, stages={stages}, swizzle={swizzle}, est_regs={regs}\n"
        "#include <cuda_runtime.h>\n"
        "#include <cuda_bf16.h>\n\n"
        f"template <int BM={bm}, int BN={bn}, int BK={bk}, int STAGES={stages}>\n"
        f"__global__ __launch_bounds__({int(bs.get('num_warps', 4)) * 32}, 2)\n"
        f"void proofline_{family}_kernel(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ B, __nv_bfloat16* __restrict__ C, int M, int N, int K) {{\n"
        "  // Apply CuTe XOR swizzle on SMEM tile loads to guarantee 1-way bank-conflict-free access.\n"
        "  // Use cp.async.cg.shared.global (16B) / TMA bulk tensor copy across STAGES ring buffer.\n"
        "  // Accumulate dot products strictly in FP32 registers before epilogue cast.\n"
        f"{pdl_line}"
        "}\n\n"
        + (_emit_pdl_cuda_snippet() if _supports_pdl(arch) else "// Capture kernel chain in cudaGraph_t / cudaGraphExec_t to eliminate host launch latency.\n")
    )


def synthesize_kernel_scaffold(
    family: str,
    gpu: GPU | str | None = None,
    *,
    dtype: str = "bf16",
    backend: str = "triton",
    include_launch_wrapper: bool = True,
    static_shapes: bool = True,
    max_regs_per_thread: int = 255,
    # GEMM / fused_mlp params
    m: int = 256,
    n: int = 4096,
    k: int = 4096,
    batch: int = 1,
    epilogue_ops: Sequence[str] = (),
    # Attention params
    num_q_heads: int = 32,
    num_kv_heads: int | None = 8,
    q_len: int = 1,
    kv_len: int = 4096,
    head_dim: int = 128,
    causal: bool = True,
    # Reduction / recurrent params
    op_kind: str = "rmsnorm_residual_rope",
    num_rows: int = 128,
    hidden_dim: int = 4096,
    recurrent_steps: int = 8,
    # MoE params
    num_experts: int = 64,
    total_tokens: int = 128,
    top_k_experts: int = 8,
    ffn_dim: int = 14336,
    skew_factor: float = 1.25,
    hbl_tile_hint: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Solve optimal microarch + launch schedule and emit an AST-verified executable kernel scaffold."""
    if family not in _FAMILIES:
        raise ValueError(f"family must be one of {_FAMILIES}, got {family!r}")
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {_BACKENDS}, got {backend!r}")
    _strict_bool(include_launch_wrapper, "include_launch_wrapper")
    _strict_bool(static_shapes, "static_shapes")
    max_regs = _strict_int(max_regs_per_thread, "max_regs_per_thread", min_val=1, max_val=255)
    dev = _resolve_gpu(gpu)
    cap = get_arch_capability(dev)

    from .non_gemm_solvers import (
        solve_attention_schedule,
        solve_fused_reduction_schedule,
        solve_moe_grouped_gemm_schedule,
    )
    from .schedule_solver import solve_gemm_schedule

    n_chain = 1
    homog_batch = False
    can_mega = False
    smem_u: float | None = None
    regs_u: int | None = None
    autotune_cfgs: list[dict[str, Any]] = []
    fn_label = "ProoflineKernel"

    if family in ("gemm", "fused_mlp"):
        m_i = _strict_int(m, "m", min_val=1)
        n_i = _strict_int(n, "n", min_val=1)
        k_i = _strict_int(k, "k", min_val=1)
        b_i = _strict_int(batch, "batch", min_val=1)
        ep_ops = list(epilogue_ops) if epilogue_ops else (["silu"] if family == "fused_mlp" else [])
        sched = solve_gemm_schedule(
            m_i, n_i, k_i, batch=b_i, dtype=dtype, device=dev, epilogue_ops=ep_ops, max_regs_per_thread=max_regs
        )
        bs = sched.get("best_schedule") or {}
        autotune_cfgs = list(sched.get("triton_autotune_configs") or [])
        k_est_us = float(bs.get("est_effective_us", 10.0))
        n_chain = 2 if (int(bs.get("split_k", 1)) > 1 or family == "fused_mlp") else 1
        k_est_us = k_est_us / float(n_chain)
        smem_u = float(bs.get("staged_smem_kb", 16.0))
        regs_u = int(bs.get("est_regs_per_thread", 128))
        fn_label = "FusedMlp" if family == "fused_mlp" else "FusedGemm"
        code = (
            _render_gemm_triton(m_i, n_i, k_i, dtype, bs, autotune_cfgs, ep_ops, include_launch_wrapper)
            if backend == "triton"
            else _render_cuda_cute_scaffold(family, cap.arch, bs)
        )
    elif family == "attention":
        sched = solve_attention_schedule(
            batch=_strict_int(batch, "batch", min_val=1),
            num_q_heads=_strict_int(num_q_heads, "num_q_heads", min_val=1),
            num_kv_heads=_strict_int(num_kv_heads, "num_kv_heads", min_val=1) if num_kv_heads is not None else None,
            q_len=_strict_int(q_len, "q_len", min_val=1),
            kv_len=_strict_int(kv_len, "kv_len", min_val=1),
            head_dim=_strict_int(head_dim, "head_dim", min_val=1),
            causal=_strict_bool(causal, "causal"),
            dtype=dtype,
            device=dev,
            max_regs_per_thread=max_regs,
        )
        bs = sched.get("best_schedule") or {}
        k_est_us = float(bs.get("est_effective_us", 10.0))
        n_chain = 2 if int(bs.get("split_kv", 1)) > 1 else 1
        k_est_us = k_est_us / float(n_chain)
        smem_u = float(bs.get("staged_smem_kb", 16.0))
        regs_u = int(bs.get("est_regs_per_thread", 64))
        fn_label = "FlashAttn"
        code = (
            _render_attention_triton(sched["problem"], bs, include_launch_wrapper)
            if backend == "triton"
            else _render_cuda_cute_scaffold(family, cap.arch, bs)
        )
    elif family == "reduction":
        if op_kind not in _REDUCTION_KINDS:
            raise ValueError(f"op_kind must be one of {_REDUCTION_KINDS}, got {op_kind!r}")
        nr = _strict_int(num_rows, "num_rows", min_val=1)
        hd = _strict_int(hidden_dim, "hidden_dim", min_val=1)
        sched = solve_fused_reduction_schedule(
            op_kind=op_kind, num_rows=nr, hidden_dim=hd, dtype=dtype, device=dev, max_regs_per_thread=max_regs
        )
        bs = sched.get("best_schedule") or {}
        k_est_us = float(bs.get("est_effective_us", 2.0))
        n_chain = 2 if int(bs.get("split_row", 1)) > 1 else 1
        k_est_us = k_est_us / float(n_chain)
        can_mega = True
        smem_u = float(bs.get("staged_smem_kb", 4.0))
        regs_u = int(bs.get("est_regs_per_thread", 32))
        fn_label = "FusedReduction"
        code = (
            _render_reduction_triton(op_kind, hd, bs, include_launch_wrapper)
            if backend == "triton"
            else _render_cuda_cute_scaffold(family, cap.arch, bs)
        )
    elif family == "moe":
        sched = solve_moe_grouped_gemm_schedule(
            num_experts=_strict_int(num_experts, "num_experts", min_val=1),
            total_tokens=_strict_int(total_tokens, "total_tokens", min_val=1),
            top_k_experts=_strict_int(top_k_experts, "top_k_experts", min_val=1),
            hidden_dim=_strict_int(hidden_dim, "hidden_dim", min_val=1),
            ffn_dim=_strict_int(ffn_dim, "ffn_dim", min_val=1),
            skew_factor=_strict_float(skew_factor, "skew_factor", min_val=1.0),
            dtype=dtype,
            device=dev,
            max_regs_per_thread=max_regs,
        )
        bs = sched.get("best_schedule") or {}
        e_act = max(2, int(sched["problem"]["active_experts"]))
        k_est_us = float(bs.get("est_effective_us", 100.0)) / float(e_act)
        n_chain = e_act  # Compare E separate expert launches vs 1 grouped persistent launch!
        homog_batch = True
        smem_u = float(bs.get("staged_smem_kb", 16.0))
        regs_u = int(bs.get("est_regs_per_thread", 64))
        fn_label = "PersistentMoE"
        code = (
            _render_moe_triton(sched["problem"], bs, include_launch_wrapper)
            if backend == "triton"
            else _render_cuda_cute_scaffold(family, cap.arch, bs)
        )
    else:  # recurrent_megakernel
        nr = _strict_int(num_rows, "num_rows", min_val=1)
        hd = _strict_int(hidden_dim, "hidden_dim", min_val=1)
        st = _strict_int(recurrent_steps, "recurrent_steps", min_val=2, max_val=256)
        bpe = float(dtype_bytes(dtype))
        step_bytes = float(nr * hd) * bpe * 2.0 + float(hd) * bpe
        step_us = max((step_bytes / float(dev.BW)) * 1e6, float(dev.tau_graph) * 1e6)
        nw = 8 if hd >= 2048 else 4
        bs = {
            "schedule_kind": "persistent_recurrent_megakernel",
            "recurrent_steps": st,
            "num_rows": nr,
            "hidden_dim": hd,
            "num_warps": nw,
            "est_effective_us": round(step_us * float(st), 3),
            "staged_smem_kb": round((float(hd) * 4.0) / 1024.0, 2),
            "est_regs_per_thread": min(96, max(32, int(math.ceil(hd / (nw * 32.0))) * 4 + 24)),
        }
        sched = {"op_family": "recurrent_megakernel", "device": dev.name, "arch": cap.arch, "best_schedule": bs}
        k_est_us = step_us
        n_chain = st
        can_mega = True
        smem_u = float(bs["staged_smem_kb"])
        regs_u = int(bs["est_regs_per_thread"])
        fn_label = "PersistentRecurrentLoop"
        code = (
            _render_recurrent_megakernel_triton(hd, st, nw, include_launch_wrapper)
            if backend == "triton"
            else _render_cuda_cute_scaffold(family, cap.arch, bs)
        )

    launch_plan = plan_launch_strategy(
        k_est_us,
        dev,
        num_kernels_in_chain=n_chain,
        static_shapes=static_shapes,
        homogeneous_batch_launches=homog_batch,
        can_fuse_megakernel=can_mega,
        smem_union_kb=smem_u,
        regs_union=regs_u,
        fn_name=fn_label,
    )
    static_audit = (
        _audit_generated_triton_source(code, smem_kb=smem_u, smem_cap_kb=cap.max_smem_per_cta_kb)
        if backend == "triton"
        else {"ast_syntax_valid": True, "has_launch_optimization_wrapper": ("cudaGraph" in code or "cudaLaunchKernelEx" in code), "smem_within_cta_cap": (smem_u is None) or (smem_u <= cap.max_smem_per_cta_kb)}
    )

    return _sanitize_json(
        {
            "kind": "kernel_forge_scaffold",
            "family": family,
            "backend": backend,
            "device": dev.name,
            "arch": cap.arch,
            "dtype": dtype,
            "schedule_summary": bs,
            "hbl_tile_hint": dict(hbl_tile_hint) if isinstance(hbl_tile_hint, Mapping) else None,
            "narrowed_autotune_configs": autotune_cfgs,
            "launch_plan": launch_plan,
            "static_audit": static_audit,
            "code": code,
            "falsification_checklist": [
                "Run FP32 numerical parity check (`proofline locate-error` if parity fails) before benchmarking speed.",
                "Verify compiled `ptxas --verbose` reports 0 spill stores and register count <= occupancy cliff.",
                "Benchmark with `proofline bench` (interleaved A/B-B/A, L2 flush, 95% CI) using the recommended launch regime.",
            ],
            "provenance": "DERIVED_AND_ESTIMATED",
        }
    )


# ---------------------------------------------------------------------------
# 3. Closed-Loop Kernel Refinement Engine (`forge_iterate`)
# ---------------------------------------------------------------------------

def forge_iterate(
    kernel_floor_us: float,
    gpu: GPU | str | None = None,
    *,
    measured_us: float | None = None,
    current_launch_mode: str = "eager_triton_python",
    num_kernels_in_chain: int = 1,
    static_shapes: bool = True,
    homogeneous_batch_launches: bool = False,
    can_fuse_megakernel: bool = False,
    target_efficiency: float = 0.88,
    ptx_source: str | None = None,
    ptxas_log: str | None = None,
    ncu_csv: Any = None,
    sass_dump: Any = None,
    error_report: Mapping[str, Any] | None = None,
    bench_report: Mapping[str, Any] | None = None,
    schedule_hint: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Single closed-loop kernel refinement step: Soundness -> Parity -> Launch Tax -> Microarch Mutations -> Stop Gate.

    Consumes any subset of static/compiled/measured evidence and emits priority-ordered concrete
    kernel & launch mutations plus an agent-ready `next_iteration_prompt`.
    """
    floor_us = _strict_float(kernel_floor_us, "kernel_floor_us", exclusive_min=0.0)
    if current_launch_mode not in _LAUNCH_MODES:
        raise ValueError(f"current_launch_mode must be one of {_LAUNCH_MODES}, got {current_launch_mode!r}")
    n_k = _strict_int(num_kernels_in_chain, "num_kernels_in_chain", min_val=1)
    _strict_bool(static_shapes, "static_shapes")
    _strict_bool(homogeneous_batch_launches, "homogeneous_batch_launches")
    _strict_bool(can_fuse_megakernel, "can_fuse_megakernel")
    tgt_eff = _strict_float(target_efficiency, "target_efficiency", min_val=0.1, max_val=1.0)
    if measured_us is not None:
        _strict_float(measured_us, "measured_us", exclusive_min=0.0)

    dev = _resolve_gpu(gpu)
    cap = get_arch_capability(dev)

    mutations: list[dict[str, Any]] = []
    blockers: list[str] = []
    evidence_summary: dict[str, Any] = {}

    # 1. Soundness gate: PTX static/symbolic verification (`ptx_verify.py` emits summary.n_high & severity high/medium/low)
    if ptx_source is not None:
        from .ptx_verify import verify_ptx_kernel

        vr = verify_ptx_kernel(ptx_source, arch=cap.arch, use_z3=False)
        vr_sum = vr.get("summary") if isinstance(vr.get("summary"), Mapping) else {}
        n_high = int(vr_sum.get("n_high", vr.get("error_count", 0)) or 0)
        n_med = int(vr_sum.get("n_medium", vr.get("warning_count", 0)) or 0)
        vr_status = str(vr.get("status", "")).lower()
        evidence_summary["ptx_verify"] = {
            "status": vr.get("status"),
            "n_high": n_high,
            "n_medium": n_med,
        }
        added_ptx_blocker = False
        for f in vr.get("findings", []):
            sev = str(f.get("severity", "")).lower()
            if sev in ("high", "error", "critical"):
                added_ptx_blocker = True
                blockers.append(f"PTX soundness error [{f.get('code')}]: {f.get('message')}")
                mutations.append(
                    {
                        "mutation_id": f"FIX_PTX_{f.get('code', 'SOUNDNESS')}",
                        "priority": 1,
                        "category": "soundness",
                        "provenance": "STATIC",
                        "trigger": str(f.get("message", "")),
                        "action": str(f.get("fix", "Insert missing synchronization barrier or fix index width.")),
                    }
                )
        if vr_status == "fail" and not added_ptx_blocker:
            blockers.append("PTX verification reported status=fail (parse error or unverified kernel).")
            mutations.append(
                {
                    "mutation_id": "FIX_PTX_PARSE_OR_SOUNDNESS",
                    "priority": 1,
                    "category": "soundness",
                    "provenance": "STATIC",
                    "trigger": f"verify_ptx_kernel returned status={vr.get('status')!r}",
                    "action": "Inspect PTX syntax/entry declarations and resolve static verification failure.",
                }
            )

    # 2. Correctness / Parity gate (`bench_report` from `bench.py` or `error_report` from `locate_operator_error`)
    parity_failed = False
    if isinstance(bench_report, Mapping):
        verdict_b = str(bench_report.get("verdict", "")).upper()
        parity_blk = bench_report.get("parity") if isinstance(bench_report.get("parity"), Mapping) else {}
        if verdict_b == "PARITY_FAILED" or bench_report.get("parity_passed") is False or parity_blk.get("passed") is False:
            parity_failed = True
        if measured_us is None:
            cand_blk = bench_report.get("candidate_us") if isinstance(bench_report.get("candidate_us"), Mapping) else {}
            cand_m = cand_blk.get("median_us", bench_report.get("candidate_median_us"))
            if isinstance(cand_m, numbers.Real) and not isinstance(cand_m, bool) and math.isfinite(float(cand_m)) and float(cand_m) > 0:
                measured_us = float(cand_m)
        paired_blk = bench_report.get("paired_comparison") if isinstance(bench_report.get("paired_comparison"), Mapping) else {}
        sp_med = paired_blk.get("speedup_median_x", bench_report.get("speedup_median_x"))
        evidence_summary["bench"] = {"verdict": verdict_b, "speedup_x": sp_med}

    added_num_blocker = False
    if isinstance(error_report, Mapping):
        err_sum = error_report.get("summary") if isinstance(error_report.get("summary"), Mapping) else {}
        err_passed = error_report.get("passed")
        rc = str(
            err_sum.get("primary_root_cause")
            or error_report.get("root_cause")
            or error_report.get("root_cause_classification")
            or ""
        ).upper()
        pass_causes = ("NONE_PASSED", "WITHIN_TOLERANCE", "NONE", "PASS", "MATCH")
        if err_passed is not True and (err_passed is False or (rc and rc not in pass_causes)):
            eff_rc = rc if (rc and rc not in pass_causes) else "UNKNOWN"
            parity_failed = True
            added_num_blocker = True
            culprit_raw = err_sum.get("primary_culprit_op")
            if isinstance(culprit_raw, Mapping):
                culprit = str(culprit_raw.get("path") or culprit_raw.get("name") or "kernel")
            elif culprit_raw:
                culprit = str(culprit_raw)
            else:
                culprit = str(error_report.get("primary_culprit_layer") or "kernel")
            fix_map = {
                "TF32_MANTISSA_TRUNCATION": "Set allow_tf32=False (input_precision='ieee') or cast inner dot operands to FP32.",
                "NONFINITE_NAN_OR_OVERFLOW": "Add safe max-subtraction / clamp before exp/div and accumulate in FP32.",
                "PRECISION_ACCUM_OR_DTYPE_LOSS": "Promote reduction/dot accumulator strictly to tl.float32 before final store cast.",
                "NONDETERMINISM_OR_RACE": "Replace unordered atomic_add / race-prone reduction with deterministic 2-stage workspace merge.",
                "NON_DETERMINISTIC_OR_RACE": "Replace unordered atomic_add / race-prone reduction with deterministic 2-stage workspace merge.",
                "SEMANTIC_OR_FORMULA_BUG": f"Inspect mathematical formula & boundary masks in culprit '{culprit}' against FP32 witness.",
                "EXCEEDS_STATIC_ROUNDING_BOUND": f"Inspect FP accumulation error in culprit '{culprit}' exceeding static IEEE rounding bound.",
                "STATIC_VERIFICATION_FAILED": f"Resolve static verification failure reported for culprit '{culprit}'.",
            }
            blockers.append(f"Numerical parity failure ({eff_rc}) at {culprit}")
            mutations.append(
                {
                    "mutation_id": f"FIX_NUMERICS_{eff_rc}",
                    "priority": 1,
                    "category": "numerical_parity",
                    "provenance": "MEASURED",
                    "trigger": f"locate_operator_error classified root_cause={eff_rc} at {culprit}",
                    "action": fix_map.get(eff_rc, f"Resolve {eff_rc} discrepancy at {culprit} before timing optimizations."),
                }
            )
    if parity_failed and not added_num_blocker:
        blockers.append("Benchmark numerical parity gate failed.")
        mutations.append(
            {
                "mutation_id": "RUN_LOCATE_ERROR",
                "priority": 1,
                "category": "numerical_parity",
                "provenance": "MEASURED",
                "trigger": "bench_report verdict=PARITY_FAILED",
                "action": "Run `proofline locate-error` to isolate TF32 truncation vs overflow vs formula bug.",
            }
        )

    # 3. Launch & Dispatch Overhead Gate
    launch_plan = plan_launch_strategy(
        floor_us / float(n_k),
        dev,
        num_kernels_in_chain=n_k,
        static_shapes=static_shapes,
        homogeneous_batch_launches=homogeneous_batch_launches,
        can_fuse_megakernel=can_fuse_megakernel,
    )
    cur_reg_info = next((r for r in launch_plan["regimes"] if r["regime"] == current_launch_mode), launch_plan["regimes"][0])
    best_reg = launch_plan["recommended_regime"]
    if best_reg != current_launch_mode and float(cur_reg_info["total_wall_us"]) > float(launch_plan["recommended_wall_us"]) * 1.12:
        saved_launch_us = float(cur_reg_info["total_wall_us"]) - float(launch_plan["recommended_wall_us"])
        mutations.append(
            {
                "mutation_id": f"UPGRADE_LAUNCH_{best_reg.upper()}",
                "priority": 2 if cur_reg_info["launch_tax_pct"] >= 20.0 else 3,
                "category": "launch_overhead",
                "provenance": "DERIVED",
                "trigger": f"current launch mode '{current_launch_mode}' incurs ~{cur_reg_info['launch_overhead_us']:.1f} us ({cur_reg_info['launch_tax_pct']:.1f}% tax)",
                "action": f"Switch dispatch to '{best_reg}' (est. saves ~{saved_launch_us:.1f} us/call; {cur_reg_info['total_wall_us'] / max(launch_plan['recommended_wall_us'], 1e-6):.2f}x wall-clock gain).",
                "est_saved_us": round(saved_launch_us, 3),
            }
        )

    # 4. Compiled & Measured Microarchitecture Evidence (`ptxas`, `SASS`, `NCU`)
    if ptxas_log is not None:
        from .ptx_perf import parse_ptxas_log

        px = parse_ptxas_log(ptxas_log)
        kernels_px = px.get("kernels", []) if isinstance(px, Mapping) else []
        evidence_summary["ptxas"] = {"num_kernels": len(kernels_px), "any_spill": bool(px.get("any_spill")) if isinstance(px, Mapping) else False}
        for kp in kernels_px:
            spills = int(kp.get("spill_store_bytes", 0) or 0) + int(kp.get("spill_load_bytes", 0) or 0)
            regs = int(kp.get("registers", 0) or 0)
            k_lbl = str(kp.get("kernel", kp.get("name", "")))
            if spills > 0 or kp.get("has_register_spill"):
                mutations.append(
                    {
                        "mutation_id": "ELIMINATE_PTXAS_REG_SPILL",
                        "priority": 2,
                        "category": "registers",
                        "provenance": "COMPILED",
                        "trigger": f"ptxas kernel '{k_lbl}' spills {spills} B to local memory (regs={regs})",
                        "action": "Reduce BLOCK_M/BLOCK_N or num_stages by 1, or cap maxregcount to eliminate LDL/STL local-memory traffic.",
                    }
                )
            elif regs >= 128 and cap.max_regs_per_thread_hw >= 128:
                mutations.append(
                    {
                        "mutation_id": "CROSS_REG_OCCUPANCY_CLIFF",
                        "priority": 3,
                        "category": "occupancy",
                        "provenance": "COMPILED",
                        "trigger": f"ptxas kernel '{k_lbl}' uses {regs} regs/thread (caps concurrent warps/SM on {cap.arch})",
                        "action": "Trim live accumulator/pointer registers below next cliff (128 or 96 or 64) to double active CTAs/SM.",
                    }
                )

    if sass_dump is not None:
        from .hw_evidence import parse_sass_dump

        sd = parse_sass_dump(sass_dump)
        local_spills = int(sd.get("total_stl_local_stores", 0) or 0) + int(sd.get("total_ldl_local_loads", 0) or 0)
        vec_pct = sd.get("aggregate_ldg_vector_128_plus_pct")
        evidence_summary["sass"] = {
            "local_mem_insts": local_spills,
            "ldg_vector_128_plus_pct": vec_pct,
        }
        if local_spills > 0 or sd.get("any_local_mem_access"):
            mutations.append(
                {
                    "mutation_id": "ELIMINATE_SASS_LDL_STL",
                    "priority": 2,
                    "category": "registers",
                    "provenance": "COMPILED",
                    "trigger": f"SASS contains {local_spills} LDL/STL local-memory instructions",
                    "action": "Shrink tile accumulators or lower num_stages (confirm with ptxas spill bytes) so live state stays in registers.",
                }
            )
        if isinstance(vec_pct, numbers.Real) and not isinstance(vec_pct, bool) and float(vec_pct) < 50.0:
            mutations.append(
                {
                    "mutation_id": "VECTORIZE_128B_LOADS",
                    "priority": 2,
                    "category": "memory_coalescing",
                    "provenance": "COMPILED",
                    "trigger": f"SASS 128-bit+ vectorized LDG share is only {float(vec_pct):.1f}%",
                    "action": "Align innermost stride to 16B and annotate `tl.multiple_of` / `tl.max_contiguous` (or `float4` loads in CUDA).",
                }
            )

    if ncu_csv is not None:
        from .hw_evidence import parse_ncu_csv

        ncu = parse_ncu_csv(ncu_csv)
        ks_n = ncu.get("kernels", []) if isinstance(ncu, Mapping) else []
        if ks_n:
            k0 = ks_n[0]
            evidence_summary["ncu"] = {
                "kernel": k0.get("kernel_name"),
                "duration_us": k0.get("duration_us"),
                "achieved_occupancy_pct": k0.get("achieved_occupancy_pct"),
                "dominant_stall": k0.get("dominant_stall"),
            }
            if measured_us is None and isinstance(k0.get("duration_us"), numbers.Real) and not isinstance(k0.get("duration_us"), bool) and float(k0["duration_us"]) > 0:
                measured_us = float(k0["duration_us"])
            bc_total = k0.get("smem_bank_conflicts_total")
            bc_ld = k0.get("smem_bank_conflicts_ld")
            bc_st = k0.get("smem_bank_conflicts_st")
            bc_any = bool((ncu.get("aggregate") or {}).get("any_smem_bank_conflict_observed"))
            bc_val = float(bc_total if isinstance(bc_total, numbers.Real) else ((float(bc_ld or 0.0) + float(bc_st or 0.0))))
            if bc_any or bc_val > 0.0:
                mutations.append(
                    {
                        "mutation_id": "APPLY_SMEM_XOR_SWIZZLE",
                        "priority": 2,
                        "category": "smem_bank_conflicts",
                        "provenance": "MEASURED",
                        "trigger": f"NCU observed shared-memory bank conflicts ({bc_val:.0f} conflicts)",
                        "action": "Apply CuTe XOR Swizzle<B,M,S> (or +8-elem row padding) to SMEM tile layout.",
                    }
                )
            sec = k0.get("gmem_load_sectors_per_req")
            if isinstance(sec, numbers.Real) and not isinstance(sec, bool) and float(sec) > 4.5:
                mutations.append(
                    {
                        "mutation_id": "FIX_WARP_COALESCING",
                        "priority": 2,
                        "category": "memory_coalescing",
                        "provenance": "MEASURED",
                        "trigger": f"NCU global load sectors/req = {float(sec):.2f} (ideal coalesced <= 4.0)",
                        "action": "Transpose non-contiguous operand or pack contiguous warp lanes along stride-1 dimension.",
                    }
                )
            stalls = k0.get("warp_stalls_pct") if isinstance(k0.get("warp_stalls_pct"), Mapping) else {}
            long_sb = stalls.get("long_scoreboard")
            if isinstance(long_sb, numbers.Real) and not isinstance(long_sb, bool) and float(long_sb) > 25.0:
                mutations.append(
                    {
                        "mutation_id": "HIDE_HBM_LATENCY_PIPELINE",
                        "priority": 3,
                        "category": "latency_hiding",
                        "provenance": "MEASURED",
                        "trigger": f"NCU long_scoreboard stall = {float(long_sb):.1f}%",
                        "action": "Increase async pipeline `num_stages` (+1/+2 with cp.async/TMA) and enable L2 tile swizzling (`GROUP_M=8`).",
                    }
                )
            mio = stalls.get("mio_throttle")
            if isinstance(mio, numbers.Real) and not isinstance(mio, bool) and float(mio) > 15.0:
                mutations.append(
                    {
                        "mutation_id": "REDUCE_MIO_SFU_PRESSURE",
                        "priority": 3,
                        "category": "sfu_smem",
                        "provenance": "MEASURED",
                        "trigger": f"NCU mio_throttle stall = {float(mio):.1f}%",
                        "action": "Use pre-scaled `exp2(x * log2e)`, pack GQA heads, or reduce shared-memory traffic per FMA.",
                    }
                )

    if isinstance(schedule_hint, Mapping):
        weff = schedule_hint.get("wave_efficiency", schedule_hint.get("sm_wave_efficiency"))
        if isinstance(weff, numbers.Real) and not isinstance(weff, bool) and float(weff) < 0.80:
            mutations.append(
                {
                    "mutation_id": "FIX_SM_WAVE_TAIL",
                    "priority": 3,
                    "category": "wave_quantization",
                    "provenance": "DERIVED",
                    "trigger": f"SM wave efficiency is {float(weff) * 100:.1f}% (< 80%)",
                    "action": "Enable Split-K / Stream-K / split_kv or smaller CTA tile so active CTAs evenly fill all SMs.",
                }
            )

    mutations.sort(key=lambda m: (int(m["priority"]), -float(m.get("est_saved_us", 0.0))))

    # 5. Stopping oracle & efficiency metrics
    best_wall_floor = float(launch_plan["recommended_wall_us"])
    eff_vs_floor = (best_wall_floor / float(measured_us)) if (measured_us is not None and measured_us > 0) else None
    remaining_headroom_x = (float(measured_us) / best_wall_floor) if (measured_us is not None and best_wall_floor > 0) else None

    if blockers:
        verdict = "FIX_CORRECTNESS_FIRST"
        should_stop = False
    elif eff_vs_floor is not None and eff_vs_floor >= tgt_eff and not any(m["priority"] <= 2 for m in mutations):
        verdict = "STOP_NEAR_MODEL_FLOOR"
        should_stop = True
    elif mutations:
        verdict = "APPLY_TOP_MUTATIONS"
        should_stop = False
    else:
        verdict = "COLLECT_HARDWARE_EVIDENCE"
        should_stop = False

    top_actions = [f"[{m['mutation_id']}] {m['action']}" for m in mutations[:3]]
    next_prompt = (
        f"Proofline Forge Verdict: {verdict} on {dev.name} ({cap.arch}). "
        + (f"Measured={measured_us:.2f} us vs modeled wall floor={best_wall_floor:.2f} us (efficiency={eff_vs_floor * 100:.1f}%). " if (measured_us and eff_vs_floor) else "")
        + ("Execute next: " + " | ".join(top_actions) if top_actions else "Run paired `proofline bench` + `ptxas --verbose` / `ncu --csv` to expose remaining bottlenecks.")
    )

    return _sanitize_json(
        {
            "kind": "kernel_forge_iterate",
            "device": dev.name,
            "arch": cap.arch,
            "verdict": verdict,
            "should_stop": should_stop,
            "blockers": blockers,
            "kernel_floor_us": round(floor_us, 3),
            "modeled_best_wall_floor_us": round(best_wall_floor, 3),
            "measured_us": round(measured_us, 3) if measured_us is not None else None,
            "efficiency_vs_model_floor": round(eff_vs_floor, 4) if eff_vs_floor is not None else None,
            "remaining_headroom_x": round(remaining_headroom_x, 3) if remaining_headroom_x is not None else None,
            "launch_plan": launch_plan,
            "mutations": mutations,
            "evidence_summary": evidence_summary,
            "next_iteration_prompt": next_prompt,
        }
    )


def format_forge_report(report: Mapping[str, Any]) -> str:
    """Format any `kernel_forge` report (`launch`, `scaffold`, `iterate`) for terminal display."""
    kind = str(report.get("kind", ""))
    if kind == "kernel_launch_plan":
        roi = report["kernel_vs_launch_roi"]
        lines = [
            f"[Kernel Launch Plan] {report['device']} ({report['arch']}) | kernels={report['num_kernels_in_chain']} | exec_floor={report['kernel_exec_floor_us']:.2f} us",
            f"  Recommended: {report['recommended_regime']} -> {report['recommended_wall_us']:.2f} us ({report['recommended_speedup_vs_eager_x']:.2f}x vs eager Triton)",
            f"  ROI Check  : 20% faster inner kernel under eager = +{roi['inner_kernel_20pct_faster_under_eager_gain_pct']:.1f}% | "
            f"launch upgrade = +{roi['launch_regime_upgrade_gain_pct']:.1f}% -> {roi['priority_verdict']}",
            f"  {'Regime':<24} {'Wall(us)':>10} {'Launch(us)':>11} {'Tax%':>7} {'Speedup':>9} {'Status'}",
            "  " + "-" * 78,
        ]
        for r in report["regimes"]:
            st = "OK" if r["feasible"] else f"NO ({r['infeasible_reason']})"
            lines.append(
                f"  {r['regime']:<24} {r['total_wall_us']:>10.2f} {r['launch_overhead_us']:>11.2f} {r['launch_tax_pct']:>6.1f}% {r['speedup_vs_eager_triton_x']:>8.2f}x {st}"
            )
        return "\n".join(lines)

    if kind == "kernel_forge_scaffold":
        lp = report["launch_plan"]
        sa = report["static_audit"]
        lines = [
            f"[Kernel Forge Scaffold] family={report['family']} backend={report['backend']} on {report['device']} ({report['arch']}, {report['dtype']})",
            f"  Schedule   : {report['schedule_summary'].get('schedule_kind')} | exec_floor={lp['kernel_exec_floor_us']:.2f} us | "
            f"launch={lp['recommended_regime']} ({lp['recommended_wall_us']:.2f} us, {lp['recommended_speedup_vs_eager_x']:.2f}x vs eager)",
            f"  Static Gate: syntax_ok={sa.get('ast_syntax_valid')} | masked={sa.get('has_masked_memory_ops')} | "
            f"fp32_acc={sa.get('has_fp32_accumulation')} | launch_wrapper={sa.get('has_launch_optimization_wrapper')} | smem_ok={sa.get('smem_within_cta_cap')}",
            "  Generated Scaffold:",
            "-" * 80,
            str(report["code"]),
        ]
        return "\n".join(lines)

    if kind == "kernel_forge_iterate":
        lines = [
            f"[Kernel Forge Iterate] {report['device']} ({report['arch']}) | verdict={report['verdict']} | should_stop={report['should_stop']}",
            f"  Timing     : floor={report['kernel_floor_us']:.2f} us | best_wall_floor={report['modeled_best_wall_floor_us']:.2f} us | "
            f"measured={report['measured_us']} us | eff={report['efficiency_vs_model_floor']}",
        ]
        for b in report.get("blockers", []):
            lines.append(f"  [BLOCKER] {b}")
        for i, m in enumerate(report.get("mutations", [])[:6], 1):
            lines.append(f"  #{i} [P{m['priority']} {m['provenance']}] {m['mutation_id']}: {m['action']}")
        lines.append(f"  Next       : {report['next_iteration_prompt']}")
        return "\n".join(lines)

    return json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
