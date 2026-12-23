"""Launches for kernel_forge."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from proofline._native import dispatch
from proofline._utils import sanitize_json as _sanitize_json
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.compiler.forge.common import _resolve_gpu
from proofline.compiler.forge.policy import (
    BACKENDS,
    HOSTS,
    LAUNCH,
    Backend,
    Host,
    LaunchPolicy,
)
from proofline.config import current_config, effective_settings, load_config, to_plain
from proofline.hardware.arch_specs import ArchCapability, get_arch_capability
from proofline.hardware.devices import GPU, GPU_PRESETS


def _supports_pdl(arch: str) -> bool:
    """Consult the configured Programmatic Dependent Launch architecture list."""
    return str(arch).lower() in LAUNCH["default"].pdl_archs


# Public compatibility constants describe the shipped catalog. Each request resolves
# the actual cross product once per immutable configuration, including extensions.
_builtin = load_config(discover=False)
HOST_LANGS: tuple[str, ...] = tuple(_builtin.catalog("launch_hosts"))
DEVICE_BACKENDS: tuple[str, ...] = tuple(_builtin.catalog("launch_backends"))


StackOptions = tuple[tuple[str, str, Host, Backend], ...]
PreparedStacks = tuple[StackOptions, dispatch.StackCatalog]


def _prepare_stacks(pairs: StackOptions) -> PreparedStacks:
    return pairs, dispatch.StackCatalog(BACKENDS[LAUNCH["default"].baseline_backend], pairs)


def _stack_options() -> PreparedStacks:
    return _prepare_stacks(
        tuple((h, b, host, backend) for h, host in HOSTS.items() for b, backend in BACKENDS.items())
    )


def _select_stacks(stacks: Sequence[tuple[str, str]]) -> PreparedStacks:
    result: list[tuple[str, str, Host, Backend]] = []
    for host, backend in stacks:
        if host not in HOSTS or backend not in BACKENDS:
            raise ValueError(f"Unknown host/device stack: {host!r}, {backend!r}")
        result.append((host, backend, HOSTS[host], BACKENDS[backend]))
    return _prepare_stacks(tuple(result))


def _target(dev: GPU, cap: ArchCapability, policy: LaunchPolicy, pdl: bool) -> dispatch.LaunchTarget:
    return dispatch.LaunchTarget(
        dev.eager_tau * 1e6,
        dev.tau_graph * 1e6,
        dev.tau_grid_sync_us,
        cap.max_smem_per_cta_kb,
        cap.max_regs_per_thread_hw,
        dev.vendor in policy.graph_vendors or dev.arch.startswith(policy.graph_prefixes),
        pdl,
    )


def _launch_inputs(
    dev: GPU, python_us: float | None = None, cpp_us: float | None = None
) -> tuple[dispatch.LaunchTarget, dispatch.LaunchPolicy]:
    policy: LaunchPolicy = LAUNCH["default"]
    cap: ArchCapability = get_arch_capability(dev)
    return _target(dev, cap, policy, _supports_pdl(cap.arch)), dispatch.LaunchPolicy(
        policy.triton_python_wrapper_us if python_us is None else python_us,
        policy.cpp_aot_wrapper_us if cpp_us is None else cpp_us,
        policy.node_step_factor,
        policy.cpp_eager_factor,
        policy.bucket_copy_us,
        policy.pdl_drain_factor,
        policy.group_descriptor_us,
        policy.persistent_sync_us,
        policy.launch_tax_pct,
        policy.joint_tax_pct,
        policy.roi_ratio,
    )


_STACK_BARRIERS: dict[str, str | None] = {
    "": None,
    "static_gpu": "Graph replay requires a static GPU workload",
    "pdl": "PDL requires a supported architecture and at least two dependent kernels",
}


def compare_host_device_stacks(
    kernel_est_us: float,
    gpu: GPU | str | None = None,
    *,
    num_kernels_in_chain: int | None = None,
    static_shapes: bool = True,
    is_compute_bound: bool = True,
    dtype: str | None = None,
    work_bytes: float | None = None,
    work_flops: float | None = None,
    stacks: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Estimate a serial chain from ideal per-kernel GPU time and optional work per kernel.

    CPU uses the configured reference device. Without explicit work, infer equivalent work
    from the selected GPU roof. Excludes compilation, capture and transfers.
    """
    options: dict[str, Any] = effective_settings("forge")
    gpu = options["stack_gpu"] if gpu is None else gpu
    num_kernels_in_chain = options["kernels"] if num_kernels_in_chain is None else num_kernels_in_chain
    dtype = options["dtype"] if dtype is None else dtype
    dev = _resolve_gpu(gpu)
    base = _strict_float(kernel_est_us, "kernel_est_us", min_val=0.0)
    n = _strict_int(num_kernels_in_chain, "num_kernels_in_chain", min_val=1)
    _strict_bool(static_shapes, "static_shapes")
    _strict_bool(is_compute_bound, "is_compute_bound")
    size = 0 if work_bytes is None else _strict_float(work_bytes, "work_bytes", min_val=0.0)
    ops = 0 if work_flops is None else _strict_float(work_flops, "work_flops", min_val=0.0)
    policy: LaunchPolicy = LAUNCH["default"]
    cpu = GPU_PRESETS[policy.cpu_preset]
    pairs, catalog = (
        _select_stacks(stacks) if stacks is not None else current_config().memoize(_stack_options)
    )
    winner, ranked = catalog.compare(
        _target(dev, get_arch_capability(dev), policy, _supports_pdl(dev.arch)),
        base,
        n,
        static_shapes,
        is_compute_bound,
        size,
        ops,
        dev.BW,
        dev.peak_flops(dtype),
        cpu.BW,
        cpu.peak_flops(dtype),
    )
    rows: list[dict[str, Any]] = []
    finite: bool = True
    for ordinal, barrier, tau, efficiency, body, overlap, total, speedup in ranked:
        host, backend, _, _ = pairs[ordinal]
        rows.append(
            {
                "host_lang": host,
                "device_backend": backend,
                "feasible": not barrier,
                "reason": _STACK_BARRIERS[barrier],
                "dispatch_us_per_kernel": tau,
                "dispatch_provenance": "ESTIMATED",
                "backend_efficiency": efficiency,
                "efficiency_provenance": "ESTIMATED",
                "device_us_per_kernel": body,
                "overlap_us": overlap,
                "total_wall_us": None if barrier else total,
                "speedup_vs_eager": speedup,
            }
        )
        finite &= (
            math.isfinite(total)
            and math.isfinite(body)
            and math.isfinite(overlap)
            and math.isfinite(speedup or 0.0)
            and math.isfinite(tau)
        )
    report: dict[str, Any] = {
        "kind": "host_device_stack_comparison",
        "device": dev.name,
        "arch": dev.arch,
        "provenance": "ESTIMATED_WITH_CALIBRATION_ANCHORS",
        "calibration_anchors": to_plain(policy.anchors),
        "num_kernels_in_chain": n,
        "dtype": dtype,
        "rows": rows,
        "recommended_stack": rows[0].copy() if winner is not None else None,
        "rust_vs_cpp_note": "Rust and C++ AOT hosts have near-parity launch costs. CUDA/CuTe can target SM70 "
        "mma.sync and newer TMA, wgmma or tcgen05 where available. Rust PTX may lag ISA access. "
        "CPU SIMD parity assumes eliminated bounds checks and comparable restrict/LLVM noalias.",
        "rewrite_roi_note": f"Speedups use Python eager + {policy.baseline_backend} as baseline. Compare hosts at fixed backend "
        "before rewriting kernels. Overlap is a configured fraction of the shorter launch/body per edge. "
        "CPU execution assumes resident data. Excludes transfers, compilation and capture.",
    }
    return report if finite and isinstance(dtype, str) else _sanitize_json(report)


def format_host_device_report(report: Mapping[str, Any]) -> str:
    """Render feasible timings and explain unavailable stack combinations."""
    lines = [
        f"{report['device']} ({report['arch']}) | {report['provenance']}",
        "Host                   Backend          Wall (us)   vs eager",
    ]
    for row in report["rows"]:
        ratio: float | None = row["speedup_vs_eager"]
        speedup: str = "n/a" if ratio is None else f"{ratio:.2f}x"
        timing = f"{row['total_wall_us']:9.2f}   {speedup}" if row["feasible"] else row["reason"]
        lines.append(f"{row['host_lang']:<22} {row['device_backend']:<16} {timing}")
    lines.extend([report["rust_vs_cpp_note"], report["rewrite_roi_note"]])
    return "\n".join(lines)


def _emit_cuda_graph_wrapper(fn_name: str, static_shapes: bool) -> str:
    bucket_note = (
        "# Dynamic shapes detected: bucket sequence/batch dims to powers-of-2 or multiples of 64 before capture."
        if not static_shapes
        else "# Static shapes confirmed: zero host dispatch overhead after initial capture."
    )
    return (
        f"{bucket_note}\n"
        f"class {fn_name}GraphRunner:\n"
        '    """Low-overhead CUDA Graph launcher with static I/O slots & shape-bucket cache."""\n'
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


_REGIMES: tuple[tuple[str, str], ...] = (
    (
        "eager_triton_python",
        "Baseline Python/Triton eager launch; high CPU arg-packing overhead for short kernels.",
    ),
    (
        "eager_cpp_aot_launcher",
        "Compiled C++ / Triton AOT / torch.compile C++ wrapper; dynamic-shape friendly.",
    ),
    (
        "cuda_graph_capture",
        "Captures static/bucketed kernel chain into 1 GPU replay; eliminates Python/driver dispatch.",
    ),
    (
        "pdl_cuda_graph_chain",
        "Hopper/Blackwell PDL overlaps consumer preamble with producer epilogue across grid barriers.",
    ),
    (
        "grouped_single_launch",
        "Coalesces N homogeneous expert/batch launches into 1 persistent descriptor-driven grid.",
    ),
    (
        "persistent_megakernel",
        "Single persistent CTA grid eliminates all inter-kernel launches & global grid-drain barriers.",
    ),
)


def _reason(
    barrier: str,
    mode: str,
    cap: ArchCapability,
    dev: GPU,
    smem_union_kb: float | None,
    regs_union: int | None,
) -> str | None:
    if not barrier:
        return None
    if barrier == "sync":
        return "host-device sync (.item() / CPU control flow) breaks CUDA Graph capture"
    if barrier == "graph":
        return f"CUDA/HIP Graph capture not applicable to vendor={dev.vendor}"
    if barrier == "pdl":
        return f"Programmatic Dependent Launch is disabled for {cap.arch} in the launch policy"
    if barrier == "single":
        if mode == "persistent_megakernel":
            return "single kernel already has zero inter-kernel launches"
        return "PDL only applies to chains of >= 2 dependent kernels"
    if barrier == "homogeneous":
        return "applies to >=2 homogeneous parallel launches (e.g. per-expert MoE / batched small GEMMs)"
    if barrier == "persistent":
        return "operator chain not marked persistent-megakernel eligible"
    if barrier == "shared":
        return f"SMEM union {smem_union_kb:.1f} KiB exceeds {cap.arch} CTA limit {cap.max_smem_per_cta_kb:.0f} KiB"
    if barrier == "registers":
        return f"register union {regs_union} exceeds {cap.arch} limit {cap.max_regs_per_thread_hw}/thread"
    raise ValueError(f"Unknown launch barrier: {barrier}")


def plan_launch_strategy(
    kernel_est_us: float,
    gpu: GPU | str | None = None,
    *,
    num_kernels_in_chain: int | None = None,
    static_shapes: bool = True,
    has_host_sync: bool = False,
    homogeneous_batch_launches: bool = False,
    can_fuse_megakernel: bool = False,
    smem_union_kb: float | None = None,
    regs_union: int | None = None,
    triton_python_wrapper_us: float | None = None,
    cpp_aot_wrapper_us: float | None = None,
    fn_name: str = "OptimizedKernel",
) -> dict[str, Any]:
    """Price inner-kernel runtime jointly with 6 real GPU launch/dispatch regimes.

    Compares eager Triton Python dispatch, C++/AOT launcher, CUDA Graph capture,
    Hopper/Blackwell Programmatic Dependent Launch (PDL), grouped single-launch coalescing,
    and persistent megakernel fusion — reporting exact launch tax and ROI vs inner-kernel tuning.
    """
    options: dict[str, Any] = effective_settings("forge")
    num_kernels_in_chain = options["kernels"] if num_kernels_in_chain is None else num_kernels_in_chain
    k_us = _strict_float(kernel_est_us, "kernel_est_us", min_val=0.0)
    n_k = _strict_int(num_kernels_in_chain, "num_kernels_in_chain", min_val=1)
    _strict_bool(static_shapes, "static_shapes")
    _strict_bool(has_host_sync, "has_host_sync")
    _strict_bool(homogeneous_batch_launches, "homogeneous_batch_launches")
    _strict_bool(can_fuse_megakernel, "can_fuse_megakernel")
    policy: LaunchPolicy = LAUNCH["default"]
    py_ovh: float = (
        policy.triton_python_wrapper_us
        if triton_python_wrapper_us is None
        else _strict_float(triton_python_wrapper_us, "triton_python_wrapper_us", min_val=0.0)
    )
    cpp_ovh: float = (
        policy.cpp_aot_wrapper_us
        if cpp_aot_wrapper_us is None
        else _strict_float(cpp_aot_wrapper_us, "cpp_aot_wrapper_us", min_val=0.0)
    )
    if smem_union_kb is not None:
        _strict_float(smem_union_kb, "smem_union_kb", min_val=0.0)
    if regs_union is not None:
        _strict_int(regs_union, "regs_union", min_val=1, max_val=512)

    dev = _resolve_gpu(gpu)
    cap = get_arch_capability(dev)
    target, launch_policy = _launch_inputs(dev, py_ovh, cpp_ovh)
    best_index, total, dominates, kernel_gain, launch_gain, priority, estimates = dispatch.plan_launch(
        target,
        launch_policy,
        k_us,
        n_k,
        static_shapes,
        has_host_sync,
        homogeneous_batch_launches,
        can_fuse_megakernel,
        smem_union_kb,
        regs_union,
    )
    regimes: list[dict[str, Any]] = [
        {
            "regime": name,
            "feasible": not barrier,
            "infeasible_reason": _reason(barrier, name, cap, dev, smem_union_kb, regs_union),
            "total_wall_us": wall,
            "kernel_exec_us": total,
            "launch_overhead_us": overhead,
            "launch_tax_pct": tax,
            "speedup_vs_eager_triton_x": speedup,
            "notes": notes,
        }
        for (name, notes), (barrier, wall, overhead, tax, speedup) in zip(_REGIMES, estimates, strict=True)
    ]
    best: dict[str, Any] = regimes[best_index]
    graph_ok: bool = regimes[2]["feasible"]
    wrapper_code = (
        _emit_pdl_cuda_snippet()
        if best["regime"] == "pdl_cuda_graph_chain"
        else (
            _emit_cuda_graph_wrapper(fn_name, static_shapes)
            if graph_ok
            else "# Use C++ / Triton AOT launcher to bypass Python dispatch."
        )
    )

    report: dict[str, Any] = {
        "kind": "kernel_launch_plan",
        "device": dev.name,
        "arch": cap.arch,
        "num_kernels_in_chain": n_k,
        "kernel_exec_floor_us": total,
        "eager_launch_tax_pct": regimes[0]["launch_tax_pct"],
        "launch_dominates_eager": dominates,
        "recommended_regime": best["regime"],
        "recommended_wall_us": best["total_wall_us"],
        "recommended_speedup_vs_eager_x": best["speedup_vs_eager_triton_x"],
        "kernel_vs_launch_roi": {
            "inner_kernel_20pct_faster_under_eager_gain_pct": kernel_gain,
            "launch_regime_upgrade_gain_pct": launch_gain,
            "priority_verdict": priority,
        },
        "regimes": regimes,
        "wrapper_code": wrapper_code,
        "provenance": "DERIVED_AND_ESTIMATED",
    }
    # All fields are normalized primitives. Keep the recursive sanitizer for
    # overflow of finite inputs (e.g. extreme sweep points), outside the hot path.
    if all(math.isfinite(x) for x in (total, kernel_gain, launch_gain)) and all(
        math.isfinite(row["total_wall_us"]) and math.isfinite(row["speedup_vs_eager_triton_x"])
        for row in regimes
    ):
        return report
    return _sanitize_json(report)
