"""Launches for kernel_forge."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from proofline._native import launch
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
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU, GPU_PRESETS


def _supports_pdl(arch: str) -> bool:
    """Consult the configured Programmatic Dependent Launch architecture list."""
    return str(arch).lower() in LAUNCH["default"].pdl_archs


# Public compatibility constants describe the shipped catalog. Each request resolves
# the actual cross product once per immutable configuration, including extensions.
_builtin = load_config(discover=False)
HOST_LANGS: tuple[str, ...] = tuple(_builtin.catalog("launch_hosts"))
DEVICE_BACKENDS: tuple[str, ...] = tuple(_builtin.catalog("launch_backends"))


def _stack_options() -> tuple[tuple[str, str, Host, Backend], ...]:
    return tuple((h, b, host, backend) for h, host in HOSTS.items() for b, backend in BACKENDS.items())


def _select_stacks(stacks: Sequence[tuple[str, str]]) -> list[tuple[str, str, Host, Backend]]:
    result: list[tuple[str, str, Host, Backend]] = []
    for host, backend in stacks:
        if host not in HOSTS or backend not in BACKENDS:
            raise ValueError(f"Unknown host/device stack: {host!r}, {backend!r}")
        result.append((host, backend, HOSTS[host], BACKENDS[backend]))
    return result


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
    graph: float = dev.tau_graph * 1e6
    eager: float = dev.eager_tau * 1e6
    pdl: bool = _supports_pdl(dev.arch)

    def roof_us(device: GPU) -> float:
        return 1e6 * max(size / device.BW, ops / device.peak_flops(dtype))

    gpu_us: float = max(base, roof_us(dev))
    ratio: float = dev.peak_flops(dtype) / cpu.peak_flops(dtype) if is_compute_bound else dev.BW / cpu.BW
    cpu_us: float = roof_us(cpu) if size or ops else base * ratio
    reference: float = BACKENDS[policy.baseline_backend].efficiency(is_compute_bound, pdl)
    baseline: float = n * (eager + gpu_us / reference)
    pairs = _select_stacks(stacks) if stacks is not None else current_config().memoize(_stack_options)
    rows: list[dict[str, Any]] = []
    candidates: list[tuple[float, float, float, float]] = []
    for host, backend, dispatch, engine in pairs:
        reason: str | None = None
        if dispatch.replay and (engine.cpu or not static_shapes):
            reason = "Graph replay requires a static GPU workload"
        elif dispatch.pdl and (not pdl or n < 2):
            reason = "PDL requires a supported architecture and at least two dependent kernels"
        tau: float = dispatch.cost(engine.cpu, eager, graph, static_shapes)
        efficiency: float = engine.efficiency(is_compute_bound, pdl)
        candidates.append(
            (tau, cpu_us if engine.cpu else gpu_us, efficiency, dispatch.overlap if not reason else 0.0)
        )
        rows.append(
            {
                "host_lang": host,
                "device_backend": backend,
                "feasible": reason is None,
                "reason": reason,
                "dispatch_us_per_kernel": tau,
                "dispatch_provenance": "ESTIMATED",
                "backend_efficiency": efficiency,
                "efficiency_provenance": "ESTIMATED",
            }
        )
    finite: bool = math.isfinite(baseline)
    for row, (body, overlap, total) in zip(rows, launch.stack_costs(n, candidates), strict=True):
        row.update(
            device_us_per_kernel=body,
            overlap_us=overlap,
            total_wall_us=total if row["feasible"] else None,
            speedup_vs_eager=baseline / total if row["feasible"] and total else None,
        )
        finite &= (
            math.isfinite(total)
            and math.isfinite(body)
            and math.isfinite(overlap)
            and math.isfinite(row["speedup_vs_eager"] or 0.0)
        )
    rows.sort(key=lambda r: r["total_wall_us"] if r["feasible"] else math.inf)
    report: dict[str, Any] = {
        "kind": "host_device_stack_comparison",
        "device": dev.name,
        "arch": dev.arch,
        "provenance": "ESTIMATED_WITH_CALIBRATION_ANCHORS",
        "calibration_anchors": to_plain(policy.anchors),
        "num_kernels_in_chain": n,
        "dtype": dtype,
        "rows": rows,
        "recommended_stack": rows[0].copy() if rows and rows[0]["feasible"] else None,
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
    tau_eager_us = float(dev.eager_tau) * 1e6
    tau_graph_us = float(dev.tau_graph) * 1e6
    grid_drain_us: float = float(dev.tau_grid_sync_us)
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
            mega_reason = (
                f"register union {regs_union} exceeds {cap.arch} limit {cap.max_regs_per_thread_hw}/thread"
            )

    node_step_us: float = policy.node_step_factor * tau_graph_us
    per_call_cpp: float = max(tau_graph_us, tau_eager_us * policy.cpp_eager_factor, cpp_ovh)
    per_call_eager: float = max(per_call_cpp, tau_eager_us, py_ovh)

    graph_ok = (not has_host_sync) and (
        dev.vendor in policy.graph_vendors or dev.arch.startswith(policy.graph_prefixes)
    )
    graph_reason = None
    if has_host_sync:
        graph_reason = "host-device sync (.item() / CPU control flow) breaks CUDA Graph capture"
    elif not graph_ok:
        graph_reason = f"CUDA/HIP Graph capture not applicable to vendor={dev.vendor}"
    graph_copy_ovh: float = policy.bucket_copy_us if not static_shapes else 0.0
    supports_pdl: bool = _supports_pdl(cap.arch)
    pdl_ok: bool = graph_ok and supports_pdl and (n_k >= 2)
    pdl_reason = None
    if not supports_pdl:
        pdl_reason = f"Programmatic Dependent Launch is disabled for {cap.arch} in the launch policy"
    elif n_k < 2:
        pdl_reason = "PDL only applies to chains of >= 2 dependent kernels"
    elif not graph_ok:
        pdl_reason = graph_reason
    grouped_ok = homogeneous_batch_launches and (n_k >= 2)
    grouped_reason = (
        None
        if grouped_ok
        else "applies to >=2 homogeneous parallel launches (e.g. per-expert MoE / batched small GEMMs)"
    )
    replay: float = tau_graph_us if graph_ok else per_call_cpp
    # Lower the six policies into one first/recurrent/step/drain/extra cost algebra.
    stream_step: float = node_step_us if k_us > 0 else 0.0
    costs: list[float] = launch.chain_costs(
        k_us,
        n_k,
        [
            (per_call_eager, per_call_eager, stream_step, grid_drain_us, 0.0),
            (per_call_cpp, per_call_cpp, stream_step, grid_drain_us, 0.0),
            (tau_graph_us, 0.0, node_step_us, grid_drain_us, graph_copy_ovh),
            (tau_graph_us, 0.0, node_step_us, policy.pdl_drain_factor * grid_drain_us, graph_copy_ovh),
            (replay, 0.0, 0.0, 0.0, policy.group_descriptor_us),
            (replay, 0.0, 0.0, policy.persistent_sync_us, 0.0),
        ],
    )
    eager_launch_exposed: float = costs[0]
    eager_wall: float = total_kernel_exec_us + eager_launch_exposed

    def _entry(mode: str, launch_ovh: float, feasible: bool, reason: str | None, note: str) -> dict[str, Any]:
        wall: float = total_kernel_exec_us + launch_ovh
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
            costs[0],
            True,
            None,
            "Baseline Python/Triton eager launch; high CPU arg-packing overhead for short kernels.",
        ),
        _entry(
            "eager_cpp_aot_launcher",
            costs[1],
            True,
            None,
            "Compiled C++ / Triton AOT / torch.compile C++ wrapper; dynamic-shape friendly.",
        ),
        _entry(
            "cuda_graph_capture",
            costs[2],
            graph_ok,
            graph_reason,
            "Captures static/bucketed kernel chain into 1 GPU replay; eliminates Python/driver dispatch.",
        ),
        _entry(
            "pdl_cuda_graph_chain",
            costs[3],
            pdl_ok,
            pdl_reason,
            "Hopper/Blackwell PDL overlaps consumer preamble with producer epilogue across grid barriers.",
        ),
        _entry(
            "grouped_single_launch",
            costs[4],
            grouped_ok,
            grouped_reason,
            "Coalesces N homogeneous expert/batch launches into 1 persistent descriptor-driven grid.",
        ),
        _entry(
            "persistent_megakernel",
            costs[5],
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
        "kernel_exec_floor_us": round(total_kernel_exec_us, 3),
        "eager_launch_tax_pct": eager_tax_pct,
        "launch_dominates_eager": bool(eager_tax_pct >= policy.launch_tax_pct),
        "recommended_regime": best["regime"],
        "recommended_wall_us": best["total_wall_us"],
        "recommended_speedup_vs_eager_x": best["speedup_vs_eager_triton_x"],
        "kernel_vs_launch_roi": {
            "inner_kernel_20pct_faster_under_eager_gain_pct": round(gain_inner_20pct, 2),
            "launch_regime_upgrade_gain_pct": round(gain_launch_opt, 2),
            "priority_verdict": (
                "FIX_LAUNCH_FIRST"
                if gain_launch_opt > gain_inner_20pct * policy.roi_ratio
                else (
                    "JOINT_LAUNCH_AND_KERNEL"
                    if eager_tax_pct >= policy.joint_tax_pct
                    else "FOCUS_INNER_KERNEL"
                )
            ),
        },
        "regimes": regimes,
        "wrapper_code": wrapper_code,
        "provenance": "DERIVED_AND_ESTIMATED",
    }
    # All fields are normalized primitives. Keep the recursive sanitizer for
    # overflow of finite inputs (e.g. extreme sweep points), outside the hot path.
    if all(
        math.isfinite(x) for x in (*costs, total_kernel_exec_us, gain_inner_20pct, gain_launch_opt)
    ) and all(
        math.isfinite(row["total_wall_us"]) and math.isfinite(row["speedup_vs_eager_triton_x"])
        for row in regimes
    ):
        return report
    return _sanitize_json(report)
