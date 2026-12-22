"""
理论时延下界，前向与训练都算。

基于统一的 FakeTensor/Meta `ComputeDAG` 单趟追踪器（零显存开销、不修改调用方模型、支持动态控制流与自定义算子）：
    T_stage    每阶段理想融合 + 硬件峰谷 + 最小核延迟 = Σ_s max(W_s/F, Q_s/B, τ_graph)
    T_abs      跨层持久核下界 = max(W_tot/F, Q_min_io/B, τ_graph)
    T_eager    按实际 GPU kernel 发射的未融合参考 = T_stage + n_kernels * τ_eager
"""

from __future__ import annotations

from typing import Any

import torch

from proofline.graph import meter as torch_meter
from proofline.graph.custom_ops import materialize_meta_inputs
from proofline.graph.phase import Phase
from proofline.graph.stages import default_gpu, native, stage_machine, stage_policy
from proofline.graph.trace import require_complete_report


def __getattr__(name: str) -> float:
    # Preserve public timing constants while allowing per-request device overrides.
    if name == "MIN_KERNEL":
        return default_gpu().tau_graph
    if name == "DISPATCH_EAGER":
        return default_gpu().eager_tau
    raise AttributeError(name)


def _resolve_machine(
    example_input: Any,
    peak_flops: float | None,
    peak_bandwidth: float | None,
    gpu: Any = None,
    dtype: Any = None,
    min_kernel: float | None = None,
) -> tuple[native.Machine, torch.dtype, Any]:
    dt: torch.dtype
    if dtype is not None:
        dt = torch_meter._parse_dtype(dtype)
    elif torch.is_tensor(example_input) and example_input.is_floating_point():
        dt = example_input.dtype
    else:
        dt = torch.float32

    device: Any = gpu if gpu is not None else default_gpu()
    explicit: bool = peak_flops is not None and peak_bandwidth is not None
    throughput: float = peak_flops if peak_flops is not None else device.peak_flops(dtype or dt)
    bandwidth: float = peak_bandwidth if peak_bandwidth is not None else device.BW
    cache_device: Any = device if gpu is not None or (peak_flops is None and peak_bandwidth is None) else None
    step: float | None = min_kernel if explicit else getattr(device, "tau_graph", min_kernel)
    if explicit and step is None:
        step = default_gpu().tau_graph
    return stage_machine(cache_device, throughput, bandwidth, step), dt, device


def trace_stages(
    model: torch.nn.Module,
    example_input: Any,
    *,
    dtype: Any = None,
    custom_ops: Any = None,
    custom_modules: Any = None,
) -> list[tuple[float, float]]:
    """返回 [(W, Q), ...]，每个融合阶段的 (FLOPs, HBM 字节)。"""
    dt: torch.dtype = (
        torch_meter._parse_dtype(dtype)
        if dtype is not None
        else (example_input.dtype if torch.is_tensor(example_input) else torch.float32)
    )
    res: dict[str, Any] = torch_meter.analyze(
        model,
        example_input,
        default_gpu(),
        dtype=dtype or dt,
        quiet=True,
        custom_ops=custom_ops,
        custom_modules=custom_modules,
    )
    require_complete_report(res)
    return [(float(w), float(q)) for w, q in res["stages"]]


def theoretical_min(
    model: torch.nn.Module,
    example_input: Any,
    peak_flops: float | None = None,
    peak_bandwidth: float | None = None,
    phase: str = "forward",
    min_kernel: float | None = None,
    gpu: Any = None,
    dtype: Any = None,
) -> tuple[float, int]:
    """理论最短时延（秒）。phase: 'forward' | 'train'."""
    machine: native.Machine
    dt: torch.dtype
    device: Any
    machine, dt, device = _resolve_machine(
        example_input, peak_flops, peak_bandwidth, gpu=gpu, dtype=dtype, min_kernel=min_kernel
    )
    mode: Phase = Phase.parse(phase)
    report: dict[str, Any] = torch_meter.analyze(model, example_input, device, dtype=dtype or dt)
    require_complete_report(report)
    costs: list[tuple[float, float]] = report["stages"]
    estimate: native.Estimate = native.evaluate_phase(costs, machine, stage_policy(), 0, 0, 0)
    return (estimate.forward if mode is Phase.FORWARD else estimate.train), len(costs)


def no_fusion_min(
    n_ops: int,
    peak_flops: float | None = None,
    peak_bandwidth: float | None = None,
    W: float = 0.0,
    Q: float = 0.0,
    per_kernel: float | None = None,
) -> float:
    """不融合时的最短时延：每个算子各占一次 kernel。"""
    from proofline._native import hardware

    return hardware.score(
        W,
        Q,
        n_ops,
        default_gpu().F if peak_flops is None else peak_flops,
        default_gpu().BW if peak_bandwidth is None else peak_bandwidth,
        default_gpu().tau_graph if per_kernel is None else per_kernel,
    )


def count_ops(model: torch.nn.Module, example_input: Any) -> int:
    """数出真实运行的 aten 算子数量（含动态分支）。"""
    dt: torch.dtype = example_input.dtype if torch.is_tensor(example_input) else torch.float32
    res: dict[str, Any] = torch_meter.analyze(model, example_input, default_gpu(), dtype=dt, quiet=True)
    require_complete_report(res)
    return int(res["n_kernels"])


def phase_report(
    model: torch.nn.Module,
    example_input: Any,
    peak_flops: float | None = None,
    peak_bandwidth: float | None = None,
    gpu: Any = None,
    dtype: Any = None,
    custom_ops: Any = None,
    custom_modules: Any = None,
) -> dict[str, Any]:
    """报告前向与训练一步的理论最短时延、瓶颈与算术强度。

    同时兼容两种调用：
      1) phase_report(model, x, peak_flops, peak_bandwidth)
      2) phase_report(model, x, gpu=default_gpu(), dtype="bf16")
    """
    machine: native.Machine
    dt: torch.dtype
    device: Any
    machine, dt, device = _resolve_machine(example_input, peak_flops, peak_bandwidth, gpu=gpu, dtype=dtype)
    report: dict[str, Any] = torch_meter.analyze(
        model,
        example_input,
        device,
        dtype=dtype or dt,
        custom_ops=custom_ops,
        custom_modules=custom_modules,
    )
    require_complete_report(report)
    costs: list[tuple[float, float]] = report["stages"]
    inputs: tuple[Any, Any] = materialize_meta_inputs(example_input, dt)
    in_out: float = 2.0 * sum(
        t.numel() * (report["act_bytes_per_elem"] if t.is_floating_point() else t.element_size())
        for t in torch_meter._iter_tensors(inputs)
    )
    param_bytes_dt: float = sum(
        p.numel() * (report["weight_bytes_per_elem"] if p.is_floating_point() else p.element_size())
        for p in model.parameters()
    )
    estimate: native.Estimate = native.evaluate_phase(
        costs,
        machine,
        stage_policy(),
        report["Q_min_io_MB"] * 1e6,
        param_bytes_dt,
        in_out,
    )
    fwd: float = estimate.forward
    train: float = estimate.train

    return {
        "理论最短_前向_秒": fwd,
        "理论最短_训练一步_秒": train,
        "绝对极限_前向_秒": estimate.floor,
        "融合阶段数": len(costs),
        "反向增加的倍数": (train - fwd) / fwd if fwd else float("inf"),
        "前向占比": fwd / train if train else 0.0,
        "约束瓶颈": estimate.binding,
        "算术强度_FLOP_per_B": estimate.intensity,
        "计算量_GFLOP": estimate.work / 1e9,
        "融合访存_MB": estimate.fused_bytes / 1e6,
        "跟踪路径": "unified_dag",
        "dtype": report["dtype"],
        "l2_resident": estimate.resident,
        "working_set_mb": estimate.working_set / 1e6,
        "l2_capacity_mb": machine.cache_capacity / 1e6,
        "T_l2_resident_us": estimate.cached_forward * 1e6,
        "T_l2_resident_abs_us": estimate.cached_floor * 1e6,
        "unique_param_bytes": param_bytes_dt,
        "total_param_bytes": param_bytes_dt,
        "param_reuse_factor": 1.0,
    }


def print_phase_report(report: dict[str, Any]) -> None:
    print(
        "显式模型下的理论最短时延（{}，追踪={}）".format(report.get("dtype", "fp32"), report.get("跟踪路径", "unified_dag"))
    )
    print("  前向推理      : %10.1f 微秒" % (report["理论最短_前向_秒"] * 1e6))
    print("  训练一步      : %10.1f 微秒" % (report["理论最短_训练一步_秒"] * 1e6))
    if "绝对极限_前向_秒" in report:
        print("  跨层持久核下界: %10.1f 微秒" % (report["绝对极限_前向_秒"] * 1e6))
    if report.get("l2_resident"):
        print(
            "  L2常驻稳态下界: {:10.1f} 微秒 (working_set={:.2f} MB <= L2={:.1f} MB, abs={:.1f} us)".format(
                report["T_l2_resident_us"],
                report["working_set_mb"],
                report["l2_capacity_mb"],
                report.get("T_l2_resident_abs_us", report["T_l2_resident_us"]),
            )
        )
    print(
        "  （反向约为前向 {:.1f} 倍 | 融合阶段 {:d} | 瓶颈 {} | {:.2f} GFLOP / {:.1f} MB | AI={:.1f} FLOP/B）".format(
            report["反向增加的倍数"],
            report["融合阶段数"],
            report.get("约束瓶颈", "-"),
            report.get("计算量_GFLOP", 0.0),
            report.get("融合访存_MB", 0.0),
            report.get("算术强度_FLOP_per_B", 0.0),
        )
    )


def exact_phase_report(
    model: torch.nn.Module,
    example_input: Any,
    gpu: Any = None,
    dtype: Any = None,
    phase: str = "train_store",
    input_requires_grad: bool = False,
    prove_z3: bool = True,
) -> dict[str, Any]:
    """基于精确反向传播 DAG（dX 关键路径 vs dW 旁路、Hong-Kung SRAM I/O）与 Z3 形式化证明的严格下界报告。"""
    from proofline.graph import autodiff_bounds, formal_prover

    g = gpu or default_gpu()
    dt: Any = dtype if dtype is not None else (
        example_input.dtype if torch.is_tensor(example_input) else torch.float32
    )
    dag = autodiff_bounds.dag_from_torch_module(
        model, example_input, dtype=dt, gpu=g, input_requires_grad=input_requires_grad
    )
    ev = autodiff_bounds.evaluate_dag_bounds(dag, g, phase=phase)
    z3_cert = formal_prover.prove_lower_bound_z3(dag, g, phase=phase) if prove_z3 else None
    return {"eval": ev, "z3": z3_cert, "dag": dag}
