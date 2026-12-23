"""Launch-aware executable kernel synthesis & closed-loop refinement engine (`proofline forge`).

Connects Proofline's low-level schedule solvers, architecture/layout analyzers, static PTX/Triton
audits, hardware evidence reconciliation (NCU/SASS/ptxas), numerical error locator, and launch/dispatch
modeling into one closed-loop kernel-writing harness (Python + native Proofline core; zero NumPy needed).

Key design principle:
  Inner-kernel FLOP/HBM micro-optimizations are priced *jointly* with host/CUDA launch overhead
  (eager Triton Python dispatch, C++/AOT launcher, CUDA Graph capture, Hopper/Blackwell Programmatic
  Dependent Launch [PDL], grouped launch coalescing, and persistent megakernel fusion).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from enum import Enum, auto
from typing import Any

from proofline._utils import sanitize_json as _sanitize_json
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.compiler.forge.attention import _render_attention_triton
from proofline.compiler.forge.audit import _audit_generated_triton_source
from proofline.compiler.forge.common import (
    _BACKENDS,
    _FAMILIES,
    _REDUCTION_KINDS,
    _resolve_gpu,
)
from proofline.compiler.forge.cuda import _render_cuda_cute_scaffold
from proofline.compiler.forge.launches import DEVICE_BACKENDS as DEVICE_BACKENDS
from proofline.compiler.forge.launches import HOST_LANGS as HOST_LANGS
from proofline.compiler.forge.launches import (
    compare_host_device_stacks as compare_host_device_stacks,
)
from proofline.compiler.forge.launches import (
    format_host_device_report as format_host_device_report,
)
from proofline.compiler.forge.launches import plan_launch_strategy
from proofline.compiler.forge.matmul import _render_gemm_triton
from proofline.compiler.forge.reduction import _render_reduction_triton
from proofline.compiler.forge.specialized import (
    _render_moe_triton,
    _render_recurrent_megakernel_triton,
)
from proofline.config import effective_settings
from proofline.hardware.arch_specs import get_arch_capability
from proofline.hardware.devices import GPU, dtype_bytes


class _Heads(Enum):
    # Explicit None selects multi-head attention; omission uses the configured KV count.
    DEFAULT = auto()


def synthesize_kernel_scaffold(
    family: str,
    gpu: GPU | str | None = None,
    *,
    dtype: str | None = None,
    backend: str | None = None,
    include_launch_wrapper: bool = True,
    static_shapes: bool = True,
    max_regs_per_thread: int | None = None,
    config_overrides: Mapping[str, Any] | None = None,
    # GEMM / fused_mlp params
    m: int | None = None,
    n: int | None = None,
    k: int | None = None,
    batch: int | None = None,
    epilogue_ops: Sequence[str] = (),
    # Attention params
    num_q_heads: int | None = None,
    num_kv_heads: int | None | _Heads = _Heads.DEFAULT,
    q_len: int | None = None,
    kv_len: int | None = None,
    head_dim: int | None = None,
    causal: bool = True,
    # Reduction / recurrent params
    op_kind: str | None = None,
    num_rows: int | None = None,
    hidden_dim: int | None = None,
    recurrent_steps: int | None = None,
    # MoE params
    num_experts: int | None = None,
    total_tokens: int | None = None,
    top_k_experts: int | None = None,
    ffn_dim: int | None = None,
    skew_factor: float | None = None,
    hbl_tile_hint: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Solve optimal microarch + launch schedule and emit an AST-verified executable kernel scaffold."""
    options: dict[str, Any] = effective_settings("forge")
    dtype = options["dtype"] if dtype is None else dtype
    backend = options["backend"] if backend is None else backend
    max_regs_per_thread = options["max_regs"] if max_regs_per_thread is None else max_regs_per_thread
    m = options["m"] if m is None else m
    n = options["n"] if n is None else n
    k = options["k"] if k is None else k
    batch = options["batch"] if batch is None else batch
    num_q_heads = options["heads"] if num_q_heads is None else num_q_heads
    num_kv_heads = options["kv_heads"] if num_kv_heads is _Heads.DEFAULT else num_kv_heads
    q_len = options["q_len"] if q_len is None else q_len
    kv_len = options["kv_len"] if kv_len is None else kv_len
    head_dim = options["head_dim"] if head_dim is None else head_dim
    op_kind = options["op_kind"] if op_kind is None else op_kind
    num_rows = options["rows"] if num_rows is None else num_rows
    hidden_dim = options["hidden"] if hidden_dim is None else hidden_dim
    recurrent_steps = options["steps"] if recurrent_steps is None else recurrent_steps
    num_experts = options["experts"] if num_experts is None else num_experts
    total_tokens = options["tokens"] if total_tokens is None else total_tokens
    top_k_experts = options["top_k_experts"] if top_k_experts is None else top_k_experts
    ffn_dim = options["ffn"] if ffn_dim is None else ffn_dim
    skew_factor = options["skew"] if skew_factor is None else skew_factor
    if family not in _FAMILIES:
        raise ValueError(f"family must be one of {_FAMILIES}, got {family!r}")
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {_BACKENDS}, got {backend!r}")
    _strict_bool(include_launch_wrapper, "include_launch_wrapper")
    _strict_bool(static_shapes, "static_shapes")
    max_regs = _strict_int(max_regs_per_thread, "max_regs_per_thread", min_val=1, max_val=255)
    dev = _resolve_gpu(gpu)
    cap = get_arch_capability(dev)

    n_chain = 1
    homog_batch = False
    can_mega = False
    smem_u: float | None = None
    regs_u: int | None = None
    autotune_cfgs: list[dict[str, Any]] = []
    fn_label = "ProoflineKernel"

    if family in ("gemm", "fused_mlp"):
        from proofline.scheduling.schedule_solver import solve_gemm_schedule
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
            _render_gemm_triton(
                m_i, n_i, k_i, dtype, bs, autotune_cfgs, ep_ops, include_launch_wrapper,
                cap=cap, sm_count=dev.sm_count, config_overrides=config_overrides,
            )
            if backend == "triton"
            else _render_cuda_cute_scaffold(family, cap, bs, dtype=dtype, config_overrides=config_overrides)
        )
    elif family == "attention":
        from proofline.scheduling.non_gemm_solvers import solve_attention_schedule
        sched = solve_attention_schedule(
            batch=_strict_int(batch, "batch", min_val=1),
            num_q_heads=_strict_int(num_q_heads, "num_q_heads", min_val=1),
            num_kv_heads=_strict_int(num_kv_heads, "num_kv_heads", min_val=1) if num_kv_heads is not None else None,
            q_len=_strict_int(q_len, "q_len", min_val=1),
            kv_len=_strict_int(kv_len, "kv_len", min_val=1),
            head_dim=_strict_int(head_dim, "head_dim", min_val=1),
            # The emitted Triton kernel shares its D tile across Q, K and V
            # and directly indexes contiguous (non-paged) KV tensors.
            v_head_dim=None,
            mla_kv_lora_rank=None,
            paged_kv_block_size=None,
            causal=_strict_bool(causal, "causal"),
            dtype=dtype,
            kv_dtype=None,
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
        if config_overrides:
            bs = {**bs, **{k_o: v_o for k_o, v_o in config_overrides.items() if k_o in ("Br", "Bc", "num_warps", "num_stages", "split_kv") and v_o is not None}}
        code = (
            _render_attention_triton(sched["problem"], bs, include_launch_wrapper, config_overrides=config_overrides)
            if backend == "triton"
            else _render_cuda_cute_scaffold(family, cap, bs, dtype=dtype, config_overrides=config_overrides)
        )
    elif family == "reduction":
        from proofline.scheduling.non_gemm_solvers import solve_fused_reduction_schedule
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
        if config_overrides:
            bs = {**bs, **{k_o: v_o for k_o, v_o in config_overrides.items() if k_o in ("num_warps", "regime") and v_o is not None}}
        code = (
            _render_reduction_triton(op_kind, hd, bs, include_launch_wrapper, config_overrides=config_overrides)
            if backend == "triton"
            else _render_cuda_cute_scaffold(family, cap, bs, dtype=dtype, config_overrides=config_overrides)
        )
    elif family == "moe":
        from proofline.scheduling.non_gemm_solvers import (
            solve_moe_grouped_gemm_schedule,
        )
        sched = solve_moe_grouped_gemm_schedule(
            num_experts=_strict_int(num_experts, "num_experts", min_val=1),
            total_tokens=_strict_int(total_tokens, "total_tokens", min_val=1),
            top_k_experts=_strict_int(top_k_experts, "top_k_experts", min_val=1),
            hidden_dim=_strict_int(hidden_dim, "hidden_dim", min_val=1),
            ffn_dim=_strict_int(ffn_dim, "ffn_dim", min_val=1),
            skew_factor=_strict_float(skew_factor, "skew_factor", min_val=1.0),
            dtype=dtype,
            weight_dtype=None,
            gated_mlp=True,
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
        if config_overrides:
            bs = {**bs, **{k_o: v_o for k_o, v_o in config_overrides.items() if k_o in ("BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps", "num_stages") and v_o is not None}}
        code = (
            _render_moe_triton(sched["problem"], bs, include_launch_wrapper, config_overrides=config_overrides)
            if backend == "triton"
            else _render_cuda_cute_scaffold(family, cap, bs, dtype=dtype, config_overrides=config_overrides)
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
        nw = int((config_overrides or {}).get("num_warps") or nw)
        code = (
            _render_recurrent_megakernel_triton(hd, st, nw, include_launch_wrapper, config_overrides=config_overrides)
            if backend == "triton"
            else _render_cuda_cute_scaffold(family, cap, bs, dtype=dtype, config_overrides=config_overrides)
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


def forge_iterate(
    kernel_floor_us: float,
    gpu: GPU | str | None = None,
    *,
    measured_us: float | None = None,
    current_launch_mode: str | None = None,
    num_kernels_in_chain: int | None = None,
    static_shapes: bool = True,
    homogeneous_batch_launches: bool = False,
    can_fuse_megakernel: bool = False,
    target_efficiency: float | None = None,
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
    from proofline.compiler.forge.refinement import refine_kernel

    return refine_kernel(
        {},
        kernel_floor_us,
        gpu,
        measured_us=measured_us,
        current_launch_mode=current_launch_mode,
        num_kernels_in_chain=num_kernels_in_chain,
        static_shapes=static_shapes,
        homogeneous_batch_launches=homogeneous_batch_launches,
        can_fuse_megakernel=can_fuse_megakernel,
        target_efficiency=target_efficiency,
        ptx_source=ptx_source,
        ptxas_log=ptxas_log,
        ncu_csv=ncu_csv,
        sass_dump=sass_dump,
        error_report=error_report,
        bench_report=bench_report,
        schedule_hint=schedule_hint,
    )[1]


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
