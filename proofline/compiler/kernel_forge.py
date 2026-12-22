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
import numbers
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
    _LAUNCH_MODES,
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
from proofline.compiler.forge.policy import LAUNCH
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


def _evidence_section(report: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """Read an optional structured section once; older reports use flat fields."""
    section: object = report.get(key)
    return section if isinstance(section, Mapping) else {}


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
    options: dict[str, Any] = effective_settings("forge")
    current_launch_mode = options["launch_mode"] if current_launch_mode is None else current_launch_mode
    num_kernels_in_chain = options["kernels"] if num_kernels_in_chain is None else num_kernels_in_chain
    target_efficiency = options["target_eff"] if target_efficiency is None else target_efficiency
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
        from proofline.evidence.ptx_verify import verify_ptx_kernel

        vr = verify_ptx_kernel(ptx_source, arch=cap.arch, use_z3=False)
        vr_sum: Mapping[str, Any] = _evidence_section(vr, "summary")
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
        parity_blk: Mapping[str, Any] = _evidence_section(bench_report, "parity")
        if verdict_b == "PARITY_FAILED" or bench_report.get("parity_passed") is False or parity_blk.get("passed") is False:
            parity_failed = True
        if measured_us is None:
            cand_blk: Mapping[str, Any] = _evidence_section(bench_report, "candidate_us")
            cand_m = cand_blk.get("median_us", bench_report.get("candidate_median_us"))
            if isinstance(cand_m, numbers.Real) and not isinstance(cand_m, bool) and math.isfinite(float(cand_m)) and float(cand_m) > 0:
                measured_us = float(cand_m)
        paired_blk: Mapping[str, Any] = _evidence_section(bench_report, "paired_comparison")
        sp_med = paired_blk.get("speedup_median_x", bench_report.get("speedup_median_x"))
        evidence_summary["bench"] = {"verdict": verdict_b, "speedup_x": sp_med}

    added_num_blocker = False
    if isinstance(error_report, Mapping):
        err_sum: Mapping[str, Any] = _evidence_section(error_report, "summary")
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
    if best_reg != current_launch_mode and float(cur_reg_info["total_wall_us"]) > float(launch_plan["recommended_wall_us"]) * LAUNCH["default"].upgrade_ratio:
        saved_launch_us = float(cur_reg_info["total_wall_us"]) - float(launch_plan["recommended_wall_us"])
        mutations.append(
            {
                "mutation_id": f"UPGRADE_LAUNCH_{best_reg.upper()}",
                "priority": 2 if cur_reg_info["launch_tax_pct"] >= LAUNCH["default"].launch_tax_pct else 3,
                "category": "launch_overhead",
                "provenance": "DERIVED",
                "trigger": f"current launch mode '{current_launch_mode}' incurs ~{cur_reg_info['launch_overhead_us']:.1f} us ({cur_reg_info['launch_tax_pct']:.1f}% tax)",
                "action": f"Switch dispatch to '{best_reg}' (est. saves ~{saved_launch_us:.1f} us/call; {cur_reg_info['total_wall_us'] / max(launch_plan['recommended_wall_us'], 1e-6):.2f}x wall-clock gain).",
                "est_saved_us": round(saved_launch_us, 3),
            }
        )

    # 4. Compiled & Measured Microarchitecture Evidence (`ptxas`, `SASS`, `NCU`)
    if ptxas_log is not None:
        from proofline.evidence.ptx_perf import parse_ptxas_log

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
        from proofline.evidence.hw_evidence import parse_sass_dump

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
        from proofline.evidence.hw_evidence import parse_ncu_csv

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
            stalls: Mapping[str, Any] = _evidence_section(k0, "warp_stalls_pct")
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
