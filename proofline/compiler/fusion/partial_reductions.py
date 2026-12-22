"""Publish deterministic merge kernels and dataflow for attention gradients."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from proofline._native.attention_backward import Reduction
from proofline.compiler.fusion.contracts import KernelContract, _fmt_mb, _fmt_shape
from proofline.compiler.fusion.policy import fits_l2


@dataclass(frozen=True, slots=True)
class PartialGradient:
    """One FP32 partial tensor and its destination slice or gradient."""

    operand: str
    label: str
    shape: list[int]
    size: float
    fan_in: int
    output: str


@dataclass(frozen=True, slots=True)
class GradientReductions:
    """Own consistent storage, work and edge accounting across Q, K/V and mask merges."""

    owner: KernelContract
    source: str
    native_baseline: bool
    dtype: str
    l2_bytes: float
    smem_limit_kb: float
    registers: int
    register_limit: int
    occupancy: float
    warps: int
    kernels: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    work: dict[str, dict[str, float]]
    producers: dict[str, Any]

    def emit(
        self,
        *,
        name: str,
        title: str,
        operator: str,
        partials: Sequence[PartialGradient],
        reduction: Reduction,
        tile: dict[str, Any],
        notes: list[str],
        error_kind: str,
        error_source: str,
        reduction_len: int,
        ctas: int | None = None,
        allocation: dict[str, Any] | None = None,
    ) -> None:
        adds, traffic, duration_us = (
            reduction.adds,
            reduction.traffic,
            reduction.duration_us,
        )
        # Native SDPA has the same reduction obligation; the decomposed
        # reference already charges its gradients through the original ops.
        base_us: float = duration_us if self.native_baseline else 0.0
        base_bytes: float = traffic if self.native_baseline else 0.0
        fwd: str = self.owner.kernel_id
        contract: KernelContract = KernelContract(
            kernel_id=name,
            title=f"FlashAttention {title} ({fwd})",
            backend=f"triton_{operator}",
            op_ids=list(self.owner.op_ids),
            op_names=[f"flash_attention_{operator}"],
            inputs=[
                f"{p.label}_part {_fmt_shape(p.shape)} fp32 ({_fmt_mb(p.size)})"
                for p in partials
            ],
            outputs=[p.output for p in partials],
            tile_config={
                **tile,
                "reduction_strategy": "deterministic_partial_sum",
                "uses_global_atomic_add": False,
                "num_warps": self.warps,
                **({"ctas": ctas} if ctas is not None else {}),
                "emitted_cotangent_tids": [],
                **(
                    {"packed_output_allocation": allocation}
                    if allocation is not None
                    else {}
                ),
            },
            smem_limit_kb=self.smem_limit_kb,
            est_regs_per_thread=self.registers,
            est_occupancy_pct=round(self.occupancy, 1),
            register_spill_risk="high"
            if self.registers > self.register_limit
            else "low",
            hbm_bytes_unfused=base_bytes,
            hbm_bytes_fused=traffic,
            W_GFLOP=round(adds / 1e9, 4),
            T_unfused_us=round(base_us, 3),
            T_fused_us=round(duration_us, 3),
            notes=notes,
            fp_error_bound={
                "status": "unavailable",
                "kind": error_kind,
                "dtype": self.dtype,
                "accum_dtype": "fp32",
                "reduction_len": reduction_len,
                "atomic_writers": 1,
                "reason": f"downstream merge of uncertified {error_source} partials",
            },
        )
        self.kernels.append(
            {
                **asdict(contract),
                "pass_type": "backward",
                "bwd_role": "grad_accum",
                "critical_path": True,
                "overlappable_with": None,
                "fwd_kernel_id": fwd,
            }
        )
        self.work[name] = {
            "w_tc": 0.0,
            "w_alu": adds,
            "w_sfu": 0.0,
            "w_tc_unfused": 0.0,
            "w_alu_unfused": adds if self.native_baseline else 0.0,
            "w_sfu_unfused": 0.0,
            "hbm_fused": traffic,
            "hbm_unfused": base_bytes,
            "t_fused_us": duration_us,
            "t_unfused_us": base_us,
        }
        part: PartialGradient
        for part in partials:
            self.producers[part.operand.lower()] = name
            self.edges.append(
                {
                    "src_kernel": self.source,
                    "dst_kernel": name,
                    "tensor_id": f"{part.label}_part_{fwd}",
                    "fwd_tensor_id": f"{fwd}_{part.operand}",
                    "shape": part.shape,
                    "bytes": round(part.size),
                    "bytes_MB": round(part.size / 1e6, 4),
                    "l2_resident": fits_l2(part.size, self.l2_bytes),
                    "is_skip_bypass": False,
                    "fan_in_count": part.fan_in,
                    "grad_accum_fused": False,
                    "saved_hbm_passes": 0,
                    "saved_hbm_MB": 0.0,
                }
            )
