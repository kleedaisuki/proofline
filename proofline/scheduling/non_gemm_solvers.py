"""Public scheduling entry points and compatibility aliases for earlier module paths."""

from typing import TYPE_CHECKING

from proofline.scheduling.attention import (  # noqa: F401
    _audit_smem_matrix_layout,
    _solve_attention_schedule_impl,
    solve_attention_schedule,
)
from proofline.scheduling.attention_cost import (
    _dominant_stage_binding as _dominant_stage_binding,
)
from proofline.scheduling.causal_tiles import (  # noqa: F401
    _causal_qblock_kv_counts,
    _causal_qblock_kv_tile_exact,
    _exact_causal_active_pairs,
    _floor_sum,
    _stage1_paired_pigeonhole_work_floor,
    _stage1_pigeonhole_work_floor,
    _stage2_pigeonhole_merge_floor,
)
from proofline.scheduling.expert_routing import (  # noqa: F401
    _build_routing_counts,
    _validate_routing_conservation,
)
from proofline.scheduling.moe import (  # noqa: F401
    _solve_moe_grouped_gemm_schedule_impl,
    solve_moe_grouped_gemm_schedule,
)
from proofline.scheduling.non_gemm_common import (  # noqa: F401
    _admit,
    _assert_finite_json,
    _require_bool,
    _require_str,
    _resolve_gpu,
    _safe_float,
    _safe_fsum,
    _safe_int_ratio,
    _sm_load_balance_eff,
    _strip_private,
    _validate_device_numbers,
)
from proofline.scheduling.reduction import (  # noqa: F401
    _compute_occupancy_verified_capacity_limits,
    _persistent_reg_elems_per_thread,
    _solve_fused_reduction_schedule_impl,
    _vec_width_candidates,
    row_operations,
    solve_fused_reduction_schedule,
)

if TYPE_CHECKING:
    VALID_REDUCTION_OPS: tuple[str, ...]


def __getattr__(name: str) -> tuple[str, ...]:
    # Preserve the tuple-valued compatibility export without snapshotting it on import.
    if name == "VALID_REDUCTION_OPS":
        return row_operations()
    raise AttributeError(name)


__all__ = [
    "solve_attention_schedule",
    "solve_fused_reduction_schedule",
    "solve_moe_grouped_gemm_schedule",
    "VALID_REDUCTION_OPS",
]
