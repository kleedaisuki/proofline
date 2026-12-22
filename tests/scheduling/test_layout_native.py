"""Cross-check physical layout kernels against observable address sets."""

from __future__ import annotations

from itertools import product
from typing import Any

import pytest
from proofline.layout_analyzer import (
    _simulate_smem_bank_conflict_way,
    _validate_cute_swizzle_for_tile,
    analyze_smem_bank_conflicts,
    analyze_warp_coalescing,
    max_legal_vector_width,
)

from proofline.config import ConfigError, use_config


def test_coalescing_matches_materialized_memory_footprint() -> None:
    step: int
    eb: int
    sector: int
    start: int
    lanes: int = 37
    for step, eb, sector, start in product(
        (-(10**30), -3, 0, 1, 2, 8), (1, 3, 8, 24), (4, 17, 32), (-3, 0, 31)
    ):
        report: dict[str, Any] = analyze_warp_coalescing(
            (lanes,),
            (step,),
            eb,
            warp_size=lanes,
            sector_bytes=sector,
            base_offset_bytes=start,
        )
        touched: set[int] = {
            start + lane * step * eb + byte
            for lane in range(lanes)
            for byte in range(eb)
        }
        assert report["unique_bytes"] == len(touched)
        assert report["sectors_touched"] == len({addr // sector for addr in touched})

    vector: dict[str, Any] = analyze_warp_coalescing(
        (31,), (1,), 4, vector_elems=4, base_offset_bytes=-1
    )
    assert vector["active_lanes"] == 7
    assert vector["tail_elems_requiring_separate_op"] == 3
    assert vector["sectors_touched"] == 5


def test_vector_alignment_with_symbolic_extents() -> None:
    length: int = (1 << 100) + 1
    vec: dict[str, Any] = max_legal_vector_width((2, length), (-length, 1), 2)
    assert vec["max_vec_bytes"] == 2
    assert vec["recommended_inner_pad_to"] == length + 7
    assert not vec["tma_16b_aligned"]
    assert vec["blocker"] == f"outer_stride_misaligned({2 * length}B % 16B != 0)"


def test_bank_periodic_reduction_and_final_partial_block() -> None:
    # Translating a column group by complete XOR and bank periods preserves
    # every signature. Above 64-bit symbolic sizes, the last partial group
    # must still report its absolute offending address, not a local offset.
    extra: int = 1 << 80
    params: dict[str, Any] = {
        "cols": 68,
        "elem_bytes": 4,
        "row_stride_elems": 68,
        "vec_bytes": 4,
        "swizzle": (5, 2, 5),
    }
    fits, reason, high = _validate_cute_swizzle_for_tile(rows=12, **params)
    fits_big, reason_big, high_big = _validate_cute_swizzle_for_tile(
        rows=12 + extra, **params
    )
    assert not fits and not fits_big
    assert reason and reason_big
    assert high_big == high + extra * (68 * 4)
    assert f"alloc={(12 + extra) * 68 * 4}" in reason_big
    banks: dict[str, Any] = dict(
        access_mode="col", banks=32, bank_width_bytes=4, warp_size=32, **params
    )
    assert _simulate_smem_bank_conflict_way(
        rows=extra + 12, **banks
    ) == _simulate_smem_bank_conflict_way(rows=4096 + 12, **banks)


def test_layout_repair_policy_is_scoped_and_in_cache_key() -> None:
    standard: dict[str, Any] = analyze_smem_bank_conflicts(32, 32)
    assert standard["severity"] == "high"
    assert standard["xor_swizzle_fix"]["conflict_free"]
    override: dict[str, Any] = {"high_conflict_way": 64, "swizzles": []}
    with use_config({"catalogs": {"layout": {"shared_memory": override}}}):
        scoped: dict[str, Any] = analyze_smem_bank_conflicts(32, 32)
        assert scoped["severity"] == "medium"
        assert scoped["xor_swizzle_fix"] is None
        assert scoped["padding_fix"] == standard["padding_fix"]
    assert analyze_smem_bank_conflicts(32, 32) == standard


def test_reject_overlapping_swizzle_masks() -> None:
    bad: dict[str, Any] = {"swizzles": [["overlap", 4, 2, 3]]}
    with (
        pytest.raises(ConfigError, match="swizzles"),
        use_config({"catalogs": {"layout": {"shared_memory": bad}}}),
    ):
        analyze_smem_bank_conflicts(32, 32)


def test_phase_budget_and_vector_ceiling_are_independent() -> None:
    with (
        use_config(
            {"catalogs": {"layout": {"shared_memory": {"max_vector_bytes": 8}}}}
        ),
        pytest.raises(ValueError, match="vec_bytes"),
    ):
        analyze_smem_bank_conflicts(32, 32, vec_bytes=16)
    wider: dict[str, Any] = {"max_vector_bytes": 32, "phase_lane_bytes": 8}
    with use_config({"catalogs": {"layout": {"shared_memory": wider}}}):
        scoped: dict[str, Any] = analyze_smem_bank_conflicts(32, 32, vec_bytes=32)
        assert scoped["conflict_way"] == 8
    with pytest.raises(ValueError, match="vec_bytes"):
        analyze_smem_bank_conflicts(32, 32, vec_bytes=32)
