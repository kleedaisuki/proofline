"""Source-facing bank advice keeps exact byte costs and configured tie order."""

from __future__ import annotations

from typing import Any

from proofline.config import use_config
from proofline.scheduling.banks import analyze_smem_bank_conflicts


def test_repair_uses_the_caller_order_and_original_symbolic_shape() -> None:
    rows: int = (1 << 84) + 32
    policy: dict[str, Any] = {
        "swizzles": [["preferred", 5, 2, 5], ["same-score", 5, 2, 5]]
    }
    with use_config({"catalogs": {"layout": {"shared_memory": policy}}}):
        plan: dict[str, Any] = analyze_smem_bank_conflicts(rows, 32, 4)
    assert plan["conflict_way"] == 32
    assert plan["xor_swizzle_fix"]["mode"] == "preferred"
    assert plan["xor_swizzle_fix"]["after_conflict_way"] == 1
    assert plan["padding_fix"]["pad_elems"] == 1
    assert plan["padding_fix"]["smem_delta_bytes"] == 4 * rows


def test_native_stride_near_the_word_limit_has_room_for_repair() -> None:
    # The unpadded allocation fits uint64, but its repaired stride would overflow.
    rows: int = ((1 << 64) - 1) // 128
    plan: dict[str, Any] = analyze_smem_bank_conflicts(rows, 32, 4)
    assert plan["conflict_way"] == 32
    assert plan["padding_fix"]["new_row_stride_elems"] == 33
    assert plan["padding_fix"]["smem_delta_bytes"] == 4 * rows
