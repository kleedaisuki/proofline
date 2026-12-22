"""Cross the native histogram/periodic-integer boundary with the same model."""

from __future__ import annotations

from typing import Any

import pytest

from proofline.scheduling import attention
from proofline.scheduling.attention_cost import AttentionBatch


@pytest.mark.parametrize(
    ("queries", "keys", "heads", "causal"),
    [
        (1, 8193, 1, True),  # packed decode with split-KV and a partial page
        (257, 63, 2, True),  # whole empty query blocks and an odd active tail
        (4097, 8192, 8, True),  # paired prefill
        (257, 256, 8, False),
    ],
)
def test_native_and_wide_population_equivalence(
    monkeypatch: pytest.MonkeyPatch, queries: int, keys: int, heads: int, causal: bool
) -> None:
    options: dict[str, Any] = {
        "batch": 1,
        "num_q_heads": 8,
        "num_kv_heads": heads,
        "q_len": queries,
        "kv_len": keys,
        "head_dim": 64,
        "v_head_dim": 32,
        "causal": causal,
        "dtype": "bf16",
        "device": "h100",
        "paged_kv_block_size": 24,
        "top_k": 64,
    }
    native: dict[str, Any] = attention.solve_attention_schedule(**options)
    monkeypatch.setattr(AttentionBatch, "fits_word", lambda self: False)
    # A separate target label gives the second report a fresh cache identity.
    periodic: dict[str, Any] = attention.solve_attention_schedule(
        **options, target_name="wide"
    )
    assert native["best_schedule"]
    assert native == {**periodic, "target": native["target"]}
