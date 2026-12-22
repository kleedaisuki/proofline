"""Output parity must preserve alias topology and count logical leaves separately."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from proofline.config import use_config
from proofline.experiments.measurement.freeze import _freeze_to_cpu
from proofline.experiments.measurement.parity import _compare_output_trees


def _compare(reference: Any, candidate: Any, *, strict: bool = True) -> dict[str, Any]:
    return _compare_output_trees(
        _freeze_to_cpu(reference),
        _freeze_to_cpu(candidate),
        rtol=0.0,
        atol=0.0,
        require_dtype_match=strict,
    )


def test_repeated_frozen_subtrees_replay_counts_not_physical_comparisons() -> None:
    reference: list[Any] = [torch.arange(6), 12, "metadata"]
    candidate: list[Any] = [torch.arange(6), 12, "metadata"]
    report: dict[str, Any] = _compare((reference, reference), (candidate, candidate))
    assert report["passed"] and report["unique_tensor_pairs_compared"] == 1
    assert report["n_tensors"] == 2 and report["n_elements_compared"] == 12
    assert report["n_numeric_non_tensor_leaves"] == report["n_metadata_leaves"] == 2
    mismatch: dict[str, Any] = _compare((reference, reference), (candidate, list(candidate)))
    assert not mismatch["passed"] and not mismatch["output_alias_consistent"]


@pytest.mark.parametrize("as_array", [False, True])
def test_cross_dtype_views_preserve_element_offsets(as_array: bool) -> None:
    a: torch.Tensor = torch.ones(8, dtype=torch.float64)
    b: torch.Tensor = a.float()

    def sliced(data: torch.Tensor, start: int) -> tuple[Any, Any]:
        values: Any = data.numpy() if as_array else data
        return values, values[start : start + 3]

    assert _compare(sliced(a, 2), sliced(b, 2), strict=False)["passed"]
    shifted: dict[str, Any] = _compare(sliced(a, 2), sliced(b, 3), strict=False)
    assert not shifted["passed"] and not shifted["output_storage_alias_consistent"]
    assert shifted["max_abs_diff"] == 0


def test_numpy_complex_payload_is_a_single_scalar() -> None:
    value: np.complex128 = np.complex128(1 + 2j)
    report: dict[str, Any] = _compare(value, value)
    assert report["passed"] and report["n_numeric_non_tensor_leaves"] == 1
    assert not _compare(value, np.complex128(1 - 2j))["passed"]


def test_small_chunk_policy_preserves_logical_count_and_checks_tail() -> None:
    rows: torch.Tensor = torch.arange(65, dtype=torch.float32).reshape(5, 13)
    reference: tuple[torch.Tensor, np.ndarray] = (rows, rows.numpy().copy())
    expected: dict[str, Any] = _compare(reference, reference)
    with use_config({"defaults": {"bench": {"parity_chunk_elements": 3}}}):
        assert _compare(reference, reference) == expected
        changed: torch.Tensor = rows.clone()
        changed[-1, -1] += 1
        mismatch: dict[str, Any] = _compare(reference, (changed, changed.numpy().copy()))
        assert not mismatch["passed"] and mismatch["max_abs_diff"] == 1
