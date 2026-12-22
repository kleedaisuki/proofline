"""Exercise the path from editable cost and branch policy to traced work."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from proofline.custom_ops import (
    _ms_deform_attn_cost,
    _ms_deform_attn_meta,
    _windowed_valid_pairs,
    get_dynamic_trace_policy,
)
from torch import nn

from proofline import GPU_PRESETS, DynamicTracePolicy, analyze, dynamic_trace_context
from proofline.config import ConfigError, load_config, use_config
from proofline.graph.operator_policy import WORK_MODELS, rule_for


class _Branch(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.sum().item() > 0:
            return x.relu()
        return x @ x.T


def _report(model: nn.Module) -> dict[str, Any]:
    return analyze(model, (8, 8), GPU_PRESETS["h100"], dtype="fp32")


def _flops(model: nn.Module) -> int:
    report: dict[str, Any] = _report(model)
    assert report["ok"], report["error"]
    return round(report["W_GFLOP"] * 1e9)


def test_scoped_arithmetic_and_control_flow(tmp_path: Path) -> None:
    path: Path = tmp_path / "model.toml"
    path.write_text(
        """
        [defaults.trace]
        scalar_default = -1
        nonzero_ratio = 0.125
        [catalogs.operators.relu]
        work = "3 * outputs"
        [catalogs.work_models.contraction]
        work = "factor * macs + adds"
        """,
        encoding="utf-8",
    )
    with use_config(load_config(discover=False)):
        assert _flops(_Branch()) == 128
        with use_config(path):
            assert _flops(_Branch()) == 512 + 64
            assert _report(_Branch())["trace_assumptions"]["scalar_default"] == -1
            with dynamic_trace_context(scalar_default=1):
                assert get_dynamic_trace_policy().selected_count(64) == 8
                assert _flops(_Branch()) == 4 * 64
                # The specialization of relu leaves its siblings unchanged.
                assert _flops(nn.LeakyReLU()) == 64
            assert get_dynamic_trace_policy().scalar_default == -1
        assert _flops(_Branch()) == 128


def test_configured_new_packet_and_invalid_work() -> None:
    class Fraction(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.frac()

    costs: dict[str, str] = {"kind": "pointwise", "work": "ceildiv(outputs, 48) * 48"}
    with use_config({"catalogs": {"operators": {"frac": costs}}}):
        assert _flops(Fraction()) == 96
    assert rule_for("frac").kind == "other"
    with use_config({"catalogs": {"operators": {"relu": {"work": "-outputs"}}}}):
        report: dict[str, Any] = _report(nn.ReLU())
        assert not report["ok"]
        assert "invalid FLOPs" in report["error"]
    with (
        use_config({"catalogs": {"work_models": {"fft": {"work": "missing"}}}}),
        pytest.raises(ConfigError, match="work_models.fft.*missing"),
    ):
        WORK_MODELS["fft"]


def test_selection_boundaries() -> None:
    with dynamic_trace_context(nonzero_ratio=2.0) as policy:
        assert policy.selected_count(5) == 5
    assert DynamicTracePolicy(0.01).selected_count(1) == 1
    assert DynamicTracePolicy(0.5).selected_count(0) == 0
    assert DynamicTracePolicy(0.0).selected_count(100) == 0
    with pytest.raises(ValueError, match="scalar_default"):
        DynamicTracePolicy(scalar_default=float("nan"))


def test_causal_window_and_alignment() -> None:
    assert _windowed_valid_pairs(2, 5, causal=True, alignment="top_left") == 3
    assert _windowed_valid_pairs(2, 5, causal=True, alignment="bottom_right") == 9
    assert _windowed_valid_pairs(2, 5, causal=True, window_size=(1, 2)) == 4
    assert _windowed_valid_pairs(5, 2, window_size=(1, 1)) == 5


def test_packed_deformable_attention_uses_configured_work() -> None:
    value: torch.Tensor = torch.empty(2, 64, 4, 8, device="meta")
    packed: torch.Tensor = torch.empty(2, 16, 4, 12, device="meta")
    out: torch.Tensor = _ms_deform_attn_meta(value, None, None, packed)
    assert tuple(out.shape) == (2, 16, 32)
    recipe: dict[str, str] = {"work": "samples * channels"}
    with use_config({"catalogs": {"work_models": {"deform": recipe}}}):
        assert (
            _ms_deform_attn_cost(value, None, None, packed, out=out).flops_fwd
            == 2 * 16 * 4 * 32
        )
