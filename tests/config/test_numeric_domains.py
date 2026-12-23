"""Verify that overlaid policies accept the same numeric boundaries as requests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proofline.config import ConfigError, Configuration, load_config, validate_config
from proofline.config.domains import NumericDomain, numeric_domain


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("fit.prompt_len", "-20"),
        ("fit.tpot_slo_ms", "-1.0"),
        ("fit.prefix_hit", "1.5"),
        ("schedule.max_regs", "-1"),
        ("schedule.paged_kv_block", "0"),
        ("check.batch_size", "false"),
        ("diff.gen_len", "-1"),
        ("cluster.gen_cv", "5.01"),
        ("autoloop.warmup", "-1"),
        ("optimize.top_k", "21"),
    ],
)
def test_invalid_defaults_fail_before_command_dispatch(
    tmp_path: Path, field: str, value: str
) -> None:
    path: Path = tmp_path / "policy.toml"
    path.write_text(f"defaults.{field} = {value}\n", encoding="utf-8")
    with pytest.raises(ConfigError) as caught:
        validate_config(path)
    assert f"{path}: defaults.{field}" in str(caught.value)


def test_prefill_only_negative_target_and_machine_scale_boundaries() -> None:
    overrides: dict[str, Any] = {
        "fit": {
            "gen_len": 0,
            "prefix_hit": 1.0,
            "ttft_slo_ms": 1e-12,
            "host_ram_gb": 0,
        },
        "check": {"gen_len": 0},
        "diff": {"gen_len": 0, "fail_on_regression": -5},
        "schedule": {"max_regs": 255, "mla_rank": None, "paged_kv_block": 1},
    }
    config: Configuration = load_config({"defaults": overrides}, discover=False)
    validate_config(config)
    for section, row in overrides.items():
        for field, value in row.items():
            assert config.settings(section)[field] == value
            domain: NumericDomain = numeric_domain(section, field)
            if value is not None:
                assert domain.parse(value, field) == value
                assert domain.schema(default=value)["default"] == value
            else:
                assert "default" not in domain.schema()
                with pytest.raises(ValueError, match=field):
                    domain.parse(None, field)
