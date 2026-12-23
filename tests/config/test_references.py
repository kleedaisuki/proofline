"""Semantic checks for references crossing package, project and invocation scopes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proofline.config import ConfigError, load_config, use_config, validate_config
from proofline.engine import compile_program


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("defaults.fit.target", "typo-8b"),
        ("defaults.check.target", "@missing"),
        ("defaults.diff.target_b", "missing_factory_name"),
        ("defaults.cluster.model", "missing-preset"),
        ("defaults.fit.target", "invalid_alias=5"),
        ("defaults.fit.target", "@linear"),
        ("catalogs.targets.bad.target", "typo-7b"),
        ("defaults.fit.quant", "unknown-precision"),
        ("defaults.check.gpu", "h100-typo"),
        ("defaults.schedule.weight_dtype", "typo-weight"),
        ("defaults.solver.resources.link", "undefined_func(bandwidth)"),
    ],
)
def test_invalid_reference_points_to_origin(
    tmp_path: Path, field: str, value: str
) -> None:
    project: Path = tmp_path / "policy.toml"
    project.write_text(f'{field} = "{value}"\n', encoding="utf-8")
    with (
        use_config(load_config(project, discover=False)),
        pytest.raises(ConfigError) as caught,
    ):
        validate_config({"defaults": {"fit": {"prompt_len": 512}}})
    assert f"{project}: {field}" in str(caught.value)


def test_deferred_paths_and_qualified_targets(tmp_path: Path) -> None:
    module: Path = tmp_path / "future.py"
    module.write_text(
        'raise RuntimeError("model execution during validation")', encoding="utf-8"
    )
    profile: Path = tmp_path / "host.json"
    source: dict[str, Any] = {
        "catalogs": {
            "targets": {
                "python": {"target": f"{module}:build(512)"},
                "local": {"target": "./future_model"},
                "windows": {"target": r"D:\files\model.py:Encoder"},
                "hub": {"target": "org/model"},
                "direct": {"target": "layers=10,d=256,hq=8"},
                "export": {"target": "unmounted.onnx"},
            },
        },
        "defaults": {
            "check": {"target": "@python", "gpu": str(profile)},
            "fit": {"target": "@local", "compare_gpus": [str(profile)]},
        },
    }
    validate_config(source)
    profile.write_text('{"F": 3, "BW": -10, "t": 1e-6}', encoding="utf-8")
    with pytest.raises(ConfigError, match=r"defaults\.check\.gpu: .*BW"):
        validate_config(source)


@pytest.mark.parametrize(
    "bad", [-1, "-1", {"seconds_per_unit": -0.5}, {"seconds_per_unit": "(-1e-6)"}]
)
def test_negative_capacity_literals_share_one_contract(bad: Any) -> None:
    resources: dict[str, Any] = {"wire": bad}
    with pytest.raises(
        ConfigError, match=r"defaults\.solver\.resources\.wire.*nonnegative"
    ):
        validate_config({"defaults": {"solver": {"resources": resources}}})
    with pytest.raises(ConfigError, match=r"resources\.wire.*nonnegative"):
        compile_program(
            {
                "resources": resources,
                "stages": [{"name": "copy", "demand": {"wire": 1}}],
            }
        )


def test_unused_resources_can_be_unavailable() -> None:
    validate_config(
        {
            "defaults": {
                "solver": {
                    "resources": {
                        "network": "1 / configured_interval",
                        "bus": 0,
                        "dispatch": {"seconds_per_unit": 0},
                    }
                }
            }
        }
    )
