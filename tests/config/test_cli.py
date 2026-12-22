"""Configuration CLI: scope, resolved output, diagnostics and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.config import ConfigError, current_config, load_config, use_config
from proofline.config.cli import main


def test_show_default_value_and_its_inherited_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    experiment: Path = tmp_path / "study.toml"
    experiment.write_text('[defaults.analysis]\ngpu = "h200"\n', encoding="utf-8")
    query: list[str] = ["show", "--defaults", "check", "--field", "gpu"]
    with use_config(load_config(experiment, discover=False)) as base:
        assert base.has_override("analysis", "gpu")
        assert not base.has_override("check", "gpu")
        main(query)
        report: str = capsys.readouterr().out
        assert f"Field source: {experiment.resolve()}" in report
        assert json.loads(report.splitlines()[-1]) == "h200"
        with use_config({"defaults": {"check": {"gpu": "h100"}}}) as scoped:
            assert scoped.setting_source("check", "gpu") == "<mapping>"
            assert scoped.setting_source("check", "batch_size") == "package"
            main([*query, "--json"])
            assert json.loads(capsys.readouterr().out) == "h100"
        main(
            [
                "show",
                "--defaults",
                "solver",
                "--field",
                "resources",
                "--field",
                "dispatch",
                "--field",
                "seconds_per_unit",
                "--json",
            ]
        )
        assert json.loads(capsys.readouterr().out) == "tau_graph"
        with pytest.raises(ConfigError, match=r"defaults\.check\.typo"):
            base.setting_source("check", "typo")


def test_show_resolves_overlay_and_restores_scope(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    overlay: Path = tmp_path / "overrides.toml"
    overlay.write_text(
        '[catalogs.models.lab]\nextends = "llama3-8b"\nn_layers = 12\n',
        encoding="utf-8",
    )
    base: dict[str, Any] = {"catalogs": {"models": {"llama3-8b": {"vocab_size": 8192}}}}
    with use_config(load_config(base, discover=False)) as ambient:
        main(["show", str(overlay), "--catalog", "models", "--entry", "lab", "--json"])
        entry: dict[str, Any] = json.loads(capsys.readouterr().out)
        assert entry["n_layers"] == 12 and entry["vocab_size"] == 8192
        assert "extends" not in entry
        assert current_config() is ambient
        main(["show", "--catalog", "models", "--json"])
        models: dict[str, Any] = json.loads(capsys.readouterr().out)
        assert "lab" not in models
        assert models["llama3-8b"]["vocab_size"] == 8192


def test_validate_reports_sources(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    overlay: Path = tmp_path / "experiment.json"
    overlay.write_text(
        '{"defaults": {"trace": {"nonzero_ratio": 0.125}}}', encoding="utf-8"
    )
    main(["validate", str(overlay), "--json"])
    status: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert status["valid"] is True
    assert str(overlay) in status["sources"]


def test_show_and_reuse_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    overlay: Path = tmp_path / "experiment.json"
    overlay.write_text(
        '{"defaults": {"trace": {"nonzero_ratio": 0.125}}}', encoding="utf-8"
    )
    main(["show", str(overlay), "--json"])
    resolved: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert (
        load_config(resolved, discover=False).settings("trace")["nonzero_ratio"]
        == 0.125
    )
    main(["show", str(overlay), "--catalog", "models", "--entry", "llama3-8b"])
    text: str = capsys.readouterr().out
    assert str(overlay) in text and "Entry source: package:models.json" in text


def test_rejects_bad_selection_and_unresolved_catalog(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["show", "--entry", "lab"])
    assert exc.value.code == 2
    assert "--entry requires --catalog" in capsys.readouterr().err
    with pytest.raises(ConfigError, match="missing.*models"):
        main(["show", "--catalog", "models", "--entry", "missing"])

    invalid: Path = tmp_path / "broken.toml"
    invalid.write_text('[catalogs.models.lab]\nextends = "missing"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="missing"):
        main(["validate", str(invalid), "--json"])
    assert capsys.readouterr().out == ""


def test_inherited_field_provenance(capsys: pytest.CaptureFixture[str]) -> None:
    lab: Path = Path(__file__).resolve().parents[2] / "examples" / "lab.toml"
    fields: list[str] = [
        "show",
        str(lab),
        "--catalog",
        "targets",
        "--entry",
        "projection",
        "--field",
        "params",
        "--field",
    ]
    main([*fields, "out_features"])
    explicit: str = capsys.readouterr().out
    assert f"Field source: {lab}" in explicit and explicit.endswith("2048\n")
    main([*fields, "in_features"])
    inherited: str = capsys.readouterr().out
    assert "Field source: package:targets.json" in inherited and inherited.endswith(
        "512\n"
    )
    main([*fields, "bias", "--json"])
    assert json.loads(capsys.readouterr().out) is False
    main(["show", str(lab), "--defaults", "fit", "--json"])
    fit: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert fit["prompt_len"] == 2048 and fit["gpu"] == "lab_h100"
    assert "dtype" not in fit
    with pytest.raises(ConfigError, match="unrecognized"):
        main([*fields, "unrecognized"])


def test_validate_finds_unused_domain_errors(tmp_path: Path) -> None:
    path: Path = tmp_path / "typo.toml"
    path.write_text(
        '[catalogs.devices.lab]\nextends="h100"\nBW=-3.0\n', encoding="utf-8"
    )
    with pytest.raises(ConfigError, match=r"typo.toml: catalogs\.devices\.lab: .*BW"):
        main(["validate", str(path)])
