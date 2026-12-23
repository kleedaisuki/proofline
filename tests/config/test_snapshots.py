"""Executable configuration-language semantics, independent of domain imports."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from proofline.config import (
    Catalog,
    ConfigError,
    Configuration,
    catalog,
    current_config,
    effective_settings,
    invocation_config,
    load_config,
    settings,
    use_config,
)


def test_source_order_binding_refresh_and_nested_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ambient: Configuration = current_config()
    monkeypatch.chdir(tmp_path)
    project: Path = tmp_path / "proofline.toml"
    project.write_text(
        'version = 1\n[defaults.analysis]\ngpu = "h200"\n'
        '[catalogs.devices.lab]\nextends = "h100"\nBW = 1e12\n',
        encoding="utf-8",
    )
    env: Path = tmp_path / "env.json"
    env.write_text(
        '{"catalogs":{"devices":{"lab":{"BW":2e12,"hourly_usd":4}}}}', encoding="utf-8"
    )
    monkeypatch.setenv("PROOFLINE_CONFIG", str(env))
    invocation: Configuration = invocation_config(
        {"catalogs": {"devices": {"lab": {"BW": 3e12}}}}
    )
    assert invocation.sources == ("package", str(project), str(env), "<mapping>")
    assert invocation.settings("analysis")["gpu"] == "h200"
    assert invocation.catalog("devices")["lab"]["BW"] == 3e12
    assert invocation.catalog("devices")["lab"]["hourly_usd"] == 4
    assert (
        invocation.catalog("devices")["lab"]["F"]
        == invocation.catalog("devices")["h100"]["F"]
    )
    env.write_text('{"defaults":{"analysis":{"gpu":"v100"}}}', encoding="utf-8")
    assert invocation_config().settings("analysis")["gpu"] == "v100"
    with use_config(invocation):
        assert invocation_config() is invocation
        assert (
            invocation_config({"defaults": {"analysis": {"gpu": "b200"}}}).settings(
                "analysis"
            )["gpu"]
            == "b200"
        )
        with (
            pytest.raises(RuntimeError, match="restore"),
            use_config({"defaults": {"analysis": {"gpu": "v100"}}}),
        ):
            assert settings("analysis")["gpu"] == "v100"
            assert catalog("devices")["lab"]["BW"] == 3e12
            raise RuntimeError("restore")
        assert current_config() is invocation
    assert current_config() is ambient
    assert "lab" not in load_config(discover=False).catalog("devices")


def test_effective_settings_resolve_nulls_only_and_are_request_local() -> None:
    outer: Configuration = load_config(
        {"defaults": {"analysis": {"gpu": "b200"}}}, discover=False
    )
    with use_config(outer):
        assert settings("check")["gpu"] is None
        defaults: dict[str, Any] = effective_settings("check")
        assert defaults["gpu"] == "b200"
        assert defaults["input"] is None
        defaults["gpu"] = "v100"
        assert effective_settings("check")["gpu"] == "b200"
        with use_config({"defaults": {"check": {"gpu": "h200"}}}):
            assert effective_settings("check")["gpu"] == "h200"
            assert effective_settings("fit")["gpu"] == "b200"
        assert effective_settings("check")["gpu"] == "b200"


def test_merge_then_inherit_and_detach() -> None:
    definition: dict[str, Any] = {
        "catalogs": {
            "formats": {
                "base": {"aliases": ["a", "b"], "metadata": {"source": "lab", "id": 1}},
                "child": {"extends": "base", "aliases": ["c"], "metadata": {"id": 2}},
                "grandchild": {"extends": "child"},
            }
        }
    }
    original: Configuration = load_config(definition, discover=False)
    definition["catalogs"]["formats"]["child"]["aliases"].append("changed")
    with use_config(original):
        with use_config(
            {"catalogs": {"formats": {"base": {"metadata": {"source": "override"}}}}}
        ) as merged:
            row: Mapping[str, Any] = merged.catalog("formats")["grandchild"]
            assert row["aliases"] == ("c",)
            assert row["metadata"] == {"source": "override", "id": 2}
            assert "extends" not in row
            with pytest.raises(TypeError):
                row["metadata"]["source"] = "new"
            replay: dict[str, Any] = json.loads(
                json.dumps(merged.to_dict(), allow_nan=False)
            )
            assert load_config(replay, discover=False).catalog(
                "formats"
            ) == merged.catalog("formats")
            replay["catalogs"]["formats"]["child"]["aliases"].append("changed")
            assert catalog("formats")["child"]["aliases"] == ("c",)
        assert catalog("formats")["grandchild"]["metadata"]["source"] == "lab"


def test_custom_resource_and_program_keys_survive_overlay() -> None:
    custom: dict[str, Any] = {
        "defaults": {
            "solver": {
                "resources": {"network": "bandwidth / 2"},
                "objectives": {"power": "min"},
            }
        },
        "program": {"inputs": {"x": 2}, "stages": [{"name": "step", "latency": "x"}]},
    }
    with (
        use_config(load_config(custom, discover=False)),
        use_config({"program": {"inputs": {"x": 4}}}) as merged,
    ):
        assert merged.settings("solver")["resources"]["network"] == "bandwidth / 2"
        assert merged.settings("solver")["objectives"]["latency_s"] == "min"
        assert merged.program == {
            "inputs": {"x": 4},
            "stages": ({"name": "step", "latency": "x"},),
        }


@dataclass(frozen=True)
class _Rate:
    speed: float


def _decode(name: str, data: Mapping[str, Any]) -> _Rate:
    if data["BW"] <= 0:
        raise ValueError(f"{name}: expected BW > 0")
    return _Rate(float(data["BW"]))


_RATES: Catalog[_Rate] = Catalog("devices", _decode)


def _derive() -> tuple[_Rate, str]:
    return _RATES["lab"], settings("analysis")["dtype"]


def _overrides(speed: float) -> dict[str, Any]:
    return {"catalogs": {"devices": {"lab": {"extends": "h100", "BW": speed}}}}


def test_lazy_domain_decode_and_provenance(tmp_path: Path) -> None:
    source: Path = tmp_path / "bad-device.json"
    source.write_text(json.dumps(_overrides(0)), encoding="utf-8")
    with use_config(load_config(source, discover=False)):
        assert "lab" in _RATES and _RATES["h100"].speed > 0
        with pytest.raises(
            ConfigError, match=r"bad-device\.json: catalogs\.devices\.lab: .*BW"
        ):
            _RATES["lab"]
    with pytest.raises(KeyError):
        _RATES["absent"]


def test_typed_view_and_derived_values_are_per_snapshot() -> None:
    a: Configuration = load_config(_overrides(12), discover=False)
    b: Configuration = load_config(_overrides(64), discover=False)
    with use_config(a):
        old: tuple[_Rate, str] = a.memoize(_derive)
        assert old[0] is _RATES["lab"]
        assert b.memoize(_derive)[0].speed == 64
        assert a.memoize(_derive) is old and _RATES["lab"].speed == 12

    def resolve(config: Configuration) -> _Rate:
        with use_config(config):
            return _RATES["lab"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        resolved: list[_Rate] = list(pool.map(resolve, [a, b, a, b]))
    assert resolved[0] is resolved[2] is old[0]
    assert resolved[1] is resolved[3] is b.memoize(_derive)[0]

    async def resolve_task(speed: int) -> float:
        with use_config(_overrides(speed)):
            await asyncio.sleep(0)
            return _RATES["lab"].speed

    async def gather() -> list[float]:
        return await asyncio.gather(resolve_task(11), resolve_task(27))

    assert asyncio.run(gather()) == [11, 27]


@pytest.mark.parametrize(
    ("raw", "diagnostic"),
    [
        ('{"version": true}', "version 1"),
        ('{"version":2}', "version 1"),
        ('{"version":1,"version":1}', "duplicate JSON key"),
        ('{"default":{}}', "unknown configuration fields"),
        (
            '{"defaults":{"trace":{"nonzero_ratio":-1}}}',
            r"defaults\.trace\.nonzero_ratio",
        ),
        ('{"defaults":{"analysis":{"gpu":8}}}', r"defaults\.analysis\.gpu"),
        ('{"defaults":{"check":{"gpu":false}}}', r"defaults\.check\.gpu"),
        ('{"defaults":{"check":{"input":[]}}}', r"defaults\.check\.input"),
        ('{"defaults":{"diff":{"fail_on_regression":false}}}', "fail_on_regression"),
        ('{"defaults":{"fit":{"compare_gpus":["h100",3]}}}', "compare_gpus"),
        ('{"defaults":{"check":{"gup":"typo"}}}', r"defaults\.check\.gup"),
        ('{"defaults":{"graph":{"sram_binding_ratio":0.99}}}', "sram_binding_ratio"),
        ('{"catalogs":{"typo":{}}}', "unknown catalog"),
        ('{"catalogs":{"devices":{"x":{"BW":1e999}}}}', r"devices\.x\.BW"),
        ('{"catalogs":{"devices":{"x":[]}}}', r"catalogs\.devices\.x"),
        (
            '{"catalogs":{"devices":{"a":{"extends":"b"},"b":{"extends":"a"}}}}',
            "cycle a -> b -> a",
        ),
        ('{"catalogs":{"devices":{"a":{"extends":"typo"}}}}', "unknown parent"),
        ('{"program": []}', "program"),
    ],
)
def test_errors_preserve_source_and_path(
    tmp_path: Path, raw: str, diagnostic: str
) -> None:
    path: Path = tmp_path / "overrides.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ConfigError, match=diagnostic) as caught:
        load_config(path, discover=False)
    assert str(path) in str(caught.value)


def test_show_and_validation_are_lightweight() -> None:
    snippet: str = """
import sys
from proofline.config import load_config, validate_config
snapshot = load_config(discover=False)
assert snapshot.to_dict()['catalogs']['devices']['h100']['F'] > 0
assert not {'torch', 'numpy', 'z3', 'sympy', 'proofline._native'} & sys.modules.keys()
validate_config(snapshot)
assert not {'torch', 'numpy', 'z3', 'sympy'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-E", "-s", "-B", "-c", snippet], check=True)
