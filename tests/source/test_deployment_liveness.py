"""Published Python keeps fallback definitions, not their unused GPU bindings."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

_MODEL: str = """import torch
class Layer(torch.nn.Module):
    def _norm(self, y):
        return y * torch.rsqrt((y * y).mean(-1, True) + 1e-5)

    def forward(self, x, gain):
        h = self._norm(x.float()).type_as(x)
        return h * gain{extra}
"""


def _publish(
    root: Path,
    *,
    extra: str = "",
    choices: dict[str, str] | None = None,
    library: bool = False,
) -> dict[str, Any]:
    source: Path = root / "input" / "model.py"
    source.parent.mkdir()
    source.write_text(_MODEL.format(extra=extra))
    return compile_files(
        source,
        project_root=source.parent,
        entry="" if library else "Layer",
        inputs=None if library else {"x": [2, 7, 8], "gain": [8]},
        stage="optimize",
        inference=True,
        backend="triton",
        semantics="numerical",
        profile={"vendor": "nvidia", "choices": choices or {}},
        emit_source=root / "published",
    )["deployment"]


def test_fused_caller_owns_the_only_binding_and_python_fallback(tmp_path: Path) -> None:
    torch: Any = pytest.importorskip("torch")
    plan: dict[str, Any] = _publish(tmp_path)
    decisions: dict[str, dict[str, Any]] = {
        row["symbol"]: row for row in plan["decisions"] if row["rule"] == "rms_norm"
    }
    helper: dict[str, Any] = decisions["model.Layer._norm"]
    assert decisions["model.Layer.forward"]["selected"] == "triton.rms_norm"
    assert helper["selected"] == "original" and not helper["requested"]
    assert helper["calls"] == 0 and "absorbed" in helper["reason"]
    assert plan["memory"]["priced_regions"] == 1
    published: Path = tmp_path / "published" / "model.py"
    assert (
        sum(
            (published.parent / module["name"]).read_text().count("def _launch_")
            for module in plan["companions"]
        )
        == 1
    )
    text: str = published.read_text()
    assert "return y * torch.rsqrt((y * y).mean(-1, True) + 1e-5)" in text
    assert "self._norm(x.float()).type_as(x)" in text
    assert ".nn.functional.rms_norm(" not in text
    actual: Any = runpy.run_path(str(published))["Layer"]()
    original: Any = runpy.run_path(str(tmp_path / "input" / "model.py"))["Layer"]()
    x: Any = torch.linspace(-1, 1, 112, dtype=torch.float64).view(2, 7, 8)
    gain: Any = torch.linspace(1, 2, 8, dtype=x.dtype)
    with torch.inference_mode():
        torch.testing.assert_close(actual._norm(x), original._norm(x))
        torch.testing.assert_close(actual(x, gain), original(x, gain))


@pytest.mark.parametrize(
    "options",
    [
        {"extra": ", self._norm(x)"},
        {"choices": {"model.Layer.forward:rms_norm": "original"}},
        {"choices": {"model.Layer._norm:rms_norm": "triton.rms_norm"}},
        {"library": True},
    ],
)
def test_unabsorbed_use_or_independent_entry_keeps_the_binding(
    tmp_path: Path, options: dict[str, Any]
) -> None:
    plan: dict[str, Any] = _publish(tmp_path, **options)
    helper: dict[str, Any] = next(
        row
        for row in plan["decisions"]
        if row["symbol"] == "model.Layer._norm" and row["rule"] == "rms_norm"
    )
    assert helper["selected"] == "triton.rms_norm" and helper["calls"] == 1
    if "extra" in options:
        assert plan["memory"]["priced_regions"] == 2


def test_refresh_retires_sidecar_when_fusion_and_inlining_cover_both_uses(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "input"
    source.mkdir()
    helper: Path = source / "helper.py"
    helper.write_text(
        "import torch\n"
        "def unit(y):\n"
        "    return y * torch.rsqrt((y * y).mean(-1, True) + 1e-5)\n"
    )
    (source / "model.py").write_text(
        "import torch\n"
        "from helper import unit\n"
        "class Layer(torch.nn.Module):\n"
        "    def forward(self, x, gain):\n"
        "        h = unit(x.float()).type_as(x)\n"
        "        return h * gain, unit(x)\n"
    )
    output: Path = tmp_path / "published"
    patch: Path = tmp_path / "model.patch"

    def publish(choices: dict[str, str]) -> dict[str, Any]:
        return compile_files(
            source,
            project_root=source,
            entry="Layer",
            inputs={"x": [2, 7, 8], "gain": [8]},
            stage="optimize",
            inference=True,
            backend="triton",
            semantics="numerical",
            profile={"choices": choices},
            emit_source=output,
            emit_patch=patch,
        )["deployment"]

    before: dict[str, Any] = publish({"helper.unit:rms_norm": "triton.rms_norm"})
    assert len(before["companions"]) == 2
    after: dict[str, Any] = publish({})
    assert len(after["companions"]) == 1
    assert {"triton.rms_norm", "expanded"} <= {
        row["selected"] for row in after["decisions"]
    }
    assert (output / helper.name).read_bytes() == helper.read_bytes()
    for module in before["companions"]:
        if module not in after["companions"]:
            assert not (output / module["name"]).exists()
            assert module["name"] not in patch.read_text()
