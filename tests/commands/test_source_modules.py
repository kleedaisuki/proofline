"""Model and custom-op files must behave like ordinary imports during execution."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.commands.legacy import _register_hooks
from proofline.commands.models import load_source_file


def test_dataclass_model_and_hook_with_imported_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # This file deliberately has the same stem as an existing application import.
    source: Path = tmp_path / "json.PY"
    events: Path = tmp_path / "imports.log"
    source.write_text(
        """from __future__ import annotations
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from torch import nn

@dataclass(frozen=True)
class Shape:
    width: int = 128
    depth: int = 32

def create(shape: Shape = Shape()) -> nn.Module:
    return nn.Linear(shape.width, shape.depth, bias=False)

assert sys.modules[Shape.__module__].Shape is Shape
with Path(__file__).with_name("imports.log").open("a", encoding="utf-8") as log:
    log.write(json.dumps(__name__) + "\\n")
""",
        encoding="utf-8",
    )
    main(["check", f"{source}:create", "--input", "4,128", "--json"])
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["W_GFLOP"] == 2 * 4 * 128 * 32 / 1e9
    _register_hooks([str(source)])
    aliases: list[str] = [
        json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()
    ]
    assert len(aliases) == 2
    assert sys.modules["json"] is json
    assert all(alias not in sys.modules for alias in aliases)


def test_failed_import_releases_its_module_name(tmp_path: Path) -> None:
    source: Path = tmp_path / "trial_model.py"
    source.write_text("raise SystemExit(7)\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"trial_model.py.*SystemExit: 7"):
        load_source_file(str(source))
    assert source.stem not in sys.modules
    source.write_text("model_name: str = __name__\n", encoding="utf-8")
    assert load_source_file(str(source)).model_name == source.stem
    assert source.stem not in sys.modules


def test_check_uses_project_local_imports_in_constructor_and_forward(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for label, width in (("left", 8), ("right", 17)):
        project: Path = tmp_path / label / "project"
        project.mkdir(parents=True)
        (project / "__init__.py").write_text("from .model import Model\n")
        (project / "settings.py").write_text(f"width = {width}\n")
        (project / "layer.py").write_text("from torch.nn.functional import linear\n")
        entry: Path = project / "model.py"
        entry.write_text(
            "from torch import nn\n"
            "class Model(nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            "        from .settings import width\n"
            "        self.layer = nn.Linear(4, width, bias=False)\n"
            "    def forward(self, x):\n"
            "        from .layer import linear\n"
            "        return linear(x, self.layer.weight)\n"
        )
        main(["check", f"{entry}:Model", "--input", "16,4", "--json"])
        report: dict[str, Any] = json.loads(capsys.readouterr().out)
        assert report["ok"] and report["W_GFLOP"] == 2 * 16 * 4 * width / 1e9
