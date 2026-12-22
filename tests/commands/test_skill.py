"""Use the packaged skill through the same command line as a shell agent."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline import __version__
from proofline.cli import main
from proofline.commands.subcommands import KNOWN_SUBCOMMANDS


def _read(capsys: pytest.CaptureFixture[str], *args: str) -> str:
    main(["skill", *args])
    stdout: str
    stderr: str
    stdout, stderr = capsys.readouterr()
    assert not stderr
    return stdout


def test_agent_can_follow_each_link_from_a_broken_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "SKILL.md").write_text("unrelated project", encoding="utf-8")
    (tmp_path / "proofline.toml").write_text("[broken", encoding="utf-8")
    monkeypatch.setenv("PROOFLINE_CONFIG", str(tmp_path / "missing.json"))
    main(["SKILL"])
    guide: str = capsys.readouterr().out
    installed: Path = Path(_read(capsys, "--path").strip())
    assert installed.name == "SKILL.md"
    assert guide == installed.read_text(encoding="utf-8")
    assert guide.startswith("---\nname: proofline\n")
    links: set[str] = set(re.findall(r"\((references/[\w-]+\.md)\)", guide))
    index: dict[str, Any] = json.loads(_read(capsys, "--list", "--json"))
    topics: dict[str, str] = {r["topic"]: r["path"] for r in index["topics"]}
    assert KNOWN_SUBCOMMANDS - {"skill"} <= topics.keys()
    assert set(topics.values()) == links
    for topic, link in topics.items():
        leaf: dict[str, Any] = json.loads(_read(capsys, link, "--json"))
        assert leaf["topic"] == topic and leaf["path"] == link
        assert leaf["version"] == index["version"] == __version__
        assert leaf["markdown"] == _read(capsys, topic)
        assert leaf["markdown"] == (installed.parent / link).read_text(encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["skill", "compiel"])
    stdout: str
    stderr: str
    stdout, stderr = capsys.readouterr()
    assert exc.value.code == 2 and not stdout
    assert "proofline skill compile" in stderr


def test_compile_recipe_produces_a_replayable_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Agents often run the recipe from the model's directory in a monorepo.
    (tmp_path / ".git").mkdir()
    project: Path = tmp_path / "training job"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.delenv("PROOFLINE_CONFIG", raising=False)
    page: str = _read(capsys, "compile")
    model: str
    commands: str
    model, commands = re.findall(r"```(?:python|sh)\n(.*?)```", page, re.DOTALL)
    (project / "model.py").write_text(model, encoding="utf-8")
    # Read the documented invocation as argv. Keep shell redirection out of
    # the process and let pytest capture the actual JSON instead.
    command: str = commands.replace("\\\n", "").splitlines()[0].partition(">")[0]
    executable, *argv = shlex.split(command)
    assert executable == "proofline"
    main(argv)
    manifest: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert manifest["source"] == "training job/model.py"
    assert manifest["patch_changed"] and Path(manifest["patch"]).is_file()
    assert (
        len({d["site"] for d in manifest["decisions"] if d["status"] == "applied"}) == 2
    )
    replay: Path = Path(manifest["output"]) / "validation.py"
    result: dict[str, Any] = json.loads(
        subprocess.check_output(
            [sys.executable, "-I", str(replay), "--device", "cpu"], text=True
        )
    )
    assert result["validated"] and result["plan_id"] == manifest["plan_id"]
    assert result["source_sha256"] == manifest["source_sha256"]
