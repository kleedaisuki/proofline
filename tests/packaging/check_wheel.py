"""Verify a freshly installed binary distribution, independently of the checkout."""

from __future__ import annotations

import json
import subprocess
import sys
import sysconfig
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.metadata import Distribution, distribution
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import proofline
from proofline import GPU, GPU_PRESETS, Cost, _native, score
from proofline.config import use_config
from proofline.hardware import devices


def run_cli(directory: Path, *args: str) -> dict[str, Any]:
    entry: Path = Path(sysconfig.get_path("scripts")) / (
        "proofline.exe" if sys.platform == "win32" else "proofline"
    )
    proc: subprocess.CompletedProcess[str] = subprocess.run(
        [entry, *args, "--json"],
        cwd=directory,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(
            f"proofline {args!r} failed ({proc.returncode}): {proc.stderr}"
        )
    return json.loads(proc.stdout)


def main() -> None:
    package: Distribution = distribution("proofline")
    installed: Path = Path(str(package.locate_file("proofline"))).resolve()
    extension: Path = Path(_native.__file__).resolve()
    legacy_devices: ModuleType = import_module("proofline.devices")
    assert package.version == proofline.__version__
    assert legacy_devices is devices and legacy_devices.GPU is GPU
    assert Path(proofline.__file__).resolve().parent == extension.parent == installed
    assert extension.name.endswith(tuple(EXTENSION_SUFFIXES)), extension
    bridges: set[str] = {
        key for key, value in vars(_native).items() if isinstance(value, ModuleType)
    }
    stubs: set[str] = {
        path.stem
        for path in (installed / "_native").glob("*.pyi")
        if path.stem != "__init__"
    }
    assert stubs and bridges == stubs, bridges ^ stubs
    sources: Path = Path(__file__).resolve().parents[2] / "proofline"
    assert (installed / "py.typed").is_file()
    entry: Path
    for entry in [*sources.rglob("*.pyi"), *(sources / "config").rglob("*.json")]:
        relative: Path = entry.relative_to(sources)
        assert (installed / relative).read_bytes() == entry.read_bytes(), relative
    assets: Path = Path("presentation/assets")
    for asset in (sources / assets).iterdir():
        if asset.suffix in {".js", ".css"}:
            assert (installed / assets / asset.name).read_bytes() == asset.read_bytes()

    # Cross the Python/native boundary twice with the same data, by API and CLI.
    h100: GPU = GPU_PRESETS["h100"]
    with TemporaryDirectory() as td:
        work: Path = Path(td)
        config: Path = work / "machine.toml"
        config.write_text(
            f"[catalogs.devices.h100]\nBW = {h100.BW / 2}\n"
            '[program]\ndevice = "h100"\ninputs = { traffic = [1000000, 2000000] }\n'
            '[[program.stages]]\nname = "copy"\ndemand = { memory = "traffic" }\n',
            encoding="utf-8",
        )
        with use_config(config):
            device: GPU = GPU_PRESETS["h100"]
            copy: Cost = Cost("copy", W=0, Q=1_000_000, S=0)
            seconds: float = score(copy, device)
            assert isclose(seconds, 2 * copy.Q / h100.BW)
        validation: dict[str, Any] = run_cli(work, "config", "validate", config.name)
        assert (
            validation["valid"] and Path(validation["sources"][-1]) == config.resolve()
        )
        solution: dict[str, Any] = run_cli(work, "solve", config.name)
        assert solution["feasible"] == 2 and solution["frontier"] == [0]
        assert isclose(solution["rows"][0]["metrics"]["latency_s"], seconds)

        # A real serving report also exercises packaged HTML, CSS and JavaScript.
        html: Path = work / "report.html"
        report: dict[str, Any] = run_cli(
            work, "fit", "llama3-8b", "--gpu", "h100", "--html", html.name
        )
        assert report["fits_vram"] and report["vram_weights_GiB"] > 0
        document: str = html.read_text(encoding="utf-8")
        assert "<style>" in document and "<script>" in document
    assert GPU_PRESETS["h100"] == h100
    assert not {"torch", "numpy"}.intersection(sys.modules)
    print(f"Verified proofline {package.version} using {extension}")


if __name__ == "__main__":
    main()
