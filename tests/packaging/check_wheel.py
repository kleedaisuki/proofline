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
from proofline._native import emission, engine, profile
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
    payload: dict[str, Any] = json.loads(proc.stdout)
    return payload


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
    for entry in [
        *sources.rglob("*.pyi"),
        *(sources / "config").rglob("*.json"),
        *(sources / "skills").rglob("*.md"),
    ]:
        relative: Path = entry.relative_to(sources)
        assert (installed / relative).read_bytes() == entry.read_bytes(), relative
    assets: Path = Path("presentation/assets")
    for asset in (sources / assets).iterdir():
        if asset.suffix in {".js", ".css"}:
            assert (installed / assets / asset.name).read_bytes() == asset.read_bytes()

    # Compilation from native IR must work in the dependency-free environment
    # used by wheel builders. The emitters package their runtime as source.
    study: proofline.Engine = proofline.Engine("h100", "fp32")
    revision: str = study.native.target.revision()
    assert set(profile.builtin_targets()) == set(GPU_PRESETS)
    # A compiler can preserve the catalog's keys and lengths while corrupting
    # its field values. Compare each compiled record with the installed JSON.
    for key, gpu in GPU_PRESETS.items():
        compiled: str = profile.builtin_target(key).revision()
        assert compiled == gpu.resource_profile().revision(), key
    assert revision == profile.builtin_target("h100").revision()
    kernel: emission.KernelProgram = emission.KernelProgram(
        "pointwise", 1, [("relu", [0], None), ("mul", [0, 1], None)]
    )
    workload: engine.Workload = engine.Workload([], 0.0, 0.0, 1, 8, 4)
    for backend in ("triton", "cuda"):
        artifact: engine.Compilation = study.native.compile(
            [("unit", kernel, 0)], [workload], backend, "fp32", "exact", "hybrid", True
        )
        assert artifact.target_revision == revision and artifact.decisions[0].variants
        assert "dispatch_unit" in artifact.source
        compile(artifact.source, f"wheel-{backend}.py", "exec")

    # Cross the Python/native boundary twice with the same data, by API and CLI.
    h100: GPU = GPU_PRESETS["h100"]
    with TemporaryDirectory() as td:
        work: Path = Path(td)
        # A shell agent discovers tasks without a checkout, model or extra installation.
        index: dict[str, Any] = run_cli(work, "skill", "--list")
        compile_topic: str = next(
            row["path"] for row in index["topics"] if row["topic"] == "compile"
        )
        page: dict[str, Any] = run_cli(work, "skill", compile_topic)
        assert page["version"] == package.version
        assert page["markdown"] == (
            installed / "skills/proofline" / compile_topic
        ).read_text(encoding="utf-8")
        # A wheel-only host can compile author syntax with no framework
        # installation. Check the same path a user runs out of tree.
        layer: Path = work / "layer.py"
        layer.write_text(
            "from torch.nn import Module\n"
            "class Layer(Module):\n"
            "    def forward(self, x): return (x + 1) * x\n",
            encoding="utf-8",
        )
        ir: dict[str, Any] = run_cli(
            work,
            "source",
            "optimize",
            layer.name,
            "--entry",
            "Layer",
            "--input",
            "8,16",
        )
        assert ir["classes"][0]["symbol"] == "layer.Layer"
        body: dict[str, Any] = ir["optimization"]["functions"][0]["blocks"][0]
        assert len(body["launches"][0]["members"]) == 2
        # A lower peak can justify a more expensive product tree. Emit both
        # forms directly from the installed wheel, with torch absent.
        layer.write_text(
            "from torch.nn import Module\n"
            "class Layer(Module):\n"
            "    def forward(self, x, u, d): return (x @ u) @ d\n",
            encoding="utf-8",
        )
        published: dict[str, Any] = run_cli(
            work,
            "source",
            "optimize",
            layer.name,
            "--entry",
            "Layer",
            "--input",
            "x=8,16",
            "--input",
            "u=16,256",
            "--input",
            "d=256,16",
            "--semantics",
            "algebraic",
            "--objective",
            "memory",
            "--emit-source",
            "out",
            "--emit-patch",
            "layer.patch",
        )
        assert published["deployment"]["files"] == ["layer.py"]
        optimized: str = (work / "out" / "layer.py").read_text(encoding="utf-8")
        assert "x @ (u @ d)" in optimized
        assert "x @ (u @ d)" in (work / "layer.patch").read_text(encoding="utf-8")
        assert "(x @ u) @ d" in layer.read_text(encoding="utf-8")
        compile(optimized, "layer.py", "exec")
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
        assert (
            study.fit("llama3-8b").slo["vram_weights_GiB"] == report["vram_weights_GiB"]
        )
        document: str = html.read_text(encoding="utf-8")
        assert "<style>" in document and "<script>" in document
    assert GPU_PRESETS["h100"] == h100
    assert not {"torch", "numpy"}.intersection(sys.modules)
    print(f"Verified proofline {package.version} using {extension}")


if __name__ == "__main__":
    main()
