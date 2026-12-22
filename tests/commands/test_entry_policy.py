"""Exercise the same configured command line a developer or CI job runs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.commands.targets import TARGETS, validate_catalogs
from proofline.config import ConfigError, use_config


def test_config_precedence_and_no_snapshot_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "proofline.toml").write_text(
        '[defaults.analysis]\ngpu = "h100"\n[defaults.check]\nprompt_len = 213\n',
        encoding="utf-8",
    )
    env: Path = tmp_path / "user.json"
    env.write_text('{"defaults":{"check":{"prompt_len":237,"gen_len":12}}}', encoding="utf-8")
    monkeypatch.setenv("PROOFLINE_CONFIG", str(env))
    overlay: Path = tmp_path / "model.toml"
    overlay.write_text(
        '[defaults.check]\ngpu = "h200"\nprompt_len = 345\n[catalogs.targets.chat]\ntarget = "llama3-8b"\n',
        encoding="utf-8",
    )
    report: dict[str, Any]
    main(["--config", str(overlay), "check", "@chat", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert (report["device"], report["prompt_len"], report["gen_len"]) == ("H200", 345, 12)
    main(["check", "@chat", "--prompt-len", "18", "--json", f"--config={overlay}"])
    report = json.loads(capsys.readouterr().out)
    assert (report["device"], report["prompt_len"]) == ("H200", 18)
    main(["check", "llama3-8b", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert (report["device"], report["prompt_len"]) == ("H100", 237)


def test_factory_recipe_overrides_and_one_forward_for_certificate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("z3")
    marker: Path = tmp_path / "trace.log"
    model: Path = tmp_path / "block.py"
    model.write_text(
        """from pathlib import Path
from torch import Tensor, nn

class Projection(nn.Linear):
    def forward(self, x: Tensor) -> Tensor:
        with Path(MARKER).open("a", encoding="utf-8") as log:
            log.write("call\\n")
        return super().forward(x)
""".replace("MARKER", repr(str(marker))),
        encoding="utf-8",
    )
    overlay: dict[str, Any] = {
        "catalogs": {
            "targets": {
                "projection": {
                    "extends": "linear",
                    "target": f"{model}:Projection",
                    "input": "2,512",
                }
            }
        },
        "defaults": {"check": {"gpu": "h100"}},
    }
    with use_config(overlay):
        assert TARGETS["projection"].spec.endswith("(in_features=512,out_features=512,bias=False)")
        assert not marker.exists()
        main(["check", "@projection", "--input", "256,512", "--formal-z3", "--json"])
    report: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert marker.read_text(encoding="utf-8").splitlines() == ["call"]
    assert report["W_GFLOP"] == 2 * 256 * 512 * 512 / 1e9
    assert report["z3_certificate"]["phase"] == "forward"
    assert report["z3_certificate"]["T_abs_floor_us"] == report["T_abs_floor_fwd_us"] == 1


def test_partial_check_and_diff_preserve_diagnostics_without_gate_speedup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model: Path = tmp_path / "branch.py"
    model.write_text(
        """from torch import Tensor, nn
class Branch(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        y: Tensor = x.relu()
        if y.device.type == "meta":
            raise RuntimeError("operator lacks meta implementation")
        return y @ y.T
""",
        encoding="utf-8",
    )
    target: str = f"{model}:Branch"
    with pytest.raises(SystemExit) as failure:
        main(["check", target, "--input", "16,32", "--formal-z3", "--json"])
    output: pytest.CaptureResult[str] = capsys.readouterr()
    report: dict[str, Any] = json.loads(output.out)
    assert failure.value.code == 1 and "incomplete trace" in output.err
    assert not report["ok"] and "lacks meta" in report["error"]
    assert report["trace_status"] == "partial" and report["n_ops"] == 1
    assert "z3_certificate" not in report
    with pytest.raises(SystemExit):
        main(["check", target, "--input", "16,32"])
    output = capsys.readouterr()
    assert "T_fwd" not in output.out and "lacks meta" in output.err
    with pytest.raises(SystemExit) as gate:
        main(["diff", "torch.nn:ReLU", target, "--input", "16,32", "--fail-on-regression", "5", "--json"])
    result: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert gate.value.code == 1
    assert result["gate_status"] == "UNEVALUABLE_INCOMPLETE_TRACE"
    assert not result["gate_passed"] and result["metrics"] == []
    assert "lacks meta" in result["trace_errors"]["candidate"]


def test_malformed_reference_and_input_fields_identify_source() -> None:
    with use_config({"catalogs": {"targets": {"broken": {"target": "torch.nn:ReLU", "input": "2,-1"}}}}):
        with pytest.raises(ConfigError, match=r"targets\.broken.*dimensions"):
            TARGETS["broken"]
    with use_config({"defaults": {"fit": {"quant": "unknown-precision"}}}):
        with pytest.raises(ConfigError, match=r"defaults\.fit\.quant"):
            validate_catalogs()


def test_catalog_inspection_and_llm_check_stay_torch_free() -> None:
    script: str = """
import sys
from proofline.cli import main
main(['check', 'llama3-8b', '--gen-len', '4', '--json'])
assert not {'torch', 'numpy', 'sympy', 'z3'} & sys.modules.keys()
"""
    proc: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-B", "-c", script], capture_output=True, text=True, check=True
    )
    assert json.loads(proc.stdout)["gen_len"] == 4


def test_complete_workload_from_one_document(capsys: pytest.CaptureFixture[str]) -> None:
    config: str = str(Path(__file__).resolve().parents[2] / "examples" / "workloads.toml")

    def job(*argv: str) -> dict[str, Any]:
        main(["--config", config, *argv, "--json"])
        return json.loads(capsys.readouterr().out)

    check: dict[str, Any] = job("check")
    assert check["W_GFLOP"] == 2 * 32 * 768**2 / 1e9
    assert (check["model"], check["device"], check["input_spec"]) == ("Linear", "H100", "32,768")
    narrower: dict[str, Any] = job("check", "@narrow", "--input", "8,768")
    assert narrower["W_GFLOP"] == check["W_GFLOP"] / 8
    comparison: dict[str, Any] = job("diff")
    assert comparison["label_a"] == "@projection" and comparison["label_b"] == "@narrow"
    assert comparison["gate_status"] == "PASS"
    plan: dict[str, Any] = job("fit", "--prompt-len", "256")
    assert plan["prompt_len"] == 256 and plan["gen_len"] == 128
    assert [row["kv_dtype"] for row in plan["sweep"]] == ["bf16", "fp8"]
    assert {row["device"] for row in plan["economics"]} == {"H100", "H200"}


def test_targets_still_required_with_no_defaults(capsys: pytest.CaptureFixture[str]) -> None:
    for verb in ("check", "diff", "fit"):
        with pytest.raises(SystemExit) as missing:
            main([verb])
        assert missing.value.code == 2
        assert "required" in capsys.readouterr().err


def test_inductor_gap_reads_debug_directory_and_traces_real_model(tmp_path: Path) -> None:
    model: Path = tmp_path / "projection.py"
    model.write_text(
        """from torch import nn

def block() -> nn.Module:
    return nn.Sequential(nn.Linear(512, 512, bias=False), nn.GELU(), nn.LayerNorm(512))
""",
        encoding="utf-8",
    )
    run: Path = tmp_path / "torch_compile_debug" / "run_1" / "torchinductor" / "model__0_inference_0.0"
    run.mkdir(parents=True)
    (run / "output_code.py").write_text(
        """def call(args):
    x, w = args
    buf0 = empty_strided_cuda((256, 512), (512, 1), torch.bfloat16)
    buf1 = empty_strided_cuda((256, 512), (512, 1), torch.bfloat16)
    extern_kernels.mm(x, w, out=buf0)
    triton_poi_fused_gelu_0.run(buf0, buf1)
    triton_red_fused_layer_norm_1.run(buf1, buf0)
    return (buf0,)
""",
        encoding="utf-8",
    )
    command: list[str] = [
        sys.executable,
        "-B",
        "-m",
        "proofline.cli",
        "gap",
        f"{model}:block",
        "--input",
        "256,512",
        "--inductor-code",
        str(tmp_path / "torch_compile_debug"),
        "--gpu",
        "h100",
        "--dtype",
        "bf16",
        "--json",
    ]
    proc: subprocess.CompletedProcess[str] = subprocess.run(
        command, capture_output=True, text=True, check=True
    )
    report: dict[str, Any] = json.loads(proc.stdout)
    assert (report["model"], report["device"]) == ("Sequential", "H100")
    assert report["inductor_kernels"] == 3 and report["canonical_optimal_nodes"] >= 1
    assert report["inductor_intermediate_alloc_MB"] == 0.5243
    assert report["n_fusion_breaks"] == 1
    assert report["fusion_breaks"][0]["next_kernel"] == "triton_red_fused_layer_norm_1"
    assert report["extern_epilogue_candidates"][0]["prev_kernel"] == "extern_kernels.mm"


def test_sweep_metadata_describes_the_effective_device_format(capsys: pytest.CaptureFixture[str]) -> None:
    sweep: dict[str, Any] = {"formats": [{"fmt": "w4a16"}, {"fmt": "w4a16", "kv_dtype": "bf16"}]}
    with use_config({"catalogs": {"quantization_sweeps": {"mixed": sweep}}}):
        main(["fit", "llama3-8b", "--gpu", "v100", "--sweep", "mixed", "--json"])
        rows: list[dict[str, Any]] = json.loads(capsys.readouterr().out)["sweep"]
    assert [row["kv_dtype"] for row in rows] == ["fp16", "bf16"]
    for row in rows:
        assert row["quant_label"].endswith("KV-" + row["kv_dtype"].upper())
