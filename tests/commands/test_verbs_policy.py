"""User policies flow through nested subparsers and across command transports."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

from proofline.commands.mcp.plan import invoke
from proofline.commands.verbs.autoloop import (
    _baseline_spec_source_sha256,
    _load_candidates,
)
from proofline.commands.verbs.forge import _parse_args as parse_forge
from proofline.commands.verbs.lint_triton import parse_blocks, parse_grid
from proofline.commands.verbs.plan import _cmd_plan
from proofline.commands.verbs.schedule import _cmd_schedule
from proofline.commands.verbs.verify_ptx import resolve_ptx_arch, resolve_triton_gpu
from proofline.config import use_config


def test_nested_default_scope_and_precedence() -> None:
    with use_config({"defaults": {"analysis": {"gpu": "h200"}, "forge": {"m": 513, "n": 189}}}):
        plan: Namespace = parse_forge(["scaffold", "gemm", "--n", "195"])
        assert (plan.gpu, plan.m, plan.n) == ("h200", 513, 195)
        with use_config({"defaults": {"forge": {"gpu": "h100", "kernels": 13}}}):
            assert parse_forge(["launch", "--exec-us", "5"]).kernels == 13
            assert parse_forge(["launch", "--exec-us", "5"]).gpu == "h100"
            assert parse_forge(["launch", "--exec-us", "5", "--gpu", "v100"]).gpu == "v100"
        assert parse_forge(["scaffold", "gemm"]).gpu == "h200"


def test_mode_specific_plan_defaults_match_across_transports(capsys: pytest.CaptureFixture[str]) -> None:
    model: str = "llama3-8b"
    with use_config({"defaults": {"plan_lora": {"lora_rank": 7}, "plan_grpo": {"group_size": 5}}}):
        _cmd_plan([model, "--mode", "lora", "--json"])
        cli: dict[str, Any] = json.loads(capsys.readouterr().out)
        mcp: dict[str, Any] = invoke({"target": model, "mode": "lora"})
        assert cli["lora_rank"] == mcp["lora_rank"] == 7
        assert cli["trainable_params_M"] == mcp["trainable_params_M"]
        _cmd_plan([model, "--mode", "grpo", "--json"])
        grpo: dict[str, Any] = json.loads(capsys.readouterr().out)
        assert grpo["group_size"] == 5
        assert grpo["lora_rank"] == 0
        assert invoke({"target": model, "mode": "lora", "lora_rank": 11})["lora_rank"] == 11


@pytest.mark.parametrize(
    ("target", "shape"),
    [("llama3-8b", None), ("torch.nn:Linear(16, 8)", "2,16")],
)
def test_parallel_plan_honors_world_size(
    target: str, shape: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    argv: list[str] = [target, "--mode", "parallel", "--gpu", "h100", "--json"]
    if shape is not None:
        argv.extend(["--input", shape])
    with use_config({"defaults": {"plan_parallel": {"world_size": 2}}}):
        _cmd_plan(argv)
        report: dict[str, Any] = json.loads(capsys.readouterr().out)
        assert report["world_size"] == 2
        assert report["num_candidates"] > 0


def test_target_vocabulary_comes_from_the_audit_catalog() -> None:
    with use_config({"catalogs": {"ptx_audit": {"default": {"targets": {"sm90": {"device": "h200"}}}}}}):
        assert resolve_triton_gpu("sm_90a", command="verify-ptx") == "h200"
        assert resolve_ptx_arch("sm_90a", command="verify-ptx") == "sm_90a"
        assert resolve_ptx_arch("h200", command="verify-ptx").startswith("sm90")
        with pytest.raises(ValueError, match="Multi-GPU"):
            resolve_triton_gpu("2xh100", command="verify-ptx")


def test_lint_launch_geometry() -> None:
    assert parse_grid("8, 3") == (8, 3)
    assert parse_blocks("M=2,N=17") == {"M": 2, "N": 17}
    with pytest.raises(ValueError, match="Duplicate"):
        parse_blocks("M=2,M=3")
    with pytest.raises(ValueError, match="empty"):
        parse_grid("8,,3")


def test_candidate_file_keeps_stable_identifiers(tmp_path: Path) -> None:
    single: Path = tmp_path / "entry.json"
    single.write_text("{}", encoding="utf-8")
    batch: Path = tmp_path / "entries.json"
    batch.write_text('[{}, {"id":" customised "}]', encoding="utf-8")
    candidates: list[dict[str, Any]] = _load_candidates([str(single), str(batch)])
    assert [entry["id"] for entry in candidates] == ["0:entry.json", "1:entries.json#0", "customised"]
    batch.write_text('[{"duration": 1e500}]', encoding="utf-8")
    with pytest.raises(ValueError, match="entries.json"):
        _load_candidates([str(batch)])


def test_recipe_uses_the_underlying_model_source(tmp_path: Path) -> None:
    model: Path = tmp_path / "recipe.py"
    model.write_text("def build(): pass", encoding="utf-8")
    direct: str = f"{model}:build"
    with use_config({"catalogs": {"targets": {"sample": {"target": direct}}}}):
        digest: str | None = _baseline_spec_source_sha256("@sample")
        assert digest and digest == _baseline_spec_source_sha256(direct)
        model.write_text("def build(): return None", encoding="utf-8")
        assert _baseline_spec_source_sha256("@sample") != digest


def test_composed_recipe_serves_both_fusion_commands(capsys: pytest.CaptureFixture[str]) -> None:
    from proofline.commands.verbs.blueprint import _cmd_blueprint

    recipe: dict[str, Any] = {
        "extends": "linear",
        "input": "2,32",
        "params": {"in_features": 32, "out_features": 16},
    }
    with use_config({"catalogs": {"targets": {"small": recipe}}}):
        _cmd_plan(["@small", "--mode", "fuse", "--json"])
        alias: dict[str, Any] = json.loads(capsys.readouterr().out)
        _cmd_blueprint(["@small", "--json"])
        direct: dict[str, Any] = json.loads(capsys.readouterr().out)
        assert direct["model"] == alias["model"] == "Linear"
        assert direct["n_ops_unfused"] == alias["n_ops_unfused"] > 0
        assert direct["HBM_unfused_MB"] == alias["HBM_unfused_MB"]


def test_configured_operation_and_schedule_domains(capsys: pytest.CaptureFixture[str]) -> None:
    policy: dict[str, Any] = {
        "nongemm": {
            "test_op": {"extends": "rmsnorm", "alu_per_element": 6},
            "compact": {"extends": "reduction", "threads": [128]},
        },
    }
    with use_config({"catalogs": policy}):
        _cmd_schedule(["reduction", "--op", "test_op", "--policy", "compact", "--json"])
        report: dict[str, Any] = json.loads(capsys.readouterr().out)
        assert report["op_kind"] == "test_op"
        assert report["best_schedule"]["block_threads"] == 128


def test_family_policy_default_drives_both_transports(capsys: pytest.CaptureFixture[str]) -> None:
    from proofline.commands.mcp import schedule
    from proofline.commands.targets import validate_catalogs
    from proofline.config import ConfigError

    domains: dict[str, Any] = {
        "compact": {"extends": "reduction", "threads": [128]},
        "wide": {"extends": "reduction", "threads": [256]},
    }
    with use_config(
        {
            "catalogs": {"nongemm": domains},
            "defaults": {"schedule": {"reduction_policy": "compact", "op": "RMSNorm"}},
        }
    ):
        validate_catalogs()
        _cmd_schedule(["reduction", "--json"])
        cli: dict[str, Any] = json.loads(capsys.readouterr().out)
        mcp: dict[str, Any] = schedule.invoke({"family": "reduction"})
        assert cli["op_kind"] == mcp["op_kind"] == "rmsnorm"
        assert cli["best_schedule"]["block_threads"] == mcp["best_schedule"]["block_threads"] == 128
        explicit: dict[str, Any] = schedule.invoke({"family": "reduction", "policy": "wide"})
        assert explicit["best_schedule"]["block_threads"] == 256
        schemas: list[dict[str, Any]] = schedule.description()["inputSchema"]["oneOf"]
        advertised: dict[str, str] = {
            entry["properties"]["family"]["const"]: entry["properties"]["policy"]["default"]
            for entry in schemas
            if "default" in entry["properties"]["policy"]
        }
        assert advertised == {"reduction": "compact"}
    with use_config({"defaults": {"schedule": {"moe_policy": "reduction"}}}):
        with pytest.raises(ConfigError, match=r"defaults\.schedule\.moe_policy: .*expected MoE"):
            validate_catalogs()


def test_gemm_certificate_proves_the_selected_policy(capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("z3")
    policy: dict[str, Any] = {"narrow": {"extends": "gemm", "tiles": [[64, 64]]}}
    with use_config({"catalogs": {"schedules": policy}}):
        _cmd_schedule(["gemm", "--policy", "narrow", "--z3", "--top-k", "1", "--json"])
        report: dict[str, Any] = json.loads(capsys.readouterr().out)
        selected: dict[str, Any] = report["best_schedule"]
        proof: dict[str, Any] = report["z3_certificate"]
        witness: dict[str, Any] = proof["witness_schedule"]
        assert selected["BLOCK_M"] == selected["BLOCK_N"] == 64
        assert witness["BLOCK_SIZE_M"] == witness["BLOCK_SIZE_N"] == 64
        assert proof["n_domain_candidates"] > 1
