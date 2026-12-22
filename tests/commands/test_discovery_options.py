"""An omitted switch inherits policy; explicit CLI and JSON booleans take precedence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.commands.mcp import discover, pareto
from proofline.commands.mcp.registry import dispatch
from proofline.config import use_config


def _request(capsys: pytest.CaptureFixture[str], *argv: str) -> dict[str, Any]:
    main([*argv, "--json"])
    return json.loads(capsys.readouterr().out)


def test_precision_search_policy_is_reversible(capsys: pytest.CaptureFixture[str]) -> None:
    base: tuple[str, ...] = ("pareto", "op", "gemm", "--m", "16", "--n", "32", "--k", "64")
    args: dict[str, Any] = {"action": "operator", "op_family": "gemm", "m": 16, "n": 32, "k": 64}
    flags: dict[str, bool] = {"use_cuda_graph": False, "include_sparse": False, "include_low_rank": False}
    with use_config({"catalogs": {"precision_policy": {"search": flags}}}):
        properties: dict[str, Any] = pareto.description()["inputSchema"]["properties"]
        assert all(properties[name]["default"] is value for name, value in flags.items())
        inherited: dict[str, Any] = _request(capsys, *base)
        assert inherited == dispatch("proofline_pareto", args)
        assert inherited["spec"]["use_cuda_graph"] is False
        enabled: dict[str, Any] = _request(capsys, *base, "--use-cuda-graph", "--sparse", "--low-rank")
        assert enabled == dispatch("proofline_pareto", args | dict.fromkeys(flags, True))
        assert enabled["spec"]["use_cuda_graph"] is True
        assert enabled["n_recipes_evaluated"] > inherited["n_recipes_evaluated"]
    assert _request(capsys, *base, "--no-use-cuda-graph", "--no-sparse", "--no-low-rank") == inherited
    with pytest.raises(ValueError, match="boolean"):
        dispatch("proofline_pareto", args | {"use_cuda_graph": None})


def test_atomic_dims_and_action_specific_proof_defaults(capsys: pytest.CaptureFixture[str]) -> None:
    base: tuple[str, ...] = ("discover", "einsum", "mk,kn->mn", "--dims", "m=8,n=16,k=32")
    args: dict[str, Any] = {
        "action": "einsum",
        "equation": "mk,kn->mn",
        "dim_sizes": {"m": 8, "n": 16, "k": 32},
    }
    with use_config({"defaults": {"discover": {"atomic_dims": " k "}}}):
        branches: dict[str, Any] = {
            entry["if"]["properties"]["action"]["const"]: entry["then"]["properties"]
            for entry in discover.description()["inputSchema"]["allOf"]
        }
        assert branches["einsum"]["atomic_dims"]["default"] == ["k"]
        assert branches["einsum"]["verify_z3"]["default"] is False
        assert branches["monoid"]["verify_z3"]["default"] is True
        default: dict[str, Any] = _request(capsys, *base)
        cleared: dict[str, Any] = _request(capsys, *base, "--atomic-dims", "")
        # Contraction plans use tuples internally and JSON arrays on both wires.
        assert default == json.loads(json.dumps(dispatch("proofline_discover", args)))
        assert cleared == json.loads(json.dumps(dispatch("proofline_discover", args | {"atomic_dims": []})))
        assert default["hbl_multilevel_bound"]["atomic_dims"] == ["k"]
        assert cleared["hbl_multilevel_bound"]["atomic_dims"] == []


def test_monoid_lowering_switches_follow_active_catalog(capsys: pytest.CaptureFixture[str]) -> None:
    expression: str = "x=sum_k(A[i,k]*B[j,k]); sum_j(exp(x)*C[j,d])/sum_j(exp(x))"
    base: tuple[str, ...] = (
        "discover",
        "monoid",
        expression,
        "--dims",
        "i=16,j=128,k=16,d=32",
        "--emit-triton",
    )
    args: dict[str, Any] = {
        "action": "monoid",
        "expression": expression,
        "dim_sizes": {"i": 16, "j": 128, "k": 16, "d": 32},
        "emit_triton": True,
    }
    flags: dict[str, bool] = {
        "verify_z3": False,
        "verify_cpu": False,
        "split_axis": False,
        "emit_backward_remat": False,
    }
    with use_config({"catalogs": {"monoids": {"policy": flags}}}):
        omitted: dict[str, Any] = _request(capsys, *base)
        assert omitted["z3_proof"] is omitted["cpu_parity"] is None
        assert omitted["triton_emit"]["code"] == dispatch("proofline_discover", args)["triton_emit"]["code"]
        assert omitted["triton_emit"]["split_axis_enabled"] is False
        assert omitted["triton_emit"]["backward_remat_emitted"] is False
        enabled: dict[str, Any] = _request(capsys, *base, "--split-axis", "--backward-remat")
        assert enabled["triton_emit"]["split_axis_enabled"] is True
        assert enabled["triton_emit"]["backward_remat_emitted"] is True


def test_graph_and_recurrence_policy_with_output_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    flags: dict[str, bool] = {"eval_mode": False, "verify_numeric": False, "emit_scaffold": False}
    with use_config({"defaults": {"discovery_api": flags}}):
        base: tuple[str, ...] = ("discover", "egraph", "mla_decode")
        graph: dict[str, Any] = _request(capsys, *base)
        assert graph == dispatch("proofline_discover", {"action": "egraph", "preset": "mla_decode"})
        assert graph["eval_mode"] is False and graph["numerical_equivalence_witness"]["verified"] is None
        folded: dict[str, Any] = _request(capsys, *base, "--eval-mode", "--verify")
        assert folded["eval_mode"] and folded["numerical_equivalence_witness"]["verified"]
        assert _request(capsys, "discover", "semiring", "mamba2")["code"] is None
        output: Path = tmp_path / "scan.py"
        scaffold: dict[str, Any] = _request(capsys, "discover", "semiring", "mamba2", "--out", str(output))
        assert output.read_text(encoding="utf-8") == scaffold["code"]
