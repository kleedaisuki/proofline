"""A worker can resume and retry a measured batch through the SDK, CLI or MCP."""

from __future__ import annotations

import io
import json
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline import OperatorOptSession
from proofline.commands.mcp.registry import dispatch
from proofline.commands.verbs.autoopt import _cmd_autoopt
from proofline.config import use_config


def _create(path: Path) -> OperatorOptSession:
    return OperatorOptSession.create(
        path,
        {"mode": "family", "family": "gemm", "m": 256, "n": 4096, "k": 4096},
        "h100",
        max_rounds=2,
        target_efficiency=0.99,
    )


def test_one_batch_survives_reload_across_transports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    path: Path = tmp_path / "session.json"
    initial: OperatorOptSession = _create(path)
    _cmd_autoopt(["next", "--state", str(path), "--batch-size", "8", "--json"])
    trials: list[dict[str, Any]] = json.loads(capsys.readouterr().out)[
        "proposed_candidates"
    ]
    assert len(trials) == 2
    assert trials == OperatorOptSession.load(path).next_batch(8)
    floor: float = initial.state["model_floor_us"]
    batch: list[dict[str, Any]] = [
        {
            "trial_key": trial["trial_key"],
            "measured_us": floor * (2 + i),
            "parity_passed": bool(i),
        }
        for i, trial in enumerate(trials)
    ]
    batch[0]["max_abs_diff"] = 0.1
    args: dict[str, Any] = {
        "state_path": str(path),
        "action": "observe",
        "observations": [*batch, batch[0]],
    }
    response: dict[str, Any] = dispatch("proofline_autoopt", args)
    assert response["accepted"] == 2
    assert [r["round"] for r in response["receipts"]] == [1, 2, 1]
    assert response["receipts"][-1]["replayed"]
    assert response["status"]["best_candidate_id"] == trials[1]["candidate_id"]
    assert response["status"]["stop_status"] == "STOP_BUDGET_REACHED"

    committed: bytes = path.read_bytes()
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(batch[::-1])))
    _cmd_autoopt(["observe", "--state", str(path), "--observations", "-", "--json"])
    replay: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert replay["accepted"] == 0
    assert [r["round"] for r in replay["receipts"]] == [2, 1]
    assert replay["status"] == response["status"]
    assert OperatorOptSession.load(path).next_batch() == []
    assert path.read_bytes() == committed


def test_rejected_batch_keeps_candidates_and_observations_atomic(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "session.json"
    session: OperatorOptSession = _create(path)
    first, second = session.next_batch(2)
    row: dict[str, Any] = {
        "trial_key": first["trial_key"],
        "measured_us": 30.0,
        "parity_passed": True,
    }
    other: dict[str, str] = _create(tmp_path / "other.json").next_batch(1)[0][
        "trial_key"
    ]
    before: bytes = path.read_bytes()
    for conflict in (
        {**row, "trial_key": {**second["trial_key"], "revision": "stale"}},
        {**row, "trial_key": other},
        {**row, "measured_us": 32.0},
        {**row, "max_abs_diff": 0.02},
    ):
        with pytest.raises(ValueError):
            session.observe([row, conflict])
        assert path.read_bytes() == before
        assert session.state["round"] == 0
        assert session.state["candidates"][first["candidate_id"]]["status"] == "pending"

    session.state["candidates"][first["candidate_id"]]["code"] = (
        "# different implementation"
    )
    with pytest.raises(ValueError, match="stale"):
        session.observe([row])


def test_legacy_state_replay_and_search_policy_pin(tmp_path: Path) -> None:
    path: Path = tmp_path / "session.json"
    session: OperatorOptSession = _create(path)
    cid: str = next(iter(session.state["candidates"]))
    session.record_trial(cid, session.state["model_floor_us"] * 2.0)
    state: dict[str, Any] = json.loads(path.read_text())
    del state["tuning_policy"], state["session_id"]
    del state["trials"][0]["trial_key"], state["trials"][0]["evidence_id"]
    path.write_text(json.dumps(state))
    with use_config(
        {"catalogs": {"tuning": {"default": {"factor_bounds": [0.2, 0.4]}}}}
    ):
        legacy: OperatorOptSession = OperatorOptSession.load(path)
        keys: list[dict[str, Any]] = legacy.next_batch(16, explore_neighbors=False)
    assert len(keys) == 1
    resumed: OperatorOptSession = OperatorOptSession.load(path)
    assert keys == resumed.next_batch(16, explore_neighbors=False)
    best_us: float = resumed.state["best_measured_us"]
    result: dict[str, Any] = resumed.observe(
        [
            {
                "trial_key": keys[0]["trial_key"],
                "parity_passed": True,
                "measured_us": best_us * 1.5,
            }
        ]
    )
    assert result["status"]["n_trials"] == 2
    assert result["status"]["best_measured_us"] == best_us
    assert max(result["status"]["calibration"]["factors"].values()) <= 0.4


def test_diagnostic_parity_has_authority_over_worker_claim(tmp_path: Path) -> None:
    session: OperatorOptSession = _create(tmp_path / "session.json")
    key: dict[str, str] = session.next_batch(1)[0]["trial_key"]
    item: dict[str, Any] = {
        "trial_key": key,
        "measured_us": 1.0,
        "parity_passed": True,
        "error_report": {"summary": {"primary_root_cause": "TF32_MANTISSA_TRUNCATION"}},
    }
    receipt: dict[str, Any] = session.observe([item])
    assert receipt["status"]["best_candidate_id"] is None
    assert receipt["status"]["calibration"]["model_type"] == "uncalibrated"
    assert session.observe([item])["accepted"] == 0
    with pytest.raises(ValueError, match="Conflicting"):
        session.observe([{**item, "parity_passed": False}])


def test_generated_harness_round_trip_on_cpu(tmp_path: Path) -> None:
    import torch

    session: OperatorOptSession = OperatorOptSession.create(
        tmp_path / "experiment.json",
        {
            "mode": "einsum",
            "equation": "ijk,jr,kr->ir",
            "dim_sizes": {"i": 8, "j": 32, "k": 4, "r": 16},
        },
        "cpu_avx512",
        dtype="fp32",
    )
    trial: dict[str, Any] = next(
        trial
        for trial in session.next_batch(12)
        if trial["candidate_id"] == "einsum_left_to_right_baseline"
    )
    harness: Path = tmp_path / "measure.py"
    harness.write_text(session.state["bench_harness_code"], encoding="utf-8")
    runner: dict[str, Any] = runpy.run_path(str(harness))

    def reference(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.einsum("ijk,jr,kr->ir", x, y, z)

    def left_to_right(
        x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
    ) -> torch.Tensor:
        return torch.einsum("ikr,kr->ir", torch.einsum("ijk,jr->ikr", x, y), z)

    generator: torch.Generator = torch.Generator().manual_seed(7)
    operands: tuple[torch.Tensor, ...] = tuple(
        torch.rand(shape, generator=generator)
        for shape in ((8, 32, 4), (32, 16), (4, 16))
    )
    observation: dict[str, Any] = runner["benchmark_candidate"](
        reference,
        left_to_right,
        operands,
        trial_key=trial["trial_key"],
        warmup=1,
        iters=3,
    )
    assert observation["parity_passed"] and observation["measured_us"] > 0
    result: dict[str, Any] = session.observe([observation])
    assert result["status"]["best_candidate_id"] == trial["candidate_id"]
    assert session.observe([observation])["accepted"] == 0


def test_wave_tail_cannot_restore_racing_atomic_split() -> None:
    from proofline import mutate_kernel_from_evidence

    result: dict[str, Any] = mutate_kernel_from_evidence(
        {"mode": "family", "family": "gemm"},
        {"split_k": 4},
        "h100",
        floor_us=8.0,
        measured_us=12.0,
        schedule_hint={"wave_efficiency": 0.2},
        error_report={"summary": {"primary_root_cause": "NONDETERMINISM_OR_RACE"}},
    )
    assert result["verdict"] == "FIX_CORRECTNESS_FIRST"
    assert result["mutated_config"]["split_k"] == 1
