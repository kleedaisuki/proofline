"""Public search and evidence must use the same domain and scoped hardware."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from proofline import (
    GPU_PRESETS,
    prove_schedule_z3,
    solve_2d_tile_pareto,
    solve_gemm_schedule,
)
from proofline.config import ConfigError, use_config
from proofline.scheduling.spatial import Extent


def test_named_domain_round_trip_and_exact_proof(tmp_path: Path) -> None:
    config: Path = tmp_path / "custom.toml"
    config.write_text(
        """version = 1

[catalogs.schedules.skinny]
extends = "gemm"
tiles = [[16, 32], [32, 32]]
block_k = [16]
warps = [4]
async_stages = [1]
modes = ["data_parallel", "split_k_two_stage"]
split_k = [2]
ranking = ["workspace", "latency"]
""",
        encoding="utf-8",
    )
    proc: subprocess.CompletedProcess[str] = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "proofline.cli",
            "--config",
            str(config),
            "schedule",
            "gemm",
            "--m",
            "64",
            "--n",
            "128",
            "--k",
            "512",
            "--gpu",
            "h100",
            "--policy",
            "skinny",
            "--top-k",
            "1",
            "--json",
            "--z3",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result: dict[str, Any] = json.loads(proc.stdout)
    assert result["n_candidates_evaluated"] == result["n_feasible"] == 4
    assert len(result["top_candidates"]) == 1
    assert result["best_schedule"]["schedule_kind"] == "data_parallel"
    assert result["alternatives"][0]["split_k"] == 2
    certificate: dict[str, Any] = result["z3_certificate"]
    assert certificate["n_domain_candidates"] == 4
    assert certificate["status"] == "SAT"
    with use_config(config):
        report: dict[str, Any] = solve_gemm_schedule(
            64, 128, 512, device="h100", policy="skinny", top_k=1
        )
        assert result["best_schedule"] == report["best_schedule"]
        with use_config({"catalogs": {"schedules": {"skinny": {"block_k": [1]}}}}):
            # A user grid that excludes every legal K atom never admits an invented tile.
            assert (
                solve_gemm_schedule(64, 128, 512, device="h100", policy="skinny")["n_feasible"] == 0
            )
            assert (
                prove_schedule_z3(64, 128, 512, device="h100", policy="skinny")["status"]
                == "EMPTY_SEARCH_SPACE"
            )


def test_objectives_and_cache_lifetime() -> None:
    def expert() -> dict[str, Any]:
        return solve_gemm_schedule(192, 2304, 5120, device="rtx5090_measured")

    first: dict[str, Any] = expert()
    fastest: dict[str, Any] = first["best_schedule"]
    assert fastest["schedule_kind"] == "stream_k_persistent"
    first["top_candidates"][0]["smem_bank_audit"].clear()
    first["best_schedule"]["triton_config"].clear()
    first["rejection_histogram"].clear()
    first["rejected_candidates"][0]["tile"].clear()
    first["numerical_contract"].clear()
    fresh: dict[str, Any] = expert()
    assert fresh["top_candidates"][0]["smem_bank_audit"]
    assert fresh["best_schedule"]["triton_config"]
    assert fresh["rejection_histogram"]
    assert fresh["rejected_candidates"][0]["tile"]
    assert fresh["numerical_contract"]

    def ranked(primary: str) -> dict[str, Any]:
        with use_config({"catalogs": {"schedules": {"gemm": {"ranking": [primary, "latency"]}}}}):
            return expert()["best_schedule"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        occupancy, workspace = pool.map(ranked, ("occupancy", "workspace"))
    assert occupancy["occupancy_pct"] > fastest["occupancy_pct"]
    assert workspace["split_k_workspace_mib"] == 0 < fastest["split_k_workspace_mib"]
    assert expert() == fresh


def test_custom_spatial_domain_and_callback_provenance() -> None:
    calls: list[tuple[int, int]] = []

    def extent(h: int, w: int) -> Extent:
        calls.append((h, w))
        return (
            h + 2,
            w + 2,
            1,
            (h + 2) * (w + 2) / (h * w),
            {0: h + 2},
            {0: w + 2},
            {0: 1},
            {0: 1},
            2e8,
        )

    with use_config(
        {
            "catalogs": {
                "schedules": {
                    "window": {
                        "extends": "spatial",
                        "tiles": [[32, 32], [32, 16]],
                        "channels": [8, 16],
                        "warps": [4],
                    }
                }
            }
        }
    ):
        rep: dict[str, Any] = solve_2d_tile_pareto(
            h_max=17,
            w_max=15,
            c_max=8,
            batch_size=4,
            n_bufs=2,
            b_elem=2,
            est_regs_fn=lambda r: 24 + 4 * r,
            extent_fn=extent,
            device=GPU_PRESETS["h100"],
            policy="window",
        )
    assert calls == [(17, 15)]
    assert rep["feasible"] and rep["alternatives"] == []
    assert rep["best"]["nh_m"] == {0: 19}
    assert rep["best"]["smem_b"] == 2 * 19 * 17 * 8 * 2
    assert rep["best"]["ctas"] == 4


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("warps", [0]),
        ("block_k", [False]),
        ("ranking", ["typo"]),
        ("modes", ["typo"]),
        ("issue_efficiency_by_area", [[1024, 1.1]]),
        ("tiles", [[16, 32, 64]]),
    ],
)
def test_bad_axes_are_local_to_their_catalog(key: str, value: Any) -> None:
    with use_config({"catalogs": {"schedules": {"gemm": {key: value}}}}):
        with pytest.raises(ConfigError, match=rf"catalogs.schedules.gemm.*{key}"):
            solve_gemm_schedule(16, 16, 16)


def test_static_witness_uses_full_precision_with_custom_ranking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The native witness and Z3 see the same full domain as the configured caller."""
    options: dict[str, Any] = {
        "tiles": [[16, 16], [32, 32]],
        "block_k": [16],
        "warps": [4],
        "async_stages": [1, 2],
        "modes": ["data_parallel", "split_k_two_stage"],
        "split_k": [2],
        "ranking": ["workspace", "wave"],
    }
    with use_config({"catalogs": {"schedules": {"gemm": options}}}):
        oracle: dict[str, Any] = prove_schedule_z3(64, 128, 512, device="h100")
        monkeypatch.setitem(sys.modules, "z3", None)
        native: dict[str, Any] = prove_schedule_z3(64, 128, 512, device="h100")
        assert native["solver"] == "static_fallback"
        assert native["n_domain_candidates"] == oracle["n_domain_candidates"] == 8
        assert native["witness_est_us_exact"] == oracle["witness_est_us_exact"]
        latency: float = native["witness_est_us_exact"]
        lower: float = math.nextafter(latency, 0.0)
        assert prove_schedule_z3(64, 128, 512, device="h100", target_us=lower)["status"] == "UNSAT"
        assert prove_schedule_z3(64, 128, 512, device="h100", target_us=latency)["status"] == "SAT"
