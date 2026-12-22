"""Profiling policies affect parsing and replay; artifact identities remain invariant."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from proofline.hw_evidence import (
    inspect_inductor_cache,
    parse_ncu_csv,
    reconcile_hardware_evidence,
)

from proofline.config import ConfigError, use_config

CSV: str = (
    "ID,Kernel Name,Duration,Compute (SM) Throughput,DRAM Throughput,L2 Hit Rate,Theoretical Occupancy\n"
    ",,us,%,%,%,%\n"
    "1,K,2.4,72,30,39.99999,62.5\n"
)
PLAN: dict[str, Any] = {
    "kernel_schedules": [
        {"target": "K", "best_schedule": {"binding": "compute", "occupancy_pct": 75}}
    ]
}


def verdicts(counters: str | dict[str, Any]) -> dict[str, str]:
    report: dict[str, Any] = reconcile_hardware_evidence(PLAN, ncu_csv=counters)
    return {entry["check"]: entry["status"] for entry in report["reconciliation_checks"]}


def test_replay_under_new_policy_keeps_raw_evidence() -> None:
    report: dict[str, Any] = parse_ncu_csv(CSV)
    before: dict[str, str] = verdicts(report)
    assert before["bottleneck_wall_and_stalls"] == "CONFIRMED"
    assert before["theoretical_occupancy"] == "CONFIRMED"
    # The display reads 40.0%, but decisions use the exact counter.
    assert report["kernels"][0]["l2_hit_rate_pct"] == 40
    assert before["l2_cache_reuse"] == "WARN"

    adjustments: dict[str, int | float] = {
        "saturation_pct": 80,
        "l2_hit_pct": 39.99999,
        "occupancy_tolerance_pp": 12.49999,
    }
    with use_config({"catalogs": {"reconciliation": {"thresholds": adjustments}}}):
        updated: dict[str, str] = verdicts(report)
        assert updated == verdicts(CSV)
        assert updated["bottleneck_wall_and_stalls"] == "WARN"
        assert updated["theoretical_occupancy"] == "REFUTED"
        assert updated["l2_cache_reuse"] == "OBSERVATION_ONLY"
        assert report["kernels"][0]["inferred_wall_heuristic"] == "compute"
    assert before == verdicts(report)


def test_scoped_vendor_aliases(tmp_path: Path) -> None:
    alternate: str = CSV.replace("DRAM Throughput", "HBM busy")
    config: Path = tmp_path / "custom.toml"
    config.write_text('[catalogs.reconciliation.metrics]\ndram_throughput_pct = ["HBM Busy"]\n')
    with use_config(config):
        assert parse_ncu_csv(alternate)["kernels"][0]["dram_throughput_pct"] == 30
    assert parse_ncu_csv(alternate)["kernels"][0]["dram_throughput_pct"] is None


def test_invalid_rules_include_source_and_group() -> None:
    with use_config(
        {"catalogs": {"reconciliation": {"metrics": {"duration": ["DRAM Throughput"]}}}}
    ):
        with pytest.raises(ConfigError, match="reconciliation.metrics.*dram throughput"):
            parse_ncu_csv(CSV)
    with use_config({"catalogs": {"reconciliation": {"thresholds": {"l2_hit_pct": -1}}}}):
        with pytest.raises(ConfigError, match="reconciliation.thresholds.*l2_hit_pct"):
            verdicts(CSV)


def test_directory_and_symbol_define_cache_scope(tmp_path: Path) -> None:
    for folder, regs in (("hash_b", 96), ("hash_a", 128)):
        dest: Path = tmp_path / folder
        dest.mkdir()
        (dest / "K.json").write_text(
            json.dumps({"name": "K", "n_regs": regs, "num_warps": 4, "num_stages": 2})
        )
    with use_config({"catalogs": {"reconciliation": {"scan": {"max_files": 1}}}}):
        partial: dict[str, Any] = inspect_inductor_cache(tmp_path)
        assert partial["n_linked_kernels"] == 1
        assert partial["scan_telemetry"]["scan_truncated"]
    whole: dict[str, Any] = inspect_inductor_cache(tmp_path)
    assert [row["compiled_regs"] for row in whole["kernels"]] == [128, 96]


def test_sass_and_counter_rules_share_the_active_policy() -> None:
    plan: dict[str, Any] = {
        "kernel_schedules": [
            {
                "target": "K",
                "best_schedule": {"binding": "accelerator", "predicted_gmem_vector_128_plus": True},
            }
        ]
    }
    instructions: str = (
        "Function : K\n"
        "/*0000*/ LDG.E.128 R8, [R2.64] ;\n"
        "/*0010*/ LDG.E.128 R8, [R2.64] ;\n"
        "/*0020*/ LDG.E R8, [R2.64] ;\n"
        "/*0030*/ LDG.E R8, [R2.64] ;\n"
        "/*0040*/ EXIT ;\n"
    )

    def checks() -> dict[str, Any]:
        report: dict[str, Any] = reconcile_hardware_evidence(
            plan, ncu_csv=CSV, sass_dump=instructions
        )
        return {entry["check"]: entry for entry in report["reconciliation_checks"]}

    assert checks()["sass_gmem_vectorization"]["status"] == "CONFIRMED"
    options: dict[str, Any] = {
        "bindings": {"compute": ["accelerator"]},
        "thresholds": {"vectorized_loads_pct": 75},
    }
    with use_config({"catalogs": {"reconciliation": options}}):
        result: dict[str, Any] = checks()
        assert result["bottleneck_wall_and_stalls"]["status"] == "CONFIRMED"
        assert result["sass_gmem_vectorization"]["status"] == "REFUTED"
        assert "75%" in result["sass_gmem_vectorization"]["predicted"]
