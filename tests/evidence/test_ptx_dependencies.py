"""Static block semantics and configuration-scoped PTX diagnostics."""

from typing import Any

import pytest
from proofline.ptx_perf import audit_ptx_performance, inspect_inductor_kernels

from proofline.config import ConfigError, use_config
from proofline.evidence.ptx_dependencies import _analyze_basic_block_deps
from proofline.evidence.ptx_policy import (
    allowed_architectures,
    default_architecture,
    preferred_device,
    validate_catalogs,
)

_REDUCTION: str = """
.version 8.5
.target sm_90a
.address_size 64
.visible .entry sum() {
    .reg .f32 %f<4>;
    add.f32 %f0, %f0, %f1;
    add.f32 %f0, %f2, %f0;
    ret;
}
"""


def _codes() -> set[str]:
    report: dict[str, Any] = audit_ptx_performance(_REDUCTION)
    assert report["status"] == "ok"
    return {entry["code"] for entry in report["findings"]}


def _overrides(**values: Any) -> dict[str, Any]:
    return {"catalogs": {"ptx_audit": {"default": values}}}


def test_configuration_drives_arch_aliases_and_findings() -> None:
    issue: str = "PTX-PERF-REDUCTION-CHAIN-CANDIDATE"
    assert issue not in _codes()
    with use_config(
        _overrides(
            fp_chain=2, architecture="sm_147a", targets={"sm147": {"accelerated": True, "device": "h200"}}
        )
    ):
        assert preferred_device("sm_147a") == "h200"
        assert preferred_device("sm147") == "h200"
        assert allowed_architectures()["sm147a"] == default_architecture() == "sm_147a"
        assert issue in _codes()
    assert preferred_device("sm147") is None
    assert issue not in _codes()


def test_invalid_fields_and_device_references() -> None:
    with use_config(_overrides(near_distance=False)), pytest.raises(ConfigError, match="near_distance"):
        allowed_architectures()
    with (
        use_config(_overrides(targets={"sm90": {"device": "typo"}})),
        pytest.raises(ValueError, match="typo"),
    ):
        validate_catalogs()


def test_block_reset_read_modify_write_and_predication() -> None:
    load: dict[str, Any] = {"opcode": "ld.global.v2.f32", "operands": ["{%a,%b}", "[%p]"], "idx": 9}
    move: dict[str, Any] = {"opcode": "mov.f32", "operands": ["%a", "0"], "pred": "%guard"}
    mma: dict[str, Any] = {"opcode": "wgmma.mma_async", "operands": ["{%a,%b}", "%x", "%y"]}
    block: list[dict[str, Any]] = [load, move, mma]
    facts: dict[str, Any] = _analyze_basic_block_deps(block)
    assert facts["_near_load_global_ids"] == {("idx", 9)}
    assert facts["near_load_use_edges"] == 2
    assert facts["min_ldg_use_distance"] == 2
    with use_config(_overrides(near_distance=1)):
        assert _analyze_basic_block_deps(block)["near_consumed_load_count"] == 0
    assert _analyze_basic_block_deps([mma])["raw_critical_chain_len"] == 1


def test_inductor_uses_full_device_resolver() -> None:
    with use_config({"defaults": {"analysis": {"gpu": "apple-m4-pro.json"}}}):
        report: dict[str, Any] = inspect_inductor_kernels("@triton.jit\ndef scale(x): pass\n")
        assert "Apple M4 Pro" in report["device"]
        assert report["n_inspected_triton_kernels"] == 1
