"""Adapters are bound once per configuration while call arguments stay authoritative."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

from proofline import GPU_PRESETS, analyze, list_custom_ops
from proofline.config import ConfigError, use_config
from proofline.graph import auto_custom
from proofline.graph.autodiff_bounds import dag_from_torch_module
from proofline.graph.custom_ops import meta_trace_guards
from proofline.graph.formal_prover import prove_lower_bound_z3
from proofline.graph.handlers.base import CustomOpCost, CustomOpSpec
from proofline.graph.handlers.registry import BuiltinRegistry, builtin_registry
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.operator_policy import CUSTOM_OPERATORS


def test_alias_and_kernel_policy_apply_only_in_scope() -> None:
    def private_scan(x: torch.Tensor) -> torch.Tensor:
        raise AssertionError("the implementation requires a GPU")

    class Model(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return private_scan(x)

    base: BuiltinRegistry = builtin_registry()
    custom: dict[str, Any] = {
        "extends": "cross_scan_fn",
        "aliases": ["private_scan"],
        "kernels": 2,
        "serial_steps": 1.5,
        "shape": {"directions": 3},
    }
    with use_config({"catalogs": {"custom_operators": {"three_way": custom}}}):
        registry: BuiltinRegistry = builtin_registry()
        assert registry is builtin_registry()
        assert registry.aliases["private_scan"] is registry.canonical["three_way"]
        report: dict[str, Any] = analyze(Model(), (1, 8, 8, 8), GPU_PRESETS["h100"])
        assert report["ok"], report["error"]
        assert report["custom_ops_used"] == {"three_way": 1}
        assert report["n_kernels"] == 2
        assert report["Q_unfused_MB"] == (1 + 3) * 8**3 * 4 / 1e6
    assert builtin_registry() is base
    assert "private_scan" not in base.aliases
    assert "three_way" not in list_custom_ops()


def test_spatial_defaults_and_explicit_arguments() -> None:
    inputs: torch.Tensor = torch.empty(2, 8, 8, 16, device="meta")
    offsets: torch.Tensor = torch.empty(2, 8, 8, 108, device="meta")
    overrides: dict[str, Any] = {
        "shape": {"stride_h": 2, "stride_w": 2},
        "bwd_dx_ratio": 4.5,
    }
    with use_config({"catalogs": {"custom_operators": {"dcnv4_func": overrides}}}):
        op: CustomOpSpec = builtin_registry().canonical["dcnv4_func"]
        out: torch.Tensor = op.meta_fn(inputs, offsets)
        assert out.shape == (2, 4, 4, 16)
        assert op.meta_fn(inputs, offsets, stride_h=1).shape == (2, 8, 4, 16)
        cost: CustomOpCost = op.cost_fn(inputs, offsets, out=out)
        assert cost.flops_fwd == 2 * 4 * 4 * 9 * (9 * 16 + 10 * 4)
        assert cost.bwd_dx_ratio == 4.5


def test_attention_alignment_updates_metadata_and_cost_together() -> None:
    q: torch.Tensor = torch.empty(1, 2, 2, 8, device="meta")
    kv: torch.Tensor = torch.empty(1, 5, 2, 8, device="meta")
    override: dict[str, str] = {"alignment": "top_left"}
    with use_config({"catalogs": {"custom_operators": {"flash_attn_func": override}}}):
        spec: CustomOpSpec = builtin_registry().canonical["flash_attn_func"]
        cost: CustomOpCost = spec.cost_fn(q, kv, kv, causal=True, out=q)
        assert cost.extra_attrs is not None
        assert cost.extra_attrs["causal_alignment"] == "top_left"
        assert cost.extra_attrs["valid_pairs"] == 3
        assert cost.flops_fwd == 2 * 3 * (2 * 16 + 6)


def test_invalid_shape_fails_at_configuration_boundary() -> None:
    override: dict[str, dict[str, int]] = {"shape": {"directions": 0}}
    with (
        use_config({"catalogs": {"custom_operators": {"cross_scan_fn": override}}}),
        pytest.raises(ConfigError, match=r"custom_operators.cross_scan_fn.*directions"),
    ):
        CUSTOM_OPERATORS["cross_scan_fn"]


def test_invalid_registry_preserves_torch_hooks() -> None:
    autocast_init = torch.amp.autocast_mode.autocast.__init__
    device = torch.cuda.device
    sdpa = torch.nn.functional.scaled_dot_product_attention
    override: dict[str, dict[str, int]] = {"shape": {"directions": 0}}
    with (
        use_config({"catalogs": {"custom_operators": {"cross_scan_fn": override}}}),
        pytest.raises(ConfigError, match=r"custom_operators.cross_scan_fn.*directions"),
        meta_trace_guards(),
    ):
        pytest.fail("the invalid registry should fail on entry")
    assert torch.amp.autocast_mode.autocast.__init__ is autocast_init
    assert torch.cuda.device is device
    assert torch.nn.functional.scaled_dot_product_attention is sdpa


def test_sourceless_triton_launch_accounts_for_io_as_an_estimate(monkeypatch: pytest.MonkeyPatch) -> None:
    # Generated JIT kernels can expose their signature while hiding Python source.
    kernel: SimpleNamespace = SimpleNamespace(
        __name__="generated_kernel", signature=inspect.signature(lambda x, out: None), _src=""
    )
    monkeypatch.setattr(auto_custom, "_TRITON_AST_CACHE", {})

    class Model(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out: torch.Tensor = torch.empty_like(x)
            assert auto_custom._handle_triton_launch(kernel, (2,), (x, out), {})
            return out

    dag: ComputeDAG = dag_from_torch_module(Model(), (2, 128))
    assert dag.notes["auto_inferred_ops"] == {"generated_kernel": "triton_signature_synthesis"}
    launch: OpNode = next(node for node in dag.nodes if node.kind == "custom_triton")
    assert launch.W_fwd == 256
    assert launch.Q_fwd == 2 * 256 * 4
    assert launch.attrs["triton_unresolved_control_flow"]
    assert launch.attrs["unverified_signature_heuristic"]
    with pytest.raises(ValueError, match="generated_kernel"):
        prove_lower_bound_z3(dag, GPU_PRESETS["h100"])
