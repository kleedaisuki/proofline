"""MCP schema and request adapter for proofline_discover."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from proofline.commands.mcp.arguments import (
    _materialize_fx_inputs,
    _opt_nonempty_str,
    _opt_strict_bool,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.schema import _OBJ, _act_branch, _b, _i, _n, _ns, _s
from proofline.config import catalog, effective_settings, settings

_MONOID_KEYS = (
    "expression",
    "dim_sizes",
    "gpu",
    "dtype",
    "verify_z3",
    "verify_cpu",
    "emit_triton",
    "max_rel_error",
    "input_scale",
    "block_r",
    "block_out",
    "split_axis",
    "emit_backward_remat",
    "out_path",
)


def description() -> dict[str, Any]:
    from proofline.discovery.monoid_policy import POLICIES, MonoidPolicy
    from proofline.discovery.policies import (
        ONLINE_MONOID_OPS,
        SEMIRING_KINDS,
        configured_atomic_dims,
    )

    flags: MonoidPolicy = POLICIES["policy"]
    api: Mapping[str, Any] = settings("discovery_api")
    policy: dict[str, Any] = effective_settings("discover")
    properties: dict[str, Any] = {
        "verify_cpu": _b(default=flags.verify_cpu),
        "emit_triton": _b(),
        "max_rel_error": _n(gt=0.0, desc="Also search approximate alternatives for an exact match"),
        "input_scale": _n(gt=0.0, default=policy["input_scale"]),
        "block_r": _i(1, default=flags.block_r),
        "block_out": _i(1, default=flags.block_out),
        "split_axis": _b(default=flags.split_axis),
        "emit_backward_remat": _b(default=flags.emit_backward_remat),
        "out_path": _ns("Write the generated Triton module for an exact match"),
        "preset": _s("An e-graph catalog template name", enum=list(catalog("egraphs"))),
        "gpu": _ns(default=policy["gpu"]),
        "dtype": _ns(default=policy["dtype"]),
        "eval_mode": _b(default=api["eval_mode"]),
        "verify_numeric": _b(default=api["verify_numeric"]),
        "max_rel_error_budget": _n(gt=0.0, default=policy["max_rel_err"]),
        "batch_tokens": _i(1, default=policy["batch_tokens"]),
        "seq_len": _i(1, default=policy["seq_len"]),
        "hidden_dim": _i(2, default=policy["hidden"]),
        "latent_dim": _i(1, default=policy["latent"]),
        "rank": _i(1, default=policy["rank"]),
        "kernel_size": _i(1, default=policy["kernel_size"]),
        "mean_to_std_ratio": _n(0.0, default=policy["mean_to_std"]),
        "equation": _s(min_len=3, pattern="->"),
        "dim_sizes": {"type": "object", "additionalProperties": _i(1)},
        "atomic_dims": {
            "type": "array",
            "items": _s(min_len=1, max_len=1),
            "default": list(configured_atomic_dims()),
        },
        "verify_z3": _b(default=api["verify_z3"]),
        "emit_code": _b(),
        "expression": _ns(),
        "tensors": _OBJ,
        "kind": _s(enum=list(SEMIRING_KINDS)),
        "batch": _i(1, default=policy["batch"]),
        "state_dim": _i(1, default=policy["state_dim"]),
        "op_kind": _s(enum=list(ONLINE_MONOID_OPS), default=policy["op_kind"]),
        "emit_scaffold": _b(default=api["emit_scaffold"]),
        "target": _ns(),
        "input_shape": _ns(),
    }

    return {
        "description": (
            "Theoretical algorithmic discovery & multi-level I/O bounds engine: "
            "discover online reduction laws from indexed expressions and optionally emit Triton ('monoid'), "
            "run Tensor E-Graph equality saturation with GPU cost + FP16/BF16 numerical stability gate ('egraph'), "
            "solve optimal Einsum contraction trees + exact rational Shearer/HBL multi-level Red-Blue Pebble I/O lower bounds & tile ratios ('einsum'), "
            "certify semiring associativity & derive Blelloch O(log T) scan / Chunkwise SSD Dual / online monoid fusion ('semiring'), "
            "or lower algebraic rewrites (MLA absorption, LoRA merge, RMSNorm/LayerNorm affine absorption) on a PyTorch nn.Module with FP32 parity ('fx')."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["action"],
            "properties": {"action": _s(enum=list(_ACTIONS))},
            "allOf": [
                _act_branch(
                    "monoid",
                    properties | {"verify_z3": _b(default=flags.verify_z3)},
                    _MONOID_KEYS,
                    req=["expression", "dim_sizes"],
                ),
                _act_branch(
                    "egraph",
                    properties,
                    [
                        "preset",
                        "gpu",
                        "dtype",
                        "eval_mode",
                        "verify_numeric",
                        "max_rel_error_budget",
                        "batch_tokens",
                        "seq_len",
                        "hidden_dim",
                        "latent_dim",
                        "rank",
                        "kernel_size",
                        "mean_to_std_ratio",
                    ],
                    req=["preset"],
                ),
                _act_branch(
                    "einsum",
                    properties,
                    ["equation", "dim_sizes", "gpu", "dtype", "atomic_dims", "verify_z3", "emit_code"],
                    req=["equation", "dim_sizes"],
                ),
                _act_branch(
                    "expr",
                    properties,
                    [
                        "expression",
                        "tensors",
                        "gpu",
                        "dtype",
                        "eval_mode",
                        "verify_numeric",
                        "max_rel_error_budget",
                    ],
                    req=["expression", "tensors"],
                ),
                _act_branch(
                    "semiring",
                    {
                        k: properties[k]
                        for k in (
                            "kind",
                            "gpu",
                            "dtype",
                            "batch",
                            "hidden_dim",
                            "state_dim",
                            "op_kind",
                            "emit_scaffold",
                        )
                    }
                    | {
                        "seq_len": _i(2, default=policy["seq_len"]),
                        "hidden_dim": _i(1, default=policy["semiring_hidden"]),
                    },
                    req=["kind"],
                ),
                _act_branch(
                    "fx",
                    properties,
                    ["target", "input_shape", "gpu", "dtype", "verify_numeric"],
                    req=["target", "input_shape"],
                ),
                _act_branch(
                    "recurrence_fx",
                    properties,
                    ["target", "input_shape", "gpu", "dtype", "emit_scaffold"],
                    req=["target", "input_shape"],
                ),
            ],
        },
    }


def _monoid(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.commands.verbs.discover import _discover_monoid
    from proofline.discovery.monoid_policy import POLICIES, MonoidPolicy

    policy: dict[str, Any] = effective_settings("discover")
    flags: MonoidPolicy = POLICIES["policy"]

    if not isinstance(args.get("dim_sizes"), dict):
        raise ValueError("proofline_discover(monoid) requires object 'dim_sizes'")
    gpu_o = _parse_single_gpu_spec(
        _req_nonempty_str(args, "gpu", policy["gpu"]), command="proofline_discover"
    )
    return _discover_monoid(
        _req_nonempty_str(args, "expression"),
        args["dim_sizes"],
        gpu_o,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        max_rel_error=(
            _req_strict_float(args, "max_rel_error", 0.05, min_val=0, exclusive_min=True)
            if "max_rel_error" in args
            else None
        ),
        input_scale=_req_strict_float(
            args, "input_scale", policy["input_scale"], min_val=0, exclusive_min=True
        ),
        verify_z3=_req_strict_bool(args, "verify_z3", flags.verify_z3),
        verify_cpu=_req_strict_bool(args, "verify_cpu", flags.verify_cpu),
        emit_triton=_req_strict_bool(args, "emit_triton", False),
        block_r=_req_strict_int(args, "block_r", 1, min_val=1) if "block_r" in args else None,
        block_out=_req_strict_int(args, "block_out", 1, min_val=1) if "block_out" in args else None,
        split_axis=_req_strict_bool(args, "split_axis", flags.split_axis),
        emit_backward_remat=_req_strict_bool(args, "emit_backward_remat", flags.emit_backward_remat),
        out_path=_opt_nonempty_str(args, "out_path"),
    )


def _egraph(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.discovery.alg_discover import discover_egraph_rewrites

    policy: dict[str, Any] = effective_settings("discover")
    gpu_o = _parse_single_gpu_spec(
        _req_nonempty_str(args, "gpu", policy["gpu"]), command="proofline_discover"
    )
    return discover_egraph_rewrites(
        _req_nonempty_str(args, "preset"),
        gpu_o,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        eval_mode=_opt_strict_bool(args, "eval_mode"),
        verify_numeric=_opt_strict_bool(args, "verify_numeric"),
        max_rel_error_budget=_req_strict_float(
            args, "max_rel_error_budget", policy["max_rel_err"], min_val=0.0, exclusive_min=True
        ),
        batch_tokens=_req_strict_int(args, "batch_tokens", policy["batch_tokens"], min_val=1),
        seq_len=_req_strict_int(args, "seq_len", policy["seq_len"], min_val=1),
        hidden_dim=_req_strict_int(args, "hidden_dim", policy["hidden"], min_val=2),
        latent_dim=_req_strict_int(args, "latent_dim", policy["latent"], min_val=1),
        rank=_req_strict_int(args, "rank", policy["rank"], min_val=1),
        kernel_size=_req_strict_int(args, "kernel_size", policy["kernel_size"], min_val=1),
        mean_to_std_ratio=_req_strict_float(args, "mean_to_std_ratio", policy["mean_to_std"], min_val=0.0),
    )


def _einsum(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.discovery.alg_discover import (
        solve_einsum_and_hbl_io,
        synthesize_einsum_kernel,
    )

    policy: dict[str, Any] = effective_settings("discover")
    if "dim_sizes" not in args or not isinstance(args["dim_sizes"], dict):
        raise ValueError("proofline_discover(einsum) requires object 'dim_sizes'")
    atoms_raw: list[str] | None = args.get("atomic_dims")
    if "atomic_dims" in args and (
        not isinstance(atoms_raw, list) or not all(isinstance(x, str) and len(x) == 1 for x in atoms_raw)
    ):
        raise ValueError("'atomic_dims' must be a list of single-character strings")
    gpu_o = _parse_single_gpu_spec(
        _req_nonempty_str(args, "gpu", policy["gpu"]), command="proofline_discover"
    )
    fn_ein = (
        synthesize_einsum_kernel if _req_strict_bool(args, "emit_code", False) else solve_einsum_and_hbl_io
    )
    return fn_ein(
        _req_nonempty_str(args, "equation"),
        args["dim_sizes"],
        gpu_o,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        atomic_dims=atoms_raw,
        verify_z3=_opt_strict_bool(args, "verify_z3"),
    )


def _expr(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.discovery.alg_discover import discover_egraph_from_expr

    policy: dict[str, Any] = effective_settings("discover")
    if "tensors" not in args or not isinstance(args["tensors"], dict):
        raise ValueError("proofline_discover(expr) requires object 'tensors'")
    gpu_o = _parse_single_gpu_spec(
        _req_nonempty_str(args, "gpu", policy["gpu"]), command="proofline_discover"
    )
    return discover_egraph_from_expr(
        _req_nonempty_str(args, "expression"),
        args["tensors"],
        gpu_o,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        eval_mode=_opt_strict_bool(args, "eval_mode"),
        verify_numeric=_opt_strict_bool(args, "verify_numeric"),
        max_rel_error_budget=_req_strict_float(
            args, "max_rel_error_budget", policy["max_rel_err"], min_val=0.0, exclusive_min=True
        ),
    )


def _semiring(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.discovery.alg_discover import analyze_semiring_and_recurrence

    policy: dict[str, Any] = effective_settings("discover")
    gpu_o = _parse_single_gpu_spec(
        _req_nonempty_str(args, "gpu", policy["gpu"]), command="proofline_discover"
    )
    return analyze_semiring_and_recurrence(
        _req_nonempty_str(args, "kind"),
        gpu_o,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        batch=_req_strict_int(args, "batch", policy["batch"], min_val=1),
        seq_len=_req_strict_int(args, "seq_len", policy["seq_len"], min_val=2),
        hidden_dim=_req_strict_int(args, "hidden_dim", policy["semiring_hidden"], min_val=1),
        state_dim=_req_strict_int(args, "state_dim", policy["state_dim"], min_val=1),
        op_kind=_req_nonempty_str(args, "op_kind", policy["op_kind"]),
        emit_scaffold=_opt_strict_bool(args, "emit_scaffold"),
    )


def _fx(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.cli import _instantiate_model
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.discovery.alg_discover import (
        detect_recurrence_semiring_in_module,
        discover_fx_rewrites,
    )

    policy: dict[str, Any] = effective_settings("discover")
    act_d: str = _req_nonempty_str(args, "action")
    gpu_o = _parse_single_gpu_spec(
        _req_nonempty_str(args, "gpu", policy["gpu"]), command="proofline_discover"
    )
    _lbl, mod = _instantiate_model(_req_nonempty_str(args, "target"), meta_init=False)
    ex_in = _materialize_fx_inputs(_req_nonempty_str(args, "input_shape"))
    dt_d = _req_nonempty_str(args, "dtype", policy["dtype"])
    if act_d == "fx":
        _, rep_fx = discover_fx_rewrites(
            mod, ex_in, gpu_o, dtype=dt_d, verify_numeric=_opt_strict_bool(args, "verify_numeric")
        )
        return rep_fx
    return detect_recurrence_semiring_in_module(
        mod, ex_in, gpu_o, dtype=dt_d, emit_scaffold=_opt_strict_bool(args, "emit_scaffold")
    )


_ACTIONS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "egraph": _egraph,
    "expr": _expr,
    "einsum": _einsum,
    "semiring": _semiring,
    "fx": _fx,
    "recurrence_fx": _fx,
    "monoid": _monoid,
}


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    return _ACTIONS[_req_nonempty_str(args, "action")](args)
