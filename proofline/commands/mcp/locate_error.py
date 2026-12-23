"""MCP schema and request adapter for proofline_locate_error."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import (
    _opt_backend,
    _opt_raw_str,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.schema import _BACKEND_RE, _INT64_MAX, _b, _i, _n, _ns, _s
from proofline.config import effective_settings


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("locate_error")
    return {
        "description": (
            "Locate which operator/layer and root cause (precision vs formula bug vs race/TF32) "
            "explains numerical discrepancy between candidate and baseline, with worst-element witness and causal substitution."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline": _ns(),
                "candidate": _ns(),
                "input_spec": _ns(),
                "dtype": _ns(default=policy["dtype"]),
                "backend": _s(pattern=_BACKEND_RE),
                "rtol": _n(0.0),
                "atol": _n(0.0),
                "seed": _i(0, _INT64_MAX, default=policy["seed"]),
                "eval_mode": _b(default=True),
                "ptx_source": _ns(),
            },
            "required": ["baseline", "candidate", "input_spec"],
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.cli import _instantiate_model, parse_input_spec
    from proofline.commands.verbs.random_state import (
        _isolated_rng_context_for_autoloop,
        _seed_all_rngs_for_init,
    )
    from proofline.experiments.error_locator import locate_operator_error

    policy: dict[str, Any] = effective_settings("locate_error")

    base_spec = _req_nonempty_str(args, "baseline")
    cand_spec = _req_nonempty_str(args, "candidate")
    inp_s = _req_nonempty_str(args, "input_spec")
    dtype_s = _req_nonempty_str(args, "dtype", policy["dtype"])
    seed_raw = _req_strict_int(args, "seed", policy["seed"], min_val=0, max_val=(2**63 - 1))
    eval_m = _req_strict_bool(args, "eval_mode", True)
    rtol_v = _req_strict_float(args, "rtol", 0.0, min_val=0.0) if "rtol" in args else None
    atol_v = _req_strict_float(args, "atol", 0.0, min_val=0.0) if "atol" in args else None
    backend_v = _opt_backend(args)
    ptx_e = _opt_raw_str(args, "ptx_source")
    with _isolated_rng_context_for_autoloop(seed_raw):
        inp = parse_input_spec(inp_s, default_dtype=dtype_s)
        _seed_all_rngs_for_init(seed_raw)
        _lb, bmod = _instantiate_model(base_spec, meta_init=False)
        _seed_all_rngs_for_init(seed_raw)
        _lc, cmod = _instantiate_model(cand_spec, meta_init=False)
        return locate_operator_error(
            bmod,
            cmod,
            inp,
            dtype=dtype_s,
            backend=backend_v,
            rtol=rtol_v,
            atol=atol_v,
            eval_mode=eval_m,
            seed=seed_raw,
            ptx_source=ptx_e,
        )
