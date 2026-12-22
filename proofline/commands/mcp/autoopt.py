"""MCP schema and request adapter for proofline_autoopt."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from proofline.commands.mcp.arguments import (
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.schema import _OBJ, _act_branch, _b, _i, _n, _ns, _s
from proofline.config import effective_settings


def description() -> dict[str, Any]:
    properties: dict[str, Any] = {
        "spec": _OBJ,
        "state_path": _ns(),
        "gpu": _ns(),
        "dtype": _ns(),
        "target_efficiency": _n(0.1, 1.0),
        "max_candidates": _i(1, 16),
        "verify_numeric": _b(),
        "max_rounds": _i(1, 200),
        "patience": _i(1, 50),
        "batch_size": _i(1, 16),
        "candidate_id": _ns(),
        "measured_us": _n(gt=0.0),
        "parity_passed": _b(),
        "max_abs_diff": _n(0.0),
        "ptx_source": _ns(),
        "ptxas_log": _ns(),
        "sass_dump": _ns(),
        "ncu_csv": _ns(),
        "error_report": _OBJ,
        "bench_report": _OBJ,
        "current_config": _OBJ,
        "floor_us": _n(gt=0.0),
        "schedule_hint": _OBJ,
        "max_rel_error": _n(gt=0.0),
        "min_sqnr_db": _n(-20.0, 240.0),
        "input_bound": _n(gt=0.0),
        "outlier_ratio": _n(1.0),
    }

    observation: dict[str, Any] = {
        "type": "object",
        "required": ["trial_key", "measured_us", "parity_passed"],
        "properties": {
            "max_abs_diff": {"anyOf": [properties["max_abs_diff"], {"type": "null"}]},
            "trial_key": {
                "type": "object",
                "properties": {k: _ns() for k in ("session_id", "candidate_id", "revision")},
                "required": ["session_id", "candidate_id", "revision"],
            },
            **{
                name: properties[name]
                for name in (
                    "candidate_id",
                    "measured_us",
                    "parity_passed",
                    "ptx_source",
                    "ptxas_log",
                    "sass_dump",
                    "ncu_csv",
                    "error_report",
                    "bench_report",
                )
            },
        },
    }
    properties["observations"] = {"type": "array", "items": observation, "minItems": 1}

    return {
        "description": (
            "Assisted autonomous operator optimization engine: run one-shot algorithmic discovery + "
            "4-gate pre-GPU pruned candidate portfolio + paired benchmark harness ('plan'), manage "
            "JSON-persisted multi-round calibrated optimization sessions ('init', 'next', 'observe', 'propose', 'record', 'status'), "
            "or translate PTX/ptxas/SASS/NCU/parity evidence into concrete mutated kernel configs & Triton code ('mutate')."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["action"],
            "properties": {"action": _s(enum=list(_ACTIONS))},
            "allOf": [
                _act_branch(
                    "plan",
                    properties,
                    [
                        "spec",
                        "gpu",
                        "dtype",
                        "target_efficiency",
                        "max_candidates",
                        "verify_numeric",
                        "max_rel_error",
                        "min_sqnr_db",
                        "input_bound",
                        "outlier_ratio",
                    ],
                    req=["spec"],
                ),
                _act_branch(
                    "init",
                    properties,
                    [
                        "state_path",
                        "spec",
                        "gpu",
                        "dtype",
                        "target_efficiency",
                        "max_rounds",
                        "patience",
                        "max_rel_error",
                        "min_sqnr_db",
                        "input_bound",
                        "outlier_ratio",
                    ],
                    req=["state_path", "spec"],
                ),
                _act_branch("next", properties, ["state_path", "batch_size"], req=["state_path"]),
                _act_branch(
                    "observe",
                    properties,
                    ["state_path", "observations"],
                    req=["state_path", "observations"],
                ),
                _act_branch(
                    "propose",
                    properties,
                    ["state_path", "batch_size"],
                    req=["state_path"],
                ),
                _act_branch(
                    "record",
                    properties,
                    [
                        "state_path",
                        "candidate_id",
                        "measured_us",
                        "parity_passed",
                        "max_abs_diff",
                        "ptx_source",
                        "ptxas_log",
                        "sass_dump",
                        "ncu_csv",
                        "error_report",
                        "bench_report",
                    ],
                    req=["state_path", "candidate_id", "measured_us"],
                ),
                _act_branch(
                    "mutate",
                    properties,
                    [
                        "spec",
                        "current_config",
                        "gpu",
                        "dtype",
                        "floor_us",
                        "measured_us",
                        "ptx_source",
                        "ptxas_log",
                        "sass_dump",
                        "ncu_csv",
                        "error_report",
                        "bench_report",
                        "schedule_hint",
                        "target_efficiency",
                    ],
                    req=["spec", "current_config"],
                ),
                _act_branch("status", properties, ["state_path"], req=["state_path"]),
            ],
        },
    }


def _plan(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.host.analysis import _parse_single_gpu_spec
    from proofline.compiler.op_autoopt import auto_optimize_operator

    policy: dict[str, Any] = effective_settings("autoopt")
    if "spec" not in args or not isinstance(args["spec"], dict):
        raise ValueError("proofline_autoopt(plan) requires object 'spec'")
    gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", policy["gpu"]), command="proofline_autoopt")
    return auto_optimize_operator(
        args["spec"],
        gpu_o,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        target_efficiency=_req_strict_float(
            args, "target_efficiency", policy["target_eff"], min_val=0.1, max_val=1.0
        ),
        max_candidates=_req_strict_int(
            args, "max_candidates", policy["max_candidates"], min_val=1, max_val=16
        ),
        verify_numeric=_req_strict_bool(args, "verify_numeric", True),
        max_rel_error=_req_strict_float(args, "max_rel_error", 1e-2, min_val=0.0, exclusive_min=True)
        if "max_rel_error" in args
        else None,
        min_sqnr_db=_req_strict_float(args, "min_sqnr_db", 40.0, min_val=-20.0, max_val=240.0)
        if "min_sqnr_db" in args
        else None,
        input_bound=_req_strict_float(
            args, "input_bound", policy["input_bound"], min_val=0.0, exclusive_min=True
        ),
        outlier_ratio=_req_strict_float(args, "outlier_ratio", policy["outlier_ratio"], min_val=1.0),
    )


def _init(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.host.analysis import _parse_single_gpu_spec
    from proofline.compiler.op_autoopt import OperatorOptSession

    policy: dict[str, Any] = effective_settings("autoopt")
    if "spec" not in args or not isinstance(args["spec"], dict):
        raise ValueError("proofline_autoopt(init) requires object 'spec'")
    gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", policy["gpu"]), command="proofline_autoopt")
    sess = OperatorOptSession.create(
        _req_nonempty_str(args, "state_path"),
        args["spec"],
        gpu_o,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        target_efficiency=_req_strict_float(
            args, "target_efficiency", policy["target_eff"], min_val=0.1, max_val=1.0
        ),
        max_rounds=_req_strict_int(args, "max_rounds", policy["max_rounds"], min_val=1, max_val=200),
        patience=_req_strict_int(args, "patience", policy["patience"], min_val=1, max_val=50),
        max_rel_error=_req_strict_float(args, "max_rel_error", 1e-2, min_val=0.0, exclusive_min=True)
        if "max_rel_error" in args
        else None,
        min_sqnr_db=_req_strict_float(args, "min_sqnr_db", 40.0, min_val=-20.0, max_val=240.0)
        if "min_sqnr_db" in args
        else None,
        input_bound=_req_strict_float(
            args, "input_bound", policy["input_bound"], min_val=0.0, exclusive_min=True
        ),
        outlier_ratio=_req_strict_float(args, "outlier_ratio", policy["outlier_ratio"], min_val=1.0),
    )
    return sess.status()


def _propose(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.compiler.op_autoopt import OperatorOptSession

    policy: dict[str, Any] = effective_settings("autoopt")
    session: OperatorOptSession = OperatorOptSession.load(_req_nonempty_str(args, "state_path"))
    propose: Callable[..., dict[str, Any]] = (
        session.request_batch if args.get("action") == "next" else session.propose_next_batch
    )
    return propose(
        batch_size=_req_strict_int(args, "batch_size", policy["batch_size"], min_val=1, max_val=16)
    )


def _observe(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.compiler.op_autoopt import OperatorOptSession

    return OperatorOptSession.load(_req_nonempty_str(args, "state_path")).observe(args["observations"])


def _record(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.compiler.op_autoopt import OperatorOptSession

    if "measured_us" not in args:
        raise ValueError("proofline_autoopt(record) requires 'measured_us'")
    for dk_o in ("error_report", "bench_report"):
        if dk_o in args and not isinstance(args[dk_o], dict):
            raise ValueError(f"'{dk_o}' must be an object if provided")
    for sk_o in ("ptx_source", "ptxas_log", "sass_dump", "ncu_csv"):
        if sk_o in args:
            _req_nonempty_str(args, sk_o)
    return OperatorOptSession.load(_req_nonempty_str(args, "state_path")).record_trial(
        _req_nonempty_str(args, "candidate_id"),
        _req_strict_float(args, "measured_us", 1.0, min_val=0.0, exclusive_min=True),
        parity_passed=_req_strict_bool(args, "parity_passed", True),
        max_abs_diff=_req_strict_float(args, "max_abs_diff", 0.0, min_val=0.0)
        if "max_abs_diff" in args
        else None,
        ptx_source=args.get("ptx_source"),
        ptxas_log=args.get("ptxas_log"),
        sass_dump=args.get("sass_dump"),
        ncu_csv=args.get("ncu_csv"),
        error_report=args.get("error_report"),
        bench_report=args.get("bench_report"),
    )


def _mutate(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.host.analysis import _parse_single_gpu_spec
    from proofline.compiler.op_autoopt import mutate_kernel_from_evidence

    policy: dict[str, Any] = effective_settings("autoopt")
    for dk_m in ("spec", "current_config"):
        if dk_m not in args or not isinstance(args[dk_m], dict):
            raise ValueError(f"proofline_autoopt(mutate) requires object '{dk_m}'")
    for dk_opt in ("error_report", "bench_report", "schedule_hint"):
        if dk_opt in args and not isinstance(args[dk_opt], dict):
            raise ValueError(f"'{dk_opt}' must be an object if provided")
    for sk_opt in ("ptx_source", "ptxas_log", "sass_dump", "ncu_csv"):
        if sk_opt in args:
            _req_nonempty_str(args, sk_opt)
    gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", policy["gpu"]), command="proofline_autoopt")
    return mutate_kernel_from_evidence(
        args["spec"],
        args["current_config"],
        gpu_o,
        dtype=_req_nonempty_str(args, "dtype", policy["dtype"]),
        floor_us=_req_strict_float(args, "floor_us", policy["floor_us"], min_val=0.0, exclusive_min=True),
        measured_us=_req_strict_float(args, "measured_us", 1.0, min_val=0.0, exclusive_min=True)
        if "measured_us" in args
        else None,
        ptx_source=args.get("ptx_source"),
        ptxas_log=args.get("ptxas_log"),
        sass_dump=args.get("sass_dump"),
        ncu_csv=args.get("ncu_csv"),
        error_report=args.get("error_report"),
        bench_report=args.get("bench_report"),
        schedule_hint=args.get("schedule_hint"),
        target_efficiency=_req_strict_float(
            args, "target_efficiency", policy["target_eff"], min_val=0.1, max_val=1.0
        ),
    )


def _status(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.compiler.op_autoopt import OperatorOptSession

    return OperatorOptSession.load(_req_nonempty_str(args, "state_path")).status()


_ACTIONS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "plan": _plan,
    "init": _init,
    "propose": _propose,
    "next": _propose,
    "observe": _observe,
    "record": _record,
    "mutate": _mutate,
    "status": _status,
}


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    return _ACTIONS[_req_nonempty_str(args, "action")](args)
