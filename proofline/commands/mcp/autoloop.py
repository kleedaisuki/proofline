"""MCP schema and request adapter for proofline_autoloop."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from proofline.commands.mcp.arguments import (
    _opt_backend,
    _opt_raw_str,
    _opt_str_or_map,
    _req_nonempty_str,
    _req_strict_bool,
    _req_strict_float,
    _req_strict_int,
)
from proofline.commands.mcp.schema import (
    _BACKEND_RE,
    _INT64_MAX,
    _STR_OR_NONEMPTY_OBJ,
    _act_branch,
    _b,
    _i,
    _n,
    _ns,
    _s,
)
from proofline.config import effective_settings


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("autoloop")
    properties: dict[str, Any] = {
        "action": _s(enum=list(_ACTIONS)),
        "state_path": _ns("Path to OptimizationSession JSON file"),
        "baseline": _ns("Baseline module/factory spec"),
        "candidate": _ns("Single candidate module/factory spec (for session_eval)"),
        "candidate_id": _ns("Candidate ID (for session_eval)"),
        "candidates": {
            "type": "array",
            "minItems": 1,
            "description": "List of model specs or schedule candidate dicts for zero-GPU pruning",
            "items": _STR_OR_NONEMPTY_OBJ,
        },
        "input_spec": _ns("Input shape/spec e.g. '4,128,512'"),
        "gpu": _ns(
            "Target GPU preset or profile JSON path (uses configured GPU for init/prune/diagnose; optional in session_eval and if supplied must match session GPU)"
        ),
        "dtype": _ns(
            "Target numeric precision (uses configured precision for init/prune/diagnose; inherits session dtype in session_eval)"
        ),
        "eval_mode": _b(
            "Eval mode flag (defaults to True for init/prune/diagnose; inherits session eval_mode in session_eval)"
        ),
        "top_k": _i(1, 200, default=policy["top_k"]),
        "min_expected_speedup_x": _n(gt=0.0, default=policy["min_speedup"]),
        "memory_budget_mb": _n(gt=0.0),
        "max_regs_per_thread": _i(1, 255, default=policy["max_regs"]),
        "prune_pareto_dominated": _b(default=False),
        "measured_latency_us": _n(gt=0.0),
        "target_efficiency": _n(1e-3, 1.0, default=policy["target_efficiency"]),
        "patience_no_gain": _i(1, 100, default=policy["patience"]),
        "min_remaining_headroom_x": _n(1.0, default=policy["min_headroom"]),
        "ptx_source": _ns(),
        "ptxas_log": _ns(),
        "ncu_csv": _STR_OR_NONEMPTY_OBJ,
        "sass_dump": _STR_OR_NONEMPTY_OBJ,
        "inductor_cache": _STR_OR_NONEMPTY_OBJ,
        "inductor_code": _ns(),
        "backend": _s(pattern=_BACKEND_RE),
        "warmup": _i(0, default=policy["warmup"]),
        "iters": _i(1, default=policy["iters"]),
        "flush_l2": _b(default=True),
        "allow_shared_gpu": _b(default=False),
        "check_parity": _b(default=True),
        "skip_prune": _b(default=False),
        "seed": _i(0, _INT64_MAX, default=policy["seed"]),
        "notes": _s(),
    }

    return {
        "description": (
            "General-purpose closed-loop optimization accelerator: zero-GPU candidate pruning & Pareto ranking, "
            "residual latency gap attribution & stopping oracle, and stateful optimization session management."
        ),
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": ["action"],
            "allOf": [
                _act_branch("session_status", properties, ["state_path"], req=["state_path"]),
                _act_branch(
                    "session_init",
                    properties,
                    [
                        "state_path",
                        "baseline",
                        "input_spec",
                        "gpu",
                        "dtype",
                        "eval_mode",
                        "memory_budget_mb",
                        "max_regs_per_thread",
                        "target_efficiency",
                        "patience_no_gain",
                        "min_expected_speedup_x",
                        "min_remaining_headroom_x",
                    ],
                    req=["state_path", "baseline", "input_spec"],
                ),
                _act_branch(
                    "session_eval",
                    properties,
                    [
                        "state_path",
                        "candidate_id",
                        "baseline",
                        "candidate",
                        "input_spec",
                        "gpu",
                        "dtype",
                        "eval_mode",
                        "backend",
                        "warmup",
                        "iters",
                        "flush_l2",
                        "allow_shared_gpu",
                        "check_parity",
                        "seed",
                        "skip_prune",
                        "ptx_source",
                        "ptxas_log",
                        "ncu_csv",
                        "sass_dump",
                        "inductor_cache",
                        "notes",
                    ],
                    req=["state_path", "candidate_id", "baseline", "candidate", "input_spec"],
                ),
                _act_branch(
                    "prune",
                    properties,
                    [
                        "baseline",
                        "candidates",
                        "input_spec",
                        "gpu",
                        "dtype",
                        "eval_mode",
                        "top_k",
                        "min_expected_speedup_x",
                        "memory_budget_mb",
                        "max_regs_per_thread",
                        "prune_pareto_dominated",
                    ],
                    req=["baseline", "candidates", "input_spec"],
                ),
                _act_branch(
                    "diagnose",
                    properties,
                    [
                        "baseline",
                        "input_spec",
                        "gpu",
                        "dtype",
                        "eval_mode",
                        "measured_latency_us",
                        "ptx_source",
                        "ptxas_log",
                        "ncu_csv",
                        "sass_dump",
                        "inductor_cache",
                        "inductor_code",
                        "target_efficiency",
                        "patience_no_gain",
                        "min_remaining_headroom_x",
                    ],
                    req=["baseline", "input_spec"],
                ),
            ],
            "additionalProperties": False,
        },
    }


def _session_status(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.experiments.autoloop import OptimizationSession

    sp = _req_nonempty_str(args, "state_path")
    return OptimizationSession.load(sp).summary()


def _session_init(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.cli import _instantiate_model, parse_input_spec
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.commands.verbs.autoloop import _baseline_spec_source_sha256
    from proofline.experiments.autoloop import OptimizationSession

    policy: dict[str, Any] = effective_settings("autoloop")
    gpu_spec = _req_nonempty_str(args, "gpu", policy["gpu"])
    gpu_obj = _parse_single_gpu_spec(gpu_spec, command="proofline_autoloop")
    dtype_s = _req_nonempty_str(args, "dtype", policy["dtype"])
    eval_m = _req_strict_bool(args, "eval_mode", True)
    sp = _req_nonempty_str(args, "state_path")
    base_spec = _req_nonempty_str(args, "baseline")
    inp_s = _req_nonempty_str(args, "input_spec")
    mem_b = (
        _req_strict_float(args, "memory_budget_mb", 0.0, min_val=0.0, exclusive_min=True)
        if "memory_budget_mb" in args
        else None
    )
    max_regs = _req_strict_int(args, "max_regs_per_thread", policy["max_regs"], min_val=1, max_val=255)
    targ_eff = _req_strict_float(
        args, "target_efficiency", policy["target_efficiency"], min_val=1e-3, max_val=1.0
    )
    pat_ng = _req_strict_int(args, "patience_no_gain", policy["patience"], min_val=1, max_val=100)
    min_sp = _req_strict_float(
        args, "min_expected_speedup_x", policy["min_speedup"], min_val=0.0, exclusive_min=True
    )
    min_hr = _req_strict_float(args, "min_remaining_headroom_x", policy["min_headroom"], min_val=1.0)
    inp = parse_input_spec(inp_s, default_dtype=dtype_s)
    lb, bmod = _instantiate_model(base_spec, meta_init=True)
    sess = OptimizationSession.create(
        sp,
        baseline_model=bmod,
        example_input=inp,
        gpu=gpu_obj,
        dtype=dtype_s,
        eval_mode=eval_m,
        memory_budget_mb=mem_b,
        max_regs_per_thread=max_regs,
        target_efficiency=targ_eff,
        patience_no_gain=pat_ng,
        min_expected_speedup_x=min_sp,
        min_remaining_headroom_x=min_hr,
        baseline_label=lb,
        baseline_source_sha256=_baseline_spec_source_sha256(base_spec),
    )
    return sess.summary()


def _prune(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.cli import _instantiate_model, parse_input_spec
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.experiments.autoloop import prune_and_rank_candidates

    policy: dict[str, Any] = effective_settings("autoloop")
    gpu_spec = _req_nonempty_str(args, "gpu", policy["gpu"])
    gpu_obj = _parse_single_gpu_spec(gpu_spec, command="proofline_autoloop")
    dtype_s = _req_nonempty_str(args, "dtype", policy["dtype"])
    eval_m = _req_strict_bool(args, "eval_mode", True)
    base_spec = _req_nonempty_str(args, "baseline")
    inp_s = _req_nonempty_str(args, "input_spec")
    raw_cands = args.get("candidates")
    if not isinstance(raw_cands, list) or len(raw_cands) == 0:
        raise ValueError("proofline_autoloop action='prune' requires a non-empty 'candidates' list")
    for idx, item in enumerate(raw_cands):
        if not ((isinstance(item, str) and item.strip()) or (isinstance(item, dict) and len(item) > 0)):
            raise ValueError(
                f"candidates[{idx}] must be a non-empty module spec string or non-empty schedule dict"
            )
    mem_b = (
        _req_strict_float(args, "memory_budget_mb", 0.0, min_val=0.0, exclusive_min=True)
        if "memory_budget_mb" in args
        else None
    )
    top_k = _req_strict_int(args, "top_k", policy["top_k"], min_val=1, max_val=200)
    min_sp = _req_strict_float(
        args, "min_expected_speedup_x", policy["min_speedup"], min_val=0.0, exclusive_min=True
    )
    max_regs = _req_strict_int(args, "max_regs_per_thread", policy["max_regs"], min_val=1, max_val=255)
    prune_pareto = _req_strict_bool(args, "prune_pareto_dominated", False)
    inp = parse_input_spec(inp_s, default_dtype=dtype_s)
    _lb, bmod = _instantiate_model(base_spec, meta_init=True)
    cand_objs: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_cands):
        if isinstance(item, str):
            clbl, cmod = _instantiate_model(item.strip(), meta_init=True)
            cand_objs.append({"id": f"{idx}:{clbl}", "model": cmod})
        else:
            entry = dict(item)
            if "id" in entry:
                if not isinstance(entry["id"], str) or not entry["id"].strip():
                    raise ValueError(f"candidates[{idx}].id must be a non-empty string, got {entry['id']!r}")
                entry["id"] = entry["id"].strip()
            else:
                entry["id"] = f"cand_{idx}"
            cand_objs.append(entry)
    return prune_and_rank_candidates(
        bmod,
        cand_objs,
        example_input=inp,
        gpu=gpu_obj,
        dtype=dtype_s,
        eval_mode=eval_m,
        top_k=top_k,
        min_expected_speedup_x=min_sp,
        memory_budget_mb=mem_b,
        max_regs_per_thread=max_regs,
        prune_pareto_dominated=prune_pareto,
    )


def _diagnose(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.cli import _instantiate_model, parse_input_spec
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.experiments.autoloop import diagnose_optimization_gap

    policy: dict[str, Any] = effective_settings("autoloop")
    gpu_spec = _req_nonempty_str(args, "gpu", policy["gpu"])
    gpu_obj = _parse_single_gpu_spec(gpu_spec, command="proofline_autoloop")
    dtype_s = _req_nonempty_str(args, "dtype", policy["dtype"])
    eval_m = _req_strict_bool(args, "eval_mode", True)
    base_spec = _req_nonempty_str(args, "baseline")
    inp_s = _req_nonempty_str(args, "input_spec")
    meas_us = (
        _req_strict_float(args, "measured_latency_us", 0.0, min_val=0.0, exclusive_min=True)
        if "measured_latency_us" in args
        else None
    )
    ptx_s = _opt_raw_str(args, "ptx_source")
    ptxas_s = _opt_raw_str(args, "ptxas_log")
    ncu_v = _opt_str_or_map(args, "ncu_csv", raw_text=True)
    sass_v = _opt_str_or_map(args, "sass_dump", raw_text=True)
    ind_c = _opt_str_or_map(args, "inductor_cache")
    ind_code = _opt_raw_str(args, "inductor_code")
    targ_eff = _req_strict_float(
        args, "target_efficiency", policy["target_efficiency"], min_val=1e-3, max_val=1.0
    )
    pat_ng = _req_strict_int(args, "patience_no_gain", policy["patience"], min_val=1, max_val=100)
    min_hr = _req_strict_float(args, "min_remaining_headroom_x", policy["min_headroom"], min_val=1.0)
    inp = parse_input_spec(inp_s, default_dtype=dtype_s)
    _lb, bmod = _instantiate_model(base_spec, meta_init=True)
    return diagnose_optimization_gap(
        model=bmod,
        example_input=inp,
        gpu=gpu_obj,
        dtype=dtype_s,
        eval_mode=eval_m,
        measured_latency_us=meas_us,
        ptx_source=ptx_s,
        ptxas_log=ptxas_s,
        ncu_csv=ncu_v,
        sass_dump=sass_v,
        inductor_cache=ind_c,
        inductor_code=ind_code,
        target_efficiency=targ_eff,
        patience_no_gain=pat_ng,
        min_remaining_headroom_x=min_hr,
    )


def _session_eval(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.cli import _instantiate_model, parse_input_spec
    from proofline.commands.application import _parse_single_gpu_spec
    from proofline.commands.verbs.autoloop import _baseline_spec_source_sha256
    from proofline.commands.verbs.random_state import (
        _isolated_rng_context_for_autoloop,
        _seed_all_rngs_for_init,
    )
    from proofline.experiments.autoloop import OptimizationSession

    policy: dict[str, Any] = effective_settings("autoloop")
    # session_eval
    sp = _req_nonempty_str(args, "state_path")
    cid = _req_nonempty_str(args, "candidate_id")
    base_spec = _req_nonempty_str(args, "baseline")
    cand_spec = _req_nonempty_str(args, "candidate")
    inp_s = _req_nonempty_str(args, "input_spec")
    seed_raw = _req_strict_int(args, "seed", policy["seed"], min_val=0, max_val=(2**63 - 1))
    warmup_v = _req_strict_int(args, "warmup", policy["warmup"], min_val=0)
    iters_v = _req_strict_int(args, "iters", policy["iters"], min_val=1)
    flush_l2_v = _req_strict_bool(args, "flush_l2", True)
    allow_shared_v = _req_strict_bool(args, "allow_shared_gpu", False)
    check_parity_v = _req_strict_bool(args, "check_parity", True)
    skip_prune_v = _req_strict_bool(args, "skip_prune", False)
    backend_v = _opt_backend(args)
    ptx_s = _opt_raw_str(args, "ptx_source")
    ptxas_s = _opt_raw_str(args, "ptxas_log")
    ncu_v = _opt_str_or_map(args, "ncu_csv", raw_text=True)
    sass_v = _opt_str_or_map(args, "sass_dump", raw_text=True)
    ind_c = _opt_str_or_map(args, "inductor_cache")
    if "notes" in args:
        if not isinstance(args["notes"], str):
            raise ValueError(
                f"'notes' must be a string, got {type(args['notes']).__name__}: {args['notes']!r}"
            )
        notes_val = args["notes"]
    else:
        notes_val = policy["notes"]
    gpu_override_obj = (
        _parse_single_gpu_spec(_req_nonempty_str(args, "gpu"), command="proofline_autoloop")
        if "gpu" in args
        else None
    )
    req_dtype = _req_nonempty_str(args, "dtype") if "dtype" in args else None
    req_em = _req_strict_bool(args, "eval_mode", True) if "eval_mode" in args else None
    sess = OptimizationSession.load(sp)
    if gpu_override_obj is not None and gpu_override_obj != sess._gpu(None):
        raise ValueError(
            f"session_eval gpu {gpu_override_obj.name!r} conflicts with session gpu {sess._gpu(None).name!r}"
        )
    sess_dtype = str(sess.state["config"]["dtype"])
    sess_eval_mode = bool(sess.state["config"]["eval_mode"])
    if req_dtype is not None:
        from proofline.experiments.bench import _parse_bench_dtype_strict as _p_dt

        if _p_dt(req_dtype)[1] != _p_dt(sess_dtype)[1]:
            raise ValueError(f"session_eval dtype {req_dtype!r} conflicts with session dtype {sess_dtype!r}")
    if req_em is not None and req_em is not sess_eval_mode:
        raise ValueError(
            f"session_eval eval_mode={req_em!r} conflicts with session eval_mode={sess_eval_mode!r}"
        )
    with _isolated_rng_context_for_autoloop(seed_raw):
        inp = parse_input_spec(inp_s, default_dtype=sess_dtype)
        _seed_all_rngs_for_init(seed_raw)
        _lb, bmod = _instantiate_model(base_spec, meta_init=False)
        sess_base_lbl = str(sess.state["baseline"].get("label") or "")
        if sess_base_lbl and _lb != sess_base_lbl:
            raise ValueError(
                f"session_eval baseline {_lb!r} conflicts with persisted session baseline {sess_base_lbl!r}"
            )
        _seed_all_rngs_for_init(seed_raw)
        _lc, cmod = _instantiate_model(cand_spec, meta_init=False)
        return sess.evaluate_candidate(
            cid,
            cmod,
            baseline_model=bmod,
            example_input=inp,
            backend=backend_v,
            warmup=warmup_v,
            iters=iters_v,
            flush_l2=flush_l2_v,
            allow_shared_gpu=allow_shared_v,
            check_parity=check_parity_v,
            seed=seed_raw,
            ptx_source=ptx_s,
            ptxas_log=ptxas_s,
            ncu_csv=ncu_v,
            sass_dump=sass_v,
            inductor_cache=ind_c,
            notes=notes_val,
            force_skip_prune=skip_prune_v,
            gpu_override=gpu_override_obj,
            baseline_source_sha256=_baseline_spec_source_sha256(base_spec),
        )


_ACTIONS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "prune": _prune,
    "diagnose": _diagnose,
    "session_init": _session_init,
    "session_status": _session_status,
    "session_eval": _session_eval,
}


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    return _ACTIONS[_req_nonempty_str(args, "action")](args)
