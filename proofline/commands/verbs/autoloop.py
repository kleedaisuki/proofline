"""Proofline autoloop command support."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
from typing import TYPE_CHECKING, Any

from proofline.commands.application import _parse_single_gpu_spec
from proofline.commands.options import CommandParser
from proofline.commands.verbs.arguments import (
    _parse_cli_backend_arg,
    _parse_cli_ge1_float,
    _parse_cli_nonempty_raw_str,
    _parse_cli_nonempty_str,
    _parse_cli_nonneg_int,
    _parse_cli_patience_int,
    _parse_cli_pos_float,
    _parse_cli_pos_int,
    _parse_cli_regs_int,
    _parse_cli_seed_arg,
    _parse_cli_topk_int,
    _parse_cli_unit_float,
)
from proofline.commands.verbs.random_state import (
    _isolated_rng_context_for_autoloop,
    _seed_all_rngs_for_init,
)

if TYPE_CHECKING:
    from proofline.experiments.autoloop import OptimizationSession
    from proofline.hardware.devices import GPU


def _baseline_spec_source_sha256(spec: str) -> str | None:
    """Hash backing source file when a model spec points to `<path.py>:<symbol>` (including constructor kwargs with `:`)."""
    import hashlib

    from proofline.commands.models import _split_spec_and_call
    from proofline.commands.targets import resolve_target

    s: str = resolve_target(str(spec or "").strip(), None).spec
    if not s:
        return None
    try:
        file_part, _, _, _, _ = _split_spec_and_call(s)
    except Exception:
        if ":" not in s:
            return None
        file_part: str = s.split("(", 1)[0].rsplit(":", 1)[0].strip()
    if file_part and os.path.isfile(file_part):
        try:
            with open(file_part, "rb") as _fh:
                return hashlib.sha256(_fh.read()).hexdigest()[:24]
        except OSError:
            return None
    return None


def _resolve_autoloop_cli_gpu(spec: str) -> GPU:
    s: str = str(spec or "").strip()
    if not s:
        raise ValueError("--gpu must be a non-empty single-GPU preset or profile JSON path")
    if s.lower().endswith(".json") and os.path.isfile(s):
        from proofline.hardware.calibrate import load_profile

        gpu_obj, _a0, _costs = load_profile(s)
        return gpu_obj
    return _parse_single_gpu_spec(s, command="autoloop")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p: CommandParser = CommandParser(
        section="autoloop",
        prog="proofline autoloop",
        description="Automated optimization acceleration loop: zero-GPU candidate pruner, gap attribution/stopping oracle, and stateful eval sessions.",
        allow_abbrev=False,
    )
    sub: argparse._SubParsersAction[CommandParser] = p.add_subparsers(dest="action", required=True)

    sp_init: CommandParser = sub.add_parser(
        "init", help="Initialize a stateful optimization loop session JSON", allow_abbrev=False
    )
    sp_init.add_argument("--state", type=_parse_cli_nonempty_str, required=True, help="Session JSON file path")
    sp_init.add_argument("--baseline", type=_parse_cli_nonempty_str, required=True, help="Baseline model/callable spec")
    sp_init.add_argument(
        "--input", type=_parse_cli_nonempty_str, required=True, help="Input shape/spec e.g. '4,128,512'"
    )
    sp_init.add_argument("--gpu", type=_parse_cli_nonempty_str, setting="gpu")
    sp_init.add_argument("--dtype", setting="dtype")
    sp_init.add_argument("--train", action="store_true")
    sp_init.add_argument("--mem-budget-mb", type=_parse_cli_pos_float, default=None)
    sp_init.add_argument("--max-regs", type=_parse_cli_regs_int, setting="max_regs")
    sp_init.add_argument("--target-efficiency", type=_parse_cli_unit_float, setting="target_efficiency")
    sp_init.add_argument("--patience", type=_parse_cli_patience_int, setting="patience")
    sp_init.add_argument("--min-speedup", type=_parse_cli_pos_float, setting="min_speedup")
    sp_init.add_argument("--min-headroom", type=_parse_cli_ge1_float, setting="min_headroom")
    sp_init.add_argument("--json", action="store_true")

    sp_prune: CommandParser = sub.add_parser(
        "prune",
        help="Zero-GPU feasibility prune & Pareto rank a batch of model specs or schedule JSON",
        allow_abbrev=False,
    )
    sp_prune.add_argument("--baseline", type=_parse_cli_nonempty_str, required=True, help="Baseline model spec")
    sp_prune.add_argument(
        "--candidates",
        nargs="+",
        type=_parse_cli_nonempty_str,
        required=True,
        help="Candidate model specs OR paths to schedule JSON specs",
    )
    sp_prune.add_argument("--input", type=_parse_cli_nonempty_str, required=True)
    sp_prune.add_argument("--gpu", type=_parse_cli_nonempty_str, setting="gpu")
    sp_prune.add_argument("--dtype", setting="dtype")
    sp_prune.add_argument("--train", action="store_true")
    sp_prune.add_argument("--top-k", type=_parse_cli_topk_int, setting="top_k")
    sp_prune.add_argument("--min-speedup", type=_parse_cli_pos_float, setting="min_speedup")
    sp_prune.add_argument("--mem-budget-mb", type=_parse_cli_pos_float, default=None)
    sp_prune.add_argument("--max-regs", type=_parse_cli_regs_int, setting="max_regs")
    sp_prune.add_argument("--pareto-only", action="store_true")
    sp_prune.add_argument("--json", action="store_true")

    sp_diag: CommandParser = sub.add_parser(
        "diagnose", help="Attribute latency gap vs Roofline floor and evaluate stopping criterion", allow_abbrev=False
    )
    sp_diag.add_argument("--model", type=_parse_cli_nonempty_str, required=True)
    sp_diag.add_argument("--input", type=_parse_cli_nonempty_str, required=True)
    sp_diag.add_argument("--gpu", type=_parse_cli_nonempty_str, setting="gpu")
    sp_diag.add_argument("--dtype", setting="dtype")
    sp_diag.add_argument("--train", action="store_true")
    sp_diag.add_argument("--measured-us", type=_parse_cli_pos_float, default=None)
    sp_diag.add_argument("--ptx", type=_parse_cli_nonempty_raw_str, default=None)
    sp_diag.add_argument("--ptxas-log", type=_parse_cli_nonempty_raw_str, default=None)
    sp_diag.add_argument("--ncu-csv", type=_parse_cli_nonempty_raw_str, default=None)
    sp_diag.add_argument("--sass", type=_parse_cli_nonempty_raw_str, default=None)
    sp_diag.add_argument("--inductor-cache", type=_parse_cli_nonempty_str, default=None)
    sp_diag.add_argument("--inductor-code", type=_parse_cli_nonempty_raw_str, default=None)
    sp_diag.add_argument("--target-efficiency", type=_parse_cli_unit_float, setting="target_efficiency")
    sp_diag.add_argument("--patience", type=_parse_cli_patience_int, setting="patience")
    sp_diag.add_argument("--min-headroom", type=_parse_cli_ge1_float, setting="min_headroom")
    sp_diag.add_argument("--json", action="store_true")

    sp_eval: CommandParser = sub.add_parser(
        "eval",
        help="Evaluate one candidate inside an existing session (prune -> optional HW audit -> paired bench -> update state)",
        allow_abbrev=False,
    )
    sp_eval.add_argument("--state", type=_parse_cli_nonempty_str, required=True, help="Session JSON file path")
    sp_eval.add_argument("--id", type=_parse_cli_nonempty_str, required=True, help="Candidate identifier")
    sp_eval.add_argument("--baseline", type=_parse_cli_nonempty_str, required=True)
    sp_eval.add_argument("--candidate", type=_parse_cli_nonempty_str, required=True)
    sp_eval.add_argument("--input", type=_parse_cli_nonempty_str, required=True)
    sp_eval.add_argument("--backend", type=_parse_cli_backend_arg, default=None)
    sp_eval.add_argument("--warmup", type=_parse_cli_nonneg_int, setting="warmup")
    sp_eval.add_argument("--iters", type=_parse_cli_pos_int, setting="iters")
    sp_eval.add_argument("--no-flush-l2", action="store_true")
    sp_eval.add_argument("--allow-shared-gpu", action="store_true")
    sp_eval.add_argument("--no-parity", action="store_true")
    sp_eval.add_argument("--seed", type=_parse_cli_seed_arg, setting="seed")
    sp_eval.add_argument("--skip-prune", action="store_true")
    sp_eval.add_argument("--ptx", type=_parse_cli_nonempty_raw_str, default=None)
    sp_eval.add_argument("--ptxas-log", type=_parse_cli_nonempty_raw_str, default=None)
    sp_eval.add_argument("--ncu-csv", type=_parse_cli_nonempty_raw_str, default=None)
    sp_eval.add_argument("--sass", type=_parse_cli_nonempty_raw_str, default=None)
    sp_eval.add_argument("--inductor-cache", type=_parse_cli_nonempty_str, default=None)
    sp_eval.add_argument("--notes", setting="notes")
    sp_eval.add_argument("--json", action="store_true")

    sp_stat: CommandParser = sub.add_parser(
        "status", help="Inspect persisted OptimizationSession summary", allow_abbrev=False
    )
    sp_stat.add_argument("--state", type=_parse_cli_nonempty_str, required=True)
    sp_stat.add_argument("--json", action="store_true")

    return p.parse_args(argv)


def _load_candidates(specs: list[str]) -> list[dict[str, Any]]:
    """Preserve positional IDs for both JSON file batches and individual models."""
    from proofline.commands.models import _instantiate_model

    candidates: list[dict[str, Any]] = []
    for index, spec in enumerate(specs):
        if not spec.strip().lower().endswith(".json"):
            label, model = _instantiate_model(spec, meta_init=True)
            candidates.append({"id": f"{index}:{label}", "model": model})
            continue
        candidates.extend(_load_candidate_file(spec, index))
    return candidates


def _load_candidate_file(path: str, index: int) -> list[dict[str, Any]]:
    def finite(token: str) -> float:
        value: float = float(token)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite JSON float literal {token!r} is not allowed in candidate JSON {path!r}")
        return value

    def reject_constant(token: str) -> float:
        raise ValueError(f"Non-finite JSON constant {token!r} is not allowed in candidate JSON {path!r}")

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Candidate JSON file not found: {path}")
    with open(path, encoding="utf-8") as fh:
        data: Any = json.load(fh, parse_constant=reject_constant, parse_float=finite)
    if not isinstance(data, (dict, list)):
        raise ValueError(
            f"Candidate JSON in {path!r} must be a JSON object or non-empty list of objects, got {type(data).__name__}"
        )
    batch: bool = isinstance(data, list)
    objects: list[Any] = data if batch else [data]
    if not objects:
        raise ValueError(f"Candidate JSON list in {path!r} must not be empty")
    for position, entry in enumerate(objects):
        origin: str = f"{path!r}[{position}]" if batch else repr(path)
        if not isinstance(entry, dict):
            raise ValueError(f"Candidate JSON entry {origin} must be a JSON object, got {type(entry).__name__}")
        suffix: str = f"#{position}" if batch else ""
        identifier: Any = entry.get("id", f"{index}:{os.path.basename(path)}{suffix}")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError(f"Candidate JSON entry {origin}.id must be a non-empty string, got {identifier!r}")
        entry["id"] = identifier.strip()
    return objects


def _start(a: argparse.Namespace) -> dict[str, Any]:
    from proofline.commands.models import _instantiate_model, parse_input_spec
    from proofline.experiments.autoloop import OptimizationSession

    gpu_obj: GPU = _resolve_autoloop_cli_gpu(a.gpu)
    dtype_s: str = a.dtype
    inp: Any = parse_input_spec(a.input, default_dtype=dtype_s)
    lbl, mod = _instantiate_model(a.baseline, meta_init=True)
    sess: OptimizationSession = OptimizationSession.create(
        a.state,
        baseline_model=mod,
        example_input=inp,
        gpu=gpu_obj,
        dtype=dtype_s,
        eval_mode=not a.train,
        memory_budget_mb=a.mem_budget_mb,
        max_regs_per_thread=a.max_regs,
        target_efficiency=a.target_efficiency,
        patience_no_gain=a.patience,
        min_expected_speedup_x=a.min_speedup,
        min_remaining_headroom_x=a.min_headroom,
        baseline_label=lbl,
        baseline_source_sha256=_baseline_spec_source_sha256(a.baseline),
    )
    return sess.summary()


def _prune(a: argparse.Namespace) -> dict[str, Any]:
    from proofline.commands.models import _instantiate_model, parse_input_spec
    from proofline.experiments.autoloop import prune_and_rank_candidates

    gpu: GPU = _resolve_autoloop_cli_gpu(a.gpu)
    inputs: Any = parse_input_spec(a.input, default_dtype=a.dtype)
    _, baseline = _instantiate_model(a.baseline, meta_init=True)
    return prune_and_rank_candidates(
        baseline,
        _load_candidates(a.candidates),
        example_input=inputs,
        gpu=gpu,
        dtype=a.dtype,
        eval_mode=not a.train,
        top_k=a.top_k,
        min_expected_speedup_x=a.min_speedup,
        memory_budget_mb=a.mem_budget_mb,
        max_regs_per_thread=a.max_regs,
        prune_pareto_dominated=bool(a.pareto_only),
    )


def _diagnose(a: argparse.Namespace) -> dict[str, Any]:
    from proofline.commands.models import _instantiate_model, parse_input_spec
    from proofline.experiments.autoloop import diagnose_optimization_gap

    gpu_obj: GPU = _resolve_autoloop_cli_gpu(a.gpu)
    inp: Any = parse_input_spec(a.input, default_dtype=a.dtype)
    _lbl, mod = _instantiate_model(a.model, meta_init=True)
    return diagnose_optimization_gap(
        model=mod,
        example_input=inp,
        gpu=gpu_obj,
        dtype=a.dtype,
        eval_mode=not a.train,
        measured_latency_us=a.measured_us,
        ptx_source=a.ptx,
        ptxas_log=a.ptxas_log,
        ncu_csv=a.ncu_csv,
        sass_dump=a.sass,
        inductor_cache=a.inductor_cache,
        inductor_code=a.inductor_code,
        target_efficiency=a.target_efficiency,
        patience_no_gain=a.patience,
        min_remaining_headroom_x=a.min_headroom,
    )


def _evaluate(a: argparse.Namespace, sess: OptimizationSession) -> dict[str, Any]:
    from proofline.commands.models import _instantiate_model, parse_input_spec

    cfg: dict[str, Any] = sess.state["config"]
    with _isolated_rng_context_for_autoloop(a.seed):
        inp: Any = parse_input_spec(a.input, default_dtype=str(cfg["dtype"]))
        _seed_all_rngs_for_init(a.seed)
        _lb, bmod = _instantiate_model(a.baseline, meta_init=False)
        sess_base_lbl: str = str(sess.state["baseline"].get("label") or "")
        if sess_base_lbl and _lb != sess_base_lbl:
            raise ValueError(f"eval baseline {_lb!r} conflicts with persisted session baseline {sess_base_lbl!r}")
        _seed_all_rngs_for_init(a.seed)
        _lc, cmod = _instantiate_model(a.candidate, meta_init=False)
        return sess.evaluate_candidate(
            a.id,
            cmod,
            baseline_model=bmod,
            example_input=inp,
            backend=a.backend,
            warmup=a.warmup,
            iters=a.iters,
            flush_l2=not a.no_flush_l2,
            allow_shared_gpu=a.allow_shared_gpu,
            check_parity=not a.no_parity,
            seed=a.seed,
            ptx_source=a.ptx,
            ptxas_log=a.ptxas_log,
            ncu_csv=a.ncu_csv,
            sass_dump=a.sass,
            inductor_cache=a.inductor_cache,
            notes=a.notes,
            force_skip_prune=bool(a.skip_prune),
            baseline_source_sha256=_baseline_spec_source_sha256(a.baseline),
        )


def _print_pruning(rep: dict[str, Any]) -> None:
    ps: dict[str, Any] = rep["pruning_summary"]
    print(
        f"[AutoLoop Pruner] {rep['device']} ({rep['arch']}) | kept={ps['kept_count']}/{ps['total_candidates']} (saved {ps['gpu_trials_saved_pct']}%)"
    )
    for k_it in rep["kept"]:
        print(
            f"  #{k_it.get('rank')} {k_it['id']}: cal={k_it['calibrated_latency_us']} us | est_sp={k_it.get('est_speedup_vs_baseline_x')}x | pareto={k_it.get('pareto_optimal')}"
        )
    for p_it in rep["pruned"]:
        print(f"  [PRUNED] {p_it['id']}: {p_it['prune_reason']} — {p_it['prune_detail']}")


def _print_diagnosis(rep: dict[str, Any]) -> None:
    ls: dict[str, Any] = rep["latency_summary_us"]
    sd: dict[str, Any] = rep["stopping_decision"]
    print(
        f"[AutoLoop Diagnose] {rep['device']} | floor={ls['modeled_stage_floor_us']} us | ref={ls['reference_latency_us']} us | gap={ls['total_gap_us']} us | eff={ls['achieved_efficiency']}"
    )
    print(f"  Decision: stop={sd['should_stop']} ({sd['stop_reason']}) — {sd['detail']}")
    for act in rep["next_actions"][:5]:
        print(
            f"  #{act['priority']} [{act['evidence_tier']}] {act['action_type']} (gap~{act['expected_gap_us']} us): {act['guidance']}"
        )


def _cmd_autoloop(argv: list[str]) -> None:
    a: argparse.Namespace = _parse_args(argv)
    from proofline.experiments.autoloop import (
        OptimizationSession,
        format_autoloop_report,
    )

    rep: dict[str, Any]
    session: OptimizationSession | None = None
    with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
        if a.action == "init":
            rep = _start(a)
        elif a.action == "prune":
            rep = _prune(a)
        elif a.action == "diagnose":
            rep = _diagnose(a)
        else:
            session = OptimizationSession.load(a.state)
            rep = _evaluate(a, session) if a.action == "eval" else session.summary()

    # A failed trace contains diagnostic information instead of action-specific fields.
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    if rep.get("trace_error"):
        if not a.json:
            label: str = "session baseline" if a.action == "status" else a.action
            print(f"error: autoloop {label} trace failed: {rep['trace_error']}", file=sys.stderr)
        raise SystemExit(1)
    if a.json:
        return
    if a.action == "prune":
        _print_pruning(rep)
    elif a.action == "diagnose":
        _print_diagnosis(rep)
    elif a.action == "eval":
        assert session is not None
        record: dict[str, Any] = rep["record"]
        print(
            f"[AutoLoop Eval] iter={record['iteration']} id={record['candidate_id']} status={record['status']} — {record['detail']}"
        )
        print(format_autoloop_report(session.summary()))
    else:
        print(format_autoloop_report(rep))
