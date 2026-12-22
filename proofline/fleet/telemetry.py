"""Production trace ingestion and reconciliation; event intervals use the common native algebra."""

from __future__ import annotations

import csv
import io
import json
import math
import numbers
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

from proofline._native.evidence import overlap_duration as _interval_overlap_len
from proofline._native.evidence import union_duration as _interval_union_len
from proofline._utils import sanitize_json as _sanitize_json
from proofline._utils import strict_float as _strict_float
from proofline.config import settings
from proofline.hardware.devices import dtype_bytes


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, p)) * float(len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - float(lo)
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _load_text_or_obj(source: Any) -> tuple[str | None, Any]:
    if isinstance(source, (dict, list)):
        return None, source
    if not isinstance(source, str) or not source.strip():
        raise ValueError(
            "evidence source must be a non-empty file path, JSON/CSV string, or parsed object"
        )
    raw = source.strip()
    if "\n" not in raw and "\r" not in raw and os.path.isfile(raw):
        with open(raw, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(), None
    return raw, None


_NCCL_RE = re.compile(
    r"(nccl|all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|sendrecv|deepep|nvshmem|rccl)",
    re.IGNORECASE,
)
_KV_XFER_RE = re.compile(r"(kv_?transfer|nixl|kv_?send|kv_?recv|mooncake|rdma_?kv)", re.IGNORECASE)


def parse_nccl_trace(source: Any) -> dict[str, Any]:
    """Parse Kineto / PyTorch Profiler Chrome Trace JSON into MEASURED compute vs. exposed-NCCL breakdown."""
    txt, obj = _load_text_or_obj(source)
    if obj is None:
        assert txt is not None
        try:
            obj = json.loads(txt)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid NCCL/Kineto trace JSON: {exc}") from exc

    events = (
        obj.get("traceEvents", [])
        if isinstance(obj, dict)
        else (obj if isinstance(obj, list) else [])
    )
    if not isinstance(events, list):
        raise ValueError("NCCL/Kineto trace must contain a list of traceEvents")  # noqa: TRY004 - malformed JSON document

    compute_iv: list[tuple[float, float]] = []
    comm_iv: list[tuple[float, float]] = []
    kv_iv: list[tuple[float, float]] = []
    op_totals_us: dict[str, float] = {}
    op_bytes: dict[str, float] = {}
    min_ts: float | None = None
    max_end: float | None = None
    valid_events = 0

    for ev in events:
        if not isinstance(ev, Mapping):
            continue
        if ev.get("ph", "X") not in ("X", "x"):
            continue
        ts = ev.get("ts")
        dur = ev.get("dur")
        if (
            isinstance(ts, bool)
            or isinstance(dur, bool)
            or not isinstance(ts, numbers.Real)
            or not isinstance(dur, numbers.Real)
        ):
            continue
        ts_f, dur_f = float(ts), float(dur)
        if not (math.isfinite(ts_f) and math.isfinite(dur_f)) or dur_f <= 0.0:
            continue
        name = str(ev.get("name", ""))
        cat = str(ev.get("cat", "")).lower()
        # Filter to GPU kernel / collective / memcpy events (or explicit nccl/kv names)
        is_kv = bool(_KV_XFER_RE.search(name))
        is_nccl = bool(_NCCL_RE.search(name)) or ("nccl" in cat) or ("collective" in cat)
        is_gpu_kernel = ("kernel" in cat) or ("gpu" in cat) or ("cuda" in cat) or is_nccl or is_kv
        if not is_gpu_kernel:
            continue
        end_f = ts_f + dur_f
        min_ts = ts_f if min_ts is None else min(min_ts, ts_f)
        max_end = end_f if max_end is None else max(max_end, end_f)
        valid_events += 1

        if is_kv:
            kv_iv.append((ts_f, end_f))
        elif is_nccl:
            comm_iv.append((ts_f, end_f))
            low_n = name.lower()
            bucket = (
                "all_to_all"
                if ("alltoall" in low_n or "all_to_all" in low_n or "deepep" in low_n)
                else "all_reduce"
                if ("allreduce" in low_n or "all_reduce" in low_n)
                else "all_gather"
                if ("allgather" in low_n or "all_gather" in low_n)
                else "reduce_scatter"
                if ("reducescatter" in low_n or "reduce_scatter" in low_n)
                else "p2p"
                if ("send" in low_n or "recv" in low_n or "p2p" in low_n)
                else "other_nccl"
            )
            op_totals_us[bucket] = op_totals_us.get(bucket, 0.0) + dur_f
            args = ev.get("args")
            if isinstance(args, Mapping):
                b_val = (
                    args.get("bytes")
                    or args.get("msg_bytes")
                    or args.get("In msg bytes")
                    or args.get("payload_bytes")
                )
                if b_val is None and args.get("In msg nelems") is not None:
                    nelems = args.get("In msg nelems")
                    dt_raw = args.get("dtype") or args.get("Data type") or args.get("data_type")
                    if (
                        not isinstance(nelems, bool)
                        and isinstance(nelems, numbers.Real)
                        and math.isfinite(float(nelems))
                        and float(nelems) > 0
                        and isinstance(dt_raw, str)
                        and dt_raw.strip()
                    ):
                        try:
                            b_val = float(nelems) * float(dtype_bytes(dt_raw.strip()))
                        except (TypeError, ValueError, OverflowError):
                            b_val = None
                if (
                    not isinstance(b_val, bool)
                    and isinstance(b_val, numbers.Real)
                    and math.isfinite(float(b_val))
                    and float(b_val) > 0
                ):
                    op_bytes[bucket] = op_bytes.get(bucket, 0.0) + float(b_val)
        else:
            compute_iv.append((ts_f, end_f))

    span_us = (
        (max_end - min_ts)
        if (min_ts is not None and max_end is not None and max_end > min_ts)
        else 0.0
    )
    comp_us = _interval_union_len(compute_iv)
    comm_us = _interval_union_len(comm_iv)
    kv_us = _interval_union_len(kv_iv)
    overlap_us = _interval_overlap_len(compute_iv, comm_iv)
    exposed_comm_us = max(0.0, comm_us - overlap_us)
    busy_us = _interval_union_len(compute_iv + comm_iv + kv_iv)
    idle_us = max(0.0, span_us - busy_us)
    eff_bw_by_op = {
        op_k: round((op_bytes[op_k] / (op_totals_us[op_k] * 1000.0)), 3)
        for op_k in op_bytes
        if op_totals_us.get(op_k, 0.0) > 0.0
    }

    return _sanitize_json(
        {
            "artifact": "nccl_kineto_trace",
            "provenance": "MEASURED",
            "valid_gpu_events": valid_events,
            "trace_span_ms": round(span_us / 1e3, 3),
            "compute_union_ms": round(comp_us / 1e3, 3),
            "comm_union_ms": round(comm_us / 1e3, 3),
            "comm_overlapped_ms": round(overlap_us / 1e3, 3),
            "comm_exposed_ms": round(exposed_comm_us / 1e3, 3),
            "kv_transfer_union_ms": round(kv_us / 1e3, 3),
            "idle_or_straggler_gap_ms": round(idle_us / 1e3, 3),
            "comm_overlap_pct": round((overlap_us / max(comm_us, 1e-9)) * 100.0, 2)
            if comm_us > 0
            else 0.0,
            "collective_totals_ms": {k: round(v / 1e3, 3) for k, v in sorted(op_totals_us.items())},
            "effective_bw_gbs_by_op": eff_bw_by_op,
        }
    )


def parse_flight_recorder(source: Any) -> dict[str, Any]:
    """Parse PyTorch Distributed Flight Recorder JSON dump for stalled collectives and straggler ranks."""
    txt, obj = _load_text_or_obj(source)
    if obj is None:
        assert txt is not None
        try:
            obj = json.loads(txt)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid Flight Recorder JSON: {exc}") from exc

    entries = (
        obj.get("entries", []) if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
    )
    if not isinstance(entries, list):
        raise ValueError("Flight Recorder dump must contain a list of entries")  # noqa: TRY004 - malformed JSON document

    stalled: list[dict[str, Any]] = []
    rank_durs: dict[int, list[float]] = {}
    pg_counts: dict[str, int] = {}

    for ent in entries:
        if not isinstance(ent, Mapping):
            continue
        state = str(ent.get("state", "")).lower()
        pg = str(ent.get("process_group", ent.get("pg_name", "default")))
        pg_counts[pg] = pg_counts.get(pg, 0) + 1
        rank_raw = ent.get("rank", ent.get("global_rank"))
        rank_id = (
            int(rank_raw)
            if (not isinstance(rank_raw, bool) and isinstance(rank_raw, numbers.Integral))
            else None
        )
        dur_ms = ent.get("duration_ms")
        if (
            dur_ms is None
            and isinstance(ent.get("duration_us"), numbers.Real)
            and not isinstance(ent.get("duration_us"), bool)
        ):
            dur_ms = float(ent["duration_us"]) / 1e3
        if state in ("scheduled", "started", "pending", "in_flight"):
            stalled.append(
                {
                    "rank": rank_id,
                    "pg": pg,
                    "collective": str(ent.get("profiling_name", ent.get("collective", "unknown"))),
                    "state": state,
                }
            )
        if (
            rank_id is not None
            and not isinstance(dur_ms, bool)
            and isinstance(dur_ms, numbers.Real)
        ):
            df = float(dur_ms)
            if math.isfinite(df) and df > 0.0:
                rank_durs.setdefault(rank_id, []).append(df)

    rank_means = {r: (sum(vs) / float(len(vs))) for r, vs in rank_durs.items() if vs}
    sorted_means = sorted(rank_means.values())
    med_ms = _percentile(sorted_means, 0.50)
    max_ms = sorted_means[-1] if sorted_means else 0.0
    straggler_ratio = (max_ms / med_ms) if med_ms > 0.0 else 1.0
    slowest_ranks = sorted(rank_means.items(), key=lambda kv: kv[1], reverse=True)[:5]

    return _sanitize_json(
        {
            "artifact": "pytorch_flight_recorder",
            "provenance": "MEASURED",
            "total_entries": len(entries),
            "stalled_collectives_count": len(stalled),
            "stalled_collectives_sample": stalled[:10],
            "ranks_observed": len(rank_means),
            "median_rank_collective_ms": round(med_ms, 3),
            "max_rank_collective_ms": round(max_ms, 3),
            "measured_straggler_ratio": round(straggler_ratio, 4),
            "slowest_ranks": [{"rank": r, "mean_ms": round(v, 3)} for r, v in slowest_ranks],
            "process_groups": pg_counts,
        }
    )


def _parse_records_json_or_csv(source: Any) -> list[dict[str, Any]]:
    txt, obj = _load_text_or_obj(source)
    if obj is not None:
        if isinstance(obj, dict):
            for key in ("records", "steps", "requests", "rows"):
                if isinstance(obj.get(key), list):
                    return [dict(r) for r in obj[key] if isinstance(r, Mapping)]
            return [dict(obj)]
        if isinstance(obj, list):
            return [dict(r) for r in obj if isinstance(r, Mapping)]
        raise ValueError("structured log must be a JSON object, array, JSONL, or CSV")
    assert txt is not None
    stripped = txt.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
            return _parse_records_json_or_csv(parsed)
        except json.JSONDecodeError:
            # Try JSONL
            rows: list[dict[str, Any]] = []
            for ln in stripped.splitlines():
                ln_s = ln.strip()
                if not ln_s:
                    continue
                item = json.loads(ln_s)
                if isinstance(item, Mapping):
                    rows.append(dict(item))
            if rows:
                return rows
            raise ValueError("failed to parse JSON/JSONL telemetry log")
    # CSV fallback
    reader = csv.DictReader(io.StringIO(stripped))
    out: list[dict[str, Any]] = []
    for row in reader:
        if row:
            out.append(dict(row))
    if not out:
        raise ValueError("telemetry log contains no valid rows")
    return out


def _opt_num(row: Mapping[str, Any], *keys: str) -> float | None:
    for k in keys:
        if k in row and row[k] is not None and row[k] != "":
            val = row[k]
            if isinstance(val, bool):
                continue
            try:
                f = float(val)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f):
                return f
    return None


def parse_cluster_training_log(source: Any) -> dict[str, Any]:
    """Parse production training step/ETTR telemetry (JSON, JSONL, or CSV)."""
    rows = _parse_records_json_or_csv(source)
    step_ms: list[float] = []
    mfus: list[float] = []
    tps: list[float] = []
    ckpt_stall_s = 0.0
    restart_s = 0.0
    wall_s = 0.0
    goodput_s = 0.0
    saw_goodput_s = False
    saw_downtime_s = False
    failures = 0
    explicit_ettrs: list[float] = []

    for r in rows:
        st = _opt_num(r, "step_time_ms", "step_ms", "T_step_ms")
        if st is not None and st > 0:
            step_ms.append(st)
        m = _opt_num(r, "mfu_pct", "goodput_mfu_pct")
        if m is not None and m >= 0:
            mfus.append(m)
        t = _opt_num(r, "tokens_per_sec", "tok_per_s")
        if t is not None and t > 0:
            tps.append(t)
        cs = _opt_num(r, "checkpoint_stall_s", "ckpt_stall_s")
        if cs is not None and cs >= 0:
            ckpt_stall_s += cs
            saw_downtime_s = True
        rs = _opt_num(r, "restart_downtime_s", "fault_downtime_s")
        if rs is not None and rs >= 0:
            restart_s += rs
            saw_downtime_s = True
        ws_v = _opt_num(r, "wall_clock_s", "window_s")
        if ws_v is not None and ws_v > 0:
            wall_s += ws_v
        gs_v = _opt_num(r, "goodput_s", "productive_s")
        if gs_v is not None and gs_v >= 0:
            goodput_s += gs_v
            saw_goodput_s = True
        nf = _opt_num(r, "num_failures", "failures")
        if nf is not None and nf >= 0:
            failures += round(nf)
        et = _opt_num(r, "ettr")
        if et is not None and 0.0 <= et <= 1.0:
            explicit_ettrs.append(et)

    step_ms.sort()
    has_steps = len(step_ms) > 0
    p50_step = _percentile(step_ms, 0.50) if has_steps else None
    p95_step = _percentile(step_ms, 0.95) if has_steps else None
    p99_step = _percentile(step_ms, 0.99) if has_steps else None
    mean_step = (sum(step_ms) / float(len(step_ms))) if has_steps else None

    if explicit_ettrs:
        meas_ettr = sum(explicit_ettrs) / float(len(explicit_ettrs))
    elif wall_s > 0.0 and saw_goodput_s:
        meas_ettr = min(1.0, max(0.0, goodput_s / wall_s))
    elif wall_s > 0.0 and saw_downtime_s:
        meas_ettr = max(0.0, min(1.0, (wall_s - ckpt_stall_s - restart_s) / wall_s))
    else:
        meas_ettr = None

    meas_mtbf_hr = (wall_s / 3600.0 / float(failures)) if (wall_s > 0.0 and failures > 0) else None
    return _sanitize_json(
        {
            "artifact": "cluster_training_log",
            "provenance": "MEASURED",
            "num_records": len(rows),
            "step_ms_mean": round(mean_step, 3) if mean_step is not None else None,
            "step_ms_p50": round(p50_step, 3) if p50_step is not None else None,
            "step_ms_p95": round(p95_step, 3) if p95_step is not None else None,
            "step_ms_p99": round(p99_step, 3) if p99_step is not None else None,
            "measured_tail_ratio_p99_p50": round(p99_step / p50_step, 4)
            if (p50_step is not None and p99_step is not None and p50_step > 0)
            else None,
            "measured_mfu_pct": round(sum(mfus) / float(len(mfus)), 2) if mfus else None,
            "measured_tokens_per_sec": round(sum(tps) / float(len(tps)), 1) if tps else None,
            "measured_ettr": round(meas_ettr, 4) if meas_ettr is not None else None,
            "measured_mtbf_hours": round(meas_mtbf_hr, 3) if meas_mtbf_hr is not None else None,
            "total_checkpoint_stall_s": round(ckpt_stall_s, 2),
            "total_restart_downtime_s": round(restart_s, 2),
            "total_failures": failures,
        }
    )


def parse_serving_latency_log(source: Any) -> dict[str, Any]:
    """Parse production inference latency telemetry (JSON, JSONL, or CSV)."""
    rows = _parse_records_json_or_csv(source)
    ttfts: list[float] = []
    tpots: list[float] = []
    kv_ms: list[float] = []
    q_ms: list[float] = []
    hits = 0
    hit_obs = 0
    depth_hist: dict[int, int] = {}

    for r in rows:
        v = _opt_num(r, "ttft_ms", "TTFT_ms")
        if v is not None and v >= 0:
            ttfts.append(v)
        v = _opt_num(r, "tpot_ms", "TPOT_ms")
        if v is not None and v >= 0:
            tpots.append(v)
        v = _opt_num(r, "kv_transfer_ms", "kv_xfer_ms")
        if v is not None and v >= 0:
            kv_ms.append(v)
        v = _opt_num(r, "queue_wait_ms", "wait_ms")
        if v is not None and v >= 0:
            q_ms.append(v)
        if "prefix_hit" in r and r["prefix_hit"] is not None and r["prefix_hit"] != "":
            raw_h = r["prefix_hit"]
            hit_obs += 1
            if raw_h is True or str(raw_h).strip().lower() in ("1", "true", "yes"):
                hits += 1
        ld = _opt_num(r, "loop_depth", "depth_steps")
        if ld is not None and ld >= 1:
            di = round(ld)
            depth_hist[di] = depth_hist.get(di, 0) + 1

    ttfts.sort()
    tpots.sort()
    kv_ms.sort()
    q_ms.sort()
    tot_depth = sum(depth_hist.values())
    emp_depth = (
        {str(k): round(v / float(tot_depth), 4) for k, v in sorted(depth_hist.items())}
        if tot_depth > 0
        else None
    )

    return _sanitize_json(
        {
            "artifact": "serving_latency_log",
            "provenance": "MEASURED",
            "num_requests": len(rows),
            "TTFT_p50_ms": round(_percentile(ttfts, 0.50), 2) if ttfts else None,
            "TTFT_p95_ms": round(_percentile(ttfts, 0.95), 2) if ttfts else None,
            "TTFT_p99_ms": round(_percentile(ttfts, 0.99), 2) if ttfts else None,
            "TPOT_p50_ms": round(_percentile(tpots, 0.50), 3) if tpots else None,
            "TPOT_p95_ms": round(_percentile(tpots, 0.95), 3) if tpots else None,
            "TPOT_p99_ms": round(_percentile(tpots, 0.99), 3) if tpots else None,
            "kv_transfer_p95_ms": round(_percentile(kv_ms, 0.95), 2) if kv_ms else None,
            "queue_wait_p99_ms": round(_percentile(q_ms, 0.99), 2) if q_ms else None,
            "measured_prefix_hit_rate": round(hits / float(hit_obs), 4) if hit_obs > 0 else None,
            "empirical_loop_depth_dist": emp_depth,
        }
    )


def reconcile_cluster_evidence(
    prediction: Mapping[str, Any] | None = None,
    *,
    nccl_trace: Any = None,
    flight_recorder: Any = None,
    training_log: Any = None,
    serving_log: Any = None,
    tolerance_pct: float | None = None,
) -> dict[str, Any]:
    """Reconcile Proofline's cluster predictions against real production telemetry & traces.

    Emits per-metric `CONFIRMED`/`WARN`/`REFUTED`/`UNVERIFIED` checks and attributes
    observed-vs-predicted gaps into 9 actionable cluster buckets.
    """
    if tolerance_pct is None:
        tolerance_pct = settings("cluster")["tolerance_pct"]
    tol = _strict_float(tolerance_pct, "tolerance_pct", exclusive_min=0.0, max_val=200.0)
    if all(x is None for x in (nccl_trace, flight_recorder, training_log, serving_log)):
        raise ValueError("at least one production evidence artifact must be supplied")

    parsed: dict[str, Any] = {}
    if nccl_trace is not None:
        parsed["nccl_trace"] = parse_nccl_trace(nccl_trace)
    if flight_recorder is not None:
        parsed["flight_recorder"] = parse_flight_recorder(flight_recorder)
    if training_log is not None:
        parsed["training_log"] = parse_cluster_training_log(training_log)
    if serving_log is not None:
        parsed["serving_log"] = parse_serving_latency_log(serving_log)

    checks: list[dict[str, Any]] = []
    buckets_ms: dict[str, float] = {
        "compute": 0.0,
        "hbm_memory": 0.0,
        "scale_up_nvlink": 0.0,
        "spine_congestion": 0.0,
        "ep_skew": 0.0,
        "kv_transfer": 0.0,
        "straggler_tail": 0.0,
        "fault_checkpoint_ettr": 0.0,
        "queuing_hol": 0.0,
    }
    actions: list[str] = []

    def _add_check(
        metric: str,
        pred_v: float | None,
        meas_v: float | None,
        unit: str,
        higher_is_worse: bool = True,
    ) -> None:
        if pred_v is None or meas_v is None:
            checks.append(
                {
                    "metric": metric,
                    "predicted": pred_v,
                    "measured": meas_v,
                    "unit": unit,
                    "status": "UNVERIFIED",
                }
            )
            return
        err_pct = ((meas_v - pred_v) / max(abs(pred_v), 1e-9)) * 100.0
        abs_err = abs(err_pct)
        if abs_err <= tol:
            status = "CONFIRMED"
        elif abs_err <= tol * 2.0:
            status = "WARN"
        else:
            status = "REFUTED"
        checks.append(
            {
                "metric": metric,
                "predicted": round(pred_v, 4),
                "measured": round(meas_v, 4),
                "unit": unit,
                "delta_pct": round(err_pct, 2),
                "status": status,
                "direction": "worse" if ((meas_v > pred_v) == higher_is_worse) else "better",
            }
        )

    pred_kind = str((prediction or {}).get("kind", ""))

    # 1. NCCL / Kineto trace reconciliation
    if "nccl_trace" in parsed:
        nt = parsed["nccl_trace"]
        pred_step = (
            float(prediction["T_step_with_straggler_ms"])
            if (prediction and "T_step_with_straggler_ms" in prediction)
            else None
        )
        if pred_step is not None and nt["trace_span_ms"] > 0:
            _add_check("trace_step_span_ms", pred_step, nt["trace_span_ms"], "ms")
        pred_bd = (prediction or {}).get("step_breakdown_ms", {})
        pred_comm = (
            (
                float(pred_bd.get("tp_comm_exposed", 0.0))
                + float(pred_bd.get("ep_comm_exposed", 0.0))
                + float(pred_bd.get("dp_fsdp_exposed", 0.0))
            )
            if pred_bd
            else None
        )
        if pred_comm is not None:
            meas_comm = (
                nt["comm_exposed_ms"]
                if (nt["valid_gpu_events"] > 0 and nt["comm_union_ms"] > 0.0)
                else None
            )
            _add_check("exposed_collective_ms", pred_comm, meas_comm, "ms")
            comm_gap = max(0.0, (meas_comm - pred_comm)) if meas_comm is not None else 0.0
            if nt["collective_totals_ms"].get("all_to_all", 0.0) > 0.4 * max(
                nt["comm_union_ms"], 1e-6
            ):
                buckets_ms["ep_skew"] += comm_gap * 0.6
                buckets_ms["spine_congestion"] += comm_gap * 0.4
                if comm_gap > 0.0:
                    actions.append(
                        "Exposed All-to-All exceeds floor: enable DeepEP overlap or inspect MoE router skew / Clos spine congestion."
                    )
            else:
                buckets_ms["spine_congestion"] += comm_gap * 0.65
                buckets_ms["scale_up_nvlink"] += comm_gap * 0.35
        if nt["idle_or_straggler_gap_ms"] > 0.0:
            buckets_ms["straggler_tail"] += nt["idle_or_straggler_gap_ms"]
        if nt["kv_transfer_union_ms"] > 0.0:
            buckets_ms["kv_transfer"] += nt["kv_transfer_union_ms"]

    # 2. Flight Recorder reconciliation
    if "flight_recorder" in parsed:
        fr = parsed["flight_recorder"]
        if fr["stalled_collectives_count"] > 0:
            checks.append(
                {
                    "metric": "flight_recorder_stalled_collectives",
                    "predicted": 0,
                    "measured": fr["stalled_collectives_count"],
                    "unit": "count",
                    "status": "REFUTED",
                }
            )
            actions.append(
                f"Detected {fr['stalled_collectives_count']} stalled/incomplete collective(s) in Flight Recorder; inspect hung rank(s) before tuning kernels."
            )
        pred_strag_r = (
            (1.0 + float(prediction["straggler_tax_pct"]) / 100.0)
            if (prediction and "straggler_tax_pct" in prediction)
            else None
        )
        meas_strag_r = fr["measured_straggler_ratio"] if fr["ranks_observed"] >= 2 else None
        _add_check("rank_straggler_ratio", pred_strag_r, meas_strag_r, "x")
        if meas_strag_r is not None and meas_strag_r > 1.15:
            buckets_ms["straggler_tail"] += max(
                0.0, fr["max_rank_collective_ms"] - fr["median_rank_collective_ms"]
            )
            top_r = [str(x["rank"]) for x in fr["slowest_ranks"][:3]]
            actions.append(
                f"Rank straggler skew {fr['measured_straggler_ratio']:.2f}x concentrated on ranks {', '.join(top_r)}; check thermal throttle / NIC link flaps."
            )

    # 3. Training log & ETTR reconciliation
    if "training_log" in parsed:
        tl = parsed["training_log"]
        if prediction and pred_kind == "cluster_training":
            _add_check(
                "training_step_p50_ms",
                float(prediction["T_step_ideal_ms"]),
                tl["step_ms_p50"],
                "ms",
            )
            _add_check(
                "training_ettr",
                float(prediction["ettr"]),
                tl["measured_ettr"],
                "ratio",
                higher_is_worse=False,
            )
            if tl["measured_mfu_pct"] is not None:
                _add_check(
                    "goodput_mfu_pct",
                    float(prediction["effective_goodput_mfu_pct"]),
                    tl["measured_mfu_pct"],
                    "%",
                    higher_is_worse=False,
                )
            if (
                tl["measured_ettr"] is not None
                and tl["measured_ettr"] < float(prediction["ettr"]) - 0.03
            ):
                ref_step = (
                    tl["step_ms_p50"]
                    if (tl["step_ms_p50"] is not None and tl["step_ms_p50"] > 0)
                    else float(prediction["T_step_ideal_ms"])
                )
                ettr_gap_ms = ref_step * (
                    1.0 / max(tl["measured_ettr"], 1e-6)
                    - 1.0 / max(float(prediction["ettr"]), 1e-6)
                )
                buckets_ms["fault_checkpoint_ettr"] += max(0.0, ettr_gap_ms)
                actions.append(
                    f"Measured ETTR ({tl['measured_ettr'] * 100:.1f}%) trails model ({float(prediction['ettr']) * 100:.1f}%): audit checkpoint stalls & node restart times."
                )
            step_gap = (
                max(0.0, tl["step_ms_p50"] - float(prediction["T_step_ideal_ms"]))
                if tl["step_ms_p50"] is not None
                else 0.0
            )
            if step_gap > 0.0 and "nccl_trace" not in parsed:
                buckets_ms["compute"] += step_gap * 0.5
                buckets_ms["hbm_memory"] += step_gap * 0.5
        if (
            tl["step_ms_p99"] is not None
            and tl["step_ms_p50"] is not None
            and tl["step_ms_p99"] > tl["step_ms_p50"] > 0
        ):
            buckets_ms["straggler_tail"] += tl["step_ms_p99"] - tl["step_ms_p50"]

    # 4. Serving latency log reconciliation
    if "serving_log" in parsed:
        sl = parsed["serving_log"]
        sel = (prediction or {}).get("selected") if pred_kind == "cluster_inference" else prediction
        if isinstance(sel, Mapping):
            _add_check("serving_TTFT_p99_ms", sel.get("TTFT_p99_ms"), sl["TTFT_p99_ms"], "ms")
            _add_check("serving_TPOT_p99_ms", sel.get("TPOT_p99_ms"), sl["TPOT_p99_ms"], "ms")
            if sl["kv_transfer_p95_ms"] is not None:
                pred_kv = (
                    (sel.get("kv_transfer") or {}).get("exposed_ttft_ms")
                    if isinstance(sel.get("kv_transfer"), Mapping)
                    else None
                )
                _add_check("serving_kv_transfer_ms", pred_kv, sl["kv_transfer_p95_ms"], "ms")
                buckets_ms["kv_transfer"] += max(
                    0.0, sl["kv_transfer_p95_ms"] - float(pred_kv or 0.0)
                )
            if sl["queue_wait_p99_ms"] is not None:
                pred_q = sel.get("queue_wait_p99_ms")
                _add_check("serving_queue_wait_p99_ms", pred_q, sl["queue_wait_p99_ms"], "ms")
                buckets_ms["queuing_hol"] += max(
                    0.0, sl["queue_wait_p99_ms"] - float(pred_q or 0.0)
                )
                if pred_q is not None and sl["queue_wait_p99_ms"] > float(pred_q) * 1.5:
                    actions.append(
                        "Measured P99 queue wait exceeds model: enable KV-aware routing, chunked prefill, or expand prefill pool."
                    )
            if sl["measured_prefix_hit_rate"] is not None:
                pred_h = sel.get("effective_prefix_hit_rate")
                _add_check(
                    "prefix_cache_hit_rate",
                    pred_h,
                    sl["measured_prefix_hit_rate"],
                    "ratio",
                    higher_is_worse=False,
                )

    # Summarize status & dominant gap bucket
    statuses = [c["status"] for c in checks]
    overall = (
        "REFUTED"
        if "REFUTED" in statuses
        else "WARN"
        if "WARN" in statuses
        else "CONFIRMED"
        if "CONFIRMED" in statuses
        else "UNVERIFIED"
    )
    rounded_buckets = {k: round(v, 3) for k, v in buckets_ms.items()}
    total_gap = sum(rounded_buckets.values())
    dom_bucket = (
        max(rounded_buckets, key=rounded_buckets.__getitem__) if total_gap > 0.0 else "none"
    )

    # Compute calibration multiplier if step or TTFT/TPOT paired prediction exists
    cal_ratio: float | None = None
    for c in checks:
        if (
            c["metric"] in ("training_step_p50_ms", "trace_step_span_ms", "serving_TTFT_p99_ms")
            and c.get("predicted")
            and c.get("measured")
        ):
            cal_ratio = round(float(c["measured"]) / float(c["predicted"]), 4)
            break

    return _sanitize_json(
        {
            "kind": "cluster_reconcile",
            "overall_status": overall,
            "tolerance_pct": tol,
            "checks": checks,
            "gap_attribution_ms": rounded_buckets,
            "dominant_gap_bucket": dom_bucket,
            "suggested_calibration_scale": cal_ratio,
            "prescriptions": actions
            or [
                "Observed production telemetry aligns with Proofline cluster model within tolerance."
            ],
            "parsed_evidence": parsed,
            "provenance": "MEASURED_RECONCILED",
        }
    )
