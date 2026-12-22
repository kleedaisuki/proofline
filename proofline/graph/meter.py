"""
Trace a real nn.Module using PyTorch meta tensors and compute hardware latency
bounds. Dynamic decisions and inferred operations appear in trace_assumptions.

    from proofline import GPU_PRESETS, analyze, compare_models, print_compare

    g = GPU_PRESETS["rtx5090_measured"]
    r = analyze(model, (1, 32, 256, 256), g, dtype="bf16")
    r["T_stage_fwd_us"]    stage-fused hardware lower bound (forward)
    r["T_stage_train_us"]  stage-fused hardware lower bound (fwd + bwd)
    r["T_abs_floor_fwd_us"] cross-layer persistent-kernel floor
    r["T_eager_us"]        per-kernel floor under eager PyTorch dispatch
"""

from __future__ import annotations

import numbers
from typing import Any, Mapping, Sequence

import torch

from proofline.graph.aten import _classify_op as _classify_op
from proofline.graph.aten import (
    _iter_tensors,
    _short_op_name,
)
from proofline.graph.aten import _op_flops as _op_flops
from proofline.graph.aten import _prod as _prod
from proofline.graph.aten import _scatter_domain_info as _scatter_domain_info
from proofline.graph.aten import _tensor_nbytes as _tensor_nbytes
from proofline.graph.custom_ops import (
    CustomModuleSpec,
    CustomOpSpec,
    get_active_tracer,
    get_dynamic_trace_policy,
    pause_active_tracer,
)
from proofline.graph.custom_ops import CustomOpCost as CustomOpCost
from proofline.graph.custom_ops import bind_active_tracer as bind_active_tracer
from proofline.graph.custom_ops import cast_module_for_meta as cast_module_for_meta
from proofline.graph.custom_ops import intercept_custom_ops as intercept_custom_ops
from proofline.graph.custom_ops import is_tracer_paused as is_tracer_paused
from proofline.graph.custom_ops import (
    materialize_meta_inputs as materialize_meta_inputs,
)
from proofline.graph.custom_ops import meta_trace_guards as meta_trace_guards
from proofline.graph.ir import ComputeDAG
from proofline.graph.meta_inputs import TensorInputs
from proofline.graph.trace import (
    CompleteTrace,
    PartialTrace,
    TraceResult,
    describe_trace,
)
from proofline.hardware.devices import _dtype_key


def _parse_dtype(dtype: Any) -> torch.dtype:
    """Trace the configured execution format, keeping storage cost separate."""
    from proofline.hardware.formats import NumericFormat, format_spec

    if dtype is None:
        return torch.float32
    spec: NumericFormat | None = format_spec(dtype)
    if spec is not None:
        return {
            "fp16": torch.float16, "bf16": torch.bfloat16,
            "fp32": torch.float32, "fp64": torch.float64,
        }[spec.trace_dtype]
    if isinstance(dtype, torch.dtype):
        return dtype
    raise ValueError(f"Unsupported dtype={dtype!r}")


def _record_dynamic_op(op_tag: str) -> None:
    tracer = get_active_tracer()
    if tracer is not None:
        dyn = getattr(tracer, "dynamic_ops_used", None)
        if isinstance(dyn, dict):
            dyn[op_tag] = dyn.get(op_tag, 0) + 1


def _dispatch_with_complex_fallback(func: Any, short: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Execute ATen op on FakeTensor/meta with safe promotion for complex/half and data-dependent dynamic ops."""
    if short == "_local_scalar_dense" and args and torch.is_tensor(args[0]) and args[0].device.type == "meta":
        _record_dynamic_op("item_scalar")
        pol = get_dynamic_trace_policy()
        t0 = args[0]
        if t0.dtype == torch.bool:
            return bool(pol.scalar_default)
        if t0.is_floating_point():
            return float(pol.scalar_default)
        return int(pol.scalar_default)

    if short in ("nonzero", "nonzero_numpy") and args and torch.is_tensor(args[0]) and args[0].device.type == "meta":
        _record_dynamic_op(short)
        pol = get_dynamic_trace_policy()
        t0 = args[0]
        n_el = int(t0.numel())
        nnz = pol.selected_count(n_el)
        with pause_active_tracer():
            if short == "nonzero_numpy":
                return tuple(torch.empty((nnz,), device="meta", dtype=torch.long) for _ in range(max(1, t0.dim())))
            return torch.empty((nnz, max(1, t0.dim())), device="meta", dtype=torch.long)

    if short == "index" and len(args) >= 2 and isinstance(args[1], (list, tuple)):
        idx_list = args[1]
        if any(torch.is_tensor(idx) and idx.dtype == torch.bool and idx.device.type == "meta" for idx in idx_list):
            _record_dynamic_op("bool_mask_index")
            pol = get_dynamic_trace_policy()
            expanded: list[Any] = []
            with pause_active_tracer():
                for idx in idx_list:
                    if torch.is_tensor(idx) and idx.dtype == torch.bool and idx.device.type == "meta":
                        n_el = int(idx.numel())
                        nnz = pol.selected_count(n_el)
                        expanded.extend(torch.empty((nnz,), device="meta", dtype=torch.long) for _ in range(max(1, idx.dim())))
                    else:
                        expanded.append(idx)
            args = (args[0], expanded, *args[2:])

    if short == "view_as_complex" and args and torch.is_tensor(args[0]):
        t0 = args[0]
        if t0.dtype in (torch.bfloat16, torch.float16):
            t0 = t0.to(torch.float32)
        if t0.stride(-1) != 1:
            t0 = t0.contiguous()
        args = (t0, *args[1:])
    elif short == "view_as_real" and args and torch.is_tensor(args[0]) and args[0].is_conj():
        args = (args[0].resolve_conj(), *args[1:])
    elif short in ("complex", "polar") and len(args) >= 2 and torch.is_tensor(args[0]) and torch.is_tensor(args[1]):
        if args[0].dtype in (torch.bfloat16, torch.float16) or args[1].dtype in (torch.bfloat16, torch.float16):
            args = (args[0].to(torch.float32), args[1].to(torch.float32), *args[2:])
    elif short.startswith(("_fft_", "fft_")) and args and torch.is_tensor(args[0]):
        t0 = args[0]
        if t0.dtype in (torch.bfloat16, torch.float16):
            args = (t0.to(torch.float32), *args[1:])
        elif t0.dtype == getattr(torch, "complex32", None):
            args = (t0.to(torch.complex64), *args[1:])

    try:
        return func(*args, **kwargs)
    except (RuntimeError, NotImplementedError, TypeError) as exc:
        msg = str(exc)
        if any(tok in msg for tok in ("should be the same", "must have the same dtype", "expected scalar type")):
            # Handle mixed fp32/bf16/fp16 activations after explicit `.float()` subgraphs (e.g. SSM/RoPE blocks)
            flt_ts = [t for t in _iter_tensors((args, kwargs)) if t.is_floating_point()]
            if len(flt_ts) >= 2:
                pref_dt = flt_ts[1].dtype
                cast_args = tuple(a.to(pref_dt) if (torch.is_tensor(a) and a.is_floating_point()) else a for a in args)
                cast_kw = {
                    k: (v.to(pref_dt) if (torch.is_tensor(v) and v.is_floating_point()) else v)
                    for k, v in kwargs.items()
                }
                return func(*cast_args, **cast_kw)
        if not any(
            tok in msg
            for tok in ("scalarType", "Complex", "BFloat16", "Half", "not implemented", "Unsupported dtype")
        ):
            raise

        # Retry 1: promote low-precision real -> float32 and complex32 -> complex64
        def _upcast(x: Any) -> Any:
            if torch.is_tensor(x):
                if x.dtype in (torch.bfloat16, torch.float16):
                    return x.to(torch.float32)
                if x.dtype == getattr(torch, "complex32", None):
                    return x.to(torch.complex64)
            elif isinstance(x, tuple):
                return tuple(_upcast(v) for v in x)
            elif isinstance(x, list):
                return [_upcast(v) for v in x]
            return x

        up_args = tuple(_upcast(a) for a in args)
        up_kwargs = {k: _upcast(v) for k, v in kwargs.items()}
        try:
            return func(*up_args, **up_kwargs)
        except Exception:
            pass

        # Retry 2: infer output meta shape via real-component projection for ops lacking complex meta kernels
        cplx_inputs = [t for t in _iter_tensors((up_args, up_kwargs)) if t.is_complex()]
        if cplx_inputs:
            target_cdtype = cplx_inputs[0].dtype

            def _to_real(x: Any) -> Any:
                if torch.is_tensor(x) and x.is_complex():
                    return x.real
                if isinstance(x, tuple):
                    return tuple(_to_real(v) for v in x)
                if isinstance(x, list):
                    return [_to_real(v) for v in x]
                return x

            real_out = func(*tuple(_to_real(a) for a in up_args), **{k: _to_real(v) for k, v in up_kwargs.items()})
            if short in ("abs", "angle", "isnan", "isinf"):
                return real_out
            if torch.is_tensor(real_out):
                return torch.empty(real_out.shape, device=real_out.device, dtype=target_cdtype)
        raise


def _dispatch_or_auto_synthesize(
    tracer: Any,
    func: Any,
    fname: str,
    short: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, bool]:
    """Dispatch `func` on meta, or auto-synthesize output & fused Roofline cost if `func` is
    an unregistered `TORCH_LIBRARY` / `torch.ops.<ns>.<op>` operator lacking a `Meta` kernel.
    """
    try:
        return _dispatch_with_complex_fallback(func, short, args, kwargs), False
    except (NotImplementedError, RuntimeError):
        if not fname.startswith(("aten.", "prim.")):
            in_ts = list(_iter_tensors((args, kwargs)))
            if in_ts and any(t.device.type == "meta" for t in in_ts):
                from proofline.graph.auto_custom import (
                    synthesize_missing_meta_custom_op,
                )

                out, cost = synthesize_missing_meta_custom_op(func, args, kwargs)
                tracer.record_custom_op(cost, in_ts, out)
                auto_rec = getattr(tracer, "auto_inferred_ops", None)
                if isinstance(auto_rec, dict):
                    auto_rec[cost.name] = "torch_ops_schema"
                return out, True
        raise


def _merge_byte_intervals(ivs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    clean = sorted((int(a), int(b)) for a, b in ivs if b > a)
    if not clean:
        return []
    merged = [clean[0]]
    for s, e in clean[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _interval_overlap_bytes(a_ivs: list[tuple[int, int]], b_ivs: list[tuple[int, int]]) -> int:
    if not a_ivs or not b_ivs:
        return 0
    i = j = 0
    tot = 0
    while i < len(a_ivs) and j < len(b_ivs):
        s = max(a_ivs[i][0], b_ivs[j][0])
        e = min(a_ivs[i][1], b_ivs[j][1])
        if e > s:
            tot += e - s
        if a_ivs[i][1] < b_ivs[j][1]:
            i += 1
        else:
            j += 1
    return tot


def CostMeter(*args: Any, **kwargs: Any):
    """Unified FakeTensor/Meta tracer alias backed by `autodiff_bounds._DAGTraceMeter`."""
    from proofline.graph.autodiff_bounds import _DAGTraceMeter

    return _DAGTraceMeter(*args, **kwargs)


def analyze(
    model: torch.nn.Module,
    input_shape: Any,
    gpu: Any,
    warmup: bool = True,
    quiet: bool = True,
    dtype: Any = torch.float32,
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None = None,
    enable_custom_ops: bool = True,
    eval_mode: bool = True,
) -> dict[str, Any]:
    """Trace model once via the unified `ComputeDAG` tracer (zero VRAM, caller unmutated)."""
    del warmup
    from proofline.graph.autodiff_bounds import dag_from_torch_module

    dag: ComputeDAG = dag_from_torch_module(
        model,
        input_shape,
        dtype=dtype,
        gpu=gpu,
        input_requires_grad=False,
        custom_ops=custom_ops,
        custom_modules=custom_modules,
        enable_custom_ops=enable_custom_ops,
        eval_mode=eval_mode,
    )
    return report_from_dag(dag, gpu, dtype=dtype, quiet=quiet)


def report_from_dag(
    dag: ComputeDAG | TraceResult, gpu: Any, dtype: Any = None, quiet: bool = True,
) -> dict[str, Any]:
    """Evaluate the stage summary from a PyTorch trace without executing the model again.

    Storage formats may be changed when they share the trace's execution dtype.
    Incomplete traces return explicitly marked prefix diagnostics, as in analyze().
    """
    from proofline.graph.stages import estimate_stages, native
    from proofline.graph.storage import StorageLayout, storage_layout
    from proofline.hardware.formats import NumericFormat, format_spec

    if isinstance(dag, CompleteTrace):
        dag = dag.graph
    elif isinstance(dag, PartialTrace):
        dag = dag.prefix
    ss: Mapping[str, Any] | None = dag.notes.get("stage_summary")
    if not ss or "stages" not in ss:
        raise ValueError(f"{dag.name}: missing stage_summary; use a DAG from dag_from_torch_module")
    if ss.get("n_nodes", len(dag.nodes)) != len(dag.nodes):
        raise ValueError(f"{dag.name}: stale stage_summary; the node count changed after tracing")
    requested: Any = dtype if dtype is not None else dag.notes.get("dtype_key", dag.dtype)
    spec: NumericFormat | None = format_spec(requested)
    if dtype is None and spec is None:
        # A trace may carry a PyTorch dtype outside the numeric format catalog (e.g. complex).
        requested = getattr(torch, str(requested), requested)
    target_dtype: torch.dtype = _parse_dtype(requested)
    if str(target_dtype).removeprefix("torch.") != str(dag.dtype).removeprefix("torch."):
        raise ValueError(f"{dag.name}: {requested} requires {target_dtype}; retrace the {dag.dtype} DAG")
    trace_name: str = str(target_dtype).removeprefix("torch.")
    layout: StorageLayout = storage_layout(requested, trace_name, target_dtype.itemsize)
    per: dict[str, Any] = ss["rec"]
    n_kernels: int = int(ss["n_kernels"])
    n_view_ops: int = int(ss["n_view_ops"])
    n_stages: int = max(1, len(ss["stages"])) if n_kernels > 0 else 0
    estimate: native.Estimate = estimate_stages(dag, gpu, layout)
    top: list[tuple[str, Any]] = sorted(per.items(), key=lambda kv: -kv[1]["count"])[:12]
    caveats: list[str] = list(dag.notes.get("warnings", []))
    if any(_short_op_name(key) == "masked_fill" for key in per):
        caveats.append(
            "Out-of-place masked_fill may copy its input in some eager backends. "
            "The static estimate does not charge a backend-specific copy. "
            "Check device_to_device_copies with proofline gap --from-trace TRACE.json."
        )
    out: dict[str, Any] = {
        "runtime_caveats": caveats,
        **describe_trace(dag),
        "dtype": layout.dtype,
        "dtype_key": layout.key,
        "trace_dtype": trace_name,
        "weight_bytes_per_elem": layout.weight_bytes,
        "act_bytes_per_elem": layout.activation_bytes,
        "n_ops": int(ss["n_ops"]),
        "n_kernels": n_kernels,
        "n_view_ops": n_view_ops,
        "n_stages": n_stages,
        "W_GFLOP": estimate.work / 1e9,
        "Q_MB": estimate.fused_bytes / 1e6,
        "Q_fused_MB": estimate.fused_bytes / 1e6,
        "Q_unfused_MB": estimate.unfused_bytes / 1e6,
        "Q_min_io_MB": estimate.minimum_io / 1e6,
        "arithmetic_intensity": estimate.intensity,
        "binding": estimate.binding,
        "T_compute_us": estimate.compute * 1e6,
        "T_memory_us": estimate.memory * 1e6,
        "T_serial_us": estimate.serial * 1e6,
        "T_stage_fwd_us": estimate.forward * 1e6,
        "T_stage_l2_recurrent_us": estimate.cached_forward * 1e6,
        "max_param_reuse_steps": int(ss["max_param_reuse"]),
        "l2_recurrent_resident": estimate.resident,
        "repeated_param_MB": estimate.repeated_bytes / 1e6,
        "host_sync_ops": dict(ss["host_sync_ops"]),
        "T_stage_train_us": estimate.train * 1e6,
        "T_abs_floor_fwd_us": estimate.floor * 1e6,
        "T_no_fusion_us": estimate.unfused * 1e6,
        "T_fused_us": estimate.forward * 1e6,
        "T_eager_us": estimate.eager * 1e6,
        "fusion_gain_x": estimate.eager / max(estimate.forward, 1e-18),
        "top_ops": [(_short_op_name(k), v["count"]) for k, v in top],
        "custom_ops_used": dict(dag.notes.get("custom_ops_used", {})),
        "auto_inferred_ops": dict(dag.notes.get("auto_inferred_ops", {})),
        "dynamic_ops_used": dict(dag.notes.get("dynamic_ops_used", {})),
        "rec": {name: dict(row) for name, row in per.items()},
        "stages": estimate.scaled_costs or list(ss["stages"]),
    }
    if not quiet:
        print(
            "ok=%s dtype=%s kernels=%d (views=%d) stages=%d W=%.3f GFLOP Q_fused=%.2f MB (unfused=%.2f MB) AI=%.1f FLOP/B"
            % (
                out["ok"],
                out["dtype"],
                n_kernels,
                n_view_ops,
                n_stages,
                out["W_GFLOP"],
                out["Q_fused_MB"],
                out["Q_unfused_MB"],
                estimate.intensity,
            )
        )
        if out["error"]:
            print("  trace error:", out["error"])
        for caveat in caveats:
            print("  Note:", caveat)
        print(
            "  T_stage_fwd %.1f us | T_stage_train %.1f us | T_abs_floor %.1f us | T_eager %.1f us | binding=%s"
            % (
                out["T_stage_fwd_us"],
                out["T_stage_train_us"],
                out["T_abs_floor_fwd_us"],
                out["T_eager_us"],
                estimate.binding,
            )
        )
    return out


# ---------------------------------------------------------------- ranking
def compare_models(
    models: dict[str, torch.nn.Module] | list[torch.nn.Module] | tuple[torch.nn.Module, ...],
    input_shape: TensorInputs,
    gpu: Any,
    names: list[str] | None = None,
    use: str = "stage_fwd",
    dtype: Any = torch.float32,
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None = None,
) -> list[dict[str, Any]]:
    """Trace multiple models and rank by requested floor key."""
    if isinstance(models, (list, tuple)):
        names = names or [f"m{i}" for i in range(len(models))]
        models = dict(zip(names, models))

    key_map = {
        "eager": "T_eager_us",
        "fused": "T_stage_fwd_us",
        "stage_fwd": "T_stage_fwd_us",
        "stage_train": "T_stage_train_us",
        "abs_floor": "T_abs_floor_fwd_us",
    }
    sort_key = key_map.get(use, "T_stage_fwd_us")
    rows: list[dict[str, Any]] = []
    for name, m in models.items():
        r = analyze(m, input_shape, gpu, quiet=True, dtype=dtype, custom_ops=custom_ops, custom_modules=custom_modules)
        r_row = dict(r)
        r_row["name"] = name
        r_row["sort_val"] = float(r[sort_key])
        rows.append(r_row)

    rows.sort(key=lambda x: (not bool(x.get("ok", True)), x["sort_val"]))
    ok_vals = [r["sort_val"] for r in rows if r.get("ok", True)]
    best = max(ok_vals[0], 1e-12) if ok_vals else (max(rows[0]["sort_val"], 1e-12) if rows else 1.0)
    for r in rows:
        r["vs_best"] = (r["sort_val"] / best) if r.get("ok", True) else None
    return rows


def _format_input_spec(spec: Any) -> str:
    if torch.is_tensor(spec):
        dt = str(spec.dtype).replace("torch.", "")
        return f"{tuple(spec.shape)}:{dt}"
    if isinstance(spec, Mapping):
        return "{" + ", ".join(f"{k}={_format_input_spec(v)}" for k, v in spec.items()) + "}"
    if isinstance(spec, (tuple, list)):
        if spec and all(isinstance(x, numbers.Integral) and not isinstance(x, bool) for x in spec):
            return str(tuple(int(x) for x in spec))
        return "(" + ", ".join(_format_input_spec(v) for v in spec) + ")"
    return str(spec)


def print_compare(
    models: dict[str, torch.nn.Module] | list[torch.nn.Module] | tuple[torch.nn.Module, ...],
    input_shape: Any,
    gpu: Any,
    names: list[str] | None = None,
    use: str = "stage_fwd",
    dtype: Any = torch.float32,
    phase: str = "both",
) -> list[dict[str, Any]]:
    rows = compare_models(models, input_shape, gpu, names=names, use=use, dtype=dtype)
    dt_str = rows[0]["dtype"] if rows and "dtype" in rows[0] else _dtype_key(dtype)
    col_w = min(36, max(16, max((len(str(r["name"])) for r in rows), default=16)))
    print(gpu)
    print("input %s | dtype=%s | ranked by T_%s (lower = faster floor)" % (_format_input_spec(input_shape), dt_str, use))
    print()
    from proofline.graph.phase import Phase

    if phase not in ("decode", "prefill") and Phase.parse(phase) is Phase.FORWARD:
        hdr = f"%-{col_w}s %10s %10s %7s %7s %8s %9s %7s %8s"
        print(hdr % ("model", "T_fwd(us)", "T_eag(us)", "vsBest", "stages", "W(GF)", "Q_f(MB)", "AI", "binding"))
        print("-" * (col_w + 76))
        for r in rows:
            mark = "" if r["ok"] else " *"
            vs_str = ("%6.2fx" % r["vs_best"]) if r["ok"] else "   ERR "
            print(
                f"%-{col_w}s %10.1f %10.1f %7s %7d %8.3f %9.2f %7.1f %8s%s"
                % (
                    r["name"][:col_w],
                    r["T_stage_fwd_us"],
                    r["T_eager_us"],
                    vs_str,
                    r["n_stages"],
                    r["W_GFLOP"],
                    r["Q_fused_MB"],
                    r["arithmetic_intensity"],
                    r["binding"],
                    mark,
                )
            )
    else:
        hdr = f"%-{col_w}s %10s %10s %10s %7s %7s %8s %9s %8s"
        print(hdr % ("model", "T_fwd(us)", "T_trn(us)", "T_eag(us)", "vsBest", "stages", "W(GF)", "Q_f(MB)", "binding"))
        print("-" * (col_w + 80))
        for r in rows:
            mark = "" if r["ok"] else " *"
            vs_str = ("%6.2fx" % r["vs_best"]) if r["ok"] else "   ERR "
            print(
                f"%-{col_w}s %10.1f %10.1f %10.1f %7s %7d %8.3f %9.2f %8s%s"
                % (
                    r["name"][:col_w],
                    r["T_stage_fwd_us"],
                    r["T_stage_train_us"],
                    r["T_eager_us"],
                    vs_str,
                    r["n_stages"],
                    r["W_GFLOP"],
                    r["Q_fused_MB"],
                    r["binding"],
                    mark,
                )
            )
    failed = [r for r in rows if not r["ok"]]
    if failed:
        print("\n* trace failed on %d model(s):" % len(failed))
        for r in failed:
            print("  - %s: %s" % (r["name"], r.get("error") or "unsupported op during meta/FakeTensor trace"))
    return rows
