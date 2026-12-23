"""Identify TF32-eligible operations and replay with strict precision."""

from __future__ import annotations

from typing import Any, Callable

import torch

from proofline.experiments.errors.capture import (
    _call_model_with_example,
    _sync_device,
)
from proofline.experiments.errors.equality import (
    _trees_bit_exact_equal,
)
from proofline.experiments.errors.policy import policy
from proofline.experiments.errors.snapshot import (
    _to_cpu_detached_tree,
)
from proofline.experiments.errors.trees import (
    _aggregate_witnesses,
    _collect_tree_witnesses,
)
from proofline.experiments.measurement.runtime import _isolated_rng_context


def _eligible(func: Any, tf32_ops: frozenset[str]) -> bool:
    raw_fn = str(getattr(func, "__name__", func)).lower()
    if "::" in raw_fn:
        raw_fn = raw_fn.split("::", 1)[1]
    elif raw_fn.startswith("aten."):
        raw_fn = raw_fn[5:]
    fn_name = raw_fn.split(".")[0]
    pkt_name = str(getattr(getattr(func, "overloadpacket", None), "_qualified_op_name", "") or "").lower()
    if "::" in pkt_name:
        pkt_name = pkt_name.split("::", 1)[1]
    return fn_name in tf32_ops or pkt_name in tf32_ops


def _detect_tf32_eligible_ops(
    mod_or_fn: Any,
    inp_pair: Any,
    dev_obj: torch.device,
    dev_idx: int,
    seed: int,
) -> bool:
    """Return True iff executing `mod_or_fn` dispatches at least one TF32-eligible matmul/conv op."""
    from torch.utils._python_dispatch import TorchDispatchMode

    tf32_ops: frozenset[str] = policy().tf32_ops
    found = [False]

    class _OpSniff(TorchDispatchMode):
        def __torch_dispatch__(self, func: Callable[..., Any], types: tuple[type, ...], args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
            if _eligible(func, tf32_ops):
                found[0] = True
            return func(*args, **(kwargs or {}))

    try:
        with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
            with _OpSniff():
                with torch.no_grad():
                    _call_model_with_example(mod_or_fn, inp_pair)
            _sync_device(dev_obj)
    except Exception:
        return False
    return found[0]


def _probe_tf32_causal_execution(
    make_fresh_probe: Callable[[], tuple[Any, Any]],
    ref_fp32_out_cpu: Any,
    *,
    dev_obj: torch.device,
    dev_idx: int,
    seed: int,
    rtol: float,
    atol: float,
) -> tuple[bool, bool | None, str | None]:
    """Causally intervene ONLY on TF32-eligible ATen ops (forcing IEEE FP32) while ambient Python TF32 flags stay enabled; executes two fresh isolated intervened runs sequentially so peak device memory stays at <= 1 model clone + 1 input graph."""
    from torch.utils._python_dispatch import TorchDispatchMode

    tf32_ops: frozenset[str] = policy().tf32_ops
    found = [False]

    class _StrictTF32OpOverride(TorchDispatchMode):
        def __torch_dispatch__(self, func: Callable[..., Any], types: tuple[type, ...], args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
            if not _eligible(func, tf32_ops):
                return func(*args, **(kwargs or {}))
            found[0] = True
            saved_mm = bool(torch.backends.cuda.matmul.allow_tf32)
            saved_cudnn = bool(torch.backends.cudnn.allow_tf32)
            saved_prec = torch.get_float32_matmul_precision() if hasattr(torch, "get_float32_matmul_precision") else None
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                if hasattr(torch, "set_float32_matmul_precision"):
                    torch.set_float32_matmul_precision("highest")
                return func(*args, **(kwargs or {}))
            finally:
                if saved_prec is not None and hasattr(torch, "set_float32_matmul_precision"):
                    torch.set_float32_matmul_precision(saved_prec)
                torch.backends.cuda.matmul.allow_tf32 = saved_mm
                torch.backends.cudnn.allow_tf32 = saved_cudnn

    def _run_once() -> tuple[bool, Any]:
        found[0] = False
        mod_p, inp_p = make_fresh_probe()
        try:
            with _isolated_rng_context(dev_obj, dev_idx, seed=seed):
                with _StrictTF32OpOverride():
                    with torch.no_grad():
                        out_p = _call_model_with_example(mod_p, inp_p)
                _sync_device(dev_obj)
            out_cpu = _to_cpu_detached_tree(out_p)
            del out_p
            return found[0], out_cpu
        finally:
            del inp_p, mod_p

    try:
        found_1, intervened_cpu = _run_once()
        intervened_agg = _aggregate_witnesses(
            _collect_tree_witnesses(ref_fp32_out_cpu, intervened_cpu, path="out", rtol=rtol, atol=atol)
        )
        passed_both = bool(found_1 and intervened_agg["passed"])
        if passed_both:
            found_2, intervened_cpu_2 = _run_once()
            intervened_agg_2 = _aggregate_witnesses(
                _collect_tree_witnesses(ref_fp32_out_cpu, intervened_cpu_2, path="out", rtol=rtol, atol=atol)
            )
            det_match_iv = bool(
                _aggregate_witnesses(_collect_tree_witnesses(intervened_cpu, intervened_cpu_2, path="out", rtol=0.0, atol=0.0))["passed"]
                and _trees_bit_exact_equal(intervened_cpu, intervened_cpu_2, allow_matching_nan=True)
            )
            passed_both = bool(found_2 and intervened_agg_2["passed"] and det_match_iv)
            found_1 = bool(found_1 and found_2)
        return found_1, passed_both, None
    except Exception as exc:
        return found[0], None, f"{type(exc).__name__}: {exc}"
