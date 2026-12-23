"""Restore RNG, precision and device contexts around benchmark invocations."""

from __future__ import annotations

import contextlib
import random
import sys
from typing import Any

import torch


@contextlib.contextmanager
def _disable_all_autocast():
    with contextlib.ExitStack() as stack:
        for dt_t in ("cpu", "cuda", "mps"):
            try:
                stack.enter_context(torch.autocast(device_type=dt_t, enabled=False))
            except Exception:
                pass
        yield


def _is_reduced_fp32_active(dev_obj: torch.device) -> bool:
    """Detect whether ANY backend reduced-precision FP32 control is active (strictly isolates new `fp32_precision` from legacy `allow_tf32`)."""
    if hasattr(torch, "get_float32_matmul_precision"):
        try:
            if torch.get_float32_matmul_precision() != "highest":
                return True
        except Exception:
            return True
    if dev_obj.type == "cuda":
        cm = getattr(torch.backends.cuda, "matmul", None)
        if cm is not None and hasattr(cm, "fp32_precision"):
            try:
                v = str(cm.fp32_precision).lower()
                # Strictly require explicit 'ieee'/'highest'; 'none' defers to backend default (unverified) — NEVER touch legacy allow_tf32!
                if v not in ("ieee", "highest"):
                    return True
            except Exception:
                return True
        elif cm is not None and getattr(cm, "allow_tf32", False) is True:
            return True

        cudnn = getattr(torch.backends, "cudnn", None)
        cudnn_subs = [
            obj
            for obj in (
                cudnn,
                getattr(cudnn, "conv", None),
                getattr(cudnn, "rnn", None),
            )
            if obj is not None and hasattr(obj, "fp32_precision")
        ]
        if cudnn_subs:
            for sub_obj in cudnn_subs:
                try:
                    v = str(sub_obj.fp32_precision).lower()
                    if v not in ("ieee", "highest"):
                        return True
                except Exception:
                    return True
        elif cudnn is not None and getattr(cudnn, "allow_tf32", False) is True:
            return True

    if dev_obj.type == "cpu" and hasattr(torch.backends, "mkldnn"):
        mkldnn = torch.backends.mkldnn
        mk_subs = [
            obj
            for obj in (
                mkldnn,
                getattr(mkldnn, "matmul", None),
                getattr(mkldnn, "conv", None),
                getattr(mkldnn, "rnn", None),
            )
            if obj is not None and hasattr(obj, "fp32_precision")
        ]
        if mk_subs:
            for sub_obj in mk_subs:
                try:
                    v = str(sub_obj.fp32_precision).lower()
                    if v not in ("ieee", "highest"):
                        return True
                except Exception:
                    return True
        elif getattr(mkldnn, "allow_tf32", False) is True:
            return True
    return False


@contextlib.contextmanager
def _strict_fp32_precision(dev_obj: torch.device):
    """Snapshot ALL precision controls BEFORE mutating any, disable reduced-precision FP32, and verify non-silent restore.

    Uses PyTorch's new per-op `fp32_precision` API exclusively whenever available (avoiding PyTorch 2.9+ mixed
    legacy/new API RuntimeErrors and non-XPU `mkldnn.allow_tf32 == None` restore crashes), falling back to legacy
    boolean `allow_tf32` only on older PyTorch builds lacking `fp32_precision`.
    """
    precision_state: dict[str, Any] = {"verified": True, "restore_errors": []}
    targets: list[tuple[Any, str, Any]] = []
    if dev_obj.type == "cuda":
        cm = getattr(torch.backends.cuda, "matmul", None)
        if cm is not None:
            if hasattr(cm, "fp32_precision"):
                targets.append((cm, "fp32_precision", "ieee"))
            elif hasattr(cm, "allow_tf32"):
                targets.append((cm, "allow_tf32", False))
        cudnn = getattr(torch.backends, "cudnn", None)
        if cudnn is not None:
            cudnn_new = [
                obj
                for obj in (
                    cudnn,
                    getattr(cudnn, "conv", None),
                    getattr(cudnn, "rnn", None),
                )
                if obj is not None and hasattr(obj, "fp32_precision")
            ]
            if cudnn_new:
                for obj in cudnn_new:
                    targets.append((obj, "fp32_precision", "ieee"))
            elif hasattr(cudnn, "allow_tf32"):
                targets.append((cudnn, "allow_tf32", False))
    elif dev_obj.type == "cpu" and hasattr(torch.backends, "mkldnn"):
        mkldnn = torch.backends.mkldnn
        mk_new = [
            obj
            for obj in (
                mkldnn,
                getattr(mkldnn, "matmul", None),
                getattr(mkldnn, "conv", None),
                getattr(mkldnn, "rnn", None),
            )
            if obj is not None and hasattr(obj, "fp32_precision")
        ]
        if mk_new:
            for obj in mk_new:
                targets.append((obj, "fp32_precision", "ieee"))
        elif hasattr(mkldnn, "allow_tf32"):
            targets.append((mkldnn, "allow_tf32", False))

    # Step 1: Capture ALL original values in a read-only pass BEFORE mutating ANY aliased attribute
    orig_snapshot: list[tuple[Any, str, Any, Any]] = []
    for obj, attr, new_val in targets:
        if obj is None or not hasattr(obj, attr):
            continue
        try:
            old_val = getattr(obj, attr)
            if attr == "allow_tf32" and not isinstance(old_val, bool):
                # Non-bool sentinel (e.g., mkldnn.allow_tf32 is None on non-XPU builds): not active, cannot restore None.
                continue
            orig_snapshot.append((obj, attr, old_val, new_val))
        except Exception:
            precision_state["verified"] = False

    prev_prec = None
    if hasattr(torch, "get_float32_matmul_precision"):
        try:
            prev_prec = torch.get_float32_matmul_precision()
        except Exception:
            precision_state["verified"] = False
    mutated_attrs: set[tuple[int, str]] = set()
    mutated_prec = False
    try:
        if prev_prec is not None and prev_prec != "highest" and hasattr(torch, "set_float32_matmul_precision"):
            try:
                torch.set_float32_matmul_precision("highest")
                mutated_prec = True
            except Exception:
                precision_state["verified"] = False
        for obj, attr, old_val, new_val in orig_snapshot:
            if old_val != new_val:
                try:
                    setattr(obj, attr, new_val)
                    mutated_attrs.add((id(obj), attr))
                except Exception:
                    precision_state["verified"] = False
        try:
            if _is_reduced_fp32_active(dev_obj):
                precision_state["verified"] = False
        except Exception:
            precision_state["verified"] = False
        with _disable_all_autocast():
            yield precision_state
    finally:
        cur_prec = None
        try:
            # Post-call verification BEFORE restoring: detect if benchmarked code weakened strict FP32 controls inside the context.
            try:
                if _is_reduced_fp32_active(dev_obj):
                    precision_state["verified"] = False
            except Exception:
                precision_state["verified"] = False
            if prev_prec is not None and hasattr(torch, "get_float32_matmul_precision"):
                try:
                    cur_prec = torch.get_float32_matmul_precision()
                    if cur_prec != "highest":
                        precision_state["verified"] = False
                except Exception:
                    precision_state["verified"] = False
            for obj, attr, old_val, new_val in orig_snapshot:
                try:
                    if getattr(obj, attr) != new_val:
                        precision_state["verified"] = False
                except Exception:
                    precision_state["verified"] = False
        finally:
            # Nested finally guarantees unconditional restore EVEN IF post-call verification or getters raise.
            if prev_prec is not None and hasattr(torch, "set_float32_matmul_precision"):
                if mutated_prec or cur_prec != prev_prec:
                    try:
                        torch.set_float32_matmul_precision(prev_prec)
                    except Exception as exc:
                        precision_state["restore_errors"].append(
                            f"restore float32_matmul_precision failed: {exc!r}"
                        )
            for obj, attr, old_val, _ in orig_snapshot:
                needs_restore = (id(obj), attr) in mutated_attrs
                if not needs_restore:
                    try:
                        needs_restore = getattr(obj, attr) != old_val
                    except Exception:
                        needs_restore = True
                if needs_restore:
                    try:
                        setattr(obj, attr, old_val)
                    except Exception as exc:
                        precision_state["restore_errors"].append(f"restore {attr} failed: {exc!r}")


@contextlib.contextmanager
def _isolated_rng_context(
    dev_obj: torch.device,
    dev_idx: int,
    seed: int | None = None,
    tracker: dict[str, Any] | None = None,
):
    """Save/restore CPU, ALL CUDA devices (including lazy `_queued_calls` + `_lazy_seed_tracker`), MPS, Python, & NumPy RNG."""
    py_state = random.getstate()
    cpu_state = torch.default_generator.get_state()
    cuda_avail = bool(torch.cuda.is_available())
    cuda_inited = bool(cuda_avail and torch.cuda.is_initialized())
    cuda_states = [g.get_state() for g in torch.cuda.default_generators] if cuda_inited else []
    cuda_queued_snap = (
        list(getattr(torch.cuda, "_queued_calls", []))
        if (cuda_avail and not cuda_inited and hasattr(torch.cuda, "_queued_calls"))
        else None
    )
    lazy_tracker = getattr(torch.cuda, "_lazy_seed_tracker", None) if (cuda_avail and not cuda_inited) else None
    lazy_tracker_snap: tuple[Any, Any, list[Any]] | None = None
    if lazy_tracker is not None and hasattr(lazy_tracker, "call_order"):
        lazy_tracker_snap = (
            getattr(lazy_tracker, "manual_seed_all_cb", None),
            getattr(lazy_tracker, "manual_seed_cb", None),
            list(getattr(lazy_tracker, "call_order", [])),
        )
    mps_avail = bool(hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    mps_state = None
    if mps_avail:
        if hasattr(torch.mps, "get_rng_state"):
            try:
                mps_state = torch.mps.get_rng_state()
            except Exception:
                mps_state = None
                if tracker is not None:
                    tracker["mps_rng_capture_failed"] = True
        else:
            if tracker is not None:
                tracker["mps_rng_capture_failed"] = True
    np_mod = sys.modules.get("numpy")
    np_state = np_mod.random.get_state() if (np_mod is not None and hasattr(np_mod, "random")) else None
    try:
        if seed is not None:
            random.seed(seed)
            torch.default_generator.manual_seed(seed)
            if dev_obj.type == "cuda":
                if torch.cuda.is_initialized() and 0 <= dev_idx < len(torch.cuda.default_generators):
                    torch.cuda.default_generators[dev_idx].manual_seed(seed)
                elif cuda_avail:
                    torch.cuda.manual_seed_all(seed)
            elif dev_obj.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
                torch.mps.manual_seed(seed)
            if np_mod is not None and hasattr(np_mod, "random"):
                np_mod.random.seed(seed % (2**32))
        yield
    finally:
        try:
            random.setstate(py_state)
        except Exception:
            if tracker is not None:
                tracker["rng_restore_failed"] = True
        try:
            torch.default_generator.set_state(cpu_state)
        except Exception:
            if tracker is not None:
                tracker["rng_restore_failed"] = True
        if cuda_inited:
            for g, st in zip(torch.cuda.default_generators, cuda_states):
                try:
                    g.set_state(st)
                except Exception:
                    if tracker is not None:
                        tracker["cuda_rng_restore_failed"] = True
                        tracker["rng_restore_failed"] = True
        elif not torch.cuda.is_initialized():
            if cuda_queued_snap is not None:
                try:
                    torch.cuda._queued_calls[:] = cuda_queued_snap
                except Exception:
                    if tracker is not None:
                        tracker["cuda_rng_restore_failed"] = True
                        tracker["rng_restore_failed"] = True
            if lazy_tracker is not None and lazy_tracker_snap is not None:
                try:
                    lazy_tracker.manual_seed_all_cb = lazy_tracker_snap[0]
                    lazy_tracker.manual_seed_cb = lazy_tracker_snap[1]
                    lazy_tracker.call_order = list(lazy_tracker_snap[2])
                except Exception:
                    if tracker is not None:
                        tracker["cuda_rng_restore_failed"] = True
                        tracker["rng_restore_failed"] = True
        else:
            # Crossed lazy CUDA initialization boundary inside context (`not cuda_inited -> is_initialized()`): flag explicitly.
            if tracker is not None:
                tracker["cuda_lazy_init_crossed"] = True
        if mps_avail:
            if mps_state is not None:
                if hasattr(torch, "mps") and hasattr(torch.mps, "set_rng_state"):
                    try:
                        torch.mps.set_rng_state(mps_state)
                    except Exception:
                        if tracker is not None:
                            tracker["mps_rng_restore_failed"] = True
                            tracker["rng_restore_failed"] = True
                else:
                    if tracker is not None:
                        tracker["mps_rng_restore_failed"] = True
                        tracker["rng_restore_failed"] = True
            else:
                if tracker is not None:
                    tracker["mps_rng_capture_failed"] = True
        if np_state is not None and np_mod is not None:
            try:
                np_mod.random.set_state(np_state)
            except Exception:
                if tracker is not None:
                    tracker["rng_restore_failed"] = True


@contextlib.contextmanager
def _saved_torch_global_defaults():
    """Save and restore process-global PyTorch default dtype/device without triggering lazy CUDA init."""
    old_dtype = torch.get_default_dtype()
    has_def_dev = hasattr(torch, "get_default_device") and hasattr(torch, "set_default_device")
    old_dev = torch.get_default_device() if has_def_dev else None
    try:
        yield
    finally:
        if torch.get_default_dtype() != old_dtype:
            torch.set_default_dtype(old_dtype)
        if has_def_dev and old_dev is not None and torch.get_default_device() != old_dev:
            torch.set_default_device(old_dev)


@contextlib.contextmanager
def _device_context(dev_obj: torch.device, dev_idx: int):
    if dev_obj.type == "cuda":
        with torch.cuda.device(dev_idx):
            yield
    else:
        yield


def _is_fp32_unsupported_error(exc: Exception) -> bool:
    """Narrowly recognize genuine FP32-kernel-missing errors; NEVER swallow OOM, TypeError, or indexing bugs."""
    if hasattr(torch, "OutOfMemoryError") and isinstance(exc, torch.OutOfMemoryError):
        return False
    msg = str(exc).lower()
    if any(
        tok in msg for tok in ("out of memory", "oom", "cuda error", "device-side assert", "long", "int64", "int32")
    ):
        return False
    if isinstance(exc, (NotImplementedError, RuntimeError)):
        return any(
            tok in msg
            for tok in (
                "not implemented for 'float'",
                "not implemented for float32",
                "only supports fp16",
                "only supports bf16",
                "only supports half",
                "only supports bfloat16",
                "fp32 is not supported",
                "float32 is not supported",
            )
        )
    return False
