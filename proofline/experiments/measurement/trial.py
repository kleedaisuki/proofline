"""Execution contract and isolated inputs for one interleaved trial."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn

from proofline._utils import sanitize_json as _sanitize_json
from proofline.evidence.recurrent_and_gap import _check_cuda_idle_gate
from proofline.experiments.measurement.contracts import (
    _CUDA_IDLE_OK_RE,
    _CUDA_IDLE_SKIPPED_RE,
    _VALID_BACKEND_RE,
)
from proofline.experiments.measurement.inputs import (
    _materialize_seeded_graph,
)
from proofline.experiments.measurement.isolate import (
    _collect_live_tensor_identities,
)
from proofline.experiments.measurement.reachability import (
    _collect_all_reachable_ndarrays,
    _collect_all_reachable_tensors,
)
from proofline.experiments.measurement.snapshots import (
    _snapshot_input_state,
)
from proofline.experiments.measurement.storage import (
    _contains_tensor,
    _has_overlapping_distinct_storages,
)
from proofline.experiments.measurement.type_inspection import (
    _collect_orig_mutable_ids,
)
from proofline.experiments.policy import MeasurementPolicy
from proofline.graph.meter import materialize_meta_inputs

Target = nn.Module | Callable[..., Any]
_REFUSED_ISO = ("UNISOLATED_REFUSED_MUTATION", "UNISOLATED_CAST_ALIAS_BROKEN", "UNISOLATED_CLONE_TOPOLOGY_BROKEN")


@dataclass(frozen=True, slots=True)
class Device:
    target: torch.device
    index: int
    idle_status: str
    idle_message: str
    idle_index: int | None
    idle_limits: tuple[int, int]

    def synchronize(self) -> None:
        if self.target.type == "cuda":
            torch.cuda.synchronize(self.index)
        elif self.target.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    def drain_others_us(self) -> float:
        """Heuristic per-device drain check on any non-target CUDA device (including when running CPU/MPS benchmarks!)."""
        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return 0.0
        n_dev = torch.cuda.device_count()
        max_drain = 0.0
        for other_i in range(n_dev):
            if self.target.type == "cuda" and other_i == self.index:
                continue
            t0_o = time.perf_counter_ns()
            torch.cuda.synchronize(other_i)
            d_us = (time.perf_counter_ns() - t0_o) / 1e3
            if d_us > max_drain:
                max_drain = d_us
        return max_drain


def resolve_device(backend: str | None, allow_shared_b: bool) -> Device | dict[str, Any]:
    if backend is not None:
        if not isinstance(backend, str) or not backend.strip():
            raise ValueError(f"backend must be 'cuda', 'cuda:<idx>', 'cpu', 'mps', or None, got {backend!r}")
        b_norm = backend.strip().lower()
        if not _VALID_BACKEND_RE.match(b_norm):
            raise ValueError(
                f"unsupported or invalid benchmark backend {backend!r} (allowed: cpu, cpu:0, mps, mps:0, cuda, cuda:<idx>)"
            )
        dev_obj = torch.device(b_norm)
    else:
        dev_str = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
        )
        dev_obj = torch.device(dev_str)

    if dev_obj.type == "cuda":
        if not torch.cuda.is_available():
            return _sanitize_json(
                {
                    "ok": False,
                    "reason": "CUDA backend requested, but torch.cuda.is_available() is False.",
                    "evidence_tier": "UNAVAILABLE",
                    "gate_passed": False,
                }
            )
        dev_idx = int(dev_obj.index) if dev_obj.index is not None else int(torch.cuda.current_device())
        if dev_idx < 0 or dev_idx >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {dev_idx} out of range (device_count={torch.cuda.device_count()})")
        dev_obj = torch.device(f"cuda:{dev_idx}")
    elif dev_obj.type == "mps":
        dev_idx = 0
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            return _sanitize_json(
                {
                    "ok": False,
                    "reason": "MPS backend requested, but torch.backends.mps.is_available() is False.",
                    "evidence_tier": "UNAVAILABLE",
                    "gate_passed": False,
                }
            )
    else:
        dev_idx = 0
        dev_obj = torch.device("cpu")

    from proofline.evidence.policy import idle_limits

    idle_thresholds: tuple[int, int] = idle_limits()
    idle_msg = "skipped (non-CUDA backend)"
    idle_gate_status = "skipped_non_cuda"
    idle_gate_device_index: int | None = None
    if dev_obj.type == "cuda":
        idle_gate_device_index = dev_idx
        if not allow_shared_b:
            ok_idle, idle_msg = _check_cuda_idle_gate(dev_idx)
            if not ok_idle:
                return _sanitize_json(
                    {
                        "ok": False,
                        "reason": idle_msg,
                        "evidence_tier": "UNAVAILABLE",
                        "gate_passed": False,
                    }
                )
            if _CUDA_IDLE_OK_RE.fullmatch(idle_msg):
                idle_gate_status = "idle_ok"
            elif _CUDA_IDLE_SKIPPED_RE.fullmatch(idle_msg):
                idle_gate_status = "nvidia_smi_skipped"
            else:
                idle_gate_status = "unknown"
        else:
            idle_msg = "bypassed (--allow-shared-gpu)"
            idle_gate_status = "bypassed_allow_shared_gpu"

    return Device(dev_obj, dev_idx, idle_gate_status, idle_msg, idle_gate_device_index, idle_thresholds)


@dataclass(frozen=True, slots=True)
class Trial:
    baseline: Target
    candidate: Target
    example_input: Any
    identity: dict[str, Any]
    device: Device
    dtype: Any
    dtype_key: str
    torch_dtype: torch.dtype
    eval_mode: bool
    rtol: float
    atol: float
    check_parity: bool
    allow_shared: bool
    allow_unisolated: bool
    flush_l2: bool
    flush_l2_mb: float | None
    seed: int
    warmup: int
    iters: int
    label_baseline: str
    label_candidate: str
    regression_limit: float | None
    policy: MeasurementPolicy
    rng_tracker: dict[str, bool] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Template:
    original: tuple[Any, Any]
    args: Any
    kwargs: Any
    snapshot: dict[str, Any]


def prepare_inputs(trial: Trial) -> Template | dict[str, Any]:
    # Preserve original tensor layouts/views/aliases (including meta tensors) when example_input contains tensors
    if isinstance(trial.example_input, tuple) and _contains_tensor(trial.example_input):
        raw_in_pair: tuple[Any, Any] = (trial.example_input, {})
    elif isinstance(trial.example_input, dict) and _contains_tensor(trial.example_input):
        raw_in_pair = ((), trial.example_input)
    elif torch.is_tensor(trial.example_input):
        raw_in_pair = ((trial.example_input,), {})
    else:
        pos_meta, kw_meta = materialize_meta_inputs(trial.example_input, trial.torch_dtype)
        raw_in_pair = (pos_meta, kw_meta)

    # Refuse cross-boundary module <-> example_input tensor, storage, NumPy buffer, overlapping physical memory range, OR shared mutable non-tensor object aliasing BEFORE cloning
    in_tensors_raw = _collect_all_reachable_tensors(raw_in_pair)
    in_ndarrays_raw = _collect_all_reachable_ndarrays((raw_in_pair, trial.example_input))
    in_t_ids, in_st_ptrs = _collect_live_tensor_identities(raw_in_pair)
    in_mut_ids: set[int] = set()
    _collect_orig_mutable_ids(trial.example_input, in_mut_ids)
    if in_t_ids or in_st_ptrs or in_tensors_raw or in_ndarrays_raw or in_mut_ids:
        for side_lbl, mod_obj in (("baseline", trial.baseline), ("candidate", trial.candidate)):
            m_t_ids, m_st_ptrs = _collect_live_tensor_identities(mod_obj)
            m_tensors_raw = _collect_all_reachable_tensors(mod_obj)
            m_ndarrays_raw = _collect_all_reachable_ndarrays(mod_obj)
            m_mut_ids: set[int] = set()
            _collect_orig_mutable_ids(mod_obj, m_mut_ids)
            if (
                (not in_t_ids.isdisjoint(m_t_ids))
                or (not in_st_ptrs.isdisjoint(m_st_ptrs))
                or (not in_mut_ids.isdisjoint(m_mut_ids))
                or _has_overlapping_distinct_storages(
                    in_tensors_raw,
                    m_tensors_raw,
                    ndarrays_a=in_ndarrays_raw,
                    ndarrays_b=m_ndarrays_raw,
                )
            ):
                return _sanitize_json(
                    {
                        "ok": False,
                        "reason": (
                            f"Refused execution: {side_lbl} shares tensor, storage alias, mutable object, or overlapping memory range with example_input "
                            "(cross-boundary module/input aliasing cannot be preserved under isolated cloning)."
                        ),
                        "target_isolation": "UNISOLATED_CALLABLE",
                        "evidence_tier": "UNAVAILABLE",
                        "gate_passed": False,
                    }
                )

    gen_in = torch.Generator(device="cpu").manual_seed(trial.seed)
    pos_template, kw_template = _materialize_seeded_graph(
        raw_in_pair, trial.device.target, trial.torch_dtype, gen_in
    )
    snap_template = _snapshot_input_state((pos_template, kw_template))

    return Template(raw_in_pair, pos_template, kw_template, snap_template)
