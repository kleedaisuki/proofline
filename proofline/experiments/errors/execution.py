"""Reproducible, isolated invocations and controlled repeated-call evidence."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import sys
import types
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn

from proofline.experiments.errors.capture import (
    _call_model_with_example,
    _run_hooked_capture,
    _sync_device,
)
from proofline.experiments.errors.equality import (
    _trees_bit_exact_equal,
)
from proofline.experiments.errors.inspection import (
    _is_module_target,
    _iter_slot_values,
    _safe_dc_field,
    _type_is_any,
)
from proofline.experiments.errors.snapshot import (
    _OpaqueDetachedSnapshot,
    _to_cpu_detached_tree,
)
from proofline.experiments.errors.trees import (
    _aggregate_witnesses,
    _collect_tree_witnesses,
)
from proofline.experiments.measurement.inputs import _materialize_seeded_graph
from proofline.experiments.measurement.inspection import (
    _static_dict_items,
    _static_seq_iter,
)
from proofline.experiments.measurement.runtime import (
    _isolated_rng_context,
    _strict_fp32_precision,
)


def _tree_contains_opaque_snapshot(val_o: Any) -> bool:
    seen_o: set[int] = set()
    q_o: list[Any] = [val_o]
    np_o = sys.modules.get("numpy")
    while q_o:
        cur_o = q_o.pop()
        if isinstance(cur_o, _OpaqueDetachedSnapshot):
            return True
        oid_o = id(cur_o)
        if oid_o in seen_o:
            continue
        if (
            cur_o is None
            or _type_is_any(cur_o, (bool, int, float, complex, str, bytes))
            or torch.is_tensor(cur_o)
            or isinstance(cur_o, (types.ModuleType, type, types.FunctionType, types.BuiltinFunctionType))
        ):
            continue
        seen_o.add(oid_o)
        if np_o is not None and isinstance(cur_o, np_o.ndarray):
            if cur_o.dtype.hasobject:
                q_o.extend(cur_o.flat)
            continue
        if np_o is not None and isinstance(cur_o, np_o.void):
            if cur_o.dtype.names and cur_o.dtype.hasobject:
                for fn_o in cur_o.dtype.names:
                    q_o.append(cur_o[fn_o])
            continue
        if isinstance(cur_o, (tuple, list, set, frozenset, collections.deque)):
            q_o.extend(_static_seq_iter(cur_o))
            if _type_is_any(cur_o, (tuple, list, set, frozenset, collections.deque)):
                continue
        elif isinstance(cur_o, dict):
            for dk_o, dv_o in _static_dict_items(cur_o):
                q_o.append(dk_o)
                q_o.append(dv_o)
            if _type_is_any(cur_o, (dict, collections.defaultdict, collections.OrderedDict)):
                continue
        if dataclasses.is_dataclass(cur_o) and not isinstance(cur_o, type):
            _m_o = object()
            for f_o in dataclasses.fields(type(cur_o)):
                fv_o = _safe_dc_field(cur_o, f_o.name, _m_o)
                if fv_o is not _m_o:
                    q_o.append(fv_o)
        try:
            od_o = object.__getattribute__(cur_o, "__dict__")
        except AttributeError:
            od_o = None
        if isinstance(od_o, dict):
            q_o.extend(v_o for _, v_o in _static_dict_items(od_o))
        q_o.extend(v for _, v in _iter_slot_values(cur_o))
    return False


Target = nn.Module | Callable[..., Any]
Row = dict[str, Any]


@dataclass(frozen=True, slots=True)
class Trial:
    output: Any
    repeat: Any
    determinism_check: Row
    deterministic: bool | None
    stateful: bool
    opaque: bool
    isolation: str
    is_module: bool


@dataclass(frozen=True, slots=True)
class Replay:
    """One seed and input specification across all precision and hook interventions."""

    device: torch.device
    device_index: int
    seed: int
    inputs: tuple[Any, Any]
    eval_mode: bool
    allow_shared: bool
    clone: Callable[..., tuple[Target, str]]

    def prepare(self, target: Target, dtype: torch.dtype) -> tuple[Target, str]:
        return self.clone(
            target, self.device, dtype, eval_mode=self.eval_mode, allow_unisolated_callable=self.allow_shared
        )

    def prepare_module(self, target: Target, dtype: torch.dtype) -> nn.Module:
        """Hook probes require the same module contract observed by the control trial."""
        model: Target
        model, _ = self.prepare(target, dtype)
        if not _is_module_target(model):
            raise TypeError("hook replay requires a torch.nn.Module clone")
        return model

    def fresh_inputs(self, dtype: torch.dtype) -> tuple[Any, Any]:
        generator: torch.Generator = torch.Generator(device="cpu").manual_seed(self.seed)
        return _materialize_seeded_graph(self.inputs, self.device, dtype, generator)

    def evaluate(self, model: Target, dtype: torch.dtype, strict: bool) -> Any:
        with _isolated_rng_context(self.device, self.device_index, seed=self.seed):
            inputs: tuple[Any, Any] = self.fresh_inputs(dtype)
            with _strict_fp32_precision(self.device) if strict else contextlib.nullcontext():
                with torch.no_grad():
                    output: Any = _to_cpu_detached_tree(_call_model_with_example(model, inputs))
                _sync_device(self.device)
                return output

    def capture(
        self, target: Target, dtype: torch.dtype, trial: Trial, *, strict: bool, limit: int
    ) -> tuple[list[Row], Row]:
        if not trial.is_module:
            return [], {
                "total_modules": 0,
                "total_child_modules": 0,
                "hooked_modules": 0,
                "hooked_child_modules": 0,
                "omitted_child_modules": 0,
                "truncated": False,
            }
        model: nn.Module = self.prepare_module(target, dtype)
        with _isolated_rng_context(self.device, self.device_index, seed=self.seed):
            inputs: tuple[Any, Any] = self.fresh_inputs(dtype)
            with _strict_fp32_precision(self.device) if strict else contextlib.nullcontext():
                rows: list[Row]
                meta: Row
                _, rows, meta = _run_hooked_capture(model, inputs, dev_obj=self.device, max_modules=limit)
                return rows, meta

    def measure(self, target: Target, dtype: torch.dtype, *, strict: bool) -> Trial:
        # Keep the first device clone alive only until its output is on the CPU.
        first: Target
        first, _ = self.prepare(target, dtype)
        out2_cpu: Any = self.evaluate(first, dtype, strict)
        del first
        model: Target
        isolation: str
        model, isolation = self.prepare(target, dtype)
        out1_cpu: Any = self.evaluate(model, dtype, strict)
        det_ws_local = _collect_tree_witnesses(out1_cpu, out2_cpu, path="out", rtol=0.0, atol=0.0)
        det_agg_local = _aggregate_witnesses(det_ws_local)
        has_opaque_local = _tree_contains_opaque_snapshot(out1_cpu) or _tree_contains_opaque_snapshot(
            out2_cpu
        )
        if has_opaque_local:
            non_opaque_failed = any(
                (not bool(w.get("passed")))
                and not str(w.get("ref_value") or "").startswith("<uncopyable:")
                and not str(w.get("cand_value") or "").startswith("<uncopyable:")
                for w in det_ws_local
            )
            is_det: bool | None = False if non_opaque_failed else None
        else:
            is_det = bool(
                det_agg_local["passed"]
                and _trees_bit_exact_equal(out1_cpu, out2_cpu, allow_matching_nan=True)
            )
        is_stateful = False
        out_rep_cpu: Any = None
        if is_det is True:
            out_rep_cpu = self.evaluate(model, dtype, strict)
            same_agg_local = _aggregate_witnesses(
                _collect_tree_witnesses(out1_cpu, out_rep_cpu, path="out", rtol=0.0, atol=0.0)
            )
            if _tree_contains_opaque_snapshot(out_rep_cpu):
                has_opaque_local = True
                is_stateful = False
            else:
                is_stateful = not bool(
                    same_agg_local["passed"]
                    and _trees_bit_exact_equal(out1_cpu, out_rep_cpu, allow_matching_nan=True)
                )
        return Trial(
            output=out1_cpu,
            repeat=out_rep_cpu,
            determinism_check=det_agg_local,
            deterministic=is_det,
            stateful=is_stateful,
            opaque=has_opaque_local,
            isolation=isolation,
            is_module=_is_module_target(model),
        )


@dataclass(frozen=True, slots=True)
class Comparison:
    leaves: list[Row]
    summary: Row
    repeat: Row | None

    @property
    def repeat_passed(self) -> bool:
        return self.repeat is None or bool(self.repeat["passed"])

    @classmethod
    def between(cls, lhs: Trial, rhs: Trial, rtol: float, atol: float) -> Comparison:
        leaves: list[Row] = _collect_tree_witnesses(lhs.output, rhs.output, path="out", rtol=rtol, atol=atol)
        repeat: Row | None = None
        if lhs.deterministic and rhs.deterministic:
            repeat = _aggregate_witnesses(
                _collect_tree_witnesses(lhs.repeat, rhs.repeat, path="out", rtol=rtol, atol=atol)
            )
        return cls(leaves, _aggregate_witnesses(leaves), repeat)


@dataclass(frozen=True, slots=True)
class Evidence:
    reference: Trial
    baseline: Trial
    candidate: Trial
    promoted: Trial
    vs_reference: Comparison
    vs_baseline: Comparison
    vs_promoted: Comparison

    @property
    def opaque(self) -> bool:
        return self.reference.opaque or self.baseline.opaque or self.candidate.opaque or self.promoted.opaque

    @property
    def baseline_stateful(self) -> bool:
        return self.reference.stateful or self.baseline.stateful

    @property
    def candidate_stateful(self) -> bool:
        return self.candidate.stateful or self.promoted.stateful

    @property
    def comparisons(self) -> tuple[Comparison, ...]:
        return self.vs_reference, self.vs_baseline, self.vs_promoted

    @property
    def repeat_consistent(self) -> bool:
        if self.candidate_stateful != self.baseline_stateful:
            return False
        # A stateless repeat of a failing first call is not a new divergence.
        return not self.candidate_stateful or all(
            not result.summary["passed"] or result.repeat_passed for result in self.comparisons
        )

    @property
    def nonfinite(self) -> bool:
        for comparison in self.comparisons:
            records: tuple[Row | None, ...] = (comparison.summary,)
            if self.candidate_stateful or self.baseline_stateful:
                records += (comparison.repeat,)
            for record in records:
                if record and any(
                    record.get(k) for k in ("nan_count", "inf_count", "ref_nan_count", "ref_inf_count")
                ):
                    return True
        return False
