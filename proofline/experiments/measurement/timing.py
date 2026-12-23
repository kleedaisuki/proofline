"""Own timed targets and retention buffers only while collecting a trial."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn

from proofline._utils import sanitize_json as _sanitize_json
from proofline.experiments.measurement.continuity import (
    _collect_before_identity_maps,
    _post_call_input_continuity_bundle,
)
from proofline.experiments.measurement.freeze import (
    _capture_input_origin_map,
    _freeze_to_cpu,
)
from proofline.experiments.measurement.history import (
    _compute_history_budget_bytes,
    _estimate_strong_history_entry_bytes,
    _extract_orig_snaps_for_history,
    _finalize_history_audit_entry,
    _history_entry_mutated,
    _history_entry_status,
)
from proofline.experiments.measurement.inputs import (
    _clone_graph,
)
from proofline.experiments.measurement.isolate import (
    _prepare_isolated_target,
)
from proofline.experiments.measurement.mutation import (
    _input_mutated,
    _tensor_snapshot_mutated,
)
from proofline.experiments.measurement.parity import (
    _compare_output_trees,
)
from proofline.experiments.measurement.precision import (
    _all_float_leaves_are_fp32,
    _all_float_leaves_are_fp64,
    _collect_tensor_devices,
)
from proofline.experiments.measurement.runtime import (
    _disable_all_autocast,
    _isolated_rng_context,
)
from proofline.experiments.measurement.snapshots import (
    _snapshot_input_state,
)
from proofline.experiments.measurement.storage import (
    _CloneMemo,
    _device_matches_target,
)
from proofline.experiments.policy import history_budget_bytes

from .effects import _trees_zero_signbits_match, compare_effects
from .probe import Probe
from .trial import _REFUSED_ISO, Template, Trial


@dataclass(slots=True)
class Samples:
    """Evidence retained after clones and device memory have been released."""

    target_isolation: str
    dev_name: str
    use_compact_history: bool
    base_samples: list[float] = field(default_factory=list)
    cand_samples: list[float] = field(default_factory=list)
    timing_parity_checks: list[tuple[int, dict[str, Any]]] = field(default_factory=list)
    ab_count: int = 0
    ba_count: int = 0
    l2_bytes_hw: int | None = None
    l2_flush_bytes: int = 0
    l2_note: str = "disabled"
    side_stream_escape_hits: int = 0
    side_stream_severe_hits: int = 0
    cross_device_audit_complete: bool = True
    post_warmup_mutation_detected: bool = False
    timing_phase_mutation_detected: bool = False
    delayed_mutation_detected: bool = False
    history_used_strong: bool = False
    history_used_compact: bool = False
    history_audit_complete: bool = False
    post_warmup_ok: bool = False
    repeated_precision_downcast: bool = False


@dataclass(slots=True)
class Collector:
    """One collector owns both sides so every block shares seed and order policy."""

    trial: Trial
    template: Template
    probe: Probe
    result: Samples = field(init=False)
    history_budget_state: dict[str, Any] = field(init=False)
    base_run: Callable[..., Any] = field(init=False)
    cand_run: Callable[..., Any] = field(init=False)
    l2_buf: torch.Tensor | None = field(init=False)
    always_restore_b: bool = field(init=False)
    always_restore_c: bool = field(init=False)
    retained_b_history: list[dict[str, Any]] = field(init=False)
    retained_c_history: list[dict[str, Any]] = field(init=False)
    pos_b_time: Any = field(init=False)
    kw_b_time: Any = field(init=False)
    snap_b_time: Any = field(init=False)
    pos_c_time: Any = field(init=False)
    kw_c_time: Any = field(init=False)
    snap_c_time: Any = field(init=False)

    def collect(self) -> Samples | dict[str, Any]:
        template_strong_call_bytes = _estimate_strong_history_entry_bytes(
            (self.template.args, self.template.kwargs)
        )
        projected_hist_calls = 2 * (self.trial.warmup + (1 if self.trial.check_parity else 0) + self.trial.iters)
        compact: bool = (
            template_strong_call_bytes * max(1, projected_hist_calls) > history_budget_bytes()
        )
        self.history_budget_state = {
            "strong_bytes": 0,
            "compact_meta_bytes": 0,
            "inc_initialized": True,
            "inc_st_bytes": {},
            "inc_st_sum": 0,
            "inc_seen_non_t": set(),
            "inc_non_t_sum": 0,
            "inc_pinned_t_seen": set(),
            "retained_refs": [],
            "retained_snaps": [],
            "pinned_storages": {},
            "compact_locked": compact,
        }

        # Timed clones must be fresh even for a stateful preflight probe.
        self.base_run, iso_bt = _prepare_isolated_target(
            self.trial.baseline,
            self.trial.device.target,
            self.trial.torch_dtype,
            self.trial.eval_mode,
            allow_unisolated_module=self.trial.allow_unisolated,
        )
        self.cand_run, iso_ct = _prepare_isolated_target(
            self.trial.candidate,
            self.trial.device.target,
            self.trial.torch_dtype,
            self.trial.eval_mode,
            allow_unisolated_module=self.trial.allow_unisolated,
        )
        if iso_bt in _REFUSED_ISO or iso_ct in _REFUSED_ISO:
            return _sanitize_json(
                {
                    "ok": False,
                    "reason": f"Refused timing execution to prevent mutating original nn.Module or altering topology (baseline={iso_bt}, candidate={iso_ct}).",
                    "target_isolation": "UNISOLATED_CALLABLE",
                    "evidence_tier": "UNAVAILABLE",
                    "gate_passed": False,
                }
            )
        self.probe.isolation.extend([iso_bt, iso_ct])
        isolation: str = (
            "ISOLATED_CLONE" if all(x == "ISOLATED_CLONE" for x in self.probe.isolation) else "UNISOLATED_CALLABLE"
        )
        self.result = Samples(isolation, str(self.trial.device.target), compact)
        self._prepare_l2()
        # Always restore fresh clones when mutation detected OR when parity was skipped (protects against hidden mutation)
        self.always_restore_b = bool(self.probe.base_mutates or not self.trial.check_parity)
        self.always_restore_c = bool(self.probe.cand_mutates or not self.trial.check_parity)
        self.retained_b_history = []
        self.retained_c_history = []

        with torch.no_grad(), _disable_all_autocast():
            self._warm_up()
            self._check_warmup()
            self._measure_blocks()
            self._audit_history()
        return self.result

    def _prepare_l2(self) -> None:
        # L2 Perturbation Buffer Setup (VRAM-checked; skip cleanly if mem_get_info fails!)
        self.l2_buf = None
        if self.trial.device.target.type == "cuda":
            props = torch.cuda.get_device_properties(self.trial.device.index)
            self.result.dev_name = str(props.name)
            self.result.l2_bytes_hw = int(getattr(props, "L2_cache_size", 0) or 0) or None
            if self.trial.flush_l2:
                req_b: int = self.trial.policy.desired_cache_bytes(self.result.l2_bytes_hw, self.trial.flush_l2_mb)
                try:
                    free_b, _tot_b = torch.cuda.mem_get_info(self.trial.device.index)
                    safe_cap = max(0, int(free_b * self.trial.policy.free_memory_fraction))
                    alloc_b = min(req_b, safe_cap)
                except Exception as exc:
                    alloc_b = 0
                    self.result.l2_note = f"skipped_mem_query_failed({repr(exc)[:80]})"
                n_elems = alloc_b // 4
                if n_elems > 0:
                    try:
                        self.l2_buf = torch.empty(n_elems, dtype=torch.int32, device=self.trial.device.target)
                        self.result.l2_flush_bytes = int(self.l2_buf.numel() * 4)
                        self.result.l2_note = "cache_perturbation_attempted_via_zero_write"
                    except Exception as exc:
                        self.l2_buf = None
                        self.result.l2_flush_bytes = 0
                        self.result.l2_note = f"allocation_failed({repr(exc)[:100]})"
                elif self.result.l2_note == "disabled":
                    self.result.l2_note = "skipped_insufficient_free_vram"

    def _get_call_inputs(self, is_cand: bool) -> tuple[Any, Any, bool]:
        if is_cand:
            if self.always_restore_c:
                p_f, k_f = _clone_graph((self.template.args, self.template.kwargs))
                return p_f, k_f, True
            return self.pos_c_time, self.kw_c_time, False
        if self.always_restore_b:
            p_f, k_f = _clone_graph((self.template.args, self.template.kwargs))
            return p_f, k_f, True
        return self.pos_b_time, self.kw_b_time, False

    def _choose_entry_compact(self, after_pair: tuple[Any, Any], before_snap: dict[str, Any] | None = None) -> bool:

        if self.result.use_compact_history or self.history_budget_state.get("compact_locked", False):
            self.result.history_used_compact = True
            return True
        extra_orig_t: list[torch.Tensor] = []
        extra_orig_m: list[Any] = []
        if before_snap is not None:
            _, _, o_t_map, o_m_map = _collect_before_identity_maps(before_snap)
            extra_orig_t = [ot for _, ot in o_t_map.values()]
            extra_orig_m = [om for _, om in o_m_map.values()]
        need_b = _estimate_strong_history_entry_bytes(
            after_pair, extra_orig_tensors=extra_orig_t, extra_orig_mutables=extra_orig_m
        )
        if _compute_history_budget_bytes(self.history_budget_state) + need_b > history_budget_bytes():
            self.history_budget_state["compact_locked"] = True
            self.result.history_used_compact = True
            return True
        self.result.history_used_strong = True
        return False

    def _time_once(
        self,
        fn: Any,
        is_cand: bool,
        iter_seed: int,
        capture_output: bool = False,
        check_input_side_effect: bool = False,
    ) -> tuple[float, Any, dict[str, Any] | None]:

        p_in, k_in, used_fresh = self._get_call_inputs(is_cand)
        # Pre-call input snapshot runs STRICTLY OUTSIDE timing events/timers (zero latency bias.)
        in_snap_before = _snapshot_input_state((p_in, k_in)) if check_input_side_effect else None
        in_orig_t = _capture_input_origin_map((p_in, k_in)) if capture_output else None
        if self.trial.device.target.type == "cuda":
            stream = torch.cuda.current_stream(self.trial.device.index)
            if self.l2_buf is not None:
                self.l2_buf.zero_()
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            with _isolated_rng_context(
                self.trial.device.target, self.trial.device.index, seed=iter_seed, tracker=self.trial.rng_tracker
            ):
                ev_s.record(stream)
                out_t = fn(*p_in, **k_in)
                ev_e.record(stream)
                ev_e.synchronize()
                # Immediately measure heuristic residual device drain BEFORE elapsed_time/Python overhead.
                t_drain_0 = time.perf_counter_ns()
                torch.cuda.synchronize(self.trial.device.index)
                t_drain_us = (time.perf_counter_ns() - t_drain_0) / 1e3
                t_ev_us = float(ev_s.elapsed_time(ev_e)) * 1e3
                try:
                    other_drain_us = self.trial.device.drain_others_us()
                except Exception:
                    other_drain_us = 0.0
                    self.result.cross_device_audit_complete = False
                if other_drain_us > self.trial.policy.foreign_device_drain_us:
                    self.probe.escaped = True
            # Always audit CUDA output devices even when check_parity=False (parity with CPU/MPS.)
            out_d = _collect_tensor_devices(out_t)
            if any(not _device_matches_target(d, self.trial.device.target) for d in out_d):
                self.probe.escaped = True
            mut_now = (
                _input_mutated(in_snap_before, (p_in, k_in))
                if (check_input_side_effect and in_snap_before is not None)
                else False
            )
            post_orig_t = _capture_input_origin_map((p_in, k_in)) if (capture_output and mut_now) else None
            frozen_out = (
                _freeze_to_cpu(out_t, _in_origins=in_orig_t, _post_in_origins=post_orig_t)
                if capture_output
                else None
            )
            del out_t
            in_ev: dict[str, Any] | None = None
            if check_input_side_effect and in_snap_before is not None:
                after_pair = (p_in, k_in)
                del p_in, k_in
                cont_sig_now = None
                frozen_in_now = None
                if mut_now:
                    cont_sig_now, frozen_in_now = _post_call_input_continuity_bundle(
                        in_snap_before, after_pair, self.trial.dtype_key
                    )
                hist_entry = None
                if used_fresh:
                    c_mode = self._choose_entry_compact(after_pair, in_snap_before)
                    e_dc_m: dict[int, Any] | None = None if c_mode else {}
                    e_tc_m: _CloneMemo | None = None if c_mode else {}
                    orig_sn, seen_oids, orig_m_sn, orig_t_list = _extract_orig_snaps_for_history(
                        in_snap_before,
                        compact=c_mode,
                        budget_state=self.history_budget_state,
                        _dc_memo=e_dc_m,
                        _tensor_clone_memo=e_tc_m,
                    )
                    del in_snap_before
                    after_box_t = [after_pair]
                    del after_pair
                    hist_entry = _finalize_history_audit_entry(
                        orig_sn,
                        seen_oids,
                        after_box_t,
                        compact=c_mode,
                        budget_state=self.history_budget_state,
                        orig_mut_snaps=orig_m_sn,
                        orig_t_objs=orig_t_list,
                        _dc_memo=e_dc_m,
                        _tensor_clone_memo=e_tc_m,
                    )
                    del orig_sn, orig_m_sn, orig_t_list, after_box_t, e_dc_m, e_tc_m
                else:
                    del in_snap_before, after_pair
                in_ev = {
                    "mutated": mut_now,
                    "continuity_sig": cont_sig_now,
                    "frozen_in": frozen_in_now,
                    "hist_entry": hist_entry,
                }
            else:
                del in_snap_before, p_in, k_in
            hit, severe = self.trial.policy.classify_drain(t_ev_us, t_drain_us)
            if hit:
                self.result.side_stream_escape_hits += 1
                if severe:
                    self.result.side_stream_severe_hits += 1
                return t_ev_us + t_drain_us, frozen_out, in_ev
            return t_ev_us, frozen_out, in_ev
        self.trial.device.synchronize()
        cuda_inited_before = bool(torch.cuda.is_available() and torch.cuda.is_initialized())
        cpu_cuda_probes: list[tuple[int, int, int, int]] = []
        if cuda_inited_before and self.trial.device.target.type == "cpu":
            try:
                for c_i in range(torch.cuda.device_count()):
                    m_stats_c = torch.cuda.memory_stats(c_i)
                    cpu_cuda_probes.append(
                        (
                            c_i,
                            int(m_stats_c.get("allocation.all.allocated", 0)),
                            int(torch.cuda.memory_allocated(c_i)),
                            int(torch.cuda.memory_reserved(c_i)),
                        )
                    )
            except Exception:
                self.result.cross_device_audit_complete = False
                cpu_cuda_probes.clear()
        with _isolated_rng_context(
            self.trial.device.target, self.trial.device.index, seed=iter_seed, tracker=self.trial.rng_tracker
        ):
            t0 = time.perf_counter_ns()
            out_t = fn(*p_in, **k_in)
            self.trial.device.synchronize()
            dt_us = (time.perf_counter_ns() - t0) / 1e3
        # Detect hidden CUDA work launched during CPU/MPS benchmarks via allocation/output/drain evidence (NO wall-clock event intervals).
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            if not cuda_inited_before:
                self.probe.escaped = True
            elif self.trial.device.target.type != "cpu":
                try:
                    if self.trial.device.drain_others_us() > self.trial.policy.foreign_device_drain_us:
                        self.probe.escaped = True
                except Exception:
                    self.result.cross_device_audit_complete = False
            else:
                cuda_work_seen = False
                try:
                    n_cuda_post = torch.cuda.device_count()
                except Exception:
                    n_cuda_post = 0
                    self.result.cross_device_audit_complete = False
                if len(cpu_cuda_probes) < n_cuda_post:
                    self.result.cross_device_audit_complete = False
                for c_i, pre_alloc_cnt, pre_alloc_b, pre_res_b in cpu_cuda_probes:
                    try:
                        post_stats_c = torch.cuda.memory_stats(c_i)
                        if (
                            int(post_stats_c.get("allocation.all.allocated", 0)) != pre_alloc_cnt
                            or int(torch.cuda.memory_allocated(c_i)) != pre_alloc_b
                            or int(torch.cuda.memory_reserved(c_i)) != pre_res_b
                        ):
                            cuda_work_seen = True
                    except Exception:
                        self.result.cross_device_audit_complete = False
                try:
                    other_drain_cpu = self.trial.device.drain_others_us()
                except Exception:
                    other_drain_cpu = 0.0
                    self.result.cross_device_audit_complete = False
                if cuda_work_seen or other_drain_cpu > self.trial.policy.host_cuda_drain_us:
                    self.probe.escaped = True
        out_d_noncuda = _collect_tensor_devices(out_t)
        if any(not _device_matches_target(d, self.trial.device.target) for d in out_d_noncuda):
            self.probe.escaped = True
        mut_now = (
            _input_mutated(in_snap_before, (p_in, k_in))
            if (check_input_side_effect and in_snap_before is not None)
            else False
        )
        post_orig_nc = _capture_input_origin_map((p_in, k_in)) if (capture_output and mut_now) else None
        frozen_out = (
            _freeze_to_cpu(out_t, _in_origins=in_orig_t, _post_in_origins=post_orig_nc) if capture_output else None
        )
        del out_t
        in_ev = None
        if check_input_side_effect and in_snap_before is not None:
            after_pair = (p_in, k_in)
            del p_in, k_in
            cont_sig_now = None
            frozen_in_now = None
            if mut_now:
                cont_sig_now, frozen_in_now = _post_call_input_continuity_bundle(
                    in_snap_before, after_pair, self.trial.dtype_key
                )
            hist_entry = None
            if used_fresh:
                c_mode = self._choose_entry_compact(after_pair, in_snap_before)
                e_dc_nc: dict[int, Any] | None = None if c_mode else {}
                e_tc_nc: _CloneMemo | None = None if c_mode else {}
                orig_sn, seen_oids, orig_m_sn, orig_t_list = _extract_orig_snaps_for_history(
                    in_snap_before,
                    compact=c_mode,
                    budget_state=self.history_budget_state,
                    _dc_memo=e_dc_nc,
                    _tensor_clone_memo=e_tc_nc,
                )
                del in_snap_before
                after_box_nc = [after_pair]
                del after_pair
                hist_entry = _finalize_history_audit_entry(
                    orig_sn,
                    seen_oids,
                    after_box_nc,
                    compact=c_mode,
                    budget_state=self.history_budget_state,
                    orig_mut_snaps=orig_m_sn,
                    orig_t_objs=orig_t_list,
                    _dc_memo=e_dc_nc,
                    _tensor_clone_memo=e_tc_nc,
                )
                del orig_sn, orig_m_sn, orig_t_list, after_box_nc, e_dc_nc, e_tc_nc
            else:
                del in_snap_before, after_pair
            in_ev = {
                "mutated": mut_now,
                "continuity_sig": cont_sig_now,
                "frozen_in": frozen_in_now,
                "hist_entry": hist_entry,
            }
        else:
            del in_snap_before, p_in, k_in
        return dt_us, frozen_out, in_ev

    def _check_output_precision_policy(self, f_b: Any, f_c: Any) -> bool:
        if self.trial.torch_dtype == torch.float64:
            return _all_float_leaves_are_fp64(f_b) and _all_float_leaves_are_fp64(f_c)
        # Enforce FP32 output precision floor regardless of IDENTICAL_TO_SAME_DTYPE vs dedicated PASSED
        if self.trial.torch_dtype == torch.float32:
            return _all_float_leaves_are_fp32(f_b) and _all_float_leaves_are_fp32(f_c)
        return True

    def _warm_up(self) -> None:
        # Warmup uses FRESH isolated inputs per call & checks EVERY warmup call for input side effects
        for w_i in range(self.trial.warmup):
            pb_w, kb_w = _clone_graph((self.template.args, self.template.kwargs))
            snap_bw = _snapshot_input_state((pb_w, kb_w))
            pc_w, kc_w = _clone_graph((self.template.args, self.template.kwargs))
            snap_cw = _snapshot_input_state((pc_w, kc_w))
            w_seed = self.trial.seed + 1000 + w_i
            if w_i % 2 == 0:
                with _isolated_rng_context(
                    self.trial.device.target, self.trial.device.index, seed=w_seed, tracker=self.trial.rng_tracker
                ):
                    out_w = self.base_run(*pb_w, **kb_w)
                    self.trial.device.synchronize()
                del out_w
                with _isolated_rng_context(
                    self.trial.device.target, self.trial.device.index, seed=w_seed, tracker=self.trial.rng_tracker
                ):
                    out_w = self.cand_run(*pc_w, **kc_w)
                    self.trial.device.synchronize()
                del out_w
            else:
                with _isolated_rng_context(
                    self.trial.device.target, self.trial.device.index, seed=w_seed, tracker=self.trial.rng_tracker
                ):
                    out_w = self.cand_run(*pc_w, **kc_w)
                    self.trial.device.synchronize()
                del out_w
                with _isolated_rng_context(
                    self.trial.device.target, self.trial.device.index, seed=w_seed, tracker=self.trial.rng_tracker
                ):
                    out_w = self.base_run(*pb_w, **kb_w)
                    self.trial.device.synchronize()
                del out_w
            w_base_mut = _input_mutated(snap_bw, (pb_w, kb_w))
            w_cand_mut = _input_mutated(snap_cw, (pc_w, kc_w))
            if w_base_mut:
                if not self.probe.base_mutates:
                    self.result.post_warmup_mutation_detected = True
                self.probe.base_mutates = True
                self.always_restore_b = True
                self.probe.parity["baseline_mutates_input"] = True
            if w_cand_mut:
                if not self.probe.cand_mutates:
                    self.result.post_warmup_mutation_detected = True
                self.probe.cand_mutates = True
                self.always_restore_c = True
                self.probe.parity["candidate_mutates_input"] = True
            if self.probe.side_effects_ok and (w_base_mut or w_cand_mut):
                w_se = compare_effects(
                    self.trial, w_base_mut, w_cand_mut, snap_bw, (pb_w, kb_w), snap_cw, (pc_w, kc_w)
                )
                if not w_se["passed"]:
                    self.probe.side_effects_ok = False
                    self.probe.parity["input_side_effect_parity"] = {
                        **w_se,
                        "reason": f"warmup_iter_{w_i}_{w_se['reason']}",
                    }
                elif (
                    isinstance(self.probe.parity.get("input_side_effect_parity"), dict)
                    and self.probe.parity["input_side_effect_parity"].get("reason") == "ok_neither_mutated"
                ):
                    self.probe.parity["input_side_effect_parity"]["reason"] = (
                        f"ok_equivalent_input_mutation_warmup_iter_{w_i}"
                    )
            bw_pair = (pb_w, kb_w)
            cw_pair = (pc_w, kc_w)
            del pb_w, kb_w, pc_w, kc_w
            cb_w = self._choose_entry_compact(bw_pair, snap_bw)
            e_dc_bw: dict[int, Any] | None = None if cb_w else {}
            e_tc_bw: _CloneMemo | None = None if cb_w else {}
            ob_w, s_ob_w, omb_w, otb_w = _extract_orig_snaps_for_history(
                snap_bw,
                compact=cb_w,
                budget_state=self.history_budget_state,
                _dc_memo=e_dc_bw,
                _tensor_clone_memo=e_tc_bw,
            )
            del snap_bw
            bw_box = [bw_pair]
            del bw_pair
            self.retained_b_history.append(
                _finalize_history_audit_entry(
                    ob_w,
                    s_ob_w,
                    bw_box,
                    compact=cb_w,
                    budget_state=self.history_budget_state,
                    orig_mut_snaps=omb_w,
                    orig_t_objs=otb_w,
                    _dc_memo=e_dc_bw,
                    _tensor_clone_memo=e_tc_bw,
                )
            )
            del bw_box, ob_w, s_ob_w, omb_w, otb_w, e_dc_bw, e_tc_bw
            cc_w = self._choose_entry_compact(cw_pair, snap_cw)
            e_dc_cw: dict[int, Any] | None = None if cc_w else {}
            e_tc_cw: _CloneMemo | None = None if cc_w else {}
            oc_w, s_oc_w, omc_w, otc_w = _extract_orig_snaps_for_history(
                snap_cw,
                compact=cc_w,
                budget_state=self.history_budget_state,
                _dc_memo=e_dc_cw,
                _tensor_clone_memo=e_tc_cw,
            )
            del snap_cw
            cw_box = [cw_pair]
            del cw_pair
            self.retained_c_history.append(
                _finalize_history_audit_entry(
                    oc_w,
                    s_oc_w,
                    cw_box,
                    compact=cc_w,
                    budget_state=self.history_budget_state,
                    orig_mut_snaps=omc_w,
                    orig_t_objs=otc_w,
                    _dc_memo=e_dc_cw,
                    _tensor_clone_memo=e_tc_cw,
                )
            )
            del cw_box, oc_w, s_oc_w, omc_w, otc_w, e_dc_cw, e_tc_cw
        self.trial.device.synchronize()

    def _check_warmup(self) -> None:
        # Post-warmup parity check directly on `base_run` & `cand_run` (catches call-#1-only cheats, downcasts, & side-effects!)
        self.result.post_warmup_ok = True
        if self.trial.check_parity:
            pw_pb, pw_kb = _clone_graph((self.template.args, self.template.kwargs))
            pw_snap_b = _snapshot_input_state((pw_pb, pw_kb))
            pw_pc, pw_kc = _clone_graph((self.template.args, self.template.kwargs))
            pw_snap_c = _snapshot_input_state((pw_pc, pw_kc))
            in_orig_bw = _capture_input_origin_map((pw_pb, pw_kb))
            in_orig_cw = _capture_input_origin_map((pw_pc, pw_kc))
            with _isolated_rng_context(
                self.trial.device.target,
                self.trial.device.index,
                seed=self.trial.seed,
                tracker=self.trial.rng_tracker,
            ):
                out_bw = self.base_run(*pw_pb, **pw_kb)
                self.trial.device.synchronize()
                if any(
                    not _device_matches_target(d, self.trial.device.target) for d in _collect_tensor_devices(out_bw)
                ):
                    self.probe.escaped = True
                pw_base_mut = _input_mutated(pw_snap_b, (pw_pb, pw_kb))
                post_in_bw = _capture_input_origin_map((pw_pb, pw_kb)) if pw_base_mut else None
                f_bw = _freeze_to_cpu(out_bw, _in_origins=in_orig_bw, _post_in_origins=post_in_bw)
            with _isolated_rng_context(
                self.trial.device.target,
                self.trial.device.index,
                seed=self.trial.seed,
                tracker=self.trial.rng_tracker,
            ):
                out_cw = self.cand_run(*pw_pc, **pw_kc)
                self.trial.device.synchronize()
                if any(
                    not _device_matches_target(d, self.trial.device.target) for d in _collect_tensor_devices(out_cw)
                ):
                    self.probe.escaped = True
                pw_cand_mut = _input_mutated(pw_snap_c, (pw_pc, pw_kc))
                post_in_cw = _capture_input_origin_map((pw_pc, pw_kc)) if pw_cand_mut else None
                f_cw = _freeze_to_cpu(out_cw, _in_origins=in_orig_cw, _post_in_origins=post_in_cw)
            pw_cmp = _compare_output_trees(
                f_bw,
                f_cw,
                rtol=self.trial.rtol,
                atol=self.trial.atol,
                require_dtype_match=True,
                require_device_match=True,
                expected_device=self.trial.device.target,
            )
            if not self._check_output_precision_policy(f_bw, f_cw):
                self.result.repeated_precision_downcast = True
            self.probe.parity["post_warmup_parity"] = pw_cmp
            self.result.post_warmup_ok = bool(pw_cmp["passed"])
            if pw_base_mut:
                if not self.probe.base_mutates:
                    self.result.post_warmup_mutation_detected = True
                self.probe.base_mutates = True
                self.always_restore_b = True
                self.probe.parity["baseline_mutates_input"] = True
            if pw_cand_mut:
                if not self.probe.cand_mutates:
                    self.result.post_warmup_mutation_detected = True
                self.probe.cand_mutates = True
                self.always_restore_c = True
                self.probe.parity["candidate_mutates_input"] = True
            if self.probe.side_effects_ok and (pw_base_mut or pw_cand_mut):
                pw_se = compare_effects(
                    self.trial, pw_base_mut, pw_cand_mut, pw_snap_b, (pw_pb, pw_kb), pw_snap_c, (pw_pc, pw_kc)
                )
                if not pw_se["passed"]:
                    self.probe.side_effects_ok = False
                    self.probe.parity["input_side_effect_parity"] = pw_se
                elif (
                    isinstance(self.probe.parity.get("input_side_effect_parity"), dict)
                    and self.probe.parity["input_side_effect_parity"].get("reason") == "ok_neither_mutated"
                ):
                    self.probe.parity["input_side_effect_parity"]["reason"] = (
                        "ok_equivalent_input_mutation_post_warmup"
                    )
            del out_bw, out_cw, f_bw, f_cw
            pw_b_pair = (pw_pb, pw_kb)
            pw_c_pair = (pw_pc, pw_kc)
            del pw_pb, pw_kb, pw_pc, pw_kc
            cb_pw = self._choose_entry_compact(pw_b_pair, pw_snap_b)
            e_dc_pwb: dict[int, Any] | None = None if cb_pw else {}
            e_tc_pwb: _CloneMemo | None = None if cb_pw else {}
            ob_pw, s_ob_pw, omb_pw, otb_pw = _extract_orig_snaps_for_history(
                pw_snap_b,
                compact=cb_pw,
                budget_state=self.history_budget_state,
                _dc_memo=e_dc_pwb,
                _tensor_clone_memo=e_tc_pwb,
            )
            del pw_snap_b
            pwb_box = [pw_b_pair]
            del pw_b_pair
            self.retained_b_history.append(
                _finalize_history_audit_entry(
                    ob_pw,
                    s_ob_pw,
                    pwb_box,
                    compact=cb_pw,
                    budget_state=self.history_budget_state,
                    orig_mut_snaps=omb_pw,
                    orig_t_objs=otb_pw,
                    _dc_memo=e_dc_pwb,
                    _tensor_clone_memo=e_tc_pwb,
                )
            )
            del pwb_box, ob_pw, s_ob_pw, omb_pw, otb_pw, e_dc_pwb, e_tc_pwb
            cc_pw = self._choose_entry_compact(pw_c_pair, pw_snap_c)
            e_dc_pwc: dict[int, Any] | None = None if cc_pw else {}
            e_tc_pwc: _CloneMemo | None = None if cc_pw else {}
            oc_pw, s_oc_pw, omc_pw, otc_pw = _extract_orig_snaps_for_history(
                pw_snap_c,
                compact=cc_pw,
                budget_state=self.history_budget_state,
                _dc_memo=e_dc_pwc,
                _tensor_clone_memo=e_tc_pwc,
            )
            del pw_snap_c
            pwc_box = [pw_c_pair]
            del pw_c_pair
            self.retained_c_history.append(
                _finalize_history_audit_entry(
                    oc_pw,
                    s_oc_pw,
                    pwc_box,
                    compact=cc_pw,
                    budget_state=self.history_budget_state,
                    orig_mut_snaps=omc_pw,
                    orig_t_objs=otc_pw,
                    _dc_memo=e_dc_pwc,
                    _tensor_clone_memo=e_tc_pwc,
                )
            )
            del pwc_box, oc_pw, s_oc_pw, omc_pw, otc_pw, e_dc_pwc, e_tc_pwc

        # Audit warmup/post-warmup historical inputs BEFORE timing starts so delayed warmup mutations or unverified retained containers switch to fresh clones immediately.
        pre_b_statuses = [_history_entry_status(he) for he in self.retained_b_history]
        pre_c_statuses = [_history_entry_status(he) for he in self.retained_c_history]
        if any(st == "mutated" for st in pre_b_statuses):
            if not self.probe.base_mutates:
                self.result.post_warmup_mutation_detected = True
            self.probe.base_mutates = True
            self.always_restore_b = True
            self.result.delayed_mutation_detected = True
            self.probe.parity["baseline_mutates_input"] = True
        elif any(st == "unverified" for st in pre_b_statuses):
            self.always_restore_b = True
        if any(st == "mutated" for st in pre_c_statuses):
            if not self.probe.cand_mutates:
                self.result.post_warmup_mutation_detected = True
            self.probe.cand_mutates = True
            self.always_restore_c = True
            self.result.delayed_mutation_detected = True
            self.probe.parity["candidate_mutates_input"] = True
        elif any(st == "unverified" for st in pre_c_statuses):
            self.always_restore_c = True

    def _measure_blocks(self) -> None:
        # Construct FRESH timing buffers AFTER warmup & post-warmup parity, and verify template fidelity
        self.pos_b_time, self.kw_b_time = _clone_graph((self.template.args, self.template.kwargs))
        self.pos_c_time, self.kw_c_time = _clone_graph((self.template.args, self.template.kwargs))
        if _input_mutated(
            self.template.snapshot, (self.pos_b_time, self.kw_b_time), check_real_identity=False
        ) or _input_mutated(self.template.snapshot, (self.pos_c_time, self.kw_c_time), check_real_identity=False):
            self.result.timing_phase_mutation_detected = True
        self.snap_b_time = _snapshot_input_state((self.pos_b_time, self.kw_b_time))
        self.snap_c_time = _snapshot_input_state((self.pos_c_time, self.kw_c_time))

        known_base_mut_before_timing = bool(self.probe.base_mutates)
        known_cand_mut_before_timing = bool(self.probe.cand_mutates)

        for i in range(self.trial.iters):
            iter_seed = self.trial.seed + 10000 + i
            cap_i: bool = self.trial.check_parity
            # Per-call input mutation detection ALWAYS runs even when `check_parity=False`!
            if i % 2 == 0:
                tb, fb_i, in_b_i = self._time_once(
                    self.base_run, False, iter_seed, capture_output=cap_i, check_input_side_effect=True
                )
                tc, fc_i, in_c_i = self._time_once(
                    self.cand_run, True, iter_seed, capture_output=cap_i, check_input_side_effect=True
                )
                self.result.ab_count += 1
            else:
                tc, fc_i, in_c_i = self._time_once(
                    self.cand_run, True, iter_seed, capture_output=cap_i, check_input_side_effect=True
                )
                tb, fb_i, in_b_i = self._time_once(
                    self.base_run, False, iter_seed, capture_output=cap_i, check_input_side_effect=True
                )
                self.result.ba_count += 1
            self.result.base_samples.append(tb)
            self.result.cand_samples.append(tc)
            if in_b_i is not None and in_c_i is not None:
                if in_b_i.get("hist_entry") is not None:
                    self.retained_b_history.append(in_b_i["hist_entry"])
                if in_c_i.get("hist_entry") is not None:
                    self.retained_c_history.append(in_c_i["hist_entry"])
                b_mut_i = bool(in_b_i["mutated"])
                c_mut_i = bool(in_c_i["mutated"])
                if b_mut_i and not known_base_mut_before_timing:
                    self.result.timing_phase_mutation_detected = True
                    self.always_restore_b = True
                if c_mut_i and not known_cand_mut_before_timing:
                    self.result.timing_phase_mutation_detected = True
                    self.always_restore_c = True
                if b_mut_i:
                    self.probe.parity["baseline_mutates_input"] = True
                if c_mut_i:
                    self.probe.parity["candidate_mutates_input"] = True
                if self.probe.side_effects_ok and (b_mut_i or c_mut_i):
                    if b_mut_i != c_mut_i:
                        self.probe.side_effects_ok = False
                        self.probe.parity["input_side_effect_parity"] = {
                            "passed": False,
                            "baseline_mutates_input": bool(self.probe.parity["baseline_mutates_input"]),
                            "candidate_mutates_input": bool(self.probe.parity["candidate_mutates_input"]),
                            "reason": f"timing_iter_{i}_asymmetric_input_mutation(baseline={b_mut_i}, candidate={c_mut_i})",
                        }
                    elif in_b_i["continuity_sig"] != in_c_i["continuity_sig"]:
                        self.probe.side_effects_ok = False
                        self.probe.parity["input_side_effect_parity"] = {
                            "passed": False,
                            "baseline_mutates_input": bool(self.probe.parity["baseline_mutates_input"]),
                            "candidate_mutates_input": bool(self.probe.parity["candidate_mutates_input"]),
                            "reason": f"timing_iter_{i}_divergent_post_call_input_continuity_or_alias",
                        }
                    elif not _trees_zero_signbits_match(in_b_i["frozen_in"], in_c_i["frozen_in"]):
                        self.probe.side_effects_ok = False
                        self.probe.parity["input_side_effect_parity"] = {
                            "passed": False,
                            "baseline_mutates_input": bool(self.probe.parity["baseline_mutates_input"]),
                            "candidate_mutates_input": bool(self.probe.parity["candidate_mutates_input"]),
                            "reason": f"timing_iter_{i}_divergent_signed_zero_signbit_in_input_mutation",
                        }
                    else:
                        in_cmp_i = _compare_output_trees(
                            in_b_i["frozen_in"],
                            in_c_i["frozen_in"],
                            rtol=self.trial.rtol,
                            atol=self.trial.atol,
                            require_dtype_match=True,
                            require_device_match=True,
                            expected_device=self.trial.device.target,
                        )
                        if not in_cmp_i["passed"]:
                            self.probe.side_effects_ok = False
                            self.probe.parity["input_side_effect_parity"] = {
                                "passed": False,
                                "baseline_mutates_input": bool(self.probe.parity["baseline_mutates_input"]),
                                "candidate_mutates_input": bool(self.probe.parity["candidate_mutates_input"]),
                                "reason": f"timing_iter_{i}_divergent_input_mutation: {in_cmp_i['reason']}",
                            }
                        elif (
                            isinstance(self.probe.parity.get("input_side_effect_parity"), dict)
                            and self.probe.parity["input_side_effect_parity"].get("reason") == "ok_neither_mutated"
                        ):
                            self.probe.parity["input_side_effect_parity"]["reason"] = (
                                f"ok_equivalent_input_mutation_timing_iter_{i}"
                            )
            if cap_i:
                cmp_i = _compare_output_trees(
                    fb_i,
                    fc_i,
                    rtol=self.trial.rtol,
                    atol=self.trial.atol,
                    require_dtype_match=True,
                    require_device_match=True,
                    expected_device=self.trial.device.target,
                )
                if not self._check_output_precision_policy(fb_i, fc_i):
                    self.result.repeated_precision_downcast = True
                self.result.timing_parity_checks.append((i, cmp_i))
            del fb_i, fc_i, in_b_i, in_c_i

    def _audit_history(self) -> None:
        # Unconditional final historical-buffer audit covering BOTH fixed timing buffers AND ALL fresh per-call inputs + detached/popped original tensors & containers in O(N)!
        _, _, orig_t_b_time, orig_m_b_time = _collect_before_identity_maps(self.snap_b_time)
        _, _, orig_t_c_time, orig_m_c_time = _collect_before_identity_maps(self.snap_c_time)
        _final_st_hashes_b: dict[tuple[Any, ...], tuple[int, str]] = {}
        _final_clean_b: set[tuple[int, int]] = set()
        _b_time_clean = not _input_mutated(
            self.snap_b_time,
            (self.pos_b_time, self.kw_b_time),
            _checked_st_hashes=_final_st_hashes_b,
            _verified_clean_subtrees=_final_clean_b,
        )
        if _b_time_clean:
            for _bs_m, _om_m in orig_m_b_time.values():
                _final_clean_b.add((id(_bs_m), id(_om_m)))
        if (
            (not _b_time_clean)
            or any(
                _tensor_snapshot_mutated(bs, ot, check_real_identity=True, _checked_st_hashes=_final_st_hashes_b)
                for bs, ot in orig_t_b_time.values()
            )
            or any(
                (id(bs), id(om)) not in _final_clean_b
                and _input_mutated(
                    bs,
                    om,
                    check_real_identity=True,
                    _is_root=False,
                    _checked_st_hashes=_final_st_hashes_b,
                    _verified_clean_subtrees=_final_clean_b,
                )
                for bs, om in orig_m_b_time.values()
            )
        ):
            self.result.timing_phase_mutation_detected = True
            self.probe.parity["baseline_mutates_input"] = True
        _final_st_hashes_c: dict[tuple[Any, ...], tuple[int, str]] = {}
        _final_clean_c: set[tuple[int, int]] = set()
        _c_time_clean = not _input_mutated(
            self.snap_c_time,
            (self.pos_c_time, self.kw_c_time),
            _checked_st_hashes=_final_st_hashes_c,
            _verified_clean_subtrees=_final_clean_c,
        )
        if _c_time_clean:
            for _bs_m, _om_m in orig_m_c_time.values():
                _final_clean_c.add((id(_bs_m), id(_om_m)))
        if (
            (not _c_time_clean)
            or any(
                _tensor_snapshot_mutated(bs, ot, check_real_identity=True, _checked_st_hashes=_final_st_hashes_c)
                for bs, ot in orig_t_c_time.values()
            )
            or any(
                (id(bs), id(om)) not in _final_clean_c
                and _input_mutated(
                    bs,
                    om,
                    check_real_identity=True,
                    _is_root=False,
                    _checked_st_hashes=_final_st_hashes_c,
                    _verified_clean_subtrees=_final_clean_c,
                )
                for bs, om in orig_m_c_time.values()
            )
        ):
            self.result.timing_phase_mutation_detected = True
            self.probe.parity["candidate_mutates_input"] = True
        hist_b_statuses = [_history_entry_status(he) for he in self.retained_b_history]
        hist_c_statuses = [_history_entry_status(he) for he in self.retained_c_history]
        hist_b_mut = any(st == "mutated" for st in hist_b_statuses)
        hist_c_mut = any(st == "mutated" for st in hist_c_statuses)
        self.result.history_audit_complete = not (
            any(st == "unverified" for st in hist_b_statuses) or any(st == "unverified" for st in hist_c_statuses)
        )
        if hist_b_mut or hist_c_mut:
            self.result.delayed_mutation_detected = True
            if hist_b_mut:
                self.probe.parity["baseline_mutates_input"] = True
            if hist_c_mut:
                self.probe.parity["candidate_mutates_input"] = True
            if hist_b_mut != hist_c_mut:
                self.probe.side_effects_ok = False
                self.probe.parity["input_side_effect_parity"] = {
                    "passed": False,
                    "baseline_mutates_input": bool(self.probe.parity["baseline_mutates_input"]),
                    "candidate_mutates_input": bool(self.probe.parity["candidate_mutates_input"]),
                    "reason": f"historical_input_mutated_by_subsequent_call(baseline={hist_b_mut}, candidate={hist_c_mut})",
                }
            elif self.probe.side_effects_ok:
                if len(self.retained_b_history) != len(self.retained_c_history):
                    self.probe.side_effects_ok = False
                    self.probe.parity["input_side_effect_parity"] = {
                        "passed": False,
                        "baseline_mutates_input": True,
                        "candidate_mutates_input": True,
                        "reason": "historical_input_count_mismatch",
                    }
                else:
                    for h_idx, (he_b, he_c) in enumerate(zip(self.retained_b_history, self.retained_c_history)):
                        hb_m = _history_entry_mutated(he_b)
                        hc_m = _history_entry_mutated(he_c)
                        if hb_m or hc_m:
                            if hb_m != hc_m:
                                self.probe.side_effects_ok = False
                                self.probe.parity["input_side_effect_parity"] = {
                                    "passed": False,
                                    "baseline_mutates_input": True,
                                    "candidate_mutates_input": True,
                                    "reason": f"historical_input_{h_idx}_asymmetric_delayed_mutation(baseline={hb_m}, candidate={hc_m})",
                                }
                                break
                            if he_b.get("compact") or he_c.get("compact"):
                                self.probe.side_effects_ok = False
                                self.probe.parity["input_side_effect_parity"] = {
                                    "passed": False,
                                    "baseline_mutates_input": True,
                                    "candidate_mutates_input": True,
                                    "reason": f"historical_input_{h_idx}_delayed_mutation_under_compact_audit",
                                }
                                break
                            h_se = compare_effects(
                                self.trial,
                                hb_m,
                                hc_m,
                                he_b["tree_snap"],
                                he_b["tree_obj"],
                                he_c["tree_snap"],
                                he_c["tree_obj"],
                            )
                            if not h_se["passed"]:
                                self.probe.side_effects_ok = False
                                self.probe.parity["input_side_effect_parity"] = {
                                    **h_se,
                                    "reason": f"historical_input_{h_idx}_{h_se['reason']}",
                                }
                                break
                            # Also compare ALL detached/original tensors from that call
                            orig_b_list = he_b["orig_tensor_snaps"]
                            orig_c_list = he_c["orig_tensor_snaps"]
                            if len(orig_b_list) != len(orig_c_list):
                                self.probe.side_effects_ok = False
                                self.probe.parity["input_side_effect_parity"] = {
                                    "passed": False,
                                    "baseline_mutates_input": True,
                                    "candidate_mutates_input": True,
                                    "reason": f"historical_input_{h_idx}_detached_tensor_count_mismatch",
                                }
                                break
                            det_div = False
                            mut_b_ots: list[Any] = []
                            mut_c_ots: list[Any] = []
                            for (aid_b, ts_b, ot_b), (aid_c, ts_c, ot_c) in zip(orig_b_list, orig_c_list):
                                mb_o = _tensor_snapshot_mutated(ts_b, ot_b, check_real_identity=True)
                                mc_o = _tensor_snapshot_mutated(ts_c, ot_c, check_real_identity=True)
                                if aid_b != aid_c or mb_o != mc_o:
                                    det_div = True
                                    break
                                if mb_o:
                                    mut_b_ots.append(ot_b)
                                    mut_c_ots.append(ot_c)
                            if (not det_div) and mut_b_ots:
                                cmp_det = _compare_output_trees(
                                    _freeze_to_cpu(tuple(mut_b_ots)),
                                    _freeze_to_cpu(tuple(mut_c_ots)),
                                    rtol=self.trial.rtol,
                                    atol=self.trial.atol,
                                    require_dtype_match=True,
                                    require_device_match=True,
                                    expected_device=self.trial.device.target,
                                )
                                if not cmp_det["passed"]:
                                    det_div = True
                            if det_div:
                                self.probe.side_effects_ok = False
                                self.probe.parity["input_side_effect_parity"] = {
                                    "passed": False,
                                    "baseline_mutates_input": True,
                                    "candidate_mutates_input": True,
                                    "reason": f"historical_input_{h_idx}_divergent_detached_tensor_mutation",
                                }
                                break
                            # Also compare ALL popped/original mutable containers & leaves from that call
                            orig_mb_list = he_b.get("orig_mutable_snaps", [])
                            orig_mc_list = he_c.get("orig_mutable_snaps", [])
                            if len(orig_mb_list) != len(orig_mc_list):
                                self.probe.side_effects_ok = False
                                self.probe.parity["input_side_effect_parity"] = {
                                    "passed": False,
                                    "baseline_mutates_input": True,
                                    "candidate_mutates_input": True,
                                    "reason": f"historical_input_{h_idx}_detached_mutable_count_mismatch",
                                }
                                break
                            mut_div = False
                            for (aid_mb, ms_b, om_b), (aid_mc, ms_c, om_c) in zip(orig_mb_list, orig_mc_list):
                                if aid_mb != aid_mc:
                                    mut_div = True
                                    break
                                if ms_b is None and ms_c is None:
                                    continue
                                m_b_chg = bool(
                                    ms_b is not None
                                    and _input_mutated(ms_b, om_b, check_real_identity=True, _is_root=False)
                                )
                                m_c_chg = bool(
                                    ms_c is not None
                                    and _input_mutated(ms_c, om_c, check_real_identity=True, _is_root=False)
                                )
                                if m_b_chg != m_c_chg:
                                    mut_div = True
                                    break
                                if m_b_chg:
                                    cmp_m = _compare_output_trees(
                                        _freeze_to_cpu(om_b),
                                        _freeze_to_cpu(om_c),
                                        rtol=self.trial.rtol,
                                        atol=self.trial.atol,
                                        require_dtype_match=True,
                                        require_device_match=True,
                                        expected_device=self.trial.device.target,
                                    )
                                    if not cmp_m["passed"]:
                                        mut_div = True
                                        break
                            if mut_div:
                                self.probe.side_effects_ok = False
                                self.probe.parity["input_side_effect_parity"] = {
                                    "passed": False,
                                    "baseline_mutates_input": True,
                                    "candidate_mutates_input": True,
                                    "reason": f"historical_input_{h_idx}_divergent_detached_mutable_mutation",
                                }
                                break
        self.retained_b_history.clear()
        self.retained_c_history.clear()
        self.history_budget_state["retained_refs"].clear()
        self.history_budget_state["retained_snaps"].clear()
        self.history_budget_state["pinned_storages"].clear()
