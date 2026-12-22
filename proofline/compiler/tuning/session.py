"""Session for op_autoopt."""

from __future__ import annotations

import ast
import copy
import dataclasses
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any, Mapping

from proofline._compat import publish_records
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.compiler.forge.policy import TUNING
from proofline.compiler.tuning.calibration import MultiFactorCalibrator
from proofline.compiler.tuning.features import (
    _attach_physical_features,
    _estimate_neighbor_metrics,
    _extract_physical_features,
)
from proofline.compiler.tuning.mutations import mutate_kernel_from_evidence
from proofline.compiler.tuning.overrides import _synthesize_scaffold_with_overrides
from proofline.compiler.tuning.portfolio import auto_optimize_operator
from proofline.compiler.tuning.search import (
    _SCAFFOLD_KWARGS,
    _config_signature,
    _physical_config_signature,
    _resolve_gpu,
    _resolve_gpu_from_state,
    _resolve_spec,
    _safe_stability_dtype,
    _step_down_reg_cliff,
    _step_up_reg_cliff,
)
from proofline.config import effective_settings
from proofline.discovery.alg_discover import check_algebraic_stability
from proofline.hardware.arch_specs import compute_sm_occupancy, get_arch_capability
from proofline.hardware.devices import GPU


class OperatorOptSession:
    """JSON-persisted autonomous operator optimization session with online residual calibration & stopping oracle."""

    def __init__(self, state_path: str | Path, state: dict[str, Any]) -> None:
        self.state_path = Path(state_path)
        self.state = state

    @classmethod
    def create(
        cls,
        state_path: str | Path,
        spec: Mapping[str, Any],
        gpu: str | GPU | None = None,
        *,
        dtype: str | None = None,
        target_efficiency: float | None = None,
        max_rounds: int | None = None,
        patience: int | None = None,
        max_rel_error: float | None = None,
        min_sqnr_db: float | None = None,
        input_bound: float | None = None,
        outlier_ratio: float | None = None,
    ) -> "OperatorOptSession":
        options: dict[str, Any] = effective_settings("autoopt")
        gpu = options["gpu"] if gpu is None else gpu
        dtype = options["dtype"] if dtype is None else dtype
        target_efficiency = options["target_eff"] if target_efficiency is None else target_efficiency
        max_rounds = options["max_rounds"] if max_rounds is None else max_rounds
        patience = options["patience"] if patience is None else patience
        input_bound = options["input_bound"] if input_bound is None else input_bound
        outlier_ratio = options["outlier_ratio"] if outlier_ratio is None else outlier_ratio
        plan = auto_optimize_operator(
            spec,
            gpu,
            dtype=dtype,
            target_efficiency=target_efficiency,
            max_rel_error=max_rel_error,
            min_sqnr_db=min_sqnr_db,
            input_bound=input_bound,
            outlier_ratio=outlier_ratio,
        )
        dev = _resolve_gpu(gpu)
        state = {
            "version": "2.2.0",
            "gpu": dev.name,
            "gpu_spec": str(gpu) if isinstance(gpu, str) else dev.name,
            "gpu_dict": dataclasses.asdict(dev),
            "dtype": dtype,
            "spec": plan["spec"],
            "model_floor_us": plan["model_floor_us"],
            "baseline_wall_us": plan["baseline_wall_us"],
            "target_efficiency": float(target_efficiency),
            "max_rounds": _strict_int(max_rounds, "max_rounds", min_val=1, max_val=200),
            "patience": _strict_int(patience, "patience", min_val=1, max_val=50),
            "round": 0,
            "rounds_without_improvement": 0,
            "calibration": {
                "model_type": "uncalibrated",
                "ratios": [],
                "scale_factor": 1.0,
                "factors": {"a_compute": 1.0, "a_memory": 1.0, "a_l2": 1.0, "a_launch": 1.0},
                "loo_mape_pct": None,
                "loo_mape_4factor_pct": None,
                "loo_mape_scalar_pct": None,
            },
            "accuracy_pareto_summary": plan["accuracy_pareto_summary"],
            "candidates": {c["candidate_id"]: {**c, "status": "pending"} for c in plan["surviving_candidates"]},
            "seen_signatures": [c["config_signature"] for c in plan["surviving_candidates"]],
            "pruned_initial": plan["pruned_candidates"],
            "trials": [],
            "best_candidate_id": None,
            "best_measured_us": None,
            "best_efficiency": 0.0,
            "stop_status": "CONTINUE",
            "bench_harness_code": plan["bench_harness_code"],
        }
        sess = cls(state_path, state)
        sess.save()
        return sess

    @classmethod
    def load(cls, state_path: str | Path) -> "OperatorOptSession":
        p = Path(state_path)
        if not p.is_file():
            raise ValueError(f"AutoOpt session file not found: {str(p)!r}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("candidates"), dict)
            or not isinstance(data.get("spec"), dict)
            or not isinstance(data.get("trials"), list)
        ):
            raise ValueError(f"Invalid AutoOpt session JSON: {str(p)!r}")
        data["spec"] = _resolve_spec(data["spec"], legacy=True)
        return cls(p, data)

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _recompute_calibration(self) -> None:
        valid_trials = [
            t for t in self.state["trials"]
            if t.get("parity_passed") and float(t.get("predicted_wall_us", 0.0)) > 0.0
        ]
        if not valid_trials:
            self.state["calibration"] = {
                "model_type": "uncalibrated",
                "ratios": [],
                "scale_factor": 1.0,
                "factors": {"a_compute": 1.0, "a_memory": 1.0, "a_l2": 1.0, "a_launch": 1.0},
                "loo_mape_pct": None,
                "loo_mape_4factor_pct": None,
                "loo_mape_scalar_pct": None,
            }
            return

        ratios = [
            float(t["measured_us"]) / max(float(t["predicted_wall_us"]), 1e-6)
            for t in valid_trials
        ]
        scale = float(statistics.median(ratios))
        scalar_loo_errs: list[float] = []
        if len(ratios) >= 2:
            for i in range(len(ratios)):
                others = [ratios[j] for j in range(len(ratios)) if j != i]
                pred_r = float(statistics.median(others))
                scalar_loo_errs.append(abs(pred_r - ratios[i]) / max(ratios[i], 1e-9) * 100.0)
        loo_scalar: float | None = round(float(statistics.mean(scalar_loo_errs)), 2) if scalar_loo_errs else None

        # Collect 4-factor physical calibration samples from trials (falling back to candidate record if needed)
        mf_samples: list[tuple[tuple[float, float, float, float], float]] = []
        cands_map = self.state.get("candidates") or {}
        for t in valid_trials:
            feats = _extract_physical_features(t)
            if feats is None:
                cid = t.get("candidate_id")
                if cid in cands_map:
                    feats = _extract_physical_features(cands_map[cid])
            if feats is not None:
                mf_samples.append((feats, float(t["measured_us"])))

        cal_4f = MultiFactorCalibrator()
        loo_4f: float | None = None
        if len(mf_samples) == len(valid_trials) and mf_samples:
            cal_4f.fit(mf_samples)
            if len(mf_samples) >= 2:
                loo_4f = cal_4f.loo_mape(mf_samples)

        if loo_4f is not None and (loo_scalar is None or loo_4f < loo_scalar):
            model_type = "multi_factor_4"
            chosen_loo = loo_4f
        else:
            model_type = "scalar_median"
            chosen_loo = loo_scalar

        self.state["calibration"] = {
            "model_type": model_type,
            "ratios": [round(r, 4) for r in ratios],
            "scale_factor": round(scale, 4),
            "factors": cal_4f.factors,
            "loo_mape_pct": chosen_loo,
            "loo_mape_4factor_pct": loo_4f,
            "loo_mape_scalar_pct": loo_scalar,
        }

    def _predict_calibrated_us(self, cand: Mapping[str, Any]) -> float:
        cal = self.state.get("calibration") or {}
        if cal.get("model_type") == "multi_factor_4" and isinstance(cal.get("factors"), Mapping):
            feats = _extract_physical_features(cand)
            if feats is not None:
                pred = MultiFactorCalibrator(factors=cal["factors"]).predict(feats)
                if math.isfinite(pred) and pred > 0.0:
                    return round(pred, 4)
        scale = float(cal.get("scale_factor", 1.0))
        return round(float(cand["predicted_wall_us"]) * scale, 4)

    def _generate_surrogate_neighbors(self, max_to_add: int) -> list[dict[str, Any]]:
        """Generate valid novel discrete neighbor configs around the current winner, synthesize AST-valid code, and score."""
        if max_to_add <= 0:
            return []
        spec = self.state.get("spec") or {}
        if str(spec.get("mode", "")).strip().lower() != "family":
            return []
        best_id = self.state.get("best_candidate_id")
        cands = self.state.get("candidates") or {}
        if not best_id or best_id not in cands:
            return []

        dev = _resolve_gpu_from_state(self.state)
        cap = get_arch_capability(dev)
        fam = str(spec["family"]).strip().lower()
        dtype = str(self.state["dtype"])
        shape_kw = {k: v for k, v in spec.items() if k in _SCAFFOLD_KWARGS}

        winner = cands[best_id]
        win_cfg = dict(winner.get("config") or {})
        seed_cfg = dict(win_cfg)
        # If winner is pytorch_eager, seed hardware knobs from best Triton candidate if available
        if str(seed_cfg.get("backend", "")) not in ("triton", "cuda"):
            triton_cands = [c for c in cands.values() if c.get("backend") == "triton"]
            if triton_cands:
                triton_cands.sort(key=lambda c: float(c.get("measured_us") or c.get("predicted_wall_us") or 1e18))
                seed_cfg = dict(triton_cands[0].get("config") or {})
            else:
                seed_cfg = {
                    "strategy": "solver_optimal_triton",
                    "backend": "triton",
                    "launch_mode": "cuda_graph_capture",
                    "max_regs_per_thread": 128,
                    "BLOCK_M": 128,
                    "BLOCK_N": 128,
                    "BLOCK_K": 64,
                    "num_warps": 4,
                    "num_stages": 3,
                    "split_k": 1,
                    "swizzle_xor": True,
                    "fp32_accum": True,
                }

        eff_backend = str(seed_cfg.get("backend", "triton")) if seed_cfg.get("backend") in ("triton", "cuda") else "triton"
        seed_cfg["backend"] = eff_backend
        eff_dt = str(seed_cfg.get("dtype") or dtype)

        policy = TUNING["default"]
        raw_proposals: list[tuple[str, dict[str, Any]]] = []

        def _add_prop(tag: str, mut: Mapping[str, Any]) -> None:
            cfg_n = copy.deepcopy(seed_cfg)
            cfg_n.update(mut)
            raw_proposals.append((tag, cfg_n))

        def _vary(key: str, tag: str, ladder: tuple[int, ...], default: int,
                  directions: tuple[int, ...] = (-1, 1)) -> None:
            current: int = int(seed_cfg.get(key) or default)
            index: int = min(range(len(ladder)), key=lambda i: abs(ladder[i] - current))
            direction: int
            for direction in directions:
                if not 0 <= index + direction < len(ladder):
                    continue
                value: int = ladder[index + direction]
                mutation: dict[str, Any] = {key: value}
                if key == "split_k" and direction > 0:
                    mutation["persistent"] = False
                _add_prop(f"{tag}{value}", mutation)

        matrix: bool = fam in ("gemm", "fused_mlp", "moe")
        if matrix:
            _vary("BLOCK_M", "bm", policy.tiles, 128)
            _vary("BLOCK_N", "bn", policy.tiles, 128)
        elif fam == "attention":
            _vary("Br", "br", policy.attention_tiles, 64)
            _vary("Bc", "bc", policy.attention_tiles, 64)
        else:
            _vary("num_warps", "nw", policy.warps, 4)
        if matrix or fam == "attention":
            _vary("num_stages", "st", policy.stages, 2, (1, -1))
        if not seed_cfg.get("persistent"):
            _add_prop("persistent", {"persistent": True, "split_k": 1} if matrix else {"persistent": True})
        if matrix:
            _vary("split_k", "sk", policy.split_k, 1, (1, -1))
        elif fam == "attention":
            _vary("split_kv", "skv", policy.split_k, 1, (1,))
        elif not seed_cfg.get("fast_math_sfu"):
            _add_prop("fast_sfu", {"fast_math_sfu": True})

        cur_rg: int = int(seed_cfg.get("max_regs_per_thread") or winner.get("regs_per_thread") or (128 if matrix else 64))
        next_r: int = _step_down_reg_cliff(cur_rg)
        if matrix and next_r == cur_rg:
            next_r = _step_up_reg_cliff(cur_rg)
        if next_r != cur_rg:
            _add_prop(f"reg{next_r}", {"max_regs_per_thread": next_r})

        seen_sigs = set(self.state.get("seen_signatures") or [])
        seen_phys = {_physical_config_signature(c.get("config") or {}) for c in cands.values()}
        valid_neighbors: list[dict[str, Any]] = []
        rnd = int(self.state.get("round", 0))

        for tag, nb_cfg in raw_proposals:
            sig = _config_signature(nb_cfg)
            psig = _physical_config_signature(nb_cfg)
            if sig in seen_sigs or psig in seen_phys:
                continue
            max_r = min(int(cap.max_regs_per_thread_hw), max(16, int(nb_cfg.get("max_regs_per_thread") or 128)))
            try:
                sc_nb = _synthesize_scaffold_with_overrides(
                    fam,
                    dev,
                    dtype=eff_dt,
                    backend=eff_backend,
                    include_launch_wrapper=True,
                    max_regs_per_thread=max_r,
                    config_overrides=nb_cfg,
                    fallback_dtype=dtype,
                    **shape_kw,
                )
            except ValueError:
                continue
            code_nb = sc_nb["code"]
            if eff_backend == "triton":
                try:
                    ast.parse(code_nb)
                except SyntaxError:
                    continue
            bs_nb = sc_nb["schedule_summary"]
            lp_nb = sc_nb["launch_plan"]
            pred_wall, smem_nb, regs_nb, feats_nb = _estimate_neighbor_metrics(
                fam, spec, dev, cap, eff_dt, bs_nb, lp_nb, nb_cfg, float(lp_nb["recommended_wall_us"])
            )
            if smem_nb > float(cap.max_smem_per_cta_kb) or regs_nb > int(cap.max_regs_per_thread_hw):
                continue
            occ_pct: float | None = None
            if cap.occupancy_model_supported:
                nw_nb = max(1, int(nb_cfg.get("num_warps") or 4))
                threads_cta = min(int(cap.max_threads_per_cta), nw_nb * int(cap.warp_size))
                occ = compute_sm_occupancy(max(1, regs_nb), threads_cta, max(0.0, smem_nb) * 1024.0, dev)
                res_ctas = occ.get("resident_ctas_per_sm")
                if res_ctas is not None and int(res_ctas) < 1:
                    continue
                raw_occ = occ.get("occupancy_pct")
                occ_pct = round(float(raw_occ), 2) if raw_occ is not None else None

            cid = f"nbr_r{rnd}_{tag}"
            suffix = 1
            while cid in cands or any(n["candidate_id"] == cid for n in valid_neighbors):
                suffix += 1
                cid = f"nbr_r{rnd}_{tag}_{suffix}"

            nb_entry: dict[str, Any] = {
                "candidate_id": cid,
                "parent_id": best_id,
                "strategy": f"surrogate_neighbor_{tag}",
                "backend": eff_backend,
                "launch_mode": str(nb_cfg.get("launch_mode") or lp_nb["recommended_regime"]),
                "predicted_wall_us": round(pred_wall, 4),
                "smem_kb": smem_nb,
                "regs_per_thread": regs_nb,
                "predicted_occupancy_pct": occ_pct,
                "stability": check_algebraic_stability("direct", _safe_stability_dtype(eff_dt)),
                "ast_valid": True,
                "static_audit": sc_nb["static_audit"],
                "config": nb_cfg,
                "config_signature": sig,
                "code": code_nb,
                "status": "pending",
                "explored_from": best_id,
                "neighbor_move": tag,
            }
            _attach_physical_features(nb_entry, *feats_nb)
            nb_entry["calibrated_pred_us"] = self._predict_calibrated_us(nb_entry)
            valid_neighbors.append(nb_entry)
            seen_sigs.add(sig)
            seen_phys.add(psig)

        valid_neighbors.sort(key=lambda c: (float(c["calibrated_pred_us"]), float(c.get("smem_kb", 0.0))))
        chosen = valid_neighbors[:max_to_add]
        for nb in chosen:
            self.state["candidates"][nb["candidate_id"]] = nb
            if nb["config_signature"] not in self.state["seen_signatures"]:
                self.state["seen_signatures"].append(nb["config_signature"])
        if chosen:
            self.save()
        return chosen

    def _update_stop_status(self) -> str:
        floor = float(self.state["model_floor_us"])
        best_us = self.state.get("best_measured_us")
        eff = (floor / float(best_us)) if (best_us is not None and float(best_us) > 0) else 0.0
        self.state["best_efficiency"] = round(min(1.0, eff), 4)
        if best_us is not None and eff >= float(self.state["target_efficiency"]):
            st = "STOP_NEAR_MODEL_FLOOR"
        elif int(self.state["round"]) >= int(self.state["max_rounds"]):
            st = "STOP_BUDGET_REACHED"
        elif int(self.state["rounds_without_improvement"]) >= int(self.state["patience"]):
            st = "STOP_DIMINISHING_RETURNS"
        else:
            st = "CONTINUE"
        self.state["stop_status"] = st
        return st

    def propose_next_batch(self, batch_size: int | None = None, explore_neighbors: bool = True) -> dict[str, Any]:
        options: dict[str, Any] = effective_settings("autoopt")
        batch_size = options["batch_size"] if batch_size is None else batch_size
        bsz = _strict_int(batch_size, "batch_size", min_val=1, max_val=16)
        _strict_bool(explore_neighbors, "explore_neighbors")
        pending = [c for c in self.state["candidates"].values() if c.get("status") == "pending"]
        explored_ids: list[str] = []
        if (
            explore_neighbors
            and str(self.state.get("stop_status")) == "CONTINUE"
            and self.state.get("best_candidate_id") is not None
            and len(pending) < bsz
        ):
            added = self._generate_surrogate_neighbors(bsz - len(pending))
            explored_ids = [c["candidate_id"] for c in added]
            pending = [c for c in self.state["candidates"].values() if c.get("status") == "pending"]

        for c in pending:
            c["calibrated_pred_us"] = self._predict_calibrated_us(c)
        pending.sort(key=lambda c: float(c["calibrated_pred_us"]))
        picked = pending[:bsz]
        return {
            "kind": "operator_autoopt_proposal",
            "round": int(self.state["round"]),
            "stop_status": str(self.state["stop_status"]),
            "calibration": self.state["calibration"],
            "proposed_candidates": picked,
            "explored_neighbor_ids": explored_ids,
            "n_pending_total": len(pending),
            "bench_harness_code": self.state["bench_harness_code"],
        }

    def record_trial(
        self,
        candidate_id: str,
        measured_us: float,
        *,
        parity_passed: bool = True,
        max_abs_diff: float | None = None,
        ptx_source: str | None = None,
        ptxas_log: str | None = None,
        sass_dump: str | None = None,
        ncu_csv: str | None = None,
        error_report: Mapping[str, Any] | None = None,
        bench_report: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        cid = str(candidate_id).strip()
        if cid not in self.state["candidates"]:
            raise ValueError(f"Unknown candidate_id {cid!r}; known: {sorted(self.state['candidates'])}")
        m_us = _strict_float(measured_us, "measured_us", min_val=0.0, exclusive_min=True)
        _strict_bool(parity_passed, "parity_passed")
        if max_abs_diff is not None:
            _strict_float(max_abs_diff, "max_abs_diff", min_val=0.0)

        cand = self.state["candidates"][cid]
        if cand.get("status") != "pending":
            raise ValueError(f"Candidate {cid!r} already recorded with status={cand.get('status')!r}; propose or mutate a new candidate")
        cand["status"] = "measured"
        cand["measured_us"] = m_us
        cand["parity_passed"] = parity_passed

        # Run evidence-driven mutation analysis
        mut = mutate_kernel_from_evidence(
            self.state["spec"],
            cand.get("config") or {},
            _resolve_gpu_from_state(self.state),
            dtype=str(self.state["dtype"]),
            floor_us=float(self.state["model_floor_us"]),
            measured_us=m_us,
            ptx_source=ptx_source,
            ptxas_log=ptxas_log,
            sass_dump=sass_dump,
            ncu_csv=ncu_csv,
            error_report=error_report,
            bench_report=bench_report if bench_report is not None else ({"verdict": "PARITY_FAILED"} if not parity_passed else None),
            target_efficiency=float(self.state["target_efficiency"]),
        )
        ptx_blocked = mut["verdict"] == "FIX_CORRECTNESS_FIRST" and any("PTX" in b for b in mut["forge_iteration"]["blockers"])

        self.state["round"] = int(self.state["round"]) + 1
        promoted = False
        prev_best = self.state.get("best_measured_us")
        if parity_passed and (not ptx_blocked) and (prev_best is None or m_us < float(prev_best) * 0.995):
            self.state["best_candidate_id"] = cid
            self.state["best_measured_us"] = m_us
            self.state["rounds_without_improvement"] = 0
            promoted = True
        else:
            self.state["rounds_without_improvement"] = int(self.state["rounds_without_improvement"]) + 1

        cand_feats = _extract_physical_features(cand)
        trial_entry: dict[str, Any] = {
            "round": int(self.state["round"]),
            "candidate_id": cid,
            "predicted_wall_us": float(cand["predicted_wall_us"]),
            "measured_us": m_us,
            "parity_passed": parity_passed,
            "ptx_blocked": ptx_blocked,
            "max_abs_diff": max_abs_diff,
            "promoted": promoted,
            "mutation_verdict": mut["verdict"],
            "applied_changes": mut["applied_changes"],
        }
        if cand_feats is not None:
            _attach_physical_features(trial_entry, *cand_feats)
        self.state["trials"].append(trial_entry)
        self._recompute_calibration()

        # Spawn concrete next-round mutated candidate if novel and not stopping
        spawned_id: str | None = None
        stop_st = self._update_stop_status()
        if stop_st == "CONTINUE" and mut["applied_changes"]:
            sig = str(mut["config_signature"])
            if sig not in self.state["seen_signatures"]:
                self.state["seen_signatures"].append(sig)
                spawned_id = f"mut_r{self.state['round']}_{cid}"
                spawned_cand: dict[str, Any] = {
                    "candidate_id": spawned_id,
                    "parent_id": cid,
                    "strategy": f"mutated_from_{cid}",
                    "backend": str(mut["mutated_config"].get("backend", cand.get("backend", "triton"))),
                    "launch_mode": str(mut["mutated_config"].get("launch_mode", cand.get("launch_mode", "cuda_graph_capture"))),
                    "predicted_wall_us": float(mut["predicted_wall_us"]),
                    "smem_kb": float(mut.get("smem_kb", cand.get("smem_kb", 16.0))),
                    "regs_per_thread": int(mut.get("regs_per_thread", mut["mutated_config"].get("max_regs_per_thread", cand.get("regs_per_thread", 64)))),
                    "stability": check_algebraic_stability("direct", _safe_stability_dtype(mut["mutated_config"].get("dtype") or self.state["dtype"])),
                    "ast_valid": True,
                    "config": mut["mutated_config"],
                    "config_signature": sig,
                    "mutation_rationale": mut["applied_changes"],
                    "code": mut["code"] if mut["code"] is not None else cand.get("code"),
                    "status": "pending",
                }
                m_feats = _extract_physical_features(mut)
                if m_feats is not None:
                    _attach_physical_features(spawned_cand, *m_feats)
                elif cand_feats is not None:
                    _attach_physical_features(spawned_cand, *cand_feats)
                self.state["candidates"][spawned_id] = spawned_cand

        self.save()
        return {
            "kind": "operator_autoopt_trial_result",
            "trial": trial_entry,
            "promoted": promoted,
            "best_candidate_id": self.state["best_candidate_id"],
            "best_measured_us": self.state["best_measured_us"],
            "best_efficiency": self.state["best_efficiency"],
            "calibration": self.state["calibration"],
            "spawned_candidate_id": spawned_id,
            "mutation_changes": mut["applied_changes"],
            "stop_status": stop_st,
        }

    def status(self) -> dict[str, Any]:
        best_id = self.state.get("best_candidate_id")
        best_cand = self.state["candidates"].get(best_id) if best_id else None
        base_us = float(self.state["baseline_wall_us"])
        best_us = self.state.get("best_measured_us")
        return {
            "kind": "operator_autoopt_status",
            "state_path": str(self.state_path),
            "gpu": self.state["gpu"],
            "dtype": self.state["dtype"],
            "round": int(self.state["round"]),
            "max_rounds": int(self.state["max_rounds"]),
            "stop_status": str(self.state["stop_status"]),
            "model_floor_us": float(self.state["model_floor_us"]),
            "baseline_wall_us": base_us,
            "best_candidate_id": best_id,
            "best_measured_us": best_us,
            "best_speedup_vs_baseline_x": round(base_us / float(best_us), 4) if (best_us and float(best_us) > 0) else None,
            "best_efficiency": float(self.state["best_efficiency"]),
            "calibration": self.state["calibration"],
            "n_candidates_total": len(self.state["candidates"]),
            "n_candidates_pending": sum(1 for c in self.state["candidates"].values() if c.get("status") == "pending"),
            "n_trials": len(self.state["trials"]),
            "accuracy_pareto_summary": self.state.get("accuracy_pareto_summary"),
            "winning_config": best_cand.get("config") if best_cand else None,
            "winning_code_available": bool(best_cand and best_cand.get("code")),
        }

    def export_winner(self, out_path: str | Path) -> dict[str, Any]:
        best_id = self.state.get("best_candidate_id")
        if not best_id:
            raise ValueError("No parity-verified winning candidate has been promoted yet")
        best_cand = self.state["candidates"][best_id]
        code = best_cand.get("code")
        if not code:
            raise ValueError(f"Winning candidate {best_id!r} has no generated kernel source code")
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(code), encoding="utf-8")
        return {"exported": True, "candidate_id": best_id, "path": str(p), "measured_us": best_cand.get("measured_us")}


publish_records("proofline.op_autoopt", OperatorOptSession)
