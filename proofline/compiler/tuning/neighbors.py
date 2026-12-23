"""Materialize the native search neighborhood using the configured code generators."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from typing import Any

from proofline._native import tuning
from proofline.compiler.forge.policy import TUNING, Tuning
from proofline.compiler.tuning.features import (
    _attach_physical_features,
    _estimate_neighbor_metrics,
)
from proofline.compiler.tuning.observations import Pending
from proofline.compiler.tuning.overrides import _synthesize_scaffold_with_overrides
from proofline.compiler.tuning.portfolio import _select_neighbors
from proofline.compiler.tuning.search import (
    _SCAFFOLD_KWARGS,
    _config_signature,
    _physical_config_signature,
    _resolve_gpu_from_state,
    _safe_stability_dtype,
)
from proofline.discovery.alg_discover import check_algebraic_stability
from proofline.hardware.arch_specs import ArchCapability, get_arch_capability
from proofline.hardware.devices import GPU


def _moves(
    family: str, seed: dict[str, Any], winner: Mapping[str, Any]
) -> Iterator[tuple[str, dict[str, Any]]]:
    policy: Tuning = TUNING["default"]
    matrix: bool = family in ("gemm", "fused_mlp", "moe")
    kind: tuning.Family = (
        tuning.Family.PRODUCTS
        if matrix
        else tuning.Family.ATTENTION
        if family == "attention"
        else tuning.Family.OTHER
    )
    fields: dict[tuning.Parameter, tuple[str, str]] = {
        tuning.Parameter.ROWS: ("BLOCK_M", "bm") if matrix else ("Br", "br"),
        tuning.Parameter.COLUMNS: ("BLOCK_N", "bn") if matrix else ("Bc", "bc"),
        tuning.Parameter.STAGES: ("num_stages", "st"),
        tuning.Parameter.WARPS: ("num_warps", "nw"),
        tuning.Parameter.SPLITS: ("split_k", "sk") if matrix else ("split_kv", "skv"),
        tuning.Parameter.REGISTERS: ("max_regs_per_thread", "reg"),
        tuning.Parameter.PERSISTENT: ("persistent", "persistent"),
        tuning.Parameter.FAST_MATH: ("fast_math_sfu", "fast_sfu"),
    }
    default_tile: int = 128 if matrix else 64
    moves: list[tuple[tuning.Parameter, int, bool]] = tuning.neighbors(
        kind,
        (
            int(seed.get(fields[tuning.Parameter.ROWS][0]) or default_tile),
            int(seed.get(fields[tuning.Parameter.COLUMNS][0]) or default_tile),
            int(seed.get("num_warps") or 4),
            int(seed.get("num_stages") or 2),
            int(seed.get(fields[tuning.Parameter.SPLITS][0]) or 1),
            int(
                seed.get("max_regs_per_thread")
                or winner.get("regs_per_thread")
                or default_tile
            ),
            bool(seed.get("persistent")),
            bool(seed.get("fast_math_sfu")),
        ),
        (
            policy.tiles if matrix else policy.attention_tiles,
            policy.warps,
            policy.stages,
            policy.split_k,
            policy.register_cliffs,
        ),
    )
    for knob, value, reset in moves:
        name, tag = fields[knob]
        flag: bool = knob in (tuning.Parameter.PERSISTENT, tuning.Parameter.FAST_MATH)
        configuration: dict[str, Any] = {**seed, name: bool(value) if flag else value}
        if reset:
            if knob == tuning.Parameter.SPLITS:
                configuration["persistent"] = False
            else:
                configuration["split_k"] = 1
        yield tag if flag else f"{tag}{value}", configuration


def generate_neighbors(
    state: dict[str, Any], pending: Pending, max_to_add: int
) -> list[dict[str, Any]]:
    """Materialize feasible neighbors without committing to the persisted catalog."""
    fit: tuning.Forecast = pending.forecast
    spec: dict[str, Any] = state.get("spec") or {}
    if str(spec.get("mode", "")).strip().lower() != "family":
        return []
    best_id: str | None = state.get("best_candidate_id")
    cands: dict[str, dict[str, Any]] = state.get("candidates") or {}
    if not best_id or best_id not in cands:
        return []

    dev: GPU = _resolve_gpu_from_state(state)
    cap: ArchCapability = get_arch_capability(dev)
    fam: str = str(spec["family"]).strip().lower()
    dtype: str = str(state["dtype"])
    shape_kw: dict[str, Any] = {k: v for k, v in spec.items() if k in _SCAFFOLD_KWARGS}

    winner: dict[str, Any] = cands[best_id]
    win_cfg: dict[str, Any] = dict(winner.get("config") or {})
    seed_cfg: dict[str, Any] = dict(win_cfg)
    # If winner is pytorch_eager, seed hardware knobs from best Triton candidate if available
    if str(seed_cfg.get("backend", "")) not in ("triton", "cuda"):
        triton_cands: list[dict[str, Any]] = [
            c for c in cands.values() if c.get("backend") == "triton"
        ]
        if triton_cands:
            triton_cands.sort(
                key=lambda c: float(
                    c.get("measured_us") or c.get("predicted_wall_us") or 1e18
                )
            )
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

    eff_backend: str = (
        str(seed_cfg.get("backend", "triton"))
        if seed_cfg.get("backend") in ("triton", "cuda")
        else "triton"
    )
    seed_cfg["backend"] = eff_backend
    eff_dt: str = str(seed_cfg.get("dtype") or dtype)
    seen_sigs: set[str] = set(state.get("seen_signatures") or [])
    seen_phys: set[str] = {
        _physical_config_signature(c.get("config") or {}) for c in cands.values()
    }
    valid_neighbors: list[dict[str, Any]] = []
    rnd: int = int(state.get("round", 0))

    for tag, nb_cfg in _moves(fam, seed_cfg, winner):
        sig: str = _config_signature(nb_cfg)
        psig: str = _physical_config_signature(nb_cfg)
        if sig in seen_sigs or psig in seen_phys:
            continue
        max_r: int = min(
            int(cap.max_regs_per_thread_hw),
            max(16, int(nb_cfg.get("max_regs_per_thread") or 128)),
        )
        try:
            sc_nb: dict[str, Any] = _synthesize_scaffold_with_overrides(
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
        code_nb: str = sc_nb["code"]
        if eff_backend == "triton":
            try:
                ast.parse(code_nb)
            except SyntaxError:
                continue
        bs_nb: dict[str, Any] = sc_nb["schedule_summary"]
        lp_nb: dict[str, Any] = sc_nb["launch_plan"]
        pred_wall, smem_nb, regs_nb, feats_nb = _estimate_neighbor_metrics(
            fam,
            spec,
            dev,
            cap,
            eff_dt,
            bs_nb,
            lp_nb,
            nb_cfg,
            float(lp_nb["recommended_wall_us"]),
        )
        cid: str = f"nbr_r{rnd}_{tag}"
        suffix: int = 1
        while cid in cands or any(n["candidate_id"] == cid for n in valid_neighbors):
            suffix += 1
            cid = f"nbr_r{rnd}_{tag}_{suffix}"

        nb_entry: dict[str, Any] = {
            "candidate_id": cid,
            "parent_id": best_id,
            "strategy": f"surrogate_neighbor_{tag}",
            "backend": eff_backend,
            "launch_mode": str(
                nb_cfg.get("launch_mode") or lp_nb["recommended_regime"]
            ),
            "predicted_wall_us": round(pred_wall, 4),
            "smem_kb": smem_nb,
            "regs_per_thread": regs_nb,
            "stability": check_algebraic_stability(
                "direct", _safe_stability_dtype(eff_dt)
            ),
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
        nb_entry["calibrated_pred_us"] = fit.predict(pending.bind(nb_entry))
        valid_neighbors.append(nb_entry)
        seen_sigs.add(sig)
        seen_phys.add(psig)
    return _select_neighbors(valid_neighbors, dev, max_to_add)
