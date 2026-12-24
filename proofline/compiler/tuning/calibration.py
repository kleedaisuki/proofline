"""Calibration for op_autoopt."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

from proofline._compat import publish_records
from proofline._native import calibration as _native_cal
from proofline._native import launch
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.compiler.forge.policy import TUNING
from proofline.compiler.tuning.features import _extract_physical_features
from proofline.hardware.memory_tier import (
    CacheRegime,
    MemoryTier,
    default_unified_l1_smem_bytes,
)

LaunchRegimeName = Literal["graph_replay", "eager_host", "eager_triton_python"]
DecisionActionName = Literal["accept", "probe_recommended", "reject"]

_TIER_CLASS_INDEX: dict[str, int] = {
    "on_chip_local": 0,
    "shared_cache": 1,
    "main_memory": 2,
    "host_interconnect": 3,
}
_HAS_NATIVE_KTIER: bool = all(
    hasattr(_native_cal, name)
    for name in (
        "LaunchRegime",
        "DecisionAction",
        "StepDemand",
        "ProgramDemand",
        "FitOptions",
        "CalibratedProfile",
        "predict",
        "compare",
        "fit_log_map",
        "group_loo_mape",
    )
)


class MultiFactorCalibrator:
    """Native 4-factor physical latency calibrator (zero NumPy).

    Fits bounded non-negative multipliers `(a_compute, a_memory, a_l2, a_launch)` via
    regularized coordinate descent minimizing relative squared error with shrinkage toward `(1, 1, 1, 1)`:

        hat_T = max(a_compute * t_compute, a_memory * t_memory + a_l2 * t_l2) + a_launch * t_launch
    """

    FACTOR_NAMES: tuple[str, ...] = ("a_compute", "a_memory", "a_l2", "a_launch")

    def __init__(
        self,
        *,
        reg_lambda: float | None = None,
        bounds: tuple[float, float] | None = None,
        max_iters: int | None = None,
        tol: float | None = None,
        factors: Mapping[str, float] | Sequence[float] | None = None,
    ) -> None:
        policy = TUNING["default"]
        if reg_lambda is None:
            reg_lambda = policy.regularization
        if bounds is None:
            bounds = policy.factor_bounds
        if max_iters is None:
            max_iters = policy.max_iterations
        if tol is None:
            tol = policy.tolerance
        self.reg_lambda = _strict_float(reg_lambda, "reg_lambda", min_val=0.0)
        if not isinstance(bounds, Sequence) or len(bounds) != 2:
            raise ValueError("bounds must be a 2-tuple (low, high)")
        lo = _strict_float(bounds[0], "bounds[0]", min_val=0.0)
        hi = _strict_float(bounds[1], "bounds[1]", min_val=lo)
        self.bounds: tuple[float, float] = (lo, hi)
        self.max_iters = _strict_int(max_iters, "max_iters", min_val=1, max_val=2000)
        self.tol = _strict_float(tol, "tol", min_val=0.0)
        anchor = max(lo, min(hi, 1.0))
        self._a: list[float] = [anchor, anchor, anchor, anchor]
        if factors is not None:
            self._set_factors(factors)

    def _set_factors(self, factors: Mapping[str, float] | Sequence[float]) -> None:
        lo, hi = self.bounds
        if isinstance(factors, Mapping):
            vals = [float(factors.get(name, 1.0)) for name in self.FACTOR_NAMES]
        elif isinstance(factors, Sequence) and not isinstance(factors, (str, bytes)) and len(factors) == 4:
            vals = [float(v) for v in factors]
        else:
            raise ValueError(
                "factors must be a 4-element sequence or mapping with keys a_compute/a_memory/a_l2/a_launch"
            )
        for idx, v in enumerate(vals):
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"factor {self.FACTOR_NAMES[idx]} must be finite >= 0, got {v!r}")
            self._a[idx] = max(lo, min(hi, v))

    @property
    def factors(self) -> dict[str, float]:
        return {name: round(self._a[i], 4) for i, name in enumerate(self.FACTOR_NAMES)}

    @property
    def factors_tuple(self) -> tuple[float, float, float, float]:
        return (self._a[0], self._a[1], self._a[2], self._a[3])

    @staticmethod
    def _eval_vec(a: Sequence[float], tc: float, tm: float, tl2: float, tl: float) -> float:
        return launch.predict(a, (tc, tm, tl2, tl))

    def predict(self, features: Mapping[str, Any] | Sequence[float]) -> float:
        parsed = _extract_physical_features(features)
        if parsed is None:
            raise ValueError(
                "features must provide non-negative finite (t_compute_us, t_memory_us, t_l2_us, t_launch_us)"
            )
        tc, tm, tl2, tl = parsed
        return float(self._eval_vec(self._a, tc, tm, tl2, tl))

    @staticmethod
    def _parse_samples(
        samples: Sequence[Mapping[str, Any] | tuple[Any, float]],
    ) -> list[tuple[float, float, float, float, float]]:
        parsed: list[tuple[float, float, float, float, float]] = []
        for s in samples:
            if isinstance(s, Mapping):
                feats = _extract_physical_features(s)
                y_raw = s.get("measured_us", s.get("y"))
            elif isinstance(s, Sequence) and not isinstance(s, (str, bytes)) and len(s) == 2:
                feats = _extract_physical_features(s[0])
                y_raw = s[1]
            else:
                raise ValueError(f"Unsupported calibration sample format: {s!r}")
            if feats is None:
                raise ValueError(f"Calibration sample missing valid 4-factor physical features: {s!r}")
            y = _strict_float(y_raw, "measured_us", min_val=0.0, exclusive_min=True)
            parsed.append((feats[0], feats[1], feats[2], feats[3], y))
        return parsed

    def _options(self) -> tuple[float, float, float, float, int]:
        return (*self.bounds, self.reg_lambda, self.tol, self.max_iters)

    def fit(self, samples: Sequence[Mapping[str, Any] | tuple[Any, float]]) -> dict[str, Any]:
        data = self._parse_samples(samples)
        lo, hi = self.bounds
        anchor = max(lo, min(hi, 1.0))
        if not data:
            self._a = [anchor, anchor, anchor, anchor]
            return {
                "factors": self.factors,
                "n_samples": 0,
                "train_mape_pct": None,
                "objective": 0.0,
                "converged": True,
                "iters": 0,
            }

        self._a, best_obj, best_iters, best_conv = launch.fit(data, self._options())
        errs = [
            abs(self._eval_vec(self._a, tc, tm, tl2, tl) - y) / max(y, 1e-9) * 100.0
            for tc, tm, tl2, tl, y in data
        ]
        return {
            "factors": self.factors,
            "n_samples": len(data),
            "train_mape_pct": round(float(statistics.mean(errs)), 2),
            "objective": round(float(best_obj), 6),
            "converged": bool(best_conv),
            "iters": int(best_iters),
        }

    def loo_mape(self, samples: Sequence[Mapping[str, Any] | tuple[Any, float]]) -> float | None:
        data = self._parse_samples(samples)
        n = len(data)
        if n < 2:
            return None
        return round(launch.loo_mape(data, self._options()), 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reg_lambda": self.reg_lambda,
            "bounds": [self.bounds[0], self.bounds[1]],
            "max_iters": self.max_iters,
            "tol": self.tol,
            "factors": self.factors,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MultiFactorCalibrator":
        policy = TUNING["default"]
        b_raw = data.get("bounds", policy.factor_bounds)
        return cls(
            reg_lambda=float(data.get("reg_lambda", policy.regularization)),
            bounds=(float(b_raw[0]), float(b_raw[1])),
            max_iters=int(data.get("max_iters", policy.max_iterations)),
            tol=float(data.get("tol", policy.tolerance)),
            factors=data.get("factors"),
        )


publish_records("proofline.op_autoopt", MultiFactorCalibrator)


# --- Phase 2C: Unified K-Tier Physics-Grounded L2 Calibrator & Tri-State Selector ---


@dataclass(frozen=True, slots=True)
class StepDemand:
    """Per-kernel-launch physical demand decomposed across compute, K-tier memory classes,
    hit-weighted latency span, split-K reduction, and launch regime overhead."""

    t_compute_us: float = 0.0
    tier_t_us: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    t_span_us: float = 0.0
    t_reduction_us: float = 0.0
    launches: float = 1.0
    launch_base_us: float = 1.0
    triton_wrapper_us: float = 0.0
    regime: LaunchRegimeName = "graph_replay"


@dataclass(frozen=True, slots=True)
class ProgramDemand:
    """Multi-step program evaluated sequentially per launch (never aggregate-before-overlap)."""

    steps: tuple[StepDemand, ...]
    group_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.steps, tuple):
            object.__setattr__(self, "steps", tuple(self.steps))


@dataclass(frozen=True, slots=True)
class FitOptions:
    """Hyperparameters for the 5-DOF Log-MAP K-tier calibrator."""

    reg_lambda: float = 0.03
    p_cm: float = 2.0
    p_mem: float = 8.0
    theta_min: float = -1.5
    theta_max: float = 1.5
    span_min: float = -2.5
    span_max: float = 1.5
    max_iterations: int = 80
    tolerance: float = 1e-7
    paired_corr_scale: float = 1.1


@dataclass(frozen=True, slots=True)
class PredictionResult:
    us: float
    log_sigma: float
    log_grad: tuple[float, float, float, float, float]


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    pred_speedup: float
    log_margin: float
    paired_log_sigma: float
    effective_min_gain: float
    action: DecisionActionName


def gpu_memory_tiers(gpu: Any, *, include_host_spill: bool = False) -> tuple[MemoryTier, ...]:
    """Resolve a unified K-tier MemoryTier tuple from a GPU/device object."""
    if hasattr(gpu, "memory_hierarchy") and callable(gpu.memory_hierarchy):
        return tuple(gpu.memory_hierarchy(include_host_spill=include_host_spill))
    explicit = getattr(gpu, "memory_tiers", None)
    if explicit:
        return tuple(explicit)
    sm_count = max(1, int(getattr(gpu, "sm_count", 1) or 1))
    arch = str(getattr(gpu, "arch", "generic") or "generic").lower()
    smem_kb = float(getattr(gpu, "smem_per_sm_kb", 0.0) or 0.0)
    sm_sram_bytes = float(getattr(gpu, "sm_sram_bytes", 0.0) or 0.0)
    unified_kb = float(getattr(gpu, "unified_l1_smem_per_sm_kb", 0.0) or 0.0)
    regfile_kb = float(getattr(gpu, "regfile_per_sm_kb", 256.0) or 0.0)
    tmem_kb = float(getattr(gpu, "tmem_per_sm_kb", 0.0) or 0.0)
    l1_smem = max(
        unified_kb * 1024.0,
        default_unified_l1_smem_bytes(arch, smem_kb * 1024.0, sm_sram_bytes),
    )
    on_chip = l1_smem + regfile_kb * 1024.0 + tmem_kb * 1024.0
    cluster_size = max(1.0, float(getattr(gpu, "cluster_max_sms", 1) or 1))
    l2_bytes = float(getattr(gpu, "sram_bytes", 0.0) or 0.0)
    hbm_bw = float(getattr(gpu, "BW", 0.0) or 0.0)
    l2_bw_gbs = getattr(gpu, "l2_bw_gbs", None)
    l2_bw = float(l2_bw_gbs) * 1e9 if (l2_bw_gbs is not None and float(l2_bw_gbs) > 0.0) else (
        max(hbm_bw * 2.5, 1.0) if hbm_bw > 0.0 else 0.0
    )
    vram_gb = float(getattr(gpu, "vram_gb", 0.0) or 0.0)
    hbm_bytes = vram_gb * float(1024**3) if vram_gb > 0.0 else math.inf
    q_half = float(getattr(gpu, "q_half_bytes", 0.0) or 0.0)
    host_bw = float(getattr(gpu, "host_bw_gbs", 0.0) or 0.0) * 1e9

    tiers: list[MemoryTier] = []
    if on_chip > 0.0:
        tiers.append(
            MemoryTier(
                level_name="sm_onchip",
                capacity_per_domain_bytes=on_chip,
                bandwidth_bps=0.0,
                num_domains=sm_count,
                inclusive_with_inner=False,
                peer_group_size=cluster_size,
                persists_across_launches=False,
                non_inclusive_storage=True,
                tier_class="on_chip_local",
                latency_s=25e-9,
                q_half_bytes=0.0,
                sub_ports_per_domain=1,
            )
        )
    if l2_bytes > 0.0:
        tiers.append(
            MemoryTier(
                level_name="l2",
                capacity_per_domain_bytes=l2_bytes,
                bandwidth_bps=l2_bw,
                num_domains=1,
                inclusive_with_inner=False,
                peer_group_size=1.0,
                persists_across_launches=True,
                non_inclusive_storage=False,
                tier_class="shared_cache",
                latency_s=120e-9,
                q_half_bytes=0.0,
                sub_ports_per_domain=sm_count,
            )
        )
    tiers.append(
        MemoryTier(
            level_name="hbm",
            capacity_per_domain_bytes=hbm_bytes,
            bandwidth_bps=hbm_bw,
            num_domains=1,
            inclusive_with_inner=False,
            peer_group_size=1.0,
            persists_across_launches=True,
            non_inclusive_storage=False,
            tier_class="main_memory",
            latency_s=300e-9,
            q_half_bytes=q_half,
            sub_ports_per_domain=1,
        )
    )
    if include_host_spill and host_bw > 0.0:
        tiers.append(
            MemoryTier(
                level_name="host",
                capacity_per_domain_bytes=math.inf,
                bandwidth_bps=host_bw,
                num_domains=1,
                inclusive_with_inner=False,
                peer_group_size=1.0,
                persists_across_launches=True,
                non_inclusive_storage=False,
                tier_class="host_interconnect",
                latency_s=1.5e-6,
                q_half_bytes=0.0,
                sub_ports_per_domain=1,
            )
        )
    return tuple(tiers)


def step_from_hierarchy(
    tiers: Sequence[MemoryTier],
    *,
    t_compute_us: float,
    requested_bytes: float,
    step_working_set_bytes: float,
    program_working_set_bytes: float | None = None,
    active_units: float = 0.0,
    launches: float = 1.0,
    launch_base_us: float = 1.0,
    k_steps: float = 0.0,
    streams: float = 1.0,
    grid_waves: float = 1.0,
    hong_kung_outer_bytes: float = 0.0,
    t_reduction_us: float = 0.0,
    triton_wrapper_us: float = 0.0,
    regime: LaunchRegimeName = "graph_replay",
    cache_regime: CacheRegime = "warm",
    kappa: float = 4.0,
) -> StepDemand:
    """Build a K-tier StepDemand directly from a unified MemoryTier sequence.

    Mirrors C++ `proofline::calibration::step_from_hierarchy` bit-for-bit across
    GPUs, Apple Silicon unified-memory SLCs, and multi-level CPU cache hierarchies.
    """
    t_comp = max(0.0, float(t_compute_us))
    t_red = max(0.0, float(t_reduction_us))
    n_launch = max(0.0, float(launches))
    l_base = max(0.0, float(launch_base_us))
    t_wrap = max(0.0, float(triton_wrapper_us))
    if not tiers or requested_bytes <= 0.0:
        return StepDemand(
            t_compute_us=t_comp,
            tier_t_us=(0.0, 0.0, 0.0, 0.0),
            t_span_us=0.0,
            t_reduction_us=t_red,
            launches=n_launch,
            launch_base_us=l_base,
            triton_wrapper_us=t_wrap,
            regime=regime,
        )

    prog_ws = (
        float(step_working_set_bytes)
        if program_working_set_bytes is None
        else float(program_working_set_bytes)
    )
    step_ws = float(step_working_set_bytes)

    persistent_cap: list[float] = []
    prev_cap = 0.0
    prev_domains = 1
    for j, t in enumerate(tiers):
        p = max(1, int(t.num_domains))
        c = (
            (float(t.capacity_per_domain_bytes) if math.isfinite(t.capacity_per_domain_bytes) else math.inf)
            if (t.persists_across_launches and t.capacity_per_domain_bytes > 0.0)
            else 0.0
        )
        if j == 0:
            cur = c
        else:
            fan_in = math.ceil(prev_domains / p)
            inner = fan_in * prev_cap
            if not t.persists_across_launches:
                cur = inner
            elif not t.inclusive_with_inner:
                cur = c + inner
            else:
                cur = max(c, inner)
        persistent_cap.append(cur)
        prev_cap = cur
        prev_domains = p

    k_exp = float(kappa) if (math.isfinite(kappa) and kappa > 0.0) else 4.0

    def _hit_prob(ws: float, cap: float) -> float:
        if ws <= 0.0 or not math.isfinite(cap) or cap <= 0.0:
            return 1.0 if math.isinf(cap) else 0.0
        ratio = ws / cap
        if ratio > 1e6:
            return 0.0
        return 1.0 / (1.0 + (ratio**k_exp))

    tier_t = [0.0, 0.0, 0.0, 0.0]
    traffic_in = max(0.0, float(requested_bytes))
    remaining_prob = 1.0
    weighted_lat_s = 0.0
    n_tiers = len(tiers)

    for l, tier in enumerate(tiers):
        cls_idx = _TIER_CLASS_INDEX[tier.tier_class]
        total_ports = float(max(1, int(tier.num_domains)) * max(1, int(tier.sub_ports_per_domain)))
        act_frac = (
            max(1.0 / total_ports, min(1.0, float(active_units) / total_ports))
            if active_units > 0.0
            else 1.0
        )
        if tier.bandwidth_bps > 0.0 and math.isfinite(tier.bandwidth_bps) and traffic_in > 0.0:
            bw_eff = float(tier.bandwidth_bps) * act_frac
            sat_us = (
                (float(tier.q_half_bytes) / float(tier.bandwidth_bps)) * 1e6 * remaining_prob
                if (tier.q_half_bytes > 0.0 and math.isfinite(tier.q_half_bytes))
                else 0.0
            )
            t_tier_us = sat_us + (traffic_in / bw_eff) * 1e6
            if t_tier_us > tier_t[cls_idx]:
                tier_t[cls_idx] = t_tier_us

        h_l = 0.0
        if l + 1 < n_tiers and tier.persists_across_launches:
            agg_cap = (
                float(max(1, int(tier.num_domains))) * persistent_cap[l]
                if math.isfinite(persistent_cap[l])
                else math.inf
            )
            if cache_regime == "warm":
                h_l = 0.5 * _hit_prob(prog_ws, agg_cap) + 0.5 * _hit_prob(step_ws, agg_cap)
            else:
                h_l = 0.0
        elif l + 1 == n_tiers:
            h_l = 1.0

        served_here = remaining_prob * h_l
        if tier.latency_s > 0.0 and math.isfinite(tier.latency_s):
            weighted_lat_s += served_here * float(tier.latency_s)
        remaining_prob *= 1.0 - h_l

        if l + 1 < n_tiers:
            next_q = traffic_in * (1.0 - h_l)
            if tiers[l + 1].tier_class == "main_memory" and hong_kung_outer_bytes > 0.0:
                hk_floor = (
                    float(hong_kung_outer_bytes)
                    if cache_regime == "cold"
                    else float(hong_kung_outer_bytes) * (1.0 - h_l)
                )
                next_q = max(next_q, hk_floor)
            traffic_in = next_q

    t_span = 0.0
    if k_steps > 0.0 and weighted_lat_s > 0.0:
        t_span = (float(k_steps) * weighted_lat_s * 1e6) / (
            max(1.0, float(streams)) * max(1.0, float(grid_waves))
        )

    return StepDemand(
        t_compute_us=t_comp,
        tier_t_us=(tier_t[0], tier_t[1], tier_t[2], tier_t[3]),
        t_span_us=t_span,
        t_reduction_us=t_red,
        launches=n_launch,
        launch_base_us=l_base,
        triton_wrapper_us=t_wrap,
        regime=regime,
    )


def _lp_norm(vals: Sequence[float], p: float) -> float:
    max_v = max(vals, default=0.0)
    if max_v <= 0.0:
        return 0.0
    if p >= 50.0:
        return max_v
    acc = 0.0
    for v in vals:
        if v > 0.0:
            acc += (v / max_v) ** p
    return max_v * (acc ** (1.0 / p))


def _validate_step(st: StepDemand) -> None:
    for name, v in (
        ("t_compute_us", st.t_compute_us),
        ("t_span_us", st.t_span_us),
        ("t_reduction_us", st.t_reduction_us),
        ("launches", st.launches),
        ("launch_base_us", st.launch_base_us),
        ("triton_wrapper_us", st.triton_wrapper_us),
    ):
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"StepDemand.{name} must be finite and nonnegative, got {v!r}")
    if len(st.tier_t_us) != 4 or any(not math.isfinite(v) or v < 0.0 for v in st.tier_t_us):
        raise ValueError(f"StepDemand.tier_t_us must be 4 finite nonnegative floats, got {st.tier_t_us!r}")


def _eval_step_py(
    theta: Sequence[float], p_cm: float, p_mem: float, st: StepDemand
) -> tuple[float, tuple[float, float, float, float, float]]:
    a_comp = math.exp(theta[0])
    a_dram = math.exp(theta[1])
    a_l2 = math.exp(theta[2])
    a_launch = math.exp(theta[3])
    a_span = math.exp(theta[4])

    tc = a_comp * max(0.0, st.t_compute_us)
    t_oc = max(0.0, st.tier_t_us[0])
    t_l2 = a_l2 * max(0.0, st.tier_t_us[1])
    t_dr = a_dram * max(0.0, st.tier_t_us[2])
    t_ho = a_dram * max(0.0, st.tier_t_us[3])
    ts = a_span * max(0.0, st.t_span_us)

    tm = _lp_norm((t_oc, t_l2, t_dr, t_ho), p_mem)
    dtm_d1 = 0.0
    dtm_d2 = 0.0
    if tm > 0.0:
        if p_mem >= 50.0:
            if t_dr >= tm * (1.0 - 1e-12) or t_ho >= tm * (1.0 - 1e-12):
                dtm_d1 = tm
            elif t_l2 >= tm * (1.0 - 1e-12):
                dtm_d2 = tm
        else:
            inv_tm = 1.0 / tm
            w_dr = ((t_dr * inv_tm) ** p_mem if t_dr > 0.0 else 0.0) + (
                (t_ho * inv_tm) ** p_mem if t_ho > 0.0 else 0.0
            )
            w_l2 = (t_l2 * inv_tm) ** p_mem if t_l2 > 0.0 else 0.0
            dtm_d1 = tm * w_dr
            dtm_d2 = tm * w_l2

    tb = _lp_norm((tc, tm, ts), p_cm)
    w_c = w_m = w_s = 0.0
    if tb > 0.0:
        if p_cm >= 50.0:
            if tc >= tb * (1.0 - 1e-12):
                w_c = 1.0
            elif tm >= tb * (1.0 - 1e-12):
                w_m = 1.0
            else:
                w_s = 1.0
        else:
            inv_tb = 1.0 / tb
            w_c = (tc * inv_tb) ** p_cm if tc > 0.0 else 0.0
            w_m = (tm * inv_tb) ** p_cm if tm > 0.0 else 0.0
            w_s = (ts * inv_tb) ** p_cm if ts > 0.0 else 0.0

    launch_scaled = a_launch * max(0.0, st.launches) * max(0.0, st.launch_base_us)
    us = tb + launch_scaled + max(0.0, st.triton_wrapper_us) + max(0.0, st.t_reduction_us)
    d0 = tb * w_c
    d1 = (tb * w_m * (dtm_d1 / tm)) if tm > 0.0 else 0.0
    d2 = (tb * w_m * (dtm_d2 / tm)) if tm > 0.0 else 0.0
    d3 = launch_scaled
    d4 = tb * w_s
    return us, (d0, d1, d2, d3, d4)


def _solve_5x5(mat: Sequence[float], rhs: Sequence[float]) -> list[float] | None:
    a = list(mat)
    b = list(rhs)
    for col in range(5):
        pivot = col
        max_val = abs(a[col * 5 + col])
        for row in range(col + 1, 5):
            val = abs(a[row * 5 + col])
            if val > max_val:
                max_val = val
                pivot = row
        if not (max_val > 1e-18 and math.isfinite(max_val)):
            return None
        if pivot != col:
            for k in range(col, 5):
                a[col * 5 + k], a[pivot * 5 + k] = a[pivot * 5 + k], a[col * 5 + k]
            b[col], b[pivot] = b[pivot], b[col]
        diag = a[col * 5 + col]
        for row in range(col + 1, 5):
            factor = a[row * 5 + col] / diag
            a[row * 5 + col] = 0.0
            for k in range(col + 1, 5):
                a[row * 5 + k] -= factor * a[col * 5 + k]
            b[row] -= factor * b[col]
    x = [0.0] * 5
    for i in range(4, -1, -1):
        s = b[i]
        for k in range(i + 1, 5):
            s -= a[i * 5 + k] * x[k]
        xi = s / a[i * 5 + i]
        if not math.isfinite(xi):
            return None
        x[i] = xi
    return x


def _invert_5x5_spd(h: Sequence[float]) -> list[float]:
    inv = [0.0] * 25
    for col in range(5):
        e = [0.0] * 5
        e[col] = 1.0
        sol = _solve_5x5(h, e)
        if sol is None:
            fallback = [0.0] * 25
            for d in range(5):
                diag = h[d * 5 + d]
                fallback[d * 5 + d] = (1.0 / diag) if diag > 1e-12 else 0.0
            return fallback
        for row in range(5):
            inv[row * 5 + col] = sol[row]
    return inv


def _quad_form(g: Sequence[float], cov: Sequence[float]) -> float:
    acc = 0.0
    for i in range(5):
        row = 0.0
        for j in range(5):
            row += cov[i * 5 + j] * g[j]
        acc += g[i] * row
    return max(0.0, acc)


def _predict_py(
    theta: Sequence[float],
    cov: Sequence[float],
    p_cm: float,
    p_mem: float,
    sigma_res: float,
    program: ProgramDemand,
) -> PredictionResult:
    total_us = 0.0
    d_total = [0.0, 0.0, 0.0, 0.0, 0.0]
    for st in program.steps:
        _validate_step(st)
        us, d_st = _eval_step_py(theta, p_cm, p_mem, st)
        total_us += us
        for k in range(5):
            d_total[k] += d_st[k]
    if total_us > 1e-12:
        log_grad = tuple(d / total_us for d in d_total)
    else:
        log_grad = (0.0, 0.0, 0.0, 0.0, 0.0)
    var_ep = _quad_form(log_grad, cov)
    log_sigma = math.sqrt(max(0.0, var_ep + sigma_res * sigma_res))
    return PredictionResult(
        us=total_us,
        log_sigma=log_sigma,
        log_grad=(log_grad[0], log_grad[1], log_grad[2], log_grad[3], log_grad[4]),
    )


def _fit_log_map_py(
    programs: Sequence[ProgramDemand],
    observed_us: Sequence[float],
    options: FitOptions,
    *,
    compute_group_loo: bool = True,
) -> dict[str, Any]:
    if len(programs) != len(observed_us):
        raise ValueError("programs and observed_us must have equal length")
    n = len(programs)
    lo = [
        options.theta_min,
        options.theta_min,
        options.theta_min,
        options.theta_min,
        options.span_min,
    ]
    hi = [
        options.theta_max,
        options.theta_max,
        options.theta_max,
        options.theta_max,
        options.span_max,
    ]
    groups: dict[str, list[int]] = {}
    obs_list: list[float] = []
    for i, (prog, y_raw) in enumerate(zip(programs, observed_us)):
        for st in prog.steps:
            _validate_step(st)
        y = _strict_float(y_raw, "observed_us", min_val=0.0, exclusive_min=True)
        obs_list.append(y)
        gkey = prog.group_id if prog.group_id else f"#{i}"
        groups.setdefault(gkey, []).append(i)

    theta = [max(lo[d], min(hi[d], 0.0)) for d in range(5)]
    zero_cov = [0.0] * 25
    if n == 0:
        return {
            "theta": theta,
            "cov": zero_cov,
            "sigma_res": 0.1533,
            "n_samples": 0,
            "n_groups": 0,
            "train_mape_pct": 0.0,
            "group_loo_mape_pct": 0.0,
            "converged": True,
            "iterations": 0,
        }

    inv_n = 1.0 / float(n)

    def _eval_obj(th: Sequence[float]) -> tuple[float, list[float], list[float], float]:
        grad = [0.0] * 5
        jtj = [0.0] * 25
        sse_log = 0.0
        for prog, y in zip(programs, obs_list):
            pred = _predict_py(th, zero_cov, options.p_cm, options.p_mem, 0.0, prog)
            r = math.log(max(pred.us, 1e-12) / y)
            sse_log += r * r
            g = pred.log_grad
            for a in range(5):
                grad[a] += 2.0 * inv_n * r * g[a]
                for b in range(5):
                    jtj[a * 5 + b] += g[a] * g[b]
        pen = 0.0
        for a in range(5):
            pen += th[a] * th[a]
            grad[a] += 2.0 * options.reg_lambda * th[a]
        obj = inv_n * sse_log + options.reg_lambda * pen
        return obj, grad, jtj, sse_log

    damping = 1e-3
    cur_obj, grad, jtj, cur_sse = _eval_obj(theta)
    converged = False
    iterations = 0

    for it in range(options.max_iterations):
        iterations = it + 1
        hess = [0.0] * 25
        rhs = [-0.5 * grad[a] for a in range(5)]
        for a in range(5):
            for b in range(5):
                hess[a * 5 + b] = inv_n * jtj[a * 5 + b]
            hess[a * 5 + a] += options.reg_lambda + damping
        step = _solve_5x5(hess, rhs)
        if step is None:
            damping *= 10.0
            continue
        accepted = False
        max_delta = 0.0
        alpha = 1.0
        while alpha >= 1e-4:
            cand = [max(lo[d], min(hi[d], theta[d] + alpha * step[d])) for d in range(5)]
            delta = max(abs(cand[d] - theta[d]) for d in range(5))
            next_obj, next_grad, next_jtj, next_sse = _eval_obj(cand)
            if next_obj <= cur_obj + 1e-12:
                theta = cand
                cur_obj, grad, jtj, cur_sse = next_obj, next_grad, next_jtj, next_sse
                max_delta = delta
                damping = max(1e-6, damping * 0.3)
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            damping *= 10.0
            if damping > 1e6:
                break
            continue
        if max_delta <= options.tolerance:
            converged = True
            break

    h_lap = list(jtj)
    for d in range(5):
        h_lap[d * 5 + d] += float(n) * options.reg_lambda + 1e-9
    h_inv = _invert_5x5_spd(h_lap)
    d_eff = sum(jtj[i * 5 + j] * h_inv[j * 5 + i] for i in range(5) for j in range(5))
    dof_denom = max(1.0, float(n) - min(d_eff, float(n) - 1.0))
    sigma2 = cur_sse / dof_denom
    sigma_res = math.sqrt(max(1e-6, sigma2))
    cov = [sigma2 * v for v in h_inv]

    train_mape = (
        sum(
            abs(_predict_py(theta, cov, options.p_cm, options.p_mem, sigma_res, prog).us - y)
            / y
            * 100.0
            for prog, y in zip(programs, obs_list)
        )
        * inv_n
    )

    group_loo = 0.0
    if compute_group_loo and len(groups) >= 2:
        loo_ape_sum = 0.0
        loo_sse = 0.0
        for gkey, test_idxs in groups.items():
            tr_p = [programs[idx] for k, idxs in groups.items() if k != gkey for idx in idxs]
            tr_y = [obs_list[idx] for k, idxs in groups.items() if k != gkey for idx in idxs]
            fold = _fit_log_map_py(tr_p, tr_y, options, compute_group_loo=False)
            for idx in test_idxs:
                pred = _predict_py(
                    fold["theta"], fold["cov"], options.p_cm, options.p_mem, fold["sigma_res"], programs[idx]
                )
                loo_ape_sum += abs(pred.us - obs_list[idx]) / obs_list[idx] * 100.0
                r = math.log(max(pred.us, 1e-12) / obs_list[idx])
                loo_sse += r * r
        group_loo = loo_ape_sum * inv_n
        if len(groups) >= 4:
            loo_sigma2 = loo_sse * inv_n
            ratio = (loo_sigma2 / sigma2) if sigma2 > 1e-12 else 1.0
            sigma_res = math.sqrt(max(1e-6, loo_sigma2))
            cov = [c * ratio for c in cov]

    return {
        "theta": theta,
        "cov": cov,
        "sigma_res": sigma_res,
        "n_samples": n,
        "n_groups": len(groups),
        "train_mape_pct": train_mape,
        "group_loo_mape_pct": group_loo,
        "converged": converged,
        "iterations": iterations,
    }


def _to_native_regime(regime: LaunchRegimeName) -> Any:
    if regime == "eager_host":
        return _native_cal.LaunchRegime.EagerHost
    if regime == "eager_triton_python":
        return _native_cal.LaunchRegime.EagerTritonPython
    return _native_cal.LaunchRegime.GraphReplay


def _from_native_action(action: Any) -> DecisionActionName:
    if action == _native_cal.DecisionAction.Accept:
        return "accept"
    if action == _native_cal.DecisionAction.ProbeRecommended:
        return "probe_recommended"
    return "reject"


def _to_native_program(program: ProgramDemand) -> Any:
    steps = [
        _native_cal.StepDemand(
            st.t_compute_us,
            list(st.tier_t_us),
            st.t_span_us,
            st.t_reduction_us,
            st.launches,
            st.launch_base_us,
            st.triton_wrapper_us,
            _to_native_regime(st.regime),
        )
        for st in program.steps
    ]
    return _native_cal.ProgramDemand(program.group_id, steps)


class KTierCalibrator:
    """5-DOF K-Tier Physics-Grounded Log-MAP Calibrator with Laplace Uncertainty Gate (zero NumPy).

    Fits log-multipliers `theta = [log a_compute, log a_dram, log a_l2, log a_launch, log a_span]`
    with L2 shrinkage toward the zero-shot physical prior `theta = 0` (`a_k = 1`), smooth L_p
    overlap (`p_cm=2`, `p_mem=8`), Group-LOO RMSE uncertainty calibration, and tri-state
    decision gating (`accept` / `probe_recommended` / `reject`).

    Automatically delegates to compiled C++ `proofline._native.calibration` when available,
    falling back to an identical pure-Python implementation otherwise.
    """

    THETA_NAMES: tuple[str, ...] = ("a_compute", "a_dram", "a_l2", "a_launch", "a_span")

    def __init__(
        self,
        *,
        options: FitOptions | None = None,
        theta: Sequence[float] | None = None,
        cov: Sequence[float] | None = None,
        sigma_res: float = 0.1533,
        use_native: bool | None = None,
    ) -> None:
        self.options: FitOptions = options if options is not None else FitOptions()
        self._use_native: bool = _HAS_NATIVE_KTIER if use_native is None else bool(use_native and _HAS_NATIVE_KTIER)
        if theta is not None:
            if len(theta) != 5 or any(not math.isfinite(float(v)) for v in theta):
                raise ValueError(f"theta must be 5 finite floats, got {theta!r}")
            self._theta: list[float] = [float(v) for v in theta]
        else:
            self._theta = [0.0, 0.0, 0.0, 0.0, 0.0]
        if cov is not None:
            if len(cov) != 25 or any(not math.isfinite(float(v)) for v in cov):
                raise ValueError("cov must be 25 finite floats (5x5 row-major)")
            self._cov: list[float] = [float(v) for v in cov]
        else:
            self._cov = [0.0] * 25
        self.sigma_res: float = _strict_float(sigma_res, "sigma_res", min_val=0.0)
        self.n_samples: int = 0
        self.n_groups: int = 0
        self.train_mape_pct: float = 0.0
        self.group_loo_mape_pct: float = 0.0
        self.converged: bool = True
        self.iterations: int = 0

    @property
    def theta(self) -> tuple[float, float, float, float, float]:
        return (self._theta[0], self._theta[1], self._theta[2], self._theta[3], self._theta[4])

    @property
    def cov(self) -> tuple[float, ...]:
        return tuple(self._cov)

    @property
    def multipliers(self) -> dict[str, float]:
        return {name: round(math.exp(self._theta[i]), 4) for i, name in enumerate(self.THETA_NAMES)}

    @staticmethod
    def _coerce_program(program: ProgramDemand | Sequence[StepDemand]) -> ProgramDemand:
        if isinstance(program, ProgramDemand):
            return program
        return ProgramDemand(steps=tuple(program), group_id="")

    def _to_native_profile(self) -> Any:
        prof = _native_cal.CalibratedProfile()
        prof.theta = list(self._theta)
        prof.cov = list(self._cov)
        prof.p_cm = self.options.p_cm
        prof.p_mem = self.options.p_mem
        prof.sigma_res = self.sigma_res
        prof.paired_corr_scale = self.options.paired_corr_scale
        prof.reg_lambda = self.options.reg_lambda
        prof.n_samples = self.n_samples
        prof.n_groups = self.n_groups
        prof.train_mape_pct = self.train_mape_pct
        prof.group_loo_mape_pct = self.group_loo_mape_pct
        prof.converged = self.converged
        prof.iterations = self.iterations
        return prof

    def _to_native_options(self) -> Any:
        o = self.options
        return _native_cal.FitOptions(
            o.reg_lambda,
            o.p_cm,
            o.p_mem,
            o.theta_min,
            o.theta_max,
            o.span_min,
            o.span_max,
            o.max_iterations,
            o.tolerance,
            o.paired_corr_scale,
        )

    def predict_with_uncertainty(
        self, program: ProgramDemand | Sequence[StepDemand]
    ) -> PredictionResult:
        prog = self._coerce_program(program)
        if self._use_native:
            res = _native_cal.predict(self._to_native_profile(), _to_native_program(prog))
            g = tuple(float(v) for v in res.log_grad)
            return PredictionResult(
                us=float(res.us),
                log_sigma=float(res.log_sigma),
                log_grad=(g[0], g[1], g[2], g[3], g[4]),
            )
        return _predict_py(
            self._theta,
            self._cov,
            self.options.p_cm,
            self.options.p_mem,
            self.sigma_res,
            prog,
        )

    def predict(self, program: ProgramDemand | Sequence[StepDemand]) -> float:
        return self.predict_with_uncertainty(program).us

    def compare_vs_reference(
        self,
        reference: ProgramDemand | Sequence[StepDemand],
        candidate: ProgramDemand | Sequence[StepDemand],
        *,
        z_threshold: float = 1.0,
    ) -> ComparisonResult:
        z = _strict_float(z_threshold, "z_threshold", min_val=0.0)
        ref_p = self._coerce_program(reference)
        cand_p = self._coerce_program(candidate)
        if self._use_native:
            res = _native_cal.compare(
                self._to_native_profile(), _to_native_program(ref_p), _to_native_program(cand_p), z
            )
            return ComparisonResult(
                pred_speedup=float(res.pred_speedup),
                log_margin=float(res.log_margin),
                paired_log_sigma=float(res.paired_log_sigma),
                effective_min_gain=float(res.effective_min_gain),
                action=_from_native_action(res.action),
            )
        p_ref = self.predict_with_uncertainty(ref_p)
        p_cand = self.predict_with_uncertainty(cand_p)
        r_us = max(p_ref.us, 1e-12)
        c_us = max(p_cand.us, 1e-12)
        speedup = r_us / c_us
        log_margin = math.log(speedup)
        dg = [p_ref.log_grad[d] - p_cand.log_grad[d] for d in range(5)]
        var_ep = _quad_form(dg, self._cov)
        paired_res = self.options.paired_corr_scale * self.sigma_res
        paired_sigma = math.sqrt(max(0.0, var_ep + paired_res * paired_res))
        margin_req = z * paired_sigma
        eff_min_gain = 1.0 - math.exp(-margin_req)
        action: DecisionActionName
        if log_margin > margin_req:
            action = "accept"
        elif log_margin < -margin_req:
            action = "reject"
        else:
            action = "probe_recommended"
        return ComparisonResult(
            pred_speedup=speedup,
            log_margin=log_margin,
            paired_log_sigma=paired_sigma,
            effective_min_gain=eff_min_gain,
            action=action,
        )

    def fit(
        self, programs: Sequence[ProgramDemand], observed_us: Sequence[float]
    ) -> dict[str, Any]:
        progs = [self._coerce_program(p) for p in programs]
        obs = [_strict_float(y, "observed_us", min_val=0.0, exclusive_min=True) for y in observed_us]
        if self._use_native:
            prof = _native_cal.fit_log_map(
                [_to_native_program(p) for p in progs], obs, self._to_native_options()
            )
            self._theta = [float(v) for v in prof.theta]
            self._cov = [float(v) for v in prof.cov]
            self.sigma_res = float(prof.sigma_res)
            self.n_samples = int(prof.n_samples)
            self.n_groups = int(prof.n_groups)
            self.train_mape_pct = float(prof.train_mape_pct)
            self.group_loo_mape_pct = float(prof.group_loo_mape_pct)
            self.converged = bool(prof.converged)
            self.iterations = int(prof.iterations)
        else:
            res = _fit_log_map_py(progs, obs, self.options, compute_group_loo=True)
            self._theta = list(res["theta"])
            self._cov = list(res["cov"])
            self.sigma_res = float(res["sigma_res"])
            self.n_samples = int(res["n_samples"])
            self.n_groups = int(res["n_groups"])
            self.train_mape_pct = float(res["train_mape_pct"])
            self.group_loo_mape_pct = float(res["group_loo_mape_pct"])
            self.converged = bool(res["converged"])
            self.iterations = int(res["iterations"])
        return {
            "multipliers": self.multipliers,
            "theta": list(self._theta),
            "sigma_res": round(self.sigma_res, 6),
            "n_samples": self.n_samples,
            "n_groups": self.n_groups,
            "train_mape_pct": round(self.train_mape_pct, 2),
            "group_loo_mape_pct": round(self.group_loo_mape_pct, 2),
            "converged": self.converged,
            "iters": self.iterations,
        }

    def group_loo_mape(
        self, programs: Sequence[ProgramDemand], observed_us: Sequence[float]
    ) -> float | None:
        progs = [self._coerce_program(p) for p in programs]
        obs = [_strict_float(y, "observed_us", min_val=0.0, exclusive_min=True) for y in observed_us]
        group_ids = {p.group_id if p.group_id else f"#{i}" for i, p in enumerate(progs)}
        if len(group_ids) < 2:
            return None
        if self._use_native:
            return round(
                float(
                    _native_cal.group_loo_mape(
                        [_to_native_program(p) for p in progs], obs, self._to_native_options()
                    )
                ),
                2,
            )
        res = _fit_log_map_py(progs, obs, self.options, compute_group_loo=True)
        return round(float(res["group_loo_mape_pct"]), 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "theta": [float(v) for v in self._theta],
            "cov": [float(v) for v in self._cov],
            "p_cm": self.options.p_cm,
            "p_mem": self.options.p_mem,
            "reg_lambda": self.options.reg_lambda,
            "sigma_res": self.sigma_res,
            "paired_corr_scale": self.options.paired_corr_scale,
            "theta_min": self.options.theta_min,
            "theta_max": self.options.theta_max,
            "span_min": self.options.span_min,
            "span_max": self.options.span_max,
            "n_samples": self.n_samples,
            "n_groups": self.n_groups,
            "train_mape_pct": self.train_mape_pct,
            "group_loo_mape_pct": self.group_loo_mape_pct,
            "converged": self.converged,
            "iterations": self.iterations,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, use_native: bool | None = None) -> "KTierCalibrator":
        opts = FitOptions(
            reg_lambda=float(data.get("reg_lambda", 0.03)),
            p_cm=float(data.get("p_cm", 2.0)),
            p_mem=float(data.get("p_mem", 8.0)),
            theta_min=float(data.get("theta_min", -1.5)),
            theta_max=float(data.get("theta_max", 1.5)),
            span_min=float(data.get("span_min", -2.5)),
            span_max=float(data.get("span_max", 1.5)),
            paired_corr_scale=float(data.get("paired_corr_scale", 1.1)),
        )
        cal = cls(
            options=opts,
            theta=data.get("theta"),
            cov=data.get("cov"),
            sigma_res=float(data.get("sigma_res", 0.1533)),
            use_native=use_native,
        )
        cal.n_samples = int(data.get("n_samples", 0))
        cal.n_groups = int(data.get("n_groups", 0))
        cal.train_mape_pct = float(data.get("train_mape_pct", 0.0))
        cal.group_loo_mape_pct = float(data.get("group_loo_mape_pct", 0.0))
        cal.converged = bool(data.get("converged", True))
        cal.iterations = int(data.get("iterations", 0))
        return cal
