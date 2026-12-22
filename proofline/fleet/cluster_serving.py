"""Batching, routing and service policy over native fleet service curves."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

from proofline._native import fleet as kernel
from proofline._utils import sanitize_json as _sanitize_json
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.config import settings
from proofline.fleet import profiles
from proofline.fleet.profiles import (
    ClusterTopologySpec,
    _resolve_gpu,
    infer_cluster_topology,
)
from proofline.fleet.resources import (
    _MIB,
    footprint,
    native_device,
    native_model,
    tiers,
)
from proofline.hardware.devices import GPU
from proofline.serving.llm_moe import LLMConfig, LLMQuantSpec, _coerce_quant_spec

# Mapping keys are invariant: accept Python integer keys and JSON string keys,
# as well as a mapping assembled from both forms.
DepthDistribution: TypeAlias = Mapping[int, float] | Mapping[str, float] | Mapping[int | str, float]

_SERVING_MODES = ("auto", "colocated", "pd_disaggregated")
_KV_TRANSFER_PATHS = ("auto", "scale_up_nvlink", "leaf_rdma_nixl", "spine_rdma_nixl")
_PREFIX_ROUTERS = ("kv_aware_hash", "round_robin")
_DEPTH_BATCHING_MODES = ("compare", "synchronous", "continuous_depth")


def _lognormal_quantile(mean: float, cv: float, p: float) -> float:
    if mean <= 0.0:
        return 0.0
    if cv <= 1e-6:
        return mean
    sigma2 = math.log(1.0 + cv * cv)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean) - 0.5 * sigma2
    return math.exp(mu + sigma * kernel.normal_quantile(p))


def _normalize_loop_depth_dist(dist: DepthDistribution | None) -> dict[int, float] | None:
    if dist is None:
        return None
    if not isinstance(dist, Mapping) or not dist:
        raise ValueError(
            "loop_depth_dist must be a non-empty mapping of {depth_steps: probability}"
        )
    cleaned: dict[int, float] = {}
    total = 0.0
    for k, v in dist.items():
        if isinstance(k, bool):
            raise ValueError("loop_depth_dist keys must be positive integers")  # noqa: TRY004 - invalid key value
        try:
            d = int(k)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid loop depth key {k!r}") from exc
        if d < 1:
            raise ValueError(f"loop depth must be >= 1, got {d}")
        p = _strict_float(v, f"loop_depth_dist[{d}]", min_val=0.0)
        cleaned[d] = cleaned.get(d, 0.0) + p
        total += p
    if total <= 0.0:
        raise ValueError("loop_depth_dist probabilities must sum to > 0")
    return {d: p / total for d, p in sorted(cleaned.items()) if p > 0.0}


def analyze_adaptive_depth_batching(
    loop_depth_dist: DepthDistribution,
    active_batch_size: int,
    *,
    compaction_overhead_frac: float | None = None,
) -> dict[str, Any]:
    """Exact order-statistic analysis of variable-depth / looped transformer inference batching.

    Compares synchronous static-depth batching (all sequences wait for max(D_i) across the batch)
    against continuous-depth batching (early-exiting tokens immediately yield compute/HBM slots).
    """
    norm = _normalize_loop_depth_dist(loop_depth_dist)
    assert norm is not None
    b = _strict_int(active_batch_size, "active_batch_size", min_val=1)
    if compaction_overhead_frac is None:
        compaction_overhead_frac = profiles.serving().compaction_overhead
    comp_ovh = _strict_float(
        compaction_overhead_frac, "compaction_overhead_frac", min_val=0.0, max_val=0.5
    )

    return _depth_metrics(norm, b, comp_ovh)


def _depth_metrics(norm: Mapping[int, float], b: int, comp_ovh: float) -> dict[str, Any]:
    d_max: int = max(norm)
    mean_d, cv_d, e_max_d, sync_p50, sync_p95, sync_p99 = kernel.moments(list(norm.items()), b)
    sync_waste_pct = max(0.0, (1.0 - mean_d / max(e_max_d, 1e-9)) * 100.0)
    cont_eff_d = mean_d * (1.0 + comp_ovh)
    speedup_x = e_max_d / max(cont_eff_d, 1e-9)

    return {
        "active_batch_size": b,
        "depth_distribution": {str(k): round(v, 4) for k, v in norm.items()},
        "mean_depth_steps": round(mean_d, 3),
        "depth_cv": round(cv_d, 3),
        "max_depth_steps": d_max,
        "synchronous_expected_max_steps": round(e_max_d, 3),
        "synchronous_batch_p50_steps": sync_p50,
        "synchronous_batch_p95_steps": sync_p95,
        "synchronous_batch_p99_steps": sync_p99,
        "synchronous_depth_straggler_waste_pct": round(sync_waste_pct, 2),
        "continuous_depth_effective_steps": round(cont_eff_d, 3),
        "continuous_depth_speedup_x": round(speedup_x, 3),
        "provenance": "DERIVED",
    }


def _grid(limit: int, anchors: tuple[int, ...], growth: float) -> list[int]:
    points: set[int] = {limit, *(b for b in anchors if b <= limit)}
    cur: int = 1
    while cur < limit:
        points.add(cur)
        cur = max(cur + 1, round(cur * growth))
    return sorted(points)


def _decode_grid(
    service: kernel.Service,
    tp: int,
    ep: int,
    grid: list[int],
    norm: dict[int, float] | None,
    mean_depth: float,
    synchronous: bool,
    compaction: float,
) -> Iterator[tuple[int, kernel.Decode, dict[str, Any] | None]]:
    infos: list[dict[str, Any] | None] = [
        _depth_metrics(norm, b, compaction) if norm else None for b in grid
    ]
    key: str = (
        "synchronous_expected_max_steps" if synchronous else "continuous_depth_effective_steps"
    )
    depths: list[float] = [item[key] if item else mean_depth for item in infos]
    return zip(grid, service.decode(tp, ep, grid, depths), infos, strict=True)


@dataclass(frozen=True, slots=True)
class RequestMix:
    prompts: tuple[float, float, float, float]
    generation: float
    prompt_cv: float
    generation_cv: float


def _requests(
    prompt_len_mean: int,
    gen_len_mean: int,
    prompt_len_cv: float,
    gen_len_cv: float,
    request_mix: Sequence[Mapping[str, Any]] | None,
) -> RequestMix:
    # Parse request length distribution (either explicit multi-bucket mix or parametric mean+CV)
    if request_mix is not None:
        if not request_mix:
            raise ValueError("request_mix must be non-empty when provided")
        w_sum = 0.0
        buckets: list[tuple[float, float, float]] = []
        for idx, bkt in enumerate(request_mix):
            bw = _strict_float(
                bkt.get("weight", 1.0), f"request_mix[{idx}].weight", exclusive_min=0.0
            )
            bp = float(_strict_int(bkt["prompt_len"], f"request_mix[{idx}].prompt_len", min_val=1))
            bg = float(_strict_int(bkt["gen_len"], f"request_mix[{idx}].gen_len", min_val=1))
            buckets.append((bw, bp, bg))
            w_sum += bw
        buckets = [(w / w_sum, p, g_l) for w, p, g_l in buckets]
        p_mean = sum(w * p for w, p, _ in buckets)
        g_mean = sum(w * g_l for w, _, g_l in buckets)
        p_var = sum(w * ((p - p_mean) ** 2) for w, p, _ in buckets)
        g_var = sum(w * ((g_l - g_mean) ** 2) for w, _, g_l in buckets)
        p_cv = math.sqrt(max(0.0, p_var)) / max(p_mean, 1.0)
        g_cv = math.sqrt(max(0.0, g_var)) / max(g_mean, 1.0)
        p_sorted = sorted((p, w) for w, p, _ in buckets)

        def _mix_prompt_q(q: float) -> float:
            acc = 0.0
            for val, w in p_sorted:
                acc += w
                if acc >= q:
                    return val
            return p_sorted[-1][0]

        p_p50, p_p95, p_p99 = _mix_prompt_q(0.50), _mix_prompt_q(0.95), _mix_prompt_q(0.99)
    else:
        p_mean = float(_strict_int(prompt_len_mean, "prompt_len_mean", min_val=1))
        g_mean = float(_strict_int(gen_len_mean, "gen_len_mean", min_val=1))
        p_cv = float(prompt_len_cv)
        g_cv = float(gen_len_cv)
        p_p50 = max(1.0, _lognormal_quantile(p_mean, p_cv, 0.50))
        p_p95 = max(p_p50, _lognormal_quantile(p_mean, p_cv, 0.95))
        p_p99 = max(p_p95, _lognormal_quantile(p_mean, p_cv, 0.99))

    return RequestMix((p_mean, p_p50, p_p95, p_p99), g_mean, p_cv, g_cv)


@dataclass(frozen=True, slots=True)
class Pool:
    tp: int
    ep: int
    size: int


@dataclass(frozen=True, slots=True)
class Residency:
    backbone: float
    experts: float
    usable: float
    kv_per_request: float

    def batch_limit(self, tp: int, ep: int) -> int:
        ranks: int = max(tp, ep)
        weights: float = self.backbone / tp + self.experts / ranks
        remaining: float = max(0.0, self.usable - weights) * ranks
        return (
            0
            if remaining < self.kv_per_request
            else max(1, int(remaining // max(self.kv_per_request, 1.0)))
        )

    def minimum_group(self, world_size: int) -> int:
        group: int = 1
        while (
            group < world_size
            and self.backbone + self.experts + self.kv_per_request * group > self.usable * group
        ):
            group *= 2
        return group


def _pools(
    cfg: LLMConfig,
    ws: int,
    topo: ClusterTopologySpec,
    policy: profiles.Serving,
    min_group: int,
    prefill_tp: int | None,
    prefill_ep: int,
    decode_tp: int | None,
    decode_ep: int | None,
) -> tuple[Pool, Pool]:
    p_tp = (
        _strict_int(prefill_tp, "prefill_tp", min_val=1)
        if prefill_tp is not None
        else min(min_group, topo.scale_up_domain_size, ws)
    )
    p_ep = _strict_int(prefill_ep, "prefill_ep", min_val=1)
    if (
        p_ep == 1
        and cfg.is_moe
        and p_tp >= policy.auto_prefill_ep
        and cfg.n_routed_experts % p_tp == 0
    ):
        p_ep = p_tp

    if decode_tp is not None:
        d_tp = _strict_int(decode_tp, "decode_tp", min_val=1)
    else:
        d_tp = min(min_group, topo.ranks_per_node, ws)
    if decode_ep is not None:
        d_ep = _strict_int(decode_ep, "decode_ep", min_val=1)
    else:
        if cfg.is_moe:
            # Prefer Wide-EP inside scale-up domain (e.g. 32/64/72 on NVL72, 16/32 on multi-node) when fleet permits
            target_ep = min(
                cfg.n_routed_experts,
                max(
                    min_group,
                    min(
                        ws // 2 if ws >= policy.split_pool_minimum else ws,
                        max(topo.scale_up_domain_size, policy.min_wide_ep),
                    ),
                ),
            )
            d_ep = 1
            for cand in sorted(policy.ep):
                if (
                    cand <= target_ep
                    and cand <= ws
                    and cfg.n_routed_experts % cand == 0
                    and cand >= d_tp
                ):
                    d_ep = cand
        else:
            d_ep = 1

    # Ensure prefill and decode instance sizes are valid
    p_group_gpus = max(p_tp, p_ep)
    d_group_gpus = max(d_tp, d_ep)
    if p_group_gpus > ws:
        p_group_gpus = ws
        p_tp = min(p_tp, ws)
        p_ep = min(p_ep, ws) if (cfg.is_moe and cfg.n_routed_experts % min(p_ep, ws) == 0) else 1
    if d_group_gpus > ws:
        d_group_gpus = ws
        d_tp = min(d_tp, ws)
        d_ep = min(d_ep, ws) if (cfg.is_moe and cfg.n_routed_experts % min(d_ep, ws) == 0) else 1

    return Pool(p_tp, p_ep, p_group_gpus), Pool(d_tp, d_ep, d_group_gpus)


@dataclass(frozen=True, slots=True)
class DecodeChoice:
    batch: int
    timing: kernel.Decode
    depth: dict[str, Any] | None
    per_replica: float
    meets_slo: bool

    @property
    def score(self) -> tuple[bool, float]:
        return self.meets_slo, self.per_replica if self.meets_slo else -self.timing.p99


def _rank(report: Mapping[str, Any], overload_weight: float) -> tuple[bool, float]:
    meets: bool = report["meets_p99_slo"]
    if meets:
        return True, report["output_tok_per_s"]
    return False, -report["TTFT_p99_ms"] - report["TPOT_p99_ms"] * overload_weight


@dataclass(frozen=True, slots=True)
class Deployment:
    """One request distribution, one native service curve, two placement policies."""

    policy: profiles.Serving
    service: kernel.Service
    requests: RequestMix
    memory: Residency
    topology: ClusterTopologySpec
    prefill: Pool
    decode: Pool
    is_moe: bool
    world_size: int
    usd_per_hour: float
    kv_prefill_bytes: float
    hit_rate: float
    router: str
    transfer: str
    layerwise: bool
    chunked: bool
    arrival: float | None
    arrival_cv: float
    ttft_slo: float
    tpot_slo: float
    distribution: dict[int, float] | None
    mean_depth: float
    synchronous: bool

    def _effective_prefix_hit(self, num_replicas: int) -> tuple[float, float]:
        """Return `(effective_hit_rate, router_load_imbalance_factor)`."""
        if self.hit_rate <= 0.0 or num_replicas <= 1:
            return self.hit_rate, 1.0
        if self.router == "round_robin":
            # Naive round-robin scatters hot prefixes across R independent caches
            eff = self.hit_rate / (float(num_replicas) ** self.policy.round_robin_decay)
            return eff, 1.0
        # KV-aware consistent-hash / radix router preserves most prefix locality with slight skew
        eff = self.hit_rate * max(
            self.policy.prefix_floor,
            1.0 - self.policy.prefix_decay * math.log2(float(num_replicas)),
        )
        imbalance = 1.0 + min(
            self.policy.imbalance_max, self.policy.imbalance_growth * math.log2(float(num_replicas))
        )
        return eff, imbalance

    def _kv_transfer_metrics(
        self, n_pre_gpus: int, n_dec_gpus: int, hit_rate: float
    ) -> dict[str, Any]:
        # Only non-cached prefix KV blocks must be sent from Prefill -> Decode
        payload_b = self.kv_prefill_bytes * (1.0 - self.policy.kv_reuse * hit_rate)
        if self.transfer == "auto":
            if self.world_size <= self.topology.scale_up_domain_size:
                path_used = "scale_up_nvlink"
            elif self.world_size <= self.topology.leaf_radix_gpus:
                path_used = "leaf_rdma_nixl"
            else:
                path_used = "spine_rdma_nixl"
        else:
            path_used = self.transfer

        if path_used == "scale_up_nvlink":
            bw_per_gpu = self.topology.scale_up_bw_uni_gbs
            alpha_us = self.topology.scale_up_alpha_us
        elif path_used == "leaf_rdma_nixl":
            bw_per_gpu = self.topology.effective_leaf_bw_gbs(self.policy.kv_leaf_load)
            alpha_us = self.topology.leaf_alpha_us
        else:
            bw_per_gpu = self.topology.effective_spine_bw_gbs(self.policy.kv_spine_load)
            alpha_us = self.topology.effective_spine_alpha_us(self.policy.kv_spine_load)

        # Transfer stripes across min(self.prefill.size, self.decode.size) NICs for one request
        stripe_links = max(1, min(self.prefill.size, self.decode.size))
        raw_xfer_ms = (alpha_us / 1e3) + (
            payload_b / (float(stripe_links) * bw_per_gpu * 1e9)
        ) * 1e3
        # Layerwise NIXL pipelining overlaps L-1 layers with prefill, exposing only ~1/L + sync tail (15%)
        exposed_ms = raw_xfer_ms * (self.policy.layerwise_exposure if self.layerwise else 1.0)
        # Fleet-wide aggregate KV transfer fabric capacity between P and D pools
        pool_cap_gbs = float(min(n_pre_gpus, n_dec_gpus)) * bw_per_gpu
        max_req_s_kv_cap = (pool_cap_gbs * 1e9) / max(payload_b, 1.0)
        return {
            "path": path_used,
            "payload_per_req_MiB": round(payload_b / _MIB, 3),
            "raw_transfer_ms": round(raw_xfer_ms, 3),
            "exposed_ttft_ms": round(exposed_ms, 3),
            "pool_fabric_capacity_gbs": round(pool_cap_gbs, 1),
            "max_qps_kv_fabric_cap": round(max_req_s_kv_cap, 2),
        }

    def _decode_candidates(
        self, tp: int, ep: int, grid: list[int]
    ) -> Iterator[tuple[int, kernel.Decode, dict[str, Any] | None]]:
        return _decode_grid(
            self.service,
            tp,
            ep,
            grid,
            self.distribution,
            self.mean_depth,
            self.synchronous,
            self.policy.compaction_overhead,
        )

    def colocated(self) -> dict[str, Any]:
        c_tp = max(self.prefill.tp, self.decode.tp) if not self.is_moe else self.decode.tp
        c_ep = max(self.prefill.ep, self.decode.ep) if self.is_moe else 1
        grp = max(c_tp, c_ep)
        dp_attn_lanes = max(1, grp // c_tp)
        n_rep = max(1, self.world_size // grp)

        b_kv_max: int = self.memory.batch_limit(c_tp, c_ep)
        if not b_kv_max:
            return {
                "mode": "colocated",
                "feasible": False,
                "reason": "weights_plus_kv_exceed_vram",
                "group_gpus": grp,
                "replicas": n_rep,
            }
        eff_hit, router_imb = self._effective_prefix_hit(n_rep * dp_attn_lanes)

        pre_mean, pre_p50, pre_p95, pre_p99 = self.service.prefill(
            c_tp, c_ep, self.requests.prompts, eff_hit, self.mean_depth
        )
        best_res: dict[str, Any] | None = None
        grid: list[int] = _grid(
            b_kv_max, self.policy.colocated_batches, self.policy.colocated_growth
        )

        for b, dec, depth_info in self._decode_candidates(c_tp, c_ep, grid):
            # Colocated prefill-decode interference (HoL blocking without chunked prefill, or chunked overhead)
            hol_mean = (
                (pre_mean / max(self.requests.generation, 1.0))
                if self.chunked
                else (pre_mean * self.policy.hol_mean)
            )
            hol_p99 = (
                (pre_p99 / max(self.requests.generation, 1.0) * self.policy.chunked_p99)
                if self.chunked
                else (pre_p99 * self.policy.hol_p99)
            )
            tpot_mean = dec.mean + hol_mean
            tpot_p95 = dec.p95 + (
                hol_mean * self.policy.chunked_p95
                if self.chunked
                else pre_p95 * self.policy.hol_p95
            )
            tpot_p99 = dec.p99 + hol_p99
            # Per-replica request throughput (req/s), accounting for parallel DP-attention prefill lanes inside Wide-EP group
            rep_dec_qps = (float(b) * 1e3 / max(tpot_mean, 1e-6)) / max(
                self.requests.generation, 1.0
            )
            rep_pre_qps = float(dp_attn_lanes) * (1e3 / max(pre_mean, 1e-6))
            # In colocated mode, prefill and decode share the same replica's compute time
            rep_cap_qps = 1.0 / (1.0 / max(rep_pre_qps, 1e-9) + 1.0 / max(rep_dec_qps, 1e-9))
            fleet_cap_qps = (rep_cap_qps * float(n_rep)) / router_imb

            target_qps = (
                self.arrival
                if self.arrival is not None
                else (fleet_cap_qps * self.policy.target_utilization)
            )
            rho = target_qps / max(fleet_cap_qps, 1e-9)
            _, _, wait_50, wait_95, wait_99 = kernel.wait(
                1e3 / max(rep_cap_qps / float(dp_attn_lanes), 1e-6),
                max(self.requests.prompt_cv, self.requests.generation_cv),
                self.arrival_cv,
                n_rep * dp_attn_lanes,
                rho,
            )
            ttft_p50 = pre_p50 + wait_50
            ttft_p95 = pre_p95 + wait_95
            ttft_p99 = pre_p99 + wait_99
            meets = (
                (rho < self.policy.max_utilization)
                and (ttft_p99 <= self.ttft_slo)
                and (tpot_p99 <= self.tpot_slo)
            )
            out_tps = min(target_qps, fleet_cap_qps) * self.requests.generation
            usd_1m = (self.usd_per_hour / 3600.0) * (1e6 / max(out_tps, 1e-9))
            cand = {
                "mode": "colocated",
                "feasible": True,
                "meets_p99_slo": meets,
                "group_gpus": grp,
                "replicas": n_rep,
                "batch_per_replica": b,
                "effective_prefix_hit_rate": round(eff_hit, 4),
                "router_load_imbalance": round(router_imb, 4),
                "fleet_capacity_qps": round(fleet_cap_qps, 2),
                "evaluated_qps": round(target_qps, 2),
                "utilization_rho": round(rho, 4),
                "TTFT_p50_ms": round(ttft_p50, 2),
                "TTFT_p95_ms": round(ttft_p95, 2),
                "TTFT_p99_ms": round(ttft_p99, 2),
                "TPOT_p50_ms": round(tpot_mean, 3),
                "TPOT_p95_ms": round(tpot_p95, 3),
                "TPOT_p99_ms": round(tpot_p99, 3),
                "queue_wait_p99_ms": round(wait_99, 2),
                "hol_tpot_p99_penalty_ms": round(hol_p99, 3),
                "output_tok_per_s": round(out_tps, 1),
                "usd_per_1m_output_tokens": round(usd_1m, 4),
                "adaptive_depth": depth_info,
            }

            if best_res is None or _rank(cand, self.policy.overload_weight) > _rank(
                best_res, self.policy.overload_weight
            ):
                best_res = cand
        assert best_res is not None
        return best_res

    def _best_decode(self, limit: int) -> DecodeChoice:
        grid: list[int] = _grid(limit, self.policy.decode_batches, self.policy.decode_growth)
        choices = (
            DecodeChoice(
                b,
                dec,
                depth_info,
                (float(b) * 1e3 / max(dec.mean, 1e-6)) / max(self.requests.generation, 1.0),
                dec.p99 <= self.tpot_slo,
            )
            for b, dec, depth_info in self._decode_candidates(self.decode.tp, self.decode.ep, grid)
        )
        return max(choices, key=lambda candidate: candidate.score)

    def _split_pairs(self) -> list[tuple[int, int]]:
        maximum: int = (self.world_size - self.prefill.size) // self.decode.size
        counts: set[int] = set(range(1, min(maximum, self.policy.split_limit) + 1))
        if maximum > self.policy.split_limit:
            counts.add(maximum)
            counts.update(max(1, round(maximum * f)) for f in self.policy.split_fractions)
        return sorted(
            ((self.world_size - n * self.decode.size) // self.prefill.size, n) for n in counts
        )

    def disaggregated(self) -> dict[str, Any]:
        if self.world_size < (self.prefill.size + self.decode.size):
            return {
                "mode": "pd_disaggregated",
                "feasible": False,
                "reason": "world_size_too_small_for_p_plus_d",
            }

        limit: int = self.memory.batch_limit(self.decode.tp, self.decode.ep)
        if not limit or not self.memory.batch_limit(self.prefill.tp, self.prefill.ep):
            return {
                "mode": "pd_disaggregated",
                "feasible": False,
                "reason": "weights_plus_kv_exceed_vram",
            }
        choice: DecodeChoice = self._best_decode(limit)
        return max(
            (self._split(pre, dec, choice) for pre, dec in self._split_pairs()),
            key=lambda report: _rank(report, 0.0),
        )

    def _split(self, n_pre_rep: int, n_dec_rep: int, choice: DecodeChoice) -> dict[str, Any]:
        pre_gpus = n_pre_rep * self.prefill.size
        dec_gpus = n_dec_rep * self.decode.size
        idle_gpus = self.world_size - pre_gpus - dec_gpus
        p_dp_lanes = max(1, self.prefill.size // self.prefill.tp)
        eff_hit, router_imb = self._effective_prefix_hit(n_pre_rep * p_dp_lanes)

        pre_mean, pre_p50, pre_p95, pre_p99 = self.service.prefill(
            self.prefill.tp, self.prefill.ep, self.requests.prompts, eff_hit, self.mean_depth
        )
        kv_info = self._kv_transfer_metrics(pre_gpus, dec_gpus, eff_hit)
        pre_pool_qps = (float(n_pre_rep * p_dp_lanes) * 1e3 / max(pre_mean, 1e-6)) / router_imb
        dec_pool_qps = float(n_dec_rep) * choice.per_replica
        kv_cap_qps = float(kv_info["max_qps_kv_fabric_cap"])
        fleet_cap_qps = min(pre_pool_qps, dec_pool_qps, kv_cap_qps)

        target_qps = (
            self.arrival
            if self.arrival is not None
            else (fleet_cap_qps * self.policy.target_utilization)
        )
        rho_pre = target_qps / max(pre_pool_qps, 1e-9)
        rho_dec = target_qps / max(dec_pool_qps, 1e-9)
        rho_kv = target_qps / max(kv_cap_qps, 1e-9)
        rho_max = max(rho_pre, rho_dec, rho_kv)

        _, _, wait_50, wait_95, wait_99 = kernel.wait(
            pre_mean, self.requests.prompt_cv, self.arrival_cv, n_pre_rep * p_dp_lanes, rho_pre
        )
        kv_cong_mult = 1.0 / (1.0 - min(self.policy.kv_congestion_cap, rho_kv))
        kv_exp_p50 = kv_info["exposed_ttft_ms"] * (
            1.0 + self.policy.kv_median_delay * (kv_cong_mult - 1.0)
        )
        kv_exp_p99 = kv_info["exposed_ttft_ms"] * kv_cong_mult

        ttft_p50 = pre_p50 + wait_50 + kv_exp_p50
        ttft_p95 = (
            pre_p95
            + wait_95
            + kv_info["exposed_ttft_ms"] * (1.0 + self.policy.kv_p95_delay * (kv_cong_mult - 1.0))
        )
        ttft_p99 = pre_p99 + wait_99 + kv_exp_p99

        dec_m = choice.timing
        meets = (
            (rho_max < self.policy.max_utilization)
            and (ttft_p99 <= self.ttft_slo)
            and (dec_m.p99 <= self.tpot_slo)
        )
        out_tps = min(target_qps, fleet_cap_qps) * self.requests.generation
        usd_1m = (self.usd_per_hour / 3600.0) * (1e6 / max(out_tps, 1e-9))
        pool_bn = min(
            (
                ("prefill_compute", pre_pool_qps),
                ("decode_pool", dec_pool_qps),
                ("kv_transfer_fabric", kv_cap_qps),
            ),
            key=lambda kv: kv[1],
        )[0]

        return {
            "mode": "pd_disaggregated",
            "feasible": True,
            "meets_p99_slo": meets,
            "prefill_replicas": n_pre_rep,
            "decode_replicas": n_dec_rep,
            "prefill_gpus": pre_gpus,
            "decode_gpus": dec_gpus,
            "idle_gpus": idle_gpus,
            "prefill_layout": {"tp": self.prefill.tp, "ep": self.prefill.ep},
            "decode_layout": {
                "tp": self.decode.tp,
                "ep": self.decode.ep,
                "ep_tiers": tiers(dec_m.ep),
            },
            "decode_batch_per_replica": choice.batch,
            "effective_prefix_hit_rate": round(eff_hit, 4),
            "router_load_imbalance": round(router_imb, 4),
            "kv_transfer": {
                **kv_info,
                "kv_fabric_utilization_rho": round(rho_kv, 4),
                "kv_saturated": rho_kv >= self.policy.kv_saturation,
            },
            "pool_capacities_qps": {
                "prefill_pool": round(pre_pool_qps, 2),
                "decode_pool": round(dec_pool_qps, 2),
                "kv_transfer_fabric": round(kv_cap_qps, 2),
            },
            "pool_bottleneck": pool_bn,
            "fleet_capacity_qps": round(fleet_cap_qps, 2),
            "evaluated_qps": round(target_qps, 2),
            "utilization_rho": round(rho_max, 4),
            "TTFT_p50_ms": round(ttft_p50, 2),
            "TTFT_p95_ms": round(ttft_p95, 2),
            "TTFT_p99_ms": round(ttft_p99, 2),
            "TPOT_p50_ms": round(dec_m.mean, 3),
            "TPOT_p95_ms": round(dec_m.p95, 3),
            "TPOT_p99_ms": round(dec_m.p99, 3),
            "queue_wait_p99_ms": round(wait_99, 2),
            "decode_straggler_p99_mult": round(dec_m.p99_multiplier, 4),
            "output_tok_per_s": round(out_tps, 1),
            "usd_per_1m_output_tokens": round(usd_1m, 4),
            "adaptive_depth": choice.depth,
        }


def analyze_cluster_inference(
    cfg: LLMConfig,
    gpu: GPU | str | None = None,
    *,
    world_size: int | None = None,
    topology: ClusterTopologySpec | str | None = None,
    quant: LLMQuantSpec | str | None = None,
    mode: str | None = None,
    prefill_tp: int | None = None,
    prefill_ep: int | None = None,
    decode_tp: int | None = None,
    decode_ep: int | None = None,
    prompt_len_mean: int | None = None,
    prompt_len_cv: float | None = None,
    gen_len_mean: int | None = None,
    gen_len_cv: float | None = None,
    request_mix: Sequence[Mapping[str, Any]] | None = None,
    arrival_qps: float | None = None,
    arrival_cv: float | None = None,
    ttft_p99_slo_ms: float | None = None,
    tpot_p99_slo_ms: float | None = None,
    base_prefix_hit_rate: float | None = None,
    prefix_router: str | None = None,
    kv_transfer_path: str | None = None,
    layerwise_kv_transfer: bool | None = None,
    chunked_prefill: bool | None = None,
    kv_pool_util: float | None = None,
    vram_reserve_gib: float | None = None,
    moe_skew_factor: float | None = None,
    rank_jitter_cv: float | None = None,
    loop_depth_dist: DepthDistribution | None = None,
    depth_batching_mode: str | None = None,
) -> dict[str, Any]:
    """Analyze 64-10,000+ GPU production LLM/MoE/Adaptive-Depth inference fleets.

    Models Colocated vs. Prefill-Decode (PD) Disaggregated pools with:
      - Wide-EP decode & 4-tier NVLink/Leaf/Spine communication + straggler tail,
      - Prefill -> Decode KV-cache RDMA/NIXL/NVLink transfer latency & fabric saturation,
      - Request-length distribution & Allen-Cunneen G/G/c P50/P95/P99 TTFT & TPOT queuing bounds,
      - Distributed prefix-cache hit decay (KV-aware consistent-hash vs round-robin routing),
      - Optional adaptive-depth / looped recurrent model step-length straggler analysis.
    """
    if world_size is None:
        world_size = settings("fleet")["serve_world_size"]
    if quant is None:
        quant = settings("cluster")["serve_quant"]
    if mode is None:
        mode = settings("cluster")["mode"]
    if prefill_ep is None:
        prefill_ep = settings("cluster")["prefill_ep"]
    if prompt_len_mean is None:
        prompt_len_mean = settings("cluster")["prompt_len"]
    if prompt_len_cv is None:
        prompt_len_cv = settings("cluster")["prompt_cv"]
    if gen_len_mean is None:
        gen_len_mean = settings("cluster")["gen_len"]
    if gen_len_cv is None:
        gen_len_cv = settings("cluster")["gen_cv"]
    if arrival_cv is None:
        arrival_cv = settings("fleet")["arrival_cv"]
    if ttft_p99_slo_ms is None:
        ttft_p99_slo_ms = settings("cluster")["ttft_p99_slo_ms"]
    if tpot_p99_slo_ms is None:
        tpot_p99_slo_ms = settings("cluster")["tpot_p99_slo_ms"]
    if base_prefix_hit_rate is None:
        base_prefix_hit_rate = settings("cluster")["prefix_hit"]
    if prefix_router is None:
        prefix_router = settings("cluster")["prefix_router"]
    if kv_transfer_path is None:
        kv_transfer_path = settings("cluster")["kv_path"]
    if layerwise_kv_transfer is None:
        layerwise_kv_transfer = settings("fleet")["layerwise_kv_transfer"]
    if chunked_prefill is None:
        chunked_prefill = settings("fleet")["chunked_prefill"]
    if kv_pool_util is None:
        kv_pool_util = settings("fleet")["kv_pool_util"]
    if vram_reserve_gib is None:
        vram_reserve_gib = settings("fleet")["vram_reserve_gib"]
    if moe_skew_factor is None:
        moe_skew_factor = settings("cluster")["moe_skew"]
    if rank_jitter_cv is None:
        rank_jitter_cv = profiles.default_reliability().rank_jitter_cv
    if depth_batching_mode is None:
        depth_batching_mode = settings("cluster")["depth_mode"]
    policy: profiles.Serving = profiles.serving()
    ws = _strict_int(world_size, "world_size", min_val=1)
    if mode not in _SERVING_MODES:
        raise ValueError(f"mode must be one of {_SERVING_MODES}, got {mode!r}")
    if prefix_router not in _PREFIX_ROUTERS:
        raise ValueError(f"prefix_router must be one of {_PREFIX_ROUTERS}, got {prefix_router!r}")
    if kv_transfer_path not in _KV_TRANSFER_PATHS:
        raise ValueError(
            f"kv_transfer_path must be one of {_KV_TRANSFER_PATHS}, got {kv_transfer_path!r}"
        )
    if depth_batching_mode not in _DEPTH_BATCHING_MODES:
        raise ValueError(
            f"depth_batching_mode must be one of {_DEPTH_BATCHING_MODES}, got {depth_batching_mode!r}"
        )

    _strict_float(prompt_len_cv, "prompt_len_cv", min_val=0.0, max_val=5.0)
    _strict_float(gen_len_cv, "gen_len_cv", min_val=0.0, max_val=5.0)
    _strict_float(arrival_cv, "arrival_cv", min_val=0.0, max_val=5.0)
    ttft_slo = _strict_float(ttft_p99_slo_ms, "ttft_p99_slo_ms", exclusive_min=0.0)
    tpot_slo = _strict_float(tpot_p99_slo_ms, "tpot_p99_slo_ms", exclusive_min=0.0)
    base_hit = _strict_float(
        base_prefix_hit_rate, "base_prefix_hit_rate", min_val=0.0, max_val=0.99
    )
    kv_util = _strict_float(kv_pool_util, "kv_pool_util", exclusive_min=0.0, max_val=0.98)
    vres = _strict_float(vram_reserve_gib, "vram_reserve_gib", min_val=0.0)
    skew_v = _strict_float(moe_skew_factor, "moe_skew_factor", min_val=1.0)
    jitter_v = _strict_float(rank_jitter_cv, "rank_jitter_cv", min_val=0.0, max_val=1.0)
    _strict_bool(layerwise_kv_transfer, "layerwise_kv_transfer")
    _strict_bool(chunked_prefill, "chunked_prefill")

    if arrival_qps is not None:
        _strict_float(arrival_qps, "arrival_qps", exclusive_min=0.0)

    requests: RequestMix = _requests(
        prompt_len_mean, gen_len_mean, prompt_len_cv, gen_len_cv, request_mix
    )
    p_mean, _, _, p_p99 = requests.prompts
    g_mean: float = requests.generation
    g = _resolve_gpu(gpu)
    topo = infer_cluster_topology(g, topology)
    qspec = _coerce_quant_spec(quant)
    pinfo = footprint(cfg)
    b_w, b_kv = qspec.weight_bytes_per_elem(), qspec.kv_bytes_per_elem()
    usable_one_b = g.usable_vram_bytes(reserve_gib=vres) * kv_util

    # Exact KV bytes per token (MLA vs GQA/MHA via LLMConfig)
    full_layers = max(1, cfg.n_layers // max(1, cfg.full_attention_interval))
    kv_per_tok_bytes = float(full_layers * cfg.kv_elements_per_token_per_layer()) * b_kv
    kv_per_req_mean_bytes = (p_mean + g_mean) * kv_per_tok_bytes
    kv_prefill_bytes = p_mean * kv_per_tok_bytes

    # Default prefill & decode parallelism sized to fit weights + KV cleanly with exact backbone/expert split
    backbone_plus_embed_bytes = (pinfo.backbone + pinfo.embeddings) * b_w
    routed_experts_bytes = pinfo.routed * b_w

    memory: Residency = Residency(
        backbone_plus_embed_bytes, routed_experts_bytes, usable_one_b, kv_per_req_mean_bytes
    )
    pre, dec = _pools(
        cfg,
        ws,
        topo,
        policy,
        memory.minimum_group(ws),
        prefill_tp,
        prefill_ep,
        decode_tp,
        decode_ep,
    )
    norm_depth = _normalize_loop_depth_dist(loop_depth_dist)
    mean_loop_depth = sum(float(d) * p for d, p in norm_depth.items()) if norm_depth else 1.0
    service: kernel.Service = kernel.Service(
        native_model(cfg, qspec, pinfo),
        native_device(g, qspec, vres),
        profiles.network(topo),
        backbone_plus_embed_bytes,
        routed_experts_bytes,
        kv_per_tok_bytes,
        p_mean + 0.5 * g_mean,
        skew_v,
        policy.launches,
        policy.congestion_load,
        jitter_v,
        policy.tail_probability,
        policy.slowdown,
    )

    deployment: Deployment = Deployment(
        policy,
        service,
        requests,
        memory,
        topo,
        pre,
        dec,
        cfg.is_moe,
        ws,
        ws * g.hourly_usd,
        kv_prefill_bytes,
        base_hit,
        prefix_router,
        kv_transfer_path,
        layerwise_kv_transfer,
        chunked_prefill,
        arrival_qps,
        arrival_cv,
        ttft_slo,
        tpot_slo,
        norm_depth,
        mean_loop_depth,
        depth_batching_mode == "synchronous",
    )
    coloc = deployment.colocated() if mode in ("auto", "colocated") else None
    pd_res = deployment.disaggregated() if mode in ("auto", "pd_disaggregated") else None

    if mode == "colocated":
        selected = coloc
    elif mode == "pd_disaggregated":
        selected = pd_res
    else:
        assert coloc is not None and pd_res is not None
        if pd_res.get("feasible") and (
            not coloc.get("feasible")
            or (pd_res.get("meets_p99_slo") and not coloc.get("meets_p99_slo"))
            or (
                pd_res.get("meets_p99_slo") == coloc.get("meets_p99_slo")
                and float(pd_res.get("output_tok_per_s", 0.0))
                > float(coloc.get("output_tok_per_s", 0.0)) * policy.pd_threshold
            )
        ):
            selected = pd_res
        else:
            selected = coloc

    # Optional adaptive-depth comparison summary at selected decode batch
    depth_comparison: dict[str, Any] | None = None
    if norm_depth is not None:
        sel_b = int(
            (selected or {}).get("decode_batch_per_replica")
            or (selected or {}).get("batch_per_replica")
            or 32
        )
        depth_comparison = _depth_metrics(norm_depth, sel_b, policy.compaction_overhead)

    return _sanitize_json(
        {
            "kind": "cluster_inference",
            "model": cfg.name,
            "device": g.name,
            "quant_label": qspec.label,
            "world_size": ws,
            "topology": topo.to_dict(),
            "workload": {
                "prompt_len_mean": round(p_mean, 1),
                "prompt_len_cv": round(requests.prompt_cv, 3),
                "prompt_len_p99": round(p_p99, 1),
                "gen_len_mean": round(g_mean, 1),
                "gen_len_cv": round(requests.generation_cv, 3),
                "kv_per_req_mean_MiB": round(kv_per_req_mean_bytes / _MIB, 3),
                "prefix_router": prefix_router,
                "base_prefix_hit_rate": base_hit,
                "ttft_p99_slo_ms": ttft_slo,
                "tpot_p99_slo_ms": tpot_slo,
            },
            "recommended_mode": (selected or {}).get("mode", "infeasible"),
            "selected": selected,
            "colocated": coloc,
            "pd_disaggregated": pd_res,
            "adaptive_depth_comparison": depth_comparison,
            "provenance": "DERIVED_AND_ESTIMATED",
        }
    )
