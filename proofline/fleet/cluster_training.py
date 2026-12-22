"""Python chooses legal layouts and checkpoint paths. Native execution prices each batch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from typing import Any, NamedTuple

from proofline._native import fleet as kernel
from proofline._utils import sanitize_json as _sanitize_json
from proofline._utils import strict_bool as _strict_bool
from proofline._utils import strict_float as _strict_float
from proofline._utils import strict_int as _strict_int
from proofline.config import settings
from proofline.fleet import profiles
from proofline.fleet.profiles import (
    _PIPELINE_SCHEDULES,
    ClusterReliabilitySpec,
    ClusterStorageSpec,
    ClusterTopologySpec,
    _resolve_gpu,
    default_reliability,
    infer_cluster_storage,
    infer_cluster_topology,
)
from proofline.fleet.resources import _GIB, native_device, native_model, tiers
from proofline.hardware.devices import GPU
from proofline.serving.llm_moe import LLMConfig, LLMQuantSpec, _coerce_quant_spec


class Layout(NamedTuple):
    dp: int
    tp: int
    pp: int
    cp: int
    ep: int
    zero_stage: int
    pipeline_schedule: str
    deepep_overlap: bool
    sequence_parallel: bool


class Run(NamedTuple):
    ranks: int
    sequence: int
    batch: int
    micro_batch: int
    chunks: int
    skew: float
    efficiency: float
    remat: float
    traffic: float
    stored: float
    weight_reads: float


class Snapshot(NamedTuple):
    bandwidth_gbs: float
    pause_seconds: float
    asynchronous: bool


def _snapshot(
    ranks: int, topo: ClusterTopologySpec, storage: ClusterStorageSpec, rel: ClusterReliabilitySpec
) -> Snapshot:
    fs: float = min(ranks * storage.parallel_fs_bw_gbs_per_gpu, storage.parallel_fs_cluster_cap_gbs)
    if rel.checkpoint_mode == "sync_object_store":
        return Snapshot(
            min(ranks * storage.object_store_bw_gbs_per_gpu, storage.object_store_cluster_cap_gbs),
            storage.object_store_ttfb_ms / 1e3,
            False,
        )
    if rel.checkpoint_mode == "sync_parallel_fs":
        return Snapshot(fs, storage.parallel_fs_open_us / 1e6, False)
    if rel.checkpoint_mode == "async_local_nvme":
        nodes: int = (ranks - 1) // topo.ranks_per_node + 1
        fs = min(fs, nodes * storage.local_nvme_bw_gbs_per_node)
    return Snapshot(fs, rel.async_snapshot_pause_s, True)


@dataclass(frozen=True, slots=True)
class Plan:
    model: kernel.Model
    device: kernel.Device
    topology: ClusterTopologySpec
    storage: ClusterStorageSpec
    reliability: ClusterReliabilitySpec
    policy: profiles.Training
    run: Run
    usable: float

    def solve(self, layouts: Sequence[Layout]) -> list[kernel.Step]:
        return kernel.train(
            self.model,
            self.device,
            profiles.network(self.topology),
            self.run,
            self.policy,
            self.reliability,
            _snapshot(self.run.ranks, self.topology, self.storage, self.reliability),
            layouts,
        )

    def report(self, step: kernel.Step, gpu: GPU) -> dict[str, Any]:
        return _step_metrics(
            step,
            gpu,
            self.run.ranks,
            self.run.sequence * self.run.batch,
            self.usable,
            self.reliability,
        )


def _plan(
    cfg: LLMConfig,
    gpu: GPU,
    topology: ClusterTopologySpec,
    storage: ClusterStorageSpec,
    reliability: ClusterReliabilitySpec,
    quant: LLMQuantSpec,
    *,
    ranks: int,
    sequence: int,
    batch: int,
    micro_batch: int,
    chunks: int,
    skew: float,
    checkpointing: str,
    reserve: float,
) -> Plan:
    policy: profiles.Training = profiles.training()
    if checkpointing not in policy.activation:
        raise ValueError(
            f"unknown activation checkpointing policy {checkpointing!r}; choose from {sorted(policy.activation)}"
        )
    a: profiles.Activation = policy.activation[checkpointing]
    run: Run = Run(
        ranks,
        sequence,
        batch,
        micro_batch,
        chunks,
        skew,
        1.0,
        a.remat,
        a.traffic,
        a.stored,
        a.weight_reads,
    )
    return Plan(
        native_model(cfg, quant),
        native_device(gpu, quant, reserve),
        topology,
        storage,
        reliability,
        policy,
        run,
        gpu.usable_vram_bytes(reserve_gib=reserve),
    )


def _economics(rate: float, ranks: int, gpu: GPU) -> tuple[float, float, float]:
    days: float = 1e12 / max(rate, 1e-9) / 86400
    hourly: float = ranks * gpu.hourly_usd
    return days, hourly, days * 24 * hourly


def _step_metrics(
    s: kernel.Step,
    gpu: GPU,
    world_size: int,
    global_tokens_step: int,
    usable_vram_b: float,
    rel: ClusterReliabilitySpec,
) -> dict[str, Any]:
    r: kernel.Reliability = s.reliability
    tok_s_goodput: float = s.goodput
    days_per_1t, fleet_hourly_usd, usd_per_1t = _economics(tok_s_goodput, world_size, gpu)
    straggler_tax_ms: float = s.elapsed_ms - s.ideal_ms
    # Dominant cluster bottleneck breakdown (all in ms/step equivalent, including amortized ETTR tax)
    ettr_equiv_tax_ms = s.elapsed_ms * (1.0 / max(r.ettr, 1e-6) - 1.0)
    breakdown_ms = {
        "compute": round((s.compute_us * s.micro_batches) / 1e3, 3),
        "hbm_and_opt": round((s.hbm_us * s.micro_batches + s.optimizer_us) / 1e3, 3),
        "tp_comm_exposed": round((s.tp_us * s.micro_batches) / 1e3, 3),
        "ep_comm_exposed": round((s.ep_us * s.micro_batches) / 1e3, 3),
        "cp_comm_exposed": round((s.cp_us * s.micro_batches) / 1e3, 3),
        "pp_bubble_and_p2p": round((s.bubble_us + s.pp_us * s.micro_batches) / 1e3, 3),
        "dp_fsdp_exposed": round(s.dp_us / 1e3, 3),
        "straggler_tail": round(straggler_tax_ms, 3),
        "fault_and_checkpoint_ettr_equiv": round(ettr_equiv_tax_ms, 3),
    }
    dominant = max(breakdown_ms, key=breakdown_ms.__getitem__)

    return {
        "fits_vram": s.vram <= usable_vram_b,
        "vram_per_gpu_GiB": round(s.vram / _GIB, 3),
        "usable_vram_per_gpu_GiB": round(usable_vram_b / _GIB, 3),
        "vram_breakdown_GiB": {
            "weights": round(s.weights / _GIB, 3),
            "grads": round(s.gradients / _GIB, 3),
            "optimizer": round(s.optimizer / _GIB, 3),
            "activations": round(s.activations / _GIB, 3),
        },
        "num_microbatches": s.micro_batches,
        "micro_batch_seqs": s.micro_batch,
        "global_tokens_per_step": global_tokens_step,
        "sm_avail_ratio": round(s.sm_fraction, 4),
        "pipeline_bubble_pct": round(s.bubble_fraction * 100.0, 2),
        "ep_tiers_crossed": tiers(s.ep),
        "dp_tiers_crossed": tiers(s.dp),
        "concurrent_spine_contention": s.contention,
        "ep_fabric_share": round(s.ep_share, 3),
        "dp_fabric_share": round(s.dp_share, 3),
        "T_step_ideal_ms": round(s.ideal_ms, 3),
        "T_step_with_straggler_ms": round(s.elapsed_ms, 3),
        "straggler_tax_pct": round((s.stragglers.multiplier - 1.0) * 100.0, 2),
        "straggler_jitter_mult": round(s.stragglers.jitter, 4),
        "straggler_heavy_tail_mult": round(s.stragglers.heavy, 4),
        "step_mfu_ideal_pct": round(s.ideal_mfu, 2),
        "step_mfu_with_straggler_pct": round(s.mfu, 2),
        "ettr": round(r.ettr, 4),
        "ettr_pct": round(r.ettr * 100.0, 2),
        "effective_goodput_mfu_pct": round(s.mfu * r.ettr, 2),
        "tokens_per_sec_step": round(s.tokens_per_second, 1),
        "tokens_per_sec_cluster_goodput": round(tok_s_goodput, 1),
        "days_per_1t_tokens": round(days_per_1t, 3),
        "fleet_hourly_usd": round(fleet_hourly_usd, 2),
        "usd_per_1t_tokens": round(usd_per_1t, 2),
        "reliability": {
            "num_nodes": r.nodes,
            "mtbf_hours": round(r.mtbf_hours, 3),
            "expected_interrupts_per_day": round(24.0 / max(r.mtbf_hours, 1e-6), 3),
            "unique_checkpoint_GiB": round(r.snapshot_bytes / _GIB, 2),
            "checkpoint_mode": rel.checkpoint_mode,
            "checkpoint_stall_s": round(r.stall_seconds, 2),
            "checkpoint_bg_drain_s": round(r.drain_seconds, 2),
            "async_drain_overrun": r.drain_seconds > r.active_min * 60.0,
            "young_daly_optimal_interval_min": round(r.optimal_min, 2),
            "active_checkpoint_interval_min": round(r.active_min, 2),
            "ckpt_overhead_pct": round(r.overhead * 100.0, 3),
            "fault_recovery_overhead_pct": round(r.recovery * 100.0, 3),
        },
        "step_breakdown_ms": breakdown_ms,
        "dominant_bottleneck": dominant,
    }


def _roi_levers(
    plan: Plan, layout: Layout, base: Mapping[str, Any], gpu: GPU
) -> list[dict[str, Any]]:
    """Price isolated changes against the same immutable model and layout."""
    policy: profiles.Roi = profiles.roi()
    topology: ClusterTopologySpec = plan.topology
    rel: ClusterReliabilitySpec = plan.reliability
    run: Run = plan.run
    baseline_rate: float = base["tokens_per_sec_cluster_goodput"]
    baseline_cost: float = base["usd_per_1t_tokens"]
    levers: list[dict[str, Any]] = []

    def price(
        key: str, description: str, scenario: Plan = plan, candidate: Layout = layout
    ) -> None:
        step: kernel.Step = scenario.solve([candidate])[0]
        rate: float = round(step.goodput, 1)
        _, _, cost = _economics(step.goodput, run.ranks, gpu)
        levers.append(
            {
                "lever_id": key,
                "action": description,
                "goodput_gain_pct": round((rate / max(baseline_rate, 1e-9) - 1.0) * 100.0, 2),
                "new_goodput_mfu_pct": round(step.mfu * step.reliability.ettr, 2),
                "saved_usd_per_1t_tokens": round(baseline_cost - round(cost, 2), 2),
                "fits_vram": step.vram <= scenario.usable,
            }
        )

    price(
        "kernel_compute_plus_10pct",
        f"Optimize GEMM/Attention kernels ({policy.compute_scale - 1:+.0%} sustained compute)",
        replace(plan, run=run._replace(efficiency=policy.compute_scale)),
    )
    if layout.pipeline_schedule != "dualpipe" and layout.pp >= 2:
        price(
            "enable_dualpipe",
            "Adopt DualPipe bidirectional pipeline overlap",
            candidate=layout._replace(pipeline_schedule="dualpipe"),
        )
    if layout.ep > 1 and not layout.deepep_overlap:
        price(
            "enable_deepep_overlap",
            "Adopt DeepEP async dispatch/combine overlap",
            candidate=layout._replace(deepep_overlap=True),
        )
    if layout.ep > 1 and run.skew > policy.target_skew:
        price(
            "reduce_moe_skew",
            f"Improve MoE router load balance (skew {run.skew:.2f} -> {policy.target_skew:.2f})",
            replace(plan, run=run._replace(skew=policy.target_skew)),
        )
    if (
        topology.spine_oversubscription > policy.upgrade_above
        or topology.ecmp_collision_derate < policy.upgrade_below
    ):
        nonblocking: ClusterTopologySpec = replace(
            topology,
            name=f"{topology.name}_nonblocking",
            spine_oversubscription=1,
            ecmp_collision_derate=policy.target_derate,
            pfc_congestion_penalty=policy.target_penalty,
        )
        price(
            "upgrade_spine_nonblocking",
            "Upgrade Clos spine to 1:1 non-blocking adaptive routing",
            replace(plan, topology=nonblocking),
        )
    if rel.rank_jitter_cv > policy.jitter_threshold:
        stable: ClusterReliabilitySpec = replace(
            rel,
            rank_jitter_cv=rel.rank_jitter_cv * policy.jitter_scale,
            heavy_tail_prob_per_gpu_step=rel.heavy_tail_prob_per_gpu_step * policy.jitter_scale,
        )
        price(
            "cut_straggler_jitter_50pct",
            f"Mitigate stragglers (lock clocks/GC/telemetry, {policy.jitter_scale - 1:+.0%} jitter)",
            replace(plan, reliability=stable),
        )
    if rel.checkpoint_mode.startswith("sync_"):
        price(
            "switch_async_nvme_ckpt",
            "Switch blocking sync checkpoints to async local-NVMe staging",
            replace(plan, reliability=replace(rel, checkpoint_mode="async_local_nvme")),
        )
    if rel.restart_recovery_min > policy.recovery_threshold_min:
        price(
            "fast_spare_recovery_3min",
            f"Hot-spare elastic recovery ({rel.restart_recovery_min:.0f}m -> {policy.target_recovery_min:g}m restart)",
            replace(
                plan, reliability=replace(rel, restart_recovery_min=policy.target_recovery_min)
            ),
        )
    return sorted(levers, key=lambda row: row["goodput_gain_pct"], reverse=True)


def _strategy(layout: Layout, run: Run, activation: str) -> dict[str, Any]:
    return {
        **layout._asdict(),
        "vpp_chunks": run.chunks,
        "activation_checkpointing": activation,
        "moe_skew_factor": run.skew,
    }


def _training_report(
    plan: Plan,
    layout: Layout,
    step: kernel.Step,
    cfg: LLMConfig,
    gpu: GPU,
    quant: LLMQuantSpec,
    activation: str,
    include_roi: bool,
) -> dict[str, Any]:
    metrics: dict[str, Any] = plan.report(step, gpu)
    return _sanitize_json(
        {
            "kind": "cluster_training",
            "model": cfg.name,
            "device": gpu.name,
            "quant_label": quant.label,
            "world_size": plan.run.ranks,
            "strategy": _strategy(layout, plan.run, activation),
            "topology": plan.topology.to_dict(),
            "storage": plan.storage.to_dict(),
            **metrics,
            "roi_levers": _roi_levers(plan, layout, metrics, gpu) if include_roi else [],
            "provenance": "DERIVED_AND_ESTIMATED",
        }
    )


def analyze_cluster_training(
    cfg: LLMConfig,
    gpu: GPU | str | None = None,
    *,
    world_size: int | None = None,
    dp: int | None = None,
    tp: int | None = None,
    pp: int | None = None,
    cp: int | None = None,
    ep: int | None = None,
    zero_stage: int | None = None,
    seq_len: int | None = None,
    global_batch_seqs: int | None = None,
    micro_batch_seqs: int | None = None,
    quant: LLMQuantSpec | str | None = None,
    topology: ClusterTopologySpec | str | None = None,
    storage: ClusterStorageSpec | str | None = None,
    reliability: ClusterReliabilitySpec | None = None,
    pipeline_schedule: str | None = None,
    vpp_chunks: int | None = None,
    deepep_overlap: bool | None = None,
    sequence_parallel: bool | None = None,
    activation_checkpointing: str | None = None,
    moe_skew_factor: float | None = None,
    vram_reserve_gib: float | None = None,
    include_roi_levers: bool = True,
) -> dict[str, Any]:
    """Analyze 1k-10k+ GPU production training goodput, 4-tier congestion, stragglers, and ETTR."""
    if world_size is None:
        world_size = settings("cluster")["world_size"]
    if tp is None:
        tp = settings("cluster")["tp"]
    if pp is None:
        pp = settings("cluster")["pp"]
    if cp is None:
        cp = settings("cluster")["cp"]
    if ep is None:
        ep = settings("cluster")["ep"]
    if zero_stage is None:
        zero_stage = settings("cluster")["zero_stage"]
    if seq_len is None:
        seq_len = settings("cluster")["seq_len"]
    if global_batch_seqs is None:
        global_batch_seqs = settings("cluster")["global_batch_seqs"]
    if micro_batch_seqs is None:
        micro_batch_seqs = settings("cluster")["micro_batch_seqs"]
    if quant is None:
        quant = settings("cluster")["quant"]
    if pipeline_schedule is None:
        pipeline_schedule = settings("cluster")["schedule"]
    if vpp_chunks is None:
        vpp_chunks = settings("cluster")["vpp_chunks"]
    if activation_checkpointing is None:
        activation_checkpointing = settings("cluster")["act_ckpt"]
    if moe_skew_factor is None:
        moe_skew_factor = settings("cluster")["moe_skew"]
    if vram_reserve_gib is None:
        vram_reserve_gib = settings("fleet")["vram_reserve_gib"]
    if deepep_overlap is None:
        deepep_overlap = settings("fleet")["deepep_overlap"]
    if sequence_parallel is None:
        sequence_parallel = settings("fleet")["sequence_parallel"]
    ws = _strict_int(world_size, "world_size", min_val=1)
    tp_v = _strict_int(tp, "tp", min_val=1)
    pp_v = _strict_int(pp, "pp", min_val=1)
    cp_v = _strict_int(cp, "cp", min_val=1)
    ep_v = _strict_int(ep, "ep", min_val=1)
    zero_v = _strict_int(zero_stage, "zero_stage", min_val=0, max_val=3)
    slen = _strict_int(seq_len, "seq_len", min_val=1)
    gbs = _strict_int(global_batch_seqs, "global_batch_seqs", min_val=1)
    mbs = _strict_int(micro_batch_seqs, "micro_batch_seqs", min_val=1)
    vpp_v = _strict_int(vpp_chunks, "vpp_chunks", min_val=1)
    skew_v = _strict_float(moe_skew_factor, "moe_skew_factor", min_val=1.0)
    vres_v = _strict_float(vram_reserve_gib, "vram_reserve_gib", min_val=0.0)
    _strict_bool(deepep_overlap, "deepep_overlap")
    _strict_bool(sequence_parallel, "sequence_parallel")
    if pipeline_schedule not in _PIPELINE_SCHEDULES:
        raise ValueError(
            f"pipeline_schedule must be one of {_PIPELINE_SCHEDULES}, got {pipeline_schedule!r}"
        )

    model_parallel = tp_v * pp_v * cp_v
    if dp is None:
        if ws % model_parallel != 0:
            raise ValueError(f"world_size={ws} must be divisible by tp*pp*cp={model_parallel}")
        dp_v = ws // model_parallel
    else:
        dp_v = _strict_int(dp, "dp", min_val=1)
        if dp_v * model_parallel != ws:
            raise ValueError(f"dp*tp*pp*cp ({dp_v * model_parallel}) must equal world_size ({ws})")

    if ep_v > 1:
        if not cfg.is_moe:
            raise ValueError("ep > 1 requires an MoE LLMConfig")
        if (dp_v * tp_v * cp_v) % ep_v != 0:
            raise ValueError(f"ep={ep_v} must divide dp*tp*cp={dp_v * tp_v * cp_v}")
        if cfg.n_routed_experts % ep_v != 0:
            raise ValueError(f"ep={ep_v} must divide n_routed_experts={cfg.n_routed_experts}")

    g = _resolve_gpu(gpu)
    topo = infer_cluster_topology(g, topology)
    stor = infer_cluster_storage(storage)
    rel = reliability or default_reliability()
    qspec = _coerce_quant_spec(quant)
    eff_sp = sequence_parallel and (tp_v > 1)

    plan: Plan = _plan(
        cfg,
        g,
        topo,
        stor,
        rel,
        qspec,
        ranks=ws,
        sequence=slen,
        batch=gbs,
        micro_batch=mbs,
        chunks=vpp_v,
        skew=skew_v,
        checkpointing=activation_checkpointing,
        reserve=vres_v,
    )
    layout: Layout = Layout(
        dp_v, tp_v, pp_v, cp_v, ep_v, zero_v, pipeline_schedule, deepep_overlap, eff_sp
    )
    return _training_report(
        plan,
        layout,
        plan.solve([layout])[0],
        cfg,
        g,
        qspec,
        activation_checkpointing,
        include_roi_levers,
    )


def _placements(cfg: LLMConfig, ranks: int, batch: int, policy: profiles.Search) -> list[Layout]:
    """Cross configurable axes only where they describe distinct placements."""
    candidates: list[Layout] = []
    for tp, pp, cp in product(policy.tp, policy.pp, policy.cp):
        width: int = tp * pp * cp
        if cfg.n_q_heads % tp or pp > cfg.n_layers or ranks % width:
            continue
        dp: int = ranks // width
        if dp > batch:
            continue
        for ep in policy.ep if cfg.is_moe else (1,):
            if cfg.n_routed_experts % ep or (dp * tp * cp) % ep:
                continue
            choices = product(
                policy.schedules if pp > 1 else ("1f1b",),
                policy.zero if dp > 1 else (0,),
                policy.overlap if ep > 1 else (False,),
                policy.sequence_parallel if tp > 1 else (False,),
            )
            for sched, zero, asynchronous, sp in choices:
                candidates.append(Layout(dp, tp, pp, cp, ep, zero, sched, asynchronous, sp))
    return candidates


def recommend_cluster_training(
    cfg: LLMConfig,
    gpu: GPU | str | None = None,
    *,
    world_size: int | None = None,
    seq_len: int | None = None,
    global_batch_seqs: int | None = None,
    quant: LLMQuantSpec | str | None = None,
    topology: ClusterTopologySpec | str | None = None,
    storage: ClusterStorageSpec | str | None = None,
    reliability: ClusterReliabilitySpec | None = None,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Rank configured parallel layouts by goodput, then by per-rank VRAM."""
    if world_size is None:
        world_size = settings("cluster")["world_size"]
    if seq_len is None:
        seq_len = settings("cluster")["seq_len"]
    if global_batch_seqs is None:
        global_batch_seqs = settings("cluster")["global_batch_seqs"]
    if quant is None:
        quant = settings("cluster")["quant"]
    if top_k is None:
        top_k = settings("cluster")["top_k"]
    ws = _strict_int(world_size, "world_size", min_val=1)
    k_top = _strict_int(top_k, "top_k", min_val=1, max_val=20)
    g = _resolve_gpu(gpu)
    topo = infer_cluster_topology(g, topology)
    stor = infer_cluster_storage(storage)
    rel = reliability or default_reliability()

    seq: int = _strict_int(seq_len, "seq_len", min_val=1)
    batch: int = _strict_int(global_batch_seqs, "global_batch_seqs", min_val=1)
    search: profiles.Search = profiles.search()
    spec: LLMQuantSpec = _coerce_quant_spec(quant)
    layouts: list[Layout] = _placements(cfg, ws, batch, search)

    plan: Plan = _plan(
        cfg,
        g,
        topo,
        stor,
        rel,
        spec,
        ranks=ws,
        sequence=seq,
        batch=batch,
        micro_batch=search.micro_batch,
        chunks=search.chunks,
        skew=search.skew,
        checkpointing=search.activation,
        reserve=search.reserve_gib,
    )
    steps: list[kernel.Step] = plan.solve(layouts)
    usable: float = plan.usable
    # Legacy tie-breaking uses reported (decimal-rounded) throughput and GiB.
    fitting: list[int] = [i for i, s in enumerate(steps) if s.vram <= usable]
    fitting.sort(key=lambda i: (-round(steps[i].goodput, 1), round(steps[i].vram / _GIB, 3)))
    best: dict[str, Any] | None = None
    ranked: list[dict[str, Any]] = []
    for index in fitting[:k_top]:
        layout: Layout = layouts[index]

        metrics: dict[str, Any] = plan.report(steps[index], g)
        strategy: dict[str, Any] = _strategy(layout, plan.run, search.activation)
        if best is None:
            best = _training_report(
                plan, layout, steps[index], cfg, g, spec, search.activation, True
            )
        ranked.append(
            {
                "strategy": strategy,
                **{
                    key: metrics[key]
                    for key in (
                        "effective_goodput_mfu_pct",
                        "step_mfu_ideal_pct",
                        "ettr_pct",
                        "tokens_per_sec_cluster_goodput",
                        "usd_per_1t_tokens",
                        "vram_per_gpu_GiB",
                        "dominant_bottleneck",
                    )
                },
            }
        )
    return _sanitize_json(
        {
            "kind": "cluster_training_recommend",
            "model": cfg.name,
            "device": g.name,
            "topology": topo.name,
            "world_size": ws,
            "num_candidates_evaluated": len(layouts),
            "num_fitting": len(fitting),
            "best": best,
            "top_candidates": ranked,
        }
    )


def prove_cluster_training_z3(
    report: Mapping[str, Any],
    *,
    min_goodput_mfu_pct: float | None = None,
    min_ettr: float | None = None,
    max_usd_per_1t_tokens: float | None = None,
    require_tp_in_scale_up: bool = True,
) -> dict[str, Any]:
    """Z3 SMT feasibility & UNSAT conflict-core check over cluster training targets."""
    if min_goodput_mfu_pct is None:
        min_goodput_mfu_pct = settings("cluster")["min_goodput_mfu"]
    if min_ettr is None:
        min_ettr = settings("cluster")["min_ettr"]
    _strict_float(min_goodput_mfu_pct, "min_goodput_mfu_pct", min_val=0.0, max_val=100.0)
    _strict_float(min_ettr, "min_ettr", min_val=0.0, max_val=1.0)
    if max_usd_per_1t_tokens is not None:
        _strict_float(max_usd_per_1t_tokens, "max_usd_per_1t_tokens", exclusive_min=0.0)
    try:
        import z3
    except ImportError:
        return {"z3_available": False, "status": "UNAVAILABLE", "feasible": None, "unsat_core": []}

    s = z3.Solver()
    s.set(unsat_core=True)

    vram_used = z3.RealVal(str(report["vram_per_gpu_GiB"]))
    vram_usable = z3.RealVal(str(report["usable_vram_per_gpu_GiB"]))
    tp_deg = z3.IntVal(int(report["strategy"]["tp"]))
    su_size = z3.IntVal(int(report["topology"]["scale_up_domain_size"]))
    goodput_mfu = z3.RealVal(str(report["effective_goodput_mfu_pct"]))
    ettr_val = z3.RealVal(str(report["ettr"]))
    usd_1t = z3.RealVal(str(report["usd_per_1t_tokens"]))

    # The capacity predicate is computed before rounding the GiB display fields.
    fits: bool = report.get("fits_vram", True)
    s.assert_and_track(z3.And(fits, vram_used <= vram_usable), z3.Bool("vram_fit"))
    if require_tp_in_scale_up:
        s.assert_and_track(tp_deg <= su_size, z3.Bool("tp_within_scale_up_domain"))
    s.assert_and_track(
        goodput_mfu >= z3.RealVal(str(min_goodput_mfu_pct)), z3.Bool("target_goodput_mfu_pct")
    )
    s.assert_and_track(ettr_val >= z3.RealVal(str(min_ettr)), z3.Bool("target_min_ettr"))
    if max_usd_per_1t_tokens is not None:
        s.assert_and_track(
            usd_1t <= z3.RealVal(str(max_usd_per_1t_tokens)), z3.Bool("target_max_usd_per_1t")
        )

    chk = s.check()
    core = sorted(str(c) for c in s.unsat_core()) if chk == z3.unsat else []
    return {
        "z3_available": True,
        "status": "SAT" if chk == z3.sat else ("UNSAT" if chk == z3.unsat else "UNKNOWN"),
        "feasible": chk == z3.sat,
        "unsat_core": core,
        "checked_targets": {
            "min_goodput_mfu_pct": min_goodput_mfu_pct,
            "min_ettr": min_ettr,
            "max_usd_per_1t_tokens": max_usd_per_1t_tokens,
            "require_tp_in_scale_up": require_tp_in_scale_up,
        },
    }
