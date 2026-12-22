#include <algorithm>
#include <cmath>
#include <proofline/decimal.hpp>
#include <proofline/fleet.hpp>
#include <stdexcept>

namespace proofline::fleet {

double
mtbf_hours(Count ranks, Count nodes, double gpu_afr, double node_afr) {
    constexpr double hours_per_year = 24 * 365;
    const double failure_rate = (ranks * gpu_afr + nodes * node_afr) / hours_per_year;
    return failure_rate > 0 ? 1 / failure_rate : 1e6;
}

namespace {
Count
divide(Count x, Count y) {
    return x > 0 ? (x - 1) / y + 1 : 0;
}

struct Stage {
    Count layers, moe, attention, local_seq, expert_dp;
    double tokens, skew, backbone, experts, hidden, peak_us;
};

Stage
stage_shape(Step& s, const Model& m, const Training& t, const Device& gpu, const Layout& l) {
    const Count seqs = divide(t.batch, l.dp);
    s.micro_batch = std::min(t.micro_batch, seqs);
    s.micro_batches = divide(seqs, s.micro_batch);
    const Count layers = divide(m.layers, l.pp);
    const Count moe = divide(m.moe_layers, l.pp);
    const Count local = divide(t.sequence, l.cp);
    const double tokens = static_cast<double>(s.micro_batch) * local;
    const double skew =
        m.moe_layers && l.ep > 1 ? std::min<double>(l.ep, std::max(1.0, t.skew)) : 1;
    return {
        layers,
        moe,
        divide(m.attention_layers, l.pp),
        local,
        std::max<Count>(1, (t.ranks / l.pp) / l.ep),
        tokens,
        skew,
        layers * m.backbone_layer + m.embeddings / l.pp,
        moe * (m.experts / l.ep) * m.expert_unit,
        tokens * m.width * m.activation_bytes,
        gpu.flops_per_sec * t.efficiency / 1e6
    };
}

void
allocate(Step& s, const Model& m, const Training& t, const Layout& l, const Stage& stage) {
    // At ZeRO stage n, the corresponding gradient/optimizer/weight buffers are
    // sharded across independent data replicas. Experts have a distinct DP degree.
    const auto resident = [&](int threshold) {
        const double dense =
            stage.backbone / (static_cast<double>(l.tp) * (l.zero >= threshold ? l.dp : 1));
        const double experts = stage.experts / (l.zero >= threshold ? stage.expert_dp : 1);
        return dense + experts;
    };
    const bool dual = l.pipeline == Pipeline::bidirectional && l.pp >= 2;
    const double copies = dual ? t.duplicate_weights : 1;
    s.weights = resident(3) * m.weight_bytes * copies;
    s.gradients = resident(2) * std::max(t.gradient_bytes, m.weight_bytes) * copies;
    s.optimizer = resident(1) * t.optimizer_bytes;
    const double in_flight = l.pipeline == Pipeline::split_backward
                                 ? std::ceil(t.inflight_multiplier * l.pp)
                                 : static_cast<double>(l.pp) + dual;
    const double stored = std::min<double>(s.micro_batches, in_flight);
    s.activations = stored
                    * stage.layers
                    * stage.tokens
                    * m.width
                    * m.activation_bytes
                    * t.activation.stored
                    / (l.sequence_parallel ? l.tp : 1);
}

struct Synchronization {
    double tensor, context, expert, pipeline, replica, traffic;
};

Synchronization
synchronize(
    Step& s,
    const Model& m,
    const Training& t,
    const Network& fabric,
    const Device& gpu,
    const Layout& l,
    const Stage& stage
) {
    const Count ep_stride = l.ep <= l.dp * l.cp ? l.tp : 1;
    const Count dp_stride = t.ranks / l.dp;
    const bool remote_ep =
        m.moe_layers > 0 && l.ep > std::max<Count>(1, fabric.scale_up_size / ep_stride);
    const bool remote_dp = l.dp > std::max<Count>(1, fabric.scale_up_size / dp_stride);
    s.ep_share = s.dp_share = 1;
    s.contention = remote_ep && remote_dp;
    const double grad = std::max(t.gradient_bytes, m.weight_bytes);
    double load = remote_ep || remote_dp ? t.remote_load : t.local_load;
    if (s.contention) {
        const double ep_demand =
            s.micro_batches * 4.0 * stage.moe * stage.hidden * m.top_k * stage.skew;
        const double dp_demand =
            (stage.backbone / l.tp + stage.experts) * grad * (l.zero == 3 ? 3 : 2);
        if (ep_demand + dp_demand > 0) {
            s.ep_share =
                std::clamp(ep_demand / (ep_demand + dp_demand), t.min_ep_share, t.max_ep_share);
            s.dp_share = 1 - s.ep_share;
            load = t.contended_load;
        }
    }

    const auto time = [](const Collective& c) {
        return decimal::round_scaled(c.duration_us, 1000);
    };
    const auto tensor = collective(
        fabric,
        l.sequence_parallel ? Operation::gather : Operation::reduce,
        stage.hidden,
        l.tp,
        1,
        1,
        1,
        t.tensor_load,
        true,
        true
    );
    const double tp_calls = 4.0 * stage.layers * (l.sequence_parallel ? 2 : 1);
    const double cp_kv = stage.tokens
                         * m.kv_heads
                         * m.head_width
                         * m.activation_bytes
                         / std::min<double>(l.tp, m.kv_heads);
    const auto context =
        collective(fabric, Operation::send, cp_kv, l.cp, l.tp, 1, 1, t.context_load, false, true);
    if (m.moe_layers > 0 && l.ep > 1) {
        s.ep = collective(
            fabric,
            Operation::exchange,
            stage.hidden * m.top_k,
            l.ep,
            ep_stride,
            t.skew,
            s.ep_share,
            load,
            l.overlap,
            l.overlap
        );
    }
    const auto pipe = collective(
        fabric,
        Operation::send,
        stage.hidden,
        l.pp > 1 ? 2 : 1,
        l.tp * l.cp,
        1,
        1,
        t.pipeline_load,
        false,
        true
    );
    const double hops = 2.0 * (l.pipeline == Pipeline::interleaved ? t.chunks : 1);

    // Data sync is per step, except for ZeRO-3 layer-wise gathers on both passes.
    const Operation dp_op = l.zero >= 2 ? Operation::scatter : Operation::reduce;
    const auto replica = [&](Operation op, double bytes, Count ranks, Count stride) {
        return collective(fabric, op, bytes, ranks, stride, 1, s.dp_share, load, false, true);
    };
    double dp_us = 0;
    if (l.dp > 1) {
        s.dp = replica(dp_op, stage.backbone / l.tp * grad, l.dp, dp_stride);
        dp_us = time(s.dp) * (l.zero == 2 ? 2 : 1);
        if (l.zero == 3) {
            const auto gather = replica(
                Operation::gather,
                m.backbone_layer / l.tp * m.weight_bytes,
                l.dp,
                dp_stride
            );
            dp_us += time(gather) * 2 * stage.layers * s.micro_batches;
        }
        if (m.moe_layers > 0 && stage.expert_dp > 1) {
            const Count stride = dp_stride * std::max<Count>(1, l.ep / l.tp);
            dp_us += time(replica(dp_op, stage.experts * grad, stage.expert_dp, stride))
                     * (l.zero == 2 ? 2 : 1);
            if (l.zero == 3) {
                const auto gather = replica(
                    Operation::gather,
                    stage.experts / stage.moe * m.weight_bytes,
                    stage.expert_dp,
                    stride
                );
                dp_us += time(gather) * 2 * stage.moe * s.micro_batches;
            }
        }
    }
    Count reserved = std::max({tensor.sms, s.ep.sms, s.dp.sms, pipe.sms});
    if (l.overlap && m.moe_layers > 0 && l.ep > 1)
        reserved = std::max(
            reserved,
            std::clamp(gpu.sms / t.overlap_divisor, t.min_overlap_sms, t.max_overlap_sms)
        );
    s.sm_fraction =
        std::max(t.min_compute_fraction, static_cast<double>(gpu.sms - reserved) / gpu.sms);
    return {
        time(tensor) * tp_calls,
        time(context) * (l.cp - 1) * stage.attention * 3,
        time(s.ep) * 4 * stage.moe,
        time(pipe) * hops,
        dp_us,
        2 * tensor.bytes() * tp_calls + 2 * s.ep.bytes() * 4 * stage.moe
    };
}

double
bubble(const Model& m, const Training& t, const Layout& l, Count micro_batches) {
    if (l.pp <= 1)
        return 0;
    const double idle = static_cast<double>(l.pp - 1);
    const double b = static_cast<double>(micro_batches);
    const bool saturated = micro_batches / 2 >= l.pp;
    switch (l.pipeline) {
    case Pipeline::simple:
        return idle / (b + idle);
    case Pipeline::interleaved: {
        const Count chunks = std::max<Count>(1, std::min(t.chunks, m.layers / l.pp));
        return idle / (chunks * b + idle);
    }
    case Pipeline::split_backward:
        return (saturated ? t.full_bubble : t.sparse_bubble) * idle / (b + idle);
    case Pipeline::bidirectional: {
        if (!saturated)
            return idle / (t.dual_short_factor * b + idle);
        const double effective = std::max(0.0, 0.5 * l.pp - 1);
        return effective / (b + std::max(1.0, effective));
    }
    }
    throw std::invalid_argument("pipeline: unknown schedule");
}

void
time_step(
    Step& s,
    const Model& m,
    const Training& t,
    const Device& gpu,
    const Layout& l,
    const Stage& stage,
    const Synchronization& sync
) {
    const double dense =
        stage.layers * m.backbone_layer + stage.moe * m.active_experts_per_layer * stage.skew;
    const double gemm = 2.0 * stage.tokens * dense / l.tp
                        + 2.0 * stage.tokens * (m.vocab * m.width) / (l.tp * l.pp);
    const double attention = static_cast<double>(stage.attention)
                             * s.micro_batch
                             * t.sequence
                             * stage.local_seq
                             * m.query_heads
                             * m.head_width
                             / l.tp;
    const double weights = (stage.layers * (m.backbone_layer / l.tp)
                            + stage.moe * (m.active_experts_per_layer * stage.skew / l.tp)
                            + m.embeddings / (l.tp * l.pp))
                           * m.weight_bytes;
    const double activations = stage.layers
                               * stage.tokens
                               * m.width
                               * m.activation_bytes
                               * t.activation.traffic
                               / (l.sequence_parallel ? l.tp : 1);
    s.compute_us = (gemm + attention) * t.activation.remat / stage.peak_us / s.sm_fraction;
    s.hbm_us = (weights * t.activation.weight_reads + activations + sync.traffic)
               / (gpu.bytes_per_sec / 1e6);
    const double serial = stage.layers * t.launches_per_layer * gpu.step_seconds * 1e6;
    const bool dual = l.pipeline == Pipeline::bidirectional && l.pp >= 2;
    const double overlap = dual ? (l.overlap ? t.dual_ep_overlap_async : t.dual_ep_overlap)
                                : (l.overlap ? t.ep_overlap_async : t.ep_overlap);
    const double hidden = std::min(sync.expert * overlap, s.compute_us * t.compute_overlap);
    s.ep_us = std::max(0.0, sync.expert - hidden);
    s.tp_us = sync.tensor * (l.sequence_parallel ? t.sp_exposure : t.tp_exposure);
    s.cp_us = std::max(
        0.0,
        sync.context - t.cp_overlap * (attention * t.activation.remat / stage.peak_us)
    );
    s.pp_us = sync.pipeline * t.pp_exposure;
    const double active =
        (std::max({s.compute_us, s.hbm_us, serial, hidden}) + s.tp_us + s.ep_us + s.cp_us + s.pp_us)
        * s.micro_batches;
    s.bubble_fraction = bubble(m, t, l, s.micro_batches);
    s.bubble_us = active * (s.bubble_fraction / std::max(1e-6, 1 - s.bubble_fraction));
    s.dp_us = std::max(0.0, sync.replica - active * (l.zero == 3 ? t.zero_overlap : t.dp_overlap));
    s.optimizer_us = (s.weights + s.gradients + s.optimizer) * 2 / (gpu.bytes_per_sec / 1e6);
    s.ideal_ms = (active + s.bubble_us + s.dp_us + s.optimizer_us) / 1e3;
}

Reliability
checkpoint(
    const Recovery& r,
    const Model& m,
    const Training& t,
    const Network& fabric,
    const Device& gpu,
    const Step& step
) {
    const Count nodes = divide(t.ranks, fabric.ranks_per_node);
    const double mtbf = mtbf_hours(t.ranks, nodes, r.gpu_afr, r.node_afr);
    const double payload = m.total_params * (m.weight_bytes + t.optimizer_bytes);
    const double write_s = payload / (r.checkpoint_gbs * 1e9);
    const double pause_s =
        r.pause_seconds
        + (r.asynchronous ? (step.weights + step.optimizer) / (gpu.host_gbs * 1e9) : write_s);
    const double drain_s = r.asynchronous ? write_s : 0;
    // Young-Daly interval plus backpressure when a pending asynchronous write
    // would otherwise overlap the start of the next snapshot.
    const double optimal = std::clamp(
        std::sqrt(2 * std::max(pause_s / 60, 1e-4) * (mtbf * 60)),
        r.min_interval,
        r.max_interval
    );
    const double interval = r.interval_min.value_or(optimal);
    const double stall = pause_s / 60 + std::max(0.0, drain_s - interval * 60) / 60;
    const double overhead = stall / std::max(interval, 1e-6);
    const double recovery = (r.restart_min + 0.5 * interval) / std::max(mtbf * 60, 1e-6);
    return {
        nodes,
        mtbf,
        payload,
        stall * 60,
        drain_s,
        optimal,
        interval,
        overhead,
        recovery,
        1 / (1 + overhead + recovery)
    };
}

void
validate_layout(const Layout& l, Count ranks) {
    Count remaining = ranks;
    for (const Count degree : {l.pp, l.dp, l.tp, l.cp}) {
        if (degree <= 0 || remaining % degree != 0)
            throw std::invalid_argument("training: inconsistent parallel degrees");
        remaining /= degree;
    }
    if (remaining != 1 || l.ep <= 0 || (ranks / l.pp) % l.ep != 0)
        throw std::invalid_argument("training: invalid expert group or world size");
}
} // namespace

std::vector<Step>
train(
    const Model& m,
    const Device& gpu,
    const Network& fabric,
    const Training& t,
    const Recovery& r,
    std::span<const Layout> layouts
) {
    if (t.batch <= 0
        || t.micro_batch <= 0
        || t.sequence <= 0
        || t.ranks <= 0
        || gpu.sms <= 0
        || t.overlap_divisor <= 0
        || t.max_overlap_sms < t.min_overlap_sms
        || t.max_ep_share < t.min_ep_share
        || r.max_interval < r.min_interval
        || fabric.ranks_per_node <= 0
        || m.kv_heads <= 0)
        throw std::invalid_argument("training: invalid problem dimensions or policy ranges");
    const double tokens = static_cast<double>(t.batch) * t.sequence;
    const double work = 6 * tokens * m.active_params
                        + 6.0
                              * m.attention_layers
                              * t.batch
                              * t.sequence
                              * t.sequence
                              * m.query_heads
                              * m.head_width
                              * 0.5;
    const double peak = t.ranks * gpu.flops_per_sec;
    const auto tail = straggler(t.ranks, r.stragglers);
    std::vector<Step> results;
    results.reserve(layouts.size());
    for (const auto& layout : layouts) {
        validate_layout(layout, t.ranks);
        auto& step = results.emplace_back();
        const auto shape = stage_shape(step, m, t, gpu, layout);
        allocate(step, m, t, layout, shape);
        const auto sync = synchronize(step, m, t, fabric, gpu, layout, shape);
        time_step(step, m, t, gpu, layout, shape, sync);
        step.stragglers = tail;
        step.elapsed_ms = step.ideal_ms * tail.multiplier;
        step.reliability = checkpoint(r, m, t, fabric, gpu, step);
        step.ideal_mfu = work / (step.ideal_ms * 1e-3 * peak) * 100;
        step.mfu = work / (step.elapsed_ms * 1e-3 * peak) * 100;
        step.tokens_per_second = tokens / (step.elapsed_ms * 1e-3);
    }
    return results;
}
} // namespace proofline::fleet
