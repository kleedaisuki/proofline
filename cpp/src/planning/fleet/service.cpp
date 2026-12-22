#include <algorithm>
#include <proofline/decimal.hpp>
#include <proofline/fleet.hpp>
#include <stdexcept>

namespace proofline::fleet {
namespace {
struct Synchronization {
    double millis;
    Collective expert_exchange;
};

Synchronization
sync(const Service& s, Count tp, Count ep, double hidden_bytes, double depth) {
    const auto tensor =
        collective(s.fabric, Operation::reduce, hidden_bytes, tp, 1, 1, 1, s.load, true, true);
    const auto expert = ep > 1 && s.model.moe_layers > 0 ? collective(
                                                               s.fabric,
                                                               Operation::exchange,
                                                               hidden_bytes * s.model.top_k,
                                                               ep,
                                                               1,
                                                               s.skew,
                                                               1,
                                                               s.load,
                                                               false,
                                                               true
                                                           )
                                                         : Collective{};
    const double total = decimal::round_scaled(tensor.duration_us, 1000)
                         + decimal::round_scaled(expert.duration_us, 1000);
    return {(2.0 * s.model.layers * total * depth) / 1e3, expert};
}
} // namespace

Prefill
prefill(const Service& s, Count tp, Count ep, Prefill prompts, double hit_rate, double depth) {
    if (tp <= 0 || ep <= 0)
        throw std::invalid_argument("prefill: expected positive degrees");
    const auto& m = s.model;
    const auto& gpu = s.device;
    const double weights = s.backbone_bytes / tp + s.expert_bytes / std::max(tp, ep);
    const auto latency = [&](double prompt) {
        const double tokens = std::max(1.0, prompt * (1 - hit_rate));
        const double gemm = 2 * tokens * m.active_params * depth / tp;
        const double attention = std::max<Count>(1, m.attention_layers)
                                 * tokens
                                 * prompt
                                 * m.query_heads
                                 * m.head_width
                                 * depth
                                 / tp;
        const double compute = (gemm + attention) / gpu.flops_per_sec * 1e3;
        const double hbm =
            (weights * depth + tokens * s.kv_per_token / tp) / gpu.bytes_per_sec * 1e3;
        return std::max(compute, hbm)
               + sync(s, tp, ep, tokens * m.width * m.activation_bytes, depth).millis;
    };
    return {
        latency(prompts.mean),
        latency(prompts.p50),
        latency(prompts.p95),
        latency(prompts.p99)
    };
}

std::vector<Decode>
decode(
    const Service& s,
    Count tp,
    Count ep,
    std::span<const Count> batches,
    std::span<const double> depths
) {
    if (tp <= 0 || ep <= 0 || batches.size() != depths.size())
        throw std::invalid_argument(
            "decode: expected positive degrees and paired batches and depths"
        );
    const auto& m = s.model;
    const auto& gpu = s.device;
    const Count group = std::max(tp, ep);
    const double mean = straggler(group, s.tail).multiplier;
    const double p95 = straggler(group, s.tail, 0.95).multiplier;
    const double p99 = straggler(group, s.tail, 0.99).multiplier;
    std::vector<Decode> results;
    results.reserve(batches.size());
    for (std::size_t i = 0; i < batches.size(); ++i) {
        const double batch = static_cast<double>(batches[i]);
        const double depth = depths[i];
        double weights = s.backbone_bytes / tp;
        if (m.moe_layers > 0) {
            const double hot = std::min(m.experts, batch * m.top_k * s.skew);
            weights += m.moe_layers * (hot / group) * m.expert_unit * m.weight_bytes;
        }
        const double kv = batch * s.context * s.kv_per_token / group;
        const double hbm = (weights + kv) * depth / gpu.bytes_per_sec * 1e3;
        const double gemm =
            2 * batch * m.active_params * (m.moe_layers > 0 ? s.skew : 1.0) * depth / group;
        const double attention = 2
                                 * batch
                                 * s.context
                                 * std::max<Count>(1, m.attention_layers)
                                 * m.query_heads
                                 * m.head_width
                                 * depth
                                 / group;
        const double compute = (gemm + attention) / gpu.flops_per_sec * 1e3;
        const double serial = m.layers * s.launches * gpu.step_seconds * depth * 1e3;
        const double tokens = std::max(1.0, batch / (group / tp));
        const auto communication = sync(s, tp, ep, tokens * m.width * m.activation_bytes, depth);
        const double latency = std::max({compute, hbm, serial}) + communication.millis;
        results.push_back(
            {latency * mean,
             latency * p95,
             latency * p99,
             compute,
             hbm,
             communication.millis,
             p99,
             communication.expert_exchange}
        );
    }
    return results;
}
} // namespace proofline::fleet
