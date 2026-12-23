#include "proofline/kernels/attention_forward.hpp"

#include <utility>

namespace proofline::kernels::flash {
namespace {
Count
split_count(const Forward& request, const Machine& m, const Policy& p, const ForwardPlan& plan) {
    const Shape& s = request.shape;
    if (!request.inference
        || !plan.tile.feasible
        || s.nq > p.decode_query_limit
        || plan.base_ctas >= std::floor(p.decode_grid_fraction * m.sms)
        || s.nkv < 2ULL * plan.tile.columns)
        return 1;
    const Count by_keys = s.nkv / std::max<Count>(p.decode_min_split_tokens, plan.tile.columns);
    const Count cap = std::min(by_keys, p.decode_max_splits);
    const double goal = std::ceil(p.decode_target_waves * m.sms / plan.base_ctas);
    return std::max<Count>(1, goal >= double(cap) ? cap : static_cast<Count>(goal));
}

double
compulsory(const Forward& request, const Shape& s, double output, bool deduplicate) {
    const double q = request.q_bytes.value_or(double(s.heads) * s.nq * s.qk * s.bytes);
    const double k = request.k_bytes.value_or(double(s.batches) * s.hk * s.nkv * s.qk * s.bytes);
    const double v = request.v_bytes.value_or(double(s.batches) * s.hv * s.nkv * s.value * s.bytes);
    const double inputs = deduplicate && request.packed       ? q
                          : deduplicate && request.aliased_qk ? q + v
                                                              : q + k + v;
    return inputs + output + request.mask_bytes;
}
} // namespace

fusion::TileSpace
tile_space(
    std::span<const std::uint32_t> rows,
    std::span<const std::uint32_t> columns,
    std::span<const std::uint32_t> threads,
    Count wide_threshold,
    bool backward
) {
    if (threads.empty())
        throw std::invalid_argument("Attention requires a thread setting");
    const auto maximum = *std::max_element(threads.begin(), threads.end());
    std::vector<fusion::Tile> tiles;
    for (const auto r : rows) {
        for (const auto c : columns) {
            if ((backward ? std::max(r, c) : r) >= wide_threshold)
                tiles.push_back({r, c, maximum});
            else
                for (const auto t : threads)
                    tiles.push_back({r, c, t});
        }
    }
    return fusion::TileSpace(std::move(tiles));
}

ForwardPlan
plan_forward(
    const Forward& request,
    const Machine& m,
    const Policy& p,
    const fusion::TileSpace& tiles,
    const performance::AttentionAccounting& accounting,
    std::span<const Access> baseline
) {
    const Shape& s = request.shape;
    ForwardPlan plan;
    plan.group = s.hk == s.hv ? s.group(s.hk) : 1;
    if (s.hk != s.hv) {
        if (s.hk && s.hq % s.hk == 0)
            plan.key_group = s.hq / s.hk;
        if (s.hv && s.hq % s.hv == 0)
            plan.value_group = s.hq / s.hv;
    }
    plan.output = request.output_bytes.value_or(double(s.heads) * s.nq * s.value * s.bytes);
    for (const Access& row : baseline)
        plan.unfused += row.traffic;
    const double launches =
        static_cast<double>(std::max<std::size_t>(1, baseline.size())) * m.launch;
    if (s.empty()) {
        plan.empty = true;
        if (!plan.output || baseline.empty())
            plan.unfused = plan.output;
        plan.main = request.native_sdpa && baseline.size() == 1 && plan.output > 0
                        ? baseline[0].traffic
                        : plan.output;
        plan.unfused_us =
            std::max(plan.unfused / m.bandwidth, plan.output > 0 ? launches : m.launch) * 1e6;
        plan.main_us = std::max(plan.main / m.bandwidth, m.launch) * 1e6;
        return plan;
    }
    plan.tile = allocate(s, m, p, tiles, request.max_registers, false, plan.group);
    const Count rows = grid_product(s.nq, plan.group);
    const Count blocks = 1 + (rows - 1) / plan.tile.rows;
    plan.base_ctas = grid_product(std::max<Count>(1, s.heads / plan.group), blocks);
    plan.split = split_count(request, m, p, plan);
    plan.ctas = grid_product(plan.base_ctas, plan.split);
    plan.wave = wave_efficiency(double(plan.ctas), m);

    // Native SDPA has already deduplicated broadcast reads. A fused epilogue
    // replaces the observed output without changing those reads.
    double base = compulsory(request, s, plan.output, true);
    if (baseline.empty())
        plan.unfused = compulsory(request, s, plan.output, false);
    if (request.native_sdpa && !request.absorbed_gqa && !baseline.empty()) {
        base = baseline.front().traffic;
        if (baseline.size() > 1) {
            const double original = baseline.front().output.value_or(plan.output);
            plan.output = baseline.back().output.value_or(plan.output);
            base = std::max(0., base - original + plan.output);
        }
    }
    plan.main = base;
    if (plan.split > 1) {
        plan.reduction_ctas = grid_product(s.heads, s.nq);
        const double rows_out = double(plan.split) * plan.reduction_ctas;
        plan.partial_output = rows_out * s.value * 4.;
        plan.lse = rows_out * 4.;
        const double scratch = plan.partial_output + plan.lse;
        plan.main = std::max(0., base - plan.output) + scratch;
        plan.reduction = scratch + plan.output;
        plan.reduction_work = rows_out * (3. * s.value + 4.);
        plan.reduction_us =
            std::max({plan.reduction_work / m.alu, plan.reduction / m.bandwidth, m.launch}) * 1e6;
        plan.reduction_occupancy = reduction_occupancy(
            m,
            double(p.decode_reduction_registers),
            double(p.reduction_threads)
        );
    }
    plan.pairs = s.pairs(request.left, request.right, request.causal, request.bottom_right);
    const auto costs = accounting.evaluate(
        double(s.heads) * plan.pairs,
        double(s.qk),
        double(s.value),
        request.masked,
        request.softcap,
        request.native_sdpa && request.dropout
    );
    plan.work = costs.tensor + costs.scalar;
    const auto latency = [&](double wave, double bytes, double overhead) {
        const double efficiency = std::max(wave, p.min_wave_fraction);
        return std::max(
                   {(costs.tensor / m.tensor) / efficiency,
                    (costs.scalar / m.sfu) / efficiency,
                    bytes / m.bandwidth,
                    overhead}
               )
               * 1e6;
    };
    const double baseline_wave =
        request.native_sdpa ? wave_efficiency(double(plan.base_ctas), m) : 1.;
    plan.unfused_us = latency(baseline_wave, plan.unfused, launches);
    plan.main_us = latency(plan.wave, plan.main, m.launch);
    return plan;
}
} // namespace proofline::kernels::flash
