#include "proofline/kernels/attention_backward.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace proofline::kernels::flash {
namespace {
// A CTA handles the full query axis of its KV tile. A broadcast over
// queries therefore needs local accumulation, not another external writer.
double
mask_partials(const BackwardRequest& r, Count groups, BackwardPlan& out) {
    if (!out.active.mask)
        return 0.;
    const Shape& s = r.shape;
    constexpr Count one = 1;
    const std::array score{std::max(s.batches, one), std::max(s.hq, one), s.nq, s.nkv};
    auto dimensions = score;
    double elements = 1.;
    if (r.mask_shape.empty()) {
        elements = std::max(1., std::nearbyint(r.mask_bytes / std::max(s.bytes, 1.)));
    } else {
        dimensions.fill(1);
        std::copy_n(
            r.mask_shape.rbegin(),
            std::min(dimensions.size(), r.mask_shape.size()),
            dimensions.rbegin()
        );
        for (const Count size : r.mask_shape)
            elements *= size;
    }
    for (unsigned i = 0; i < 4; ++i)
        if (dimensions[i] == 1 && score[i] > 1)
            out.broadcast_axes.push_back(i);

    const Count batches = dimensions[0] == 1 ? score[0] : 1;
    const Count heads = dimensions[1] == 1 ? std::max(one, groups / score[0]) : 1;
    out.mask_writers =
        grid_product(grid_product(batches, heads), dimensions[3] == 1 ? out.blocks : 1);
    out.partial.mask = out.mask_writers > 1 && r.mask_bytes > 0;
    out.mask_part = out.partial.mask ? out.mask_writers * elements * 4. : 0.;
    return elements;
}
} // namespace

BackwardPlan
plan_backward(
    const BackwardRequest& r,
    const Machine& m,
    const Policy& policy,
    const fusion::TileSpace& tiles,
    const performance::AttentionAccounting& work,
    double max_registers,
    double backward_ratio
) {
    const Shape& s = r.shape;
    BackwardPlan p{};
    p.key_group = s.group(s.hk);
    p.value_group = s.group(s.hv);
    p.active = {
        r.requested.query,
        r.packed ? r.requested.query : r.requested.key,
        r.packed ? r.requested.query : r.requested.value,
        r.requested.mask && (r.bias || (r.mask && r.floating_mask))
    };
    const Gradients& g = p.active;
    if (s.empty()) {
        p.empty = true;
        const double bytes = (g.query ? r.query_bytes : 0.)
                             + (g.key && !r.packed ? r.key_bytes : 0.)
                             + (g.value && !r.packed ? r.value_bytes : 0.)
                             + (g.mask ? r.mask_bytes : 0.);
        p.empty_write_bytes = bytes;
        p.empty_us = std::max(bytes / m.bandwidth, m.launch) * 1e6;
        return p;
    }
    if (!m.sms || !m.warp || !m.max_warps)
        throw std::invalid_argument("Attention backward needs a positive SM and warp count");
    p.allocation = allocate(s, m, policy, tiles, max_registers, true);
    p.packed_score_width = std::max(2., s.bytes);
    p.reduction_occupancy =
        reduction_occupancy(m, policy.reduction_registers, policy.reduction_threads);
    const auto reduction = [&](double adds, double bytes) -> Reduction {
        return {adds, bytes, std::max({adds / m.alu, bytes / m.bandwidth, m.launch}) * 1e6};
    };
    const double rows = double(s.heads) * s.nq;
    p.lse_bytes = rows * 4.;
    p.preprocess = reduction(2. * rows * s.value, 2. * r.output_bytes + p.lse_bytes);
    p.pairs = s.pairs(r.left, r.right, r.causal, r.bottom_right);
    const double pairs = double(s.heads) * p.pairs;
    p.tensor = work.dot(pairs, (1. + g.query + g.key) * s.qk, (1. + g.value) * s.value);
    p.sfu = 8. * pairs + (r.softcap ? 2. * pairs : 0.);
    p.alu = (r.mask || r.bias ? 2. * pairs : 0.)
            + (r.softcap ? 3. * pairs : 0.)
            + (r.dropout ? 2. * pairs : 0.);
    const bool asymmetric = s.hk != s.hv;
    p.row_ctas = grid_product(s.heads, 1 + (s.nq - 1) / p.allocation.rows);
    p.blocks = 1 + (s.nkv - 1) / p.allocation.columns;
    const Count groups = asymmetric ? s.heads : std::max<Count>(1, s.heads / p.key_group);
    p.ctas = grid_product(groups, p.blocks);
    p.wave_efficiency = wave_efficiency(p.ctas, m);

    // Symmetric GQA reduces dK and dV locally. Asymmetric head groups
    // require FP32 outputs per query head for just the demanded gradients.
    p.partial = {
        g.query && p.blocks > 1,
        asymmetric && g.key && p.key_group > 1,
        asymmetric && g.value && p.value_group > 1,
        false
    };
    const double mask_elements = mask_partials(r, groups, p);
    p.query_bytes = rows * s.qk * s.bytes;
    p.query_part = p.partial.query ? double(p.blocks) * (rows * s.qk) * 4. : 0.;
    p.key_part = p.partial.key ? double(s.heads) * s.nkv * s.qk * 4. : 0.;
    p.value_part = p.partial.value ? double(s.heads) * s.nkv * s.value * 4. : 0.;
    if (p.partial.query)
        p.query_merge = reduction((p.blocks - 1) * (rows * s.qk), p.query_part + p.query_bytes);
    if (p.partial.key || p.partial.value) {
        const double key_adds =
            p.partial.key ? (p.key_group - 1) * (double(r.key_heads) * s.nkv * s.qk) : 0.;
        const double value_adds =
            p.partial.value ? (p.value_group - 1) * (double(r.value_heads) * s.nkv * s.value) : 0.;
        p.kv_merge = reduction(
            key_adds + value_adds,
            (p.partial.key ? p.key_part + r.key_bytes : 0.)
                + (p.partial.value ? p.value_part + r.value_bytes : 0.)
        );
    }
    if (p.partial.mask)
        p.mask_merge = reduction((p.mask_writers - 1) * mask_elements, p.mask_part + r.mask_bytes);

    const double active = (p.query_bytes + r.output_bytes) * (p.pairs / (double(s.nq) * s.nkv));
    p.reread_bytes = (p.blocks - 1) * std::max(0., active - std::max(m.l2, m.fast));
    const double q_write = p.partial.query ? p.query_part : (g.query ? p.query_bytes : 0.);
    const double k_write = p.partial.key ? p.key_part : (g.key ? r.key_bytes : 0.);
    const double v_write = p.partial.value ? p.value_part : (g.value ? r.value_bytes : 0.);
    const double mask_write = p.partial.mask ? p.mask_part : (g.mask ? r.mask_bytes : 0.);
    const double qkv =
        r.packed ? r.query_bytes + ((g.key || g.value) ? (2. / 3.) * r.query_bytes : 0.) + q_write
                 : r.query_bytes + q_write + r.key_bytes + k_write + r.value_bytes + v_write;
    const double compulsory = qkv
                              + 2. * r.output_bytes
                              + 2. * p.lse_bytes
                              + r.mask_bytes
                              + mask_write
                              + (r.dropout ? 16. : 0.)
                              + p.reread_bytes;
    const double io = graph::sdpa_io(
        s.heads,
        s.nq,
        s.nkv,
        std::max(s.qk, s.value),
        std::max(1., std::nearbyint(s.bytes)),
        p.query_bytes + r.key_bytes + r.value_bytes + r.output_bytes,
        m.fast,
        r.causal
    );
    p.traffic = std::max(compulsory, backward_ratio * io);
    p.baseline_traffic = r.native_baseline ? std::max(p.traffic, r.baseline_bytes)
                                           : p.traffic + 5. * (rows * s.nkv * s.bytes);
    const double wave = std::max(p.wave_efficiency, policy.min_wave_fraction);
    const auto latency = [&](double traffic, double launches, double efficiency) {
        return std::max(
                   {(p.tensor / m.tensor) / efficiency,
                    (p.sfu / m.sfu) / efficiency,
                    (p.alu / m.alu) / efficiency,
                    traffic / m.bandwidth,
                    launches * m.launch}
               )
               * 1e6;
    };
    p.duration_us = latency(p.traffic, 1, wave);
    p.baseline_us = latency(
        p.baseline_traffic,
        std::max<std::size_t>(1, r.baseline_kernels),
        r.native_baseline ? wave : 1.
    );
    if (r.mask)
        p.domain = BackwardPlan::RowDomain::ArbitraryMask;
    else if (r.causal && r.bottom_right && s.nq > s.nkv)
        p.domain = BackwardPlan::RowDomain::EmptyLeadingRows;
    return p;
}
} // namespace proofline::kernels::flash
