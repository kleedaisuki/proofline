#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <proofline/fusion.hpp>
#include <proofline/operators.hpp>
#include <proofline/resources/capability.hpp>
#include <proofline/resources/profile.hpp>
#include <stdexcept>
#include <string_view>

namespace proofline::kernels::flash {
using Count = std::uint64_t;

[[nodiscard]] inline Count
grid_product(Count a, Count b) {
    if (b && a > std::numeric_limits<Count>::max() / b)
        throw std::overflow_error("Attention launch grid exceeds uint64");
    return a * b;
}

struct Shape {
    Count batches, heads, hq, hk, hv, nq, nkv, qk, value;
    double bytes;

    [[nodiscard]] bool
    empty() const noexcept {
        // A zero Q/K width still computes softmax and multiplies by V.
        return !heads || !nq || !nkv || !value;
    }

    [[nodiscard]] Count
    pairs(std::int64_t left, std::int64_t right, bool causal, bool bottom_right) const {
        if (nq > std::numeric_limits<std::int64_t>::max()
            || nkv > std::numeric_limits<std::int64_t>::max())
            throw std::overflow_error("Attention band dimensions exceed int64");
        return operators::band_size(
            static_cast<std::int64_t>(nq),
            static_cast<std::int64_t>(nkv),
            left,
            causal ? 0 : right,
            bottom_right
        );
    }

    [[nodiscard]] Count
    group(Count kv_heads) const noexcept {
        return hq && kv_heads && hq % kv_heads == 0 ? hq / kv_heads : 1;
    }
};

struct Machine {
    double tensor, alu, sfu, bandwidth, launch, l2, fast;
    double shared, register_file, register_limit;
    Count sms, warp, max_warps;
};

// Keep the raw per-SM capacities used by the fusion envelope distinct from
// the ISA schedule's per-CTA carveout and allocation granularity.
[[nodiscard]] inline Machine
machine(
    const resources::ResourceProfile& profile,
    const resources::EffectiveArchitecture& architecture,
    std::string_view format
) {
    const auto& d = profile.device();
    const auto& limits = architecture.carveout;
    if (!(d.sms < double(std::numeric_limits<Count>::max())))
        throw std::invalid_argument("Attention SM count exceeds uint64");
    return {
        profile.peak_flops(format),
        profile.peak_flops("fp32"),
        profile.sfu_flops(architecture.sfu_fp32_ratio),
        d.bandwidth,
        d.graph_seconds,
        d.cache_capacity,
        std::max(d.cache_capacity, d.sm_sram_bytes),
        d.shared_bytes,
        std::floor(d.register_file_bytes / 4.),
        double(limits.max_registers_per_thread),
        static_cast<Count>(std::max(1., d.sms)),
        static_cast<Count>(limits.warp_size),
        static_cast<Count>(limits.max_warps)
    };
}

struct Policy {
    double preferred_smem_fraction, min_wave_fraction;
    Count max_rows, min_rows, forward_reg_base, forward_reg_floor, backward_reg_base,
        backward_reg_floor, reduction_registers, reduction_threads, medium_registers,
        high_registers, short_query_rows, max_query_multiplier, decode_query_limit,
        decode_min_split_tokens, decode_max_splits, decode_reduction_registers;
    double decode_grid_fraction, decode_target_waves;
};

struct Allocation {
    unsigned rows, columns, threads;
    double shared, registers, resident, occupancy;
    bool feasible;
    std::string_view risk;
};

[[nodiscard]] inline double
reduction_occupancy(const Machine& machine, double registers, double threads) {
    if (!machine.warp || !machine.max_warps)
        throw std::invalid_argument("Attention requires nonzero warp geometry");
    const double resident = std::floor(machine.register_file / std::max(1., registers * threads));
    return std::min(100., 100. * resident * std::floor(threads / machine.warp) / machine.max_warps);
}

[[nodiscard]] inline double
wave_efficiency(double ctas, const Machine& machine) {
    if (!machine.sms)
        throw std::invalid_argument("Attention requires a nonzero SM count");
    return ctas / (std::max(1., std::ceil(ctas / machine.sms)) * machine.sms);
}

// Both directions use the same physical capacity. Forward keeps output rows
// live and double-buffers K,V. Backward retains dK,dV columns and Q,dO buffers.
[[nodiscard]] inline Allocation
allocate(
    const Shape& s,
    const Machine& m,
    const Policy& p,
    const fusion::TileSpace& space,
    double max_registers,
    bool backward,
    Count group = 1
) {
    if (!m.warp || !m.max_warps)
        throw std::invalid_argument("Attention requires nonzero warp geometry");
    const double width = double(s.qk) + double(s.value);
    const fusion::Footprint backward_cost{
        (2 * width + s.qk) * s.bytes + 8,
        width * s.bytes,
        2 * std::max(2., s.bytes),
        0,
        width,
        1,
        double(p.backward_reg_base),
        double(p.backward_reg_floor)
    };
    const fusion::Footprint forward_cost{
        s.qk * s.bytes + 8,
        2 * width * s.bytes,
        2,
        double(s.value),
        0,
        4,
        double(p.forward_reg_base),
        double(p.forward_reg_floor)
    };
    const auto& footprint = backward ? backward_cost : forward_cost;
    const double effective_rows = double(s.nq) * group;
    const double row_bound =
        !backward && effective_rows <= p.short_query_rows
            ? std::max(double(p.min_rows), p.max_query_multiplier * effective_rows)
            : double(p.max_rows);
    const std::array<double, 2> budgets{m.shared * p.preferred_smem_fraction, m.shared};
    const auto [tile, shared, regs, fits] =
        space.allocate(footprint, row_bound, budgets, m.register_file, m.register_limit);
    const double by_register =
        regs > m.register_limit ? 0.
                                : std::floor(m.register_file / std::max(1., regs * tile.threads));
    const double resident = std::min(by_register, std::floor(m.shared / std::max(1., shared)));
    const bool feasible = fits && resident > 0;
    const double occupancy =
        feasible ? std::min(100., 100. * resident * (tile.threads / m.warp) / m.max_warps) : 0.;
    const std::string_view risk = regs > max_registers || regs >= p.high_registers ? "high"
                                  : regs >= p.medium_registers                     ? "medium"
                                                                                   : "low";
    return {
        tile.rows,
        tile.columns,
        tile.threads,
        shared,
        regs,
        resident,
        occupancy,
        feasible,
        risk
    };
}
} // namespace proofline::kernels::flash
