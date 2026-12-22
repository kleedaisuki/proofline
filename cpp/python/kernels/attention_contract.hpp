#pragma once
#include "proofline/kernels/attention_contract.hpp"
#include "proofline/performance/recipes.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

struct FlashTarget {
    kernels::flash::Machine machine;
    kernels::flash::Policy policy;
    fusion::TileSpace forward, backward;
    performance::AttentionAccounting work;
};

// These tuples match the named, immutable input records in attention_contract.py.
// Both services translate the same physical extents and logical score modifiers.
using FlashInputs = std::tuple<
    std::array<kernels::flash::Count, 11>,
    std::array<double, 6>,
    std::array<bool, 9>,
    std::pair<std::int64_t, std::int64_t>
>;

inline kernels::flash::Policy
flash_policy(py::handle policy) {
    using Count = kernels::flash::Count;
    const auto rows = policy.attr("rows").cast<std::vector<Count>>();
    if (rows.empty())
        throw std::invalid_argument("Attention search requires at least one tile");
    const auto [low, high] = std::minmax_element(rows.begin(), rows.end());
    const auto n = [policy](const char* key) { return policy.attr(key).cast<Count>(); };
    const auto f = [policy](const char* key) { return policy.attr(key).cast<double>(); };
    return {
        f("preferred_smem_fraction"),
        f("min_wave_fraction"),
        *high,
        *low,
        n("forward_reg_base"),
        n("forward_reg_floor"),
        n("backward_reg_base"),
        n("backward_reg_floor"),
        n("reduction_registers"),
        n("reduction_threads"),
        n("medium_registers"),
        n("high_registers"),
        n("short_query_rows"),
        n("max_query_multiplier"),
        n("decode_query_limit"),
        n("decode_min_split_tokens"),
        n("decode_max_splits"),
        n("decode_reduction_registers"),
        f("decode_grid_fraction"),
        f("decode_target_waves")
    };
}
} // namespace proofline::bindings
