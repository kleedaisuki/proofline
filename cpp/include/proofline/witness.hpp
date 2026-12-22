#pragma once

#include <cstddef>
#include <functional>
#include <span>

namespace proofline::witness {

struct Tolerances {
    double relative;
    double absolute;
    double min_normal;
};

struct Metrics {
    bool failed;
    double absolute;
    double relative;
    double violation;
};

// The caller supplies its exact arithmetic implementation for ambiguous comparisons.
// Coordinates are (reference real, reference imag, candidate real, candidate imag).
using Refine = std::function<Metrics(double, double, double, double)>;

struct Result {
    std::size_t nan_count{};
    std::size_t inf_count{};
    std::size_t ref_nan_count{};
    std::size_t ref_inf_count{};
    std::size_t ref_finite_cand_nonfinite_count{};
    std::size_t nonfinite_mismatch_count{};
    std::size_t n_fail_finite{};
    std::size_t underflow_flush_count{};
    std::size_t worst_index{};
    std::size_t max_abs_index{};
    double max_abs_diff{};
    double max_rel_diff{};
    double max_norm_violation{};
    double median_abs_diff{};
    double tail_abs_diff{};
    double worst_abs_diff{};
};

// Complex vectors use interleaved components. tail_rank is zero-based in [median, size).
[[nodiscard]] Result compare(
    std::span<const double> reference,
    std::span<const double> candidate,
    bool complex_values,
    Tolerances tolerances,
    std::size_t tail_rank,
    const Refine& refine
);
} // namespace proofline::witness
