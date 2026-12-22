#include "proofline/kernels/portfolio.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <unordered_set>

namespace proofline::kernels::portfolio {
namespace {
Assessment
assess(const occupancy::Limits& limits, const Candidate& candidate) {
    if (!std::isfinite(candidate.predicted_us)
        || candidate.predicted_us < 0
        || !std::isfinite(candidate.shared_bytes)
        || candidate.shared_bytes < 0) {
        throw std::invalid_argument("Portfolio requires finite nonnegative time and shared bytes");
    }

    Assessment result;
    if (!candidate.syntax_valid)
        result.reasons.push_back(Rejection::Syntax);
    if (candidate.shared_bytes > limits.smem_per_cta)
        result.reasons.push_back(Rejection::SharedMemory);
    if (candidate.registers > limits.max_registers_per_thread)
        result.reasons.push_back(Rejection::Registers);
    if (!candidate.stable)
        result.reasons.push_back(Rejection::Stability);

    if (candidate.warps && limits.supported) {
        // A schedule's warp hint is capped by the CTA thread limit, as in
        // the occupancy diagnostics. Clamp before multiplying a user hint.
        if (limits.warp_size < 1 || limits.max_threads < 1)
            throw std::invalid_argument("Portfolio requires positive warp and thread limits");
        const occupancy::Count warps = std::max<occupancy::Count>(1, *candidate.warps);
        const occupancy::Count threads = warps > limits.max_threads / limits.warp_size
                                             ? limits.max_threads
                                             : warps * limits.warp_size;
        const occupancy::Result residency = occupancy::evaluate(
            limits,
            {std::max<occupancy::Count>(1, candidate.registers), threads, candidate.shared_bytes}
        );
        result.occupancy_pct = residency.occupancy_pct;
        if (!residency.resident_ctas)
            result.reasons.push_back(Rejection::Residency);
    }
    return result;
}
} // namespace

Selection
select(const occupancy::Limits& limits, std::span<const Candidate> candidates, std::size_t budget) {
    Selection result;
    result.assessments.reserve(candidates.size());
    std::unordered_set<std::string_view> seen;
    std::size_t protected_count = 0;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const Candidate& candidate = candidates[i];
        Assessment& assessment = result.assessments.emplace_back(assess(limits, candidate));
        if (assessment.reasons.empty() && !seen.insert(candidate.signature).second)
            assessment.reasons.push_back(Rejection::Duplicate);
        if (assessment.reasons.empty()) {
            result.retained.push_back(i);
            protected_count += candidate.accuracy_recipe;
        } else {
            result.rejected.push_back(i);
        }
    }
    const auto rank = [&](std::size_t i) {
        return std::tuple{candidates[i].predicted_us, candidates[i].shared_bytes, i};
    };
    std::sort(result.retained.begin(), result.retained.end(), [&](std::size_t i, std::size_t j) {
        return rank(i) < rank(j);
    });

    // Reserve slots without moving protected candidates ahead of faster
    // survivors. The first entry is always the predicted best retained time.
    std::size_t reserved = std::min(budget, protected_count);
    std::size_t ordinary = budget - reserved;
    std::size_t written = 0;
    for (const std::size_t i : result.retained) {
        std::size_t& slots = candidates[i].accuracy_recipe ? reserved : ordinary;
        if (slots) {
            --slots;
            result.retained[written++] = i;
        } else {
            result.assessments[i].reasons.push_back(Rejection::OutsideBudget);
            result.rejected.push_back(i);
        }
    }
    result.retained.resize(written);
    return result;
}

std::optional<std::size_t>
alternate(
    std::span<const Recipe> frontier,
    const std::optional<std::string>& primary,
    double error_budget
) {
    std::optional<std::size_t> winner;
    for (std::size_t i = 0; i < frontier.size(); ++i) {
        const Recipe& row = frontier[i];
        if (row.id == primary
            || row.overflow_risk
            || !row.active_error
            || !(*row.active_error <= error_budget * (1.0 + 1e-12)))
            continue;
        if (!winner
            || std::tie(row.predicted_us, row.active_error)
                   < std::tie(frontier[*winner].predicted_us, frontier[*winner].active_error))
            winner = i;
    }
    return winner;
}
} // namespace proofline::kernels::portfolio
