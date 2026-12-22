#include <proofline/evidence/ptx_issuers.hpp>

#include <algorithm>

namespace proofline::ptx {
namespace {
Integer
warps(const Integer& threads) {
    return std::max(Integer(1), (threads + 31).shift_right(5));
}

struct Selectors {
    unsigned axes = 0, deterministic = 0;
    bool conditional = false, conditional_selected = false, uncertain = false;
    bool elected = false, all_elected = true, first_warp = false, dead = false;
    const LaneCondition* single = nullptr;
    std::size_t count = 0;
    std::optional<Integer> upper;

    void
    project(const LaneCondition& g) {
        using P = registers::Predicate;
        const registers::Test& p = g.predicate;
        if (p.kind == P::Constant) {
            dead |= p.positive != g.truth;
            return;
        }
        if (p.kind == P::Cta)
            return;
        ++count;
        single = &g;
        all_elected &= p.kind == P::Elect && g.truth;
        elected |= p.kind == P::Elect && g.truth;
        uncertain |= p.kind == P::Thread || p.kind == P::Unknown || p.kind == P::Warp;
        conditional |= p.kind == P::ConditionalLeader;
        if ((p.kind == P::Leader || p.kind == P::ConditionalLeader) && p.positive == g.truth) {
            axes |= p.axes;
            if (p.kind == P::Leader)
                deterministic |= p.axes;
            else
                conditional_selected = true;
        }
        if (p.kind == P::Subset && g.truth) {
            first_warp |= p.positive;
            if (!upper || *upper > p.argument)
                upper = p.argument;
        }
    }
};
} // namespace

IssuerFacts
analyze_issuers(std::span<const LaneCondition> guards, const LaunchDomain& launch) {
    using P = registers::Predicate;
    Selectors selection;
    for (const LaneCondition& condition : guards)
        selection.project(condition);
    unsigned required = 7;
    bool one_dimensional = false;
    std::optional<Integer> limit = selection.upper;
    if (launch.dimensions) {
        const auto& dims = *launch.dimensions;
        required = 1u | (dims[1] > 1 ? 2u : 0u) | (dims[2] > 1 ? 4u : 0u);
        one_dimensional = dims[1] == 1 && dims[2] == 1;
        if (limit)
            *limit = *limit * std::max(Integer{1}, dims[1]) * std::max(Integer{1}, dims[2]);
    }
    if (selection.dead)
        return {Leader::Dead, 0, 0, 0, limit};
    const bool fixed = !selection.conditional_selected && !selection.elected;
    const bool certain = !selection.conditional && !selection.uncertain;
    const auto maximum = launch.required_threads ? launch.required_threads : launch.max_threads;
    if ((required & selection.axes) == required) {
        const bool stable = fixed && (required & selection.deterministic) == required;
        return {
            Leader::Proven,
            stable ? required : 0u,
            certain && (stable || selection.elected) ? 1 : 0,
            1,
            1
        };
    }
    const bool first = selection.elected && selection.first_warp;
    if (!launch.dimensions && ((selection.axes & 1u) || first)) {
        const bool stable = fixed && (selection.deterministic & 1u);
        return {Leader::Assumed1D, stable ? selection.axes : 0u, certain ? 1 : 0, maximum, 1};
    }
    if (launch.dimensions && selection.elected) {
        const bool single_warp = launch.max_threads && *launch.max_threads <= 32;
        const bool restricted = first && ((selection.axes | 1u) & required) == required;
        if (restricted || single_warp)
            return {
                Leader::Proven,
                0,
                certain ? 1 : 0,
                1,
                restricted ? std::optional<Integer>(1) : limit
            };
    }

    // Election chooses one lane per live warp, not one per CTA.
    if (!selection.count)
        return {Leader::Violated, 0, launch.required_threads.value_or(1), maximum, limit};
    if (selection.all_elected) {
        const std::optional<Integer> upper =
            maximum ? std::optional(warps(*maximum)) : std::nullopt;
        return {Leader::Violated, 0, launch.required_threads ? *upper : Integer{1}, upper, limit};
    }
    if (launch.required_threads && one_dimensional && selection.count == 1) {
        const auto& g = *selection.single;
        const auto& p = g.predicate;
        const Integer& n = *launch.required_threads;
        std::optional<Integer> exact;
        if (p.kind == P::Subset || p.kind == P::SubsetGe) {
            const bool prefix = g.truth == (p.kind == P::Subset);
            exact = prefix ? std::min(n, p.argument) : std::max(Integer{0}, n - p.argument);
        } else if (p.kind == P::Leader && g.truth != p.positive) {
            exact = std::max(Integer{0}, n - 1);
        }
        if (exact)
            return {Leader::Violated, 0, *exact, *exact, limit};
    }
    std::optional<Integer> upper = limit ? limit : maximum;
    if (upper && selection.elected)
        *upper = warps(*upper);
    if (upper && maximum)
        *upper = std::min(*upper, *maximum);
    return {Leader::Violated, 0, 0, upper, limit};
}
} // namespace proofline::ptx
