#include "proofline/transformation/scans.hpp"

#include "proofline/decimal.hpp"
#include "proofline/roofline.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace proofline::transformation::scans {
namespace {

struct Estimate {
    double work, traffic, scratch, wall_us;
};

Estimate
evaluate(const Cost& cost, std::span<const double> inputs, const Target& target) {
    const double work = cost.work.evaluate(inputs);
    const double traffic = cost.traffic.evaluate(inputs);
    const double scratch = cost.scratch.evaluate(inputs);
    const double overhead = cost.overhead_us.evaluate(inputs);
    if (!(work >= 0 && traffic >= 0 && scratch >= 0 && overhead >= 0))
        throw std::invalid_argument("Scan work, traffic, scratch and overhead must be nonnegative");
    const double body =
        roofline::evaluate(work, traffic, 0, target.throughput, target.bandwidth, 0).seconds;
    return {work, traffic, scratch, body * 1e6 + overhead};
}

template <class Candidates>
std::size_t
select(const Candidates& options) {
    // Keep an infeasible observation visible for diagnostics when an entire
    // family misses the budget. It cannot displace a feasible alternative.
    const auto winner =
        std::min_element(options.begin(), options.end(), [](const auto& a, const auto& b) {
            return a.feasible == b.feasible ? a.wall_us < b.wall_us : a.feasible;
        });
    return static_cast<std::size_t>(winner - options.begin());
}
} // namespace

Selection
plan(const Problem& problem, const Target& target, const Search& search) {
    using decimal::round_scaled;
    const auto& [batch, length, hidden, state, item] = problem;
    if (batch == 0 || length < 2 || hidden == 0 || state == 0 || !(item > 0))
        throw std::invalid_argument("Expected positive scan dimensions with length >= 2");
    if (search.chunks.empty()
        || !(target.throughput > 0 && target.bandwidth > 0 && target.shared_bytes >= 0))
        throw std::invalid_argument("Expected scan candidates and valid target rates");
    const double b = static_cast<double>(batch), t = static_cast<double>(length);
    const double d = static_cast<double>(hidden), s = static_cast<double>(state);
    const double step = target.launch.graph_us;
    const Estimate sequential = evaluate(search.sequential, std::array{b, t, d, s, item}, target);
    const kernels::LaunchPlan launch = kernels::plan_launch(
        target.launch,
        target.launch_policy,
        {.kernel_us = sequential.wall_us,
         .count = t,
         .persistent_eligible = true,
         .shared_kib = sequential.scratch / 1024.}
    );
    const auto& eager = launch.regimes[static_cast<std::size_t>(kernels::Regime::Python)];
    const auto& graph = launch.regimes[static_cast<std::size_t>(kernels::Regime::Graph)];
    const std::uint64_t depth = 2 * std::bit_width(length - 1);
    const Estimate scan = evaluate(
        search.blelloch,
        std::array{
            b,
            t,
            d,
            s,
            item,
            static_cast<double>(depth),
            search.min_sync_us,
            step,
            search.sync_factor
        },
        target
    );

    Selection result{};
    const auto price = [&](std::uint64_t size) {
        const std::uint64_t blocks = 1 + (length - 1) / size;
        const Estimate candidate = evaluate(
            search.chunked,
            std::array{
                b,
                t,
                d,
                s,
                item,
                static_cast<double>(size),
                static_cast<double>(blocks),
                search.state_tile_cap,
                search.chunk_launches,
                step,
                search.chunk_overhead_us
            },
            target
        );
        result.chunks.push_back(
            {size,
             blocks,
             candidate.work,
             candidate.traffic,
             candidate.scratch,
             round_scaled(candidate.wall_us, 1e4),
             candidate.scratch <= target.shared_bytes}
        );
    };
    for (const std::uint64_t size : search.chunks) {
        if (size == 0)
            throw std::invalid_argument("Expected a positive scan chunk");
        if (size <= length)
            price(size);
    }
    // The launcher pads a single partial chunk for shorter sequences.
    if (result.chunks.empty())
        price(*std::min_element(search.chunks.begin(), search.chunks.end()));
    result.preferred_chunk = select(result.chunks);
    const Chunk& chunk = result.chunks[result.preferred_chunk];
    result.alternatives = {
        {{Scheme::Eager, length, eager.wall_us, true},
         {Scheme::Graph, length, graph.wall_us, graph.barrier == kernels::Barrier::None},
         {Scheme::BestSerial, length, launch.recommended().wall_us, true},
         {Scheme::Blelloch,
          depth,
          round_scaled(scan.wall_us, 1e4),
          scan.scratch <= target.shared_bytes},
         {Scheme::Chunked, chunk.blocks, chunk.wall_us, chunk.feasible}}
    };
    result.winner = select(result.alternatives);
    return result;
}

CheckpointPlan
choose_checkpoint(
    const monoids::Reduction& reduction,
    std::span<const monoids::Branch> branches,
    std::span<const monoids::Boundary> boundaries,
    double throughput,
    double bandwidth,
    std::size_t reference
) {
    if (reference >= boundaries.size())
        throw std::invalid_argument("Missing reference checkpoint boundary");
    auto cuts = monoids::checkpoint_costs(reduction, branches, boundaries, throughput, bandwidth);
    const auto best = std::min_element(cuts.begin(), cuts.end(), [](const auto& a, const auto& b) {
        return a.seconds < b.seconds;
    });
    const std::size_t winner = static_cast<std::size_t>(best - cuts.begin());
    const double traffic_ratio = cuts[reference].traffic / best->traffic;
    const double time_ratio = (cuts[reference].seconds * 1e6) / (best->seconds * 1e6);
    return {std::move(cuts), winner, traffic_ratio, time_ratio};
}
} // namespace proofline::transformation::scans
