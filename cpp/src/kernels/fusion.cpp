#include "proofline/fusion.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <queue>
#include <stdexcept>
#include <utility>

namespace proofline::fusion {
TileSpace::TileSpace(std::vector<Tile> candidates)
    : candidates_(std::move(candidates)) {
    if (candidates_.empty())
        throw std::invalid_argument("Empty tile search space");
    for (const Tile& t : candidates_) {
        if (!t.rows || !t.columns || !t.threads)
            throw std::invalid_argument("Tile dimensions and thread counts must be positive");
    }
}

Allocation
TileSpace::allocate(
    const Footprint& cost,
    double max_rows,
    std::span<const double> budgets,
    double register_file,
    double register_limit
) const {
    const auto evaluate = [&cost](Tile t) -> Allocation {
        const double shared =
            t.rows * cost.row + t.columns * cost.column + t.rows * (t.columns * cost.area);
        const double live = t.rows * cost.row_live + t.columns * cost.col_live;
        const double regs =
            std::max(cost.min_registers, std::ceil(live / t.threads) * cost.width + cost.overhead);
        return {t, shared, regs, false};
    };
    for (const double budget : budgets) {
        for (const Tile& t : candidates_) {
            if (t.rows > max_rows)
                continue;
            Allocation result = evaluate(t);
            if (result.shared_bytes <= budget
                && result.registers <= register_limit
                && result.registers * t.threads <= register_file) {
                result.feasible = true;
                return result;
            }
        }
    }
    // Retain the policy's terminal candidate as a diagnostic, not a plan.
    return evaluate(candidates_.back());
}

std::array<Timing, 2>
timeline(std::span<const Comparison> jobs, std::span<const Edge> edges, const Work& rates) {
    std::array<Timing, 2> result{};
    std::array<Work, 2> demand{};
    const std::size_t n = jobs.size();
    std::vector<Order> children(n);
    Order degree(n, 0);
    for (const auto& [src, dst] : edges) {
        if (src >= n || dst >= n)
            throw std::invalid_argument("Fusion dependency references missing job");
        children[src].push_back(dst);
        ++degree[dst];
    }
    Order queue;
    queue.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!degree[i])
            queue.push_back(i);
        for (std::size_t j = 0; j < 2; ++j) {
            const auto& job = j == 0 ? jobs[i].baseline : jobs[i].candidate;
            auto& timing = result[j];
            if (!(job.duration >= 0.0 && std::isfinite(job.duration)))
                throw std::invalid_argument("Invalid job duration");
            (jobs[i].serialized ? timing.serialized : timing.parallel) += job.duration;
            for (std::size_t k = 0; k < rates.size(); ++k) {
                if (!(job.demand[k] >= 0.0 && std::isfinite(job.demand[k])))
                    throw std::invalid_argument("Invalid job demand");
                demand[j][k] += job.demand[k];
            }
        }
    }
    std::vector<std::array<double, 2>> earliest(n);
    for (std::size_t pos = 0; pos < queue.size(); ++pos) {
        const std::size_t node = queue[pos];
        auto& finish = earliest[node];
        finish[0] += jobs[node].baseline.duration;
        finish[1] += jobs[node].candidate.duration;
        for (std::size_t j = 0; j < 2; ++j)
            result[j].makespan = std::max(result[j].makespan, finish[j]);
        for (const auto child : children[node]) {
            if (--degree[child] == 0)
                queue.push_back(child);
            for (std::size_t j = 0; j < 2; ++j)
                earliest[child][j] = std::max(earliest[child][j], finish[j]);
        }
    }
    if (queue.size() != n)
        throw std::invalid_argument("Cyclic fusion schedule");
    // Inter-job dependencies constrain the span. Independent dX jobs also
    // compete for a single serial stream; all jobs share device capacity.
    for (std::size_t j = 0; j < 2; ++j) {
        auto& timing = result[j];
        timing.traffic = demand[j].back();
        timing.makespan = std::max(timing.makespan, timing.serialized);
        for (std::size_t k = 0; k < rates.size(); ++k) {
            if (!(rates[k] > 0.0 && std::isfinite(rates[k])))
                throw std::invalid_argument("Invalid resource rate");
            timing.makespan = std::max(timing.makespan, demand[j][k] / rates[k]);
        }
    }
    return result;
}
} // namespace proofline::fusion
