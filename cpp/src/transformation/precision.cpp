#include "proofline/precision.hpp"
#include "proofline/roofline.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace proofline::precision {
namespace {

void
require_positive(double value, const char* field) {
    if (!std::isfinite(value) || value <= 0) {
        throw std::invalid_argument(std::string(field) + " must be positive and finite");
    }
}

struct Link {
    std::size_t parent;
    std::size_t option;
};

struct State {
    double latency;
    double error;
    std::size_t bucket;
    Link link;
};

std::optional<Assignment>
solve(std::span<const Layer> layers, double budget, std::size_t buckets) {
    if (layers.empty()) {
        return Assignment{};
    }
    // Preserve the planner's roundoff convention near exact budget boundaries.
    constexpr double eps = 1e-12;
    const double limit = budget * (1.0 + eps);
    const double scale = static_cast<double>(buckets) / budget;
    const double infinity = std::numeric_limits<double>::infinity();
    const State empty{infinity, infinity, 0, {}};
    std::vector<State> next(buckets + 1, empty);
    std::vector<State> active{{0.0, 0.0, 0, {}}};
    std::vector<Link> trail(1);
    std::vector<std::size_t> costs;
    for (const Layer& layer : layers) {
        costs.clear();
        for (const Option& option : layer) {
            // Division before multiplication also handles subnormal budgets.
            const double scaled = std::isfinite(scale)
                                      ? option.error * scale
                                      : (option.error / budget) * static_cast<double>(buckets);
            costs.push_back(
                scaled >= static_cast<double>(buckets)
                    ? buckets
                    : static_cast<std::size_t>(std::ceil(scaled - eps))
            );
        }
        for (std::size_t parent = 0; parent < active.size(); ++parent) {
            const State& prev = active[parent];
            for (std::size_t i = 0; i < layer.size(); ++i) {
                const double error = prev.error + layer[i].error;
                if (error > limit) {
                    continue;
                }
                const std::size_t bucket = std::min(buckets, prev.bucket + costs[i]);
                State& candidate = next[bucket];
                const double latency = prev.latency + layer[i].latency;
                if (latency < candidate.latency - eps
                    || (std::abs(latency - candidate.latency) <= eps && error < candidate.error)) {
                    candidate =
                        {latency, error, bucket, {trail.size() - active.size() + parent, i}};
                }
            }
        }
        active.clear();
        double best = infinity;
        for (State& state : next) {
            if (state.latency < best - eps) {
                best = state.latency;
                active.push_back(state);
                trail.push_back(state.link);
            }
            state = empty;
        }
        if (active.empty()) {
            return std::nullopt;
        }
    }
    // Active buckets have strictly decreasing latency. Keep links only for
    // retained states; no growing assignment is copied in the inner loop.
    Assignment path(layers.size());
    std::size_t index = trail.size() - 1;
    for (std::size_t i = path.size(); i > 0; --i) {
        const Link link = trail[index];
        path[i - 1] = link.option;
        index = link.parent;
    }
    return path;
}

} // namespace

Prediction
CostModel::predict(
    std::span<const double> inputs,
    double bandwidth,
    double step,
    double special_rate,
    double overhead_ratio
) const {
    const auto demand = [inputs](const expression::Expression& expr) {
        const double value = expr.evaluate(inputs);
        if (!std::isfinite(value) || value < 0) {
            throw std::invalid_argument("invalid resource demand in expression: " + expr.source());
        }
        return value;
    };
    const double flop = demand(work);
    const double bytes = demand(traffic);
    const double rate = demand(throughput);
    require_positive(rate, "throughput");
    require_positive(bandwidth, "bandwidth");
    require_positive(special_rate, "special throughput");
    if (!std::isfinite(step) || step < 0 || !std::isfinite(overhead_ratio) || overhead_ratio < 0) {
        throw std::invalid_argument("step and overhead must be nonnegative and finite");
    }
    const auto time = roofline::evaluate(flop, bytes, demand(steps), rate, bandwidth, step);
    const double sfu = demand(special) / special_rate;
    const double base = std::max(time.seconds, sfu);
    const double overhead = base * overhead_ratio;
    return {flop, bytes, time.compute, time.memory, sfu, time.serial, overhead, base + overhead};
}

Solutions
allocate(std::span<const Layer> layers, std::span<const double> budgets, std::size_t buckets) {
    if (buckets == 0 || buckets >= std::vector<State>().max_size()) {
        throw std::invalid_argument("buckets must be a positive, representable table size");
    }
    for (const Layer& layer : layers) {
        for (const Option& option : layer) {
            if (!std::isfinite(option.error)
                || option.error < 0
                || !std::isfinite(option.latency)
                || option.latency < 0) {
                throw std::invalid_argument(
                    "layer errors and latencies must be nonnegative and finite"
                );
            }
        }
    }
    Solutions solutions;
    solutions.reserve(budgets.size());
    for (const double budget : budgets) {
        require_positive(budget, "error budget");
        solutions.push_back(solve(layers, budget, buckets));
    }
    return solutions;
}

std::vector<Estimate>
sweep(
    std::span<const Node> nodes,
    std::span<const Format> formats,
    double activation_io,
    double parameters,
    double bandwidth,
    double step
) {
    require_positive(bandwidth, "bandwidth");
    std::vector<Estimate> result;
    result.reserve(formats.size());
    for (const Format& fmt : formats) {
        require_positive(fmt.quantized_rate, "quantized throughput");
        require_positive(fmt.dense_rate, "dense throughput");
        require_positive(fmt.guard_rate, "guard throughput");
        Estimate totals;
        for (const Node& node : nodes) {
            const bool guarded = node.sensitive && fmt.keep_sensitive;
            double rate = guarded ? fmt.guard_rate : fmt.dense_rate;
            const double traffic = std::max(node.traffic, node.tiled_traffic);
            double bytes = traffic * (guarded ? fmt.guard_scale : fmt.dense_scale);
            if (guarded) {
                ++totals.guarded;
            } else if (node.eligible) {
                ++totals.quantized;
                rate = fmt.quantized_rate;
                if (node.activation_io + node.parameters > 0) {
                    const double ratio =
                        std::max(node.tiled_traffic / std::max(node.traffic, 1.0), 1.0);
                    bytes = (node.activation_io * fmt.activation_scale
                             + node.parameters * fmt.weight_scale)
                            * ratio;
                } else {
                    bytes = traffic * fmt.weight_scale;
                }
            }
            const auto time =
                roofline::evaluate(node.work, bytes, node.steps, rate, bandwidth, step);
            totals.seconds += time.seconds;
            totals.traffic += bytes;
            totals.work += node.work;
            totals.compute += time.compute;
            totals.memory += time.memory;
            totals.serial += time.serial;
        }
        const double minimum_io =
            activation_io * fmt.activation_scale + parameters * fmt.weight_scale;
        totals.floor = std::max({totals.compute, minimum_io / bandwidth, totals.serial});
        totals.seconds = std::max(totals.seconds, totals.floor);
        result.push_back(totals);
    }
    return result;
}
} // namespace proofline::precision
