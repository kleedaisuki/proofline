#include "proofline/discovery.hpp"
#include "proofline/roofline.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace proofline::discovery {
namespace {
using Axes = std::uint64_t;
using Subset = std::size_t;
enum class Objective { Work, Latency };

struct Tensor {
    Axes axes;
    double bytes;
    std::string order;
};

struct State {
    Cost cost;
    Subset left{};
};

struct Cell {
    Tensor tensor;
    std::array<State, 2> optima;
};

Cost
operator+(Cost a, Cost b) {
    return {a.work + b.work, a.traffic + b.traffic, a.wall_us + b.wall_us};
}

bool
improves(const Cost& trial, const Cost& incumbent, Objective objective) {
    if (objective == Objective::Latency) {
        return trial.wall_us < incumbent.wall_us;
    }
    return trial.work < incumbent.work
           || (trial.work == incumbent.work && trial.wall_us < incumbent.wall_us);
}

class Contractions {
    Machine machine;
    std::array<Axes, 256> symbols{};
    std::array<double, 52> extents{};
    std::string order;
    std::vector<Tensor> inputs;
    Tensor target{};

    Axes
    bit(char axis) const {
        return symbols[static_cast<unsigned char>(axis)];
    }

    double
    elements(Axes mask) const {
        double result = 1;
        while (mask != 0) {
            result *= extents[std::countr_zero(mask)];
            mask &= mask - 1;
        }
        return result;
    }

    // Axis order matters for generated code. Keep it out of the exponential
    // search loop: only ordered reconstruction needs actual strings.
    std::string
    project(Axes mask, std::string_view names) const {
        std::string result;
        for (char name : names) {
            if ((mask & bit(name)) != 0) {
                result += name;
                mask &= ~bit(name);
            }
        }
        return result;
    }

    Cost
    cost(double work, double traffic) const {
        const auto bound = roofline::evaluate(
            work,
            traffic,
            1,
            machine.throughput,
            machine.bandwidth,
            machine.step_seconds
        );
        return {work, traffic, bound.seconds * 1e6};
    }

    Cost
    pair(const Tensor& a, const Tensor& b, const Tensor& out) const {
        const Axes axes = a.axes | b.axes;
        return cost(elements(axes) * (axes == out.axes ? 1 : 2), a.bytes + b.bytes + out.bytes);
    }

    void
    record(Path& path, Step step, Axes axes, double scratch) const {
        path.width = std::max(path.width, std::popcount(axes) - 1);
        path.intermediate_bytes = std::max(path.intermediate_bytes, scratch);
        path.steps.push_back(std::move(step));
    }

    std::size_t
    reconstruct(
        Path& path,
        const std::vector<Cell>& table,
        Subset set,
        std::size_t objective
    ) const {
        const Cell& entry = table[set];
        const State& state = entry.optima[objective];
        const Tensor& result = entry.tensor;
        if (state.left == 0) {
            const std::size_t id = std::countr_zero(set);
            if (state.cost.work == 0) {
                return id;
            }
            record(
                path,
                {id, std::nullopt, result.order, state.cost},
                inputs[id].axes,
                result.bytes
            );
        } else {
            const Subset right = set ^ state.left;
            const std::size_t lhs = reconstruct(path, table, state.left, objective);
            const std::size_t rhs = reconstruct(path, table, right, objective);
            const Tensor& a = table[state.left].tensor;
            const Tensor& b = table[right].tensor;
            const bool last = set + 1 == table.size();
            const std::string name = last ? target.order : project(result.axes, a.order + b.order);
            record(
                path,
                {lhs, rhs, name, pair(a, b, result)},
                a.axes | b.axes,
                last ? 0 : result.bytes
            );
        }
        return inputs.size() + path.steps.size() - 1;
    }

public:
    Contractions(
        const std::vector<std::string>& operands,
        const std::string& output,
        const std::unordered_map<char, double>& dimensions,
        Machine rates
    )
        : machine(rates) {
        if (operands.empty()
            || !(rates.throughput > 0)
            || !(rates.bandwidth > 0)
            || !(rates.element_bytes > 0)
            || !(rates.step_seconds >= 0)) {
            throw std::invalid_argument("Invalid contraction inputs or machine rates");
        }
        for (const std::string& sub : operands) {
            Axes mask = 0;
            double volume = 1;
            for (char name : sub) {
                if (bit(name) == 0) {
                    if (order.size() >= extents.size() || !dimensions.contains(name)) {
                        throw std::invalid_argument("Unknown or excessive einsum axis");
                    }
                    const double extent = dimensions.at(name);
                    if (extent <= 0 || !std::isfinite(extent) || std::trunc(extent) != extent) {
                        throw std::invalid_argument("Expected a positive integral dimension");
                    }
                    symbols[static_cast<unsigned char>(name)] = Axes{1} << order.size();
                    extents[order.size()] = extent;
                    order += name;
                }
                mask |= bit(name);
                volume *= dimensions.at(name);
            }
            // Read the entire operand even when extracting a diagonal.
            inputs.push_back({mask, volume * machine.element_bytes, sub});
        }
        for (char name : output) {
            if (bit(name) == 0 || (target.axes & bit(name)) != 0) {
                throw std::invalid_argument("Unknown or repeated output axis");
            }
            target.axes |= bit(name);
        }
        target.order = output;
        target.bytes = elements(target.axes) * machine.element_bytes;
    }

    std::array<Path, 2>
    exact() const {
        if (inputs.size() >= std::numeric_limits<Subset>::digits) {
            throw std::length_error("Too many operands for subset DP; lower exact_operand_limit");
        }
        const Subset all = (Subset{1} << inputs.size()) - 1;
        std::vector<Axes> referenced(all + 1);
        for (Subset set = 1; set <= all; ++set) {
            const Subset first = set & (~set + 1);
            referenced[set] = referenced[set ^ first] | inputs[std::countr_zero(set)].axes;
        }
        // Every contraction of a subset has the same live axes: those referenced
        // by the result or by its complement. Compute once, not once per split.
        std::vector<Cell> table(all + 1);
        for (Subset set = 1; set <= all; ++set) {
            Cell& cell = table[set];
            Tensor& sub = cell.tensor;
            const Axes live = referenced[set] & (target.axes | referenced[all ^ set]);
            sub.axes = live;
            sub.bytes = elements(live) * machine.element_bytes;
            sub.order = project(live, order);
            if (std::has_single_bit(set)) {
                const Tensor& original = inputs[std::countr_zero(set)];
                if (original.axes != live || original.order.size() != sub.order.size()) {
                    const Cost unary = cost(elements(original.axes), original.bytes + sub.bytes);
                    cell.optima.fill({unary, 0});
                } else {
                    sub.order = original.order;
                }
                continue;
            }

            // Fix the lowest operand on the left. Descending submasks retain
            // the Python path's deterministic first-encounter tie break.
            const Subset first = set & (~set + 1);
            for (Subset left = (set - 1) & set; left != 0; left = (left - 1) & set) {
                if ((left & first) == 0) {
                    continue;
                }
                const Cell& a = table[left];
                const Cell& b = table[set ^ left];
                const Cost local = pair(a.tensor, b.tensor, sub);
                for (std::size_t i = 0; i != cell.optima.size(); ++i) {
                    const Cost total = a.optima[i].cost + b.optima[i].cost + local;
                    State& best = cell.optima[i];
                    if (best.left == 0 || improves(total, best.cost, static_cast<Objective>(i))) {
                        best = {total, left};
                    }
                }
            }
        }
        std::array<Path, 2> paths;
        for (std::size_t i = 0; i < paths.size(); ++i) {
            paths[i].total = table[all].optima[i].cost;
            reconstruct(paths[i], table, all, i);
        }
        return paths;
    }

    Path
    fold(std::optional<Objective> greedy) const {
        Path path;
        if (inputs.size() == 1) {
            path.total = cost(elements(inputs[0].axes), inputs[0].bytes + target.bytes);
            record(path, {0, std::nullopt, target.order, path.total}, inputs[0].axes, 0);
            return path;
        }

        struct Operand {
            Tensor tensor;
            std::size_t id;
        };

        std::vector<Operand> active;
        for (const Tensor& tensor : inputs) {
            active.push_back({tensor, active.size()});
        }
        while (active.size() > 1) {
            // An axis referenced three or more times always survives a binary
            // contraction. An axis referenced twice survives iff only one of
            // those occurrences belongs to the pair.
            Axes seen = 0, twice = 0, always = target.axes;
            for (const Operand& operand : active) {
                always |= twice & operand.tensor.axes;
                twice |= seen & operand.tensor.axes;
                seen |= operand.tensor.axes;
            }
            std::size_t lhs = 0, rhs = 1;
            Tensor result{};
            Cost best{};
            const std::size_t candidates = greedy ? active.size() : 2;
            for (std::size_t i = 0; i < candidates; ++i) {
                for (std::size_t j = i + 1; j < candidates; ++j) {
                    const Tensor& a = active[i].tensor;
                    const Tensor& b = active[j].tensor;
                    const Axes axes = (a.axes | b.axes) & (always | (twice & (a.axes ^ b.axes)));
                    const Tensor out{axes, elements(axes) * machine.element_bytes, {}};
                    const Cost local = pair(a, b, out);
                    const bool better = greedy == Objective::Work ? local.work < best.work
                                                                  : local.wall_us < best.wall_us;
                    if ((i == 0 && j == 1) || better) {
                        lhs = i;
                        rhs = j;
                        result = out;
                        best = local;
                    }
                }
            }
            const Operand& a = active[lhs];
            const Operand& b = active[rhs];
            const bool last = active.size() == 2;
            result.order = last && !greedy ? target.order
                                           : project(result.axes, a.tensor.order + b.tensor.order);
            path.total = path.total + best;
            record(
                path,
                {a.id, b.id, result.order, best},
                a.tensor.axes | b.tensor.axes,
                last ? 0 : result.bytes
            );
            const std::size_t id = inputs.size() + path.steps.size() - 1;
            active.erase(active.begin() + rhs);
            if (greedy) {
                active.erase(active.begin() + lhs);
                active.push_back({std::move(result), id});
            } else {
                active[0] = {std::move(result), id};
            }
        }
        if (active.front().tensor.order != target.order) {
            path.steps.push_back({active.front().id, std::nullopt, target.order, {}});
        }
        return path;
    }
};
} // namespace

std::array<Path, 3>
contract(
    const std::vector<std::string>& operands,
    const std::string& output,
    const std::unordered_map<char, double>& dimensions,
    Machine machine,
    bool exact
) {
    const Contractions problem(operands, output, dimensions, machine);
    Path baseline = problem.fold(std::nullopt);
    if (operands.size() <= 2) {
        return {baseline, baseline, baseline};
    }
    if (exact) {
        auto [arithmetic, latency] = problem.exact();
        return {std::move(baseline), std::move(arithmetic), std::move(latency)};
    }
    return {std::move(baseline), problem.fold(Objective::Work), problem.fold(Objective::Latency)};
}

std::vector<double>
balance_tiles(
    std::vector<double> tiles,
    const std::vector<double>& limits,
    const std::vector<std::vector<std::size_t>>& projections,
    const std::vector<double>& budgets,
    std::size_t fill_rounds,
    std::size_t balance_rounds,
    double tolerance
) {
    if (tiles.size() != limits.size() || projections.size() != budgets.size()) {
        throw std::invalid_argument("Mismatched dimension or projection limits");
    }
    std::vector<std::vector<std::size_t>> consumers(tiles.size());
    for (std::size_t j = 0; j < projections.size(); ++j) {
        for (std::size_t axis : projections[j]) {
            consumers.at(axis).push_back(j);
        }
    }
    const auto slack = [&](std::size_t dst, std::size_t src) {
        double value = limits[dst] - tiles[dst];
        for (std::size_t j : consumers[dst]) {
            double used = 0;
            bool neutral = false;
            for (std::size_t axis : projections[j]) {
                used += tiles[axis];
                neutral |= axis == src;
            }
            if (!neutral) {
                value = std::min(value, budgets[j] - used);
            }
        }
        return value;
    };
    for (std::size_t round = 0; round < fill_rounds; ++round) {
        bool changed = false;
        for (std::size_t i = 0; i < tiles.size(); ++i) {
            const double growth = slack(i, tiles.size());
            if (growth > tolerance) {
                tiles[i] += growth;
                changed = true;
            }
        }
        if (!changed) {
            break;
        }
    }
    for (std::size_t round = 0; round < balance_rounds; ++round) {
        bool changed = false;
        for (std::size_t src = 0; src < tiles.size(); ++src) {
            for (std::size_t dst = 0; dst < tiles.size(); ++dst) {
                const double half = (tiles[src] - tiles[dst]) * 0.5;
                if (half <= tolerance) {
                    continue;
                }
                const double delta = std::min(half, slack(dst, src));
                if (delta > tolerance) {
                    tiles[src] -= delta;
                    tiles[dst] += delta;
                    changed = true;
                }
            }
        }
        if (!changed) {
            break;
        }
    }
    return tiles;
}
} // namespace proofline::discovery
