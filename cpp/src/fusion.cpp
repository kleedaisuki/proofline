#include "proofline/fusion.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <queue>
#include <stdexcept>
#include <utility>

namespace proofline::fusion {
Graph::Graph(const Group& ids, const std::vector<Group>& parents)
    : ids_(ids),
      children_(ids.size()) {
    if (ids.size() != parents.size()) {
        throw std::invalid_argument("Fusion graph must supply one parent list per operation");
    }
    index_.reserve(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (!index_.emplace(ids[i], i).second) {
            throw std::invalid_argument("Duplicate fusion operation ID");
        }
    }
    for (std::size_t i = 0; i < ids.size(); ++i) {
        for (const Id parent : parents[i]) {
            const auto it = index_.find(parent);
            if (it == index_.end())
                continue;
            if (it->second >= i) {
                throw std::invalid_argument("Fusion graph requires a topological ordering");
            }
            children_[it->second].push_back(i);
        }
    }
}

bool
Graph::convex(std::span<const Id> members) const {
    // A group is nonconvex iff a path can leave the group and reenter
    // before its last member. All such paths stay in [first, last].
    if (members.empty())
        return true;
    Order nodes;
    nodes.reserve(members.size());
    for (const Id id : members)
        nodes.push_back(index_.at(id));
    const auto [low, high] = std::minmax_element(nodes.begin(), nodes.end());
    const std::size_t first = *low, last = *high;
    if (last - first < 2)
        return true;
    enum class State : unsigned char { unseen, member, outside };
    std::vector<State> states(last - first + 1, State::unseen);
    for (const auto node : nodes)
        states[node - first] = State::member;
    for (std::size_t u = first; u < last; ++u) {
        const State state = states[u - first];
        if (state == State::unseen)
            continue;
        for (const std::size_t v : children_[u]) {
            if (v > last)
                break;
            auto& target = states[v - first];
            if (target == State::member) {
                if (state == State::outside)
                    return false;
            } else {
                target = State::outside;
            }
        }
    }
    return true;
}

std::optional<Order>
Graph::quotient(std::span<const Group> groups) const {
    const std::size_t n = ids_.size();
    constexpr std::size_t missing = static_cast<std::size_t>(-1);
    Order owner(n, missing);
    Group keys;
    keys.reserve(n);
    for (std::size_t group = 0; group < groups.size(); ++group) {
        const Group& members = groups[group];
        keys.push_back(
            members.empty() ? static_cast<Id>(group)
                            : *std::min_element(members.begin(), members.end())
        );
        for (const Id id : members) {
            std::size_t& item = owner[index_.at(id)];
            if (item != missing)
                throw std::invalid_argument("Overlapping fusion partition");
            item = group;
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (owner[i] == missing) {
            owner[i] = keys.size();
            keys.push_back(ids_[i]);
        }
    }
    // Count parallel crossing edges on both sides rather than maintaining
    // per-vertex hash sets. This preserves Kahn readiness and tie order.
    std::vector<Order> edges(keys.size());
    Order indegree(keys.size());
    for (std::size_t u = 0; u < n; ++u) {
        const std::size_t src = owner[u];
        for (const std::size_t v : children_[u]) {
            const std::size_t dst = owner[v];
            if (src == dst)
                continue;
            edges[src].push_back(dst);
            ++indegree[dst];
        }
    }
    using Entry = std::pair<Id, std::size_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<>> ready;
    for (std::size_t g = 0; g < keys.size(); ++g) {
        if (indegree[g] == 0)
            ready.emplace(keys[g], g);
    }
    std::size_t count = 0;
    Order order;
    order.reserve(groups.size());
    while (!ready.empty()) {
        const std::size_t u = ready.top().second;
        ready.pop();
        ++count;
        if (u < groups.size())
            order.push_back(u);
        for (const std::size_t v : edges[u]) {
            if (--indegree[v] == 0)
                ready.emplace(keys[v], v);
        }
    }
    if (count != keys.size())
        return std::nullopt;
    return order;
}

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
