#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace proofline::fusion {
using Id = std::int64_t;
using Group = std::vector<Id>;
using Order = std::vector<std::size_t>;

// The caller supplies active operations in topological order. Edges from cached
// or external values disappear once, when this immutable graph is constructed.
class Graph {
public:
    Graph(const Group& ids, const std::vector<Group>& parents);
    [[nodiscard]] bool convex(std::span<const Id> members) const;
    [[nodiscard]] std::optional<Order> quotient(std::span<const Group> groups) const;

private:
    Group ids_;
    std::unordered_map<Id, std::size_t> index_;
    std::vector<Order> children_;
};

// The Python policy orders candidates. The kernel tests resource equations
// (including simultaneous residency) against a vector of preferred budgets.
struct Tile {
    std::uint32_t rows, columns, threads;
};

struct Footprint {
    // Shared = r*row + c*column + r*c*area. Register count per lane is
    // max(min_registers, ceil((r*row_live+c*col_live)/threads)*width + overhead).
    double row, column, area;
    double row_live, col_live, width, overhead, min_registers;
};

struct Allocation {
    Tile tile;
    double shared_bytes, registers;
    bool feasible;
};

class TileSpace {
public:
    explicit TileSpace(std::vector<Tile> candidates);
    [[nodiscard]] Allocation allocate(
        const Footprint& cost,
        double max_rows,
        std::span<const double> budgets,
        double register_file,
        double register_limit
    ) const;

private:
    std::vector<Tile> candidates_;
};

// Simultaneously evaluate two assignments of duration and resource consumption
// on one schedule DAG. Durations and throughput-denominator time units agree.
using Work = std::array<double, 4>;

struct Job {
    double duration;
    Work demand;
};

struct Comparison {
    Job baseline;
    Job candidate;
    bool serialized;
};

struct Timing {
    double serialized{};
    double parallel{};
    double traffic{};
    double makespan{};
};

using Edge = std::array<std::size_t, 2>;
[[nodiscard]] std::array<Timing, 2>
timeline(std::span<const Comparison> jobs, std::span<const Edge> edges, const Work& rates);
} // namespace proofline::fusion
