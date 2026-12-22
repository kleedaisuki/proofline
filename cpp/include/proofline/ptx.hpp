#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace proofline::ptx {
using Block = std::size_t;
using Blocks = std::vector<Block>;
using Adjacency = std::vector<Blocks>;
using Parents = std::vector<std::optional<Block>>;
using Edge = std::pair<Block, Block>;

struct Loop {
    Blocks headers;
    Blocks latches;
    Blocks blocks;
    bool irreducible;
};

struct Interval {
    std::size_t start, finish;

    [[nodiscard]] bool
    contains(Interval child) const noexcept {
        return start <= child.start && child.finish <= finish;
    }
};

struct ControlFlow {
    // Each root points to itself; absent parent means unreachable from that root.
    Parents immediate;
    Parents post_immediate;
    std::vector<Loop> loops;
    std::vector<Interval> intervals;
    Blocks preorder;
    Parents unique_entry;

    [[nodiscard]] bool dominates(Block ancestor, Block vertex) const;
    [[nodiscard]] std::span<const Block> guarded_by(Block source, Block target) const;
};

// Dense IDs in program order. Entry is 0, last node is the synthetic EXIT.
// Post-dominance considers only paths that can reach EXIT from a live block.
[[nodiscard]] ControlFlow analyze_cfg(const Adjacency& successors);

// Longest predecessor chain per event; a cycle has no consistent strict ordering.
struct Ranks {
    Blocks levels;
    std::optional<Block> cycle_node;
};

[[nodiscard]] Ranks event_ranks(std::size_t count, std::span<const Edge> edges);
} // namespace proofline::ptx
