#include "proofline/ptx.hpp"

#include <algorithm>
#include <stdexcept>

namespace proofline::ptx {
namespace {
struct Frame {
    Block id;
    std::size_t cursor;
};

// Reverse postorder and Cooper-Harvey-Kennedy immediate dominators. Only store
// one link per block; a long straight line does not require a quadratic table.
// https://www.doc.ic.ac.uk/~livshits/classes/CO444H/reading/dom14.pdf
Parents
dominators(
    const Adjacency& next,
    const Adjacency& prev,
    Block root,
    const Parents* allowed = nullptr
) {
    std::vector<bool> visited(next.size());
    visited[root] = true;
    Blocks order;
    Blocks rank(next.size());
    std::vector<Frame> stack{{root, 0}};
    while (!stack.empty()) {
        Frame& frame = stack.back();
        const Block u = frame.id;
        if (frame.cursor == next[u].size()) {
            rank[u] = order.size();
            order.push_back(u);
            stack.pop_back();
            continue;
        }
        const Block v = next[u][frame.cursor++];
        if (!visited[v] && (!allowed || (*allowed)[v])) {
            visited[v] = true;
            stack.push_back({v, 0});
        }
    }
    Parents parent(next.size());
    parent[root] = root;
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto it = order.rbegin() + 1; it != order.rend(); ++it) {
            const Block u = *it;
            std::optional<Block> meet;
            for (Block v : prev[u]) {
                if (!parent[v])
                    continue;
                if (!meet) {
                    meet = v;
                    continue;
                }
                while (*meet != v) {
                    if (rank[*meet] < rank[v])
                        meet = parent[*meet];
                    else
                        v = *parent[v];
                }
            }
            if (parent[u] != meet) {
                parent[u] = meet;
                changed = true;
            }
        }
    }
    return parent;
}

// A subtree is a contiguous range in preorder, so back-edge detection is O(E).
void
build_index(const Adjacency& pred, ControlFlow& result) {
    const Parents& parent = result.immediate;
    Adjacency children(parent.size());
    for (Block u = 1; u < parent.size(); ++u)
        if (parent[u])
            children[*parent[u]].push_back(u);
    result.intervals.resize(parent.size());
    auto& spans = result.intervals;
    result.preorder.push_back(0);
    std::vector<Frame> stack{{0, 0}};
    std::size_t clock = 1;
    while (!stack.empty()) {
        Frame& frame = stack.back();
        const Block u = frame.id;
        if (frame.cursor == children[u].size()) {
            spans[u].finish = clock;
            stack.pop_back();
        } else {
            const Block child = children[u][frame.cursor++];
            spans[child].start = clock++;
            result.preorder.push_back(child);
            stack.push_back({child, 0});
        }
    }
    // Every first visit of v enters through a predecessor not dominated by v.
    // If there is exactly one such predecessor, its edge guards v's entire
    // subtree, even with multiple loop latches returning to v.
    result.unique_entry.resize(parent.size());
    for (Block v = 1; v < parent.size(); ++v) {
        if (!parent[v])
            continue;
        for (Block u : pred[v]) {
            if (!parent[u] || spans[v].contains(spans[u]))
                continue;
            if (result.unique_entry[v]) {
                result.unique_entry[v].reset();
                break;
            }
            result.unique_entry[v] = u;
        }
    }
}

void
natural_loops(const Adjacency& edges, const Adjacency& pred, ControlFlow& result) {
    const Block exit = edges.size() - 1;
    const auto& spans = result.intervals;
    // One reverse traversal per header even with multiple latches.
    Blocks seen(edges.size(), exit);
    for (Block h = 0; h < exit; ++h) {
        if (!result.immediate[h])
            continue;
        Loop loop{{h}, {}, {h}, false};
        seen[h] = h;
        for (Block u : pred[h]) {
            if (result.immediate[u] && spans[h].contains(spans[u])) {
                loop.latches.push_back(u);
                if (seen[u] != h) {
                    seen[u] = h;
                    loop.blocks.push_back(u);
                }
            }
        }
        if (loop.latches.empty())
            continue;
        for (std::size_t i = 1; i < loop.blocks.size(); ++i) {
            for (Block p : pred[loop.blocks[i]]) {
                if (result.immediate[p] && seen[p] != h) {
                    seen[p] = h;
                    loop.blocks.push_back(p);
                }
            }
        }
        std::ranges::sort(loop.blocks);
        result.loops.push_back(std::move(loop));
    }
}

// Tarjan with an explicit DFS stack avoids recursion limits on generated code.
// A cyclic SCC with exactly one entry is already represented by a natural loop.
void
irreducible_loops(const Adjacency& edges, const Adjacency& pred, ControlFlow& result) {
    const Block exit = edges.size() - 1;
    Blocks index(edges.size(), exit), low(edges.size()), active;
    std::vector<bool> on_stack(edges.size()), inside(edges.size()), header(edges.size());
    std::vector<Frame> stack;
    std::size_t sequence = 0;
    const auto enter = [&](Block u) {
        index[u] = low[u] = sequence++;
        on_stack[u] = true;
        active.push_back(u);
        stack.push_back({u, 0});
    };
    if (exit == 0)
        return;
    enter(0);
    while (!stack.empty()) {
        Frame& frame = stack.back();
        const Block u = frame.id;
        if (frame.cursor < edges[u].size()) {
            const Block v = edges[u][frame.cursor++];
            if (v == exit)
                continue;
            if (index[v] == exit)
                enter(v);
            else if (on_stack[v])
                low[u] = std::min(low[u], index[v]);
            continue;
        }
        stack.pop_back();
        if (!stack.empty()) {
            const Block parent = stack.back().id;
            low[parent] = std::min(low[parent], low[u]);
        }
        if (low[u] != index[u])
            continue;
        Loop loop{{}, {}, {}, true};
        do {
            const Block v = active.back();
            active.pop_back();
            on_stack[v] = false;
            inside[v] = true;
            loop.blocks.push_back(v);
        } while (loop.blocks.back() != u);
        if (loop.blocks.size() > 1) {
            for (Block b : loop.blocks) {
                header[b] = b == 0 || std::ranges::any_of(pred[b], [&](Block p) {
                                return result.immediate[p] && !inside[p];
                            });
                if (header[b])
                    loop.headers.push_back(b);
            }
            if (loop.headers.size() > 1) {
                std::ranges::sort(loop.blocks);
                std::ranges::sort(loop.headers);
                for (Block b : loop.blocks) {
                    if (std::ranges::any_of(edges[b], [&](Block v) { return header[v]; }))
                        loop.latches.push_back(b);
                }
            }
        }
        for (Block b : loop.blocks)
            inside[b] = header[b] = false;
        if (loop.headers.size() > 1)
            result.loops.push_back(std::move(loop));
    }
}
} // namespace

bool
ControlFlow::dominates(Block ancestor, Block vertex) const {
    return immediate.at(ancestor)
           && immediate.at(vertex)
           && intervals[ancestor].contains(intervals[vertex]);
}

std::span<const Block>
ControlFlow::guarded_by(Block source, Block target) const {
    if (source >= immediate.size() || target >= immediate.size())
        throw std::out_of_range("Edge outside CFG");
    if (source != unique_entry[target])
        return {};
    const auto [start, finish] = intervals[target];
    return std::span<const Block>(preorder).subspan(start, finish - start);
}

ControlFlow
analyze_cfg(const Adjacency& successors) {
    if (successors.empty() || !successors.back().empty())
        throw std::invalid_argument("CFG needs a terminal EXIT block at the last index");
    Adjacency pred(successors.size());
    for (Block u = 0; u < successors.size(); ++u) {
        for (Block v : successors[u]) {
            if (v >= pred.size())
                throw std::invalid_argument("CFG successor outside block range");
            if (pred[v].empty() || pred[v].back() != u)
                pred[v].push_back(u);
        }
    }
    ControlFlow result;
    result.immediate = dominators(successors, pred, 0);
    result.post_immediate = dominators(pred, successors, pred.size() - 1, &result.immediate);
    build_index(pred, result);
    natural_loops(successors, pred, result);
    irreducible_loops(successors, pred, result);
    return result;
}

Ranks
event_ranks(std::size_t count, std::span<const Edge> edges) {
    Adjacency children(count);
    Blocks incoming(count);
    for (const auto& [u, v] : edges) {
        if (u >= count || v >= count)
            throw std::invalid_argument("Dependency vertex outside event range");
        children[u].push_back(v);
        ++incoming[v];
    }
    Blocks ready;
    for (Block u = 0; u < count; ++u)
        if (!incoming[u])
            ready.push_back(u);
    Blocks levels(count);
    for (std::size_t i = 0; i < ready.size(); ++i) {
        const Block u = ready[i];
        for (Block v : children[u]) {
            levels[v] = std::max(levels[v], levels[u] + 1);
            if (--incoming[v] == 0)
                ready.push_back(v);
        }
    }
    if (ready.size() == count)
        return {std::move(levels), std::nullopt};
    // Trace an incoming edge in the residual graph until a genuine cycle is
    // encountered. A stalled consumer alone need not belong to the cycle.
    Blocks parent(count);
    for (const auto& [u, v] : edges)
        if (incoming[u])
            parent[v] = u;
    Block cursor = 0;
    while (!incoming[cursor])
        ++cursor;
    for (std::size_t i = 0; i < count; ++i)
        cursor = parent[cursor];
    return {{}, cursor};
}
} // namespace proofline::ptx
