#pragma once

#include "proofline/evidence/ptx_transactions.hpp"
#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace proofline::ptx::transactions {
using Site = TransactionSite;
using Kind = TransactionKind;
using Issue = TransactionIssue;
using Sites = std::vector<const Site*>;
using Limit = std::optional<Count>;

struct Bounds {
    Count minimum = 0;
    Limit maximum = 0;

    void
    accumulate(Bounds counts) {
        minimum = minimum + counts.minimum;
        maximum = maximum && counts.maximum ? Limit(*maximum + *counts.maximum) : std::nullopt;
    }

    bool
    exact() const {
        return maximum == minimum;
    }
};

inline bool
disjoint(const Site& a, const Site& b) {
    for (const Participant& x : a.guards)
        for (const Participant& y : b.guards)
            if (x.truth != y.truth
                && ((x.definition && x.definition == y.definition && x.predicate == y.predicate)
                    || (x.branch && x.branch == y.branch)))
                return true;
    return false;
}

// A producer is allowed to feed a wait in the next iteration of a true
// computation loop. The poll loop alone never gives it another iteration.
class Order {
    const SiteProgram& program_;
    Adjacency edges_;
    Adjacency loops_;
    Blocks epochs_, site_blocks_;
    std::unordered_map<Block, std::vector<bool>> forward_;

    bool
    reaches(Block from, Block to) {
        auto [it, first] = forward_.try_emplace(from);
        std::vector<bool>& seen = it->second;
        if (first) {
            seen.resize(edges_.size());
            Blocks stack{from};
            seen[from] = true;
            while (!stack.empty()) {
                const Block b = stack.back();
                stack.pop_back();
                for (Block v : edges_[b]) {
                    if (!seen[v]) {
                        seen[v] = true;
                        stack.push_back(v);
                    }
                }
            }
        }
        return seen[to];
    }

public:
    Order(
        const SiteProgram& program,
        std::span<const Site> sites,
        std::span<const std::size_t> spin_loops
    )
        : program_(program),
          edges_(program.exit()),
          loops_(program.exit()),
          epochs_(program.size()),
          site_blocks_(program.size()) {
        const auto& loops = program.flow().loops;
        std::vector<bool> spin(loops.size());
        for (std::size_t i : spin_loops)
            spin.at(i) = true;
        for (Block b = 0; b < program.exit(); ++b) {
            if (!program.reachable(b))
                continue;
            for (Block v : program.successors(b))
                if (v != program.exit())
                    edges_[b].push_back(v);
        }
        for (std::size_t i = 0; i < loops.size(); ++i) {
            const Loop& loop = loops[i];
            if (!spin[i])
                for (Block b : loop.blocks)
                    loops_[b].push_back(i);
            for (Block b : loop.latches)
                std::erase_if(edges_[b], [&](Block v) {
                    return std::ranges::find(loop.headers, v) != loop.headers.end();
                });
        }

        // Longest forward barrier depth, then one prefix scan per block for
        // synchronizations before an instruction. Only full CTA barriers count.
        Blocks incoming(program.exit()), depth(program.exit()), syncs(program.exit()), ready;
        for (const Site& site : sites) {
            site_blocks_[site.instruction] = program.block(site.instruction);
            if (site.kind == Kind::Synchronize) {
                epochs_[site.instruction] = 1;
                ++syncs[block(site)];
            }
        }
        for (const Blocks& out : edges_)
            for (Block v : out)
                ++incoming[v];
        for (Block b = 0; b < program.exit(); ++b)
            if (program.reachable(b) && !incoming[b])
                ready.push_back(b);
        for (std::size_t i = 0; i < ready.size(); ++i) {
            const Block b = ready[i];
            for (Block v : edges_[b]) {
                depth[v] = std::max(depth[v], depth[b] + syncs[b]);
                if (--incoming[v] == 0)
                    ready.push_back(v);
            }
        }
        for (Block b = 0; b < program.exit(); ++b) {
            std::size_t epoch = depth[b];
            for (std::size_t i : program.sites(b)) {
                const std::size_t advance = epochs_[i];
                epochs_[i] = epoch;
                epoch += advance;
            }
        }
    }

    Block
    block(const Site& site) const {
        return site_blocks_[site.instruction];
    }

    bool
    repeated(const Site& site) const {
        return !loops_[block(site)].empty();
    }

    std::size_t
    epoch(const Site& site) const {
        return epochs_[site.instruction];
    }

    bool
    precedes(const Site& a, const Site& b) {
        const Block from = block(a), to = block(b);
        return from == to ? a.instruction < b.instruction : reaches(from, to);
    }

    bool
    dominates(const Site& a, const Site& b) const {
        const Block from = block(a), to = block(b);
        return from == to ? a.instruction < b.instruction : program_.flow().dominates(from, to);
    }

    bool
    can_feed(const Site& a, const Site& b) {
        if (disjoint(a, b) || precedes(a, b))
            return true;
        const Blocks& other = loops_[block(b)];
        for (std::size_t i : loops_[block(a)])
            if (std::ranges::binary_search(other, i))
                return true;
        return false;
    }
};

struct Barrier {
    BarrierId id;
    bool initialized = false;
    Limit count;
    Sites expects, deliveries, waits;
    bool produced = false;
};

using Barriers = std::unordered_map<BarrierId, Barrier>;

void check_bytes(const Barrier& barrier, Order& order, TransactionAudit& result);
void
check_waits(const Sites& nodes, const Barriers& barriers, Order& order, TransactionAudit& result);

} // namespace proofline::ptx::transactions
