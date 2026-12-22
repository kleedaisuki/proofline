#include "transaction_graph.hpp"

namespace proofline::ptx::transactions {
namespace {
bool
matches(const Site& a, const Site& b) {
    for (BarrierId id : a.barriers)
        if (std::ranges::find(b.barriers, id) != b.barriers.end())
            return true;
    return false;
}

Limit
initial(const Site& wait, const Barriers& barriers) {
    if (wait.barriers.empty())
        return std::nullopt;
    const Limit count = barriers.at(wait.barriers.front()).count;
    for (BarrierId id : wait.barriers)
        if (count != barriers.at(id).count)
            return std::nullopt;
    return count;
}

Bounds
arrivals(const Site& site, const Order& order) {
    const Limit count = site.kind == Kind::Expect ? Limit(1) : site.operand;
    if (!count || *count < 0)
        return {0, {}};
    const bool conditional = std::ranges::any_of(site.guards, [](const Participant& g) {
        return g.kind == PredicateKind::Uniform;
    });
    return {
        conditional ? 0 : *count * site.min_issuers,
        !order.repeated(site) && site.max_issuers ? Limit(*count * *site.max_issuers) : std::nullopt
    };
}

struct Producers {
    Blocks nodes;
    Bounds count;

    void
    append(std::size_t index, Bounds issuer_count) {
        nodes.push_back(index);
        count.accumulate(issuer_count);
    }
};

struct Phase {
    Count number, arrived;

    void
    advance(const Site& site, Count n, Count amount) {
        // Pending completion bytes keep an expect_tx instruction from
        // advancing multiple phases even with several issuing warps.
        if (site.kind == Kind::Expect && amount > n) {
            number += 1;
            arrived = 0;
        } else {
            const Count total = arrived + amount;
            auto [phases, pending] = total.divmod(n);
            number += phases;
            arrived = std::move(pending);
        }
    }
};

class WaitGraph {
    const Sites& nodes_;
    const Barriers& barriers_;
    Order& order_;
    TransactionAudit& result_;
    std::vector<Edge> edges_;
    std::vector<Bounds> counts_;

    bool
    program_edge(const Site& from, const Site& to) {
        return !disjoint(from, to) && order_.precedes(from, to);
    }

    void
    require(const Producers& group, std::size_t wait) {
        result_.dependency_edges += group.nodes.size();
        // Keep the exposed HB count distinct while ranking each edge once.
        for (std::size_t source : group.nodes)
            if (!program_edge(*nodes_[source], *nodes_[wait]))
                edges_.emplace_back(source, wait);
    }

    void
    check(std::size_t index) {
        const Site& wait = *nodes_[index];
        const auto report = [&](Issue issue, std::optional<PhaseProgress> progress = {}) {
            const std::optional<BarrierId> barrier =
                wait.barriers.empty() ? std::nullopt : std::optional(wait.barriers.front());
            result_.findings.push_back({issue, wait.instruction, barrier, {}, progress});
        };
        Producers prior, same, before, after, other;
        bool preceding_zero = false;
        for (std::size_t i = 0; i < nodes_.size(); ++i) {
            const Site& site = *nodes_[i];
            if (i == index || !matches(wait, site))
                continue;
            if (site.kind == Kind::Wait) {
                preceding_zero |= site.operand == 0 && order_.precedes(site, wait);
                continue;
            }
            if (order_.epoch(site) < order_.epoch(wait)) {
                prior.append(i, counts_[i]);
            } else if (order_.epoch(site) == order_.epoch(wait)) {
                same.append(i, counts_[i]);
                const bool overlap = !disjoint(site, wait);
                if (overlap && order_.dominates(site, wait))
                    before.append(i, counts_[i]);
                else if (overlap && order_.precedes(wait, site))
                    after.append(i, counts_[i]);
                else
                    other.append(i, counts_[i]);
            }
        }

        const Limit n = initial(wait, barriers_);
        const bool repeat = order_.repeated(wait);
        if (n && prior.count.exact() && before.count.exact()) {
            auto [completed, pending] = prior.count.minimum.divmod(*n);
            Phase phase{std::move(completed), std::move(pending)};
            for (std::size_t i : before.nodes)
                phase.advance(*nodes_[i], *n, counts_[i].minimum);
            if (wait.operand && (wait.operand->low() & 1) != (phase.number.low() & 1)) {
                // Already satisfied: a later arrival starts another phase.
                require(before, index);
                return;
            }
            Bounds remaining = other.count;
            remaining.accumulate(after.count);
            const Count need = *n - phase.arrived;
            if (other.nodes.empty() && after.nodes.empty()) {
                report(Issue::MissingArrivals, PhaseProgress{phase.number, *n, phase.arrived});
                return;
            }
            if (!repeat && remaining.maximum && *remaining.maximum < need) {
                report(
                    Issue::InsufficientArrivals,
                    PhaseProgress{phase.number, *n, phase.arrived + *remaining.maximum}
                );
            } else if (!repeat && remaining.minimum < need) {
                report(
                    Issue::ConditionalArrivals,
                    PhaseProgress{phase.number, *n, phase.arrived + remaining.minimum}
                );
            }
            require(before, index);
            require(other, index);
            require(after, index);
            return;
        }

        const bool phase_one = wait.operand == 1;
        if (phase_one && prior.nodes.empty() && before.nodes.empty() && !preceding_zero)
            return;
        const bool same_only = phase_one && (!prior.nodes.empty() || preceding_zero);
        if (same.nodes.empty() && (same_only || prior.nodes.empty())) {
            report(Issue::NoEpochProducer);
            return;
        }
        if (!repeat && n) {
            if (wait.operand == 0
                && prior.count.maximum
                && same.count.maximum
                && *prior.count.maximum + *same.count.maximum < *n) {
                report(
                    Issue::InsufficientTotal,
                    PhaseProgress{0, *n, *prior.count.maximum + *same.count.maximum}
                );
            } else
                report(Issue::AmbiguousPhase);
        }
        if (!same_only)
            require(prior, index);
        require(same, index);
    }

public:
    WaitGraph(const Sites& nodes, const Barriers& barriers, Order& order, TransactionAudit& result)
        : nodes_(nodes),
          barriers_(barriers),
          order_(order),
          result_(result) {}

    void
    run() {
        for (std::size_t i = 0; i < nodes_.size(); ++i) {
            counts_.push_back(
                nodes_[i]->kind == Kind::Wait ? Bounds{} : arrivals(*nodes_[i], order_)
            );
            for (std::size_t j = 0; j < nodes_.size(); ++j)
                if (i != j && program_edge(*nodes_[i], *nodes_[j]))
                    edges_.emplace_back(i, j);
        }
        result_.program_edges = edges_.size();
        for (std::size_t i = 0; i < nodes_.size(); ++i)
            if (nodes_[i]->kind == Kind::Wait)
                check(i);
        result_.ranks = event_ranks(nodes_.size(), edges_);
    }
};
} // namespace

void
check_waits(const Sites& nodes, const Barriers& barriers, Order& order, TransactionAudit& result) {
    WaitGraph(nodes, barriers, order, result).run();
}
} // namespace proofline::ptx::transactions
