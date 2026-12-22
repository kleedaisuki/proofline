#include "transaction_graph.hpp"

#include <map>
#include <set>
#include <tuple>

namespace proofline::ptx::transactions {
namespace {
using Variable = std::pair<std::string, std::optional<std::size_t>>;
using Signature = std::set<std::pair<Variable, bool>>;

// A path fixes the CTA-uniform decisions. A separate selector identifies
// which threads on that path participate. Equal selectors let us compare
// per-thread byte counts even when the launch dimensions are unknown.
struct Condition {
    const Site& site;
    unsigned required = 0;
    unsigned mask = 0;
    Signature selector;
    bool possible = true;

    bool
    active(unsigned choices) const {
        return possible && (choices & mask) == required;
    }
};

class Paths {
    std::map<Variable, std::optional<bool>> literals_;
    std::map<Variable, unsigned> bits_;

public:
    void
    include(const Site& site) {
        for (const Participant& guard : site.guards) {
            if (guard.kind == PredicateKind::Thread)
                continue;
            auto& value = literals_[{guard.predicate, guard.definition}];
            if (guard.kind == PredicateKind::Constant)
                value = guard.constant;
        }
    }

    unsigned
    compile() {
        for (const auto& [key, fixed] : literals_) {
            if (fixed)
                continue;
            // Keep the published eight-free-variable proof budget. Known
            // constants do not consume bits.
            if (bits_.size() == 8)
                return 0;
            const unsigned bit = 1u << bits_.size();
            bits_.emplace(key, bit);
        }
        return 1u << bits_.size();
    }

    Condition
    select(const Site& site) const {
        Condition out{site};
        for (const Participant& guard : site.guards) {
            const Variable key{guard.predicate, guard.definition};
            if (guard.kind == PredicateKind::Thread) {
                out.selector.emplace(key, guard.truth);
                continue;
            }
            const auto& fixed = literals_.at(key);
            if (fixed) {
                if (*fixed != guard.truth)
                    out.possible = false;
            } else {
                const unsigned bit = bits_.at(key);
                if ((out.mask & bit) && bool(out.required & bit) != guard.truth)
                    out.possible = false;
                out.mask |= bit;
                if (guard.truth)
                    out.required |= bit;
            }
        }
        return out;
    }
};

struct Totals {
    Bounds bytes;
    Count per_issuer = 0;
    const Signature* signature = nullptr;
    bool homogeneous = true;
};

Totals
sum_active(std::span<const Condition> conditions, unsigned choices) {
    Totals out;
    for (const Condition& condition : conditions) {
        if (!condition.active(choices))
            continue;
        const Site& site = condition.site;
        const Count amount = site.operand.value();
        out.bytes.accumulate(
            {amount * site.min_issuers,
             site.max_issuers ? Limit(amount * *site.max_issuers) : std::nullopt}
        );
        out.per_issuer = out.per_issuer + amount;
        if (out.signature && *out.signature != condition.selector)
            out.homogeneous = false;
        out.signature = &condition.selector;
    }
    return out;
}

struct Balance {
    bool proven;
    std::optional<ByteMismatch> mismatch;
};

Balance
compare(const Sites& expects, const Sites& deliveries, const Site* wait) {
    Paths paths;
    if (wait)
        paths.include(*wait);
    for (const Site* site : expects)
        paths.include(*site);
    for (const Site* site : deliveries)
        paths.include(*site);
    const unsigned count = paths.compile();
    if (count == 0)
        return {false, {}};
    std::vector<Condition> requested, supplied;
    for (const Site* site : expects)
        requested.push_back(paths.select(*site));
    for (const Site* site : deliveries)
        supplied.push_back(paths.select(*site));
    const std::optional<Condition> guard = wait ? std::optional(paths.select(*wait)) : std::nullopt;
    bool proven = true;
    for (unsigned path = 0; path < count; ++path) {
        if (guard && !guard->active(path))
            continue;
        const Totals req = sum_active(requested, path);
        if (!req.signature)
            continue;
        const Totals got = sum_active(supplied, path);
        // A wait checks only its prefix; exact balance applies kernel-wide.
        if (got.bytes.maximum && req.bytes.minimum > *got.bytes.maximum)
            return {false, ByteMismatch{req.bytes.minimum, *got.bytes.maximum}};
        if (!wait && req.bytes.maximum && got.bytes.minimum > *req.bytes.maximum)
            return {false, ByteMismatch{*req.bytes.maximum, got.bytes.minimum}};
        if (req.bytes.exact() && got.bytes.exact())
            continue;
        if (req.homogeneous
            && got.homogeneous
            && got.signature
            && *req.signature == *got.signature) {
            if (wait ? req.per_issuer > got.per_issuer : req.per_issuer != got.per_issuer)
                return {false, ByteMismatch{req.per_issuer, got.per_issuer}};
        } else {
            proven = false;
        }
    }
    return {proven, {}};
}

bool
unknown(const Site* site) {
    return !site->operand;
}
} // namespace

void
check_bytes(const Barrier& barrier, Order& order, TransactionAudit& result) {
    const auto record =
        [&](Issue issue, const Site* site, std::optional<ByteMismatch> mismatch = {}) {
            result.findings.push_back({issue, site->instruction, barrier.id, mismatch, {}});
        };
    if (barrier.deliveries.empty()) {
        for (const Site* site : barrier.expects)
            record(Issue::NoTransfer, site);
        return;
    }
    const auto unresolved = std::ranges::find_if(barrier.expects, unknown);
    if (unresolved != barrier.expects.end())
        record(Issue::RuntimeExpected, *unresolved);
    bool shortfall = false;
    for (const Site* wait : barrier.waits) {
        Sites expects, deliveries;
        for (const Site* site : barrier.expects)
            if (order.can_feed(*site, *wait))
                expects.push_back(site);
        if (expects.empty())
            continue;
        for (const Site* site : barrier.deliveries)
            if (order.can_feed(*site, *wait))
                deliveries.push_back(site);
        if (std::ranges::any_of(deliveries, unknown)) {
            record(Issue::RuntimeWait, wait);
            continue;
        }
        if (std::ranges::any_of(expects, unknown))
            continue;
        const Balance balance = compare(expects, deliveries, wait);
        if (balance.mismatch) {
            shortfall = true;
            record(Issue::Shortfall, wait, balance.mismatch);
        } else if (!balance.proven)
            record(Issue::UnprovedWait, wait);
    }
    const Site* first = barrier.expects.front();
    if (std::ranges::any_of(barrier.deliveries, unknown)) {
        record(Issue::RuntimeDelivery, first);
    } else if (!shortfall && unresolved == barrier.expects.end()) {
        const Balance balance = compare(barrier.expects, barrier.deliveries, nullptr);
        if (balance.mismatch)
            record(Issue::Mismatch, first, balance.mismatch);
        else if (!balance.proven)
            record(Issue::UnprovedTotal, first);
    }
}
} // namespace proofline::ptx::transactions
