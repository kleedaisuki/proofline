#pragma once
#include "proofline/evidence/ptx_program.hpp"

#include "proofline/evidence/ptx_integer.hpp"
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace proofline::ptx {

using Count = Integer;
using BarrierId = std::size_t;
enum class TransactionKind { Init, Expect, Deliver, Arrive, Wait, Synchronize };
enum class PredicateKind { Thread, Uniform, Constant };

struct Participant {
    std::string predicate;
    std::optional<std::size_t> definition;
    std::optional<Block> branch;
    bool truth;
    PredicateKind kind;
    bool constant;
};

// One reachable site per instruction in source order. The operand is an
// initialization count, expected/delivered bytes, per-thread arrival count,
// or wait parity, respectively. Unknown runtime values stay distinct from 0.
struct TransactionSite {
    std::size_t instruction;
    TransactionKind kind;
    std::vector<BarrierId> barriers;
    std::optional<Count> operand;
    std::vector<Participant> guards;
    Count min_issuers;
    std::optional<Count> max_issuers;
};

enum class TransactionIssue {
    NoTransfer,
    RuntimeExpected,
    RuntimeWait,
    UnprovedWait,
    Shortfall,
    RuntimeDelivery,
    UnprovedTotal,
    Mismatch,
    NoProducer,
    MissingArrivals,
    InsufficientArrivals,
    ConditionalArrivals,
    NoEpochProducer,
    InsufficientTotal,
    AmbiguousPhase
};

struct ByteMismatch {
    Count expected;
    Count delivered;
};

struct PhaseProgress {
    Count phase;
    Count required;
    Count arrived;
};

struct TransactionFinding {
    TransactionIssue issue;
    std::size_t instruction;
    std::optional<BarrierId> barrier;
    std::optional<ByteMismatch> mismatch;
    std::optional<PhaseProgress> progress;

    // A witness disproves a claim. Lack of a tight bound is inconclusive,
    // even if every other static check produced a definite answer.
    [[nodiscard]] bool
    unproved() const noexcept {
        using I = TransactionIssue;
        switch (issue) {
        case I::RuntimeExpected:
        case I::RuntimeWait:
        case I::UnprovedWait:
        case I::RuntimeDelivery:
        case I::UnprovedTotal:
        case I::ConditionalArrivals:
        case I::AmbiguousPhase:
            return true;
        default:
            return false;
        }
    }
};

struct TransactionAudit {
    std::vector<TransactionFinding> findings;
    // Ranks and cycle witness refer to positions in this instruction table.
    std::vector<std::size_t> instructions;
    std::size_t program_edges = 0;
    std::size_t dependency_edges = 0;
    Ranks ranks;
};

// Spin loops model repeated polls, not repeated producer arrivals. Only
// blocking waits participate; single probes carry no arrival obligation.
[[nodiscard]] TransactionAudit check_transactions(
    const SiteProgram& program,
    std::span<const TransactionSite> sites,
    std::span<const std::size_t> spin_loops
);
} // namespace proofline::ptx
