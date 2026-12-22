#include "proofline/evidence/ptx_transactions.hpp"
#include <cassert>

int
main() {
    using namespace proofline::ptx;
    using K = TransactionKind;
    using I = TransactionIssue;
    using Sites = std::vector<TransactionSite>;
    const SiteProgram program({{1}, {1, 2}, {3}, {}}, {0, 3, 4, 6});
    const Blocks polls{0};
    Sites sequence{
        {0, K::Init, {0}, 1, {}, 1, 1},
        {1, K::Expect, {0}, 64, {}, 1, 1},
        {2, K::Deliver, {0}, 64, {}, 1, 1},
        {3, K::Wait, {0}, 0, {}, 1, 1},
        {4, K::Arrive, {0}, 1, {}, 1, 1},
    };
    const TransactionAudit balanced = check_transactions(program, sequence, polls);
    assert(balanced.findings.empty() && balanced.ranks.levels == Blocks({0, 1, 2}));
    assert(balanced.program_edges == 3 && balanced.dependency_edges == 1);
    sequence[3].operand = 1;
    const TransactionAudit cycle = check_transactions(program, sequence, polls);
    assert(cycle.ranks.cycle_node && cycle.dependency_edges == 2);
    sequence[3].operand = 0;
    sequence[2].operand = 32;
    const auto shortage = check_transactions(program, sequence, polls);
    assert(shortage.findings.size() == 1 && shortage.findings[0].issue == I::Shortfall);
    assert(
        shortage.findings[0].mismatch->expected == 64
        && shortage.findings[0].mismatch->delivered == 32
    );
    // A witness is mathematical byte accounting, not an instruction-width register.
    const Integer huge = Integer::word(1ULL << 48) * Integer::word(1ULL << 48);
    sequence[1].operand = huge;
    assert(check_transactions(program, sequence, polls).findings.at(0).mismatch->expected == huge);
    sequence[1].operand = 64;
    sequence[2].operand = 128;
    assert(check_transactions(program, sequence, polls).findings[0].issue == I::Mismatch);
    sequence[2].operand = 64;
    sequence[2].guards = {{"%p", 0, {}, true, PredicateKind::Uniform, false}};
    assert(check_transactions(program, sequence, polls).findings.front().issue == I::Shortfall);
    sequence[2].guards.front().kind = PredicateKind::Constant;
    sequence[2].guards.front().constant = true;
    assert(check_transactions(program, sequence, polls).findings.empty());
    for (unsigned i = 0; i < 9; ++i) {
        sequence[2].guards.push_back({"%u", i, {}, true, PredicateKind::Uniform, false});
    }
    const auto unresolved = check_transactions(program, sequence, polls);
    assert(unresolved.findings.at(0).unproved() && unresolved.findings.at(1).unproved());
    assert(!shortage.findings.at(0).unproved());
    sequence[2].guards.clear();
    sequence[2].operand.reset();
    assert(check_transactions(program, sequence, polls).findings.front().issue == I::RuntimeWait);
    sequence.erase(sequence.begin() + 2);
    assert(check_transactions(program, sequence, polls).findings.front().issue == I::NoTransfer);
    const Sites epoch{
        {0, K::Init, {1}, 2, {}, 1, 1},
        {1, K::Arrive, {1}, 1, {}, 1, 1},
        {2, K::Synchronize, {}, {}, {}, 1, 1},
        {3, K::Wait, {1}, 0, {}, 1, 1}
    };
    const auto unfed = check_transactions(program, epoch, polls);
    assert(unfed.findings.front().issue == I::MissingArrivals);
    assert(unfed.findings.front().progress->arrived == 1);
}
