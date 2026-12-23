#include <array>
#include <cassert>
#include <proofline/evidence/ptx_sync.hpp>
#include <vector>

using namespace proofline::ptx;

int
main() {
    using Op = SyncOp;
    // A diamond where one path omits publication and another skips initialization.
    const SiteProgram diamond({{1, 2}, {3}, {3}, {4}, {}}, {0, 1, 2, 3, 4});
    std::array<SyncSite, 4> barriers{};
    barriers[1].op = Op::MbarInit;
    barriers[1].issuer = 1;
    barriers[1].leader = Leader::Proven;
    barriers[1].barriers = {5};
    barriers[3].op = Op::MbarArrive;
    barriers[3].issuer = 2;
    barriers[3].barriers = {5};
    const SyncReport both = check_synchronization(diamond, barriers, {}, false, 8);
    assert(both.converged && both.findings.size() == 2);
    assert(both.findings[0].hazard == Hazard::Uninitialized);
    assert(both.findings[1].hazard == Hazard::Unpublished);
    barriers[3].issuer = 1;
    const SyncReport same = check_synchronization(diamond, barriers, {}, false, 8);
    assert(same.findings.size() == 1 && same.findings[0].hazard == Hazard::Uninitialized);
    const SyncReport partial = check_synchronization(diamond, barriers, {}, false, 2);
    assert(!partial.converged && partial.steps == 2 && partial.findings.empty());

    const SiteProgram loop({{1}, {1, 2}, {}}, {0, 1, 2});
    std::array<SyncSite, 2> arrive{};
    arrive[1].op = Op::ClusterArrive;
    const SyncReport nested = check_synchronization(loop, arrive, {}, false, 8);
    assert(nested.converged && nested.findings.size() == 1);
    assert(nested.findings[0].hazard == Hazard::Nested);

    // Divergent lanes may observe a pending write from the opposite arm.
    const SiteProgram fork({{1, 2}, {2}, {3}, {}}, {0, 1, 2, 3});
    std::array<SyncSite, 3> memory{};
    memory[0].op = Op::Bulk;
    memory[0].accesses = {{"smem", std::pair{0, 8}, false}};
    memory[0].guard = Predicate{1, true, true, true};
    memory[1].op = Op::Read;
    memory[1].accesses = {{"smem", std::pair{4, 8}, false}};
    std::array<GuardedEdge, 1> edge{{{0, 1, {1, false, true, false}}}};
    assert(check_synchronization(fork, memory, edge, false, 8).findings.size() == 1);
    edge.front().predicate.uniform = true;
    assert(check_synchronization(fork, memory, edge, false, 8).findings.empty());

    const SiteProgram straight({{1}, {}}, {0, 4});
    std::array<SyncSite, 4> groups{};
    groups[0].op = Op::Wgmma;
    groups[0].pending = {"%f0"};
    groups[1].op = Op::Commit;
    groups[2].op = Op::Wait;
    groups[2].keep = 1;
    groups[3].reads = {"%f0"};
    const SyncReport live = check_synchronization(straight, groups, {}, false, 1);
    assert(live.findings.size() == 1 && live.findings[0].origin == 0);
    assert(live.findings[0].hazard == Hazard::WgmmaUse);
    groups[2].keep = 0;
    assert(check_synchronization(straight, groups, {}, false, 1).findings.empty());

    // Both arms carry the same pending load under distinct predicates.
    // The consumer gets one witness for that issuer, not one per path.
    std::array<SyncSite, 4> transfer{};
    transfer[0].op = Op::Load;
    transfer[0].pending = {"%r"};
    transfer[3].reads = {"%r"};
    const std::array<GuardedEdge, 2> divergent{
        {{0, 1, {2, true, true, false}}, {0, 2, {2, false, true, false}}}
    };
    const SyncReport pending = check_synchronization(diamond, transfer, divergent, false, 8);
    assert(pending.findings.size() == 1 && pending.findings[0].origin == 0);
    assert(pending.findings[0].hazard == Hazard::LoadUse);
}
