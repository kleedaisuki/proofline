#include <proofline/evidence/ptx_memory.hpp>

#include <cassert>

int
main() {
    using namespace proofline::ptx;
    const SiteProgram loop({{1}, {1, 2}, {}}, {0, 1, 3});
    const MemoryTarget slot{{"s", {{0, 4}}, false}, {}};
    MemorySite load{1, MemoryOp::Load, {slot}, 4};
    MemorySite store{2, MemoryOp::Store, {slot}, 4};
    std::vector<MemorySite> sites{load, store};
    MemoryReport report = check_shared_memory(loop, sites, 3);
    assert(report.converged && report.findings.size() == 3);
    assert(report.findings[0].event == MemoryEvent::Raw && report.findings[0].previous == 2);
    assert(report.findings[1].event == MemoryEvent::ThreadConflict);
    assert(report.findings[2].event == MemoryEvent::War);
    report = check_shared_memory(loop, sites, 2);
    assert(!report.converged && report.findings.empty());

    const SiteProgram branches({{1, 2}, {3}, {3}, {}}, {0, 1, 2, 3});
    load.divergent_arms = {{0, true}};
    store.divergent_arms = {{0, false}};
    store.stored_value = 0;
    sites = {load, store};
    report = check_shared_memory(branches, sites, 3);
    assert(report.findings.size() == 2 && report.findings[0].event == MemoryEvent::SameValue);
    assert(report.findings[1].phase == 0 && report.findings[1].event == MemoryEvent::War);
    sites[0].targets = {{{"s", {{4, 8}}, false}, {}}};
    assert(check_shared_memory(branches, sites, 3).findings.size() == 1);

    const SiteProgram linear({{1}, {}}, {0, 3});
    MemoryTarget lane{{"s", {{0, 4}}, true}, 4};
    sites = {{0, MemoryOp::Store, {lane}, 4}, {2, MemoryOp::Load, {lane}, 4}};
    assert(check_shared_memory(linear, sites, 1).findings.empty());
    sites[1].targets[0].lane_stride = 8;
    assert(check_shared_memory(linear, sites, 1).findings.size() == 1);
    sites.insert(sites.begin() + 1, MemorySite{1, MemoryOp::Barrier});
    assert(check_shared_memory(linear, sites, 1).findings.empty());

    // A swizzled tile stores adjacent 8-byte vectors, with holes at bit 7.
    registers::LaneBits bits{registers::LaneBits::Kind::Address};
    bits.columns = {8, 16, 32, 64, 256, 512, 1024};
    const LaneFootprint first(bits, 128, 0), hole(bits, 128, 128), alias(bits, 128, 64);
    assert(first.isolated(8) && !first.isolated(16));
    using Disjoint = LaneFootprint::Disjoint;
    assert(std::holds_alternative<Disjoint>(first.overlap(8, hole, 8)));
    assert(std::holds_alternative<Disjoint>(first.overlap(8, first, 8)));
    assert(std::holds_alternative<LaneCollision>(first.overlap(8, alias, 8)));
    const LaneFootprint duplicate(bits, 256, 0), duplicate_hole(bits, 256, 128);
    assert(!duplicate.isolated(8));
    assert(
        std::get<LaneCollision>(duplicate.overlap(8, duplicate, 8)) == (LaneCollision{0, 128, 0, 8})
    );
    assert(std::holds_alternative<Disjoint>(duplicate.overlap(8, duplicate_hole, 8)));
    bits.bias = 64;
    const LaneFootprint permuted(bits, 128, 0);
    assert(std::holds_alternative<LaneCollision>(first.overlap(8, permuted, 8)));
    assert(std::holds_alternative<Disjoint>(first.overlap(8, LaneFootprint(bits, 128, 2048), 8)));
}
