#include "proofline/transformation/scans.hpp"

#include <cassert>

using namespace proofline::transformation::scans;
using proofline::expression::Expression;
using proofline::expression::Instruction;

int
main() {
    const Expression one("one", {}, std::vector<Instruction>{{"literal", 1}});
    const Expression zero("zero", {}, std::vector<Instruction>{{"literal", 0}});
    const Expression big("big", {}, std::vector<Instruction>{{"literal", 1e6}});
    const Expression size(
        "chunk",
        {"batch", "length", "hidden", "state", "item", "chunk"},
        std::vector<Instruction>{{"load", 5}}
    );
    const Cost slow{big, one, one, zero};
    Search search{slow, slow, {one, one, size, zero}, {16, 4, 8}, 128, 3, 0.15, 0.35, 0.25};
    Target target{
        1e9,
        1e9,
        10,
        {3., 1., 0.3, 96, 255, true, false},
        {4., 1., 0.5, 0.5, 0.1, 0.5, 0.1, 1., 20., 10., 1.}
    };
    const Problem problem{2, 17, 64, 16, 2};
    const Selection ordinary = plan(problem, target, search);
    assert(ordinary.alternatives[ordinary.winner].scheme == Scheme::Chunked);
    assert(ordinary.preferred_chunk == 1 && ordinary.chunks[1].blocks == 5);
    assert(ordinary.alternatives[3].depth == 10);
    search.chunks = {64, 32};
    const Selection oversize = plan(problem, target, search);
    assert(
        oversize.chunks.size() == 1
        && oversize.chunks.front().blocks == 1
        && oversize.chunks.front().size == 32
    );
    assert(!oversize.chunks.front().feasible && oversize.alternatives[oversize.winner].feasible);
    const std::array<proofline::monoids::Boundary, 2> cuts{
        {{1, 1, 1, 0, 1, 0}, {1, 1, 0, 1, 1, 0}}
    };
    const std::array<proofline::monoids::Branch, 1> branches{{{8, 8, 1}}};
    const CheckpointPlan result =
        choose_checkpoint({128, 64, 64, 0, 2, 4, 4, 2, 1}, branches, cuts, 1e12, 1e9, 0);
    assert(result.winner == 1 && result.time_ratio > 1 && result.traffic_ratio > 1);
}
