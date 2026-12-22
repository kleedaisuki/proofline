#include "proofline/monoids.hpp"

#include <array>
#include <cassert>
#include <stdexcept>

int
main() {
    using namespace proofline::monoids;
    const TrafficPlan plan{
        .inputs = {{{0}, {0, 1}}, {{1}}},
        .output = {0},
        .intermediates = {{0, 1}},
        .consumers = {2},
    };
    const std::array<Shape, 2> shapes{Shape{2, 4}, Shape{4, 8}};
    const auto traffic = evaluate(plan, shapes, 2);
    assert(traffic.size() == 2);
    assert(traffic[0].input_bytes == 24);
    assert(traffic[0].output_bytes == 4);
    assert(traffic[0].extra_bytes == 48);
    assert(traffic[1].intermediate_bytes.at(0) == 64);
    try {
        const std::array<Shape, 1> invalid{Shape{1}};
        (void)evaluate(plan, invalid, 2);
        return 1;
    } catch (const std::out_of_range&) {}
    const Reduction r{4, 24, 4, 0, 2, 4, 4, 3, 2};
    const std::array<Branch, 1> branches{Branch{2, 2, 8}};
    const std::array<Boundary, 3> boundaries{
        Boundary{3, 3, 2, 0, 3, 0},
        Boundary{3, 3, 0, 2, 3, 1},
        Boundary{4, 2, 0, 0, 3, 2}
    };
    const auto cuts = checkpoint_costs(r, branches, boundaries, 64, 256);
    assert(cuts.size() == 3);
    assert(cuts[0].traffic == 148);
    assert(cuts[1].traffic == 116);
    assert(cuts[2].traffic == 104);
    assert(cuts[0].replay_work == 0);
    assert(cuts[1].replay_work == 48);
    assert(cuts[2].replay_work == 96);
    assert(cuts[1].seconds == 3);
}
