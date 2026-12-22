#include "proofline/precision.hpp"
#include <array>
#include <cassert>
#include <cmath>
#include <stdexcept>

int
main() {
    using namespace proofline::precision;
    const std::array<Layer, 2> layers{Layer{{0, 12}, {.5, 4}}, Layer{{.25, 8}, {.75, 3}}};
    const std::array budgets{.1, .25, .75, 1.25};
    const Solutions result = allocate(layers, budgets, 320);
    assert(!result[0]);
    assert(result[1] == Assignment({0, 0}));
    assert(result[2] == Assignment({1, 0}));
    assert(result[3] == Assignment({1, 1}));

    const std::array nodes{
        Node{100, 80, 160, 1, 16, 64, false, true},
        Node{40, 24, 24, 2, 0, 0, true, true}
    };
    const std::array formats{Format{50, 0.5, 0.25, 25, 0.5, 10, 1, true}};
    const Estimate estimate = sweep(nodes, formats, 16, 64, 100, 1).front();
    assert(estimate.work == 140 && estimate.traffic == 72);
    assert(estimate.guarded == 1 && estimate.quantized == 1);
    assert(estimate.seconds == 6 && estimate.memory == 0.72);
    return 0;
}
