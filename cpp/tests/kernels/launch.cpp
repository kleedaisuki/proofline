#include "proofline/launch.hpp"

#include <cmath>
#include <stdexcept>

int
main() {
    using namespace proofline::launch;
    const Factors costs = neighbor(
        {128, 128, 64, 1, 1, 2},
        {1e12, 1e12, 2e12, 0, 1},
        {64, 64, 1, 8, 2},
        {0.25, 0, 1, 0.9, 1, 1}
    );
    if (std::abs(costs[0] - 4.194304) > 1e-8
        || std::abs(costs[1] - 0.098304) > 1e-8
        || costs[2] != 0
        || costs[3] != 2)
        throw std::runtime_error("Partial wave or cold DRAM traffic was mispriced");
    const Chain stream{10, 10, 1, 2, 0};
    if (chains(5, 3, {&stream, 1}).at(0).wall != 39)
        throw std::runtime_error("Unexpected serialized stream time");
    const Stack stack{2, 5, 0.5, 0.5};
    if (stacks(4, {&stack, 1}).at(0).wall != 45)
        throw std::runtime_error("Incorrect dispatch overlap");
    const std::vector<Sample> data =
        {{2, 0, 0, 0, 4}, {0, 1, 0, 0, 3}, {0, 0, 1, 0, 4}, {0, 0, 0, 1, 5}};
    const Solver solver{0, 6, 0, 1e-8, 20};
    const Fit model = fit(data, solver);
    if (!model.converged || model.objective > 1e-20)
        throw std::runtime_error("Independent observations must calibrate exactly");
    if (std::abs(predict(model.factors, {1, 2, 1, 2, 0}) - 20) > 1e-8)
        throw std::runtime_error("Incorrect calibrated prediction");
}
