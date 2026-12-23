#include <proofline/pareto.hpp>
#include <proofline/roofline.hpp>

#include <array>
#include <cstddef>
#include <vector>

int
main() {
    // Choose non-dominated (time, memory) plans. Use both header-only and compiled APIs.
    constexpr double seconds = proofline::roofline::evaluate(8, 24, 1, 4, 8, 1).seconds;
    static_assert(seconds == 3);
    constexpr std::array<double, 6> plans{seconds, 24, 4, 32, 5, 16};
    const std::vector<std::size_t> frontier = proofline::pareto::frontier(plans, 2);
    return frontier == std::vector<std::size_t>{0, 2} ? 0 : 1;
}
