#include "proofline/statistics.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <random>
#include <stdexcept>

int
main() {
    using namespace proofline::statistics;
    const std::array<double, 4> base{10, 20, 200, 400};
    const std::array<double, 4> candidate{5, 10, 100, 200};
    const auto first_only = [](std::span<std::uint32_t> words) {
        std::fill(words.begin(), words.end(), 0);
    };
    const Bootstrap first = paired_bootstrap(base, candidate, 8, first_only);
    assert(first.mean_deltas == std::vector<double>(8, -7.5));
    assert(first.median_deltas == first.mean_deltas);
    assert(first.median_counts.at({10, 20, 5, 10}) == 8);

    std::mt19937 rng{1};
    const auto mixed = [&rng](std::span<std::uint32_t> words) {
        std::generate(words.begin(), words.end(), [&rng]() { return rng(); });
    };
    const Bootstrap all = paired_bootstrap(base, candidate, 16384, mixed);
    assert(all.speedups == std::vector<double>(16384, 2.0));
    assert(all.median_counts.size() == 3);
    assert(all.mean_deltas.size() == 16384);
    assert(all.overflow_counts.empty());

    const std::array<double, 4> huge{1e308, 1e308, 1, 1};
    const Bootstrap extreme = paired_bootstrap(huge, candidate, 4, first_only);
    assert(extreme.mean_deltas.empty());
    assert(extreme.overflow_counts.at({2, 0}) == 4);

    try {
        paired_bootstrap(base, std::span(candidate).subspan(1), 8, first_only);
        return 1;
    } catch (const std::invalid_argument&) {}
}
