#include "proofline/pareto.hpp"
#include <array>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using Index = std::size_t;
using Vector = std::vector<double>;

std::vector<Index>
all_pairs(const Vector& data, const Vector& eps) {
    std::vector<Index> result;
    const Index width = eps.size();
    for (Index b = 0; b < data.size(); b += width) {
        bool dominated = false;
        for (Index a = 0; a < data.size(); a += width) {
            bool weak = true;
            bool strict = false;
            for (Index i = 0; i < width; ++i) {
                weak &= data[a + i] <= data[b + i] + eps[i];
                strict |= data[a + i] < data[b + i] - eps[i];
            }
            dominated |= weak && strict;
        }
        if (!dominated)
            result.push_back(b / width);
    }
    return result;
}
} // namespace

int
main() {
    using proofline::pareto::frontier;
    std::mt19937 engine(421);
    constexpr double infinity = std::numeric_limits<double>::infinity();
    constexpr std::array values{-infinity, -1.0, -0.5, 0.0, 0.25, 0.75, 1.0, infinity};
    for (Index width = 1; width <= 9; ++width) {
        for (Index count : {1, 23, 24, 25, 48, 49, 99, 193}) {
            Vector data(count * width);
            for (double& value : data)
                value = values[engine() % values.size()];
            Vector eps(width);
            if (frontier(data, width) != all_pairs(data, eps))
                return 1;
            for (double& value : eps)
                value = (engine() % 4) * 0.25;
            if (frontier(data, width, eps) != all_pairs(data, eps))
                return 2;
        }
    }
    try {
        static_cast<void>(frontier(std::array{1.0, 2.0, 3.0}, 2));
    } catch (const std::invalid_argument&) {
        return 0;
    }
    return 3;
}
