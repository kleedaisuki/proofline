#include "proofline/parity.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

int
main() {
    using namespace proofline::parity;
    constexpr Tolerances exact{0, 0, 1e-12};
    constexpr double limit = std::numeric_limits<double>::max();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();

    const Result boundary = compare(std::array{1.0, 2.0}, std::array{0.5, 3.0}, {0.5, 0, 1e-12});
    assert(boundary.close && boundary.max_normalized == 1.0 && boundary.max_relative == 0.5);
    const Result mismatch = compare(std::array{0.0}, std::array{1.0}, exact);
    assert(!mismatch.close && std::isinf(mismatch.max_normalized));
    assert(mismatch.max_relative == 1e12);
    const Result overflow = compare(std::array{-limit}, std::array{limit}, exact);
    assert(overflow.finite_inputs && !overflow.close && std::isinf(overflow.max_absolute));
    const Result invalid = compare(std::array{-limit, nan}, std::array{limit, nan}, exact);
    assert(!invalid.finite_inputs && !invalid.close);
    try {
        static_cast<void>(compare(std::array{1.0}, std::array{1.0, 2.0}, exact));
        assert(false);
    } catch (const std::invalid_argument&) {}
}
