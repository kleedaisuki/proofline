#include "proofline/layout.hpp"

#include <stdexcept>

namespace {
void
require(bool condition) {
    if (!condition)
        throw std::logic_error("layout contract failed");
}
} // namespace

int
main() {
    using namespace proofline::layout;
    require(vector_width(2, 14, 8) == 8);
    require(vector_width(4, 16, 12) == 4);
    require(sector_count(32, 0, 0, 4, 32) == 1);
    require(sector_count(32, 4, 4, 4, 32) == 5);
    require(sector_count(32, 4, 128, 4, 32) == 32);
    require(!mapped_extent({12, 68, 4, 68, 4}, {5, 2, 5}).fits);
    require(mapped_extent({32, 32, 4, 32, 4}, {5, 2, 5}).high_water == 4096);
    constexpr Banks banks{32, 4, 32, 32};
    require(bank_conflicts({32, 32, 4, 32, 4}, Axis::column, banks, {}).degree == 32);
    require(bank_conflicts({32, 32, 4, 33, 4}, Axis::column, banks, {}).degree == 1);
    require(bank_conflicts({32, 32, 4, 32, 4}, Axis::column, banks, {5, 2, 5}).degree == 1);
    require(bank_conflicts({32, 32, 2, 32, 2}, Axis::row, banks, {}).degree == 1);
    require(bank_conflicts({64, 4, 4, 130, 4}, Axis::column, banks, {5, 2, 7}).degree > 1);
}
