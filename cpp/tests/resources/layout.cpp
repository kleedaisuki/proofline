#include "proofline/layout.hpp"

#include <limits>
#include <set>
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
    using Shape = std::vector<std::int64_t>;
    View channels{Shape{2, 3, 1, 5}, Shape{15, 1, 999, 3}, 2, 0};
    require(classify(channels) == "channels_last_nhwc");
    const Alignment proposal = alignment(channels, 1, 16).value();
    require(proposal.width == 2 && proposal.padding == 5 && !proposal.tma);
    channels.offset = 1;
    require(alignment(channels, 1, 16)->padding == 0);
    channels.offset.reset();
    require(!alignment(channels, 1, 16));
    require(alignment(channels, 3, 16)->width == 2);

    View large{Shape{2, 16}, Shape{1LL << 62, 1}, 4, 1LL << 62};
    require(alignment(large, 1, 16)->tma);
    require(alignment(large, 1, 16, 8)->width == 8);
    require(!alignment(large, 1, 16, 8)->tma);
    large.strides = Shape{std::numeric_limits<std::int64_t>::min(), 1};
    require(classify(large) == "negative_stride_reversed");
    require(!alignment(large, 1, 16)->tma);
    // Both origins are multiples of 2^64 bytes. Four bytes starting at
    // either residue fit one 32-byte sector.
    require(footprint(large, 0, 32, 32).sectors == 2);
    require(footprint(large, 0, 32, 32, true).sectors == 1);

    // Compare the analytical result to actual sector addresses, including
    // reverse traversal, broadcast and a non-power-of-two sector size.
    for (std::int64_t stride = -13; stride <= 13; ++stride) {
        std::set<std::int64_t> sectors;
        const View view{Shape{19}, Shape{stride}, 3, 300};
        for (std::int64_t lane = 0; lane < 19; ++lane)
            for (std::int64_t b = 0; b < 3; ++b)
                sectors.insert(((300 + lane * stride) * 3 + b) / 17);
        const Footprint result = footprint(view, 0, 32, 17);
        require(result.sectors == sectors.size() && result.ideal == (stride ? 4 : 1));
    }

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
