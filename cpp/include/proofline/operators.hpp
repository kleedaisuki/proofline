#pragma once

#include <cstdint>

namespace proofline::operators {

/// Number of matrix entries within [diagonal - left, diagonal + right].
/// A negative extent is unbounded; the anchor is the upper-left or lower-right corner.
[[nodiscard]] std::uint64_t band_size(
    std::int64_t rows,
    std::int64_t cols,
    std::int64_t left,
    std::int64_t right,
    bool bottom_right
);

} // namespace proofline::operators
