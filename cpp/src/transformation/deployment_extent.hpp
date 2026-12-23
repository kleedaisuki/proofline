#pragma once

#include <charconv>
#include <string_view>

namespace proofline::transformation::deploy {

// Zero means the shape is symbolic, empty or otherwise unsuitable for
// estimating positive work. It does not prevent a shape-polymorphic edit.
[[nodiscard]] inline std::size_t
extent(std::string_view value) {
    std::size_t dim{};
    const auto end = value.data() + value.size();
    const auto [next, ec] = std::from_chars(value.data(), end, dim);
    return next == end && ec == std::errc{} ? dim : 0;
}

} // namespace proofline::transformation::deploy
