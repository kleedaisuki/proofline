#include "proofline/operators.hpp"

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>

int
main() {
    using proofline::operators::band_size;
    for (int rows = 0; rows < 14; ++rows)
        for (int cols = 0; cols < 14; ++cols)
            for (int left = -1; left < 16; ++left)
                for (int right = -1; right < 16; ++right)
                    for (bool bottom : {false, true}) {
                        std::uint64_t expected = 0;
                        for (int i = 0; i < rows; ++i) {
                            const int center = i + (bottom ? cols - rows : 0);
                            for (int j = 0; j < cols; ++j)
                                if ((left < 0 || center - j <= left)
                                    && (right < 0 || j - center <= right))
                                    ++expected;
                        }
                        if (band_size(rows, cols, left, right, bottom) != expected)
                            return 1;
                    }
    constexpr std::int64_t max = std::numeric_limits<std::int64_t>::max();
    if (band_size(max, max, 1, 0, true) != 2 * static_cast<std::uint64_t>(max) - 1)
        return 2;
    try {
        static_cast<void>(band_size(max, max, -1, -1, false));
    } catch (const std::overflow_error&) {
        return 0;
    }
    return 3;
}
