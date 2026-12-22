#include "proofline/pipeline.hpp"

#include <cstdlib>
#include <limits>

int
main() {
    using namespace proofline::pipeline;
    for (std::uint64_t tile = 1; tile <= 64; ++tile) {
        for (std::uint64_t slice = 1; slice <= 129; ++slice) {
            std::uint64_t expected = 0;
            for (std::uint64_t count = 1; count <= 70; ++count) {
                const std::uint64_t first = (count - 1) * slice / tile;
                const std::uint64_t last = (count * slice - 1) / tile;
                expected = std::max(expected, last - first + 1);
                if (max_intersections(count, slice, tile) != expected) {
                    return EXIT_FAILURE;
                }
            }
        }
    }
    using Bytes = std::uint64_t;
    const Bytes big = std::numeric_limits<Bytes>::max();
    const Edges parents{{}, {}, {0}, {1}, {0}};
    const Grants<Bytes> grants = allocate<Bytes>(parents, {8, 8, 0, 0, 0}, {0, 0, 2, 5, 8}, 8, 100);
    // 0->2 already owns 2 bytes. 1->3 owns 5; peak limits 0->4 to 3, not 1.
    if (grants != Grants<Bytes>{{0, 2, 2}, {1, 3, 5}, {0, 4, 3}}) {
        return EXIT_FAILURE;
    }
    if (allocate<Bytes>({{}, {0}}, {big, 0}, {0, big}, big, big) != Grants<Bytes>{{0, 1, big}}) {
        return EXIT_FAILURE;
    }
    if (stable_order({{}, {0}, {}}) != std::vector<Stage>{1, 0, 2}) {
        return EXIT_FAILURE;
    }
    const Wave result = wave_cost(65, 64, 1, 64, 64, 4, 0.5, 0.01);
    if (result.penalty != 0.5 || result.blocks != 2 || result.utilization != 0.5) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
