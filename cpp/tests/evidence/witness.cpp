#include "proofline/witness.hpp"
#include "proofline/matching.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace proofline::witness;

namespace {
void
all_four_by_four_matchings() {
    // A complete permutation can always extend a partial matching by adding
    // impossible edges. Counting valid edges gives an independent small oracle.
    for (unsigned mask = 0; mask < (1u << 16); ++mask) {
        Adjacency edges(4);
        for (Vertex i = 0; i < 16; ++i) {
            if (mask & (1u << i)) {
                edges[i / 4].push_back(i % 4);
            }
        }
        std::array<Vertex, 4> p{0, 1, 2, 3};
        unsigned expected = 0;
        do {
            unsigned count = 0;
            for (Vertex u = 0; u < 4; ++u) {
                count += (mask >> (4 * u + p[u])) & 1u;
            }
            expected = std::max(expected, count);
        } while (std::next_permutation(p.begin(), p.end()));

        for (bool left_first : {false, true}) {
            const auto [left, right] = match(edges, {}, left_first);
            unsigned observed = 0;
            for (Vertex u = 0; u < 4; ++u) {
                if (left[u] >= 0) {
                    assert(right[left[u]] == u);
                    assert(mask & (1u << (4 * u + left[u])));
                    ++observed;
                }
            }
            assert(observed == expected);
        }
    }
}
} // namespace

int
main() {
    all_four_by_four_matchings();
    for (bool left_first : {false, true}) {
        const auto [l, r] = match({{0}, {}}, {{0, 1}, {0}}, left_first);
        assert(l[0] == 1 && l[1] == 0 && r[0] == 1 && r[1] == 0);
    }
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::array r{1.0, 0.0, 1e-300, nan, 3.0, -inf};
    const std::array c{1.0, -2.0, 0.0, nan, inf, inf};
    const Refine unavailable = [](double, double, double, double) -> Metrics {
        throw std::logic_error("ordinary values require no refinement");
    };
    const Result o = compare(r, c, false, {0, 0, 1e-100}, 5, unavailable);
    assert(o.n_fail_finite == 2 && o.nonfinite_mismatch_count == 2);
    assert(o.underflow_flush_count == 1 && o.ref_finite_cand_nonfinite_count == 1);
    assert(
        o.worst_index == 4
        && o.max_abs_index == 4
        && o.median_abs_diff == 2.0
        && o.tail_abs_diff == inf
    );
    // Cover both sides of the implicit-zero partition, including odd lengths
    // and coincident median / tail ranks.
    for (std::size_t n = 1; n <= 33; ++n) {
        const std::vector<double> reference(n, 0.0);
        std::vector<double> candidate(n, 0.0);
        for (std::size_t changed = 0; changed <= n; ++changed) {
            if (changed > 0) {
                candidate[changed - 1] = static_cast<double>(changed);
            }
            std::vector<double> sorted(candidate);
            std::sort(sorted.begin(), sorted.end());
            for (std::size_t rank = n / 2; rank < n; ++rank) {
                const Result stats =
                    compare(reference, candidate, false, {0, 0, 0}, rank, unavailable);
                assert(stats.median_abs_diff == sorted[n / 2]);
                assert(stats.tail_abs_diff == sorted[rank]);
                assert(stats.worst_abs_diff == candidate[stats.worst_index]);
                assert(stats.max_abs_diff == sorted.back());
            }
        }
    }
}
