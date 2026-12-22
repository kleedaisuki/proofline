#include "proofline/statistics.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace proofline::statistics {
namespace {

class BlockSampler {
    const RandomWords& fill_;
    std::size_t blocks_;
    unsigned shift_;
    std::array<std::uint32_t, 4096> words_;
    std::size_t next_ = words_.size();

public:
    BlockSampler(const RandomWords& fill, std::size_t blocks)
        : fill_(fill),
          blocks_(blocks),
          shift_(32u - std::bit_width(blocks)) {}

    std::size_t
    draw() {
        // Taking bit_width(blocks) high bits (including for powers of two) preserves
        // the randrange stream of existing saved reports. Modulo would bias draws.
        for (;;) {
            if (next_ == words_.size()) {
                fill_(words_);
                next_ = 0;
            }
            const std::uint32_t block = words_[next_++] >> shift_;
            if (block < blocks_) {
                return block;
            }
        }
    }
};

// Non-overlapping binary64 expansion. Unlike a running sum, opposing block deltas
// retain their low parts, so reordering by multiplicity cannot bias the estimate.
class Expansion {
    std::vector<double> parts_;

public:
    void
    reset() {
        parts_.clear();
    }

    bool
    add(double value) {
        std::size_t kept = 0;
        for (double part : parts_) {
            if (std::abs(value) < std::abs(part)) {
                std::swap(value, part);
            }
            const double sum = value + part;
            if (!std::isfinite(sum)) {
                return false;
            }
            const double residual = part - (sum - value);
            if (residual != 0.0) {
                parts_[kept++] = residual;
            }
            value = sum;
        }
        parts_.resize(kept);
        if (value != 0.0) {
            parts_.push_back(value);
        }
        return true;
    }

    double
    rounded() const {
        double value = 0.0;
        for (std::size_t i = parts_.size(); i > 0; --i) {
            const double part = parts_[i - 1];
            const double sum = value + part;
            const double residual = part - (sum - value);
            value = sum;
            if (residual == 0.0) {
                continue;
            }
            // Resolve a half-ulp tie in the direction of the remaining expansion.
            if (i > 1 && std::signbit(parts_[i - 2]) == std::signbit(residual)) {
                const double step = 2.0 * residual;
                if ((value + step) - value == step) {
                    value += step;
                }
            }
            break;
        }
        return value;
    }
};

class OrderedObservations {
    std::vector<std::pair<double, std::size_t>> ordered_;

public:
    explicit OrderedObservations(std::span<const double> data) {
        ordered_.reserve(data.size());
        for (std::size_t index = 0; index < data.size(); ++index) {
            ordered_.emplace_back(data[index], index / 2);
        }
        std::sort(ordered_.begin(), ordered_.end());
    }

    // Sort once. A block's frequency applies to both observations even when their
    // positions are far apart in the order of this particular metric.
    std::pair<double, double>
    middle(std::span<const std::size_t> counts) const {
        std::size_t target = counts.size();
        double lower = 0.0;
        for (const auto& [value, block] : ordered_) {
            const std::size_t count = counts[block];
            if (count > target) {
                return {target == 0 ? lower : value, value};
            }
            if (count != 0) {
                lower = value;
                target -= count;
            }
        }
        throw std::logic_error("bootstrap block count mismatch");
    }
};

} // namespace

Bootstrap
paired_bootstrap(
    std::span<const double> baseline,
    std::span<const double> candidate,
    std::size_t resamples,
    const RandomWords& fill
) {
    const std::size_t n = baseline.size();
    if (n == 0 || n != candidate.size() || n % 2 != 0) {
        throw std::invalid_argument("AB/BA samples must have equal, positive even lengths");
    }
    const std::size_t blocks = n / 2;
    if (blocks > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("bootstrap exceeds 32-bit block index space");
    }
    std::vector<double> delta(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!(baseline[i] > 0
              && candidate[i] > 0
              && std::isfinite(baseline[i])
              && std::isfinite(candidate[i]))) {
            throw std::invalid_argument("latencies must be finite and positive");
        }
        delta[i] = candidate[i] - baseline[i];
    }

    const OrderedObservations base_order(baseline);
    const OrderedObservations candidate_order(candidate);
    const OrderedObservations delta_order(delta);
    BlockSampler sampler(fill, blocks);
    std::vector<std::size_t> counts(blocks);
    Expansion sum;
    Bootstrap result;
    result.speedups.reserve(resamples);
    result.mean_deltas.reserve(resamples);
    result.median_deltas.reserve(resamples);

    for (std::size_t k = 0; k < resamples; ++k) {
        std::fill(counts.begin(), counts.end(), 0);
        sum.reset();
        bool finite = true;
        for (std::size_t i = 0; i < blocks; ++i) {
            const std::size_t block = sampler.draw();
            ++counts[block];
            finite = finite && sum.add(delta[2 * block]) && sum.add(delta[2 * block + 1]);
        }
        const auto [b0, b1] = base_order.middle(counts);
        const auto [c0, c1] = candidate_order.middle(counts);
        const auto [d0, d1] = delta_order.middle(counts);
        const double ratio = std::midpoint(b0, b1) / std::midpoint(c0, c1);
        if (!(ratio > 0.0 && std::isfinite(ratio))) {
            throw std::overflow_error("bootstrap resample ratio is not representable");
        }
        ++result.median_counts[{b0, b1, c0, c1}];
        result.speedups.push_back(ratio);
        result.median_deltas.push_back(std::midpoint(d0, d1));
        if (finite) {
            result.mean_deltas.push_back(sum.rounded() / static_cast<double>(n));
        } else {
            ++result.overflow_counts[counts];
        }
    }
    std::sort(result.speedups.begin(), result.speedups.end());
    std::sort(result.median_deltas.begin(), result.median_deltas.end());
    std::sort(result.mean_deltas.begin(), result.mean_deltas.end());
    return result;
}

} // namespace proofline::statistics
