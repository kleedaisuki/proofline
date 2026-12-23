#include <proofline/calibration.hpp>
#include <proofline/decimal.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace proofline::calibration {
namespace {
using Index = std::size_t;
using Samples = std::span<const Sample>;

bool
positive(double x) {
    return x > 0 && std::isfinite(x);
}

double
coefficient(double value) {
    return decimal::round_scaled(value, 1e6);
}

// Neumaier summation keeps cancellation in a nearly flat regression from
// changing a slope's sign, including when a single observed latency dominates.
struct Sum {
    double main{};
    double residue{};

    void
    add(double value) {
        const double next = main + value;
        residue +=
            std::abs(main) >= std::abs(value) ? (main - next) + value : (value - next) + main;
        main = next;
    }

    [[nodiscard]] double
    value() const {
        return main + residue;
    }
};

struct Error {
    Sum sum;

    void
    add(Sample s, Fit fit) {
        const double relative =
            std::abs(fit.scale * (s.predicted / s.observed) + fit.offset / s.observed - 1.0);
        sum.add(std::isfinite(relative) ? relative : 1e300);
    }

    [[nodiscard]] double
    pct(Index count) const {
        const double percent = 100.0 * (sum.value() / static_cast<double>(count));
        return std::isfinite(percent) ? percent : 1e300;
    }
};

class Median {
    std::vector<double> ratios;
    Constraints bounds;

public:
    Median(Samples samples, Constraints limits)
        : bounds(limits) {
        ratios.reserve(samples.size());
        for (const Sample s : samples) {
            ratios.push_back(s.observed / s.predicted);
        }
        std::sort(ratios.begin(), ratios.end());
    }

    [[nodiscard]] Fit
    excluding(const Sample* omitted = nullptr) const {
        // Deleting any one of a group of tied elements has the same result.
        const Index rank = omitted ? static_cast<Index>(
                                         std::lower_bound(
                                             ratios.begin(),
                                             ratios.end(),
                                             omitted->observed / omitted->predicted
                                         )
                                         - ratios.begin()
                                     )
                                   : ratios.size();
        const Index n = ratios.size() - (omitted != nullptr);
        const auto at = [&](Index i) { return ratios[i + (i >= rank)]; };
        const double scale = n % 2 ? at(n / 2) : (at(n / 2 - 1) + at(n / 2)) / 2.0;
        return {coefficient(std::clamp(scale, bounds.scale_min, bounds.scale_max)), 0, 0, 0};
    }
};

struct Moments {
    double sx{};
    double sy{};
    double mx{};
    double my{};
    double xx{};
    double xy{};

    [[nodiscard]] static Moments
    calculate(Samples samples, const Sample* omitted = nullptr) {
        Moments out;
        for (const Sample& s : samples) {
            if (&s != omitted) {
                out.sx = std::max(out.sx, s.predicted);
                out.sy = std::max(out.sy, s.observed);
            }
        }
        Sum x, y;
        const double n = static_cast<double>(samples.size() - (omitted != nullptr));
        for (const Sample& s : samples) {
            if (&s != omitted) {
                x.add(s.predicted / out.sx);
                y.add(s.observed / out.sy);
            }
        }
        out.mx = x.value() / n;
        out.my = y.value() / n;
        Sum xx, xy;
        for (const Sample& s : samples) {
            if (&s != omitted) {
                const double dx = s.predicted / out.sx - out.mx;
                xx.add(dx * dx);
                xy.add(dx * (s.observed / out.sy - out.my));
            }
        }
        out.xx = xx.value();
        out.xy = xy.value();
        return out;
    }

    [[nodiscard]] Moments
    excluding(Samples samples, const Sample& omitted) const {
        const double n = static_cast<double>(samples.size() - 1);
        const double x = omitted.predicted / sx;
        const double y = omitted.observed / sy;
        const double dx = x - mx;
        const double dy = y - my;
        Moments out = *this;
        out.mx -= dx / n;
        out.my -= dy / n;
        out.xx -= dx * (x - out.mx);
        out.xy -= dx * (y - out.my);
        // High leverage deletes nearly all of a centered moment. Rebuild that
        // fold in its own units, avoiding cancellation or all-zero underflow.
        if (out.xx < 1e-8 * xx || out.my < 1e-8 * my || out.mx < 1e-8 * mx) {
            return calculate(samples, &omitted);
        }
        return out;
    }

    [[nodiscard]] Fit
    affine(Constraints bounds, Fit fallback) const {
        if (xx <= 1e-18) {
            return fallback;
        }
        const double slope = xy / xx;
        const double scale = slope * (sy / sx);
        const double offset = (my - slope * mx) * sy;
        if (!(scale > bounds.affine_min
              && scale <= bounds.affine_max
              && offset >= 0.0
              && std::isfinite(offset))) {
            return fallback;
        }
        return {coefficient(scale), coefficient(offset), 0, 0};
    }
};
} // namespace

Scores
cross_validate(Samples samples, Constraints bounds) {
    if (!positive(bounds.scale_min)
        || !positive(bounds.scale_max)
        || !positive(bounds.affine_max)
        || !(bounds.affine_min >= 0)
        || bounds.scale_min > bounds.scale_max
        || bounds.affine_min >= bounds.affine_max) {
        throw std::invalid_argument("invalid calibration bounds");
    }
    const Index n = samples.size();
    if (n == 0) {
        return {0, {1, 0, 0, 0}, {1, 0, 0, 0}};
    }
    Error raw;
    for (const Sample s : samples) {
        if (!positive(s.predicted) || !positive(s.observed)) {
            throw std::invalid_argument("predicted and observed times must be finite and positive");
        }
        raw.add(s, {1, 0, 0, 0});
    }
    const double raw_mape = raw.pct(n);
    if (n == 1) {
        const Fit identity{1, 0, raw_mape, raw_mape};
        return {raw_mape, identity, identity};
    }

    const Median median(samples, bounds);
    const Moments moments = Moments::calculate(samples);
    Fit scale = median.excluding();
    Fit affine = moments.affine(bounds, scale);
    Error median_train, affine_train, median_loo, affine_loo;
    for (const Sample& s : samples) {
        median_train.add(s, scale);
        affine_train.add(s, affine);
        const Fit fold = median.excluding(&s);
        median_loo.add(s, fold);
        affine_loo.add(s, n > 2 ? moments.excluding(samples, s).affine(bounds, fold) : fold);
    }
    scale.train_mape = median_train.pct(n);
    scale.loo_mape = median_loo.pct(n);
    affine.train_mape = affine_train.pct(n);
    affine.loo_mape = affine_loo.pct(n);
    return {raw_mape, scale, affine};
}

Frontier
classify(std::span<const Candidate> points) {
    for (const Candidate& point : points) {
        if (!positive(point.latency)
            || (point.memory && (!std::isfinite(*point.memory) || *point.memory < 0))) {
            throw std::invalid_argument(
                "expected positive finite latency and nonnegative finite memory"
            );
        }
    }
    std::vector<Index> order(points.size());
    std::iota(order.begin(), order.end(), Index{0});
    std::sort(order.begin(), order.end(), [&](Index a, Index b) {
        return std::tie(points[a].domain, points[a].latency)
               < std::tie(points[b].domain, points[b].latency);
    });
    Frontier result;
    constexpr double infinity = std::numeric_limits<double>::infinity();
    Index begin = 0;
    while (begin < order.size()) {
        const Index domain = points[order[begin]].domain;
        double prior_min = infinity;
        bool prior_unknown = false;
        while (begin < order.size() && points[order[begin]].domain == domain) {
            // Within equal latency only a strictly smaller memory value dominates.
            const double latency = points[order[begin]].latency;
            Index end = begin;
            double tied_min = infinity;
            bool tied_unknown = false;
            while (end < order.size()) {
                const Candidate& p = points[order[end]];
                if (p.domain != domain || p.latency != latency) {
                    break;
                }
                tied_min = std::min(tied_min, p.memory.value_or(infinity));
                tied_unknown |= !p.memory;
                ++end;
            }
            for (Index i = begin; i < end; ++i) {
                const Index index = order[i];
                const std::optional<double> memory = points[index].memory;
                // Unknown memory ranges over [0, +inf). Its worst-case rival
                // has zero cost; a certified dominator must beat even zero.
                const double lower = memory.value_or(0.0);
                if (prior_min <= lower || tied_min < lower) {
                    result.dominated.push_back(index);
                } else if (
                    !prior_unknown
                    && (memory ? (!tied_unknown || *memory == 0.0)
                               : (prior_min == infinity && end - begin == 1))
                ) {
                    result.optimal.push_back(index);
                }
            }
            prior_min = std::min(prior_min, tied_min);
            prior_unknown |= tied_unknown;
            begin = end;
        }
    }
    return result;
}
} // namespace proofline::calibration
