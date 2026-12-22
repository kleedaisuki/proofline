#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <proofline/fleet.hpp>
#include <stdexcept>

namespace proofline::fleet {
namespace {
template <std::size_t N>
double
polynomial(double x, const std::array<double, N>& coefficients) {
    double sum = coefficients[0];
    for (std::size_t i = 1; i < N; ++i)
        sum = sum * x + coefficients[i];
    return sum;
}

double
expected_normal_max(Count ranks) {
    if (ranks <= 1)
        return 0;
    if (ranks == 2)
        return 1 / std::sqrt(std::numbers::pi);
    if (ranks == 3)
        return 0.8462843753;
    const double l = std::log(static_cast<double>(ranks));
    const double s = std::sqrt(2 * l);
    return std::max(0.85, s - (std::log(l) + std::log(4 * std::numbers::pi)) / (2 * s));
}
} // namespace

double
normal_quantile(double p) {
    // Peter Acklam's piecewise rational approximation of inverse Phi.
    constexpr std::array a{
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239
    };
    constexpr std::array b{
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
        1.0
    };
    constexpr std::array c{
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783
    };
    constexpr std::array
        d{7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996, 3.754408661907416, 1.0};
    if (p <= 0)
        return -8;
    if (p >= 1)
        return 8;
    if (std::abs(p - 0.5) < 1e-12)
        return 0;
    if (p < 0.02425 || p > 1 - 0.02425) {
        const double q = std::sqrt(-2 * std::log(p < 0.5 ? p : 1 - p));
        const double val = polynomial(q, c) / polynomial(q, d);
        return p < 0.5 ? val : -val;
    }
    const double q = p - 0.5;
    return polynomial(q * q, a) * q / polynomial(q * q, b);
}

Straggler
straggler(Count ranks, Tail tail, std::optional<double> quantile) {
    if (ranks <= 1)
        return {1, 1, 1};
    const double z =
        quantile ? std::max(
                       0.0,
                       normal_quantile(
                           std::exp(std::log(std::clamp(*quantile, 1e-12, 1 - 1e-12)) / ranks)
                       )
                   )
                 : expected_normal_max(ranks);
    const double jitter = 1 + std::max(0.0, tail.jitter_cv) * z;
    const double any =
        -std::expm1(-static_cast<double>(ranks) * std::max(0.0, tail.tail_probability));
    const bool crossing = quantile && *quantile >= 0.95 && any >= 1 - *quantile;
    const double heavy = 1 + (crossing ? 1 : any) * std::max(0.0, tail.slowdown);
    return {jitter * heavy, jitter, heavy};
}

double
erlang_c(Count servers, double rho) {
    if (rho <= 0)
        return 0;
    if (rho >= 1)
        return 1;
    servers = std::max<Count>(1, servers);
    if (servers > 4096) {
        // Halfin-Whitt limit for large pools; avoid factorial overflow.
        const double beta = (1 - rho) * std::sqrt(static_cast<double>(servers));
        if (beta > 8)
            return 0;
        const double density = std::exp(-0.5 * beta * beta) / std::sqrt(2 * std::numbers::pi);
        const double cdf = 0.5 * (1 + std::erf(beta / std::numbers::sqrt2));
        return 1 / (1 + beta * cdf / std::max(density, 1e-12));
    }
    const double offered = servers * rho;
    double b = 1;
    for (Count i = 1; i <= servers; ++i)
        b = offered * b / (i + offered * b);
    return std::clamp(b / std::max(1e-12, 1 - rho * (1 - b)), 0.0, 1.0);
}

Wait
wait(double service_ms, double service_cv, double arrival_cv, Count servers, double rho) {
    if (servers <= 0)
        throw std::invalid_argument("queue: servers must be positive");
    if (rho <= 0 || service_ms <= 0)
        return {};
    if (rho >= 0.9999) {
        const double cap = service_ms * 1000;
        return {1, cap, cap, cap, cap};
    }
    const double probability = erlang_c(servers, rho);
    const double variability = 0.5 * (arrival_cv * arrival_cv + service_cv * service_cv);
    const double mean = probability * variability * (service_ms / (servers * (1 - rho)));
    const double conditional = probability > 1e-12 ? mean / probability : 0;
    const auto quantile = [&](double p) {
        const double tail = 1 - p;
        return probability <= tail || conditional <= 0 ? 0.0
                                                       : conditional * std::log(probability / tail);
    };
    return {probability, mean, quantile(0.5), quantile(0.95), quantile(0.99)};
}

BatchMoments
moments(std::span<const Depth> distribution, Count batch) {
    if (distribution.empty() || batch < 1)
        throw std::invalid_argument(
            "adaptive depth: expected nonempty distribution and positive batch"
        );
    double mean = 0;
    for (const auto& d : distribution)
        mean += d.steps * d.weight;
    const Count last = distribution.back().steps;
    BatchMoments result{mean, 0, 0, last, last, last};
    double variance = 0, cdf = 0, prior_max_cdf = 0;
    Count prev = 0;
    // The survival function is constant in gaps between atoms. Walk the
    // support, not all intermediate integers or every sample in the batch.
    for (const auto& d : distribution) {
        if (d.steps <= prev || !(d.weight >= 0))
            throw std::invalid_argument(
                "adaptive depth: expected increasing positive depths and nonnegative probabilities"
            );
        const double delta = d.steps - mean;
        variance += delta * delta * d.weight;
        result.expected_max += (d.steps - prev) * (1 - prior_max_cdf);
        cdf = std::min(1.0, cdf + d.weight);
        const double max_cdf = std::pow(cdf, static_cast<double>(batch));
        if (prior_max_cdf < 0.5 && max_cdf >= 0.5)
            result.p50 = d.steps;
        if (prior_max_cdf < 0.95 && max_cdf >= 0.95)
            result.p95 = d.steps;
        if (prior_max_cdf < 0.99 && max_cdf >= 0.99)
            result.p99 = d.steps;
        prev = d.steps;
        prior_max_cdf = max_cdf;
    }
    result.cv = std::sqrt(variance) / std::max(mean, 1e-9);
    return result;
}
} // namespace proofline::fleet
