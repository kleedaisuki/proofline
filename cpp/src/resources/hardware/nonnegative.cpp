#include "proofline/hardware.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace proofline::hardware {
namespace {
using Column = std::vector<double>;
using Support = std::vector<std::size_t>;

double
dot(const Column& a, const Column& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

void
subtract(Column& target, double scale, const Column& source) {
    for (std::size_t i = 0; i < target.size(); ++i) {
        target[i] -= scale * source[i];
    }
}

// Rebuild the thin QR factorization for the free columns. There are typically
// nine columns including the intercept. Reorthogonalization avoids squaring
// the condition number when two categories nearly always occur together.
std::optional<Column>
restricted_fit(const Matrix& columns, const Support& free, const Column& b, double tolerance) {
    const std::size_t k = free.size();
    Matrix q;
    q.reserve(k);
    Matrix r(k, Column(k));
    Column trial(columns.size());
    for (std::size_t j = 0; j < k; ++j) {
        Column& v = q.emplace_back(columns[free[j]]);
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t i = 0; i < j; ++i) {
                const double coefficient = dot(q[i], v);
                r[i][j] += coefficient;
                subtract(v, coefficient, q[i]);
            }
        }
        const double norm = std::sqrt(dot(v, v));
        if (norm <= tolerance) {
            return std::nullopt;
        }
        r[j][j] = norm;
        for (double& value : v) {
            value /= norm;
        }
    }
    for (std::size_t i = k; i-- > 0;) {
        double rhs = dot(q[i], b);
        for (std::size_t j = i + 1; j < k; ++j) {
            rhs -= r[i][j] * trial[free[j]];
        }
        trial[free[i]] = rhs / r[i][i];
    }
    return trial;
}

} // namespace

// Lawson–Hanson active-set NNLS (SIAM, 1995, chapter 23). Column scaling
// lets a constant launch intercept compete with large operator counts.
std::vector<double>
fit_nonnegative(const Matrix& design, const Column& residuals) {
    if (design.empty() || design.size() != residuals.size()) {
        throw std::invalid_argument("expected one timing residual per nonempty calibration row");
    }
    const std::size_t m = design.size();
    const std::size_t n = design.front().size();
    Matrix columns(n, Column(m));
    Column scale(n);
    double norm_b = 0;
    for (std::size_t i = 0; i < m; ++i) {
        if (design[i].size() != n || !std::isfinite(residuals[i])) {
            throw std::invalid_argument(
                "expected rectangular calibration data and finite residuals"
            );
        }
        norm_b = std::hypot(norm_b, residuals[i]);
        for (std::size_t j = 0; j < n; ++j) {
            const double value = design[i][j];
            if (!std::isfinite(value)) {
                throw std::invalid_argument("expected finite calibration counts");
            }
            columns[j][i] = value;
            scale[j] = std::hypot(scale[j], value);
        }
    }
    for (std::size_t j = 0; j < n; ++j) {
        if (scale[j] > 0) {
            for (double& value : columns[j]) {
                value /= scale[j];
            }
        }
    }

    const double eps = std::numeric_limits<double>::epsilon() * std::max(m, n);
    Support free;
    Column x(n);
    std::vector<bool> blocked(n);
    std::size_t remaining = n * (n + 1);
    for (;;) {
        Column error = residuals;
        for (const std::size_t j : free) {
            subtract(error, x[j], columns[j]);
        }
        double largest = eps * norm_b;
        std::size_t entering = n;
        for (std::size_t j = 0; j < n; ++j) {
            if (x[j] > 0 || blocked[j]) {
                continue;
            }
            const double dual = dot(columns[j], error);
            if (dual > largest) {
                largest = dual;
                entering = j;
            }
        }
        if (entering == n) {
            break;
        }
        free.push_back(entering);
        for (;;) {
            if (remaining-- == 0) {
                throw std::runtime_error("nonnegative calibration fit failed to converge");
            }
            const auto trial = restricted_fit(columns, free, residuals, eps);
            if (!trial) {
                free.pop_back();
                blocked[entering] = true;
                break;
            }
            double alpha = 1;
            std::size_t leaving = n;
            for (const std::size_t j : free) {
                if ((*trial)[j] <= 0) {
                    const double step = x[j] == 0 ? 0 : x[j] / (x[j] - (*trial)[j]);
                    if (step <= alpha) {
                        alpha = step;
                        leaving = j;
                    }
                }
            }
            if (leaving == n) {
                x = *trial;
                std::fill(blocked.begin(), blocked.end(), false);
                break;
            }
            // Advance until the first coefficient reaches the nonnegative boundary.
            for (const std::size_t j : free) {
                x[j] = std::max(0.0, std::lerp(x[j], (*trial)[j], alpha));
            }
            x[leaving] = 0.0;
            std::erase_if(free, [&](std::size_t j) { return x[j] == 0; });
            if (alpha == 0 && leaving == entering) {
                blocked[entering] = true;
                break;
            }
        }
    }
    for (std::size_t j = 0; j < n; ++j) {
        if (scale[j] > 0) {
            x[j] /= scale[j];
        }
    }
    return x;
}

} // namespace proofline::hardware
