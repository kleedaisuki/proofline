#include <proofline/calibration.hpp>
#include <proofline/decimal.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>

namespace proofline::calibration {
namespace {
using Index = std::size_t;
using Samples = std::span<const Sample>;

bool
positive(double x) {
    return x > 0 && std::isfinite(x);
}

bool
nonnegative(double x) {
    return x >= 0 && std::isfinite(x);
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

// Relative-weighted least squares minimizing sum_i ((a * x_i + b - y_i) / y_i)^2
// = sum_i (a * u_i + b * v_i - 1)^2 with u_i = x_i / y_i, v_i = 1 / y_i.
// Rescaling by su = max(u_i) and sv = max(v_i) avoids overflow/underflow at 1e+/-200..1e308.
struct RelativeMoments {
    double su{};
    double sv{};
    double uu{};
    double uv{};
    double vv{};
    double u1{};
    double v1{};

    [[nodiscard]] static RelativeMoments
    calculate(Samples samples, const Sample* omitted = nullptr) {
        RelativeMoments out;
        for (const Sample& s : samples) {
            if (&s != omitted) {
                const double u = s.predicted / s.observed;
                const double v = 1.0 / s.observed;
                if (std::isfinite(u))
                    out.su = std::max(out.su, u);
                if (std::isfinite(v))
                    out.sv = std::max(out.sv, v);
            }
        }
        if (!(out.su > 0.0 && std::isfinite(out.su) && out.sv > 0.0 && std::isfinite(out.sv))) {
            return out;
        }
        Sum uu, uv, vv, u1, v1;
        for (const Sample& s : samples) {
            if (&s == omitted)
                continue;
            const double u = (s.predicted / s.observed) / out.su;
            const double v = (1.0 / s.observed) / out.sv;
            if (!std::isfinite(u) || !std::isfinite(v))
                continue;
            uu.add(u * u);
            uv.add(u * v);
            vv.add(v * v);
            u1.add(u);
            v1.add(v);
        }
        out.uu = uu.value();
        out.uv = uv.value();
        out.vv = vv.value();
        out.u1 = u1.value();
        out.v1 = v1.value();
        return out;
    }

    [[nodiscard]] RelativeMoments
    excluding(Samples samples, const Sample& omitted) const {
        if (!(su > 0.0 && sv > 0.0))
            return calculate(samples, &omitted);
        const double u = (omitted.predicted / omitted.observed) / su;
        const double v = (1.0 / omitted.observed) / sv;
        // High-leverage point or boundary max scale: rebuild cleanly for exact fold parity.
        if (!std::isfinite(u) || !std::isfinite(v) || u >= 0.999999 || v >= 0.999999) {
            return calculate(samples, &omitted);
        }
        RelativeMoments out = *this;
        out.uu -= u * u;
        out.uv -= u * v;
        out.vv -= v * v;
        out.u1 -= u;
        out.v1 -= v;
        if (out.uu < 1e-8 * uu || out.vv < 1e-8 * vv) {
            return calculate(samples, &omitted);
        }
        return out;
    }

    [[nodiscard]] Fit
    affine(Constraints bounds, Fit fallback) const {
        if (!(su > 0.0 && sv > 0.0 && uu > 1e-18 && vv > 1e-18)) {
            return fallback;
        }
        const double det = uu * vv - uv * uv;
        if (!(det > 1e-18 * uu * vv && std::isfinite(det))) {
            return fallback;
        }
        const double alpha = (vv * u1 - uv * v1) / det;
        const double beta = (-uv * u1 + uu * v1) / det;
        double scale = alpha / su;
        double offset = beta / sv;
        if (offset < 0.0) {
            // Active-set projection onto b >= 0 gives optimal relative-WLS scale a = u1 / (uu * su).
            offset = 0.0;
            scale = (u1 / uu) / su;
        }
        if (!(scale > bounds.affine_min
              && scale <= bounds.affine_max
              && offset >= 0.0
              && std::isfinite(scale)
              && std::isfinite(offset))) {
            return fallback;
        }
        return {coefficient(scale), coefficient(offset), 0, 0};
    }
};

// --- Smooth K-Tier Log-MAP Helpers ---

constexpr Index kDim = 5;

double
lp_norm(std::span<const double> vals, double p) {
    double max_v = 0.0;
    for (double v : vals) {
        if (v > max_v)
            max_v = v;
    }
    if (max_v <= 0.0)
        return 0.0;
    if (p >= 50.0)
        return max_v;
    double acc = 0.0;
    for (double v : vals) {
        if (v > 0.0)
            acc += std::pow(v / max_v, p);
    }
    return max_v * std::pow(acc, 1.0 / p);
}

struct StepEval {
    double us{};
    std::array<double, kDim> d_theta{};
};

StepEval
eval_step(const CalibratedProfile& model, const StepDemand& st) {
    const double a_comp = std::exp(model.theta[0]);
    const double a_dram = std::exp(model.theta[1]);
    const double a_l2 = std::exp(model.theta[2]);
    const double a_launch = std::exp(model.theta[3]);
    const double a_span = std::exp(model.theta[4]);

    const double tc = a_comp * std::max(0.0, st.t_compute_us);
    const double t_oc = std::max(0.0, st.tier_t_us[0]);
    const double t_l2 = a_l2 * std::max(0.0, st.tier_t_us[1]);
    const double t_dr = a_dram * std::max(0.0, st.tier_t_us[2]);
    const double t_ho = a_dram * std::max(0.0, st.tier_t_us[3]);
    const double ts = a_span * std::max(0.0, st.t_span_us);

    const std::array<double, 4> mem_terms{t_oc, t_l2, t_dr, t_ho};
    const double tm = lp_norm(mem_terms, model.p_mem);

    // Analytic derivatives d(tm)/d(theta_1), d(tm)/d(theta_2)
    double dtm_d1 = 0.0;
    double dtm_d2 = 0.0;
    if (tm > 0.0) {
        if (model.p_mem >= 50.0) {
            if (t_dr >= tm * (1.0 - 1e-12) || t_ho >= tm * (1.0 - 1e-12))
                dtm_d1 = tm;
            else if (t_l2 >= tm * (1.0 - 1e-12))
                dtm_d2 = tm;
        } else {
            const double inv_tm = 1.0 / tm;
            const double w_dr = (t_dr > 0.0 ? std::pow(t_dr * inv_tm, model.p_mem) : 0.0)
                                + (t_ho > 0.0 ? std::pow(t_ho * inv_tm, model.p_mem) : 0.0);
            const double w_l2 = (t_l2 > 0.0 ? std::pow(t_l2 * inv_tm, model.p_mem) : 0.0);
            dtm_d1 = tm * w_dr;
            dtm_d2 = tm * w_l2;
        }
    }

    const std::array<double, 3> body_terms{tc, tm, ts};
    const double tb = lp_norm(body_terms, model.p_cm);
    double w_c = 0.0, w_m = 0.0, w_s = 0.0;
    if (tb > 0.0) {
        if (model.p_cm >= 50.0) {
            if (tc >= tb * (1.0 - 1e-12))
                w_c = 1.0;
            else if (tm >= tb * (1.0 - 1e-12))
                w_m = 1.0;
            else
                w_s = 1.0;
        } else {
            const double inv_tb = 1.0 / tb;
            w_c = tc > 0.0 ? std::pow(tc * inv_tb, model.p_cm) : 0.0;
            w_m = tm > 0.0 ? std::pow(tm * inv_tb, model.p_cm) : 0.0;
            w_s = ts > 0.0 ? std::pow(ts * inv_tb, model.p_cm) : 0.0;
        }
    }

    const double launch_scaled = a_launch * std::max(0.0, st.launches) * std::max(0.0, st.launch_base_us);
    const double wrap = std::max(0.0, st.triton_wrapper_us);
    const double red = std::max(0.0, st.t_reduction_us);

    StepEval out;
    out.us = tb + launch_scaled + wrap + red;
    out.d_theta[0] = tb * w_c;
    out.d_theta[1] = (tm > 0.0) ? (tb * w_m * (dtm_d1 / tm)) : 0.0;
    out.d_theta[2] = (tm > 0.0) ? (tb * w_m * (dtm_d2 / tm)) : 0.0;
    out.d_theta[3] = launch_scaled;
    out.d_theta[4] = tb * w_s;
    return out;
}

void
validate_program(const ProgramDemand& program) {
    for (const StepDemand& st : program.steps) {
        if (!nonnegative(st.t_compute_us)
            || !nonnegative(st.t_span_us)
            || !nonnegative(st.t_reduction_us)
            || !nonnegative(st.launches)
            || !nonnegative(st.launch_base_us)
            || !nonnegative(st.triton_wrapper_us)) {
            throw std::invalid_argument("StepDemand timings and counts must be finite and nonnegative");
        }
        for (double v : st.tier_t_us) {
            if (!nonnegative(v)) {
                throw std::invalid_argument("StepDemand tier timings must be finite and nonnegative");
            }
        }
    }
}

void
validate_options(const FitOptions& opts) {
    if (!nonnegative(opts.reg_lambda)
        || !(opts.p_cm >= 1.0 && std::isfinite(opts.p_cm))
        || !(opts.p_mem >= 1.0 && std::isfinite(opts.p_mem))
        || !(std::isfinite(opts.theta_min) && std::isfinite(opts.theta_max) && opts.theta_min <= opts.theta_max)
        || !(std::isfinite(opts.span_min) && std::isfinite(opts.span_max) && opts.span_min <= opts.span_max)
        || opts.max_iterations < 1
        || !nonnegative(opts.tolerance)
        || !positive(opts.paired_corr_scale)) {
        throw std::invalid_argument("invalid Log-MAP FitOptions");
    }
}

std::pair<std::array<double, kDim>, std::array<double, kDim>>
theta_bounds(const FitOptions& opts) {
    return {
        {opts.theta_min, opts.theta_min, opts.theta_min, opts.theta_min, opts.span_min},
        {opts.theta_max, opts.theta_max, opts.theta_max, opts.theta_max, opts.span_max},
    };
}

// Solve 5x5 SPD linear system A x = b via Gaussian elimination with partial pivoting.
bool
solve_5x5(std::array<double, 25> a, std::array<double, kDim> b, std::array<double, kDim>& x) {
    for (Index col = 0; col < kDim; ++col) {
        Index pivot = col;
        double max_val = std::abs(a[col * kDim + col]);
        for (Index row = col + 1; row < kDim; ++row) {
            const double val = std::abs(a[row * kDim + col]);
            if (val > max_val) {
                max_val = val;
                pivot = row;
            }
        }
        if (!(max_val > 1e-18 && std::isfinite(max_val)))
            return false;
        if (pivot != col) {
            for (Index k = col; k < kDim; ++k)
                std::swap(a[col * kDim + k], a[pivot * kDim + k]);
            std::swap(b[col], b[pivot]);
        }
        const double diag = a[col * kDim + col];
        for (Index row = col + 1; row < kDim; ++row) {
            const double factor = a[row * kDim + col] / diag;
            a[row * kDim + col] = 0.0;
            for (Index k = col + 1; k < kDim; ++k)
                a[row * kDim + k] -= factor * a[col * kDim + k];
            b[row] -= factor * b[col];
        }
    }
    for (Index i = kDim; i-- > 0;) {
        double sum = b[i];
        for (Index k = i + 1; k < kDim; ++k)
            sum -= a[i * kDim + k] * x[k];
        x[i] = sum / a[i * kDim + i];
        if (!std::isfinite(x[i]))
            return false;
    }
    return true;
}

std::array<double, 25>
invert_5x5_spd(const std::array<double, 25>& h) {
    std::array<double, 25> inv{};
    for (Index col = 0; col < kDim; ++col) {
        std::array<double, kDim> e{};
        e[col] = 1.0;
        std::array<double, kDim> sol{};
        if (!solve_5x5(h, e, sol)) {
            inv.fill(0.0);
            for (Index d = 0; d < kDim; ++d)
                inv[d * kDim + d] = h[d * kDim + d] > 1e-12 ? 1.0 / h[d * kDim + d] : 0.0;
            return inv;
        }
        for (Index row = 0; row < kDim; ++row)
            inv[row * kDim + col] = sol[row];
    }
    return inv;
}

double
quad_form(const std::array<double, kDim>& g, const std::array<double, 25>& cov) {
    double acc = 0.0;
    for (Index i = 0; i < kDim; ++i) {
        double row = 0.0;
        for (Index j = 0; j < kDim; ++j)
            row += cov[i * kDim + j] * g[j];
        acc += g[i] * row;
    }
    return std::max(0.0, acc);
}

// Core MAP fit (optionally skipping group_loo_mape to avoid recursion inside CV folds).
CalibratedProfile
fit_log_map_core(
    std::span<const ProgramDemand> programs,
    std::span<const double> observed_us,
    const FitOptions& options,
    bool compute_group_loo
) {
    validate_options(options);
    if (programs.size() != observed_us.size()) {
        throw std::invalid_argument("programs and observed_us must have equal length");
    }
    const Index n = programs.size();
    CalibratedProfile out;
    out.p_cm = options.p_cm;
    out.p_mem = options.p_mem;
    out.reg_lambda = options.reg_lambda;
    out.paired_corr_scale = options.paired_corr_scale;
    out.n_samples = n;

    std::unordered_map<std::string, std::vector<Index>> groups;
    for (Index i = 0; i < n; ++i) {
        validate_program(programs[i]);
        if (!positive(observed_us[i])) {
            throw std::invalid_argument("observed_us must be finite and positive");
        }
        const std::string key =
            programs[i].group_id.empty() ? ("#" + std::to_string(i)) : programs[i].group_id;
        groups[key].push_back(i);
    }
    out.n_groups = groups.size();

    const auto [lo, hi] = theta_bounds(options);
    for (Index d = 0; d < kDim; ++d)
        out.theta[d] = std::clamp(0.0, lo[d], hi[d]);

    if (n == 0) {
        out.converged = true;
        return out;
    }

    const double inv_n = 1.0 / static_cast<double>(n);
    const auto eval_obj_and_gn = [&](const std::array<double, kDim>& th,
                                     double& obj,
                                     std::array<double, kDim>& grad,
                                     std::array<double, 25>& jtj,
                                     double& sse_log) {
        CalibratedProfile probe = out;
        probe.theta = th;
        grad.fill(0.0);
        jtj.fill(0.0);
        sse_log = 0.0;
        for (Index i = 0; i < n; ++i) {
            const Prediction p = predict(probe, programs[i]);
            const double r = std::log(std::max(p.us, 1e-12) / observed_us[i]);
            sse_log += r * r;
            for (Index a = 0; a < kDim; ++a) {
                grad[a] += 2.0 * inv_n * r * p.log_grad[a];
                for (Index b = 0; b < kDim; ++b)
                    jtj[a * kDim + b] += p.log_grad[a] * p.log_grad[b];
            }
        }
        double pen = 0.0;
        for (Index a = 0; a < kDim; ++a) {
            pen += th[a] * th[a];
            grad[a] += 2.0 * options.reg_lambda * th[a];
        }
        obj = inv_n * sse_log + options.reg_lambda * pen;
    };

    double damping = 1e-3;
    double cur_obj = 0.0;
    double cur_sse = 0.0;
    std::array<double, kDim> grad{};
    std::array<double, 25> jtj{};
    eval_obj_and_gn(out.theta, cur_obj, grad, jtj, cur_sse);

    for (int iter = 0; iter < options.max_iterations; ++iter) {
        out.iterations = iter + 1;
        // Gauss-Newton Hessian of obj = (2/n) J^T J + 2*lambda I; cancel factor of 2 in step equation.
        std::array<double, 25> hess{};
        std::array<double, kDim> rhs{};
        for (Index a = 0; a < kDim; ++a) {
            rhs[a] = -0.5 * grad[a];
            for (Index b = 0; b < kDim; ++b)
                hess[a * kDim + b] = inv_n * jtj[a * kDim + b];
            hess[a * kDim + a] += options.reg_lambda + damping;
        }
        std::array<double, kDim> step{};
        if (!solve_5x5(hess, rhs, step)) {
            damping *= 10.0;
            continue;
        }
        // Projected backtracking line search
        bool accepted = false;
        double max_delta = 0.0;
        for (double alpha = 1.0; alpha >= 1e-4; alpha *= 0.5) {
            std::array<double, kDim> cand = out.theta;
            double delta = 0.0;
            for (Index d = 0; d < kDim; ++d) {
                cand[d] = std::clamp(out.theta[d] + alpha * step[d], lo[d], hi[d]);
                delta = std::max(delta, std::abs(cand[d] - out.theta[d]));
            }
            double next_obj = 0.0, next_sse = 0.0;
            std::array<double, kDim> next_grad{};
            std::array<double, 25> next_jtj{};
            eval_obj_and_gn(cand, next_obj, next_grad, next_jtj, next_sse);
            if (next_obj <= cur_obj + 1e-12) {
                out.theta = cand;
                cur_obj = next_obj;
                cur_sse = next_sse;
                grad = next_grad;
                jtj = next_jtj;
                max_delta = delta;
                damping = std::max(1e-6, damping * 0.3);
                accepted = true;
                break;
            }
        }
        if (!accepted) {
            damping *= 10.0;
            if (damping > 1e6)
                break;
            continue;
        }
        if (max_delta <= options.tolerance) {
            out.converged = true;
            break;
        }
    }

    // Compute Laplace covariance Sigma_theta = sigma_res^2 * (J^T J + n * lambda * I)^{-1}
    std::array<double, 25> h_laplace = jtj;
    for (Index d = 0; d < kDim; ++d)
        h_laplace[d * kDim + d] += static_cast<double>(n) * options.reg_lambda + 1e-9;
    const std::array<double, 25> h_inv = invert_5x5_spd(h_laplace);

    // Effective DOF: tr((J^T J) H^{-1})
    double d_eff = 0.0;
    for (Index i = 0; i < kDim; ++i)
        for (Index j = 0; j < kDim; ++j)
            d_eff += jtj[i * kDim + j] * h_inv[j * kDim + i];
    const double dof_denom = std::max(1.0, static_cast<double>(n) - std::min<double>(d_eff, static_cast<double>(n) - 1.0));
    const double sigma2 = cur_sse / dof_denom;
    out.sigma_res = std::sqrt(std::max(1e-6, sigma2));
    for (Index idx = 0; idx < 25; ++idx)
        out.cov[idx] = sigma2 * h_inv[idx];

    double train_ape_sum = 0.0;
    for (Index i = 0; i < n; ++i) {
        const Prediction p = predict(out, programs[i]);
        train_ape_sum += std::abs(p.us - observed_us[i]) / observed_us[i] * 100.0;
    }
    out.train_mape_pct = train_ape_sum * inv_n;

    if (compute_group_loo && groups.size() >= 2) {
        double loo_ape_sum = 0.0;
        double loo_sse = 0.0;
        std::vector<ProgramDemand> tr_p;
        std::vector<double> tr_y;
        tr_p.reserve(n);
        tr_y.reserve(n);
        for (const auto& [gkey, test_indices] : groups) {
            tr_p.clear();
            tr_y.clear();
            for (const auto& [okey, oindices] : groups) {
                if (okey == gkey)
                    continue;
                for (Index idx : oindices) {
                    tr_p.push_back(programs[idx]);
                    tr_y.push_back(observed_us[idx]);
                }
            }
            const CalibratedProfile fold = fit_log_map_core(tr_p, tr_y, options, false);
            for (Index idx : test_indices) {
                const Prediction p = predict(fold, programs[idx]);
                loo_ape_sum += std::abs(p.us - observed_us[idx]) / observed_us[idx] * 100.0;
                const double r = std::log(std::max(p.us, 1e-12) / observed_us[idx]);
                loo_sse += r * r;
            }
        }
        out.group_loo_mape_pct = loo_ape_sum * inv_n;
        // When >= 4 distinct shape groups are observed, calibrate residual sigma with Group-LOO RMSE
        // to avoid optimistic in-sample variance underestimation.
        if (groups.size() >= 4) {
            const double loo_sigma2 = loo_sse * inv_n;
            const double ratio = sigma2 > 1e-12 ? (loo_sigma2 / sigma2) : 1.0;
            out.sigma_res = std::sqrt(std::max(1e-6, loo_sigma2));
            for (double& c : out.cov)
                c *= ratio;
        }
    }
    return out;
}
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
    const RelativeMoments moments = RelativeMoments::calculate(samples);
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

StepDemand
step_from_hierarchy(
    const resources::MemoryHierarchy& hierarchy,
    double t_compute_us,
    double requested_bytes,
    double step_working_set_bytes,
    double program_working_set_bytes,
    double active_units,
    double launches,
    double launch_base_us,
    double k_steps,
    double streams,
    double grid_waves,
    double hong_kung_outer_bytes,
    double t_reduction_us,
    double triton_wrapper_us,
    LaunchRegime regime,
    resources::CacheRegime cache_regime,
    double kappa
) {
    StepDemand out;
    out.t_compute_us = std::max(0.0, t_compute_us);
    out.t_reduction_us = std::max(0.0, t_reduction_us);
    out.launches = std::max(0.0, launches);
    out.launch_base_us = std::max(0.0, launch_base_us);
    out.triton_wrapper_us = std::max(0.0, triton_wrapper_us);
    out.regime = regime;

    if (hierarchy.empty() || requested_bytes <= 0.0) {
        return out;
    }

    // Compute persistent cumulative cache capacities (excluding non-persistent scratchpads
    // such as GPU SMEM/register files) so residency h_l reflects actual cross-launch capacity
    // while still respecting inclusive vs. non-inclusive multi-level cache hierarchies.
    std::vector<double> persistent_cap(hierarchy.tiers.size(), 0.0);
    {
        double prev_cap = 0.0;
        std::size_t prev_domains = 1;
        for (Index j = 0; j < hierarchy.tiers.size(); ++j) {
            const resources::MemoryTier& t = hierarchy.tiers[j];
            const std::size_t p = std::max<std::size_t>(1, t.num_domains);
            const double c = (t.persists_across_launches && t.capacity_per_domain_bytes > 0.0)
                                 ? (std::isfinite(t.capacity_per_domain_bytes)
                                        ? t.capacity_per_domain_bytes
                                        : std::numeric_limits<double>::infinity())
                                 : 0.0;
            if (j == 0) {
                persistent_cap[j] = c;
            } else {
                const double fan_in = std::ceil(
                    static_cast<double>(prev_domains) / static_cast<double>(p)
                );
                const double inner = fan_in * prev_cap;
                if (!t.persists_across_launches) {
                    persistent_cap[j] = inner;
                } else if (!t.inclusive_with_inner) {
                    persistent_cap[j] = c + inner;
                } else {
                    persistent_cap[j] = std::max(c, inner);
                }
            }
            prev_cap = persistent_cap[j];
            prev_domains = p;
        }
    }

    const double k_exp = (std::isfinite(kappa) && kappa > 0.0) ? kappa : 4.0;
    const auto hit_prob = [&](double ws, double cap) -> double {
        if (ws <= 0.0 || !std::isfinite(cap) || cap <= 0.0)
            return std::isinf(cap) ? 1.0 : 0.0;
        const double ratio = ws / cap;
        return 1.0 / (1.0 + std::pow(ratio, k_exp));
    };

    double traffic_in = std::max(0.0, requested_bytes);
    double remaining_prob = 1.0;
    double weighted_lat_s = 0.0;

    for (Index l = 0; l < hierarchy.tiers.size(); ++l) {
        const resources::MemoryTier& tier = hierarchy.tiers[l];
        const std::size_t cls_idx = static_cast<std::size_t>(tier.tier_class);
        const double total_ports = static_cast<double>(
            std::max<std::size_t>(1, tier.num_domains)
            * std::max<std::size_t>(1, tier.sub_ports_per_domain)
        );
        const double act_frac = active_units > 0.0
                                    ? std::clamp(active_units / total_ports, 1.0 / total_ports, 1.0)
                                    : 1.0;

        // Effective tier transfer time when this tier has a finite positive port bandwidth.
        if (tier.bandwidth_bps > 0.0 && std::isfinite(tier.bandwidth_bps) && traffic_in > 0.0) {
            const double bw_eff = tier.bandwidth_bps * act_frac;
            const double sat_us = (tier.q_half_bytes > 0.0 && std::isfinite(tier.q_half_bytes))
                                      ? ((tier.q_half_bytes / tier.bandwidth_bps) * 1e6 * remaining_prob)
                                      : 0.0;
            const double t_tier_us = sat_us + (traffic_in / bw_eff) * 1e6;
            out.tier_t_us[cls_idx] = std::max(out.tier_t_us[cls_idx], t_tier_us);
        }

        // Compute residency fraction h_l for persistent cache tiers (l < K - 1).
        double h_l = 0.0;
        if (l + 1 < hierarchy.tiers.size() && tier.persists_across_launches) {
            // Aggregate persistent capacity across domains at tier l.
            const double agg_cap =
                std::isfinite(persistent_cap[l])
                    ? (static_cast<double>(std::max<std::size_t>(1, tier.num_domains))
                       * persistent_cap[l])
                    : std::numeric_limits<double>::infinity();
            if (cache_regime == resources::CacheRegime::Warm) {
                const double h_prog = hit_prob(program_working_set_bytes, agg_cap);
                const double h_step = hit_prob(step_working_set_bytes, agg_cap);
                h_l = 0.5 * h_prog + 0.5 * h_step;
            } else {
                // Cold single-shot: no cross-call persistence.
                h_l = 0.0;
            }
        } else if (l + 1 == hierarchy.tiers.size()) {
            h_l = 1.0; // Outermost backing tier serves all remaining misses.
        }

        const double served_here = remaining_prob * h_l;
        if (tier.latency_s > 0.0 && std::isfinite(tier.latency_s)) {
            weighted_lat_s += served_here * tier.latency_s;
        }
        remaining_prob *= (1.0 - h_l);

        // Traffic spilling into tier l + 1 (preserving cold Hong-Kung outer lower bound).
        if (l + 1 < hierarchy.tiers.size()) {
            double next_q = traffic_in * (1.0 - h_l);
            if (hierarchy.tiers[l + 1].tier_class == resources::TierClass::MainMemory
                && hong_kung_outer_bytes > 0.0) {
                const double hk_floor = (cache_regime == resources::CacheRegime::Cold)
                                            ? hong_kung_outer_bytes
                                            : (hong_kung_outer_bytes * (1.0 - h_l));
                next_q = std::max(next_q, hk_floor);
            }
            traffic_in = next_q;
        }
    }

    if (k_steps > 0.0 && weighted_lat_s > 0.0) {
        const double eff_streams = std::max(1.0, streams);
        const double eff_waves = std::max(1.0, grid_waves);
        out.t_span_us = (k_steps * weighted_lat_s * 1e6) / (eff_streams * eff_waves);
    }
    return out;
}

Prediction
predict(const CalibratedProfile& model, const ProgramDemand& program) {
    validate_program(program);
    Prediction out;
    std::array<double, kDim> d_total{};
    for (const StepDemand& st : program.steps) {
        const StepEval se = eval_step(model, st);
        out.us += se.us;
        for (Index d = 0; d < kDim; ++d)
            d_total[d] += se.d_theta[d];
    }
    if (out.us > 1e-12) {
        for (Index d = 0; d < kDim; ++d)
            out.log_grad[d] = d_total[d] / out.us;
    }
    const double var_epistemic = quad_form(out.log_grad, model.cov);
    out.log_sigma = std::sqrt(std::max(0.0, var_epistemic + model.sigma_res * model.sigma_res));
    return out;
}

Comparison
compare(
    const CalibratedProfile& model,
    const ProgramDemand& reference,
    const ProgramDemand& candidate,
    double z_threshold
) {
    if (!nonnegative(z_threshold)) {
        throw std::invalid_argument("z_threshold must be finite and nonnegative");
    }
    const Prediction p_ref = predict(model, reference);
    const Prediction p_cand = predict(model, candidate);
    Comparison out;
    const double r_us = std::max(p_ref.us, 1e-12);
    const double c_us = std::max(p_cand.us, 1e-12);
    out.pred_speedup = r_us / c_us;
    out.log_margin = std::log(out.pred_speedup);
    std::array<double, kDim> dg{};
    for (Index d = 0; d < kDim; ++d)
        dg[d] = p_ref.log_grad[d] - p_cand.log_grad[d];
    const double var_ep = quad_form(dg, model.cov);
    const double paired_res = model.paired_corr_scale * model.sigma_res;
    out.paired_log_sigma = std::sqrt(std::max(0.0, var_ep + paired_res * paired_res));
    const double margin_req = z_threshold * out.paired_log_sigma;
    out.effective_min_gain = 1.0 - std::exp(-margin_req);
    if (out.log_margin > margin_req) {
        out.action = DecisionAction::Accept;
    } else if (out.log_margin < -margin_req) {
        out.action = DecisionAction::Reject;
    } else {
        out.action = DecisionAction::ProbeRecommended;
    }
    return out;
}

CalibratedProfile
fit_log_map(
    std::span<const ProgramDemand> programs,
    std::span<const double> observed_us,
    const FitOptions& options
) {
    return fit_log_map_core(programs, observed_us, options, true);
}

double
group_loo_mape(
    std::span<const ProgramDemand> programs,
    std::span<const double> observed_us,
    const FitOptions& options
) {
    const CalibratedProfile fitted = fit_log_map_core(programs, observed_us, options, true);
    return fitted.group_loo_mape_pct;
}
} // namespace proofline::calibration
