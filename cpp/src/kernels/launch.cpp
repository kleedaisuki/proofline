#include "proofline/launch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::launch {
std::vector<Timing>
chains(double kernel_us, double count, std::span<const Chain> candidates) {
    std::vector<Timing> result;
    result.reserve(candidates.size());
    const double edges = count - 1;
    const double work = count * kernel_us;
    for (const auto& c : candidates) {
        const double exposed = std::max(c.step, c.recurring - kernel_us);
        const double overhead = c.initial + edges * (exposed + c.drain) + c.extra;
        result.push_back({work, overhead, work + overhead, 0});
    }
    return result;
}

std::vector<Timing>
stacks(double count, std::span<const Stack> candidates) {
    std::vector<Timing> result;
    result.reserve(candidates.size());
    for (const auto& c : candidates) {
        if (!(c.efficiency > 0))
            throw std::invalid_argument("Backend efficiency must be positive");
        const double body = c.ideal / c.efficiency;
        const double overlap = c.overlap_fraction * std::min(c.dispatch, body) * (count - 1);
        result.push_back(
            {body, c.dispatch * count - overlap, count * (c.dispatch + body) - overlap, overlap}
        );
    }
    return result;
}

double
predict(const Factors& a, const Sample& s) {
    return std::max(a[0] * s.compute, a[1] * s.dram + a[2] * s.cache) + a[3] * s.launch;
}

Factors
neighbor(const Problem& p, const Machine& d, const Dispatch& candidate, const Efficiency& eff) {
    if (!(candidate.block_m > 0
          && candidate.block_n > 0
          && candidate.concurrent_blocks > 0
          && d.bandwidth > 0
          && d.flops > 0
          && d.cache_bandwidth > 0
          && eff.wave_floor > 0
          && eff.wave_floor <= 1))
        throw std::invalid_argument("Tile sizes, throughput and wave capacities must be positive");
    const double tiles_m = std::max(1.0, std::ceil(p.m / candidate.block_m));
    const double tiles_n = std::max(1.0, std::ceil(p.n / candidate.block_n));
    const double blocks = p.batch * tiles_m * tiles_n * candidate.partitions;
    const double waves = std::max(1.0, std::ceil(blocks / candidate.concurrent_blocks));
    const double fill = blocks / (waves * candidate.concurrent_blocks);
    const double utilization =
        std::clamp(fill + eff.recovered_tail * (1 - fill), eff.wave_floor, 1.0);
    const double output = p.batch * p.m * p.n;
    const double work = 2 * p.products * output * p.k;
    const double compute = work / d.flops * 1e6 / utilization * eff.spill_multiplier;
    const double cold = p.products * p.batch * (p.m * p.k + p.k * p.n) * p.element_bytes;
    const double naive =
        p.products * p.batch * (tiles_n * p.m * p.k + tiles_m * p.k * p.n) * p.element_bytes;
    const double hit =
        std::min(eff.cache_limit, d.cache_capacity / std::max(cold, 1.0) * eff.cache_bonus);
    const double fetched = std::max(cold, naive * (1 - hit));
    const double bytes = fetched + p.products * output * p.element_bytes;
    // Split reductions store one FP32 partial per partition, then a final output.
    const double reduce =
        candidate.partitions > 1
            ? output * 4 * (candidate.partitions + 1) / d.bandwidth * 1e6 + d.graph_step_us
            : 0;
    const double dram =
        bytes / d.bandwidth * 1e6 * eff.pipeline_multiplier * eff.spill_multiplier + reduce;
    const double cache = std::max(0.0, naive - fetched) / d.cache_bandwidth * 1e6;
    return {compute, dram, cache, candidate.launch_us};
}

namespace {
struct Piece {
    double floor, intercept, slope, offset;
};

// Holding three coordinates fixed reduces each prediction to
// max(floor, intercept + slope*x) + offset. Launch has no competing floor.
Piece
project(const Sample& s, const Factors& a, std::size_t coordinate) {
    const double compute = a[0] * s.compute;
    const double dram = a[1] * s.dram;
    const double cache = a[2] * s.cache;
    const double launch = a[3] * s.launch;
    switch (coordinate) {
    case 0:
        return {dram + cache, 0, s.compute, launch};
    case 1:
        return {compute, cache, s.dram, launch};
    case 2:
        return {compute, dram, s.cache, launch};
    default:
        return {
            -std::numeric_limits<double>::infinity(),
            std::max(compute, dram + cache),
            s.launch,
            0
        };
    }
}

struct Quadratic {
    double p, q, r;

    void
    add(const Quadratic& term) {
        p += term.p;
        q += term.q;
        r += term.r;
    }

    double
    value(double x) const {
        return (p * x - 2 * q) * x + r;
    }
};

struct Event {
    double kink;
    Quadratic active;
    double inactive;
};

double
square(double x) {
    return x * x;
}

double
objective(std::span<const Sample> data, const Factors& a, double regularization) {
    double loss = 0, penalty = 0;
    for (const Sample& s : data)
        loss += square((predict(a, s) - s.measured) / s.measured);
    for (const double factor : a)
        penalty += square(factor - 1);
    return loss + regularization * penalty;
}

// Advance the objective along all active-set changes instead of fitting a single
// parabola: a new timing factor can change which resource binds for each sample.
double
minimize(
    std::span<const Sample> data,
    const Factors& a,
    std::size_t coordinate,
    const Solver& solver,
    std::vector<Event>& events
) {
    const double low = solver.lower, high = solver.upper, lambda = solver.regularization;
    Quadratic loss{lambda, lambda, lambda};
    events.clear();
    for (const Sample& s : data) {
        const auto [floor, intercept, slope, offset] = project(s, a, coordinate);
        const double inv = 1 / s.measured;
        if (slope <= 1e-15) {
            loss.r += square((std::max(floor, intercept) + offset - s.measured) * inv);
            continue;
        }
        const double scaled = slope * inv;
        const double target = (s.measured - intercept - offset) * inv;
        const Quadratic active{square(scaled), scaled * target, square(target)};
        const double kink = (floor - intercept) / slope;
        if (kink <= low) {
            loss.add(active);
        } else {
            const double inactive = square((floor + offset - s.measured) * inv);
            loss.r += inactive;
            if (kink < high)
                events.push_back({kink, active, inactive});
        }
    }
    std::stable_sort(events.begin(), events.end(), [](const Event& x, const Event& y) {
        return x.kink < y.kink;
    });
    const double anchor = std::clamp(1.0, low, high);
    double best = anchor, minimum = std::numeric_limits<double>::infinity();
    auto consider = [&](double x) {
        const double y = loss.value(x);
        if (y < minimum - 1e-12
            || (std::abs(y - minimum) <= 1e-12 && std::abs(x - 1) < std::abs(best - 1))) {
            minimum = y;
            best = x;
        }
    };
    double left = low;
    for (auto it = events.begin();;) {
        const double right = it == events.end() ? high : it->kink;
        consider(left);
        consider(right);
        if (left <= anchor && anchor <= right)
            consider(anchor);
        if (loss.p > 1e-18)
            consider(std::clamp(loss.q / loss.p, left, right));
        if (it == events.end())
            return best;
        while (it != events.end() && it->kink <= right + 1e-12) {
            loss.r -= it->inactive;
            loss.add(it->active);
            ++it;
        }
        left = right;
    }
}

Fit
descend(std::span<const Sample> data, const Solver& solver, double start) {
    Fit fit{{start, start, start, start}, 0, 0, false};
    fit.objective = objective(data, fit.factors, solver.regularization);
    std::vector<Event> events;
    events.reserve(data.size());
    for (int i = 0; i < solver.max_iterations; ++i) {
        double delta = 0;
        for (const std::size_t idx : {3, 0, 1, 2}) {
            double& value = fit.factors[idx];
            const double old = value;
            value = minimize(data, fit.factors, idx, solver, events);
            const double next = objective(data, fit.factors, solver.regularization);
            if (next > fit.objective + 1e-12)
                value = old;
            else {
                delta = std::max(delta, std::abs(value - old));
                fit.objective = next;
            }
        }
        fit.iterations = i + 1;
        if (delta <= solver.tolerance) {
            fit.converged = true;
            break;
        }
    }
    return fit;
}
} // namespace

Fit
fit(std::span<const Sample> data, const Solver& solver) {
    if (!(solver.lower >= 0 && solver.lower <= solver.upper && std::isfinite(solver.upper))
        || !(solver.regularization >= 0 && solver.tolerance >= 0)
        || solver.max_iterations < 1)
        throw std::invalid_argument("Invalid calibration solver parameters");
    const double anchor = std::clamp(1.0, solver.lower, solver.upper);
    if (data.empty())
        return {{anchor, anchor, anchor, anchor}, 0, 0, true};
    std::vector<double> ratios;
    ratios.reserve(data.size());
    for (const Sample& s : data) {
        if (!(s.measured > 0 && std::isfinite(s.measured)))
            throw std::invalid_argument("Measurement must be finite and positive");
        for (double feature : {s.compute, s.dram, s.cache, s.launch})
            if (!(feature >= 0 && std::isfinite(feature)))
                throw std::invalid_argument("Costs must be finite and nonnegative");
        ratios.push_back(s.measured / std::max(predict({1, 1, 1, 1}, s), 1e-9));
    }
    std::sort(ratios.begin(), ratios.end());
    const auto n = ratios.size();
    const double median = n % 2 ? ratios[n / 2] : (ratios[n / 2 - 1] + ratios[n / 2]) / 2;
    const double scale = std::clamp(median, solver.lower, solver.upper);
    Fit best = descend(data, solver, anchor);
    if (std::abs(scale - 1) > 1e-3) {
        Fit alt = descend(data, solver, scale);
        if (alt.objective < best.objective - 1e-12)
            best = alt;
    }
    return best;
}

double
leave_one_out(std::span<const Sample> data, const Solver& solver) {
    if (data.size() < 2)
        throw std::invalid_argument("Leave-one-out requires two or more samples");
    std::vector<Sample> train(data.begin() + 1, data.end());
    double errors = 0;
    for (std::size_t i = 0; i < data.size(); ++i) {
        if (i > 0)
            train[i - 1] = data[i - 1];
        const Fit rec = fit(train, solver);
        const Sample& test = data[i];
        errors += std::abs(predict(rec.factors, test) - test.measured)
                  / std::max(test.measured, 1e-9)
                  * 100;
    }
    return errors / static_cast<double>(data.size());
}
} // namespace proofline::launch
