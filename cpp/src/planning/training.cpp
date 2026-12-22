#include "proofline/training.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace proofline::training {
namespace {

// Keep both cache states in a single pass: when the residency limit is crossed,
// earlier jobs must also pay HBM for reused data. Prefixes need no rescans.
struct Prefix {
    double tensor{}, alu{}, sfu{}, cold{}, evicted{}, reused{}, host{};
    double working_set{}, peak{}, serial{}, critical{}, kernels{};
    std::size_t count{};

    void
    append(const Job& job, bool share) {
        const double read = share && count ? std::max(0., job.cold - job.shared) : job.cold;
        cold += read;
        evicted += read + job.reused;
        reused += job.reused;
        tensor += job.tensor;
        alu += job.alu;
        sfu += job.sfu;
        host += job.host;
        working_set += job.working_set;
        peak += share ? std::max(0., job.peak - job.shared_static) : job.peak;
        serial += job.critical;
        critical = std::max(critical, job.critical);
        kernels += job.kernels;
        ++count;
    }

    Bound
    evaluate(const Resources& cap, const Job& first, bool packed, bool share) const {
        const bool thrash = reused > 0 && (cap.l2_budget <= 0 || working_set > cap.l2_budget);
        const double resident =
            peak
            + (share ? first.shared_static : 0.)
            + (packed ? 0. : static_cast<double>(count - 1) * cap.context_bytes);
        const double spill = std::max(0., resident - cap.vram_budget);
        const double tensor_time = tensor / cap.tensor_rate;
        const double cold_time = (thrash ? evicted : cold) / cap.hbm_rate;
        const double warm_time = thrash ? 0. : reused / std::max(cap.l2_rate, cap.hbm_rate);
        const double critical_time =
            share && count > 1
                ? std::min(
                      critical,
                      std::max({tensor_time, cold_time, first.kernels * cap.graph_step})
                  )
                : critical;
        return {
            {critical_time,
             tensor_time,
             alu / cap.alu_rate,
             sfu / cap.sfu_rate,
             cold_time + warm_time,
             (host + spill) / cap.host_rate},
            serial,
            (packed ? first.kernels : kernels) * cap.eager_step,
            resident,
            spill,
            thrash
        };
    }
};

void
validate(const Resources& res) {
    for (double rate : {res.tensor_rate, res.alu_rate, res.sfu_rate, res.hbm_rate, res.host_rate}) {
        if (!(rate > 0. && std::isfinite(rate))) {
            throw std::invalid_argument("concurrent resource rates must be finite and positive");
        }
    }
}

struct Affine {
    double slope;
    double intercept;

    Affine(double one, double two)
        : slope(std::max(1., two - one)),
          intercept(std::max(0., one - slope)) {}
};

} // namespace

Bound
concurrent(const Resources& capacity, std::span<const Job> jobs, bool packed, bool share_weights) {
    validate(capacity);
    if (jobs.empty()) {
        throw std::invalid_argument("workloads must be non-empty");
    }
    const bool share = packed && share_weights && jobs.size() > 1;
    Prefix prefix;
    for (const Job& job : jobs) {
        prefix.append(job, share);
    }
    return prefix.evaluate(capacity, jobs.front(), packed, share);
}

Curve
sweep(const Resources& capacity, const Job& job, std::size_t count, bool share_weights) {
    validate(capacity);
    Curve curve;
    curve.reserve(count);
    Prefix independent, shared;
    for (std::size_t i = 0; i < count; ++i) {
        independent.append(job, false);
        if (share_weights) {
            shared.append(job, true);
        }
        const bool share = share_weights && i > 0;
        curve.emplace_back(
            independent.evaluate(capacity, job, false, false),
            (share ? shared : independent).evaluate(capacity, job, true, share)
        );
    }
    return curve;
}

BatchFit
fit_batches(
    const Probe& one,
    const Probe& two,
    double compute_rate,
    double bandwidth,
    double serial,
    double clip,
    double optimizer,
    double free_bytes,
    double keep_fraction,
    double remat_work_ratio,
    double remat_extra_traffic,
    std::span<const double> candidates,
    double reference_batch,
    double target_fraction,
    double current_batch,
    double probe_ratio
) {
    if (candidates.empty() || !(compute_rate > 0 && bandwidth > 0)) {
        throw std::invalid_argument(
            "training requires candidate batches and positive resource rates"
        );
    }
    const Affine work(one.work, two.work);
    const Affine traffic(one.traffic, two.traffic);
    const Affine activation(one.activations, two.activations);
    const double budget = std::max(0., free_bytes - activation.intercept);
    const auto limit = [budget](double slope) {
        return budget > 0 ? std::max(1., std::floor(budget / std::max(1., slope))) : 0.;
    };
    const double store_limit = limit(activation.slope);
    const double remat_limit = limit(activation.slope * keep_fraction);
    const auto throughput = [&](double batch, bool remat) {
        const double w = (work.intercept + work.slope * batch) * (remat ? remat_work_ratio : 1.);
        const double q =
            traffic.intercept
            + traffic.slope * batch * (remat ? keep_fraction + remat_extra_traffic : 1.);
        const double pass = std::max({w / compute_rate, q / bandwidth, serial});
        return batch / std::max(pass + clip + optimizer, 1e-12);
    };
    const double target = throughput(reference_batch, false) * target_fraction;
    double saturation = 0.;
    for (const double batch : candidates) {
        saturation = batch;
        if (throughput(batch, false) >= target) {
            break;
        }
    }
    const double probe = std::max(current_batch, saturation * probe_ratio);
    return {
        activation.slope,
        activation.intercept,
        store_limit,
        remat_limit,
        saturation,
        throughput(std::min(probe, store_limit), false),
        throughput(std::min(probe, remat_limit), true)
    };
}
} // namespace proofline::training
