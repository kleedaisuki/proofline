#include "proofline/transformation/specialization.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace proofline::transformation {
namespace {

void
require_cost(double value, const char* message) {
    if (!(value >= 0. && std::isfinite(value))) {
        throw std::invalid_argument(message);
    }
}

struct Sample {
    kernels::Guard guard;
    double weight{};
    double baseline{};
    double candidate{};
    bool profiled{};
};

struct Offer {
    const InputShape* shape;
    const Sample* sample;
    double saving;
};

// A launch and one read/write stream per step are a proxy for fusion
// opportunities, not a GEMM benchmark. User-supplied timings replace them.
Portfolio
select(
    const kernels::KernelSpec& kernel,
    std::span<const Scenario> scenarios,
    const DispatchPolicy& policy,
    double total_weight
) {
    Portfolio plan{
        {},
        {},
        {},
        {},
        {},
        policy.hot_threshold,
        policy.mode != Specialize::Aot,
        policy.max_variants
    };
    kernels::Guard generic = kernels::plan_kernel(kernel, {});
    if (!generic.supported) {
        plan.reason = generic.reason;
        return plan;
    }
    const std::size_t steps = std::max<std::size_t>(
        1,
        static_cast<std::size_t>(
            std::count_if(kernel.ops.begin(), kernel.ops.end(), [](const std::string& op) {
                return op != "constant";
            })
        ) + (kernel.family == "pointwise" ? 0 : 1)
    );
    std::map<InputShape, Sample> samples;
    for (const Scenario& row : scenarios) {
        if (row.weight == 0)
            continue;
        auto [it, inserted] = samples.try_emplace(row.shape);
        Sample& sample = it->second;
        if (inserted)
            sample.guard = kernels::plan_kernel(kernel, row.shape);
        double elements = 1.;
        for (const auto extent : row.shape)
            elements *= static_cast<double>(extent);
        const double stream_us =
            (kernel.dtype == "fp32" ? 8. : 4.) * elements / policy.bandwidth * 1e6;
        const double fused = policy.launch_us + stream_us;
        const double weight = row.weight / total_weight;
        if (!std::isfinite(fused) && (!row.reference_us || !row.kernel_us))
            throw std::invalid_argument("scenario cost exceeds representable range");
        sample.weight += weight;
        sample.baseline += row.reference_us.value_or(fused * static_cast<double>(steps)) * weight;
        sample.candidate += row.kernel_us.value_or(fused) * weight;
        sample.profiled |= row.reference_us.has_value() || row.kernel_us.has_value();
    }
    if (!samples.empty()) {
        // Marginal gains are additive for disjoint guards. Rank *net*
        // expected savings; charge the global dispatch cost only once.
        std::vector<Offer> offers;
        offers.reserve(samples.size());
        double baseline = 0.;
        const double setup = policy.setup_us / static_cast<double>(policy.reuse);
        double expected = policy.dispatch_us;
        bool has_timings = false;
        for (const auto& [shape, sample] : samples) {
            baseline += sample.baseline;
            has_timings |= sample.profiled;
            const double saving = sample.baseline - sample.candidate - setup;
            if (sample.guard.supported
                && (saving > 0. || (saving == 0. && !sample.profiled && setup == 0.))) {
                offers.push_back({&shape, &sample, saving});
            } else {
                expected += sample.baseline;
                plan.excluded_shapes.push_back(shape);
            }
        }
        std::stable_sort(offers.begin(), offers.end(), [](const Offer& a, const Offer& b) {
            if (a.saving != b.saving)
                return a.saving > b.saving;
            return a.sample->weight > b.sample->weight;
        });

        double gain = 0.;
        for (const Offer& offer : offers) {
            if (plan.variants.size() == policy.max_variants) {
                expected += offer.sample->baseline;
                plan.excluded_shapes.push_back(*offer.shape);
                continue;
            }
            plan.variants.push_back({*offer.shape, offer.sample->guard});
            expected += offer.sample->candidate + setup;
            gain += offer.saving;
        }
        plan.baseline_us = baseline;
        plan.expected_us = baseline;
        if (plan.variants.empty()
            || gain < policy.dispatch_us
            || (gain == policy.dispatch_us
                && (has_timings || policy.dispatch_us > 0. || setup > 0.))) {
            plan.variants.clear();
            if (!policy.max_variants)
                plan.reason = "specialization budget is zero";
            else if (samples.size() == 1 && !samples.begin()->second.guard.supported)
                plan.reason = samples.begin()->second.guard.reason;
            else
                plan.reason = "reference preferred after guard, setup and workload costs";
            return plan;
        }
        plan.expected_us = gain == 0. ? baseline : expected;
    }
    if (policy.dynamic && policy.max_variants)
        plan.variants.push_back({{}, std::move(generic)});
    if (plan.variants.empty())
        plan.reason = policy.max_variants ? "static specialization requires example shapes"
                                          : "specialization budget is zero";
    return plan;
}
} // namespace

std::vector<Portfolio>
plan_specializations(
    std::span<const kernels::KernelSpec> kernels,
    std::span<const Scenario> scenarios,
    const DispatchPolicy& policy,
    const resources::ResourceProfile* target
) {
    if (!(std::isfinite(policy.bandwidth) && policy.bandwidth > 0))
        throw std::invalid_argument("bandwidth must be finite and positive");
    require_cost(policy.launch_us, "invalid launch_us");
    require_cost(policy.dispatch_us, "invalid dispatch_us");
    require_cost(policy.setup_us, "invalid setup_us");
    if (!policy.reuse || !policy.hot_threshold)
        throw std::invalid_argument("reuse and hot_threshold must be positive");
    double total_weight = 0.;
    for (const Scenario& row : scenarios) {
        if (row.shape.empty()
            || std::any_of(row.shape.begin(), row.shape.end(), [](auto n) { return n < 0; }))
            throw std::invalid_argument(
                "scenario requires an input shape with nonnegative dimensions"
            );
        require_cost(row.weight, "invalid scenario weight");
        if (row.reference_us)
            require_cost(*row.reference_us, "invalid reference_us");
        if (row.kernel_us)
            require_cost(*row.kernel_us, "invalid kernel_us");
        total_weight += row.weight;
    }
    if (!scenarios.empty() && (!std::isfinite(total_weight) || total_weight <= 0.))
        throw std::invalid_argument("scenario weights must have a finite positive sum");
    std::vector<Portfolio> result;
    result.reserve(kernels.size());
    for (const kernels::KernelSpec& kernel : kernels) {
        Portfolio plan = select(kernel, scenarios, policy, total_weight);
        if (target && !plan.variants.empty()) {
            // Precision and opcode family fix the ISA floor for every shape.
            plan.reason = kernels::target_restriction(*target, plan.variants.front().guard);
            if (!plan.reason.empty()) {
                plan.variants.clear();
                plan.expected_us = plan.baseline_us;
            }
        }
        result.push_back(std::move(plan));
    }
    return result;
}
} // namespace proofline::transformation
