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
};

struct Offer {
    const InputShape* shape;
    const Sample* sample;
    double saving;
};

// Without timings, pointwise/reduction ops use a launch-and-stream fusion proxy.
// GEMM scenarios carry only activation shape [..., K], so unobserved GEMMs model
// 2MNK FLOPs and activation+weight traffic with N = K as a proxy against cuBLAS.
Portfolio
select(
    const kernels::KernelSpec& kernel,
    std::span<const Scenario> scenarios,
    const DispatchPolicy& policy,
    double total_weight,
    const resources::ResourceProfile* target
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
    const bool is_gemm = kernel.family == "gemm";
    const std::size_t epilogue_ops = static_cast<std::size_t>(
        std::count_if(kernel.ops.begin(), kernel.ops.end(), [](const std::string& op) {
            return op != "constant";
        })
    );
    const std::size_t base_steps =
        (kernel.family == "rmsnorm" || kernel.family == "softmax") ? 5 : 0;
    const std::size_t steps = std::max<std::size_t>(1, epilogue_ops + base_steps);
    double elem_bytes = target ? target->storage_bytes(kernel.dtype) : 0.;
    if (!(std::isfinite(elem_bytes) && elem_bytes > 0.))
        elem_bytes = kernel.dtype == "fp32" ? 4. : 2.;
    const double peak_flops = target ? target->peak_flops(kernel.dtype) : 0.;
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
        double default_baseline = 0.;
        double default_candidate = 0.;
        if (is_gemm) {
            const double k = static_cast<double>(row.shape.back());
            const double m = k > 0. ? elements / k : 0.;
            const double n = k;
            const double gemm_flops = 2. * m * n * k;
            const double gemm_bytes = (m * k + k * n + m * n) * elem_bytes;
            const double compute_us =
                (std::isfinite(peak_flops) && peak_flops > 0.)
                    ? (gemm_flops / peak_flops) * 1e6
                    : 0.;
            const double memory_us = (gemm_bytes / policy.bandwidth) * 1e6;
            const double gemm_us = policy.launch_us + std::max(compute_us, memory_us);
            const double epilogue_stream_us = (2. * elem_bytes * m * n) / policy.bandwidth * 1e6;
            const double epilogue_us =
                static_cast<double>(epilogue_ops) * (policy.launch_us + epilogue_stream_us);
            default_baseline = gemm_us + epilogue_us;
            default_candidate = gemm_us;
        } else {
            const double stream_us = (2. * elem_bytes * elements) / policy.bandwidth * 1e6;
            const double fused = policy.launch_us + stream_us;
            default_baseline = fused * static_cast<double>(steps);
            default_candidate = fused;
        }
        const double weight = row.weight / total_weight;
        if ((!row.reference_us && !std::isfinite(default_baseline))
            || (!row.kernel_us && !std::isfinite(default_candidate)))
            throw std::invalid_argument("scenario cost exceeds representable range");
        sample.weight += weight;
        sample.baseline += row.reference_us.value_or(default_baseline) * weight;
        sample.candidate += row.kernel_us.value_or(default_candidate) * weight;
    }
    if (!samples.empty()) {
        // Marginal gains are additive for disjoint guards. Rank *net*
        // expected savings; charge the global dispatch cost only once.
        std::vector<Offer> offers;
        offers.reserve(samples.size());
        double baseline = 0.;
        const double setup = policy.setup_us / static_cast<double>(policy.reuse);
        double expected = policy.dispatch_us;
        for (const auto& [shape, sample] : samples) {
            baseline += sample.baseline;
            const double saving = sample.baseline - sample.candidate - setup;
            if (sample.guard.supported && saving > 0.) {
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
        if (plan.variants.empty() || gain <= policy.dispatch_us) {
            plan.variants.clear();
            if (!policy.max_variants)
                plan.reason = "specialization budget is zero";
            else if (samples.size() == 1 && !samples.begin()->second.guard.supported)
                plan.reason = samples.begin()->second.guard.reason;
            else
                plan.reason = "reference preferred after guard, setup and workload costs";
            return plan;
        }
        plan.expected_us = expected;
    }
    if (samples.empty() && is_gemm && epilogue_ops == 0) {
        plan.reason = "bare GEMM without timings defers to incumbent cuBLAS";
        return plan;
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
        Portfolio plan = select(kernel, scenarios, policy, total_weight, target);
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
