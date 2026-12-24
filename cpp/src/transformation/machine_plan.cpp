#include "proofline/transformation/machine_plan.hpp"

#include "proofline/resources/architecture.hpp"
#include "proofline/resources/catalog.hpp"
#include "proofline/semantics/semantic_program.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace proofline::transformation::machine {
namespace {

bool
valid(double value) {
    return value >= 0. && std::isfinite(value);
}

} // namespace

Target
from_profile(const resources::ResourceProfile& profile, std::string_view dtype, bool eager) {
    const auto& device = profile.device();
    const auto arch = resources::builtin_architecture(profile);
    const std::string format(semantics::element_name(dtype.empty() ? "fp32" : dtype));
    const auto& aliases = resources::builtin_formats().aliases;
    const auto alias = aliases.find(format);
    const auto& canonical = alias == aliases.end() ? format : alias->second;
    Target target;
    target.peak_flops = profile.peak_flops(format);
    target.bandwidth = profile.bandwidth();
    target.launch_us = (eager ? profile.eager_seconds() : profile.graph_seconds()) * 1e6;
    target.cache_bytes = profile.cache_capacity();
    target.cache_bandwidth = profile.cache_bandwidth();
    target.scalar_flops = device.channels.contains("F_fp32") ? device.channels.at("F_fp32")
                                                             : profile.peak_flops("fp32");
    target.sms = static_cast<std::size_t>(std::max(1., device.sms));
    target.element_bytes = static_cast<std::size_t>(std::ceil(profile.storage_bytes(format)));
    target.limits = arch.carveout.supported && device.register_file_bytes > 0 ? arch.limits(profile)
                                                                              : arch.carveout;
    target.shared_bytes =
        target.limits.smem_per_sm > 0 ? target.limits.smem_per_sm : device.shared_bytes;
    target.atom = arch.isa.lookup(format, canonical).atom;
    target.dram_seconds = arch.est_dram_latency_ns * 1e-9;
    return target;
}

Cost
estimate(const Target& target, Cost demand) {
    const double rate = target.scalar_flops > 0 ? target.scalar_flops : target.peak_flops;
    if (!(rate > 0. && target.bandwidth > 0.))
        return demand;
    const double active = std::clamp(demand.occupancy, std::numeric_limits<double>::min(), 1.);
    const double execution = std::max(demand.work / rate, demand.bytes / target.bandwidth) / active;
    demand.us = target.launch_us * demand.launches + 1e6 * execution;
    return demand;
}

Cost
sequence(Cost first, const Cost& next) {
    // Workspaces die between steps. Prepared weights coexist throughout;
    // a forward tape stays live during the suffix's forward and backward.
    // Callers account for other tensor edges crossing the boundary.
    const auto storage = [](const Cost& cost) -> std::optional<double> {
        if (!cost.peak_bytes
            && !cost.launches
            && !cost.bytes
            && !cost.work
            && !cost.us
            && !cost.setup_us)
            return cost.retained_bytes + cost.saved_activation_bytes.value_or(0.);
        return cost.peak_bytes;
    };
    const auto a = storage(first), b = storage(next);
    first.peak_bytes.reset();
    if (a && b)
        first.peak_bytes = std::max(
            *a + next.retained_bytes,
            first.retained_bytes + first.saved_activation_bytes.value_or(0.) + *b
        );
    if (next.saved_activation_bytes)
        first.saved_activation_bytes =
            first.saved_activation_bytes.value_or(0.) + *next.saved_activation_bytes;
    first.retained_bytes += next.retained_bytes;
    first.work += next.work;
    first.bytes += next.bytes;
    first.scratch = std::max(first.scratch, next.scratch);
    first.us += next.us;
    first.setup_us += next.setup_us;
    first.occupancy = std::min(first.occupancy, next.occupancy);
    first.launches += next.launches;
    return first;
}

Decision
choose(
    const Target& target,
    std::string site,
    std::vector<Variant> variants,
    std::optional<std::string_view> requested
) {
    if (variants.empty())
        throw std::invalid_argument("Expected the original implementation at " + site);
    const auto observations = target.measurements.find(site);
    const auto peaks = target.peak_measurements.find(site);
    double budget = target.shared_bytes;
    if (target.limits.smem_per_cta > 0 && (budget <= 0. || target.limits.smem_per_cta < budget))
        budget = target.limits.smem_per_cta;
    for (Variant& variant : variants) {
        variant.score_us.reset();
        if (observations != target.measurements.end()) {
            const auto time = observations->second.find(variant.name);
            if (time != observations->second.end())
                variant.measured_us = time->second;
        }
        if (peaks != target.peak_measurements.end()) {
            const auto bytes = peaks->second.find(variant.name);
            if (bytes != peaks->second.end())
                variant.measured_peak_bytes = bytes->second;
        }
        if (variant.measured_us && !valid(*variant.measured_us))
            throw std::invalid_argument(site + ": invalid measured latency for " + variant.name);
        variant.feasible.reset();
        if (const auto bytes = peak(variant)) {
            if (!valid(*bytes))
                throw std::invalid_argument(site + ": invalid peak storage for " + variant.name);
            if (target.memory_budget)
                variant.feasible = *bytes <= *target.memory_budget;
        }
        if (variant.legal && budget > 0. && variant.cost.scratch > budget) {
            variant.legal = false;
            variant.reason = "workgroup scratch exceeds the target capacity";
        }
    }
    const bool paired = variants.front().measured_us
                        && std::any_of(variants.begin() + 1, variants.end(), [](const auto& v) {
                               return v.legal && v.measured_us.has_value();
                           });
    const bool modeled = variants.front().modeled && variants.front().cost.us > 0.;
    for (std::size_t i = 0; i < variants.size(); ++i) {
        Variant& variant = variants[i];
        if (!variant.legal)
            continue;
        if (paired && !variant.measured_us) {
            variant.reason = "no paired observation against the measured original";
            continue;
        }
        if (!paired && (!modeled || !variant.modeled))
            continue;
        const double execution = paired ? *variant.measured_us : variant.cost.us;
        const double setup = variant.cost.setup_us / std::max<std::size_t>(1, target.reuse);
        const double score = execution + setup + (i == 0 ? 0. : target.dispatch_us);
        if (!valid(score))
            throw std::invalid_argument(site + ": invalid cost for " + variant.name);
        variant.score_us = score;
    }
    // Arithmetic is a fallback ordering only. Never publish FLOPs as
    // microseconds or compare a partial wall-clock sample to a prediction.
    const auto latency = [](const Variant& v) {
        return v.score_us ? std::tuple{false, *v.score_us, 0., std::size_t{}}
                          : std::tuple{true, v.cost.work, v.cost.bytes, v.cost.launches};
    };
    const bool memory = target.objective == Objective::Memory;
    const bool constrained = target.memory_budget.has_value();
    const auto weight = [](const Variant& v) {
        return peak(v).value_or(std::numeric_limits<double>::infinity());
    };
    const bool fits = constrained && std::ranges::any_of(variants, [](const Variant& v) {
                          return v.legal && v.feasible.value_or(false);
                      });
    const bool minimize_peak = memory || (constrained && !fits);
    const auto better = [&](const Variant& a, const Variant& b) {
        if (!a.legal || !b.legal)
            return a.legal && !b.legal;
        if (minimize_peak && weight(a) != weight(b))
            return weight(a) < weight(b);
        if (fits && a.feasible.value_or(false) != b.feasible.value_or(false))
            return a.feasible.value_or(false);
        return latency(a) < latency(b);
    };
    // Ordering within a price domain turns the 2-D frontier into a
    // decreasing prefix minimum. Equal physical quotes all survive.
    // Repeated checkpoint regions can expose thousands of alternatives.
    const auto domain = [](const Variant& v) {
        return std::pair{v.score_us.has_value(), peak(v).has_value()};
    };
    std::vector<Variant*> ordered;
    ordered.reserve(variants.size());
    for (Variant& item : variants) {
        item.pareto = false;
        if (item.legal)
            ordered.push_back(&item);
    }
    std::ranges::sort(ordered, {}, [&](const Variant* item) {
        return std::tuple{domain(*item), latency(*item), weight(*item)};
    });
    const Variant* best = nullptr;
    for (Variant* item : ordered) {
        if (!best || domain(*item) != domain(*best) || weight(*item) < weight(*best))
            best = item;
        item->pareto = weight(*item) == weight(*best) && latency(*item) == latency(*best);
    }
    std::size_t selected = 0;
    if (paired || modeled || memory || constrained)
        selected = std::min_element(variants.begin(), variants.end(), better) - variants.begin();
    if (!paired
        && selected
        && !minimize_peak
        && (!fits || variants[0].feasible.value_or(false))
        && variants[0].score_us
        && variants[selected].score_us
        && !(*variants[selected].score_us < *variants[0].score_us * (1. - target.minimum_gain))) {
        variants[selected].reason = "modeled savings below the requested minimum gain";
        selected = 0;
    }
    if (!requested) {
        if (const auto it = target.choices.find(site); it != target.choices.end())
            requested = it->second;
    }
    std::string reason;
    if (requested) {
        const auto it = std::ranges::find(variants, *requested, &Variant::name);
        if (it == variants.end()) {
            std::string available;
            for (const auto& variant : variants)
                available += (available.empty() ? "" : ", ") + variant.name;
            throw std::invalid_argument(
                site + ": unknown choice '" + std::string(*requested) + "'; available: " + available
            );
        }
        selected = it->legal ? static_cast<std::size_t>(it - variants.begin()) : 0;
        reason = "explicit choice: " + it->name;
        if (!it->legal)
            reason += " unavailable; retaining original (" + it->reason + ")";
    }
    if ((memory || constrained) && !peak(variants[selected]))
        reason += (reason.empty() ? "" : std::string("; ")) + "peak storage unknown";
    else if (constrained && !variants[selected].feasible.value_or(false))
        reason += requested ? "; memory budget exceeded" : "memory budget unsatisfied; lowest peak";
    else if (!requested && memory)
        reason = "minimum peak storage";
    else if (!requested && constrained)
        reason = "fastest within memory budget";
    return {
        std::move(site),
        std::move(variants),
        selected,
        requested.has_value(),
        std::move(reason)
    };
}

} // namespace proofline::transformation::machine
