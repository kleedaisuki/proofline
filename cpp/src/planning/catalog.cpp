#include "proofline/planning/catalog.hpp"
#include "proofline/resources/catalog.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace proofline::planning::deployment {
namespace {
struct ModelRecord {
    std::string_view name;
    ModelShape shape;
};

struct PriceRecord {
    std::string_view name;
    double hourly_usd;
};

struct FormatRecord {
    std::string_view name, cache_format, capability;
    bool weight_only;
    double activation_bytes, group_metadata_bytes, sparse_metadata_bytes, unpack_cost;
    bool sparse_capable;
};

struct SweepRecord {
    std::string_view format, cache, head;
    Count group_size;
    bool sparse;
};

#include "deployment_defaults.inc"

// Match the spelling accepted by the Python catalog front end. Preset keys
// are ASCII; locale-dependent case folding would make studies host-specific.
[[nodiscard]] std::string
normalized(std::string_view value) {
    constexpr std::string_view space = " \t\n\r\v\f";
    const auto first = value.find_first_not_of(space);
    if (first == std::string_view::npos)
        return {};
    std::string key(value.substr(first, value.find_last_not_of(space) - first + 1));
    for (char& ch : key) {
        if (ch >= 'A' && ch <= 'Z')
            ch = static_cast<char>(ch - 'A' + 'a');
    }
    return key;
}

template <typename Record, std::size_t N>
[[nodiscard]] const Record&
lookup(const Record (&items)[N], std::string_view name, std::string_view kind) {
    const auto it = std::ranges::lower_bound(items, name, {}, &Record::name);
    if (it == std::end(items) || it->name != name)
        throw std::invalid_argument(
            "Unknown built-in " + std::string(kind) + ": " + std::string(name)
        );
    return *it;
}

[[nodiscard]] double
tariff(std::string_view device) {
    return lookup(prices, resources::builtin_target_key(device), "tariff").hourly_usd;
}

[[nodiscard]] LaunchPlan
launch(
    const ModelShape& shape,
    const resources::ResourceProfile& target,
    const Scenario& scenario,
    const Offer& primary,
    const Recommendation& plan
) {
    constexpr double gib = 1073741824.;
    const LaunchTarget launch_target{
        primary.devices,
        static_cast<Count>(shape.n_layers),
        scenario.prompt,
        scenario.generated,
        shape.is_moe()
    };
    const LaunchPolicy policy{
        max_fallback_seqs,
        max_parallel,
        minimum_weights_gib * gib,
        target.usable_vram_bytes(vram_reserve_gib)
    };
    std::optional<ExpertTiers> tiers;
    if (plan.evaluate_expert_offload) {
        const double link = target.device().host_bandwidth;
        const routing::Tiers resources{
            target.device().unified_memory,
            target.usable_vram_bytes(routing_reserve),
            host_ram_gb * gib,
            target.bandwidth(),
            std::max<double>(1., host_bw_gbs) * 1e9,
            std::max(1e9, link > 0 ? link : fallback_link)
        };
        tiers = expert_tiers(
            shape,
            primary.precision,
            resources,
            offload_defaults,
            scenario.prompt,
            scenario.generated
        );
    }
    return plan_launch(launch_target, policy, launch_sizing(plan), tiers);
}
} // namespace

std::vector<std::string_view>
builtin_models() {
    std::vector<std::string_view> names;
    names.reserve(std::size(models));
    for (const auto& model : models)
        names.push_back(model.name);
    return names;
}

ModelShape
builtin_model(std::string_view model) {
    std::string key = normalized(model);
    std::ranges::replace(key, '_', '-');
    return lookup(models, key, "model").shape;
}

Scenario
builtin_scenario() {
    return scenario_defaults;
}

Policy
builtin_policy() {
    return policy_defaults();
}

inference::Coefficients
builtin_costs(const ModelShape& model) {
    inference::Coefficients costs = ungated;
    if (model.mlp_matrices == 3)
        costs.activation_flops = gated_activation;
    return costs;
}

Encoding
builtin_encoding(std::string_view format) {
    const std::string key = normalized(format);
    format = key;
    constexpr std::string_view prefix = "torch.";
    if (format.starts_with(prefix))
        format.remove_prefix(prefix.size());
    const auto& aliases = resources::builtin_formats().aliases;
    if (const auto it = aliases.find(format); it != aliases.end())
        format = it->second;
    const auto& f = lookup(formats, format, "format");
    return {
        std::string(f.name),
        std::string(f.cache_format),
        std::string(f.capability),
        f.weight_only,
        f.activation_bytes,
        f.group_metadata_bytes,
        f.sparse_metadata_bytes,
        f.unpack_cost,
        f.sparse_capable
    };
}

Study
builtin_study(std::string_view model, Scenario scenario) {
    const ModelShape shape = builtin_model(model);
    return Study{shape.architecture(), builtin_costs(shape), scenario, builtin_policy()};
}

Offer
builtin_offer(std::string_view device, std::string_view format, Count devices) {
    const auto& target = resources::builtin_target(device);
    return builtin_encoding(format).offer(target, devices, tariff(device), serving_reserve);
}

std::vector<Encoding>
builtin_sweep() {
    std::vector<Encoding> result;
    result.reserve(std::size(precision_sweep));
    for (const SweepRecord& variant : precision_sweep) {
        Encoding encoding = builtin_encoding(variant.format);
        if (!variant.cache.empty()) {
            encoding.cache_format = variant.cache;
            encoding.explicit_cache = true;
        }
        encoding.head_format = variant.head;
        encoding.group_size = variant.group_size;
        encoding.sparse = variant.sparse;
        result.push_back(std::move(encoding));
    }
    return result;
}

Fit
builtin_fit(
    std::string_view model,
    std::string_view device,
    Count devices,
    std::string_view format,
    Scenario scenario,
    std::span<const Offer> comparisons
) {
    return fit(
        resources::builtin_target(device),
        builtin_model(model),
        devices,
        format,
        tariff(device),
        scenario,
        comparisons
    );
}

Fit
fit(const resources::ResourceProfile& target,
    const ModelShape& shape,
    Count devices,
    std::string_view format,
    double hourly_usd,
    Scenario scenario,
    std::span<const Offer> comparisons) {
    const Study study{shape.architecture(), builtin_costs(shape), scenario, builtin_policy()};
    const Offer primary = builtin_encoding(format.empty() ? quant : format)
                              .offer(target, devices, hourly_usd, serving_reserve);
    std::vector<Offer> sweep;
    for (const Encoding& encoding : builtin_sweep()) {
        sweep.push_back(encoding.offer(target, devices, primary.hourly_usd, serving_reserve));
    }
    Recommendation plan = study.fit(primary, sweep, comparisons);
    LaunchPlan sizing = launch(shape, target, scenario, primary, plan);
    return {std::move(plan), std::move(sizing)};
}
} // namespace proofline::planning::deployment
