#include "measurements.hpp"
#include <proofline/resources/catalog.hpp>

#include <algorithm>
#include <iterator>
#include <mutex>
#include <span>
#include <stdexcept>
#include <utility>

namespace proofline::resources {
namespace {
using Field = std::pair<std::string_view, double>;
using Fields = std::span<const Field>;

struct Preset {
    std::string_view key;

    struct {
        std::string_view name, architecture, vendor;
    } labels;

    Fields channels;
    Fields measurements;

    [[nodiscard]] Device
    device() const {
        const auto text = [this](std::string_view name) {
            if (name == "name")
                return std::string(labels.name);
            if (name == "arch")
                return std::string(labels.architecture);
            return std::string(labels.vendor);
        };
        const auto optional = [this](std::string_view name) -> std::optional<double> {
            for (const auto& [key, value] : measurements)
                if (key == name)
                    return value;
            return std::nullopt;
        };
        const auto number = [&](std::string_view name) -> double {
            if (const std::optional<double> value = optional(name))
                return *value;
            if (name == "t")
                return optional("tau_eager").value();
            if (name == "sm_sram_bytes")
                return optional("smem_per_sm_kb").value() * 1024.;
            if (name == "sm_count" || name == "cluster_max_sms")
                return 1.;
            return 0.;
        };
        hardware::Channels rates;
        for (const auto& [name, value] : channels)
            rates.emplace(name, value);
        return infrastructure::read_device(
            "catalog:" + std::string(key),
            std::move(rates),
            {},
            number,
            optional,
            text
        );
    }
};

#include "catalog.inc"

const Preset*
resolve_target(std::string_view name) {
    std::string key(name);
    for (char& c : key) {
        if (c == '-')
            c = '_';
        else if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    }
    const auto it = std::lower_bound(
        std::begin(presets),
        std::end(presets),
        key,
        [](const Preset& preset, std::string_view query) { return preset.key < query; }
    );
    if (it == std::end(presets) || it->key != key)
        throw std::invalid_argument("Unknown built-in target: " + std::string(name));
    return it;
}

struct Entry {
    std::once_flag init;
    std::optional<ResourceProfile> value;
};
} // namespace

const FormatPolicy&
builtin_formats() {
    static const FormatPolicy policy = bundled_formats();
    return policy;
}

std::vector<std::string_view>
builtin_targets() {
    std::vector<std::string_view> result;
    result.reserve(std::size(presets));
    for (const Preset& preset : presets)
        result.push_back(preset.key);
    return result;
}

std::string_view
builtin_target_key(std::string_view name) {
    return resolve_target(name)->key;
}

const ResourceProfile&
builtin_target(std::string_view name) {
    const Preset* it = resolve_target(name);
    // Resolving one device should never instantiate the full catalog of rates.
    static Entry entries[std::size(presets)];
    Entry& entry = entries[it - std::begin(presets)];
    std::call_once(entry.init, [&] { entry.value.emplace(it->device(), builtin_formats()); });
    return *entry.value;
}
} // namespace proofline::resources
