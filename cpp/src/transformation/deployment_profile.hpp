#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy::detail {

// Observations and experiment pins name a source cut, not an individual
// kernel. Resolve each channel independently in decreasing order of scope.
class SourceProfile {
public:
    SourceProfile(const machine::Target& target, const Family& family)
        : target_(target),
          rule_(family.rule),
          group_(family.symbol + ":" + family.rule),
          site_(group_ + ":" + std::to_string(family.anchor.begin)) {}

    [[nodiscard]] const std::string&
    site() const {
        return site_;
    }

    [[nodiscard]] std::optional<std::string_view>
    requested() const {
        if (const auto* name = lookup(target_.choices))
            return *name;
        return {};
    }

    [[nodiscard]] bool
    pinned_definition() const {
        return target_.choices.contains(site_) || target_.choices.contains(group_);
    }

    [[nodiscard]] bool
    calibrated() const {
        return lookup(target_.measurements) || lookup(target_.peak_measurements);
    }

    void
    observe(std::vector<machine::Variant>& variants) const {
        const auto apply = [&](const auto& channel,
                               std::optional<double> machine::Variant::* field) {
            if (const auto* values = lookup(channel))
                for (auto& variant : variants)
                    if (const auto value = values->find(variant.name); value != values->end())
                        variant.*field = value->second;
        };
        apply(target_.measurements, &machine::Variant::measured_us);
        apply(target_.peak_measurements, &machine::Variant::measured_peak_bytes);
    }

    [[nodiscard]] bool
    compares(
        const std::string& name,
        const std::optional<machine::Cost>& base,
        const std::optional<machine::Cost>& cost
    ) const {
        const bool memory =
            target_.objective == machine::Objective::Memory || target_.memory_budget;
        if (base
            && cost
            && ((base->us > 0. && cost->us > 0.)
                || (memory && base->peak_bytes && cost->peak_bytes)))
            return true;
        const auto paired = [&](const auto& channel) {
            const auto* row = lookup(channel);
            return row && row->contains("original") && row->contains(name);
        };
        return requested() == name
               || paired(target_.measurements)
               || (memory && paired(target_.peak_measurements));
    }

private:
    template <class Map>
    [[nodiscard]] const typename Map::mapped_type*
    lookup(const Map& data) const {
        if (!data.empty())
            for (const std::string* key : {&site_, &group_, &rule_})
                if (const auto entry = data.find(*key); entry != data.end())
                    return &entry->second;
        return nullptr;
    }

    const machine::Target& target_;
    const std::string& rule_;
    const std::string group_, site_;
};

// A structural match alone is useful for a requested physical backend.
// Automatic deployment also needs a comparison on that region's boundary.
[[nodiscard]] inline bool
offer_device(const Context& context, const Family& family, const Alternative& candidate) {
    return context.settings.backend != Backend::Auto
           || (context.target
               && SourceProfile(*context.target, family)
                      .compares(candidate.name, family.original, candidate.cost));
}

} // namespace proofline::transformation::deploy::detail
